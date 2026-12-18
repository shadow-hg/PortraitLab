//! Explicit opt-in local test with user-supplied sample pictures. Never sends pixels to the network.
use crate::{
    gpu::HeadlessGpu,
    image_io::decode_photo,
    recipe::{apply_adjust, Recipe},
    vision::{compute_vision_maps, OnnxPackStatus},
};
use anyhow::{ensure, Result};
use std::path::PathBuf;

#[test]
#[ignore = "requires models and example portraits in PORTRAITLAB_FIXTURES"]
fn portraits() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("PORTRAITLAB_FIXTURES").expect("fixture folder"));
    let mut pack = OnnxPackStatus::scan(&root);
    ensure!(pack.runtime_dll_found && pack.portrait);
    let gpu = HeadlessGpu::new()?;
    let mut pair = Vec::new();
    for n in 0..3 {
        let path = root.join(format!("p{n}_2048.jpg"));
        let pic = decode_photo(&path, None)?;
        let (w, h) = (pic.width, pic.height);
        let vm = compute_vision_maps(&pic, Some(&pack));
        let mask_count = |c: usize| vm.features.chunks_exact(4).filter(|p| p[c] > 0).count();
        println!("photo {n} {w} x {h} faceCount={} mask={}x{} skin={:.2}% eyes={} mouth={} orbit={} error={:?}",vm.stats.face_count,vm.width,vm.height,vm.stats.skin_pct,mask_count(0),mask_count(1),mask_count(2),crate::vision::onnx_last_error());
        ensure!(
            vm.stats.parsed
                && vm.stats.face_count > 0
                && mask_count(0) > 0
                && vm.stats.skin_pct > 0.1
        );
        let request = match n {
            0 => {
                serde_json::json!({"region":"global","skin_smooth":52,"pore_keep":79,"blemish":82,"dodge_burn":56,"shine":22,"redness":67,"skin_even":60,"eye_enhance":25,"under_eye":32,"fill_light":14})
            }
            1 => {
                serde_json::json!({"region":"global","skin_smooth":28,"pore_keep":90,"dodge_burn":35,"under_eye":48,"eye_enhance":35,"skin_even":32,"redness":18,"fill_light":52})
            }
            _ => {
                serde_json::json!({"region":"global","skin_smooth":40,"shine":62,"pore_keep":78,"skin_even":38,"redness":37,"dodge_burn":32,"under_eye":28,"fill_light":24,"eye_enhance":28})
            }
        };
        let (recipe, _) = apply_adjust(&Recipe::default(), &request, &[])?;
        let dir = root.join("results");
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join(format!("params-{n}.json")),
            serde_json::to_vec_pretty(&request)?,
        )?;
        let render = |recipe: &Recipe| {
            gpu.res.render_offscreen_with_onnx(
                &pic,
                recipe,
                None,
                w,
                h,
                [0., 0., 1., 1.],
                None,
                false,
                Some(&pack),
            )
        };
        let before = render(&Recipe::default())?;
        let after = render(&recipe)?;
        let mut changed = 0usize;
        let mut outside = 0usize;
        let mut outside_changed = 0usize;
        for (i, (a, b)) in before
            .chunks_exact(4)
            .zip(after.chunks_exact(4))
            .enumerate()
        {
            let j = (i % w as usize * vm.width as usize / w as usize
                + i / w as usize * vm.height as usize / h as usize * vm.width as usize)
                * 4;
            if a != b {
                changed += 1;
            }
            if vm.features[j + 3] == 0 && vm.rgba[j + 2] == 0 {
                outside += 1;
                if a != b {
                    outside_changed += 1;
                }
            }
        }
        println!("changed {changed} outside {outside_changed}/{outside}");
        ensure!(changed > 1000 && outside_changed * 20 < outside);
        let mut sheet = image::RgbImage::new(1448, 720);
        for (index, (name, pixels)) in [("before", before), ("after", after)]
            .into_iter()
            .enumerate()
        {
            let rgb =
                image::DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, pixels).unwrap())
                    .into_rgb8();
            rgb.save(dir.join(format!("{name}-{n}.png")))?;
            let side = w.min(h);
            let panel = image::imageops::resize(
                &image::imageops::crop_imm(
                    &rgb,
                    (w - side) / 2,
                    ((h - side) as f32 * 0.38) as u32,
                    side,
                    side,
                )
                .to_image(),
                720,
                720,
                image::imageops::FilterType::Lanczos3,
            );
            image::imageops::replace(&mut sheet, &panel, index as i64 * 728, 0);
        }
        image::imageops::resize(&sheet, 870, 433, image::imageops::FilterType::Lanczos3)
            .save(dir.join(format!("preview-{n}.jpg")))?;
        sheet.save(dir.join(format!("compare-{n}.png")))?;
        pair.push(path);
        pack.depth_model = false;
        pack.seg_model = false;
    }
    Ok(())
}

#[test]
#[ignore = "requires two portrait samples and the face models"]
fn selection_and_export() -> Result<()> {
    use crate::{
        catalog::{import::ImportTask, Catalog, EditActor},
        stack::{self, Mode, Plan},
    };
    use std::{sync::atomic::AtomicBool, time::Duration};
    let fixtures = PathBuf::from(std::env::var_os("PORTRAITLAB_FIXTURES").unwrap());
    let root = fixtures.join(format!("series-{}", uuid::Uuid::new_v4()));
    let sources = root.join("sources");
    std::fs::create_dir_all(&sources)?;
    let mut db = Catalog::open(root.join("db"))?;
    let stop = AtomicBool::new(false);
    let base = image::open(fixtures.join("p1_2048.jpg"))?
        .thumbnail(640, 800)
        .to_rgb8();
    let alt = image::open(fixtures.join("p2_2048.jpg"))?
        .thumbnail(640, 800)
        .to_rgb8();
    let mut pair = image::RgbImage::new(base.width() + alt.width(), 800);
    image::imageops::replace(&mut pair, &base, 0, 0);
    image::imageops::replace(&mut pair, &alt, base.width() as i64, 0);
    pair.save(sources.join("03.png"))?;
    base.save(sources.join("01.png"))?;
    let mut variant = base.clone();
    for (i, p) in variant.pixels_mut().enumerate() {
        for c in 0..3 {
            p[c] = (p[c] as f32 * [0.92, 0.81, 0.72][c] + (i % 5) as f32) as u8;
        }
    }
    variant.save(sources.join("02.png"))?;
    let task = ImportTask::start(db.root_dir.clone(), vec![sources]);
    task.result
        .recv_timeout(Duration::from_secs(10))?
        .map_err(anyhow::Error::msg)?;
    let mut rows = db.list_photos()?;
    ensure!(rows.len() == 3, "Expected three imported photos");
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    let (one, two, group) = (&rows[0], &rows[1], &rows[2]);
    let pack = OnnxPackStatus::scan(&fixtures);
    let gpu = HeadlessGpu::new()?;
    let pair = decode_photo(group.disk_path(), None)?;
    let masks = compute_vision_maps(&pair, Some(&pack));
    println!("Combined photo detected {} faces", masks.stats.face_count);
    ensure!(masks.stats.face_count == 2);
    // Match the editor and AI tool. Detector order must never substitute for
    // binding the actual face, even in this two-person integration test.
    let mut base_recipe = Recipe::default();
    let slot = base_recipe
        .effects
        .bind_face(2, &masks.face_bounds)
        .ok_or_else(|| anyhow::anyhow!("Missing second face"))?;
    let (recipe, _) = apply_adjust(
        &base_recipe,
        &serde_json::json!({"face_id":slot,"fill_light":55,"region":"global","skin_smooth":28}),
        &[],
    )?;
    let render = |r: &Recipe| {
        gpu.res.render_offscreen_with_onnx(
            &pair,
            r,
            None,
            pair.width,
            pair.height,
            [0., 0., 1., 1.],
            None,
            false,
            Some(&pack),
        )
    };
    let original = render(&Recipe::default())?;
    let result = render(&recipe)?;
    let mut diff = [0; 2];
    for (i, (a, b)) in original
        .chunks_exact(4)
        .zip(result.chunks_exact(4))
        .enumerate()
    {
        if a != b {
            diff[(i % pair.width as usize >= base.width() as usize) as usize] += 1;
        }
    }
    println!("Left and right pixel change counts {diff:?}");
    ensure!(diff[0] == 0 && diff[1] > 2000);
    let all = [one.id, two.id, group.id];
    let applied = stack::match_skin(&mut db, one.id, &all, &pack, &stop, "group", EditActor::Ai)?;
    ensure!(applied == vec![two.id]);
    ensure!(db.get_photo(two.id)?.recipe.effects.skin_shift != [0.; 3]);
    ensure!(db.undo_batch("group")?.restored == 1);
    ensure!(db.get_photo(two.id)?.recipe.effects.skin_shift == [0.; 3]);
    println!("Group matched only the second photo, skipped the composite portrait. Undo verified.");
    let mut raw = Vec::new();
    for mode in [Mode::Focus, Mode::Hdr, Mode::Denoise] {
        let row = db.get_photo(one.id)?;
        let plan = Plan::selected(&db, &row, &all[..2], mode)?;
        let mut edited = row.recipe.clone();
        edited.stack = Some(plan);
        let saved = db.save_recipe_for(row.id, row.rev, &edited, "stack", None, EditActor::Ai)?;
        let src = stack::decode(&db, &saved, saved.recipe.stack.as_ref(), None, &stop)?;
        let px = gpu.res.render_offscreen_u16_with_onnx(
            &src,
            &saved.recipe,
            None,
            src.width,
            src.height,
            [0., 0., 1., 1.],
            Some(&pack),
        )?;
        ensure!(px.len() == src.width as usize * src.height as usize * 4);
        ensure!(!raw.contains(&px));
        raw.push(px);
        ensure!(db.undo(one.id)?.recipe.stack.is_none());
        println!("Verified {mode:?} 16-bit GPU render and undo");
    }
    ensure!(stack::decode(&db, one, None, None, &AtomicBool::new(true)).is_err());
    Ok(())
}

#[test]
#[ignore = "requires downloaded models in PORTRAITLAB_DOWNLOAD_TEST and the portrait fixtures"]
fn installed_models() -> Result<()> {
    let models =
        PathBuf::from(std::env::var_os("PORTRAITLAB_DOWNLOAD_TEST").expect("models folder"));
    let fixture = PathBuf::from(std::env::var_os("PORTRAITLAB_FIXTURES").expect("fixture folder"));
    let pack = OnnxPackStatus::scan(models.parent().unwrap());
    ensure!(
        pack.models_dir == models
            && pack.runtime_dll_found
            && pack.portrait
            && pack.clothes
            && pack.seg_model
            && pack.depth_model
    );
    let picture = fixture.join("p1_2048.jpg");
    let photo = decode_photo(&picture, Some(1280))?;
    let vm = compute_vision_maps(&photo, Some(&pack));
    let garments = vm.tone.chunks_exact(4).filter(|p| p[0] > 0).count();
    println!(
        "faces {} clothing pixels {} last error {:?}",
        vm.stats.face_count,
        garments,
        crate::vision::onnx_last_error()
    );
    ensure!(vm.stats.parsed && vm.stats.face_count == 1 && garments > 100);
    let small = image::open(picture)?.thumbnail(196, 196).to_rgb32f();
    let (w, h) = (small.width() as usize, small.height() as usize);
    let image: Vec<_> = small.pixels().map(|p| p.0).collect();
    for (model, multiple) in [("seg.onnx", 32), ("depth.onnx", 14)] {
        let result = pack
            .try_run_rgb_mask_onnx(
                model,
                &image,
                w,
                h,
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
                multiple,
            )
            .ok_or_else(|| anyhow::anyhow!("{} {:?}", model, crate::vision::onnx_last_error()))?;
        ensure!(result.len() == w * h && result.iter().all(|v| v.is_finite()));
        let min = result.iter().copied().fold(f32::INFINITY, f32::min);
        let max = result.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!("{model} {w}x{h}, range {min} to {max}");
        ensure!(max - min > 0.01);
    }
    ensure!(pack.lama_model, "LaMa pending");
    let mut mask = vec![0.; w * h];
    for y in h / 3..h / 3 + 10 {
        for x in w / 3..w / 3 + 10 {
            mask[y * w + x] = 1.;
        }
    }
    let healed = pack
        .try_run_lama_onnx(&image, &mask, w, h)
        .ok_or_else(|| anyhow::anyhow!("LaMa {:?}", crate::vision::onnx_last_error()))?;
    ensure!(healed.len() == w * h && healed.iter().flatten().all(|v| v.is_finite()));
    let delta = healed
        .iter()
        .zip(&image)
        .zip(&mask)
        .filter(|(_, m)| **m > 0.)
        .map(|((a, b), _)| (a[0] - b[0]).abs())
        .sum::<f32>()
        / 100.;
    println!("LaMa masked area red channel mean absolute change {delta}");
    ensure!(delta > 0.001 && delta < 0.95);
    Ok(())
}

#[test]
#[ignore = "isolated process only, invokes permanent shutdown and requires local ONNX files"]
fn model_lifecycle() -> Result<()> {
    use crate::vision::{
        idle_seconds, release_models, resident_models, set_idle_seconds, shutdown_models,
    };
    use std::time::{Duration, Instant};
    let root = PathBuf::from(std::env::var_os("PORTRAITLAB_FIXTURES").unwrap());
    let pack = OnnxPackStatus::scan(&root);
    ensure!(
        pack.portrait
            && pack.clothes
            && pack.seg_model
            && pack.depth_model
            && pack.lama_model
            && pack.runtime_dll_found
    );
    ensure!(resident_models() == Some(Vec::new()) && idle_seconds() == 60);
    let pic = decode_photo(&root.join("p1_2048.jpg"), Some(1024))?;
    let need = pack.for_edit(&Recipe::default(), false);
    ensure!(need.map_bits() == 0);
    compute_vision_maps(&pic, Some(&need));
    ensure!(resident_models() == Some(Vec::new()));
    println!("scan and plain edit: zero sessions");
    let face = pack.for_edit(&Recipe::default(), true);
    let run = || compute_vision_maps(&pic, Some(&face)).stats.face_count;
    set_idle_seconds(2);
    ensure!(
        run() == 1,
        "face reload failed: {:?}",
        crate::vision::onnx_last_error()
    );
    println!("after portrait analysis: {:?}", resident_models());
    ensure!(resident_models() == Some(vec!["face.onnx".into(), "parts.onnx".into()]));
    let start = Instant::now();
    while resident_models() != Some(Vec::new()) && start.elapsed().as_secs() < 6 {
        std::thread::sleep(Duration::from_millis(30));
    }
    ensure!(resident_models() == Some(Vec::new()));
    println!("timed eviction in {:?}", start.elapsed());
    set_idle_seconds(60);
    ensure!(
        run() == 1,
        "face reload failed: {:?}",
        crate::vision::onnx_last_error()
    );
    release_models();
    ensure!(resident_models() == Some(Vec::new()));
    println!("manual release passed");
    set_idle_seconds(0);
    ensure!(run() == 1 && resident_models() == Some(Vec::new()));
    println!("immediate release passed");
    set_idle_seconds(60);
    ensure!(
        run() == 1,
        "face reload failed: {:?}",
        crate::vision::onnx_last_error()
    );
    shutdown_models();
    ensure!(resident_models() == Some(Vec::new()));
    ensure!(run() == 0 && resident_models() == Some(Vec::new()));
    println!("shutdown drained all sessions and prevented reloading");
    Ok(())
}
