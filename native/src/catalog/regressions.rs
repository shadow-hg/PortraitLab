//! Reproducible database, image and recipe fixtures. None of these use the user library.
use super::*;
use crate::{gpu::photo_uv_to_source_uv, image_io::*, recipe::*};
use std::fs;

struct Sandbox(PathBuf);
impl Sandbox {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!("plab-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(root.join("source")).unwrap();
        Self(root)
    }
    fn catalog(&self) -> Result<Catalog> {
        let db = Catalog::open(self.0.join("data"))?;
        for name in ["A.png", "B.png"] {
            image::RgbaImage::from_pixel(64, 40, image::Rgba([70, 90, 115, 255]))
                .save(self.0.join("source").join(name))?;
        }
        db.import_path(&self.0.join("source"))?;
        Ok(db)
    }
}
impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn archive_keeps_history_snapshots_and_copies() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut r = Recipe::default();
    r.tone.exposure = 0.6;
    let a = db.save_recipe(1, 0, &r, "before", None)?;
    let copy = db.create_virtual_copy(1, "second")?;
    db.save_version(1, "snapshot", &r)?;
    db.archive(&[1])?;
    assert!(db.library_items()?.iter().all(|p| p.id != 1));
    assert!(a.disk_path().is_file());
    assert_eq!(db.restore_removed()?, 1);
    assert_eq!(db.get_photo(copy.id)?.parent_id, Some(1));
    assert_eq!(db.list_versions(1)?.len(), 1);
    assert_eq!(db.get_photo(1)?.recipe, r);
    assert!(db
        .save_recipe(1, 0, &Recipe::default(), "stale", None)
        .is_err());
    assert_eq!(db.undo(1)?.recipe.tone.exposure, 0.);
    Ok(())
}

#[test]
fn failed_sidecar_retries_latest_version_and_relink_checks_digest() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let a = db.get_photo(1)?;
    let sidecar = Catalog::sidecar_path(a.disk_path());
    fs::create_dir(&sidecar)?;
    let mut r = Recipe::default();
    r.tone.exposure = 0.75;
    db.save_recipe(1, 0, &r, "edit", None)?;
    assert_eq!(db.pending_sidecars(false), 1);
    fs::remove_dir(&sidecar)?;
    assert_eq!(db.pending_sidecars(true), 0);
    assert_eq!(Catalog::read_sidecar(a.disk_path()).unwrap().0, r);
    let new = tmp.0.join("other");
    fs::create_dir(&new)?;
    fs::write(new.join(&a.name), b"not the same image")?;
    assert!(db.relink_folder(&a.folder, &new).is_err());
    assert_eq!(db.get_photo(1)?.path, a.path);
    db.remember_source(&a.hash, a.disk_path())?;
    fs::rename(a.disk_path(), new.join(&a.name))?;
    assert_eq!(db.relink_folder(&a.folder, &new)?, 1);
    assert_eq!(db.get_photo(1)?.disk_path(), new.join(&a.name));
    Ok(())
}
#[test]
fn recommendations_need_confirmation_and_never_clear_manual_flags() -> Result<()> {
    let tmp = Sandbox::new();
    let db = tmp.catalog()?;
    db.set_flag(1, 1)?;
    for id in [1, 2] {
        db.suggest_cull(&db.get_photo(id)?, 12.0, "synthetic", -1)?;
    }
    assert_eq!(db.get_photo(2)?.flag, 0);
    assert_eq!(db.apply_suggestions(Some(&[1, 2]))?, 1);
    assert_eq!(db.get_photo(1)?.flag, 1);
    assert_eq!(db.get_photo(2)?.flag, -1);
    assert_eq!(db.apply_suggestions(None)?, 1);
    assert_eq!(db.get_photo(2)?.flag, 0);
    db.apply_suggestions(Some(&[2]))?;
    db.set_flag(2, 1)?;
    assert_eq!(db.apply_suggestions(None)?, 0);
    assert_eq!(db.get_photo(2)?.flag, 1);
    Ok(())
}
#[test]
fn legacy_layers_have_stable_ids_and_only_sixteen_enabled() -> Result<()> {
    let mut r = Recipe::default();
    for _ in 0..17 {
        r.layers.push(MaskLayer {
            id: "manual:2".into(),
            enabled: true,
            ..Default::default()
        });
    }
    let r: Recipe = serde_json::from_str(&serde_json::to_string(&r)?)?;
    assert_eq!(r.layers.iter().filter(|l| l.enabled).count(), 16);
    assert_eq!(
        r.layers
            .iter()
            .map(|l| &l.id)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        17
    );
    assert!(apply_manage_mask(
        &r,
        &serde_json::json!({"action":"toggle","maskId":r.layers.last().unwrap().id,"enabled":true}),
        &[]
    )
    .is_err());
    let (r, _, _) = apply_manage_mask(
        &r,
        &serde_json::json!({"action":"delete","maskId":"manual:2"}),
        &[],
    )?;
    assert_eq!(r.layers.len(), 16);
    Ok(())
}
#[test]
fn candidate_rebase_and_reference_preserve_unrelated_edits() {
    let mut base = Recipe::default();
    base.effects.smart_denoise = 35.;
    base.optics.distortion = 22.;
    base.effects.faces.insert(1, Default::default());
    let mut b = base.clone();
    b.tone.exposure = 0.5;
    b.wb.temp = 3700.;
    let mut live = base.clone();
    live.wb.temp = 6700.;
    live.inpaint_strokes.push(BrushStroke {
        filled: false,
        radius: 0.02,
        erase: false,
        points: vec![[0.5, 0.5]],
    });
    live.layers.push(MaskLayer {
        id: "manual".into(),
        ..Default::default()
    });
    let result = rebase_candidate(&base, &b, &live, &[]);
    assert_eq!(result.wb.temp, 6700.);
    assert_eq!(result.tone.exposure, 0.5);
    let next = reference_match(&result, &Recipe::default(), &[]);
    assert_eq!(next.optics, live.optics);
    assert_eq!(next.effects, live.effects);
    assert_eq!(next.layers, live.layers);
    assert_eq!(next.inpaint_strokes, live.inpaint_strokes);
    assert!(apply_style_from(&base, &live, &[], &[])
        .inpaint_strokes
        .is_empty());
}

#[test]
fn missing_or_ambiguous_person_cannot_receive_another_persons_light() {
    let left = [0.1, 0.1, 0.3, 0.3];
    let right = [0.6, 0.2, 0.8, 0.4];
    let mut r = Recipe::default();
    let slot = r.effects.bind_face(2, &[left, right]).unwrap();
    r.effects.faces.insert(
        slot,
        Portrait {
            fill_light: 25.,
            ..Default::default()
        },
    );
    assert_eq!(r.resolved_faces(&[right]).effects.faces[&1].fill_light, 25.);
    assert!(r.resolved_faces(&[left]).effects.faces.is_empty());
    assert!(r.resolved_faces(&[right, right]).effects.faces.is_empty());
    r.geometry.flip_h = true;
    r.geometry.turn = 1;
    assert_eq!(
        r.resolved_faces(&[left, right]).effects.faces[&2].fill_light,
        25.
    );
}

#[test]
fn optical_mapping_and_circular_brush_are_in_pixel_space() {
    let mut r = Recipe::default();
    r.optics.distortion = 22.;
    let pt = photo_uv_to_source_uv([0.8, 0.5], &r, 6000, 4000);
    assert!((pt[0] * 6000. - 4727.).abs() < 1.);
    for aspect in [1.5, 2. / 3.] {
        let b = BrushStroke {
            radius: 0.05,
            points: vec![[0.5, 0.5]],
            erase: false,
            filled: false,
        };
        let m = aspect_mask(&[b], 600, aspect);
        let w = (0..600).filter(|x| m[300 * 600 + x] > 3).count() as f32 * aspect;
        let h = (0..600).filter(|y| m[y * 600 + 300] > 3).count() as f32;
        assert!((w / h - 1.).abs() < 0.06);
    }
}
#[test]
fn native_rgb16_and_rebuilt_exif_roundtrip() -> Result<()> {
    let tmp = Sandbox::new();
    let pixels: Vec<u16> = (0..4096u32)
        .flat_map(|n| [(n * 16) as u16, (n * 18973) as u16, 255, 65535])
        .collect();
    for orientation in 1..=8 {
        let mut exif = hex::decode("49492a0008000000010012010300010000000600000000000000")?;
        exif[18] = orientation;
        let path = tmp.0.join(format!("img{orientation}.png"));
        export_atomic_highbit(&[], Some(&pixels), 128, 32, &path, "PNG", 95, Some(&exif))?;
        let rgb = image::open(&path)?.to_rgb16();
        for (p, q) in rgb.pixels().zip(pixels.chunks_exact(4)) {
            assert_eq!(&p.0, &q[..3]);
        }
        let jpg = tmp.0.join(format!("img{orientation}.jpg"));
        export_atomic_highbit(
            &[120; 64 * 96 * 4],
            None,
            64,
            96,
            &jpg,
            "JPEG",
            95,
            Some(&exif),
        )?;
        assert_eq!(read_exif(&jpg).orientation, 1);
        let decoded = decode_photo(&jpg, None)?;
        assert_eq!((decoded.width, decoded.height), (64, 96));
    }
    assert!(!watermark_supported("摄影"));
    assert!(watermark_supported("© PortraitLab 2026"));
    Ok(())
}

#[test]
fn signed_depth_haze_uses_the_same_model() {
    let mut pack = crate::vision::OnnxPackStatus::default();
    pack.runtime_dll_found = true;
    pack.depth_model = true;
    for value in [-30., 0., 30.] {
        let mut r = Recipe::default();
        r.effects.depth_haze = value;
        assert_eq!(pack.for_edit(&r, false).depth_model, value != 0.);
    }
}

// Exercise the real worker and protocol adapter with a loopback service, without a model key.
#[test]
fn tool_batches_require_scope_permission_completion_and_review() -> Result<()> {
    use crate::{
        gpu::HeadlessGpu,
        harness::{
            pi::{Mode, Policy},
            spawn_harness, HarnessEvent, HarnessRequest,
        },
        llm::ProviderConfig,
    };
    use serde_json::{json, Value};
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicBool, Ordering},
            Mutex,
        },
        time::Duration,
    };
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}/v1", listener.local_addr()?);
    listener.set_nonblocking(true)?;
    let stop = Arc::new(AtomicBool::new(false));
    let done = stop.clone();
    let leaked = Arc::new(AtomicBool::new(false));
    let path_in_prompt = leaked.clone();
    let server = std::thread::spawn(move || -> Result<()> {
        let mut counts = HashMap::new();
        while !done.load(Ordering::Acquire) {
            let Ok((mut socket, _)) = listener.accept() else {
                std::thread::sleep(Duration::from_millis(4));
                continue;
            };
            socket.set_read_timeout(Some(Duration::from_secs(10)))?;
            let mut reader = BufReader::new(&socket);
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line)?;
                if line.trim().is_empty() {
                    break;
                }
                if let Some((k, v)) = line.split_once(':') {
                    if k.eq_ignore_ascii_case("Content-Length") {
                        length = v.trim().parse()?;
                    }
                }
            }
            let mut bytes = vec![0; length];
            reader.read_exact(&mut bytes)?;
            let req: Value = serde_json::from_slice(&bytes)?;
            let model = req["model"].as_str().unwrap();
            let n = counts.entry(model.to_owned()).or_insert(0);
            *n += 1;
            if req["messages"].to_string().contains("plab-") {
                path_in_prompt.store(true, Ordering::Release);
            }
            if model == "inspect" && *n == 2 {
                let parts = req["messages"].as_array().unwrap().last().unwrap()["content"]
                    .as_array()
                    .unwrap();
                let images: Vec<_> = parts.iter().filter(|p| p["type"] == "image_url").collect();
                assert_eq!(images.len(), 2);
                let url = images[0]["image_url"]["url"].as_str().unwrap();
                use base64::Engine;
                let jpeg = base64::engine::general_purpose::STANDARD
                    .decode(url.split_once(',').unwrap().1)?;
                let preview = image::load_from_memory(&jpeg)?;
                assert!(
                    preview.width() > 2 * preview.height(),
                    "full before/after was lost"
                );
            }
            let mut calls = vec![];
            let mut call = |name: &str, args: Value| {
                calls.push(json!({"type":"function","id":format!("c{}",calls.len()),"function":{"name":name,"arguments":args.to_string()}}));
            };
            if *n == 1 {
                if matches!(model, "missing" | "protected" | "scope") {
                    call("open_photo", json!({"photoId":2}));
                }
                if model == "invalid" {
                    call("adjust", json!({"exposure":1}));
                } else {
                    call("adjust", json!({"region":"global","exposure":1}));
                }
                if model == "inspect" {
                    for x in [0.1, 0.5] {
                        call("inspect_region", json!({"x":x,"y":0.1,"w":0.3,"h":0.4}));
                    }
                }
                if matches!(model, "missing" | "protected" | "scope") {
                    call("commit_photo", json!({}));
                }
            }
            let terminal = match (model, *n) {
                ("truncated", 1) | ("length", 2) => "length",
                ("filtered", 2) => "content_filter",
                (_, 1) => "tool_calls",
                _ => "stop",
            };
            let msg = if *n == 1 {
                Value::Null
            } else if model == "empty" {
                json!("")
            } else {
                json!("review")
            };
            let (ct, body) = if model == "eof" && *n == 2 {
                (
                    "text/event-stream",
                    format!(
                        "data: {}\n\n",
                        json!({"choices":[{"delta":{"content":"partial"}}]})
                    ),
                )
            } else {
                ("application/json",json!({"choices":[{"message":{"role":"assistant","content":msg,"tool_calls":calls},"finish_reason":terminal}]}).to_string())
            };
            write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len())?;
        }
        Ok(())
    });
    let gpu = HeadlessGpu::new()?;
    for model in [
        "apply",
        "inspect",
        "preview",
        "advice",
        "scope",
        "missing",
        "protected",
        "invalid",
        "filtered",
        "truncated",
        "length",
        "eof",
        "empty",
    ] {
        let tmp = Sandbox::new();
        let db = tmp.catalog()?;
        if model == "missing" {
            fs::remove_file(db.get_photo(2)?.disk_path())?;
        }
        if model == "protected" {
            db.set_meta(2, None, None, None, Some("已确认"))?;
        }
        let rx = spawn_harness(HarnessRequest {
            policy: Policy {
                mode: if model == "preview" {
                    Mode::Preview
                } else {
                    Mode::Apply
                },
                ..Default::default()
            },
            scope: db
                .list_photos()?
                .into_iter()
                .filter(|p| model != "scope" || p.id == 1)
                .map(|p| (p.id, (p.hash, p.rev)))
                .collect(),
            catalog_root: db.root_dir.clone(),
            shared_gpu: Some((gpu.res.device.clone(), gpu.res.queue.clone())),
            cfg: ProviderConfig {
                enabled: true,
                url: url.clone(),
                model: model.into(),
                ..Default::default()
            },
            api_key: "local".into(),
            start_photo_id: 1,
            selected_ids: vec![1],
            user_prompt: if model == "advice" {
                "请只点评，不要修改".into()
            } else {
                "调整曝光".into()
            },
            reference_path: None,
            roi_hint: None,
            prior_chat: vec![],
            max_turns: 2,
            workspace_mode: model != "advice",
            custom_skill: String::new(),
            stop_flag: Arc::new(AtomicBool::new(false)),
            steer_queue: Arc::new(Mutex::new(Vec::new())),
        });
        let events: Vec<_> = rx.into_iter().collect();
        let expected = if matches!(model, "apply" | "inspect") {
            1.
        } else {
            0.
        };
        assert_eq!(db.get_photo(1)?.recipe.tone.exposure, expected, "{model}");
        assert_eq!(db.get_photo(2)?.recipe.tone.exposure, 0., "{model}");
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, HarnessEvent::Committed { .. }))
                .count(),
            expected as usize,
            "{model}"
        );
        if model == "preview" {
            assert!(events
                .iter()
                .any(|e| matches!(e, HarnessEvent::Preview { .. })));
        }
        if matches!(model, "advice" | "truncated" | "invalid") {
            assert!(!events
                .iter()
                .any(|e| matches!(e, HarnessEvent::Preview { .. })));
        }
    }
    stop.store(true, Ordering::Release);
    server.join().unwrap()?;
    assert!(!leaked.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn bad_metadata_is_atomic_and_refresh_cannot_rebase_a_stale_ai_edit() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut draft = db.get_photo(1)?;
    let sidecar = PathBuf::from(format!("{}.plab.json", draft.path));
    let old = fs::read(&sidecar).ok();
    assert!(db
        .set_meta_for(
            1,
            Some(4),
            Some("client"),
            None,
            Some("待复核"),
            EditActor::Ai
        )
        .is_err());
    let unchanged = db.get_photo(1)?;
    assert_eq!((unchanged.stars, unchanged.tags), (0, String::new()));
    assert_eq!(old, fs::read(&sidecar).ok());

    let mut manual = draft.recipe.clone();
    manual.geometry.turn = 1;
    db.save_recipe(1, draft.rev, &manual, "turn", None)?;
    draft.recipe.tone.exposure = 0.5;
    let row = db.set_meta_for(1, Some(4), None, None, None, EditActor::Ai)?;
    draft.refresh_metadata(&row);
    assert_eq!(draft.stars, 4);
    assert!(db
        .save_recipe_for(1, draft.rev, &draft.recipe, "stale", None, EditActor::Ai)
        .is_err());
    assert_eq!(db.get_photo(1)?.recipe, manual);
    Ok(())
}

#[test]
fn overlapping_batches_undo_in_reverse_order_without_crossing_manual_edits() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut r = Recipe::default();
    for id in [1, 2] {
        r.tone.exposure = 0.5;
        db.save_recipe(id, 0, &r, "A", Some("a"))?;
        r.tone.exposure = 1.;
        db.save_recipe(id, 1, &r, "B", Some("b"))?;
    }
    r.geometry.turn = 1;
    db.save_recipe(2, 2, &r, "rotate", None)?;
    let b = db.undo_batch("b")?;
    assert_eq!((b.restored, b.skipped), (1, 1));
    assert_eq!(db.get_photo(1)?.recipe.tone.exposure, 0.5);
    assert_eq!(db.latest_batch_id().as_deref(), Some("a"));
    let a = db.undo_batch("a")?;
    assert_eq!((a.restored, a.skipped), (1, 1));
    assert_eq!(db.get_photo(1)?.recipe, Recipe::default());
    assert_eq!(db.get_photo(2)?.recipe, r);
    assert!(db.latest_batch_id().is_none());
    Ok(())
}

#[test]
fn manual_edit_inside_one_batch_survives_undo() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut r = Recipe::default();
    r.tone.exposure = 0.5;
    db.save_recipe(1, 0, &r, "A", Some("a"))?;
    r.geometry.turn = 1;
    db.save_recipe(1, 1, &r, "manual", None)?;
    let mut next = r.clone();
    next.tone.exposure = 1.;
    db.save_recipe(1, 2, &next, "A2", Some("a"))?;
    assert_eq!(db.undo_batch("a")?.restored, 1);
    assert_eq!(db.get_photo(1)?.recipe, r);
    Ok(())
}

#[test]
fn replacing_source_invalidates_queued_work_and_virtual_copies() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let old = db.get_photo(1)?;
    let copy = db.create_virtual_copy(1, "copy")?;
    db.suggest_cull(&old, 8., "old", -1)?;
    image::RgbImage::from_pixel(500, 100, image::Rgb([180, 180, 180])).save(old.disk_path())?;
    assert!(db.verify_source(&old).is_err());
    db.import_path(&tmp.0.join("source"))?;
    let row = db.get_photo(1)?;
    assert_ne!(row.hash, old.hash);
    assert_ne!(row.rev, old.rev);
    assert_ne!(db.get_photo(copy.id)?.rev, copy.rev);
    assert!(db.suggest_cull(&old, 9., "old", -1).is_err());
    assert!(db
        .save_recipe(1, old.rev, &old.recipe, "stale", None)
        .is_err());
    assert!(db.get_photo(1)?.cull_note.is_empty());
    db.suggest_cull(&row, 3., "new", 1)?;
    db.apply_suggestions(Some(&[1]))?;
    assert_eq!(db.get_photo(1)?.flag, 1);
    Ok(())
}

#[test]
fn relinking_identical_sources_preserves_a_stack_but_replacements_do_not() -> Result<()> {
    use crate::stack::{self, Mode, Plan};
    let tmp = Sandbox::new();
    let db = tmp.catalog()?;
    let p = db.get_photo(1)?;
    let plan = Plan::selected(&db, &p, &[1, 2], Mode::Denoise)?;
    let next = tmp.0.join("new");
    fs::create_dir(&next)?;
    for file in ["A.png", "B.png"] {
        fs::copy(tmp.0.join("source").join(file), next.join(file))?;
    }
    assert_eq!(db.relink_folder(&p.folder, &next)?, 2);
    let now = db.get_photo(1)?;
    let decode = || stack::decode(&db, &now, Some(&plan), None, &false.into());
    assert_eq!(decode()?.width, 64);
    image::RgbImage::new(80, 60).save(db.get_photo(2)?.disk_path())?;
    assert!(decode().is_err());
    Ok(())
}

#[test]
fn local_points_follow_the_subject_when_either_section_is_locked() -> Result<()> {
    let mut current = Recipe::default();
    let point = [0.25, 0.625];
    current.layers.push(MaskLayer {
        center: point,
        ..Default::default()
    });
    for turn in 0..4 {
        for h in [false, true] {
            for v in [false, true] {
                let args = serde_json::json!({"turn":turn,"flipH":h,"flipV":v});
                let (changed, _) = apply_compose(&current, &args, &[])?;
                for r in [
                    &changed,
                    &merge_preserving_locks(&current, &changed, &["layers".into()]),
                    &merge_preserving_locks(&current, &changed, &["crop".into()]),
                ] {
                    let src = photo_uv_to_source_uv(r.layers[0].center, r, 640, 480);
                    assert!(
                        (src[0] - point[0]).abs() < 1e-5 && (src[1] - point[1]).abs() < 1e-5,
                        "{args} => {src:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn jpeg_and_png_exports_rebuild_only_public_exif_after_crop() -> Result<()> {
    use exif::{experimental::Writer, Field, In, Tag, Value};
    let tmp = Sandbox::new();
    let fields = [
        (Tag::Model, "Studio camera"),
        (Tag::GPSLatitudeRef, "N"),
        (Tag::BodySerialNumber, "private-body-658"),
        (Tag::LensSerialNumber, "private-lens-543"),
    ]
    .map(|(tag, s)| Field {
        tag,
        ifd_num: In::PRIMARY,
        value: Value::Ascii(vec![s.as_bytes().to_vec()]),
    });
    let mut writer = Writer::new();
    for f in &fields {
        writer.push_field(f);
    }
    let preview = encode_jpeg_bytes(&[80; 32 * 32 * 4], 32, 32, 90)?;
    writer.set_jpeg(&preview, In::THUMBNAIL);
    let mut buf = std::io::Cursor::new(Vec::new());
    writer.write(&mut buf, true)?;
    let before = buf.into_inner();
    let source = exif::Reader::new().read_raw(before.clone())?;
    assert!(source.get_field(Tag::GPSLatitudeRef, In::PRIMARY).is_some());
    assert!(source
        .get_field(Tag::JPEGInterchangeFormat, In::THUMBNAIL)
        .is_some());
    for format in ["JPEG", "PNG"] {
        let dest = tmp.0.join(format!("delivery.{format}"));
        export_atomic_highbit(
            &[140; 48 * 24 * 4],
            None,
            48,
            24,
            &dest,
            format,
            95,
            Some(&before),
        )?;
        let raw = extract_raw_exif(&dest).unwrap();
        assert!(!raw.windows(preview.len()).any(|p| p == preview));
        assert!(!raw.windows(8).any(|s| s == b"private-"));
        let tags = exif::Reader::new().read_raw(raw)?;
        for tag in [
            Tag::GPSLatitudeRef,
            Tag::BodySerialNumber,
            Tag::LensSerialNumber,
        ] {
            assert!(tags.get_field(tag, In::PRIMARY).is_none());
        }
        assert!(tags.fields().all(|f| f.ifd_num == In::PRIMARY));
        assert!(tags.get_field(Tag::Model, In::PRIMARY).is_some());
        assert_eq!(
            tags.get_field(Tag::PixelXDimension, In::PRIMARY)
                .unwrap()
                .value
                .get_uint(0),
            Some(48)
        );
        assert_eq!(
            tags.get_field(Tag::PixelYDimension, In::PRIMARY)
                .unwrap()
                .value
                .get_uint(0),
            Some(24)
        );
    }
    Ok(())
}

#[test]
fn locking_a_section_before_batch_undo_preserves_the_entire_current_version() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut r = Recipe::default();
    r.tone.exposure = 1.;
    r.color.vibrance = 15.;
    let edited = db.save_recipe(1, 0, &r, "style", Some("locked"))?;
    db.toggle_lock(1, "tone")?;
    let result = db.undo_batch("locked")?;
    assert_eq!((result.restored, result.skipped), (0, 1));
    assert_eq!(db.get_photo(1)?.rev, edited.rev);
    assert_eq!(db.get_photo(1)?.recipe, r);
    Ok(())
}

#[test]
fn undo_on_a_replacement_cannot_reactivate_a_batch_from_the_old_file() -> Result<()> {
    let tmp = Sandbox::new();
    let mut db = tmp.catalog()?;
    let mut r = Recipe::default();
    r.tone.exposure = 0.5;
    let old = db.save_recipe(1, 0, &r, "old", Some("old"))?;
    image::RgbImage::new(77, 33).save(old.disk_path())?;
    db.import_path(&tmp.0.join("source"))?;
    let now = db.get_photo(1)?;
    r.tone.exposure = 0.8;
    db.save_recipe(1, now.rev, &r, "new", Some("new"))?;
    assert_eq!(db.undo_batch("new")?.restored, 1);
    assert!(db.latest_batch_id().is_none());
    assert_eq!(db.undo_batch("old")?.restored, 0);
    assert_eq!(db.get_photo(1)?.recipe, now.recipe);
    Ok(())
}
