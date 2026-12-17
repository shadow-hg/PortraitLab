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
        db.suggest_cull(id, 12.0, "synthetic", -1)?;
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
            scope_ids: if model == "scope" {
                vec![1]
            } else {
                vec![1, 2]
            },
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
        let expected = if model == "apply" { 1. } else { 0. };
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
