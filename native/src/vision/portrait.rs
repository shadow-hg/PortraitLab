//! Face detection, per-face parsing and clothing masks in original image coordinates.
use super::*;
use crate::recipe::FACE_LIMIT;
use anyhow::{ensure, Result};

#[derive(Clone, Debug)]
struct Face {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    score: f32,
    eyes: [[f32; 2]; 2],
}
impl Face {
    fn overlaps(&self, b: &Self) -> bool {
        let intersection = ((self.x + self.w).min(b.x + b.w) - self.x.max(b.x)).max(0.0)
            * ((self.y + self.h).min(b.y + b.h) - self.y.max(b.y)).max(0.0);
        intersection > 0.30 * (self.w * self.h + b.w * b.h - intersection)
    }
    fn square(&self) -> [f32; 4] {
        let d = self.w.max(self.h) * 1.53;
        [
            self.x + self.w * 0.5 - d * 0.5,
            self.y + self.h * 0.46 - d * 0.5,
            d,
            d,
        ]
    }
}
// Pixel coordinates with black letterbox. Detection uses BGR in 0..255,
// the two parsers use RGB with ImageNet normalization.
fn tensor(src: &DecodedImage, rect: [f32; 4], n: usize, detector: bool, gain: f32) -> Vec<f32> {
    let mut out = vec![0.; 3 * n * n];
    for y in 0..n {
        let sy = (rect[1] + (y as f32 + 0.5) * rect[3] / n as f32).floor() as i32;
        if sy < 0 || sy >= src.height as i32 {
            continue;
        }
        for x in 0..n {
            let sx = (rect[0] + (x as f32 + 0.5) * rect[2] / n as f32).floor() as i32;
            if sx < 0 || sx >= src.width as i32 {
                continue;
            }
            let idx = 4 * (sy as usize * src.width as usize + sx as usize);
            for c in 0..3 {
                let v = linear_to_srgb(f16::from_bits(src.rgba16f[idx + c]).to_f32() * gain)
                    .clamp(0., 1.);
                let (band, f) = if detector {
                    (2 - c, v * 255.)
                } else {
                    (c, (v - [0.485, 0.456, 0.406][c]) / [0.229, 0.224, 0.225][c])
                };
                out[band * n * n + y * n + x] = f;
            }
        }
    }
    out
}

fn run<T>(
    pack: &OnnxPackStatus,
    name: &str,
    image: Vec<f32>,
    n: usize,
    decode: impl FnOnce(&ort::session::SessionOutputs<'_>) -> Result<T>,
) -> Result<T> {
    let result = (|| {
        let dll = pack
            .resolve_dll_path()
            .ok_or_else(|| anyhow::anyhow!("尚未安装推理运行库"))?;
        let path=pack.models_dir.join(name);
        let mut inference=lifecycle::enter(&path).map_err(anyhow::Error::msg)?;
        let session = OnnxPackStatus::ensure_session(&mut inference.guard, &dll, &path)
            .map_err(anyhow::Error::msg)?;
        let input = ort::value::Tensor::<f32>::from_array(([1, 3, n, n], image))?;
        let output = session.run(ort::inputs![input])?;
        decode(&output)
    })();
    pack.record_run(name, result.is_ok());
    result
}

fn detect(src: &DecodedImage, pack: &OnnxPackStatus, gain: f32) -> Result<Vec<Face>> {
    let side = src.width.max(src.height) as f32;
    let rect = [
        (src.width as f32 - side) * 0.5,
        (src.height as f32 - side) * 0.5,
        side,
        side,
    ];
    run(
        pack,
        "face.onnx",
        tensor(src, rect, 640, true, gain),
        640,
        |out| {
            let mut candidates = Vec::new();
            for stride in [8, 16, 32] {
                let field = |key: &str| -> Result<&[f32]> {
                    let name = format!("{key}_{stride}");
                    Ok(out
                        .get(&name)
                        .ok_or_else(|| anyhow::anyhow!("缺少 YuNet 输出 {name}"))?
                        .try_extract_tensor::<f32>()?
                        .1)
                };
                let (cls, obj, boxes, kps) =
                    (field("cls")?, field("obj")?, field("bbox")?, field("kps")?);
                let cols = 640 / stride;
                let n = cols * cols;
                ensure!(
                    cls.len() == n && obj.len() == n && boxes.len() == n * 4 && kps.len() == n * 10,
                    "人脸检测模型形状不匹配"
                );
                let scale = stride as f32 * side / 640.;
                for i in 0..n {
                    let score = (cls[i].clamp(0., 1.) * obj[i].clamp(0., 1.)).sqrt();
                    if !score.is_finite() || score < 0.65 {
                        continue;
                    }
                    let x = rect[0] + (i % cols) as f32 * scale;
                    let y = rect[1] + (i / cols) as f32 * scale;
                    let (w, h) = (
                        scale * boxes[4 * i + 2].exp(),
                        scale * boxes[4 * i + 3].exp(),
                    );
                    if w < 16. || h < 16. || w > side * 1.8 || h > side * 1.8 {
                        continue;
                    }
                    candidates.push(Face {
                        x: x + boxes[i * 4] * scale - w * 0.5,
                        y: y + boxes[i * 4 + 1] * scale - h * 0.5,
                        w,
                        h,
                        score,
                        eyes: std::array::from_fn(|j| {
                            [
                                x + kps[10 * i + j * 2] * scale,
                                y + kps[10 * i + j * 2 + 1] * scale,
                            ]
                        }),
                    });
                }
            }
            candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut faces = Vec::<Face>::new();
            for f in candidates {
                if !faces.iter().any(|v| v.overlaps(&f)) {
                    faces.push(f);
                }
                if faces.len() >= FACE_LIMIT {
                    break;
                }
            }
            faces.sort_by(|a, b| (a.x + a.w * 0.5).total_cmp(&(b.x + b.w * 0.5)));
            Ok(faces)
        },
    )
}

struct Labels {
    pixels: Vec<u8>,
    w: usize,
    h: usize,
}
impl Labels {
    fn at(&self, x: f32, y: f32) -> u8 {
        if !(0.0..1.0).contains(&x) || !(0.0..1.0).contains(&y) {
            return 0;
        }
        self.pixels[(y * self.h as f32) as usize * self.w + (x * self.w as f32) as usize]
    }
}
fn parse(
    src: &DecodedImage,
    pack: &OnnxPackStatus,
    rect: [f32; 4],
    gain: f32,
    human: bool,
) -> Result<Labels> {
    run(
        pack,
        if human { "human.onnx" } else { "parts.onnx" },
        tensor(src, rect, 512, false, gain),
        512,
        |out| {
            let (shape, data) = out[0].try_extract_tensor::<f32>()?;
            ensure!(
                shape.len() == 4
                    && shape[0] == 1
                    && shape[1] == if human { 18 } else { 19 }
                    && shape[2] > 0
                    && shape[3] > 0,
                "分区模型输出形状不匹配"
            );
            let (h, w) = (shape[2] as usize, shape[3] as usize);
            let mut pixels = vec![0; h * w];
            let mut scores = vec![f32::NEG_INFINITY; h * w];
            for (label, plane) in data.chunks_exact(w * h).enumerate() {
                for (i, &value) in plane.iter().enumerate() {
                    if value > scores[i] {
                        scores[i] = value;
                        pixels[i] = label as u8
                    }
                }
            }
            Ok(Labels { pixels, w, h })
        },
    )
}

pub(super) fn refine(
    vm: &mut VisionMaps,
    src: &DecodedImage,
    pack: &OnnxPackStatus,
    gain: f32,
) -> Result<()> {
    let (sw, sh) = (src.width as f32, src.height as f32);
    // A failed clothing model must not discard successfully parsed faces (or vice versa).
    let mut failure = None;
    let mut people = Vec::new();
    if pack.portrait {
        let detected = detect(src, pack, gain).and_then(|faces| {
            for f in faces {
                let rect = f.square();
                let labels = parse(src, pack, rect, gain, false)?;
                people.push((f, rect, labels));
            }
            Ok(())
        });
        if let Err(err) = detected {
            people.clear();
            failure = Some(err);
        } else {
            vm.face_bounds = people.iter().map(|(f, _, _)| {
                [f.x / sw, f.y / sh, (f.x + f.w) / sw, (f.y + f.h) / sh]
            }).collect();
            vm.stats.face_count = people.len() as u8;
            vm.stats.parsed = true;
        }
    }
    let clothes = if pack.clothes {
        match parse(src, pack, [0., 0., sw, sh], gain, true) {
            Ok(labels) => Some(labels),
            Err(err) => { failure = Some(err); None }
        }
    } else { None };
    vm.clothes_parsed = clothes.is_some();
    if !vm.stats.parsed && !vm.clothes_parsed {
        return failure.map_or(Ok(()),Err);
    }
    let scale = (1280. / sw.max(sh)).min(1.);
    let (w, h) = (
        ((sw * scale).round() as usize).max(1),
        ((sh * scale).round() as usize).max(1),
    );
    let mut sem = vec![0u8; w * h * 4];
    // Features: eye, inner mouth, under-eye, person id. Tone: fabric, skin L, a+0.5, b+0.5.
    let mut features = vec![0u8; w * h * 4];
    let mut tone = vec![0u8; w * h * 4];
    let mut totals = [[0.0f64; 5]; FACE_LIMIT + 1];
    let up: Vec<Vec<f32>> = (0..4)
        .map(|c| {
            let src: Vec<_> = vm.rgba.chunks_exact(4).map(|p| p[c] as f32).collect();
            bilinear_resize_plane(&src, vm.width as usize, vm.height as usize, w, h)
        })
        .collect();
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let i = y * w + x;
            let j = 4 * i;
            for c in 0..4 {
                sem[j + c] = up[c][i].round() as u8;
            }
            let body = clothes.as_ref().map_or(0, |m| m.at(u, v));
            if matches!(body, 4..=7 | 17) {
                tone[j] = 255;
            }
            if !vm.stats.parsed {
                continue;
            }
            let (px, py) = (u * sw, v * sh);
            sem[j + 2] = 0;
            let mut person = 0;
            for (k, (face, rect, labels)) in people.iter().enumerate() {
                let label = labels.at((px - rect[0]) / rect[2], (py - rect[1]) / rect[3]);
                if !matches!(label, 1 | 4 | 5 | 7 | 8 | 10 | 11 | 14) {
                    continue;
                }
                person = k + 1;
                if matches!(label, 4 | 5) {
                    features[j] = 255;
                } else if label == 11 {
                    features[j + 1] = 255;
                } else {
                    sem[j + 2] = if label == 14 { 190 } else { 255 };
                    for eye in &face.eyes {
                        let dx = (px - eye[0]) / (0.16 * face.w);
                        let dy = (py - eye[1] - 0.083 * face.h) / (0.067 * face.h);
                        let falloff = (1. - dx * dx - dy * dy).max(0.);
                        features[j + 2] = features[j + 2].max((falloff * 255.) as u8);
                    }
                }
                tone[j] = 0;
                break;
            }
            if person == 0 && people.len() == 1 && matches!(body, 12..=15) {
                person = 1;
                sem[j + 2] = 185;
            }
            if person == 0 {
                continue;
            }
            features[j + 3] = person as u8;
            if sem[j + 2] == 255 {
                let idx = 4
                    * ((py as usize).min(src.height as usize - 1) * src.width as usize
                        + (px as usize).min(src.width as usize - 1));
                let c = |k: usize| f16::from_bits(src.rgba16f[idx + k]).to_f32().clamp(0., 1.);
                let lab = linear_rgb_to_oklab(c(0), c(1), c(2));
                if lab[0] > 0.14 && lab[0] < 0.97 {
                    let t = &mut totals[person];
                    for k in 0..3 {
                        t[k] += lab[k] as f64;
                    }
                    t[3] += 1.;
                    t[4] += linear_to_srgb(0.2126 * c(0) + 0.7152 * c(1) + 0.0722 * c(2)) as f64;
                }
            }
        }
    }
    if vm.stats.parsed {
        let mut avg = [0.0; 5];
        for t in &totals {
            for k in 0..5 {
                avg[k] += t[k];
            }
        }
        let count = avg[3].max(1.);
        vm.stats.skin_luma = (avg[4] / count) as f32;
        vm.stats.skin_pct = (100. * avg[3] / (w * h) as f64) as f32;
        vm.stats.skin_lab = std::array::from_fn(|k| (avg[k] / count) as f32);
        for (p, feat) in tone.chunks_exact_mut(4).zip(features.chunks_exact(4)) {
            let t = &totals[feat[3] as usize];
            if t[3] > 0. {
                for k in 0..3 {
                    p[k + 1] = ((t[k] / t[3] + if k == 0 { 0. } else { 0.5 }) * 255.).round() as u8;
                }
            }
        }
    }
    // Feather inward, leaving protected lips, brows, glasses and hair unmodified.
    for (plane, c) in [(&mut sem, 2), (&mut tone, 0)] {
        if c == 2 && !vm.stats.parsed {
            continue;
        }
        let values: Vec<f32> = plane.chunks_exact(4).map(|pixel| pixel[c] as f32).collect();
        let radius = (w.max(h) / 90).clamp(2, 15);
        let avg = box_blur_f32(&values, w, h, radius);
        for (i, p) in plane.chunks_exact_mut(4).enumerate() {
            let u = ((avg[i] - 120.) / 118.).clamp(0., 1.);
            p[c] = (p[c] as f32 * u * u * (3. - 2. * u)) as u8;
        }
    }
    vm.width = w as u32;
    vm.height = h as u32;
    vm.rgba = sem;
    vm.features = features;
    vm.tone = tone;
    failure.map_or(Ok(()),Err)
}
