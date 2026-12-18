//! Non-destructive multi-frame processing. A plan references catalog IDs and
//! file signatures, never arbitrary paths from an assistant or an imported sidecar.
use crate::{
    catalog::{Catalog, EditActor, PhotoRecord},
    image_io::{decode_photo, DecodedImage},
    vision::{compute_vision_maps, OnnxPackStatus},
};
use anyhow::{bail, ensure, Result};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Focus,
    Hdr,
    Denoise,
}
impl Mode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Focus => "景深合成",
            Self::Hdr => "HDR 曝光融合",
            Self::Denoise => "多帧降噪",
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Plan {
    pub mode: Mode,
    pub base: String,
    pub frames: Vec<(i64, String)>,
}
impl Plan {
    pub fn selected(cat: &Catalog, base: &PhotoRecord, ids: &[i64], mode: Mode) -> Result<Self> {
        ensure!(
            ids.contains(&base.id) && (2..=32).contains(&ids.len()),
            "请选择同一场景的 2–32 张照片，包含当前照片"
        );
        let mut frames = Vec::new();
        let mut paths = std::collections::HashSet::from([base.disk_path().to_owned()]);
        for &id in ids {
            if id == base.id {
                continue;
            }
            let p = cat.get_photo(id)?;
            ensure!(
                paths.insert(p.disk_path().to_owned()),
                "请勿重复选择同一原片的虚拟副本"
            );
            frames.push((id, p.hash));
        }
        ensure!(!frames.is_empty(), "缺少合成来源");
        Ok(Self {
            mode,
            base: base.hash.clone(),
            frames,
        })
    }
}
fn check(stop: &AtomicBool) -> Result<()> {
    ensure!(!stop.load(Ordering::Relaxed), "操作已取消");
    Ok(())
}

fn pixel(pic: &DecodedImage, i: usize) -> [f32; 3] {
    std::array::from_fn(|c| f16::from_bits(pic.rgba16f[4 * i + c]).to_f32().max(0.))
}
fn y(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}
fn sharpness(src: &DecodedImage) -> Vec<f32> {
    let (w, h) = (src.width as usize, src.height as usize);
    let mut a = vec![0.; w * h];
    a.par_iter_mut().enumerate().for_each(|(i, d)| {
        if i % w == 0 || i % w + 1 == w || i < w || i + w >= w * h {
            return;
        }
        let l = y(pixel(src, i));
        let lap = (4. * l
            - y(pixel(src, i - 1))
            - y(pixel(src, i + 1))
            - y(pixel(src, i - w))
            - y(pixel(src, i + w)))
        .abs();
        *d = (lap / (l + 0.035)).min(0.9);
    });
    // Smooth the decision field, not the image, to avoid hard focus seams.
    let radius = (w.max(h) / 430).clamp(2, 15);
    let a = crate::vision::box_blur_f32(&a, w, h, radius);
    crate::vision::box_blur_f32(&a, w, h, radius)
}
#[derive(Clone, Copy, Debug, Default)]
struct Alignment {
    dx: i32,
    dy: i32,
}
impl Alignment {
    fn map(self, i: usize, w: usize, h: usize) -> Option<usize> {
        let x = (i % w) as i32 + self.dx;
        let y = (i / w) as i32 + self.dy;
        if x < 0 || x >= w as i32 || y < 0 || y >= h as i32 {
            None
        } else {
            Some(y as usize * w + x as usize)
        }
    }
}
fn align(a: &DecodedImage, b: &DecodedImage) -> Result<(Alignment, f32)> {
    let (w, h) = (a.width as usize, a.height as usize);
    ensure!(
        (w, h) == (b.width as usize, b.height as usize),
        "合成要求照片方向和像素尺寸相同"
    );
    ensure!(w >= 16 && h >= 16, "照片过小");
    // Median exposure estimate + coarse-to-fine robust translation search.
    let mut gains = Vec::new();
    let mut points = Vec::new();
    for yy in (h / 9..h - h / 9).step_by((h / 64).max(1)) {
        for xx in (w / 9..w - w / 9).step_by((w / 64).max(1)) {
            // Break regular sampling aliases on textiles and repeated structures.
            let j = (xx.wrapping_mul(2654435761) ^ yy.wrapping_mul(2246822519)).rotate_right(7);
            let x = (xx + j % (w / 64).max(1)).min(w - 1);
            let y_idx = (yy + (j >> 11) % (h / 64).max(1)).min(h - 1);
            let i = y_idx * w + x;
            let va = y(pixel(a, i));
            let vb = y(pixel(b, i));
            if va > 0.004 && vb > 0.004 && va < 0.97 && vb < 0.97 {
                gains.push(va / vb);
            }
            points.push((i, va));
        }
    }
    gains.sort_unstable_by(f32::total_cmp);
    let gain = gains
        .get(gains.len() / 2)
        .copied()
        .unwrap_or(1.)
        .clamp(0.0625, 16.);
    let mut best = Alignment::default();
    let mut score = f32::MAX;
    let mut step = (w.min(h) / 110).max(1) as i32;
    let mut range = 6;
    loop {
        let center = best;
        for yy in -range..=range {
            for xx in -range..=range {
                let trial = Alignment {
                    dx: center.dx + xx * step,
                    dy: center.dy + yy * step,
                };
                let mut error = 0.;
                for &(i, l) in &points {
                    let Some(j) = trial.map(i, w, h) else {
                        error += 0.3;
                        continue;
                    };
                    let m = y(pixel(b, j));
                    let u = (l / gain.max(1.)).min(0.98);
                    let v = (m * gain.min(1.)).min(0.98);
                    error += ((u.sqrt() - v.sqrt()).abs()).min(0.3);
                }
                let value = error / points.len() as f32
                    + 0.000001 * (trial.dx.abs() + trial.dy.abs()) as f32;
                if value < score {
                    score = value;
                    best = trial;
                }
            }
        }
        if step == 1 {
            break;
        }
        step = (step / 2).max(1);
        range = 2;
    }
    ensure!(
        score < 0.118,
        "帧间差异过大，请选取同一机位、同一场景的照片"
    );
    Ok((best, gain))
}
fn exposed(l: f32) -> f32 {
    // Prioritize well-exposed pixels; either clipped end contributes minimally.
    let z = l.sqrt().clamp(0., 1.);
    0.008 + (4. * z * (1. - z)).powi(3)
}
pub fn decode(
    cat: &Catalog,
    base: &PhotoRecord,
    plan: Option<&Plan>,
    limit: Option<u32>,
    stop: &AtomicBool,
) -> Result<DecodedImage> {
    check(stop)?;
    if plan.is_some() {
        cat.verify_source(base)?;
    }
    let mut reference = decode_photo(base.disk_path(), limit)?;
    let Some(plan) = plan else {
        return Ok(reference);
    };
    ensure!(
        cat.matches_source(base, &plan.base) && (1..32).contains(&plan.frames.len()),
        "合成配方不属于这张照片，请重新选择来源"
    );
    let (w, h) = (reference.width as usize, reference.height as usize);
    let mut sum = vec![[0f32; 4]; w * h];
    let focus = if plan.mode == Mode::Focus {
        Some(sharpness(&reference))
    } else {
        None
    };
    sum.par_iter_mut().enumerate().for_each(|(i, p)| {
        let c = pixel(&reference, i);
        let weight = match plan.mode {
            Mode::Focus => (0.002 + focus.as_ref().unwrap()[i]).powi(3),
            Mode::Hdr => exposed(y(c)),
            Mode::Denoise => 1.,
        };
        *p = [c[0] * weight, c[1] * weight, c[2] * weight, weight];
    });
    drop(focus);
    for (id, signature) in &plan.frames {
        check(stop)?;
        let frame = cat.get_photo(*id)?;
        ensure!(
            cat.matches_source(&frame, signature) && frame.id != base.id,
            "合成来源已变化，请重新选择"
        );
        cat.verify_source(&frame)?;
        let next = decode_photo(frame.disk_path(), limit)?;
        check(stop)?;
        accumulate(&reference, &next, &mut sum, plan.mode)?;
    }
    check(stop)?;
    reference
        .rgba16f
        .par_chunks_exact_mut(4)
        .zip(sum.into_par_iter())
        .for_each(|(out, s)| {
            for c in 0..3 {
                out[c] = f16::from_f32(s[c] / s[3].max(1e-12)).to_bits();
            }
        });
    Ok(reference)
}
fn accumulate(
    reference: &DecodedImage,
    next: &DecodedImage,
    sum: &mut [[f32; 4]],
    mode: Mode,
) -> Result<()> {
    let (w, h) = (reference.width as usize, reference.height as usize);
    let (registration, gain) = align(reference, next)?;
    let sharp = if mode == Mode::Focus {
        Some(sharpness(next))
    } else {
        None
    };
    sum.par_iter_mut().enumerate().for_each(|(i, p)| {
        let Some(j) = registration.map(i, w, h) else {
            return;
        };
        let mut rgb = pixel(next, j);
        let l = y(rgb);
        let l0 = y(pixel(reference, i));
        let weight = match mode {
            Mode::Focus => {
                rgb = rgb.map(|v| v * gain);
                (0.002 + sharp.as_ref().unwrap()[j]).powi(3)
            }
            Mode::Denoise => {
                rgb = rgb.map(|v| v * gain);
                let diff = (l * gain - l0) / (0.012 + 0.075 * l0.sqrt());
                1. / (1. + diff.powi(4))
            }
            Mode::Hdr => {
                let movement = if (0.02..0.94).contains(&l0) && (0.02..0.94).contains(&l) {
                    1. / (1. + ((l * gain - l0) / (0.055 + 0.32 * l0)).powi(4))
                } else {
                    1.
                };
                exposed(l) * movement
            }
        };
        for c in 0..3 {
            p[c] += rgb[c] * weight;
        }
        p[3] += weight;
    });
    Ok(())
}
/// Match each selected, unprotected single-person photo to a reference. Do not
/// use group means for group portraits or copy a face index between frames.
pub fn match_skin(
    cat: &mut Catalog,
    source: i64,
    ids: &[i64],
    pack: &OnnxPackStatus,
    stop: &AtomicBool,
    batch: &str,
    actor: EditActor,
) -> Result<Vec<i64>> {
    ensure!(
        pack.portrait && pack.runtime_dll_found,
        "请先在设置中下载人脸精修模型"
    );
    ensure!(
        ids.len() >= 2 && ids.contains(&source),
        "请选择样片和要匹配的照片"
    );
    let mut face_pack = pack.clone();
    face_pack.seg_model = false;
    face_pack.depth_model = false;
    face_pack.clothes = false;
    let analyze = |row: &PhotoRecord| -> Result<[f32; 3]> {
        let image = decode(cat, row, row.recipe.stack.as_ref(), Some(1024), stop)?;
        let st = compute_vision_maps(&image, Some(&face_pack)).stats;
        ensure!(
            st.parsed && st.face_count == 1 && st.skin_pct > 0.1,
            "需要能清晰识别单个人脸的照片"
        );
        Ok(st.skin_lab)
    };
    let reference = cat.get_photo(source)?;
    let target = analyze(&reference)?;
    let mut jobs = Vec::new();
    for &id in ids {
        check(stop)?;
        if id == source {
            continue;
        }
        let row = cat.get_photo(id)?;
        if matches!(row.state.as_str(), "已确认" | "跳过")
            || row.locks.iter().any(|v| v == "effects")
        {
            continue;
        }
        let Ok(lab) = analyze(&row) else { continue };
        let mut rec = row.recipe.clone();
        rec.effects.skin_shift = [
            (2.1 * (target[0] / lab[0].max(0.1)).log2() + reference.recipe.effects.skin_shift[0])
                .clamp(-0.45, 0.45),
            (0.8 * (target[1] - lab[1]) + reference.recipe.effects.skin_shift[1])
                .clamp(-0.028, 0.028),
            (0.8 * (target[2] - lab[2]) + reference.recipe.effects.skin_shift[2])
                .clamp(-0.028, 0.028),
        ];
        if rec != row.recipe {
            jobs.push((row, rec));
        }
    }
    check(stop)?;
    let mut changed = Vec::new();
    for (row, rec) in jobs {
        if cat
            .save_recipe_for(row.id, row.rev, &rec, "组照肤色匹配", Some(batch), actor)
            .is_ok()
        {
            changed.push(row.id);
        }
    }
    if changed.is_empty() {
        bail!("无可匹配的单人照片，已跳过锁定、多人、无脸或无需调整的照片")
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(shift: i32, gain: f32, seed: f32) -> DecodedImage {
        let mut img = image::RgbaImage::new(200, 128);
        for (x, y, p) in img.enumerate_pixels_mut() {
            let gx = x as i32 - shift;
            let l = if (gx / 9 + y as i32 / 13) % 3 == 0 {
                140.
            } else {
                60.
            };
            let v = ((l + ((x * 3 + y * 7) % 11) as f32 * seed) * gain).min(255.) as u8;
            *p = image::Rgba([v, v, v, 255]);
        }
        DecodedImage::from_srgb_rgba8(200, 128, &img)
    }
    #[test]
    fn source_ids_registration_and_fusion_are_deterministic() {
        let base = sample(0, 1., 1.);
        let second = sample(3, 1., -1.);
        let (offset, _) = align(&base, &second).unwrap();
        assert_eq!((offset.dx, offset.dy), (3, 0));
        let mut wrong = sample(0, 1., 0.);
        wrong.width = 80;
        assert!(align(&base, &wrong).is_err());
        for mode in [Mode::Hdr, Mode::Focus, Mode::Denoise] {
            let mut sum = vec![[0.; 4]; 200 * 128];
            accumulate(&base, &second, &mut sum, mode).unwrap();
            assert!(sum.iter().all(|p| p.iter().all(|n| n.is_finite())));
            assert!(sum[1222][3] > 0.);
            assert_eq!(sum[199][3], 0.);
        }
    }
    #[test]
    fn recipe_roundtrip_face_overrides_preset_and_locks() {
        use crate::recipe::{apply_adjust, blend_preset_recipe, Recipe};
        let old: Recipe =
            serde_json::from_str(r#"{"effects":{"skin_smooth":27.0,"eye_enhance":5.0}}"#).unwrap();
        assert_eq!(old.effects.portrait.skin_smooth, 27.);
        assert_eq!(old.effects.portrait.pore_keep, 80.);
        let args = serde_json::json!({"region":"global","face_id":2,"skin_smooth":44,"pore_keep":90,"blemish":55,"under_eye":12,"fabric":13,"micro_detail":20,"smart_denoise":25});
        let (mut edited, _) = apply_adjust(&old, &args, &[]).unwrap();
        assert_eq!(edited.effects.faces[&2].skin_smooth, 44.);
        assert_eq!(edited.effects.portrait.skin_smooth, 27.);
        assert_eq!(edited.effects.fabric, 13.);
        assert!(apply_adjust(&old, &args, &["effects".into()]).is_err());
        assert!(apply_adjust(
            &old,
            &serde_json::json!({"face_id":9,"skin_smooth":22}),
            &[]
        )
        .is_err());
        edited.stack = Some(Plan {
            mode: Mode::Hdr,
            base: "test".into(),
            frames: vec![(2, "frame".into())],
        });
        let saved: Recipe = serde_json::from_str(&serde_json::to_string(&edited).unwrap()).unwrap();
        assert_eq!(saved, edited);
        let blend = blend_preset_recipe(&edited, &old, 0.5, false, false, &[]);
        assert_eq!(blend.stack, edited.stack);
        assert_eq!(blend.effects.faces, edited.effects.faces);
    }
}
