//! AI inputs and masks use the current preview coordinates. Store the outline
//! in source coordinates so a later crop, rotation or export uses the same area.
use super::*;
use crate::{gpu::photo_uv_to_source_uv, recipe::BrushStroke};
use anyhow::ensure;

pub(super) fn removal_tool() -> ToolSpec {
    ToolSpec{
        name:"remove_object",
        description:"仅在用户明确要求消除指定杂物时使用。先在完整预览上定位，紧贴目标留少量边缘。使用一种方式指定区域。返回前后对比，请检查边缘和周围内容，失败时撤回。",
        parameters:json!({"type":"object","properties":{
            "target":{"type":"string","description":"用户要求消除的具体物体和位置"},
            "box":{"type":"array","items":{"type":"number"},"description":"完整画面左上角为原点，归一化 [x,y,width,height]"},
            "polygon":{"type":"array","items":{"type":"array","items":{"type":"number"}},"description":"沿物体轮廓依次填写 3 至 32 个 [x,y]，完整画面归一化坐标"},
            "use_selection":{"type":"boolean","description":"直接使用用户圈选的区域，只在圈选准确且仅含消除对象时使用"}
        },"required":["target"]})
    }
}

pub(super) fn source_point([u, v]: [f32; 2], recipe: &Recipe, size: [u32; 2]) -> [f32; 2] {
    let g = &recipe.geometry;
    let [x, y, w, h] = g.crop.unwrap_or([0., 0., 1., 1.]);
    photo_uv_to_source_uv([x + u * w, y + v * h], recipe, size[0], size[1])
}

// Pi beforeToolCall guard. A normalized box is meaningful only in the
// exact composition the user saw when granting the selection.
pub(super) fn validated_selection(
    selection: &Option<(i64, [f32; 4], crate::recipe::Geometry, f32)>,
    id: i64,
    recipe: &Recipe,
) -> Result<Option<[f32; 4]>> {
    if let Some((owner, rect, original, distortion)) = selection {
        if *owner == id {
            ensure!(
                &recipe.geometry == original && recipe.optics.distortion == *distortion,
                "构图已经改变，请在新画面重新圈选消除范围"
            );
            return Ok(Some(*rect));
        }
    }
    Ok(None)
}

pub(super) fn remove(
    recipe: &Recipe,
    args: &Value,
    locks: &[String],
    selection: Option<[f32; 4]>,
    size: [u32; 2],
) -> Result<Recipe> {
    ensure!(!locks.iter().any(|k| k == "layers"), "局部蒙版与修复已锁定");
    ensure!(
        args["target"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "请指明要消除的物体"
    );
    let use_selection = args["use_selection"].as_bool().unwrap_or(false);
    let polygon = args.get("polygon");
    let rect = args.get("box");
    ensure!(
        use_selection as u8 + polygon.is_some() as u8 + rect.is_some() as u8 == 1,
        "请指定一个消除区域"
    );
    let points = if let Some(poly) = polygon {
        ensure!(
            poly.as_array().is_some_and(|a| (3..=32).contains(&a.len())),
            "消除轮廓需要 3 至 32 个点"
        );
        serde_json::from_value::<Vec<[f32; 2]>>(poly.clone())
            .map_err(|_| anyhow::anyhow!("轮廓坐标无效"))?
    } else {
        let [x, y, w, h] = if use_selection {
            selection.ok_or_else(|| anyhow::anyhow!("当前照片没有可用的圈选区域"))?
        } else {
            serde_json::from_value::<[f32; 4]>(args["box"].clone())
                .map_err(|_| anyhow::anyhow!("消除区域需要左上角坐标和宽高"))?
        };
        ensure!(w > 0. && h > 0., "消除区域宽高必须大于零");
        vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    };
    let mut outline = Vec::with_capacity(points.len());
    let samples = if recipe.optics.distortion.abs() > 0.01
        || recipe.geometry.horizontal.abs() + recipe.geometry.vertical.abs() > 0.01
    {
        32
    } else {
        1
    };
    for (&p, &q) in points.iter().zip(points.iter().cycle().skip(1)) {
        for n in 0..samples {
            let t = n as f32 / samples as f32;
            let pt = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
            ensure!(
                pt.iter().all(|v| (0.0..=1.0).contains(v)),
                "消除区域超出照片范围"
            );
            if let Some([x, y, w, h]) = selection {
                ensure!(
                    pt[0] >= x - 1e-5
                        && pt[0] <= x + w + 1e-5
                        && pt[1] >= y - 1e-5
                        && pt[1] <= y + h + 1e-5,
                    "消除范围应在用户圈选的区域内"
                );
            }
            let mapped = source_point(pt, recipe, size);
            ensure!(
                mapped.iter().all(|v| (0.0..=1.0).contains(v)),
                "指定区域超出原片范围"
            );
            outline.push(mapped);
        }
    }
    let stroke = BrushStroke {
        points: outline,
        radius: 0.,
        erase: false,
        filled: true,
    };
    let pixels = crate::image_io::rasterize_brush_mask(std::slice::from_ref(&stroke), 256);
    let area = pixels.iter().filter(|&&p| p > 20).count();
    ensure!(area > 0, "未选中有效区域，请调整轮廓");
    ensure!(area < 256 * 256 / 2, "消除范围过大，请缩小到杂物周围");
    let mut next = recipe.clone();
    next.inpaint_strokes.push(stroke);
    Ok(next)
}

#[derive(Default, Clone, Copy)]
struct Area {
    n: usize,
    lo: [usize; 2],
    hi: [usize; 2],
}
const N: usize = 128;
impl Area {
    fn see(&mut self, x: usize, y: usize) {
        if self.n == 0 {
            self.lo = [x, y];
        }
        self.n += 1;
        self.lo = [self.lo[0].min(x), self.lo[1].min(y)];
        self.hi = [self.hi[0].max(x + 1), self.hi[1].max(y + 1)];
    }
    fn value(&self) -> Value {
        if self.n == 0 {
            return Value::Null;
        }
        let f = |n: usize| (1000. * n as f64 / N as f64).round() / 1000.;
        json!({"pct":(self.n as f64*10000./(N*N) as f64).round()/100.,
            "box":[f(self.lo[0]),f(self.lo[1]),f(self.hi[0]-self.lo[0]),f(self.hi[1]-self.lo[1])]})
    }
}

pub(super) fn regions(vm: &VisionMaps, recipe: &Recipe, size: [u32; 2]) -> Value {
    let (mut subject, mut clothes) = (Area::default(), Area::default());
    let mut faces = [Area::default(); crate::recipe::FACE_LIMIT];
    let (w, h) = (vm.width as usize, vm.height as usize);
    for y in 0..N {
        for x in 0..N {
            let u = |n: usize| (n as f32 + 0.5) / N as f32;
            let [sx, sy] = source_point([u(x), u(y)], recipe, size);
            if !(0.0..=1.0).contains(&sx) || !(0.0..=1.0).contains(&sy) {
                continue;
            }
            let j = 4
                * ((sy * h as f32).floor().min((h - 1) as f32) as usize * w
                    + (sx * w as f32).floor().min((w - 1) as f32) as usize);
            if vm.rgba[j + 1] >= 128 {
                subject.see(x, y);
            }
            if vm.tone.get(j).is_some_and(|&v| v >= 128) {
                clothes.see(x, y);
            }
            if let Some(&id) = vm
                .features
                .get(j + 3)
                .filter(|&&id| (1..=faces.len()).contains(&(id as usize)))
            {
                // A single subject's limbs share the person's mask id for skin
                // adjustments. Their feathered alpha is not a reliable face label.
                let index = id as usize - 1;
                if let Some(&[left, top, right, bottom]) = vm.face_bounds.get(index) {
                    if (left..=right).contains(&sx) && (top..=bottom).contains(&sy) {
                        faces[index].see(x, y);
                    }
                }
            }
        }
    }
    let people = faces
        .iter()
        .enumerate()
        .filter(|(_, a)| a.n > 0)
        .map(|(i, a)| json!({"face_id":i+1,"area":a.value()}))
        .collect::<Vec<_>>();
    json!({"visibleFaces":people,"subject":subject.value(),"subjectSource":if vm.segmented {"seg"}else{"estimate"},
        "clothing":clothes.value(),"clothingParsed":vm.clothes_parsed,"depthSource":if vm.depth_estimated {"depth"}else{"estimate"}})
}

pub(super) fn attach_runs(text: String, runs: Option<Value>) -> String {
    let Some(runs) = runs else { return text };
    let mut result = match serde_json::from_str::<Value>(&text) {
        Ok(v) if v.is_object() => v,
        Ok(other) => json!({"result":other}),
        Err(_) => json!({"result":text}),
    };
    result["localRuns"] = runs;
    result.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image_io::rasterize_brush_mask;

    #[test]
    fn removal_maps_cropped_rotated_photo_and_preserves_previous_strokes() {
        let mut recipe = Recipe::default();
        recipe.geometry.crop = Some([0.25, 0.25, 0.5, 0.5]);
        recipe.geometry.turn = 1;
        recipe.geometry.flip_h = true;
        let old: BrushStroke =
            serde_json::from_value(json!({"points":[[0.1,0.1]],"radius":0.02,"erase":false}))
                .unwrap();
        assert!(!old.filled);
        recipe.inpaint_strokes.push(old);
        let args = json!({"target":"左下角的纸片","box":[0.125,0.625,0.25,0.125]});
        let changed = remove(&recipe, &args, &[], None, [1200, 800]).unwrap();
        assert_eq!(changed.inpaint_strokes[1].points[0], [0.5625, 0.3125]);
        assert_eq!(changed.inpaint_strokes[0], recipe.inpaint_strokes[0]);
        assert_eq!(recipe.inpaint_strokes.len(), 1);
        let mask = rasterize_brush_mask(&changed.inpaint_strokes, 256);
        assert_eq!(mask[96 * 256 + 152], 255);
        assert_eq!(mask[16 * 256 + 152], 0);
        let saved = serde_json::to_string(&changed).unwrap();
        assert_eq!(serde_json::from_str::<Recipe>(&saved).unwrap(), changed);
        assert!(Recipe::diff_summary(&recipe, &changed)
            .iter()
            .any(|(label, _)| label == "局部消除"));
    }

    #[test]
    fn removal_respects_selection_and_locks_and_rejects_invalid_areas() {
        let r = Recipe::default();
        let roi = Some([0.2, 0.2, 0.1, 0.1]);
        let area = json!({"target":"垃圾","use_selection":true});
        assert!(remove(&r, &area, &[], roi, [40, 80]).is_ok());
        assert!(remove(&r, &area, &[], None, [40, 80]).is_err());
        assert!(remove(&r, &area, &["layers".into()], roi, [40, 80]).is_err());
        let triangle = json!({"target":"垃圾","polygon":[[0.3,0.2],[0.4,0.2],[0.3,0.3]]});
        assert!(remove(&r, &triangle, &[], roi, [40, 80]).is_err());
        let filled = remove(&r, &triangle, &[], None, [40, 80]).unwrap();
        let m = rasterize_brush_mask(&filled.inpaint_strokes, 100);
        assert_eq!(m[22 * 100 + 32], 255);
        assert_eq!(m[28 * 100 + 38], 0);
        for b in [
            json!([0, 0, 1, 1]),
            json!([0, 0, 0, 0]),
            json!([0.5, 0.5, 0.6, 0.6]),
            json!([0, 0, -0.1, 0.1]),
            json!([0, 0, 1]),
        ] {
            assert!(remove(&r, &json!({"target":"物体","box":b}), &[], None, [64, 64]).is_err());
        }
    }

    #[test]
    fn region_report_keeps_face_ids_but_excludes_cropped_out_people() {
        let vm = VisionMaps {
            width: 2,
            height: 1,
            rgba: vec![0, 255, 255, 0, 0, 0, 255, 0],
            features: vec![0, 0, 0, 1, 0, 0, 0, 2],
            tone: vec![255, 0, 0, 0, 0, 0, 0, 0],
            stats: Default::default(),
            segmented: true,
            depth_estimated: false,
            clothes_parsed: true,
            face_bounds: vec![[0.25, 0., 0.5, 1.], [0.5, 0., 1., 1.]],
        };
        let mut r = Recipe::default();
        r.geometry.crop = Some([0.5, 0., 0.5, 1.]);
        let result = regions(&vm, &r, [200, 100]);
        assert_eq!(result["visibleFaces"][0]["face_id"], 2);
        assert!(result["subject"].is_null() && result["clothing"].is_null());
        r.geometry.flip_h = true;
        let result = regions(&vm, &r, [200, 100]);
        assert_eq!(result["visibleFaces"][0]["face_id"], 1);
        assert_eq!(result["visibleFaces"][0]["area"]["pct"], 50.);
        // Crop to just the body on the far left. It still has person id 1.
        let mut body_only = Recipe::default();
        body_only.geometry.crop = Some([0., 0., 0.25, 1.]);
        assert_eq!(
            regions(&vm, &body_only, [200, 100])["visibleFaces"],
            json!([])
        );
        assert_eq!(result["subject"]["pct"], 100.);
        assert_eq!(result["clothing"]["pct"], 100.);
    }
}

pub(crate) fn visible_map(
    vm: &VisionMaps,
    r: &Recipe,
    size: [u32; 2],
    w: u32,
    h: u32,
) -> VisionMaps {
    VisionMaps {
        width: w,
        height: h,
        stats: vm.stats.clone(),
        rgba: project_mask(vm, r, size, w, h, 0),
        ..Default::default()
    }
}

/// Only project the channels needed for measurement. Avoid cloning the
/// full face, garment and depth buffers on every slider movement.
pub(crate) fn project_mask(
    vm: &VisionMaps,
    r: &Recipe,
    size: [u32; 2],
    w: u32,
    h: u32,
    person: u8,
) -> Vec<u8> {
    let mut out = vec![0; (w * h * 4) as usize];
    for (i, px) in out.chunks_exact_mut(4).enumerate() {
        let [x, y] = source_point(
            [
                ((i as u32 % w) as f32 + 0.5) / w as f32,
                ((i as u32 / w) as f32 + 0.5) / h as f32,
            ],
            r,
            size,
        );
        if !(0.0..1.).contains(&x) || !(0.0..1.).contains(&y) {
            continue;
        }
        let off = (((y * vm.height as f32) as u32 * vm.width + (x * vm.width as f32) as u32) * 4)
            as usize;
        if let Some(p) = vm.rgba.get(off..off + 4) {
            px.copy_from_slice(p);
            if person != 0 && vm.features.get(off + 3) != Some(&person) {
                px[2] = 0;
            }
        }
    }
    out
}

#[test]
fn visible_skin_excludes_the_background_and_other_faces() {
    let vm = VisionMaps {
        width: 3,
        height: 1,
        rgba: vec![0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 100, 0],
        features: vec![0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0],
        ..Default::default()
    };
    let mut r = Recipe::default();
    r.geometry.flip_h = true;
    let mask = project_mask(&vm, &r, [3, 1], 3, 1, 1);
    assert_eq!([mask[2], mask[6], mask[10]], [0, 0, 255]);
}
