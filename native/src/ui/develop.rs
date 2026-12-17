//! View-only transforms are kept out of the edit recipe, history and exports.
use super::*;

#[derive(Default)]
pub(super) struct DevelopState {
    pub view_turn: u8,
    pub crop_turn: u8,
    pub crop_angle: f32,
    pub locate: bool,
    pub portrait_open: bool,
    pub requested_maps: u8,
    pub last_auto: Option<(i64, i64, bool, bool)>,
}

pub(super) fn rotate_point([x, y]: [f32; 2], turns: u8) -> [f32; 2] {
    match turns % 4 {
        1 => [1. - y, x],
        2 => [1. - x, 1. - y],
        3 => [y, 1. - x],
        _ => [x, y],
    }
}
fn rotate_box([x, y, w, h]: [f32; 4], steps: u8) -> [f32; 4] {
    let [x1, y1] = rotate_point([x, y], steps);
    let [x2, y2] = rotate_point([x + w, y + h], steps);
    let (w, h) = if steps % 2 == 1 { (h, w) } else { (w, h) };
    [x1.min(x2).max(0.), y1.min(y2).max(0.), w, h]
}

/// Masks, heal points and the crop box are in post-turn coordinates.
/// Inpainting is in source coordinates and must stay unchanged.
pub(super) fn rotate_recipe(recipe: &mut Recipe, steps: u8) {
    let steps = steps % 4;
    if steps == 0 {
        return;
    }
    let g = &mut recipe.geometry;
    g.turn = (g.turn + steps) % 4;
    g.crop = g.crop.map(|c| rotate_box(c, steps));
    for _ in 0..steps {
        std::mem::swap(&mut g.flip_h, &mut g.flip_v);
        (g.horizontal, g.vertical) = (-g.vertical, g.horizontal);
    }
    for layer in &mut recipe.layers {
        layer.start = rotate_point(layer.start, steps);
        layer.end = rotate_point(layer.end, steps);
        layer.center = rotate_point(layer.center, steps);
        if steps % 2 == 1 {
            layer.radius.swap(0, 1);
        }
        for stroke in &mut layer.strokes {
            for p in &mut stroke.points {
                *p = rotate_point(*p, steps);
            }
        }
    }
    for spot in &mut recipe.spots {
        spot.dst = rotate_point(spot.dst, steps);
        spot.src = rotate_point(spot.src, steps);
    }
}

pub(super) fn center_offset(index: usize, count: usize, width: f32, stride: f32) -> f32 {
    ((index as f32 + 0.5) * stride - width * 0.5).clamp(0., (count as f32 * stride - width).max(0.))
}

fn neutral_auto(recipe: &Recipe, tone: bool, wb: bool) -> Recipe {
    let mut base = recipe.clone();
    if tone {
        base.tone.exposure = 0.;
    }
    if wb {
        base.wb = Default::default();
    }
    base
}
fn auto_result(mut base: Recipe, hist: &HistogramStats, tone: bool, wb: bool) -> Recipe {
    let (ev, temp, tint) = auto_develop_suggestion(hist);
    if tone {
        base.tone.exposure = ev;
    }
    if wb {
        base.wb.temp += temp;
        base.wb.tint += tint;
    }
    base
}

impl PortraitApp {
    pub(super) fn rotate_view(&mut self) {
        self.develop.view_turn = (self.develop.view_turn + 1) % 4;
        self.pan = [0., 0.];
        self.zoom = 1.;
    }
    pub(super) fn rotate_crop(&mut self, steps: u8) {
        self.develop.crop_turn = (self.develop.crop_turn + steps) % 4;
        self.crop_draft = rotate_box(self.crop_draft, steps);
        if steps % 2 == 1 {
            self.crop_aspect = self.crop_aspect.map(|a| 1. / a);
        }
        self.crop_drag = None;
    }
    pub(super) fn auto_key(&self) -> Option<(i64, i64, bool, bool)> {
        let row = self.active_photo.as_ref()?;
        let tone = !row.locks.iter().any(|s| s == "tone");
        let wb = !row.locks.iter().any(|s| s == "whiteBalance");
        (tone || wb).then_some((row.id, row.rev, tone, wb))
    }
    pub(super) fn auto_ready(&self) -> bool {
        self.active_decoded.is_some()
            && !self.decoding
            && !self.inpaint_busy
            && self.ai_rx.is_none()
            && self.canvas_tool != CanvasTool::Crop
            && self
                .auto_key()
                .is_some_and(|k| Some(k) != self.develop.last_auto || self.draft_dirty)
    }
    pub(super) fn run_auto_develop(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if !self.auto_ready() {
            return;
        }
        let Some((_, _, tone, wb)) = self.auto_key() else {
            return;
        };
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        // A neutral baseline keeps repeated application idempotent even after reopening.
        let base = neutral_auto(&self.draft, tone, wb);
        let image = self.active_decoded.as_ref().unwrap();
        let (w, h) = effective_dimensions(image.width, image.height, &base.geometry);
        let scale = 224. / w.max(h).max(1) as f32;
        let rgba = {
            let renderer = rs.renderer.read();
            let Some(gpu) = renderer.callback_resources.get::<GpuPhotoResources>() else {
                return;
            };
            gpu.render_histogram_active(
                &base,
                (w as f32 * scale).round().max(1.) as u32,
                (h as f32 * scale).round().max(1.) as u32,
            )
        };
        let Ok(rgba) = rgba else {
            self.notify(ctx, "无法读取当前画面，请稍后重试");
            return;
        };
        let target = auto_result(base, &compute_histogram(&rgba), tone, wb);
        if self.draft == target {
            self.develop.last_auto = self.auto_key();
            self.notify(ctx, "当前照片已是推荐值");
            return;
        }
        self.draft = target;
        self.draft_dirty = true;
        self.hist_dirty = true;
        self.last_ai_baseline = None;
        self.commit_draft_if_dirty_with_frame("自动调整", Some(frame));
        if self.draft_dirty {
            self.notify(ctx, "保存调整失败，请检查图库");
            return;
        }
        self.develop.last_auto = self.auto_key();
        self.notify(
            ctx,
            format!(
                "已自动调整 · 曝光 {:+.2} EV · 色温 {:.0} K · 色调 {:+.0}",
                self.draft.tone.exposure, self.draft.wb.temp, self.draft.wb.tint
            ),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn view_and_photo_rotations() {
        let p = [0.25, 0.625];
        for n in 0..4 {
            assert_eq!(rotate_point(rotate_point(p, n), 4 - n), p);
        }
        let mut r = Recipe::default();
        r.geometry.crop = Some([0.25, 0.125, 0.5, 0.25]);
        r.geometry.flip_h = true;
        r.geometry.horizontal = 12.;
        r.layers.push(Default::default());
        r.layers[0].center = p;
        r.layers[0].radius = [0.25, 0.5];
        r.spots.push(Default::default());
        r.spots[0].dst = p;
        r.spots[0].src = p;
        let original = r.clone();
        rotate_recipe(&mut r, 1);
        assert_eq!(r.geometry.crop, Some([0.625, 0.25, 0.25, 0.5]));
        assert_eq!(r.layers[0].center, [0.375, 0.25]);
        assert_eq!(r.spots[0].dst, r.layers[0].center);
        rotate_recipe(&mut r, 3);
        assert_eq!(r.geometry, original.geometry);
        assert_eq!(r.spots, original.spots);
    }
    #[test]
    fn virtual_strip_clamps_both_ends() {
        let center = center_offset(1904, 3944, 1120., 97.);
        assert_eq!(center + 560., 1904.5 * 97.);
        assert_eq!(center_offset(0, 3944, 1120., 97.), 0.);
        assert_eq!(center_offset(3943, 3944, 1120., 97.), 3944. * 97. - 1120.);
        assert_eq!(center_offset(0, 1, 1120., 97.), 0.);
    }
    #[test]
    fn auto_uses_a_fixed_baseline_and_respects_locks() {
        let mut rec = Recipe::default();
        rec.tone.exposure = 1.3;
        rec.wb.tint = 48.;
        let h = compute_histogram(&[47, 86, 110, 255].repeat(100));
        for (tone, wb) in [(true, true), (true, false), (false, true)] {
            let apply = |r| auto_result(neutral_auto(r, tone, wb), &h, tone, wb);
            let out = apply(&rec);
            assert_eq!(out, apply(&out));
            if !tone {
                assert_eq!(out.tone, rec.tone);
            }
            if !wb {
                assert_eq!(out.wb, rec.wb);
            }
        }
    }
}
