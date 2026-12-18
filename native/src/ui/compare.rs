//! Compare previews are fit-relative. Pixel inspection renders only the
//! visible section at original output resolution, one texel per device pixel.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct PixelWindow {
    size: [u32; 2],
    pan: [f32; 2],
}

impl PixelWindow {
    pub(super) fn new(rect: Rect, ppp: f32, pan: [f32; 2]) -> Self {
        let size = [rect.width(), rect.height()].map(|v| (v * ppp).floor().max(1.) as u32);
        Self { size, pan }
    }

    pub(super) fn viewport(self, width: u32, height: u32) -> (u32, u32, [f32; 4]) {
        let w = width.min(self.size[0]);
        let h = height.min(self.size[1]);
        let start = |i: usize, n: u32, span: u32| {
            ((0.5 + self.pan[i]) * n as f32 - span as f32 * 0.5)
                .round()
                .clamp(0., (n - span) as f32)
                / n as f32
        };
        (
            w,
            h,
            [
                start(0, width, w),
                start(1, height, h),
                w as f32 / width as f32,
                h as f32 / height as f32,
            ],
        )
    }

    pub(super) fn draw(ui: &egui::Ui, rect: Rect, tex: &TextureHandle) {
        let ppp = ui.ctx().pixels_per_point();
        let size = tex.size_vec2() / ppp;
        let corner = rect.center() - size * 0.5;
        let pos = Pos2::new(
            (corner.x * ppp).round() / ppp,
            (corner.y * ppp).round() / ppp,
        );
        ui.painter().image(
            tex.id(),
            Rect::from_min_size(pos, size),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1., 1.)),
            Color32::WHITE,
        );
    }
}

pub(super) struct Request {
    pub photo: Arc<LibraryItem>,
    pub key: String,
    pub window: Option<PixelWindow>,
    pub models: OnnxPackStatus,
}

impl PortraitApp {
    pub(super) fn compare_key(&self, photo: &LibraryItem, window: Option<PixelWindow>) -> String {
        format!("{}:{}:{window:?}", photo.id, self.thumb_key(photo))
    }

    pub(super) fn compare_image(
        &mut self,
        photo: &Arc<LibraryItem>,
        window: Option<PixelWindow>,
        key: &str,
    ) -> Option<TextureHandle> {
        if let Some(tex) = self.compare_hires.get(key) {
            return Some(tex.clone());
        }
        if !self.compare_hires_loading.contains(key)
            && !self.compare_hires_failed.contains(key)
            && self
                .compare_hires_req_tx
                .try_send(Request {
                    photo: photo.clone(),
                    key: key.into(),
                    window,
                    models: self.onnx_status.clone(),
                })
                .is_ok()
        {
            self.compare_hires_loading.insert(key.into());
        }
        None
    }
}

#[test]
fn inspection_clips_at_the_edge_without_stretching_or_resampling() {
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(320., 200.));
    let window = PixelWindow::new(rect, 1.5, [0.5, -0.5]);
    assert_eq!(
        window.viewport(1920, 1200),
        (480, 300, [0.75, 0., 0.25, 0.25])
    );
    assert_eq!(window.viewport(40, 30), (40, 30, [0., 0., 1., 1.]));
}
