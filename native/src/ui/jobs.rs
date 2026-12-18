//! Bounded, latest-only work for interactive full-frame tasks.
use super::*;

// One full-resolution allocation at a time across interactive decoder,
// comparison, export and inpainting workers. The UI never takes this lock.
pub(super) fn full_frame() -> std::sync::MutexGuard<'static, ()> {
    static FULL: Mutex<()> = Mutex::new(());
    FULL.lock().unwrap_or_else(|e| e.into_inner())
}

type Job = Box<dyn FnOnce() + Send>;

pub(super) struct Latest {
    next: Arc<Mutex<Option<Job>>>,
    wake: mpsc::SyncSender<()>,
}

impl Default for Latest {
    fn default() -> Self {
        let (wake, rx) = mpsc::sync_channel(1);
        let next = Arc::new(Mutex::new(None::<Job>));
        let queue = next.clone();
        std::thread::spawn(move || {
            while rx.recv().is_ok() {
                let job = queue.lock().unwrap().take();
                if let Some(run) = job {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
                }
            }
        });
        Self { next, wake }
    }
}

impl Latest {
    pub(super) fn replace(&self, job: impl FnOnce() + Send + 'static) {
        *self.next.lock().unwrap() = Some(Box::new(job));
        let _ = self.wake.try_send(());
    }
    pub(super) fn clear(&self) {
        self.next.lock().unwrap().take();
    }
}

impl Drop for Latest {
    fn drop(&mut self) {
        self.clear();
    }
}

// Only a successfully rendered edit gets an edited cache key. A stale request
// may finish after the next edit, but cannot populate that edit's cache.
pub(super) fn thumbnail(
    item: &LibraryItem,
    db: &Catalog,
    gpu: &HeadlessGpu,
    models: &OnnxPackStatus,
) -> anyhow::Result<image::RgbaImage> {
    if let Ok(rgba) = item.load_preview(&db.thumb_dir, models.cache_bits()) {
        return Ok(rgba);
    }
    let p = db.get_photo(item.id)?;
    anyhow::ensure!(
        p.rev == item.rev && p.hash == item.hash && item.rev > 0,
        "预览版本已变更"
    );
    let _permit = (item.raw || p.recipe.stack.is_some()).then(full_frame);
    db.verify_source(&p)?;
    let source = crate::stack::decode(db, &p, p.recipe.stack.as_ref(), Some(960), &false.into())?;
    let lut = p
        .recipe
        .look
        .as_ref()
        .filter(|look| look.enabled)
        .map(|look| {
            let file = db
                .list_luts()
                .into_iter()
                .find(|e| e.hash == look.hash)
                .ok_or_else(|| anyhow::anyhow!("缺少 LUT"))?;
            parse_cube_lut(Path::new(&file.path))
        })
        .transpose()?;
    let (w, h) = effective_dimensions(source.width, source.height, &p.recipe.geometry);
    let scale = (360. / w.max(h) as f32).min(1.);
    let (w, h) = (
        ((w as f32 * scale).round() as u32).max(1),
        ((h as f32 * scale).round() as u32).max(1),
    );
    let rgba = gpu.res.render_offscreen_with_onnx(
        &source,
        &p.recipe,
        lut.as_ref(),
        w,
        h,
        [0., 0., 1., 1.],
        None,
        false,
        Some(models),
    )?;
    if let Ok(jpg) = encode_jpeg_bytes(&rgba, w, h, 84) {
        db.save_edited_thumb(&p, &jpg, models.cache_bits());
    }
    image::RgbaImage::from_raw(w, h, rgba).ok_or_else(|| anyhow::anyhow!("预览尺寸无效"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn queue_coalesces_a_burst_before_starting_more_work() {
        let lane = Latest::default();
        let (tx, rx) = mpsc::channel();
        let (go, wait) = mpsc::channel();
        let start = tx.clone();
        lane.replace(move || {
            start.send(0).unwrap();
            wait.recv().unwrap();
        });
        assert_eq!(rx.recv().unwrap(), 0);
        for n in 1..=30 {
            let tx = tx.clone();
            lane.replace(move || tx.send(n).unwrap());
        }
        go.send(()).unwrap();
        assert_eq!(
            rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap(),
            30
        );
    }
}
