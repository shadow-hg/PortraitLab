//! ONNX sessions are process-local. The cleanup thread sleeps until the next
//! actual expiry and exits as soon as the last model is released.
use super::*;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Condvar, MutexGuard,
};
use std::time::{Duration, Instant};

static IDLE: AtomicU64 = AtomicU64::new(60);
static CLOSING: AtomicBool = AtomicBool::new(false);
static RELEASE: AtomicBool = AtomicBool::new(false);
static WAKE: Condvar = Condvar::new();

pub(super) struct Entry {
    pub session: ort::session::Session,
    pub last: Instant,
}
pub(super) struct Inference<'a> {
    pub guard: MutexGuard<'a, OnnxSessionCache>,
    pub path: PathBuf,
}
impl Drop for Inference<'_> {
    fn drop(&mut self) {
        if let Some(entry) = self.guard.sessions.get_mut(&self.path) {
            entry.last = Instant::now();
        }
        if CLOSING.load(Ordering::Acquire)
            || RELEASE.swap(false, Ordering::AcqRel)
            || idle_seconds() == 0
        {
            clear(&mut self.guard);
        } else if !self.guard.sessions.is_empty() && !self.guard.watching {
            self.guard.watching = true;
            if std::thread::Builder::new()
                .name("model-expiry".into())
                .spawn(expire)
                .is_err()
            {
                self.guard.watching = false;
                clear(&mut self.guard);
            }
        }
        WAKE.notify_all();
    }
}
pub(super) fn enter(path: &Path) -> Result<Inference<'static>, String> {
    let mut guard = onnx_cache().lock().map_err(|_| "模型缓存不可用")?;
    if CLOSING.load(Ordering::Acquire) {
        return Err("正在关闭推理引擎".into());
    }
    if RELEASE.swap(false, Ordering::AcqRel) {
        clear(&mut guard);
    }
    Ok(Inference {
        guard,
        path: path.to_owned(),
    })
}
fn clear(cache: &mut OnnxSessionCache) {
    cache.sessions.clear();
    // ort permits one Environment per process even after its last strong
    // reference is dropped. Only sessions own the model weights. Keep the
    // runtime handle for the next load and destroy it at final shutdown.
    if CLOSING.load(Ordering::Acquire) {
        cache.env = None;
        cache.dll_path = None;
        cache.active_provider = "已关闭".into();
    }
}
fn expire() {
    let mut cache = onnx_cache().lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let idle = Duration::from_secs(idle_seconds());
        if CLOSING.load(Ordering::Acquire) || RELEASE.swap(false, Ordering::AcqRel) {
            clear(&mut cache);
        }
        cache.sessions.retain(|_, v| v.last.elapsed() < idle);
        let Some(delay) = cache
            .sessions
            .values()
            .map(|v| idle.saturating_sub(v.last.elapsed()))
            .min()
        else {
            cache.watching = false;
            clear(&mut cache);
            return;
        };
        // Also bound the timeout if the setting changes just before a wait.
        cache = WAKE
            .wait_timeout(cache, delay.min(Duration::from_secs(5)))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}
pub fn idle_seconds() -> u64 {
    IDLE.load(Ordering::Relaxed)
}
pub fn set_idle_seconds(v: u64) {
    IDLE.store(v.min(600), Ordering::Relaxed);
    if v == 0 {
        release_models();
    }
    WAKE.notify_all();
}
pub fn resident_models() -> Option<Vec<String>> {
    let cache = onnx_cache().try_lock().ok()?;
    let mut names: Vec<_> = cache
        .sessions
        .keys()
        .filter_map(|p| p.file_name()?.to_str().map(str::to_owned))
        .collect();
    names.sort();
    Some(names)
}
pub fn release_models() {
    RELEASE.store(true, Ordering::Release);
    if let Ok(mut cache) = onnx_cache().try_lock() {
        RELEASE.store(false, Ordering::Release);
        clear(&mut cache);
    }
    WAKE.notify_all();
}
pub fn shutdown_models() {
    // Never wait on an inference in the native close handler. New calls are
    // refused, the active guard clears on return. No child runtime service.
    CLOSING.store(true, Ordering::Release);
    release_models();
}
