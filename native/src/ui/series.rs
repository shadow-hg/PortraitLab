use super::*;
use crate::{
    catalog::EditActor,
    stack::{self, Mode, Plan},
};

pub(super) const MODES: &[(&str, &str)] = &[
    ("focus", "景深合成"),
    ("hdr", "HDR 曝光融合"),
    ("denoise", "多帧降噪"),
    ("match_skin", "向主选照片匹配肤色"),
];
pub(super) struct Job {
    pub cancel: Arc<AtomicBool>,
    anchor: i64,
    batch: String,
    rx: mpsc::Receiver<Result<(String, usize, bool), String>>,
}

impl PortraitApp {
    pub(super) fn selection_for_series(&mut self) -> Vec<i64> {
        let mut ids: Vec<_> = self
            .visible_photos()
            .iter()
            .filter(|p| self.selected_ids.contains(&p.id))
            .map(|p| p.id)
            .collect();
        ids.sort_unstable();
        ids
    }
    pub(super) fn series_menu(
        &mut self,
        ctx: &egui::Context,
        ui: &mut egui::Ui,
        _frame: &eframe::Frame,
    ) {
        ui.set_max_width(260.);
        if let Some(row) = &self.active_photo {
            ui.small(format!("主选 · {}", row.name));
        }
        ui.small("合成只保存配方，需保留同机位的来源照片。");
        for &(key, label) in MODES {
            if ui
                .add_enabled(self.series.is_none(), egui::Button::new(label))
                .clicked()
            {
                self.start_series(ctx, key);
                ui.close_menu();
            }
        }
    }
    pub(super) fn start_series(&mut self, ctx: &egui::Context, key: &str) {
        if self.bulk.running.is_some()
            || self.series.is_some()
            || self.ai_rx.is_some()
            || self.export_rx.is_some()
        {
            self.notify(ctx, "请等待当前任务结束");
            return;
        }
        self.commit_draft_if_dirty("手动调整");
        if self.draft_dirty {
            return;
        }
        let Some(id) = self.active_id else { return };
        let ids = self.selection_for_series();
        if !ids.contains(&id) || ids.len() < 2 {
            self.notify(ctx, "请同时选中主选照片和来源照片");
            return;
        }
        let skin = key == "match_skin";
        let mode = match key {
            "focus" => Mode::Focus,
            "hdr" => Mode::Hdr,
            _ => Mode::Denoise,
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let root = self.catalog.root_dir.clone();
        let pack = self.onnx_status.clone();
        let bid = uuid::Uuid::new_v4().to_string();
        let batch = bid.clone();
        let (tx, rx) = mpsc::channel();
        self.series = Some(Job {
            anchor: id,
            batch,
            cancel,
            rx,
        });
        if let Ok(mut progress) = self.task_progress.lock() {
            *progress = (0, 0);
        }
        std::thread::spawn(move || {
            let run = || -> anyhow::Result<_> {
                let mut cat = Catalog::open(root)?;
                let base = cat.get_photo(id)?;
                if skin {
                    let changed =
                        stack::match_skin(&mut cat, id, &ids, &pack, &stop, &bid, EditActor::User)?;
                    return Ok(("匹配肤色".to_string(), changed.len(), false));
                }
                anyhow::ensure!(
                    !base.locks.iter().any(|s| s == "effects")
                        && !matches!(base.state.as_str(), "已确认" | "跳过"),
                    "主选照片已受保护或锁定效果"
                );
                let mut recipe = base.recipe.clone();
                let plan = Plan::selected(&cat, &base, &ids, mode)?;
                // Check registration before touching history. Full-resolution pixels stay on disk.
                stack::decode(&cat, &base, Some(&plan), Some(1280), &stop)?;
                recipe.stack = Some(plan);
                anyhow::ensure!(!stop.load(Ordering::Relaxed), "已取消");
                let saved = cat.save_recipe(id, base.rev, &recipe, mode.label(), Some(&bid))?;
                anyhow::ensure!(saved.rev != base.rev, "主选照片已经应用了相同的合成");
                Ok((mode.label().to_owned(), ids.len(), true))
            };
            let _ = tx.send(run().map_err(|e| e.to_string()));
        });
    }
    pub(super) fn poll_series(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(job) = &self.series else { return };
        let result = match job.rx.try_recv() {
            Err(mpsc::TryRecvError::Empty) => return,
            Err(_) => Err("组照任务意外退出".into()),
            Ok(r) => r,
        };
        let job = self.series.take().unwrap();
        match result {
            Ok((name, count, show)) => {
                self.last_batch_id = Some(job.batch);
                self.refresh_catalog();
                if show && self.active_id == Some(job.anchor) && !self.draft_dirty {
                    self.selected_ids.clear();
                    self.selected_ids.insert(job.anchor);
                    self.open_photo(job.anchor, frame, true);
                }
                self.notify(ctx, format!("{name} · {count} 张，支持撤销批次"));
            }
            Err(err) => self.notify(ctx, err),
        }
    }
}
