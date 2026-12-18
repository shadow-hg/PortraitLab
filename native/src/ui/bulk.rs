//! Freeze the visible set before a write. The UI owns selection, the worker
//! owns the write connection and reports only persisted changes.
use super::*;

pub(super) enum Action {
    Stars(u8),
    Flag(i8),
    Color(String),
    Style(Box<PhotoRecord>),
}

pub(super) struct Batch {
    action: Action,
    targets: Vec<Arc<LibraryItem>>,
}

#[derive(Default)]
struct Summary {
    changed: usize,
    unchanged: usize,
    protected: usize,
    failed: Vec<(i64, String)>,
}

pub(super) struct Work {
    pub stop: Arc<AtomicBool>,
    rx: mpsc::Receiver<anyhow::Result<(Summary, Vec<Arc<LibraryItem>>)>>,
    total: usize,
}

#[derive(Default)]
pub(super) struct Bulk {
    pending: Option<Batch>,
    pub running: Option<Work>,
    pub failures: Vec<(i64, String)>,
    pub count: usize,
}

fn visible_targets(
    rows: &[Arc<LibraryItem>],
    selected: &HashSet<i64>,
    active: Option<i64>,
    view: ViewMode,
) -> Vec<Arc<LibraryItem>> {
    let visible: Vec<_> = rows
        .iter()
        .filter(|p| selected.contains(&p.id))
        .cloned()
        .collect();
    match view {
        ViewMode::Library => visible,
        ViewMode::Compare
            if visible.len() == selected.len() && (2..=4).contains(&visible.len()) =>
        {
            visible
                .into_iter()
                .filter(|p| Some(p.id) == active)
                .collect()
        }
        ViewMode::Develop => rows
            .iter()
            .filter(|p| Some(p.id) == active)
            .cloned()
            .collect(),
        _ => Vec::new(),
    }
}

impl Batch {
    fn run(
        self,
        db: &mut Catalog,
        stop: &AtomicBool,
        progress: &Mutex<(usize, usize)>,
    ) -> anyhow::Result<Summary> {
        let bid = uuid::Uuid::new_v4().to_string();
        let mut out = Summary::default();
        if let Action::Style(src) = &self.action {
            let now = db.get_photo(src.id)?;
            anyhow::ensure!(
                now.hash == src.hash && now.rev == src.rev,
                "同步来源已更改，请重新选择"
            );
        }
        for (index, item) in self.targets.iter().enumerate() {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let id = item.id;
            let result = (|| -> anyhow::Result<()> {
                let p = db.get_photo(id)?;
                anyhow::ensure!(p.hash == item.hash && p.rev == item.rev, "照片已更新");
                let changed = match &self.action {
                    Action::Style(src) => {
                        if matches!(p.state.as_str(), "已确认" | "跳过") {
                            out.protected += 1;
                            return Ok(());
                        }
                        let recipe = apply_style_from(&p.recipe, &src.recipe, &[], &p.locks);
                        let saved = db.save_recipe_for(
                            id,
                            p.rev,
                            &recipe,
                            &format!("同步「{}」的风格", src.name),
                            Some(&bid),
                            crate::catalog::EditActor::Batch,
                        )?;
                        saved.rev != p.rev
                    }
                    Action::Stars(stars) => db.mark_visible(&p, Some(*stars), None, None)?,
                    Action::Flag(flag) => db.mark_visible(&p, None, Some(*flag), None)?,
                    Action::Color(color) => db.mark_visible(&p, None, None, Some(color))?,
                };
                if changed {
                    out.changed += 1;
                } else {
                    out.unchanged += 1;
                }
                Ok(())
            })();
            if let Err(e) = result {
                out.failed.push((id, format!("{} · {e}", item.name)));
            }
            progress.lock().unwrap().0 = index + 1;
        }
        Ok(out)
    }
}

impl PortraitApp {
    fn mark_targets(&mut self) -> Vec<Arc<LibraryItem>> {
        let rows = if self.view == ViewMode::Develop {
            return visible_targets(&self.photos, &self.selected_ids, self.active_id, self.view);
        } else {
            self.visible_photos()
        };
        visible_targets(&rows, &self.selected_ids, self.active_id, self.view)
    }

    pub(super) fn focus_visible(&mut self) -> bool {
        self.active_id
            .is_some_and(|id| self.mark_targets().iter().any(|p| p.id == id))
    }

    pub(super) fn flag_card(&mut self, ctx: &egui::Context, id: i64, flag: i8) {
        let mut targets = self.mark_targets();
        targets.retain(|p| p.id == id);
        self.start_bulk(
            ctx,
            Batch {
                action: Action::Flag(flag),
                targets,
            },
        );
    }

    pub(super) fn mark(&mut self, ctx: &egui::Context, mut action: Action) {
        let targets = self.mark_targets();
        if let Action::Color(label) = &mut action {
            if targets.iter().all(|p| p.color_label == *label) {
                label.clear();
            }
        }
        self.start_bulk(ctx, Batch { action, targets });
    }

    pub fn batch_sync_selected(&mut self, ctx: &egui::Context) {
        self.commit_draft_if_dirty("手动调整");
        if self.draft_dirty {
            return;
        }
        let Some(src) = self.active_photo.clone() else {
            return;
        };
        let mut targets = self.mark_targets();
        if !targets.iter().any(|p| p.id == src.id) || targets.len() < 2 {
            self.notify(ctx, "请在当前视图同时选中主照片和同步目标");
            return;
        }
        targets.retain(|p| p.id != src.id);
        self.bulk.pending = Some(Batch {
            action: Action::Style(Box::new(src)),
            targets,
        });
    }

    fn start_bulk(&mut self, ctx: &egui::Context, batch: Batch) {
        if self.bulk.running.is_some()
            || self.ai_rx.is_some()
            || self.import_task.is_some()
            || self.library_rx.is_some()
            || self.cull_rx.is_some()
            || self.export_rx.is_some()
            || self.series.is_some()
        {
            self.notify(ctx, "请等当前任务结束再标记或同步");
            return;
        }
        let total = batch.targets.len();
        if total == 0 {
            self.notify(ctx, "请先选中当前视图中的照片");
            return;
        }
        let root = self.catalog.root_dir.clone();
        let progress = self.task_progress.clone();
        *progress.lock().unwrap() = (0, total);
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        self.bulk.running = Some(Work {
            stop: stop.clone(),
            rx,
            total,
        });
        std::thread::spawn(move || {
            let result = (|| {
                let mut db = Catalog::open(root)?;
                let out = batch.run(&mut db, &stop, &progress)?;
                Ok((out, db.library_items()?))
            })();
            let _ = tx.send(result);
        });
    }

    pub(super) fn poll_bulk(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.bulk.running else {
            return;
        };
        let result = match job.rx.try_recv() {
            Ok(res) => res,
            Err(mpsc::TryRecvError::Empty) => return,
            Err(_) => Err(anyhow::anyhow!("图库写入线程已退出")),
        };
        let total = job.total;
        self.bulk.running = None;
        match result {
            Ok((out, rows)) => {
                let done = out.changed + out.unchanged + out.protected + out.failed.len();
                self.bulk.failures = out.failed;
                self.last_batch_id = self.catalog.latest_batch_id();
                self.apply_library(rows);
                self.notify(
                    ctx,
                    format!(
                        "更改 {} · 未变化 {} · 保护 {} · 失败 {} · 未处理 {}",
                        out.changed,
                        out.unchanged,
                        out.protected,
                        self.bulk.failures.len(),
                        total - done
                    ),
                );
            }
            Err(e) => {
                self.refresh_catalog();
                self.notify(ctx, e.to_string());
            }
        }
    }

    pub(super) fn bulk_prompt(&mut self, ctx: &egui::Context) -> bool {
        let Some(batch) = &self.bulk.pending else {
            return false;
        };
        let mut run = false;
        let mut dismiss = false;
        let response = egui::Modal::new("style-confirm".into()).show(ctx, |ui| {
            ui.set_width(325.);
            ui.heading("同步样式");
            if let Action::Style(src) = &batch.action {
                ui.label(format!("来源 · {}", src.name));
            }
            ui.label(format!("目标 · 当前视图的 {} 张照片", batch.targets.len()));
            ui.small("保留各张照片的构图与锁定项，已确认或跳过的照片不会被修改。");
            ui.horizontal(|ui| {
                if primary_button(ui, Some(Icon::Sync), "确认同步", true).clicked() {
                    run = true;
                }
                if ui.button("取消").clicked() {
                    dismiss = true;
                }
            });
        });
        if run {
            if let Some(batch) = self.bulk.pending.take() {
                self.start_bulk(ctx, batch);
            }
        } else if dismiss || response.should_close() {
            self.bulk.pending = None;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn only_visible_focused_photos_are_marked_and_style_no_ops_do_not_create_history(
    ) -> anyhow::Result<()> {
        let dir = Cleanup(std::env::temp_dir().join(uuid::Uuid::new_v4().to_string()));
        let src = dir.0.join("source");
        std::fs::create_dir_all(&src)?;
        for i in 0..3 {
            image::RgbImage::from_pixel(32, 32, image::Rgb([60, 40, 30]))
                .save(src.join(format!("{i}.png")))?;
        }
        let mut db = Catalog::open(dir.0.join("db"))?;
        db.import_path(&src)?;
        let rows = db.library_items()?;
        let (a, b, c) = (rows[0].id, rows[1].id, rows[2].id);
        let selected = HashSet::from([a, b]);
        assert!(visible_targets(&rows[2..], &selected, Some(a), ViewMode::Library).is_empty());
        let focused = visible_targets(&rows, &selected, Some(b), ViewMode::Compare);
        assert_eq!(focused.len(), 1);
        let progress = Mutex::new((0, 1));
        let stop = AtomicBool::new(false);
        Batch {
            action: Action::Flag(-1),
            targets: focused,
        }
        .run(&mut db, &stop, &progress)?;
        assert_eq!((db.get_photo(a)?.flag, db.get_photo(b)?.flag), (0, -1));
        let mut r = Recipe::default();
        r.tone.exposure = 1.;
        let source = db.save_recipe(a, 0, &r, "source", None)?;
        db.set_meta(c, None, None, None, Some("已确认"))?;
        let style = |db: &Catalog| -> anyhow::Result<Batch> {
            Ok(Batch {
                action: Action::Style(Box::new(source.clone())),
                targets: db
                    .library_items()?
                    .into_iter()
                    .filter(|p| p.id != a)
                    .collect(),
            })
        };
        let first = style(&db)?.run(&mut db, &stop, &progress)?;
        assert_eq!(
            (first.changed, first.protected, first.failed.len()),
            (1, 1, 0)
        );
        let id = db.latest_batch_id().unwrap();
        let second = style(&db)?.run(&mut db, &stop, &progress)?;
        assert_eq!(
            (second.changed, second.unchanged, second.protected),
            (0, 1, 1)
        );
        assert_eq!(db.latest_batch_id().unwrap(), id);
        assert_eq!(db.get_photo(b)?.rev, 1);
        assert_eq!(db.get_photo(c)?.rev, 0);
        let item = db.library_items()?.into_iter().find(|p| p.id == b).unwrap();
        assert!(item.load_thumb(&db.thumb_dir).is_err());
        let gpu = HeadlessGpu::new()?;
        let thumb = jobs::thumbnail(&item, &db, &gpu, &OnnxPackStatus::default())?;
        assert!(thumb.get_pixel(10, 10)[0] > 70);
        assert!(item.load_thumb(&db.thumb_dir)?.get_pixel(10, 10)[0] > 70);
        Ok(())
    }

    #[test]
    fn batch_of_500_reports_skips_conflicts_no_ops_and_cancellation() -> anyhow::Result<()> {
        let dir = Cleanup(std::env::temp_dir().join(uuid::Uuid::new_v4().to_string()));
        let src = dir.0.join("source");
        std::fs::create_dir_all(&src)?;
        let original = src.join("000.png");
        image::RgbImage::new(16, 16).save(&original)?;
        for n in 1..=500 {
            std::fs::copy(&original, src.join(format!("{n:03}.png")))?;
        }
        let mut db = Catalog::open(dir.0.join("db"))?;
        db.import_path(&src)?;
        let mut r = Recipe::default();
        r.tone.exposure = 0.7;
        let anchor = db.save_recipe(1, 0, &r, "key", None)?;
        let batch = |db: &Catalog| -> anyhow::Result<Batch> {
            let targets = db
                .library_items()?
                .into_iter()
                .filter(|p| p.id != anchor.id)
                .collect();
            Ok(Batch {
                targets,
                action: Action::Style(Box::new(anchor.clone())),
            })
        };
        let frozen = batch(&db)?;
        let progress = Mutex::new((0, 500));
        let stop = AtomicBool::new(false);
        db.set_meta(2, None, None, None, Some("跳过"))?;
        let mut manual = Recipe::default();
        manual.geometry.turn = 1;
        db.save_recipe(3, 0, &manual, "manual", None)?;
        let first = frozen.run(&mut db, &stop, &progress)?;
        assert_eq!(
            (first.changed, first.protected, first.failed.len()),
            (498, 1, 1)
        );
        assert_eq!(first.failed[0].0, 3);
        assert_eq!(db.get_photo(3)?.recipe, manual);
        assert_eq!(*progress.lock().unwrap(), (500, 500));
        let id = db.latest_batch_id().unwrap();
        db.set_meta(3, None, None, None, Some("已确认"))?;
        let second = batch(&db)?.run(&mut db, &stop, &progress)?;
        assert_eq!(
            (second.changed, second.unchanged, second.protected),
            (0, 498, 2)
        );
        assert_eq!(db.latest_batch_id().unwrap(), id);
        let rows = db.library_items()?;
        stop.store(true, Ordering::Release);
        let cancelled = Batch {
            action: Action::Stars(4),
            targets: rows[1..].to_vec(),
        }
        .run(&mut db, &stop, &progress)?;
        assert_eq!(cancelled.changed, 0);
        stop.store(false, Ordering::Release);
        let marks = Batch {
            action: Action::Stars(4),
            targets: rows[1..].to_vec(),
        }
        .run(&mut db, &stop, &progress)?;
        assert_eq!(marks.changed, 500);
        assert_eq!(db.undo_batch(&id)?.restored, 498);
        Ok(())
    }
}
