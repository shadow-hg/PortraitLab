use super::*;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ExportScope {
    Current,
    Selected,
    Visible,
}

#[derive(Default)]
pub(super) struct Safety {
    pub(super) preflight: Option<Preflight>,
    pub(super) policy: crate::harness::pi::Policy,
    pub(super) candidate_base: Option<Recipe>,
    pub(super) scope: usize,
    pub(super) run_previews: std::collections::HashSet<i64>,
    pub(super) preview_id: Option<i64>,
    pub(super) pending_recipe: Option<(Recipe, Recipe)>,

    pub(super) removal: Vec<i64>,
    pub(super) archived: usize,
    pub(super) pending: usize,
    pub(super) conflict: Option<String>,
    pub(super) failures: Vec<(i64, String)>,
    pub(super) degraded: Vec<(i64, String)>,
}

pub(super) struct Delivery {
    pub(super) ok: usize,
    pub(super) total: usize,
    pub(super) failures: Vec<(i64, String)>,
    pub(super) degraded: Vec<(i64, String)>,
    pub(super) cancelled: bool,
    pub(super) dir: PathBuf,
}
impl PortraitApp {
    pub(super) fn export_targets(&mut self) -> Vec<(i64, i64)> {
        if self.export_scope == ExportScope::Current && self.view == ViewMode::Develop {
            return self.active_photo.iter().map(|p| (p.id, p.rev)).collect();
        }
        self.visible_photos()
            .iter()
            .filter(|p| {
                self.export_scope == ExportScope::Visible || self.selected_ids.contains(&p.id)
            })
            .map(|p| (p.id, p.rev))
            .collect()
    }
    pub(super) fn guard_ui(&mut self, ctx: &egui::Context, frame: &eframe::Frame) -> bool {
        if let Some(error) = self.guard.conflict.clone() {
            if ctx.input(|i| i.viewport().close_requested()) {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
            egui::Modal::new("draft_conflict".into()).show(ctx, |ui| {
                ui.heading("当前草稿尚未保存");
                ui.label(error);
                ui.label("草稿仍在编辑器中。可重试，或单独存为命名快照后载入图库版本。");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("重试").clicked() {
                        self.commit_draft_if_dirty("重试保存");
                    }
                    if ui.button("另存快照").clicked() {
                        if let Some(id) = self.active_id {
                            match self
                                .catalog
                                .save_version(id, "冲突时的本地草稿", &self.draft)
                            {
                                Ok(()) => {
                                    self.guard.conflict = None;
                                    self.draft_dirty = false;
                                    self.open_photo(id, frame, self.view == ViewMode::Develop);
                                }
                                Err(e) => self.guard.conflict = Some(e.to_string()),
                            }
                        }
                    }
                    if ui.button("导出配方文件").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .set_file_name("draft.json")
                            .save_file()
                        {
                            if let Err(e) = std::fs::write(
                                path,
                                serde_json::to_vec_pretty(&self.draft).unwrap_or_default(),
                            ) {
                                self.guard.conflict = Some(e.to_string());
                            }
                        }
                    }
                    if ui.button("继续编辑").clicked() {
                        self.guard.conflict = None;
                    }
                });
            });
            return true;
        }
        if !self.guard.removal.is_empty() {
            egui::Modal::new("confirm_archive".into()).show(ctx, |ui| {
                ui.heading(format!("从图库移除 {} 张照片？", self.guard.removal.len()));
                ui.label("保留原片、虚拟副本、组照关联和编辑历史，可从图库恢复。");
                egui::ScrollArea::vertical()
                    .max_height(160.)
                    .show(ui, |ui| {
                        for id in &self.guard.removal {
                            if let Some(p) = self.photos.iter().find(|p| p.id == *id) {
                                ui.label(format!("#{id}  {}", p.name));
                            }
                        }
                    });
                ui.horizontal(|ui| {
                    if ui.button("取消").clicked()
                        || ctx.input(|i| i.key_pressed(egui::Key::Escape))
                    {
                        self.guard.removal.clear();
                    }
                    if ui.button("移除").clicked() {
                        self.archive_confirmed(ctx, frame);
                    }
                });
            });
            return true;
        }
        if self.guard.pending > 0
            || (self.view == ViewMode::Library && self.guard.archived > 0)
            || !self.bulk.failures.is_empty()
            || !self.guard.degraded.is_empty()
            || !self.guard.failures.is_empty()
        {
            egui::TopBottomPanel::bottom("safety_status").show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if self.guard.pending > 0
                        && ui
                            .button(format!(
                                "仅图库已保存 · 重试 {} 个旁文件",
                                self.guard.pending
                            ))
                            .clicked()
                    {
                        self.guard.pending = self.catalog.pending_sidecars(true);
                    }
                    if self.guard.archived > 0
                        && ui
                            .button(format!("已移除 {} 张 · 恢复最近一批", self.guard.archived))
                            .clicked()
                    {
                        match self.catalog.restore_removed() {
                            Ok(_) => self.refresh_catalog(),
                            Err(e) => self.notify(ctx, e.to_string()),
                        }
                    }
                    if !self.bulk.failures.is_empty() {
                        ui.menu_button(
                            format!("{} 张写入失败", self.bulk.failures.len()),
                            |ui| {
                                egui::ScrollArea::vertical()
                                    .max_height(210.)
                                    .show(ui, |ui| {
                                        for (id, reason) in &self.bulk.failures {
                                            ui.label(format!("#{id}  {reason}"));
                                        }
                                    });
                                if ui.button("选中失败项").clicked() {
                                    self.selected_ids =
                                        self.bulk.failures.iter().map(|p| p.0).collect();
                                    self.clear_library_filters();
                                    self.view = ViewMode::Library;
                                    ui.close_menu();
                                }
                                if ui.button("关闭提示").clicked() {
                                    self.bulk.failures.clear();
                                }
                            },
                        );
                    }
                    if !self.guard.degraded.is_empty() {
                        ui.menu_button(format!("{} 张已导出 · 效果降级",self.guard.degraded.len()),|ui| {
                            egui::ScrollArea::vertical().max_height(210.).show(ui,|ui| {
                                for (id, reason) in &self.guard.degraded {
                                    ui.label(format!("#{id}  {reason}"));
                                }
                            });
                            if ui.button("选中降级项并重新导出").clicked() {
                                self.selected_ids = self.guard.degraded.iter().map(|p|p.0).collect();
                                self.clear_library_filters();
                                self.export_scope = ExportScope::Selected;
                                self.guard.preflight = None;
                                self.show_export = true;
                                ui.close_menu();
                            }
                            if ui.button("关闭提示").clicked() { self.guard.degraded.clear(); }
                        });
                    }
                    if !self.guard.failures.is_empty() {
                        ui.menu_button(
                            format!("{} 张导出失败", self.guard.failures.len()),
                            |ui| {
                                egui::ScrollArea::vertical()
                                    .max_height(210.)
                                    .show(ui, |ui| {
                                        for (id, err) in &self.guard.failures {
                                            ui.label(format!("#{id}  {err}"));
                                        }
                                    });
                            },
                        );
                        if ui.button("选中失败项").clicked() {
                            self.selected_ids =
                                self.guard.failures.iter().map(|(id, _)| *id).collect();
                            self.clear_library_filters();
                            self.export_scope = ExportScope::Selected;
                            self.guard.preflight = None;
                            self.show_export = true;
                        }
                        if ui.button("关闭").clicked() {
                            self.guard.failures.clear();
                        }
                    }
                });
            });
        }
        false
    }
}

impl PortraitApp {
    pub(super) fn ai_targets(&mut self) -> Vec<i64> {
        let mut ids = if !self.workspace_mode {
            Vec::new()
        } else {
            match self.guard.scope {
                0 => self
                    .visible_photos()
                    .iter()
                    .filter(|p| self.selected_ids.contains(&p.id))
                    .map(|p| p.id)
                    .collect(),
                1 => self
                    .photos
                    .iter()
                    .filter(|p| {
                        self.active_photo
                            .as_ref()
                            .is_some_and(|a| a.folder == p.folder)
                    })
                    .map(|p| p.id)
                    .collect(),
                _ => self.photos.iter().map(|p| p.id).collect(),
            }
        };
        if let Some(id) = self.active_id {
            if !self.workspace_mode {
                ids.push(id);
            }
        }
        ids
    }
    pub(super) fn forget_preview(&mut self, id: i64) {
        let _ = self.catalog.del_setting(&format!("pending_ai_{id}"));
        if self.guard.preview_id == Some(id) {
            self.guard.pending_recipe = None;
        }
    }
    pub(super) fn remember_preview(&mut self, id: i64, base: &Recipe, recipe: &Recipe) {
        if recipe == base {
            if self.guard.run_previews.remove(&id) {
                self.forget_preview(id);
            }
            return;
        }
        self.guard.run_previews.insert(id);
        let pending = (base.clone(), recipe.clone());
        self.guard.pending_recipe = Some(pending.clone());
        self.guard.preview_id = Some(id);
        if let Err(e) = self.catalog.set_setting(
            &format!("pending_ai_{id}"),
            &serde_json::json!(pending).to_string(),
        ) {
            self.ai_step_log.push(format!("草稿仅保留在内存中 · {e}"));
        }
    }
    pub(super) fn ai_controls(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        running: bool,
    ) {
        use crate::harness::pi::Mode;
        if self.workspace_mode && self.guard.policy.mode == Mode::Preview {
            self.guard.policy.mode = Mode::Advice;
        }
        ui.add_enabled_ui(!running, |ui| {
            ui.horizontal_wrapped(|ui| {
                let policy = &mut self.guard.policy;
                for (m, label) in [
                    (Mode::Advice, "只点评"),
                    (Mode::Preview, "出预览"),
                    (Mode::Apply, "直接应用"),
                ] {
                    if self.workspace_mode && m == Mode::Preview {
                        ui.add_enabled(false, egui::Button::new(label))
                            .on_disabled_hover_text("仅单张照片支持预览。处理多张照片时，请选择「只点评」或「直接应用」。");
                    } else {
                        let selected = policy.mode == m;
                        let text = if selected {
                            egui::RichText::new(label).color(INK).strong()
                        } else {
                            egui::RichText::new(label).color(INK_SUB)
                        };
                        let choice = ui.radio_value(&mut policy.mode, m, text);
                        if choice.changed() {
                            self.include_prior_session = false;
                        }
                        if policy.mode == m {
                            ui.painter().hline(
                                choice.rect.x_range(),
                                choice.rect.bottom() + 1.,
                                Stroke::new(2.0_f32, ACCENT),
                            );
                        }
                    }
                }
                if policy.mode != Mode::Advice {
                    ui.menu_button("权限", |ui| {
                        ui.checkbox(&mut policy.composition, "允许更改构图");
                        ui.checkbox(&mut policy.retouch, "允许修复与消除");
                    });
                }
            });
            if self.workspace_mode {
                ui.horizontal_wrapped(|ui| {
                    for (i, label) in ["已选", "当前目录", "全图库"].into_iter().enumerate()
                    {
                        if ui.radio_value(&mut self.guard.scope, i, label).changed() {
                            self.include_prior_session = false;
                        }
                    }
                    ui.label(format!("{} 张", self.ai_targets().len()));
                });
            }
        });
        if running {
            return;
        }
        let Some(id) = self.active_id else {
            return;
        };
        if self.guard.preview_id != Some(id) {
            self.guard.pending_recipe = self
                .catalog
                .get_setting(&format!("pending_ai_{id}"))
                .and_then(|s| serde_json::from_str(&s).ok());
            self.guard.preview_id = Some(id);
        }
        if self.guard.pending_recipe.is_some() {
            ui.horizontal_wrapped(|ui| {
                ui.label("待确认");
                if ui.button("查看").clicked() {
                    if let Some((base, r)) = &self.guard.pending_recipe {
                        let locks = self
                            .active_photo
                            .as_ref()
                            .map(|p| p.locks.as_slice())
                            .unwrap_or_default();
                        self.ai_preview_overlay = Some((
                            id,
                            crate::recipe::rebase_candidate(base, r, &self.draft, locks),
                        ));
                        self.sync_active_lut(frame);
                        self.reupload_inpainted_async(frame);
                    }
                }
                if ui.button("应用").clicked() {
                    if let (Some(row), Some((base, r))) =
                        (&self.active_photo, &self.guard.pending_recipe)
                    {
                        if matches!(row.state.as_str(), "已确认" | "跳过") {
                            self.notify(ctx, "照片受保护");
                            return;
                        }
                        self.draft =
                            crate::recipe::rebase_candidate(base, r, &self.draft, &row.locks);
                        self.ai_preview_overlay = None;
                        self.draft_dirty = true;
                        self.commit_draft_if_dirty_with_frame("应用 AI 预览", Some(frame));
                        if !self.draft_dirty {
                            self.forget_preview(id);
                        }
                        self.sync_active_lut(frame);
                        self.reupload_inpainted_async(frame);
                    }
                }
                if ui.button("放弃").clicked() {
                    self.forget_preview(id);
                    self.clear_ai_preview(frame);
                    self.sync_active_lut(frame);
                }
            });
        }
    }
}

pub struct CullSummary {
    pub indexed: usize,
    pub total: usize,
    pub suggestions: Option<(usize, usize)>,
}

/// Check sources off the UI thread. Re-check versions during delivery, since
/// files and catalog rows can still change after this dialog is dismissed.
pub(super) struct Preflight {
    targets: Vec<(i64, i64)>,
    pending: Option<mpsc::Receiver<Vec<String>>>,
    issues: Vec<String>,
    cancel: Arc<AtomicBool>,
}

impl Drop for Preflight {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

fn check_sources(
    cat: &Catalog,
    targets: &[(i64, i64)],
    onnx: &OnnxPackStatus,
    cancel: &AtomicBool,
) -> Vec<String> {
    let luts = cat.list_luts();
    let mut valid = HashMap::new();
    let mut issues = Vec::new();
    let full = OnnxPackStatus {
        runtime_dll_found: true,
        portrait: true,
        clothes: true,
        seg_model: true,
        depth_model: true,
        lama_model: true,
        ..Default::default()
    };
    for &(id, rev) in targets {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let Ok(p) = cat.get_photo(id) else {
            issues.push(format!("#{id} · 无法读取照片记录"));
            continue;
        };
        if p.rev != rev || !p.disk_path().is_file() {
            issues.push(format!("{} · 版本已变更或原片缺失", p.name));
            continue;
        }
        if let Some(plan) = &p.recipe.stack {
            if !cat.matches_source(&p, &plan.base)
                || plan.frames.iter().any(|(id, hash)| {
                    !cat.get_photo(*id)
                        .is_ok_and(|src| cat.matches_source(&src, hash) && src.disk_path().is_file())
                })
            {
                issues.push(format!("{} · 合成来源变更或缺失", p.name));
            }
        }
        if let Some(look) = p.recipe.look.as_ref().filter(|l| l.enabled) {
            if !*valid.entry(look.hash.clone()).or_insert_with(|| {
                luts.iter()
                    .any(|l| l.hash == look.hash && parse_cube_lut(Path::new(&l.path)).is_ok())
            }) {
                issues.push(format!("{} · LUT 无效，将跳过该照片", p.name));
            }
        }
        let missing = full.for_edit(&p.recipe, false).map_bits() & !onnx.map_bits();
        let mut names = Vec::new();
        for (i, n) in ["人像", "衣物", "深度", "主体"].into_iter().enumerate() {
            if missing & (1 << i) != 0 {
                names.push(n);
            }
        }
        if !p.recipe.inpaint_strokes.is_empty() && !(onnx.lama_model && onnx.runtime_dll_found) {
            names.push("消除");
        }
        if !names.is_empty() {
            issues.push(format!(
                "{} · 缺少{}模型，将使用基础效果或跳过该项",
                p.name,
                names.join("、")
            ));
        }
    }
    issues
}
impl PortraitApp {
    pub(super) fn preflight_ui(&mut self, ui: &mut egui::Ui) -> bool {
        let targets = self.export_targets();
        if targets.is_empty() {
            self.guard.preflight = None;
            return false;
        }
        if self
            .guard
            .preflight
            .as_ref()
            .is_none_or(|p| p.targets != targets)
        {
            let root = self.catalog.root_dir.clone();
            let onnx = self.onnx_status.clone();
            let (tx, rx) = mpsc::channel();
            let cancel = Arc::new(AtomicBool::new(false));
            self.guard.preflight = Some(Preflight {
                targets: targets.clone(),
                pending: Some(rx),
                issues: vec![],
                cancel: cancel.clone(),
            });
            let ctx = ui.ctx().clone();
            std::thread::spawn(move || {
                let issues = match Catalog::open(root) {
                    Ok(cat) => check_sources(&cat, &targets, &onnx, &cancel),
                    Err(e) => vec![format!("预检失败 · {e}")],
                };
                let _ = tx.send(issues);
                ctx.request_repaint();
            });
        }
        let Some(check) = &mut self.guard.preflight else {
            return false;
        };
        if let Some(rx) = &check.pending {
            match rx.try_recv() {
                Ok(items) => check.issues = items,
                Err(mpsc::TryRecvError::Empty) => {
                    ui.small("正在检查原片、合成来源、LUT 和模型…");
                    return false;
                }
                Err(_) => check.issues = vec!["预检未完成，请重新打开导出面板".into()],
            }
            check.pending = None;
        }
        if !check.issues.is_empty() {
            ui.collapsing(
                egui::RichText::new(format!("{} 项交付风险 · 查看详情", check.issues.len()))
                    .color(WARN),
                |ui| {
                    for message in check.issues.iter().take(50) {
                        ui.small(message);
                    }
                    if check.issues.len() > 50 {
                        ui.small("仅列出前 50 项");
                    }
                },
            );
        }
        true
    }
}

#[test]
fn preflight_checks_revision_source_and_fallbacks() -> anyhow::Result<()> {
    let root = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir_all(&root)?;
    let path = root.join("a.png");
    image::RgbaImage::new(12, 8).save(&path)?;
    let mut db = Catalog::open(root.join("db"))?;
    db.import_path(&path)?;
    let mut recipe = Recipe::default();
    recipe.effects.depth_haze = -15.;
    let row = db.save_recipe(1, 0, &recipe, "test", None)?;
    let check = |rev| {
        check_sources(
            &db,
            &[(1, rev)],
            &OnnxPackStatus::default(),
            &AtomicBool::new(false),
        )
    };
    assert!(check(0)[0].contains("版本"));
    assert!(check(row.rev)[0].contains("深度"));
    std::fs::remove_file(&path)?;
    assert!(check(row.rev)[0].contains("原片"));
    drop(db);
    std::fs::remove_dir_all(&root)?;
    Ok(())
}
