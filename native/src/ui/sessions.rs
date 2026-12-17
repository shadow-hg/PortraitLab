use super::*;
use crate::catalog::chat::{ChatHeader, Session};

#[derive(Default)]
pub(super) struct SessionBrowser {
    pub open: bool,
    rows: Vec<ChatHeader>,
    filter: String,
    rename: Option<(String, String)>,
    delete: Option<String>,
    archive: Option<String>,
}

impl PortraitApp {
    fn scope(&self) -> Option<i64> {
        if self.workspace_mode {
            None
        } else {
            self.active_id
        }
    }

    pub(super) fn flush_session(&mut self, ctx: &egui::Context) -> bool {
        if self.session.saved_len != self.session.entries.len() {
            if let Err(e) = self.catalog.save_session(&mut self.session) {
                self.notify(ctx, format!("会话未保存 · {e}"));
                return false;
            }
        }
        true
    }

    fn replace_session(&mut self, session: Session) {
        self.session = session;
        self.ai_candidates.clear();
        self.ai_active_candidate = None;
        self.candidate_photo = None;
        self.ai_step_log.clear();
        self.streaming_buf.clear();
        self.ai_progress = None;
        self.ai_preview_overlay = None;
        self.steer_input.clear();
        self.ai_steps_expanded = false;
        self.chat_input.clear();
    }

    pub(super) fn sync_session(&mut self, ctx: &egui::Context) -> bool {
        if self.ai_rx.is_some() || self.scope() == self.session.photo {
            return true;
        }
        if !self.flush_session(ctx) {
            return false;
        }
        match self.catalog.recent_session(self.scope()) {
            Ok(next) => {
                self.replace_session(next);
                true
            }
            Err(e) => {
                self.notify(ctx, format!("读取会话失败 · {e}"));
                false
            }
        }
    }

    fn new_session(&mut self, ctx: &egui::Context) {
        if self.ai_rx.is_some() || !self.flush_session(ctx) {
            return;
        }
        self.replace_session(Session::new(self.scope()));
        self.reference_path = None;
        self.reference_thumb = None;
        self.ai_roi = None;
        self.ai_roi_archived = false;
        self.browser.open = false;
        self.notify(ctx, "已新建会话");
    }

    pub(super) fn session_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            let width = (ui.available_width() - 128.0).max(48.0);
            let name = truncate_to_width(
                ui.painter(),
                self.session.label(),
                FontId::proportional(FONT_SM),
                width,
            );
            ui.label(egui::RichText::new(name).color(INK).size(FONT_SM))
                .on_hover_text(self.session.label());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if self.ai_rx.is_none() {
                    if ghost_button(ui, None, "+ 新建", false).clicked() {
                        self.new_session(ctx);
                    }
                    if ghost_button(ui, None, "会话", false)
                        .on_hover_text("查看、搜索和管理历史会话")
                        .clicked()
                    {
                        self.browser = SessionBrowser::default();
                        match self.catalog.sessions() {
                            Ok(rows) => {
                                self.browser.rows = rows;
                                self.browser.open = true;
                            }
                            Err(e) => self.notify(ctx, format!("加载会话失败 · {e}")),
                        }
                    }
                } else {
                    ui.label(egui::RichText::new("处理中").size(FONT_XS).color(ACCENT));
                }
            });
        });
        if self.session.through > 0 {
            ui.label(
                egui::RichText::new(format!(
                    "已压缩前 {} 条 · 本地保留全文",
                    self.session.through
                ))
                .size(FONT_XS)
                .color(MUTED),
            )
            .on_hover_text(&self.session.summary);
        }
    }

    pub(super) fn session_browser(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        enum Action {
            New,
            Open(String),
            Rename(String, String),
            Remove(String),
            Pin(String, bool),
            Compact,
            Copy,
            Close,
        }
        let mut action = None;
        let state = &mut self.browser;
        let modal = egui::Modal::new(egui::Id::new("session_manager")).show(ctx, |ui| {
            ui.set_width((ctx.screen_rect().width() - 80.0).min(560.0));
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("会话管理").font(bold_font(FONT_LG)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, "关闭", false, true).clicked() {
                        action = Some(Action::Close);
                    }
                    if primary_button(ui, None, "+ 新建会话", true).clicked() {
                        action = Some(Action::New);
                    }
                });
            });
            ui.add_space(6.0);
            if let Some(text) = &state.archive {
                ui.label("照片已移出图库 · 此会话只读");
                egui::ScrollArea::vertical()
                    .max_height(ctx.screen_rect().height() * 0.50)
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(text).wrap().selectable(true));
                    });
                if ui.button("返回会话列表").clicked() {
                    state.archive = None;
                }
                return;
            }
            ui.add(
                egui::TextEdit::singleline(&mut state.filter)
                    .hint_text("搜索会话名称或照片文件名")
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(4.0);
            let query = state.filter.trim().to_lowercase();
            egui::ScrollArea::vertical()
                .id_salt("sessions")
                .max_height(ctx.screen_rect().height() * 0.48)
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    let mut found = false;
                    for row in &state.rows {
                        let photo = row.photo.as_deref().unwrap_or("全图库");
                        if !query.is_empty()
                            && !row.title.to_lowercase().contains(&query)
                            && !photo.to_lowercase().contains(&query)
                        {
                            continue;
                        }
                        found = true;
                        let active = row.id == self.session.id;
                        let selected = state.delete.as_deref() == Some(&row.id);
                        let renaming = state.rename.as_ref().is_some_and(|r| r.0 == row.id);
                        ui.push_id(&row.id, |ui| {
                            egui::Frame::NONE
                                .fill(if active { SEL_BG } else { BG_CARD })
                                .inner_margin(Margin::same(8))
                                .corner_radius(5)
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    if selected {
                                        ui.horizontal(|ui| {
                                            ui.label("删除这条会话？照片和编辑历史会保留。");
                                            if ui.button("取消").clicked() {
                                                state.delete = None;
                                            }
                                            if ui
                                                .button(egui::RichText::new("确认删除").color(ERR))
                                                .clicked()
                                            {
                                                action = Some(Action::Remove(row.id.clone()));
                                            }
                                        });
                                    } else if renaming {
                                        ui.horizontal(|ui| {
                                            let (_, title) = state.rename.as_mut().unwrap();
                                            let edit = ui.add(
                                                egui::TextEdit::singleline(title)
                                                    .char_limit(80)
                                                    .desired_width(ui.available_width() - 130.0),
                                            );
                                            if (ui.button("保存").clicked()
                                                || (edit.lost_focus()
                                                    && ui.input(|i| {
                                                        i.key_pressed(egui::Key::Enter)
                                                    })))
                                                && !title.trim().is_empty()
                                            {
                                                action = Some(Action::Rename(
                                                    row.id.clone(),
                                                    title.trim().to_string(),
                                                ));
                                            }
                                            if ui.button("取消").clicked() {
                                                state.rename = None;
                                            }
                                        });
                                    } else {
                                        ui.horizontal(|ui| {
                                            let label = truncate_to_width(
                                                ui.painter(),
                                                &row.title,
                                                bold_font(FONT_SM),
                                                ui.available_width() - 205.0,
                                            );
                                            if ui
                                                .add(
                                                    egui::Label::new(
                                                        egui::RichText::new(label)
                                                            .font(bold_font(FONT_SM))
                                                            .color(if active {
                                                                ACCENT
                                                            } else {
                                                                INK
                                                            }),
                                                    )
                                                    .sense(egui::Sense::click()),
                                                )
                                                .on_hover_cursor(egui::CursorIcon::PointingHand)
                                                .on_hover_text(&row.title)
                                                .clicked()
                                            {
                                                action = Some(Action::Open(row.id.clone()));
                                            }
                                            ui.with_layout(
                                                egui::Layout::right_to_left(egui::Align::Center),
                                                |ui| {
                                                    ui.spacing_mut().item_spacing.x = 3.0;
                                                    if icon_button(
                                                        ui,
                                                        Icon::Trash,
                                                        "删除会话",
                                                        false,
                                                        true,
                                                    )
                                                    .clicked()
                                                    {
                                                        state.delete = Some(row.id.clone());
                                                        state.rename = None;
                                                    }
                                                    if ghost_button(ui, None, "重命名", false)
                                                        .clicked()
                                                    {
                                                        state.rename = Some((
                                                            row.id.clone(),
                                                            row.title.clone(),
                                                        ));
                                                        state.delete = None;
                                                    }
                                                    if ghost_button(
                                                        ui,
                                                        None,
                                                        if row.pinned {
                                                            "取消置顶"
                                                        } else {
                                                            "置顶"
                                                        },
                                                        row.pinned,
                                                    )
                                                    .clicked()
                                                    {
                                                        action = Some(Action::Pin(
                                                            row.id.clone(),
                                                            !row.pinned,
                                                        ));
                                                    }
                                                    if ghost_button(ui, None, "打开", false)
                                                        .clicked()
                                                    {
                                                        action = Some(Action::Open(row.id.clone()));
                                                    }
                                                },
                                            );
                                        });
                                        let date =
                                            chrono::DateTime::from_timestamp_millis(row.updated)
                                                .map(|v| {
                                                    v.with_timezone(&chrono::Local)
                                                        .format("%m-%d %H:%M")
                                                        .to_string()
                                                })
                                                .unwrap_or_default();
                                        ui.label(
                                            egui::RichText::new(format!("{date}    {photo}"))
                                                .size(FONT_XS)
                                                .color(MUTED),
                                        );
                                    }
                                });
                        });
                    }
                    if !found {
                        ui.label("没有匹配的会话");
                    }
                });
            ui.separator();
            ui.horizontal(|ui| {
                ui.label(format!("当前会话 · {} 条", self.session.entries.len()));
                if ui.button("复制全文").clicked() {
                    action = Some(Action::Copy);
                }
                if ui
                    .button("压缩上下文")
                    .on_hover_text("仅精简发给模型的历史，保留本地原文")
                    .clicked()
                {
                    action = Some(Action::Compact);
                }
            });
        });
        if modal.should_close() {
            self.browser.open = false;
        }
        let Some(action) = action else { return };
        let res = (|| -> anyhow::Result<()> {
            match action {
                Action::New => self.new_session(ctx),
                Action::Close => self.browser.open = false,
                Action::Copy => {
                    ctx.copy_text(self.session.transcript());
                    self.notify(ctx, "已复制会话全文");
                }
                Action::Compact => {
                    if self.session.compact(true) {
                        self.catalog.save_session(&mut self.session)?;
                        self.notify(ctx, "已压缩上下文，本地记录完整保留");
                    } else {
                        self.notify(ctx, "会话较短，暂时无需压缩");
                    }
                    self.browser.open = false;
                }
                Action::Open(id) => {
                    let next = self.catalog.session(&id)?;
                    if let Some(pid) = next.photo {
                        if self.catalog.get_photo(pid).is_ok() {
                            self.selected_ids.clear();
                            self.selected_ids.insert(pid);
                            self.open_photo(pid, frame, true);
                        } else {
                            self.browser.archive = Some(next.transcript());
                            return Ok(());
                        }
                    }
                    self.workspace_mode = next.photo.is_none();
                    self.replace_session(next);
                    self.reference_path = None;
                    self.reference_thumb = None;
                    self.ai_roi = None;
                    self.catalog.save_session(&mut self.session)?;
                    self.browser.open = false;
                }
                Action::Remove(id) => {
                    self.catalog.delete_session(&id)?;
                    if id == self.session.id {
                        self.new_session(ctx);
                    }
                    self.browser.delete = None;
                }
                Action::Pin(id, pin) => self.catalog.pin_session(&id, pin)?,
                Action::Rename(id, title) => {
                    self.catalog.rename_session(&id, &title)?;
                    if self.session.id == id {
                        self.session.title = title;
                    }
                    self.browser.rename = None;
                }
            }
            if self.browser.open {
                self.browser.rows = self.catalog.sessions()?;
            }
            Ok(())
        })();
        if let Err(e) = res {
            self.notify(ctx, format!("会话操作失败 · {e}"));
        }
    }
}
