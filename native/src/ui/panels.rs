use crate::gpu::{effective_dimensions, photo_uv_to_source_uv, GpuParams, ViewportPaintCallback};
use crate::image_io::sample_wb_eyedropper;
use crate::recipe::{
    blend_preset_recipe, compute_aspect_crop, default_curve, eval_monotone_curve,
    merge_preserving_locks, BrushStroke, MaskCombine, MaskKind, MaskLayer, Recipe, SemanticTarget,
    SpotHeal,
};
use crate::ui::icons::{
    bold_font, color_wheel, ghost_button, hsv_to_color32, icon_button, nav_tab_sized, paint_icon,
    primary_button, pro_slider, pro_slider_styled, segmented_control, truncate_to_width, Icon,
    SliderStyle, ACCENT, BG_CARD, BG_HEADER, BG_HOVER, BG_INPUT, BG_PANEL, BG_STAGE, DISABLED, ERR,
    FONT_MD, FONT_SM, FONT_XS, INK, INK_SUB, LINE, LINE_DARK, LINE_SUBTLE, MUTED, OK, SEL_BG, WARN,
};
use crate::ui::{
    draw_contained_thumb, zoom_around_cursor, CanvasTool, ChatEntry, CropDrag, InspectorTab,
    PortraitApp, ScopeMode,
};
use egui::{Color32, CornerRadius, FontId, Margin, Pos2, Rect, Sense, Stroke, Vec2};
use std::path::Path;
use std::sync::atomic::Ordering;

pub fn show_develop(app: &mut PortraitApp, ctx: &egui::Context, frame: &eframe::Frame) {
    // Reset transient hover preview each frame; Presets or AI Candidates set it before viewport paints!
    app.preset_hover = None;

    // 1. Collapsible Slim Bottom Filmstrip (80px, neutral darkroom #1E1E1E)
    if app.show_filmstrip {
        egui::TopBottomPanel::bottom("filmstrip")
            .exact_height(80.0)
            .frame(
                egui::Frame::NONE
                    .fill(BG_HEADER)
                    .stroke(Stroke::new(1.0_f32, LINE_DARK))
                    .inner_margin(Margin::symmetric(14, 8)),
            )
            .show(ctx, |ui| {
                let visible = app.visible_photos();
                let mut open_req = None;
                let mut ctx_act: Option<(i64, &'static str)> = None;
                let scope_title: String = if !app.folder_filter.is_empty() {
                    Path::new(&app.folder_filter)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&app.folder_filter)
                        .to_string()
                } else if !app.state_filter.is_empty() {
                    format!("筛选 · {}", app.state_filter)
                } else if app.star_filter > 0 {
                    format!("{}★ 以上", app.star_filter)
                } else {
                    "全部照片".into()
                };

                ui.horizontal_centered(|ui| {
                    let current = app.active_id.and_then(|id|visible.iter().position(|p|p.id==id));
                    // Keep the edited frame reachable after a rating or flag
                    // removes it from an active filter. Do not change the filter.
                    let pinned = app.active_id.filter(|_|current.is_none()).and_then(|id|
                        app.photos.iter().find(|p|p.id==id).cloned());
                    let extra=usize::from(pinned.is_some());
                    let count=visible.len()+extra;
                    let current=current.or_else(||pinned.as_ref().map(|_|0));
                    ui.vertical(|ui| {
                        ui.set_width(99.);
                        let st = truncate_to_width(
                            ui.painter(),
                            &scope_title,
                            bold_font(FONT_SM),
                            86.0,
                        );
                        ui.label(egui::RichText::new(st).font(bold_font(FONT_SM)).color(INK));
                        if let Some(i)=current {
                            ui.label(egui::RichText::new(if extra==1{"筛选外 · 当前".to_owned()}else{format!("{} / {}",i+1,count)}).font(FontId::monospace(FONT_XS)).color(MUTED));
                            if ui.small_button("定位当前").on_hover_text("将正在修图的照片移回胶片栏中央").clicked(){
                                app.develop.locate=true;
                            }
                        }else{
                            ui.small("未选择照片");
                        }
                    });
                    const STRIDE:f32=97.;
                    let mut strip=egui::ScrollArea::horizontal().id_salt("develop_thumbnails");
                    if std::mem::take(&mut app.develop.locate) {
                        if let Some(i)=current {
                            let offset=super::develop::center_offset(i,count,ui.available_width(),STRIDE);
                            let id=ui.make_persistent_id("develop_thumbnails");
                            egui::scroll_area::State::default().store(ui.ctx(),id);
                            strip=strip.horizontal_scroll_offset(offset);
                        }
                    }
                    strip.show_viewport(ui, |ui, viewport| {
                        let first = ((viewport.left() / STRIDE).floor() as usize).min(count);
                        let end = ((viewport.right() / STRIDE).ceil() as usize).min(count);
                        ui.set_min_width(count as f32 * STRIDE);
                        ui.horizontal_centered(|ui| {
                            ui.spacing_mut().item_spacing.x = 7.0;
                            ui.add_space(first as f32 * STRIDE);
                            let has_clip = app.clipboard_recipe.is_some();
                            for slot in first..end {
                                let p=match (&pinned,slot) {
                                    (Some(row),0)=>row,
                                    _=>&visible[slot-extra],
                                };
                                let origin = ui.cursor().left();
                                let is_act = app.active_id == Some(p.id);
                                let stroke = if is_act {
                                    Stroke::new(1.8_f32, ACCENT)
                                } else {
                                    Stroke::new(1.0_f32, LINE_SUBTLE)
                                };
                                let resp = egui::Frame::NONE
                                    .fill(BG_STAGE)
                                    .stroke(stroke)
                                    .corner_radius(CornerRadius::same(4))
                                    .inner_margin(Margin::same(2))
                                    .show(ui, |ui| {
                                        let sz = Vec2::new(82.0, 56.0);
                                        let (box_rect, _) =
                                            ui.allocate_exact_size(sz, Sense::hover());
                                        ui.painter().rect_filled(
                                            box_rect,
                                            CornerRadius::same(2),
                                            BG_STAGE,
                                        );
                                        if ui.is_rect_visible(box_rect) {
                                            if let Some(tex) = app.get_or_queue_thumb_for(p) {
                                                draw_contained_thumb(ui, box_rect, tex, 2);
                                            } else if p.edited {
                                                let state = if app
                                                    .failed_thumbs
                                                    .contains(&app.thumb_key(p))
                                                {
                                                    "无预览"
                                                } else {
                                                    "生成中…"
                                                };
                                                ui.painter().text(
                                                    box_rect.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    state,
                                                    FontId::proportional(FONT_XS),
                                                    INK_SUB,
                                                );
                                            }
                                        }
                                        if p.edited {
                                            ui.painter().circle_filled(
                                                Pos2::new(
                                                    box_rect.right() - 5.0,
                                                    box_rect.bottom() - 5.0,
                                                ),
                                                2.5,
                                                ACCENT,
                                            );
                                        }
                                    })
                                    .response
                                    .interact(Sense::click())
                                    .on_hover_text(&p.name);
                                let pid = p.id;
                                resp.context_menu(|ui| {
                                    if ui.button("标记留用").clicked() {
                                        ctx_act = Some((pid, "pick"));
                                        ui.close_menu();
                                    }
                                    if ui.button("标记淘汰").clicked() {
                                        ctx_act = Some((pid, "reject"));
                                        ui.close_menu();
                                    }
                                    if ui.button("创建虚拟副本").clicked() {
                                        ctx_act = Some((pid, "vc"));
                                        ui.close_menu();
                                    }
                                    ui.separator();
                                    if ui.button("复制调色配方").clicked() {
                                        ctx_act = Some((pid, "copy"));
                                        ui.close_menu();
                                    }
                                    if has_clip && ui.button("粘贴调色配方").clicked() {
                                        ctx_act = Some((pid, "paste"));
                                        ui.close_menu();
                                    }
                                });
                                if resp.clicked() {
                                    open_req = Some(p.id);
                                }
                                if slot + 1 < end {
                                    ui.add_space((origin + STRIDE - ui.cursor().left()).max(0.0));
                                }
                            }
                        });
                    });
                });
                if let Some((pid, act)) = ctx_act {
                    if app.active_id != Some(pid) {
                        app.open_photo(pid, frame, true);
                    }
                    if app.draft_dirty || app.active_id != Some(pid) {
                        return;
                    }
                    match act {
                        "pick" => app.flag_card(ctx, pid, 1),
                        "reject" => app.flag_card(ctx, pid, -1),
                        "vc" => app.create_virtual_copy_active(ctx, frame),
                        "copy" => app.copy_active_recipe(ctx),
                        "paste" => app.paste_recipe_to_active(ctx, frame),
                        _ => {}
                    }
                } else if let Some(id) = open_req {
                    app.open_photo(id, frame, true);
                }
            });
    }

    // Reserve enough space to interact with the canvas while resizing the inspector.
    if app.show_inspector {
        egui::SidePanel::right("inspector")
            .resizable(true)
            .default_width(348.0)
            .width_range(268.0..=(ctx.available_rect().width() - 160.0).max(268.0))
            .frame(
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE_DARK))
                    .inner_margin(Margin::same(0)),
            )
            .show(ctx, |ui| {
                let panel_w = ui.available_width();
                // Top 3 Inspector Tabs
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .inner_margin(Margin::same(0))
                    .show(ui, |ui| {
                        let tab_w = panel_w / 3.0;
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            if nav_tab_sized(
                                ui,
                                Icon::Film,
                                "预设",
                                app.tab == InspectorTab::Presets,
                                true,
                                Some(tab_w),
                            )
                            .clicked()
                            {
                                app.tab = InspectorTab::Presets;
                            }
                            if nav_tab_sized(
                                ui,
                                Icon::Sliders,
                                "调整",
                                app.tab == InspectorTab::Adjust,
                                true,
                                Some(tab_w),
                            )
                            .clicked()
                            {
                                app.tab = InspectorTab::Adjust;
                            }
                            let lbl = if app.ai_rx.is_some() {
                                "AI 运行中"
                            } else {
                                "AI 助手"
                            };
                            if nav_tab_sized(
                                ui,
                                Icon::Sparkles,
                                lbl,
                                app.tab == InspectorTab::AiChat,
                                true,
                                Some(tab_w),
                            )
                            .clicked()
                            {
                                app.tab = InspectorTab::AiChat;
                            }
                        });
                        let r = ui.min_rect();
                        ui.painter().line_segment(
                            [Pos2::new(r.left(), r.bottom()), Pos2::new(r.right(), r.bottom())],
                            Stroke::new(1.0_f32, LINE_SUBTLE),
                        );
                    });

                // Unified 36px Pure-Icon Canvas Tool Dock (Lightroom Develop-style — zero canvas obstruction!)
                egui::Frame::NONE
                    .fill(BG_HEADER)
                    .inner_margin(Margin::symmetric(12, 4))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let avail = ui.available_width();
                            let gap = ((avail - 7.0 * 30.0) / 6.0).clamp(4.0, 18.0);
                            ui.spacing_mut().item_spacing.x = gap;
                            let has_img = app.active_decoded.is_some();

                            if icon_button(
                                ui,
                                Icon::Hand,
                                "浏览与平移 (Space)",
                                app.canvas_tool == CanvasTool::Pan,
                                has_img,
                            )
                            .clicked()
                            {
                                app.canvas_tool = CanvasTool::Pan;
                            }
                            if icon_button(
                                ui,
                                Icon::Crop,
                                "裁切、旋转与拉直 (R)",
                                app.canvas_tool == CanvasTool::Crop,
                                has_img,
                            )
                            .clicked()
                            {
                                if app.canvas_tool == CanvasTool::Crop {
                                    app.canvas_tool = CanvasTool::Pan;
                                } else {
                                    app.enter_crop_mode();
                                }
                            }
                            if icon_button(
                                ui,
                                Icon::Pipette,
                                "白平衡吸管 (W)",
                                app.canvas_tool == CanvasTool::WbDropper,
                                has_img,
                            )
                            .clicked()
                            {
                                app.canvas_tool = if app.canvas_tool == CanvasTool::WbDropper {
                                    CanvasTool::Pan
                                } else {
                                    CanvasTool::WbDropper
                                };
                            }
                            if icon_button(
                                ui,
                                Icon::Brush,
                                "局部画笔蒙版 (B)",
                                app.canvas_tool == CanvasTool::Brush,
                                has_img,
                            )
                            .clicked()
                            {
                                if app.canvas_tool == CanvasTool::Brush {
                                    app.canvas_tool = CanvasTool::Pan;
                                } else {
                                    if app.ensure_brush_layer() != usize::MAX {
                                        app.canvas_tool = CanvasTool::Brush;
                                    } else {
                                        app.notify(ctx, "最多同时启用 16 层蒙版");
                                    }
                                }
                            }
                            if icon_button(
                                ui,
                                Icon::Heal,
                                "污点修复与仿制 (H)",
                                app.canvas_tool == CanvasTool::Heal,
                                has_img,
                            )
                            .clicked()
                            {
                                app.canvas_tool = if app.canvas_tool == CanvasTool::Heal {
                                    CanvasTool::Pan
                                } else {
                                    CanvasTool::Heal
                                };
                            }
                            if icon_button(
                                ui,
                                Icon::Eraser,
                                "大面积杂物消除 (E)",
                                app.canvas_tool == CanvasTool::Inpaint,
                                has_img,
                            )
                            .clicked()
                            {
                                app.canvas_tool = if app.canvas_tool == CanvasTool::Inpaint {
                                    CanvasTool::Pan
                                } else {
                                    CanvasTool::Inpaint
                                };
                            }
                            if icon_button(
                                ui,
                                Icon::Roi,
                                "圈选区域交给 AI 精修 (Q)",
                                app.canvas_tool == CanvasTool::AiRoi,
                                has_img,
                            )
                            .clicked()
                            {
                                app.canvas_tool = if app.canvas_tool == CanvasTool::AiRoi {
                                    CanvasTool::Pan
                                } else {
                                    CanvasTool::AiRoi
                                };
                            }
                        });
                    });
                let sep = ui.available_rect_before_wrap();
                ui.painter().line_segment(
                    [sep.left_top(), Pos2::new(sep.right(), sep.top())],
                    Stroke::new(1.0_f32, LINE_DARK),
                );

                match app.tab {
                    InspectorTab::Presets => show_presets_panel(app, ctx, frame, ui),
                    InspectorTab::Adjust => show_adjust_panel(app, ctx, frame, ui),
                    InspectorTab::AiChat => show_chat_panel(app, ctx, frame, ui),
                }
            });
    }

    // 3. Central Unobstructed DX12 GPU Viewport
    let stage_fill = app.stage_bg_color();
    // Keep the canvas pan gesture out of the panel's resize hit area. The canvas
    // is rendered last and would otherwise take pointer presses on the shared edge.
    let grab = if app.show_inspector {
        ctx.style().interaction.resize_grab_radius_side.ceil() as i8
    } else {
        0
    };
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(stage_fill).inner_margin(Margin { right: grab, ..Default::default() }))
        .show(ctx, |ui| {
            show_viewport(app, ctx, frame, ui);
        });
}

fn show_viewport(
    app: &mut PortraitApp,
    ctx: &egui::Context,
    frame: &eframe::Frame,
    ui: &mut egui::Ui,
) {
    let toolbar_h = 42.0;
    let avail = ui.available_size();
    let stage_h = (avail.y - toolbar_h).max(160.0);
    let stage_fill = app.stage_bg_color();

    let (stage_rect, stage_resp) =
        ui.allocate_exact_size(Vec2::new(avail.x, stage_h), Sense::click_and_drag());
    ui.painter().rect_filled(stage_rect, 0.0, stage_fill);

    let mut true_100_zoom = 2.0f32;
    let in_crop = app.canvas_tool == CanvasTool::Crop;
    let show_before = app.show_original || app.hold_original;

    if let Some(decoded) = app.active_decoded.clone() {
        let preview_turn=if in_crop {0}else{app.develop.view_turn};
        let rotation=if in_crop {app.develop.crop_turn}else{0};
        let (rot_w, rot_h) = if (app.draft.geometry.turn+rotation) % 2 == 1 {
            (decoded.height, decoded.width)
        } else {
            (decoded.width, decoded.height)
        };
        let (eff_w, eff_h) = if in_crop {
            (rot_w, rot_h)
        } else {
            effective_dimensions(decoded.width, decoded.height, &app.draft.geometry)
        };
        let original_dims=effective_dimensions(decoded.orig_width,decoded.orig_height,&app.draft.geometry);
        let ((eff_w,eff_h),orig_eff_w)=if preview_turn%2==1 {((eff_h,eff_w),original_dims.1)}else{((eff_w,eff_h),original_dims.0)};
        let img_aspect = (eff_w as f32 / eff_h.max(1) as f32).max(0.05);

        let pad_x = 38.0;
        let pad_top = 18.0;
        let pad_bot = if in_crop && stage_rect.width()<800. {92.} else if app.canvas_tool != CanvasTool::Pan { 56.0 } else { 18.0 };

        // Optional Reference Split View
        let active_stage_rect = if app.ref_split_view && app.reference_thumb.is_some() {
            let mid_x = stage_rect.center().x;
            let left_r = Rect::from_min_max(
                Pos2::new(stage_rect.left() + 14.0, stage_rect.top() + 18.0),
                Pos2::new(mid_x - 8.0, stage_rect.bottom() - 18.0),
            );
            if let Some(ref_tex) = app.reference_thumb.clone() {
                draw_contained_thumb(ui, left_r, &ref_tex, 4);
                let tag_r = Rect::from_min_size(
                    Pos2::new(left_r.left() + 8.0, left_r.top() + 8.0),
                    Vec2::new(72.0, 22.0),
                );
                ui.painter().rect_filled(
                    tag_r,
                    CornerRadius::same(4),
                    Color32::from_rgba_unmultiplied(16, 16, 16, 215),
                );
                ui.painter().text(
                    tag_r.center(),
                    egui::Align2::CENTER_CENTER,
                    "参考对照",
                    FontId::proportional(FONT_XS),
                    INK,
                );
            }
            ui.painter().line_segment(
                [Pos2::new(mid_x, stage_rect.top()), Pos2::new(mid_x, stage_rect.bottom())],
                Stroke::new(1.0_f32, LINE_SUBTLE),
            );
            Rect::from_min_max(Pos2::new(mid_x + 4.0, stage_rect.top()), stage_rect.max)
        } else {
            stage_rect
        };

        let content_rect = Rect::from_min_max(
            Pos2::new(active_stage_rect.left() + pad_x, active_stage_rect.top() + pad_top),
            Pos2::new(active_stage_rect.right() - pad_x, active_stage_rect.bottom() - pad_bot),
        );
        let max_w = content_rect.width().max(32.0);
        let max_h = content_rect.height().max(32.0);
        let (draw_w, draw_h) = if max_w / max_h > img_aspect {
            (max_h * img_aspect, max_h)
        } else {
            (max_w, max_w / img_aspect)
        };
        let draw_rect = Rect::from_center_size(content_rect.center(), Vec2::new(draw_w, draw_h));
        let ppp = ctx.pixels_per_point().max(0.1);
        true_100_zoom = (orig_eff_w as f32 / (draw_w * ppp).max(1.0)).max(1.0);

        // Cursor-anchored scroll zoom!
        if stage_resp.hovered() && !in_crop {
            let scroll = ctx.input(|i| i.raw_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let old_z = app.zoom;
                let factor = if scroll > 0.0 { 1.15 } else { 1.0 / 1.15 };
                let new_z = (old_z * factor).clamp(1.0, 12.0_f32.max(true_100_zoom));
                let cnorm = ctx
                    .pointer_hover_pos()
                    .map(|p| {
                        [
                            (p.x - draw_rect.left()) / draw_rect.width().max(1.0),
                            (p.y - draw_rect.top()) / draw_rect.height().max(1.0),
                        ]
                    })
                    .unwrap_or([0.5, 0.5]);
                app.pan = zoom_around_cursor(old_z, new_z, app.pan, cnorm);
                app.zoom = if new_z <= 1.02 { 1.0 } else { new_z };
            }
        }
        // Cursor-anchored double-click 100% toggle!
        if stage_resp.double_clicked() && app.canvas_tool == CanvasTool::Pan {
            if app.zoom > 1.05 {
                app.zoom = 1.0;
                app.pan = [0.0, 0.0];
            } else {
                let target_z = true_100_zoom.max(1.0);
                let cnorm = stage_resp
                    .interact_pointer_pos()
                    .map(|p| {
                        [
                            (p.x - draw_rect.left()) / draw_rect.width().max(1.0),
                            (p.y - draw_rect.top()) / draw_rect.height().max(1.0),
                        ]
                    })
                    .unwrap_or([0.5, 0.5]);
                app.pan = zoom_around_cursor(1.0, target_z, [0.0, 0.0], cnorm);
                app.zoom = target_z;
            }
        }

        let view_w = if in_crop { 1.0 } else { 1.0 / app.zoom };
        let view_h = if in_crop { 1.0 } else { 1.0 / app.zoom };
        let max_pan = (1.0 - view_w) * 0.5;
        app.pan[0] = app.pan[0].clamp(-max_pan, max_pan);
        app.pan[1] = app.pan[1].clamp(-max_pan, max_pan);
        let view_rect = if in_crop {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            [
                0.5 - view_w * 0.5 + app.pan[0],
                0.5 - view_h * 0.5 + app.pan[1],
                view_w,
                view_h,
            ]
        };

        let crop_box = if in_crop {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            app.draft.geometry.crop.unwrap_or([0.0, 0.0, 1.0, 1.0])
        };
        let pos_to_view_uv = |pos: Pos2| -> [f32; 2] {
            let sx = ((pos.x - draw_rect.left()) / draw_rect.width().max(1.0)).clamp(0.0, 1.0);
            let sy = ((pos.y - draw_rect.top()) / draw_rect.height().max(1.0)).clamp(0.0, 1.0);
            super::develop::rotate_point([view_rect[0] + sx * view_rect[2], view_rect[1] + sy * view_rect[3]],4-preview_turn)
        };
        let view_uv_to_pos = |vuv: [f32; 2]| -> Pos2 {
            let vuv=super::develop::rotate_point(vuv,preview_turn);
            let sx = (vuv[0] - view_rect[0]) / view_rect[2].max(1e-4);
            let sy = (vuv[1] - view_rect[1]) / view_rect[3].max(1e-4);
            Pos2::new(
                draw_rect.left() + sx * draw_rect.width(),
                draw_rect.top() + sy * draw_rect.height(),
            )
        };
        let pos_to_puv = |pos: Pos2| -> [f32; 2] {
            let vuv = pos_to_view_uv(pos);
            [
                (crop_box[0] + vuv[0] * crop_box[2]).clamp(0.0, 1.0),
                (crop_box[1] + vuv[1] * crop_box[3]).clamp(0.0, 1.0),
            ]
        };
        let puv_to_pos = |puv: [f32; 2]| -> Pos2 {
            let vuv = [
                (puv[0] - crop_box[0]) / crop_box[2].max(1e-4),
                (puv[1] - crop_box[1]) / crop_box[3].max(1e-4),
            ];
            view_uv_to_pos(vuv)
        };

        let layers_locked = app
            .active_photo
            .as_ref()
            .is_some_and(|p| p.locks.iter().any(|l| l == "layers"));
        let wb_locked = app
            .active_photo
            .as_ref()
            .is_some_and(|p| p.locks.iter().any(|l| l == "whiteBalance"));
        let crop_locked = app
            .active_photo
            .as_ref()
            .is_some_and(|p| p.locks.iter().any(|l| l == "crop"));

        // Spacebar OR Middle-Mouse temporary Pan override with proper Grab / Grabbing cursor!
        let space_pan = ctx.input(|i| i.key_down(egui::Key::Space)) && !ctx.wants_keyboard_input();
        let mid_pan = ctx.input(|i| i.pointer.button_down(egui::PointerButton::Middle));
        let active_tool = if space_pan || mid_pan {
            CanvasTool::Pan
        } else {
            app.canvas_tool
        };
        if (space_pan || mid_pan) && stage_resp.hovered() {
            ctx.set_cursor_icon(if stage_resp.dragged() || mid_pan {
                egui::CursorIcon::Grabbing
            } else {
                egui::CursorIcon::Grab
            });
        }

        // Handle middle-mouse pan directly so any tool can pan effortlessly
        if app.develop.portrait_open && app.canvas_tool == CanvasTool::Pan && stage_resp.clicked() {
            if let Some(pos) = stage_resp
                .interact_pointer_pos()
                .filter(|p| draw_rect.contains(*p))
            {
                let [x, y] = photo_uv_to_source_uv(
                    pos_to_puv(pos),
                    &app.draft,
                    decoded.width,
                    decoded.height,
                );
                if let Some(i) = app
                    .develop
                    .bounds
                    .iter()
                    .position(|b| x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3])
                {
                    app.active_person = i as u8 + 1;
                }
            }
        }
        if mid_pan && stage_resp.hovered() && app.zoom > 1.01 {
            let d = ctx.input(|i| i.pointer.delta());
            if d.length_sq() > 0.0 {
                app.pan[0] = (app.pan[0] - d.x / (draw_rect.width() * app.zoom))
                    .clamp(-max_pan, max_pan);
                app.pan[1] = (app.pan[1] - d.y / (draw_rect.height() * app.zoom))
                    .clamp(-max_pan, max_pan);
            }
        }

        match active_tool {
            CanvasTool::Pan => {
                // Split divider hover cursor
                if app.compare_split && !show_before && stage_resp.hovered() {
                    let sx = draw_rect.left() + draw_rect.width() * app.split_pos;
                    if let Some(pos) = ctx.pointer_hover_pos() {
                        if (pos.x - sx).abs() <= 14.0 && draw_rect.contains(pos) {
                            ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        }
                    }
                } else if app.zoom > 1.01 && stage_resp.hovered() {
                    ctx.set_cursor_icon(if stage_resp.dragged() {
                        egui::CursorIcon::Grabbing
                    } else {
                        egui::CursorIcon::Grab
                    });
                }

                // On-canvas Gradient / Radial mask handles when overlay is on
                let mut mask_handle_active = false;
                if app.mask_overlay && !layers_locked {
                    if let Some(layer) = app.draft.layers.get(app.selected_layer) {
                        if matches!(layer.kind, MaskKind::Gradient | MaskKind::Radial) {
                            let handles: Vec<(u8, Pos2)> = match layer.kind {
                                MaskKind::Gradient => {
                                    vec![(0, puv_to_pos(layer.start)), (1, puv_to_pos(layer.end))]
                                }
                                MaskKind::Radial => vec![
                                    (0, puv_to_pos(layer.center)),
                                    (
                                        1,
                                        puv_to_pos([
                                            (layer.center[0] + layer.radius[0]).min(1.0),
                                            layer.center[1],
                                        ]),
                                    ),
                                    (
                                        2,
                                        puv_to_pos([
                                            layer.center[0],
                                            (layer.center[1] + layer.radius[1]).min(1.0),
                                        ]),
                                    ),
                                ],
                                _ => Vec::new(),
                            };
                            if stage_resp.drag_started() {
                                if let Some(pos) = stage_resp.interact_pointer_pos() {
                                    app.dragging_mask_handle = handles
                                        .iter()
                                        .find(|(_, hp)| pos.distance(*hp) <= 14.0)
                                        .map(|(id, _)| *id);
                                }
                            }
                            if let Some(hid) = app.dragging_mask_handle {
                                mask_handle_active = true;
                                if stage_resp.dragged() {
                                    if let Some(pos) = stage_resp.interact_pointer_pos() {
                                        let puv = pos_to_puv(pos);
                                        if let Some(l) = app.draft.layers.get_mut(app.selected_layer)
                                        {
                                            match (l.kind, hid) {
                                                (MaskKind::Gradient, 0) => l.start = puv,
                                                (MaskKind::Gradient, 1) => l.end = puv,
                                                (MaskKind::Radial, 0) => l.center = puv,
                                                (MaskKind::Radial, 1) => {
                                                    l.radius[0] =
                                                        (puv[0] - l.center[0]).abs().clamp(0.03, 1.0);
                                                }
                                                (MaskKind::Radial, 2) => {
                                                    l.radius[1] =
                                                        (puv[1] - l.center[1]).abs().clamp(0.03, 1.0);
                                                }
                                                _ => {}
                                            }
                                            app.draft_dirty = true;
                                            app.hist_dirty = true;
                                        }
                                    }
                                }
                                if stage_resp.drag_stopped() {
                                    app.dragging_mask_handle = None;
                                    app.commit_draft_if_dirty_with_frame("调整蒙版范围", Some(frame));
                                }
                            }
                        }
                    }
                }
                if !mask_handle_active {
                    if stage_resp.drag_started() {
                        if app.compare_split && !show_before {
                            let sx = draw_rect.left() + draw_rect.width() * app.split_pos;
                            if let Some(pos) = stage_resp.interact_pointer_pos() {
                                app.dragging_split =
                                    (pos.x - sx).abs() <= 18.0 || app.zoom <= 1.01;
                            }
                        } else {
                            app.dragging_split = false;
                        }
                    }
                    if stage_resp.dragged() {
                        let d = stage_resp.drag_delta();
                        if app.compare_split && app.dragging_split {
                            if let Some(pos) = stage_resp.interact_pointer_pos() {
                                app.split_pos = ((pos.x - draw_rect.left()) / draw_rect.width())
                                    .clamp(0.04, 0.96);
                            }
                        } else if app.zoom > 1.01 {
                            app.pan[0] -= d.x / (draw_rect.width() * app.zoom);
                            app.pan[1] -= d.y / (draw_rect.height() * app.zoom);
                        }
                    }
                    if stage_resp.drag_stopped() {
                        app.dragging_split = false;
                    }
                }
            }
            CanvasTool::WbDropper => {
                if stage_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if stage_resp.clicked() {
                    if let Some(pos) = stage_resp.interact_pointer_pos() {
                        if draw_rect.contains(pos) {
                            if wb_locked {
                                app.notify(ctx, "白平衡已锁定，请先解锁");
                            } else {
                                let puv = pos_to_puv(pos);
                                let suv = photo_uv_to_source_uv(
                                    puv,
                                    &app.draft,
                                    decoded.width,
                                    decoded.height,
                                );
                                let (temp, tint) = sample_wb_eyedropper(&decoded, suv);
                                app.draft.wb.temp = temp;
                                app.draft.wb.tint = tint;
                                app.draft_dirty = true;
                                app.hist_dirty = true;
                                app.commit_draft_if_dirty_with_frame("白平衡吸管", Some(frame));
                                app.notify(
                                    ctx,
                                    format!("白平衡校准 · {:.0}K / 色调 {:+.0}", temp, tint),
                                );
                                app.canvas_tool = CanvasTool::Pan;
                            }
                        }
                    }
                }
            }
            CanvasTool::Crop => {
                let c = app.crop_draft;
                let cr = Rect::from_min_size(
                    Pos2::new(
                        draw_rect.left() + c[0] * draw_rect.width(),
                        draw_rect.top() + c[1] * draw_rect.height(),
                    ),
                    Vec2::new(c[2] * draw_rect.width(), c[3] * draw_rect.height()),
                );
                // Directional cursor feedback on crop box handles + outside-box rotate!
                let hit_crop = |pos: Pos2| -> Option<CropDrag> {
                    let hr = 14.0;
                    if pos.distance(cr.left_top()) <= hr {
                        Some(CropDrag::TopLeft)
                    } else if pos.distance(cr.right_top()) <= hr {
                        Some(CropDrag::TopRight)
                    } else if pos.distance(cr.left_bottom()) <= hr {
                        Some(CropDrag::BottomLeft)
                    } else if pos.distance(cr.right_bottom()) <= hr {
                        Some(CropDrag::BottomRight)
                    } else if (pos.x - cr.left()).abs() <= 10.0 && pos.y >= cr.top() && pos.y <= cr.bottom() {
                        Some(CropDrag::Left)
                    } else if (pos.x - cr.right()).abs() <= 10.0 && pos.y >= cr.top() && pos.y <= cr.bottom() {
                        Some(CropDrag::Right)
                    } else if (pos.y - cr.top()).abs() <= 10.0 && pos.x >= cr.left() && pos.x <= cr.right() {
                        Some(CropDrag::Top)
                    } else if (pos.y - cr.bottom()).abs() <= 10.0 && pos.x >= cr.left() && pos.x <= cr.right() {
                        Some(CropDrag::Bottom)
                    } else if cr.contains(pos) {
                        Some(CropDrag::Move)
                    } else if stage_rect.contains(pos) && !crop_locked {
                        Some(CropDrag::Rotate)
                    } else {
                        None
                    }
                };

                if stage_resp.hovered() {
                    if let Some(pos) = ctx.pointer_hover_pos() {
                        let cursor = match app.crop_drag.or_else(|| hit_crop(pos)) {
                            Some(CropDrag::TopLeft | CropDrag::BottomRight) => {
                                egui::CursorIcon::ResizeNwSe
                            }
                            Some(CropDrag::TopRight | CropDrag::BottomLeft) => {
                                egui::CursorIcon::ResizeNeSw
                            }
                            Some(CropDrag::Left | CropDrag::Right) => {
                                egui::CursorIcon::ResizeHorizontal
                            }
                            Some(CropDrag::Top | CropDrag::Bottom) => {
                                egui::CursorIcon::ResizeVertical
                            }
                            Some(CropDrag::Move) => egui::CursorIcon::Move,
                            Some(CropDrag::Rotate) => {
                                if app.crop_drag == Some(CropDrag::Rotate) {
                                    egui::CursorIcon::Grabbing
                                } else {
                                    egui::CursorIcon::Alias
                                }
                            }
                            None => egui::CursorIcon::Default,
                        };
                        ctx.set_cursor_icon(cursor);
                    }
                }
                if stage_resp.drag_started() {
                    if let Some(pos) = stage_resp.interact_pointer_pos() {
                        app.crop_drag = hit_crop(pos);
                    }
                }
                if stage_resp.dragged() {
                    if let Some(mode) = app.crop_drag {
                        let d = stage_resp.drag_delta();
                        if mode == CropDrag::Rotate {
                            if !crop_locked {
                                if let Some(pos) = stage_resp.interact_pointer_pos() {
                                    let prev = pos - d;
                                    let ctr = draw_rect.center();
                                    let a0 = (prev.y - ctr.y).atan2(prev.x - ctr.x);
                                    let a1 = (pos.y - ctr.y).atan2(pos.x - ctr.x);
                                    let mut da = (a1 - a0).to_degrees();
                                    if da > 180.0 {
                                        da -= 360.0;
                                    } else if da < -180.0 {
                                        da += 360.0;
                                    }
                                    app.develop.crop_angle=(app.develop.crop_angle+da).clamp(-45.,45.);
                                }
                            }
                        } else {
                            let dx = d.x / draw_rect.width().max(1.0);
                            let dy = d.y / draw_rect.height().max(1.0);
                            let mut x0 = app.crop_draft[0];
                            let mut y0 = app.crop_draft[1];
                            let mut x1 = x0 + app.crop_draft[2];
                            let mut y1 = y0 + app.crop_draft[3];
                            const MIN_S: f32 = 0.08;
                            match mode {
                                CropDrag::Move => {
                                    let w = x1 - x0;
                                    let h = y1 - y0;
                                    x0 = (x0 + dx).clamp(0.0, 1.0 - w);
                                    y0 = (y0 + dy).clamp(0.0, 1.0 - h);
                                    x1 = x0 + w;
                                    y1 = y0 + h;
                                }
                                CropDrag::TopLeft => {
                                    x0 = (x0 + dx).clamp(0.0, x1 - MIN_S);
                                    y0 = (y0 + dy).clamp(0.0, y1 - MIN_S);
                                }
                                CropDrag::TopRight => {
                                    x1 = (x1 + dx).clamp(x0 + MIN_S, 1.0);
                                    y0 = (y0 + dy).clamp(0.0, y1 - MIN_S);
                                }
                                CropDrag::BottomLeft => {
                                    x0 = (x0 + dx).clamp(0.0, x1 - MIN_S);
                                    y1 = (y1 + dy).clamp(y0 + MIN_S, 1.0);
                                }
                                CropDrag::BottomRight => {
                                    x1 = (x1 + dx).clamp(x0 + MIN_S, 1.0);
                                    y1 = (y1 + dy).clamp(y0 + MIN_S, 1.0);
                                }
                                CropDrag::Left => x0 = (x0 + dx).clamp(0.0, x1 - MIN_S),
                                CropDrag::Right => x1 = (x1 + dx).clamp(x0 + MIN_S, 1.0),
                                CropDrag::Top => y0 = (y0 + dy).clamp(0.0, y1 - MIN_S),
                                CropDrag::Bottom => y1 = (y1 + dy).clamp(y0 + MIN_S, 1.0),
                                CropDrag::Rotate => {}
                            }
                            if let Some(target_ar) = app.crop_aspect {
                                if mode != CropDrag::Move {
                                    let img_ar = rot_w as f32 / rot_h.max(1) as f32;
                                    let uv_ratio = target_ar / img_ar;
                                    let nw = x1 - x0;
                                    let mut nh = (nw / uv_ratio).clamp(MIN_S, 1.0);
                                    let mut nw_clamped = nw;
                                    if y0 + nh > 1.0 {
                                        nh = (1.0 - y0).max(MIN_S);
                                        nw_clamped = (nh * uv_ratio).min(1.0 - x0);
                                    }
                                    if matches!(
                                        mode,
                                        CropDrag::TopLeft | CropDrag::TopRight | CropDrag::Top
                                    ) {
                                        y0 = (y1 - nh).max(0.0);
                                        nh = y1 - y0;
                                        nw_clamped = (nh * uv_ratio).min(
                                            if matches!(mode, CropDrag::TopLeft) {
                                                x1
                                            } else {
                                                1.0 - x0
                                            },
                                        );
                                        if matches!(mode, CropDrag::TopLeft) {
                                            x0 = (x1 - nw_clamped).max(0.0);
                                        } else {
                                            x1 = (x0 + nw_clamped).min(1.0);
                                        }
                                    } else {
                                        x1 = (x0 + nw_clamped).min(1.0);
                                        y1 = (y0 + nh).min(1.0);
                                    }
                                }
                            }
                            app.crop_draft =
                                [x0, y0, (x1 - x0).max(MIN_S), (y1 - y0).max(MIN_S)];
                        }
                    }
                }
                if stage_resp.drag_stopped() {
                    app.crop_drag = None;
                }
            }
            CanvasTool::Brush => {
                if stage_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::None);
                }
                if !layers_locked {
                    if stage_resp.drag_started() || stage_resp.clicked() {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            if draw_rect.contains(pos) {
                                let idx = app.ensure_brush_layer();
                                let puv = pos_to_puv(pos);
                                if let Some(layer) = app.draft.layers.get_mut(idx) {
                                    layer.strokes.push(BrushStroke {
                                        filled: false,
                                        points: vec![puv],
                                        radius: app.brush_radius
                                            * (rot_w as f32 * crop_box[2])
                                                .min(rot_h as f32 * crop_box[3])
                                            / rot_w.min(rot_h).max(1) as f32,
                                        erase: app.brush_erase,
                                    });
                                    app.active_brush_stroke = true;
                                    app.draft_dirty = true;
                                    app.hist_dirty = true;
                                }
                            }
                        }
                    }
                    if stage_resp.dragged() && app.active_brush_stroke {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            let puv = pos_to_puv(pos);
                            if let Some(layer) = app.draft.layers.get_mut(app.selected_layer) {
                                if let Some(st) = layer.strokes.last_mut() {
                                    let step_min = (app.brush_radius * 0.16).max(0.002);
                                    let append = st.points.last().is_none_or(|lp| {
                                        let dx = lp[0] - puv[0];
                                        let dy = lp[1] - puv[1];
                                        (dx * dx + dy * dy).sqrt() >= step_min
                                    });
                                    if append {
                                        st.points.push(puv);
                                        app.draft_dirty = true;
                                        app.hist_dirty = true;
                                    }
                                }
                            }
                        }
                    }
                    if (stage_resp.drag_stopped() || stage_resp.clicked())
                        && app.active_brush_stroke
                    {
                        app.active_brush_stroke = false;
                        app.commit_draft_if_dirty_with_frame("画笔蒙版涂抹", Some(frame));
                    }
                }
            }
            CanvasTool::Heal => {
                if stage_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::None);
                }
                if !layers_locked {
                    if stage_resp.secondary_clicked() {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            let hit = app.draft.spots.iter().enumerate().find_map(|(i, sp)| {
                                if pos.distance(puv_to_pos(sp.dst)) <= 16.0
                                    || pos.distance(puv_to_pos(sp.src)) <= 14.0
                                {
                                    Some(i)
                                } else {
                                    None
                                }
                            });
                            if let Some(idx) = hit {
                                app.draft.spots.remove(idx);
                                app.selected_spot = None;
                                app.draft_dirty = true;
                                app.hist_dirty = true;
                                app.commit_draft_if_dirty_with_frame("删除修复点", Some(frame));
                            }
                        }
                    }
                    if stage_resp.drag_started() {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            app.dragging_spot =
                                app.draft.spots.iter().enumerate().find_map(|(i, sp)| {
                                    if pos.distance(puv_to_pos(sp.src)) <= 14.0 {
                                        Some((i, true))
                                    } else if pos.distance(puv_to_pos(sp.dst)) <= 16.0 {
                                        Some((i, false))
                                    } else {
                                        None
                                    }
                                });
                            if let Some((idx, _)) = app.dragging_spot {
                                app.selected_spot = Some(idx);
                            }
                        }
                    }
                    if stage_resp.dragged() {
                        if let (Some((idx, is_src)), Some(pos)) =
                            (app.dragging_spot, stage_resp.interact_pointer_pos())
                        {
                            let puv = pos_to_puv(pos);
                            if let Some(sp) = app.draft.spots.get_mut(idx) {
                                if is_src {
                                    sp.src = puv;
                                } else {
                                    sp.dst = puv;
                                }
                                app.draft_dirty = true;
                                app.hist_dirty = true;
                            }
                        }
                    }
                    if stage_resp.drag_stopped() && app.dragging_spot.is_some() {
                        app.dragging_spot = None;
                        app.commit_draft_if_dirty_with_frame("调整修复位置", Some(frame));
                    }
                    if stage_resp.clicked() && app.dragging_spot.is_none() {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            if draw_rect.contains(pos) {
                                let hit_existing =
                                    app.draft.spots.iter().enumerate().find_map(|(i, sp)| {
                                        if pos.distance(puv_to_pos(sp.dst)) <= 14.0 {
                                            Some(i)
                                        } else {
                                            None
                                        }
                                    });
                                if let Some(idx) = hit_existing {
                                    app.selected_spot = Some(idx);
                                } else if app.draft.spots.len() < 32 {
                                    let dst = pos_to_puv(pos);
                                    let off = (app.heal_radius * 2.4).max(0.045);
                                    let sx = if dst[0] + off <= 0.96 {
                                        dst[0] + off
                                    } else {
                                        (dst[0] - off).max(0.04)
                                    };
                                    app.draft.spots.push(SpotHeal {
                                        dst,
                                        src: [sx, dst[1]],
                                        radius: app.heal_radius,
                                        feather: 60.0,
                                        clone_mode: app.heal_clone,
                                        opacity: 100.0,
                                    });
                                    app.selected_spot = Some(app.draft.spots.len() - 1);
                                    app.draft_dirty = true;
                                    app.hist_dirty = true;
                                    app.commit_draft_if_dirty_with_frame(
                                        if app.heal_clone { "仿制图章" } else { "污点修复" },
                                        Some(frame),
                                    );
                                } else {
                                    app.notify(ctx, "单张照片最多支持 32 个无损修复点");
                                }
                            }
                        }
                    }
                }
            }
            CanvasTool::Inpaint => {
                if stage_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::None);
                }
                if !layers_locked {
                    let crop_scale = (rot_w as f32 * crop_box[2]).min(rot_h as f32 * crop_box[3])
                        / rot_w.min(rot_h).max(1) as f32;
                    let src_radius = (app.inpaint_radius * crop_scale).clamp(0.004, 0.25);
                    if stage_resp.drag_started() || stage_resp.clicked() {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            if draw_rect.contains(pos) {
                                let vuv = pos_to_view_uv(pos);
                                let puv = pos_to_puv(pos);
                                let suv = photo_uv_to_source_uv(
                                    puv,
                                    &app.draft,
                                    decoded.width,
                                    decoded.height,
                                );
                                app.inpaint_preview_pts.clear();
                                app.inpaint_preview_pts.push(vuv);
                                app.draft.inpaint_strokes.push(BrushStroke {
                                    filled: false,
                                    points: vec![suv],
                                    radius: src_radius,
                                    erase: false,
                                });
                                app.active_inpaint_stroke = true;
                                app.draft_dirty = true;
                            }
                        }
                    }
                    if stage_resp.dragged() && app.active_inpaint_stroke {
                        if let Some(pos) = stage_resp.interact_pointer_pos() {
                            let vuv = pos_to_view_uv(pos);
                            let puv = pos_to_puv(pos);
                            let suv = photo_uv_to_source_uv(
                                puv,
                                &app.draft,
                                decoded.width,
                                decoded.height,
                            );
                            if let Some(st) = app.draft.inpaint_strokes.last_mut() {
                                let step_min = (src_radius * 0.20).max(0.002);
                                if st
                                    .points
                                    .last()
                                    .is_none_or(|lp| (lp[0] - suv[0]).hypot(lp[1] - suv[1]) >= step_min)
                                {
                                    st.points.push(suv);
                                    app.inpaint_preview_pts.push(vuv);
                                }
                            }
                        }
                    }
                    if (stage_resp.drag_stopped() || stage_resp.clicked())
                        && app.active_inpaint_stroke
                    {
                        app.active_inpaint_stroke = false;
                        app.inpaint_preview_pts.clear();
                        // Background async inpaint — zero UI freeze!
                        app.reupload_inpainted_async(frame);
                        app.hist_dirty = true;
                        app.commit_draft_if_dirty_with_frame("大面积智能消除", Some(frame));
                    }
                }
            }
            CanvasTool::AiRoi => {
                if stage_resp.hovered() {
                    ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
                }
                if stage_resp.drag_started() {
                    if let Some(pos) = stage_resp.interact_pointer_pos() {
                        if draw_rect.contains(pos) {
                            app.ai_roi_anchor = Some(pos_to_view_uv(pos));
                            app.ai_roi_archived = false;
                        }
                    }
                }
                if stage_resp.dragged() {
                    if let (Some(a), Some(pos)) =
                        (app.ai_roi_anchor, stage_resp.interact_pointer_pos())
                    {
                        let b = pos_to_view_uv(pos);
                        let x0 = a[0].min(b[0]);
                        let y0 = a[1].min(b[1]);
                        let w = (a[0] - b[0]).abs().max(0.03);
                        let h = (a[1] - b[1]).abs().max(0.03);
                        app.ai_roi = Some([x0, y0, w.min(1.0 - x0), h.min(1.0 - y0)]);
                    }
                }
                if stage_resp.drag_stopped() && app.ai_roi_anchor.is_some() {
                    app.ai_roi_anchor = None;
                    app.show_inspector = true;
                    app.tab = InspectorTab::AiChat;
                    app.canvas_tool = CanvasTool::Pan;
                    app.notify(ctx, "已框选局部聚焦区，在右侧直接输入修图指令即可");
                }
            }
        }

        // Right-click canvas context menu (when in Pan mode)
        if app.canvas_tool == CanvasTool::Pan {
            let has_clip = app.clipboard_recipe.is_some();
            let mut canvas_act: Option<&'static str> = None;
            stage_resp.context_menu(|ui| {
                if ui.button("切换原图对比 (按住 \\)").clicked() {
                    canvas_act = Some("orig");
                    ui.close_menu();
                }
                if ui.button("切换分屏对比 (Y)").clicked() {
                    canvas_act = Some("split");
                    ui.close_menu();
                }
                if ui.button("适屏 / 100% 切换").clicked() {
                    canvas_act = Some("zoom");
                    ui.close_menu();
                }
                ui.separator();
                if ui.button("复制调色配方 (Ctrl+C)").clicked() {
                    canvas_act = Some("copy");
                    ui.close_menu();
                }
                if has_clip && ui.button("粘贴调色配方 (Ctrl+V)").clicked() {
                    canvas_act = Some("paste");
                    ui.close_menu();
                }
                if ui.button("创建虚拟副本 (Ctrl+J)").clicked() {
                    canvas_act = Some("vc");
                    ui.close_menu();
                }
                ui.separator();
                if ui.button("收起/展开界面 (Tab)").clicked() {
                    canvas_act = Some("focus");
                    ui.close_menu();
                }
            });
            match canvas_act {
                Some("orig") => app.show_original = !app.show_original,
                Some("split") => app.compare_split = !app.compare_split,
                Some("zoom") => {
                    if app.zoom > 1.05 {
                        app.zoom = 1.0;
                        app.pan = [0.0, 0.0];
                    } else {
                        app.zoom = true_100_zoom.max(1.0);
                    }
                }
                Some("copy") => app.copy_active_recipe(ctx),
                Some("paste") => app.paste_recipe_to_active(ctx, frame),
                Some("vc") => app.create_virtual_copy_active(ctx, frame),
                Some("focus") => {
                    let any = app.show_inspector || app.show_filmstrip;
                    app.show_inspector = !any;
                    app.show_filmstrip = !any;
                }
                _ => {}
            }
        }

        // Paint DX12 GPU photo
        let overlay_idx = if app.mask_overlay || app.canvas_tool == CanvasTool::Brush {
            Some(app.selected_layer)
        } else {
            None
        };
        let ai_overlay_active = !app.draft_dirty
            && app
                .ai_preview_overlay
                .as_ref()
                .is_some_and(|(pid, _)| Some(*pid) == app.active_id);
        let render_recipe = app
            .preset_hover
            .as_ref()
            .map(|(_, r)| r)
            .or_else(|| {
                if ai_overlay_active {
                    app.ai_preview_overlay.as_ref().map(|(_, r)| r)
                } else {
                    None
                }
            })
            .unwrap_or(&app.draft);
        let mut render_recipe = render_recipe
            .resolved_faces(&app.develop.bounds)
            .into_owned();
        if in_crop {
            app.develop.stage_geometry(&mut render_recipe);
        }
        let mut params = GpuParams::from_recipe(
            &render_recipe,
            decoded.width,
            decoded.height,
            show_before,
            app.show_clipping,
            in_crop,
            if app.compare_split && !in_crop && !show_before {
                app.split_pos
            } else {
                -1.0
            },
            view_rect,
            overlay_idx,
            app.active_lut_info,
            app.viewport_is_srgb,
            false,
        );

        params.flags_ex[2]=preview_turn as f32;
        let cb = egui_wgpu::Callback::new_paint_callback(
            draw_rect,
            ViewportPaintCallback {
                photo_id: app.active_id.unwrap_or(-1),
                recipe: render_recipe,
                params,
            },
        );
        ui.painter().add(cb);

        // Top-center live hover / AI preview pill
        let live_pill_label = if let Some((ref pname, _)) = app.preset_hover {
            Some(format!("实时预览 · {pname}"))
        } else if ai_overlay_active {
            Some("AI 实时预览中（草稿未提交）".to_string())
        } else {
            None
        };
        if let Some(label) = live_pill_label {
            let gal = ui
                .painter()
                .layout_no_wrap(label, FontId::proportional(FONT_SM), INK);
            let pill_w = gal.size().x + 30.0;
            let pill = Rect::from_center_size(
                Pos2::new(active_stage_rect.center().x, active_stage_rect.top() + 24.0),
                Vec2::new(pill_w, 26.0),
            );
            ui.painter().rect_filled(
                pill,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(20, 20, 20, 232),
            );
            ui.painter().rect_stroke(
                pill,
                CornerRadius::same(6),
                Stroke::new(1.0_f32, ACCENT),
                egui::StrokeKind::Inside,
            );
            ui.painter()
                .circle_filled(Pos2::new(pill.left() + 12.0, pill.center().y), 3.0, ACCENT);
            ui.painter().galley(
                Pos2::new(pill.left() + 20.0, pill.center().y - gal.size().y * 0.5),
                gal,
                INK,
            );
        }

        // Active on-canvas overlays
        match app.canvas_tool {
            CanvasTool::Crop => {
                let c = app.crop_draft;
                let cr = Rect::from_min_size(
                    Pos2::new(
                        draw_rect.left() + c[0] * draw_rect.width(),
                        draw_rect.top() + c[1] * draw_rect.height(),
                    ),
                    Vec2::new(c[2] * draw_rect.width(), c[3] * draw_rect.height()),
                );
                let scrim = Color32::from_rgba_unmultiplied(0, 0, 0, 160);
                let p = ui.painter();
                p.rect_filled(Rect::from_min_max(draw_rect.min, Pos2::new(draw_rect.right(), cr.top())), 0.0, scrim);
                p.rect_filled(Rect::from_min_max(Pos2::new(draw_rect.left(), cr.bottom()), draw_rect.max), 0.0, scrim);
                p.rect_filled(Rect::from_min_max(Pos2::new(draw_rect.left(), cr.top()), Pos2::new(cr.left(), cr.bottom())), 0.0, scrim);
                p.rect_filled(Rect::from_min_max(Pos2::new(cr.right(), cr.top()), Pos2::new(draw_rect.right(), cr.bottom())), 0.0, scrim);
                let grid_col = Color32::from_rgba_unmultiplied(255, 255, 255, 76);
                for k in 1..3 {
                    let f = k as f32 / 3.0;
                    p.line_segment(
                        [Pos2::new(cr.left() + cr.width() * f, cr.top()), Pos2::new(cr.left() + cr.width() * f, cr.bottom())],
                        Stroke::new(1.0_f32, grid_col),
                    );
                    p.line_segment(
                        [Pos2::new(cr.left(), cr.top() + cr.height() * f), Pos2::new(cr.right(), cr.top() + cr.height() * f)],
                        Stroke::new(1.0_f32, grid_col),
                    );
                }
                p.rect_stroke(
                    cr,
                    0.0,
                    Stroke::new(1.5_f32, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
                // Crisp L-bracket corner handles
                let l = 12.0;
                let hst = Stroke::new(2.5_f32, Color32::WHITE);
                for (pt, sx, sy) in [
                    (cr.left_top(), 1.0, 1.0),
                    (cr.right_top(), -1.0, 1.0),
                    (cr.left_bottom(), 1.0, -1.0),
                    (cr.right_bottom(), -1.0, -1.0),
                ] {
                    p.line_segment([pt, pt + Vec2::new(sx * l, 0.0)], hst);
                    p.line_segment([pt, pt + Vec2::new(0.0, sy * l)], hst);
                }
                if app.develop.crop_angle.abs() > 0.05 {
                    let badge = Rect::from_center_size(
                        Pos2::new(cr.center().x, cr.top() + 18.0),
                        Vec2::new(62.0, 22.0),
                    );
                    p.rect_filled(
                        badge,
                        CornerRadius::same(4),
                        Color32::from_rgba_unmultiplied(16, 16, 16, 220),
                    );
                    p.text(
                        badge.center(),
                        egui::Align2::CENTER_CENTER,
                        format!("{:+.1}°", app.develop.crop_angle),
                        FontId::monospace(FONT_XS),
                        INK,
                    );
                }
            }
            CanvasTool::Brush => {
                if let Some(pos) = ctx.pointer_hover_pos() {
                    if draw_rect.contains(pos) {
                        let r_px = (app.brush_radius
                            * draw_rect.width().min(draw_rect.height())
                            * app.zoom)
                            .clamp(4.0, 260.0);
                        let col = if app.brush_erase {
                            WARN
                        } else {
                            Color32::WHITE
                        };
                        ui.painter()
                            .circle_stroke(pos, r_px, Stroke::new(1.4_f32, col));
                        ui.painter().circle_stroke(
                            pos,
                            (r_px - 1.4).max(1.0),
                            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(0, 0, 0, 150)),
                        );
                        ui.painter().circle_filled(pos, 1.8, col);
                    }
                }
            }
            CanvasTool::Heal => {
                let p = ui.painter();
                for (i, sp) in app.draft.spots.iter().enumerate() {
                    let dp = puv_to_pos(sp.dst);
                    let sp_pos = puv_to_pos(sp.src);
                    let r_px = (sp.radius * draw_rect.width() * app.zoom).clamp(5.0, 140.0);
                    let sel = app.selected_spot == Some(i);
                    p.line_segment(
                        [dp, sp_pos],
                        Stroke::new(1.1_f32, Color32::from_rgba_unmultiplied(255, 255, 255, 140)),
                    );
                    p.circle_stroke(
                        dp,
                        r_px,
                        Stroke::new(
                            if sel { 2.0 } else { 1.3_f32 },
                            if sp.clone_mode { WARN } else { ACCENT },
                        ),
                    );
                    p.circle_stroke(sp_pos, (r_px * 0.85).max(4.0), Stroke::new(1.2_f32, OK));
                    p.circle_filled(sp_pos, 2.8, OK);
                }
                if let Some(pos) = ctx.pointer_hover_pos() {
                    if draw_rect.contains(pos) {
                        let r_px = (app.heal_radius * draw_rect.width() * app.zoom).clamp(4.0, 140.0);
                        p.circle_stroke(pos, r_px, Stroke::new(1.3_f32, Color32::WHITE));
                        p.circle_filled(pos, 1.5, Color32::WHITE);
                    }
                }
            }
            CanvasTool::Pan => {
                if app.mask_overlay {
                    if let Some(layer) = app.draft.layers.get(app.selected_layer) {
                        let p = ui.painter();
                        match layer.kind {
                            MaskKind::Gradient => {
                                let a = puv_to_pos(layer.start);
                                let b = puv_to_pos(layer.end);
                                p.line_segment([a, b], Stroke::new(1.5_f32, ACCENT));
                                p.circle_filled(a, 5.5, ACCENT);
                                p.circle_stroke(a, 5.5, Stroke::new(1.5_f32, Color32::WHITE));
                                p.circle_filled(b, 5.0, BG_STAGE);
                                p.circle_stroke(b, 5.0, Stroke::new(1.8_f32, ACCENT));
                            }
                            MaskKind::Radial => {
                                let c = puv_to_pos(layer.center);
                                let mut pts = Vec::with_capacity(49);
                                for k in 0..=48 {
                                    let a = (k as f32 / 48.0) * std::f32::consts::TAU;
                                    pts.push(puv_to_pos([layer.center[0]+a.cos()*layer.radius[0],layer.center[1]+a.sin()*layer.radius[1]]));
                                }
                                p.add(egui::Shape::line(pts, Stroke::new(1.5_f32, ACCENT)));
                                let hx = puv_to_pos([(layer.center[0] + layer.radius[0]).min(1.0), layer.center[1]]);
                                let hy = puv_to_pos([layer.center[0], (layer.center[1] + layer.radius[1]).min(1.0)]);
                                for hp in [c, hx, hy] {
                                    p.circle_filled(hp, 5.0, ACCENT);
                                    p.circle_stroke(hp, 5.0, Stroke::new(1.4_f32, Color32::WHITE));
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            CanvasTool::Inpaint => {
                if let Some(pos) = ctx.pointer_hover_pos() {
                    if draw_rect.contains(pos) {
                        let r_px = (app.inpaint_radius
                            * draw_rect.width().min(draw_rect.height())
                            * app.zoom)
                            .clamp(4.0, 220.0);
                        ui.painter()
                            .circle_stroke(pos, r_px, Stroke::new(1.6_f32, ERR));
                        ui.painter().circle_filled(pos, 1.8, ERR);
                    }
                }
                if app.active_inpaint_stroke {
                    let r_px =
                        (app.inpaint_radius * draw_rect.width().min(draw_rect.height()) * app.zoom)
                            .clamp(4.0, 220.0);
                    for pt in &app.inpaint_preview_pts {
                        ui.painter().circle_filled(
                            view_uv_to_pos(*pt),
                            r_px,
                            Color32::from_rgba_unmultiplied(228, 86, 86, 92),
                        );
                    }
                }
            }
            CanvasTool::WbDropper | CanvasTool::AiRoi => {}
        }

        // Active AI ROI overlay (post-crop view_uv, auto-fades to subtle guide after AI finishes editing!)
        if let Some([rx, ry, rw, rh]) = app.ai_roi {
            let p0 = view_uv_to_pos([rx, ry]);
            let p1 = view_uv_to_pos([rx + rw, ry + rh]);
            let rr = Rect::from_two_pos(p0, p1);
            if app.ai_roi_archived {
                ui.painter().rect_stroke(
                    rr,
                    CornerRadius::same(2),
                    Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(91, 156, 240, 85)),
                    egui::StrokeKind::Inside,
                );
            } else {
                ui.painter().rect_filled(
                    rr,
                    0.0,
                    Color32::from_rgba_unmultiplied(91, 156, 240, 26),
                );
                ui.painter().rect_stroke(
                    rr,
                    0.0,
                    Stroke::new(1.6_f32, ACCENT),
                    egui::StrokeKind::Inside,
                );
                let tag = Rect::from_min_size(rr.min + Vec2::new(6.0, 6.0), Vec2::new(68.0, 20.0));
                ui.painter().rect_filled(tag, CornerRadius::same(4), Color32::from_rgba_unmultiplied(16, 16, 16, 220));
                ui.painter().text(tag.center(), egui::Align2::CENTER_CENTER, "AI 聚焦区", FontId::proportional(FONT_XS), ACCENT);
            }
        }

        // Bottom-center floating Contextual Tool HUD (ZERO photo top-left obstruction, ZERO overflow!)
        if app.canvas_tool != CanvasTool::Pan {
            let hud_w = (active_stage_rect.width() - 36.).clamp(220., if in_crop{745.}else{680.});
            let hud_h=if in_crop && hud_w<690. {70.}else{36.};
            let hud_rect = Rect::from_center_size(
                Pos2::new(active_stage_rect.center().x, active_stage_rect.bottom() - 8. - hud_h*0.5),
                Vec2::new(hud_w, hud_h),
            );
            ui.allocate_new_ui(egui::UiBuilder::new().max_rect(hud_rect), |ui| {
                ui.centered_and_justified(|ui| {
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(24, 24, 24, 238))
                        .stroke(Stroke::new(1.0_f32, if app.canvas_tool == CanvasTool::Inpaint { ERR } else { LINE }))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::symmetric(10, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                                match app.canvas_tool {
                                    CanvasTool::Crop => {
                                        if !crop_locked && ghost_button(ui, Some(Icon::Undo),"左转 90°",false).clicked(){app.rotate_crop(3);}
                                        if !crop_locked && ghost_button(ui, Some(Icon::Redo),"右转 90°",false).clicked(){app.rotate_crop(1);}
                                        for (lbl, ar) in [
                                            ("自由", None),
                                            ("16:9", Some(16.0 / 9.0)),
                                            ("3:2", Some(3.0 / 2.0)),
                                            ("4:5", Some(4.0 / 5.0)),
                                            ("1:1", Some(1.0)),
                                        ] {
                                            if ghost_button(ui, None, lbl, app.crop_aspect == ar).clicked() {
                                                app.crop_aspect = ar;
                                                if let Some(r) = ar {
                                                    app.crop_draft = compute_aspect_crop(rot_w, rot_h, r);
                                                }
                                            }
                                        }
                                        if ghost_button(ui, None, "重置", false).clicked() {
                                            app.crop_draft = [0.0, 0.0, 1.0, 1.0];
                                            app.crop_aspect = None;
                                            app.reset_crop_stage();
                                        }
                                        if primary_button(ui, Some(Icon::Check), "应用", true).clicked() {
                                            app.apply_crop_draft(ctx,frame);
                                        }
                                        if ghost_button(ui, None, "取消", false).clicked() {
                                            app.canvas_tool = CanvasTool::Pan;
                                        }
                                    }
                                    CanvasTool::WbDropper => {
                                        ui.label(
                                            egui::RichText::new("点击画面中的中性灰或白色区域自动校准白平衡 · Esc 退出")
                                                .size(FONT_SM)
                                                .color(INK_SUB),
                                        );
                                    }
                                    CanvasTool::Brush => {
                                        if ghost_button(ui, None, "涂抹", !app.brush_erase).clicked() {
                                            app.brush_erase = false;
                                        }
                                        if ghost_button(ui, None, "橡皮", app.brush_erase).clicked() {
                                            app.brush_erase = true;
                                        }
                                        ui.label(
                                            egui::RichText::new(format!("半径 {:.1}%", app.brush_radius * 100.0))
                                                .font(FontId::monospace(FONT_XS))
                                                .color(MUTED),
                                        )
                                        .on_hover_text("按 [ / ] 调整画笔半径");
                                        if ghost_button(ui, None, "红色叠色", app.mask_overlay).clicked() {
                                            app.mask_overlay = !app.mask_overlay;
                                        }
                                        if ghost_button(ui, None, "完成", false).clicked() {
                                            app.canvas_tool = CanvasTool::Pan;
                                        }
                                    }
                                    CanvasTool::Heal => {
                                        if ghost_button(ui, None, "智能修复", !app.heal_clone).clicked() {
                                            app.heal_clone = false;
                                        }
                                        if ghost_button(ui, None, "仿制", app.heal_clone).clicked() {
                                            app.heal_clone = true;
                                        }
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "半径 {:.1}% · {} 点 · 右键删点",
                                                app.heal_radius * 100.0,
                                                app.draft.spots.len()
                                            ))
                                            .size(FONT_XS)
                                            .color(MUTED),
                                        );
                                        if !app.draft.spots.is_empty()
                                            && ghost_button(ui, None, "清空", false).clicked()
                                        {
                                            app.draft.spots.clear();
                                            app.selected_spot = None;
                                            app.draft_dirty = true;
                                            app.hist_dirty = true;
                                            app.commit_draft_if_dirty_with_frame("清空污点修复", Some(frame));
                                        }
                                        if ghost_button(ui, None, "完成", false).clicked() {
                                            app.canvas_tool = CanvasTool::Pan;
                                        }
                                    }
                                    CanvasTool::Inpaint => {
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "涂抹消除杂物 · 半径 {:.1}% · {} 笔",
                                                app.inpaint_radius * 100.0,
                                                app.draft.inpaint_strokes.len()
                                            ))
                                            .size(FONT_XS)
                                            .color(INK_SUB),
                                        );
                                        if !app.draft.inpaint_strokes.is_empty()
                                            && ghost_button(ui, Some(Icon::Undo), "撤销上一笔", false).clicked()
                                        {
                                            app.draft.inpaint_strokes.pop();
                                            app.reupload_inpainted_async(frame);
                                            app.draft_dirty = true;
                                            app.hist_dirty = true;
                                            app.commit_draft_if_dirty_with_frame("撤销一笔消除", Some(frame));
                                        }
                                        if !app.draft.inpaint_strokes.is_empty()
                                            && ghost_button(ui, None, "清空全部", false).clicked()
                                        {
                                            app.draft.inpaint_strokes.clear();
                                            app.reupload_inpainted_async(frame);
                                            app.draft_dirty = true;
                                            app.hist_dirty = true;
                                            app.commit_draft_if_dirty_with_frame("清空大面积消除", Some(frame));
                                        }
                                        if ghost_button(ui, None, "完成", false).clicked() {
                                            app.canvas_tool = CanvasTool::Pan;
                                        }
                                    }
                                    CanvasTool::AiRoi => {
                                        ui.label(
                                            egui::RichText::new("拖动框选区域，再告诉 AI 想怎么修 · Esc 退出")
                                                .size(FONT_SM)
                                                .color(INK_SUB),
                                        );
                                    }
                                    CanvasTool::Pan => {}
                                }
                            });
                        });
                });
            });
        }

        // Subtle bottom-left status pills: RAW fast-preview decoding OR async Inpaint busy
        if app.inpaint_busy || app.decoding {
            let txt = if app.inpaint_busy {
                "正在后台计算智能消除…"
            } else {
                "正在显示预览，后台载入原片…"
            };
            let gal = ui
                .painter()
                .layout_no_wrap(txt.to_string(), FontId::proportional(FONT_XS), INK_SUB);
            let pr = Rect::from_min_size(
                Pos2::new(active_stage_rect.left() + 14.0, active_stage_rect.bottom() - 32.0),
                Vec2::new(gal.size().x + 18.0, 22.0),
            );
            ui.painter().rect_filled(
                pr,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(20, 20, 20, 220),
            );
            ui.painter().galley(
                Pos2::new(pr.left() + 9.0, pr.center().y - gal.size().y * 0.5),
                gal,
                INK_SUB,
            );
        }

        // Floating edge navigation chevrons
        let left_btn = Rect::from_center_size(
            Pos2::new(stage_rect.left() + 19.0, stage_rect.center().y),
            Vec2::new(26.0, 52.0),
        );
        let right_btn = Rect::from_center_size(
            Pos2::new(stage_rect.right() - 19.0, stage_rect.center().y),
            Vec2::new(26.0, 52.0),
        );
        let lresp = ui.interact(left_btn, ui.id().with("stage_prev"), Sense::click());
        let rresp = ui.interact(right_btn, ui.id().with("stage_next"), Sense::click());
        if lresp.hovered() {
            ui.painter().rect_filled(
                left_btn,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(255, 255, 255, 16),
            );
        }
        if rresp.hovered() {
            ui.painter().rect_filled(
                right_btn,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(255, 255, 255, 16),
            );
        }
        paint_icon(
            ui.painter(),
            Rect::from_center_size(left_btn.center(), Vec2::splat(18.0)),
            Icon::ChevronLeft,
            if lresp.hovered() { INK } else { DISABLED },
        );
        paint_icon(
            ui.painter(),
            Rect::from_center_size(right_btn.center(), Vec2::splat(18.0)),
            Icon::ChevronRight,
            if rresp.hovered() { INK } else { DISABLED },
        );
        super::icons::focus_ring(ui, &lresp);
        if lresp.clicked() {
            app.step_photo(-1, frame);
        }
        if rresp.clicked() {
            app.step_photo(1, frame);
        }

        // Split Compare divider with central grabber pill + legible dark-scrim badges
        if app.compare_split && !show_before && !in_crop {
            let sx = draw_rect.left() + draw_rect.width() * app.split_pos;
            let p = ui.painter();
            p.line_segment(
                [Pos2::new(sx, draw_rect.top()), Pos2::new(sx, draw_rect.bottom())],
                Stroke::new(1.5_f32, Color32::WHITE),
            );
            // Central draggable grabber pill
            let grab = Rect::from_center_size(Pos2::new(sx, draw_rect.center().y), Vec2::new(26.0, 26.0));
            p.circle_filled(grab.center(), 12.0, Color32::from_rgba_unmultiplied(22, 22, 22, 232));
            p.circle_stroke(grab.center(), 12.0, Stroke::new(1.2_f32, Color32::WHITE));
            p.text(
                grab.center(),
                egui::Align2::CENTER_CENTER,
                "◀▶",
                FontId::proportional(9.5),
                INK,
            );

            // Dark-scrim Before / After badges (readable over bright skies & white gowns!)
            let draw_pill = |pos: Pos2, txt: &str, col: Color32| {
                let gal = p.layout_no_wrap(txt.to_string(), FontId::proportional(FONT_XS), col);
                let r = Rect::from_min_size(pos, Vec2::new(gal.size().x + 14.0, 22.0));
                p.rect_filled(r, CornerRadius::same(4), Color32::from_rgba_unmultiplied(16, 16, 16, 215));
                p.galley(Pos2::new(r.left() + 7.0, r.center().y - gal.size().y * 0.5), gal, col);
            };
            draw_pill(Pos2::new(draw_rect.left() + 10.0, draw_rect.top() + 10.0), "原图", INK);
            let after_gal = p.layout_no_wrap("调色后".to_string(), FontId::proportional(FONT_XS), ACCENT);
            draw_pill(
                Pos2::new(draw_rect.right() - after_gal.size().x - 24.0, draw_rect.top() + 10.0),
                "调色后",
                ACCENT,
            );
        } else if show_before {
            let tag_r = Rect::from_min_size(
                Pos2::new(draw_rect.left() + 12.0, draw_rect.top() + 12.0),
                Vec2::new(54.0, 22.0),
            );
            ui.painter().rect_filled(
                tag_r,
                CornerRadius::same(4),
                Color32::from_rgba_unmultiplied(16, 16, 16, 225),
            );
            ui.painter().text(
                tag_r.center(),
                egui::Align2::CENTER_CENTER,
                "原图",
                FontId::proportional(FONT_XS),
                INK,
            );
        }
    } else if app.decoding {
        ui.painter().text(
            stage_rect.center(),
            egui::Align2::CENTER_CENTER,
            "正在解码高精照片…",
            FontId::proportional(FONT_MD),
            MUTED,
        );
    } else if let Some(ref err) = app.active_decode_error {
        ui.painter().text(
            stage_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("无法解码照片：{err}"),
            FontId::proportional(FONT_MD),
            ERR,
        );
    } else {
        ui.painter().text(
            stage_rect.center(),
            egui::Align2::CENTER_CENTER,
            "请选择一张照片开始修图",
            FontId::proportional(FONT_MD),
            MUTED,
        );
    }

    // Responsive Bottom Stage Toolbar (42px, collision-safe even at 628px canvas width!)
    egui::Frame::NONE
        .fill(BG_HEADER)
        .stroke(Stroke::new(1.0_f32, LINE_DARK))
        .inner_margin(Margin::symmetric(14, 0))
        .show(ui, |ui| {
            ui.set_height(toolbar_h);
            let compact = ui.available_width() < 820.0;
            let narrow = ui.available_width() < 634.0;
            let tiny = ui.available_width() < 340.0;
            ui.horizontal_centered(|ui| {
                if narrow {
                    if let Some(photo) = app.active_photo.as_ref() {
                        let display = format!(
                            "{}{}",
                            if photo.state == "已确认" {
                                "✓ "
                            } else {
                                ""
                            },
                            photo.name
                        );
                        let short = truncate_to_width(
                            ui.painter(),
                            &display,
                            FontId::proportional(FONT_SM),
                            if tiny { 56. } else { 102. },
                        );
                        ui.small(short).on_hover_text(display);
                    }
                }
                ui.spacing_mut().item_spacing.x = 6.0;
                if let Some(photo) = app.active_photo.clone().filter(|_|!narrow) {
                    let name_max = if compact { 110.0 } else { 200.0 };
                    let short = truncate_to_width(
                        ui.painter(),
                        &photo.name,
                        FontId::proportional(FONT_SM),
                        name_max,
                    );
                    ui.label(egui::RichText::new(short).size(FONT_SM).color(INK_SUB))
                        .on_hover_text(&photo.name);

                    // Unified amber star rating (matches Library!)
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 1.0;
                        for s in 1..=5u8 {
                            let on = photo.stars >= s;
                            let (sr, resp) =
                                ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
                            super::icons::focus_ring(ui, &resp);
                            let resp =
                                resp.on_hover_text(format!("为当前照片评 {s} 星 · 再点取消"));
                            paint_icon(
                                ui.painter(),
                                sr.shrink(4.0),
                                if on { Icon::StarFilled } else { Icon::StarOutline },
                                if on { WARN } else { MUTED },
                            );
                            if resp.clicked() {
                                let next = if photo.stars == s { 0 } else { s };
                                if let Ok(u) =
                                    app.catalog.set_meta(photo.id, Some(next), None, None, None)
                                {
                                    app.refresh_active_metadata(u);
                                    app.refresh_catalog();
                                }
                            }
                        }
                    });

                    let confirmed = photo.state == "已确认";
                    if icon_button(
                        ui,
                        Icon::Check,
                        if confirmed {
                            "取消已确认保护"
                        } else {
                            "标记为已确认（保护不被批量覆盖）"
                        },
                        confirmed,
                        true,
                    )
                    .clicked()
                    {
                        let st = if confirmed { "" } else { "已确认" };
                        if st == "已确认" {
                            app.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
                            app.settle_taste_profile(true);
                        }
                        if let Ok(u) = app.catalog.set_meta(photo.id, None, None, None, Some(st)) {
                            app.refresh_active_metadata(u);
                            app.refresh_catalog();
                        }
                    }
                    if !compact && !photo.review.is_empty() {
                        ui.label(
                            egui::RichText::new("待复核")
                                .size(FONT_XS)
                                .color(WARN),
                        )
                        .on_hover_text(&photo.review);
                    }
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    // Live Zoom readout pill (shows real % when >100%)
                    let zoom_lbl = if app.zoom <= 1.02 {
                        "适屏".to_string()
                    } else {
                        if app.active_decoded.as_ref().is_some_and(|img| {
                            img.width < img.orig_width || img.height < img.orig_height
                        }) {
                            "代理预览".into()
                        } else {
                            format!("{:.0}%", (app.zoom / true_100_zoom.max(0.1)) * 100.)
                        }
                    };
                    if ghost_button(ui, None, &zoom_lbl, app.zoom > 1.05)
                        .on_hover_text("单击在 适屏 / 100% 之间切换，滚轮以鼠标位置缩放")
                        .clicked()
                    {
                        if app.zoom > 1.05 {
                            app.zoom = 1.0;
                            app.pan = [0.0, 0.0];
                        } else {
                            app.zoom = true_100_zoom.max(1.0);
                            app.pan = [0.0, 0.0];
                        }
                    }

                    if !in_crop && app.active_decoded.is_some() {
                        let t=app.develop.view_turn;
                        let text=match t {
                            1 => "90°",
                            2 => "180°",
                            3 => "270°",
                            _ if compact => "旋转",
                            _ => "临时旋转",
                        };
                        if ghost_button(ui,Some(Icon::Redo),text,t>0)
                            .on_hover_text("仅将画布顺时针旋转 90°，切换照片复原，不影响保存或导出").clicked(){
                            app.rotate_view();
                        }
                    }
                    if tiny {return}
                    let bg_lbl = match app.stage_bg {
                        0 => "黑底",
                        2 => "18%灰",
                        3 => "浅灰",
                        _ => "暗灰",
                    };
                    if ghost_button(ui, None, bg_lbl, false)
                        .on_hover_text("切换画布背景（中性灰 / 浅灰 / 暗灰 / 深黑）")
                        .clicked()
                    {
                        app.stage_bg = (app.stage_bg + 1) % 4;
                    }
                    if app.reference_thumb.is_some()
                        && ghost_button(ui, None, "参考", app.ref_split_view)
                            .on_hover_text("同屏显示参考图对照")
                            .clicked()
                    {
                        app.ref_split_view = !app.ref_split_view;
                    }
                    if ghost_button(ui, None, "溢出", app.show_clipping)
                        .on_hover_text("高光/阴影溢出警报 (J)")
                        .clicked()
                    {
                        app.show_clipping = !app.show_clipping;
                    }
                    if ghost_button(ui, Some(Icon::Compare), if compact { "" } else { "分屏" }, app.compare_split)
                        .on_hover_text("左右分屏对比 (Y)")
                        .clicked()
                    {
                        app.compare_split = !app.compare_split;
                    }
                    if ghost_button(ui, Some(Icon::Eye), if compact { "" } else { "原图" }, show_before)
                        .on_hover_text("对比原图（按住 \\ 瞬时查看）")
                        .clicked()
                    {
                        app.show_original = !app.show_original;
                    }
                });
            });
        });
}

fn draw_scopes(app: &mut PortraitApp, ui: &mut egui::Ui) {
    let h = &app.histogram;
    let aes = &app.aesthetics;
    let photo = app.active_photo.as_ref();
    let mut toggle_clip = false;

    egui::Frame::NONE
        .fill(BG_HEADER)
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            let cur_s = match app.scope_mode {
                ScopeMode::Histogram => 0,
                ScopeMode::Waveform => 1,
                ScopeMode::Vectorscope => 2,
            };
            let expanded = app
                .develop
                .scopes_open
                .unwrap_or_else(|| ui.ctx().screen_rect().height() >= 760.);
            ui.horizontal(|ui| {
                if !expanded {
                    if ui.button("展开示波器").clicked() {
                        app.develop.scopes_open = Some(true);
                    }
                    ui.label(
                        egui::RichText::new(format!(
                            "高光 {:.1}%  暗部 {:.1}%",
                            h.clipped_high_pct, h.clipped_low_pct
                        ))
                        .size(FONT_SM)
                        .color(
                            if h.clipped_high_pct > 2. || h.clipped_low_pct > 2. {
                                WARN
                            } else {
                                INK_SUB
                            },
                        ),
                    );
                    return;
                }
                if let Some(pick) = segmented_control(
                ui,
                &[(None, "直方图"), (None, "波形图"), (None, "矢量示波器")],
                cur_s,
            ) {
                app.scope_mode = match pick {
                    1 => ScopeMode::Waveform,
                    2 => ScopeMode::Vectorscope,
                    _ => ScopeMode::Histogram,
                };
            }
                if ui.small_button("收起").clicked() {app.develop.scopes_open=Some(false);}
            });
            if !expanded {return;}
            ui.add_space(6.0);
            let w = ui.available_width();
            let scope_h = if app.scope_mode == ScopeMode::Vectorscope { 112.0 } else { 74.0 };
            let (rect, _) = ui.allocate_exact_size(Vec2::new(w, scope_h), Sense::hover());
            let p = ui.painter();
            p.rect_filled(rect, CornerRadius::same(4), BG_STAGE);

            match app.scope_mode {
                ScopeMode::Histogram => {
                    // Subtle vertical exposure-zone grid lines
                    for g in 1..4 {
                        let gx = rect.left() + rect.width() * (g as f32 / 4.0);
                        p.line_segment(
                            [Pos2::new(gx, rect.top()), Pos2::new(gx, rect.bottom())],
                            Stroke::new(1.0_f32, Color32::from_rgb(30, 30, 30)),
                        );
                    }
                    if h.luma.len() == 256 {
                        let peak = h
                            .r
                            .iter()
                            .chain(h.g.iter())
                            .chain(h.b.iter())
                            .copied()
                            .max()
                            .unwrap_or(1)
                            .max(1) as f32;
                        let dx = rect.width() / 255.0;
                        for (bins, fill_col, stroke_col) in [
                            (
                                &h.r,
                                Color32::from_rgba_unmultiplied(228, 92, 92, 72),
                                Color32::from_rgba_unmultiplied(235, 110, 110, 170),
                            ),
                            (
                                &h.g,
                                Color32::from_rgba_unmultiplied(98, 198, 124, 72),
                                Color32::from_rgba_unmultiplied(116, 214, 140, 170),
                            ),
                            (
                                &h.b,
                                Color32::from_rgba_unmultiplied(96, 158, 240, 72),
                                Color32::from_rgba_unmultiplied(118, 174, 248, 170),
                            ),
                        ] {
                            let mut line_pts = Vec::with_capacity(64);
                            for step in 0..64 {
                                let i = (step * 255) / 63;
                                let frac = (bins[i] as f32 / peak).sqrt().clamp(0.0, 1.0);
                                let x = rect.left() + i as f32 * dx;
                                let y = rect.bottom() - frac * (rect.height() - 6.0);
                                line_pts.push(Pos2::new(x, y));
                            }
                            for seg in line_pts.windows(2) {
                                let poly = vec![
                                    Pos2::new(seg[0].x, rect.bottom()),
                                    seg[0],
                                    seg[1],
                                    Pos2::new(seg[1].x, rect.bottom()),
                                ];
                                p.add(egui::Shape::convex_polygon(poly, fill_col, Stroke::NONE));
                            }
                            p.add(egui::Shape::line(
                                line_pts,
                                Stroke::new(1.1_f32, stroke_col),
                            ));
                        }
                    }

                    // Clickable Lightroom-style Shadow & Highlight Clipping Warning Triangles!
                    let sh_rect = Rect::from_min_size(rect.min + Vec2::new(4.0, 4.0), Vec2::splat(14.0));
                    let hi_rect = Rect::from_min_size(
                        Pos2::new(rect.right() - 18.0, rect.top() + 4.0),
                        Vec2::splat(14.0),
                    );
                    let sh_resp = ui
                        .interact(sh_rect, ui.id().with("clip_sh"), Sense::click())
                        .on_hover_text(format!("阴影死黑 {:.1}% · 点击开关溢出警报 (J)", h.clipped_low_pct));
                    let hi_resp = ui
                        .interact(hi_rect, ui.id().with("clip_hi"), Sense::click())
                        .on_hover_text(format!("高光过曝 {:.1}% · 点击开关溢出警报 (J)", h.clipped_high_pct));
                    let sh_col = if h.clipped_low_pct > 1.0 {
                        ACCENT
                    } else if app.show_clipping {
                        INK_SUB
                    } else {
                        DISABLED
                    };
                    let hi_col = if h.clipped_high_pct > 1.0 {
                        ERR
                    } else if app.show_clipping {
                        INK_SUB
                    } else {
                        DISABLED
                    };
                    let tri = |r: Rect, col: Color32, filled: bool| {
                        let pts = vec![
                            Pos2::new(r.center().x, r.top() + 2.0),
                            Pos2::new(r.right() - 2.0, r.bottom() - 2.0),
                            Pos2::new(r.left() + 2.0, r.bottom() - 2.0),
                        ];
                        if filled {
                            p.add(egui::Shape::convex_polygon(pts, col, Stroke::NONE));
                        } else {
                            let mut closed = pts.clone();
                            closed.push(pts[0]);
                            p.add(egui::Shape::line(closed, Stroke::new(1.1_f32, col)));
                        }
                    };
                    tri(sh_rect, sh_col, app.show_clipping || h.clipped_low_pct > 1.0);
                    tri(hi_rect, hi_col, app.show_clipping || h.clipped_high_pct > 1.0);
                    if sh_resp.clicked() || hi_resp.clicked() {
                        toggle_clip = true;
                    }
                }
                ScopeMode::Waveform => {
                    for g in [0.25f32, 0.5, 0.75] {
                        let y = rect.top() + rect.height() * g;
                        p.line_segment(
                            [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                            Stroke::new(1.0_f32, Color32::from_rgb(36, 36, 36)),
                        );
                    }
                    if aes.waveform.len() == 64 * 32 {
                        let peak = aes.waveform.iter().copied().max().unwrap_or(1).max(1) as f32;
                        let cw = rect.width() / 64.0;
                        let ch = rect.height() / 32.0;
                        for wy in 0..32 {
                            for wx in 0..64 {
                                let v = aes.waveform[wy * 64 + wx] as f32;
                                if v > 0.5 {
                                    let a = ((v / peak).sqrt() * 235.0).clamp(24.0, 245.0) as u8;
                                    let r = Rect::from_min_size(
                                        Pos2::new(rect.left() + wx as f32 * cw, rect.top() + wy as f32 * ch),
                                        Vec2::new(cw.max(1.5), ch.max(1.5)),
                                    );
                                    p.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(128, 204, 168, a));
                                }
                            }
                        }
                    }
                }
                ScopeMode::Vectorscope => {
                    let center = rect.center();
                    let rad = (rect.height() * 0.44).min(rect.width() * 0.44);
                    p.circle_stroke(center, rad, Stroke::new(1.0_f32, LINE));
                    p.circle_stroke(
                        center,
                        rad * 0.5,
                        Stroke::new(1.0_f32, Color32::from_rgb(38, 38, 38)),
                    );
                    p.line_segment(
                        [
                            Pos2::new(center.x - rad, center.y),
                            Pos2::new(center.x + rad, center.y),
                        ],
                        Stroke::new(1.0_f32, Color32::from_rgb(38, 38, 38)),
                    );
                    p.line_segment(
                        [
                            Pos2::new(center.x, center.y - rad),
                            Pos2::new(center.x, center.y + rad),
                        ],
                        Stroke::new(1.0_f32, Color32::from_rgb(38, 38, 38)),
                    );

                    // Broadcast 6-color Graticule Target Boxes (R / Mg / B / Cy / G / Yl in Cb-Cr plane)
                    let targets = [
                        ("R", 103.5f32, Color32::from_rgb(218, 92, 92)),
                        ("Mg", 60.8, Color32::from_rgb(206, 108, 198)),
                        ("B", 347.1, Color32::from_rgb(96, 152, 232)),
                        ("Cy", 283.5, Color32::from_rgb(94, 196, 202)),
                        ("G", 240.8, Color32::from_rgb(104, 194, 118)),
                        ("Yl", 167.1, Color32::from_rgb(220, 198, 92)),
                    ];
                    for (lbl, deg, col) in targets {
                        let a = deg.to_radians();
                        let tp = Pos2::new(center.x + a.cos() * rad * 0.78, center.y - a.sin() * rad * 0.78);
                        let bx = Rect::from_center_size(tp, Vec2::splat(7.0));
                        p.rect_stroke(bx, 1.0, Stroke::new(1.0_f32, col), egui::StrokeKind::Inside);
                        let lp = Pos2::new(center.x + a.cos() * (rad * 0.96), center.y - a.sin() * (rad * 0.96));
                        p.text(lp, egui::Align2::CENTER_CENTER, lbl, FontId::monospace(8.5), MUTED);
                    }

                    // Golden Skin Tone I-Line (123 deg)
                    let i_ang = 123.0f32.to_radians();
                    let i_end = Pos2::new(center.x + i_ang.cos() * rad, center.y - i_ang.sin() * rad);
                    p.line_segment([center, i_end], Stroke::new(1.3_f32, WARN));

                    // Chromatic-tinted scatter points matching actual Cb/Cr hue!
                    if aes.vectorscope.len() == 64 * 64 {
                        let peak = aes.vectorscope.iter().copied().max().unwrap_or(1).max(1) as f32;
                        for vy in 0..64 {
                            for vx in 0..64 {
                                let v = aes.vectorscope[vy * 64 + vx] as f32;
                                if v > 0.5 {
                                    let cb = (vx as f32 / 63.0 - 0.5) * 2.0;
                                    let cr = (0.5 - vy as f32 / 63.0) * 2.0;
                                    let px = Pos2::new(center.x + cb * rad, center.y - cr * rad);
                                    let a = ((v / peak).powf(0.45) * 235.0).clamp(36.0, 240.0) as u8;
                                    let r_c = (0.62 + cr * 0.7).clamp(0.25, 1.0);
                                    let b_c = (0.62 + cb * 0.85).clamp(0.25, 1.0);
                                    let g_c = (0.62 - 0.36 * cr - 0.18 * cb).clamp(0.25, 1.0);
                                    let pt_col = Color32::from_rgba_unmultiplied(
                                        (r_c * 255.0) as u8,
                                        (g_c * 255.0) as u8,
                                        (b_c * 255.0) as u8,
                                        a,
                                    );
                                    p.circle_filled(px, 1.5, pt_col);
                                }
                            }
                        }
                    }
                }
            }

            ui.add_space(5.0);
            if let Some(row) = photo {
                ui.horizontal(|ui| {
                    if let Some(iso) = row.meta.iso {
                        ui.label(egui::RichText::new(format!("ISO {iso}")).font(FontId::monospace(FONT_XS)).color(MUTED));
                        if let Some(fl) = row.meta.focal {
                            ui.label(egui::RichText::new(format!("{fl:.0}mm")).font(FontId::monospace(FONT_XS)).color(MUTED));
                        }
                        if let Some(ap) = row.meta.aperture {
                            ui.label(egui::RichText::new(format!("f/{ap:.1}")).font(FontId::monospace(FONT_XS)).color(MUTED));
                        }
                    } else {
                        ui.label(
                            egui::RichText::new(format!("{} × {}", row.width, row.height))
                                .font(FontId::monospace(FONT_XS))
                                .color(MUTED),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if let Some(sd) = aes.skin_hue_delta_deg {
                            let col = if sd.abs() <= 6.0 { INK_SUB } else { WARN };
                            ui.label(
                                egui::RichText::new(format!("人脸 {:+.1}°", sd))
                                    .font(FontId::monospace(FONT_XS))
                                    .color(col),
                            );
                        }
                        if h.clipped_high_pct > 2.0 {
                            ui.label(
                                egui::RichText::new(format!("高光 {:.1}%", h.clipped_high_pct))
                                    .font(FontId::monospace(FONT_XS))
                                    .color(WARN),
                            );
                        }
                    });
                });
            }
        });

    if toggle_clip {
        app.show_clipping = !app.show_clipping;
    }
}

/// Accordion section with bold heading, hover single-section Reset, and 100% consistent Lock.
#[allow(clippy::too_many_arguments)]
fn accordion_section(
    app: &mut PortraitApp,
    ui: &mut egui::Ui,
    id: &str,
    icon: Icon,
    title: &str,
    lock_key: Option<&str>,
    modified: bool,
    default_open: bool,
    on_reset: Option<fn(&mut Recipe)>,
    changed: &mut bool,
    committed: &mut bool,
    add_contents: impl FnOnce(&mut PortraitApp, &mut egui::Ui, bool, &mut bool, &mut bool),
) {
    let state_id = ui.id().with("acc_open").with(id);
    let mut is_open = ui.data_mut(|d| *d.get_temp_mut_or(state_id, default_open));
    let locked = lock_key
        .and_then(|k| {
            app.active_photo
                .as_ref()
                .map(|p| p.locks.iter().any(|l| l == k))
        })
        .unwrap_or(false);

    let top_rect = ui.available_rect_before_wrap();
    ui.painter().line_segment(
        [top_rect.left_top(), Pos2::new(top_rect.right(), top_rect.top())],
        Stroke::new(1.0_f32, LINE_SUBTLE),
    );

    let header_w = ui.available_width();
    let (hrect, hresp) = ui.allocate_exact_size(Vec2::new(header_w, 38.0), Sense::click());
    if hresp.hovered() {
        ui.painter()
            .rect_filled(hrect, 0.0, Color32::from_rgba_unmultiplied(255, 255, 255, 7));
    }
    paint_icon(
        ui.painter(),
        Rect::from_center_size(Pos2::new(hrect.left() + 20.0, hrect.center().y), Vec2::splat(14.5)),
        icon,
        if modified { ACCENT } else { MUTED },
    );
    let title_galley = ui
        .painter()
        .layout_no_wrap(title.to_string(), bold_font(FONT_SM), INK);
    let title_end_x = hrect.left() + 34.0 + title_galley.size().x;
    ui.painter().galley(
        Pos2::new(hrect.left() + 34.0, hrect.center().y - title_galley.size().y * 0.5),
        title_galley,
        INK,
    );
    if modified {
        ui.painter().circle_filled(
            Pos2::new(title_end_x + 7.0, hrect.center().y),
            2.6,
            ACCENT,
        );
    }

    // Per-section Reset button (visible when modified & unlocked!)
    let mut reset_clicked = false;
    if modified && !locked && on_reset.is_some() {
        let rr = Rect::from_center_size(
            Pos2::new(hrect.right() - 66.0, hrect.center().y),
            Vec2::splat(22.0),
        );
        let rresp = ui
            .interact(rr, ui.id().with("rst_btn").with(id), Sense::click())
            .on_hover_text(format!("重置「{title}」"));
        paint_icon(
            ui.painter(),
            Rect::from_center_size(rr.center(), Vec2::splat(12.5)),
            Icon::Reset,
            if rresp.hovered() { INK } else { MUTED },
        );
        if rresp.clicked() {
            reset_clicked = true;
        }
    }

    // Lock button
    let mut lock_clicked = false;
    if lock_key.is_some() {
        let lr = Rect::from_center_size(
            Pos2::new(hrect.right() - 42.0, hrect.center().y),
            Vec2::splat(24.0),
        );
        let lresp = ui
            .interact(lr, ui.id().with("lock_btn").with(id), Sense::click())
            .on_hover_text(if locked {
                "已锁定（保护不被预设/批量/AI 覆盖）"
            } else {
                "锁定本组参数"
            });
        paint_icon(
            ui.painter(),
            Rect::from_center_size(lr.center(), Vec2::splat(12.5)),
            if locked { Icon::Lock } else { Icon::Unlock },
            if locked {
                ACCENT
            } else if lresp.hovered() {
                INK_SUB
            } else {
                MUTED
            },
        );
        if lresp.clicked() {
            lock_clicked = true;
        }
    }

    if reset_clicked {
        if id == "crop" && app.canvas_tool == CanvasTool::Crop {
            app.reset_crop_stage();
        } else if let Some(f) = on_reset {
            f(&mut app.draft);
            *changed = true;
            *committed = true;
        }
    } else if lock_clicked {
        if let (Some(pid), Some(k)) = (app.active_id, lock_key) {
            if let Ok(u) = app.catalog.toggle_lock(pid, k) {
                app.refresh_active_metadata(u);
                app.refresh_catalog();
            }
        }
    } else if hresp.clicked() {
        is_open = !is_open;
        ui.data_mut(|d| d.insert_temp(state_id, is_open));
    }

    let caret_c = Pos2::new(hrect.right() - 18.0, hrect.center().y);
    let caret_pts = if is_open {
        vec![
            caret_c + Vec2::new(-3.8, -1.8),
            caret_c + Vec2::new(0.0, 2.2),
            caret_c + Vec2::new(3.8, -1.8),
        ]
    } else {
        vec![
            caret_c + Vec2::new(-1.8, -3.8),
            caret_c + Vec2::new(2.2, 0.0),
            caret_c + Vec2::new(-1.8, 3.8),
        ]
    };
    ui.painter()
        .add(egui::Shape::line(caret_pts, Stroke::new(1.4_f32, MUTED)));

    if is_open {
        egui::Frame::NONE
            .inner_margin(Margin {
                left: 16,
                right: 16,
                top: 4,
                bottom: 12,
            })
            .show(ui, |ui| {
                add_contents(app, ui, locked, changed, committed);
            });
    }
}

fn show_adjust_panel(
    app: &mut PortraitApp,
    ctx: &egui::Context,
    frame: &eframe::Frame,
    ui: &mut egui::Ui,
) {
    draw_scopes(app, ui);

    egui::Frame::NONE
        .inner_margin(Margin::symmetric(14, 7))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let applied=app.develop.last_auto.is_some() && app.auto_key()==app.develop.last_auto && !app.draft_dirty;
                let auto=ui.add_enabled_ui(app.auto_ready(), |ui|ghost_button(ui, Some(Icon::AutoWand), if applied{"已自动调整"}else{"自动调整"}, false)).inner;
                if auto.on_hover_text("自动调整曝光、色温和色调，保留锁定项")
                    .on_disabled_hover_text(if applied{"已应用推荐值，调整参数后可重新计算"}else{"请等待画面加载，退出裁切并确保曝光或白平衡未锁定"}).clicked()
                {
                    app.run_auto_develop(ctx, frame);
                }
                if ghost_button(ui, Some(Icon::Reset), "重置全部", false)
                    .on_hover_text("重置全部未锁定参数")
                    .clicked()
                {
                    let locks = app
                        .active_photo
                        .as_ref()
                        .map(|p| p.locks.clone())
                        .unwrap_or_default();
                    let reload_source = !app.draft.inpaint_strokes.is_empty()
                        || app.draft.stack.is_some()
                        || app.draft.geometry != Default::default();
                    app.draft = merge_preserving_locks(&app.draft, &Recipe::default(), &locks);
                    if reload_source {
                        app.reupload_inpainted_async(frame);
                    }
                    app.active_preset_id = None;
                    app.preset_base_recipe = None;
                    app.preset_manual_tweak = false;
                    app.last_ai_baseline = None;
                    app.draft_dirty = true;
                    app.hist_dirty = true;
                    app.commit_draft_if_dirty_with_frame("重置全部参数", Some(frame));
                    app.sync_active_lut(frame);
                }
            });
        });

    let mut changed = false;
    let mut committed = false;

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if let Some(plan) = &app.draft.stack {
                let locked = app.active_photo.as_ref().is_some_and(|p| p.locks.iter().any(|s| s == "effects"));
                let label = format!("{} · {} 张", plan.mode.label(), plan.frames.len() + 1);
                ui.horizontal_wrapped(|ui| {
                    ui.label(label);
                    if ui.add_enabled(!locked, egui::Button::new("解除合成"))
                        .on_hover_text("恢复主选原片，保留其他修图参数").clicked() {
                        app.draft.stack = None;
                        app.reupload_inpainted_async(frame);
                        changed = true;
                        committed = true;
                    }
                });
            }
            // 8. 人像精修 (effects lock)
            let m_port = app.draft.portrait_modified();
            accordion_section(
                app,
                ui,
                "portrait",
                Icon::Portrait,
                "人像精修",
                Some("effects"),
                m_port,
                false,
                Some(|r| {
                    r.effects.portrait = Default::default();
                    r.effects.faces.clear();
                    r.effects.anchors.clear();
                    r.effects.skin_shift = [0.0; 3];
                    r.effects.fabric = 0.0;
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    app.develop.portrait_open = true;
                    let count = app.active_sem_stats.face_count;
                    if count > 0 {
                        ui.horizontal_wrapped(|ui| {
                            for i in 0..=count {
                                let name = if i == 0 {
                                    "通用".to_owned()
                                } else {
                                    format!("人物 {i}")
                                };
                                if ui.selectable_label(i == app.active_person, name).clicked() {
                                    app.active_person = i;
                                }
                            }
                        });
                        if count > 1 {
                            ui.small("可直接点选画面中的人物 · 编号按原片位置");
                        }
                    } else if app.inpaint_busy {
                        ui.small("正在分析面部区域…");
                    } else if !app.active_sem_stats.parsed {
                        if ui
                            .link(
                                egui::RichText::new("设置 · 下载人脸分区，启用五官精修")
                                    .size(FONT_XS),
                            )
                            .clicked()
                        {
                            app.open_settings();
                            app.local_models_tab = true;
                        }
                    } else {
                        ui.small("当前照片未检测到人脸");
                    }
                    let id = app.active_person.min(count);
                    let fx = &mut app.draft.effects;
                    let slot = fx.face_slot(id, &app.develop.bounds).unwrap_or(0);
                    if fx.faces.len()
                        > (1..=count)
                            .filter(|&i| fx.face_slot(i, &app.develop.bounds).is_some())
                            .count()
                    {
                        ui.colored_label(
                            WARN,
                            "存在未匹配的分人调整，已暂停该部分。请重新选择人物。",
                        );
                    }
                    if slot != 0
                        && fx.faces.contains_key(&slot)
                        && !locked
                        && ui.small_button("此人恢复通用设置").clicked()
                    {
                        fx.faces.remove(&slot);
                        fx.anchors.remove(&slot);
                        *ch = true;
                        *cm = true;
                    }
                    let mut pt = fx.faces.get(&slot).copied().unwrap_or(fx.portrait);
                    let before = pt;
                    if !locked
                        && count > 0
                        && ui
                            .button("自然精修")
                            .on_hover_text("保留毛孔，均匀肤色与小范围光影，轻微补光")
                            .clicked()
                    {
                        pt = crate::recipe::Portrait {
                            skin_smooth: 35.,
                            pore_keep: 82.,
                            blemish: 45.,
                            dodge_burn: 38.,
                            shine: 30.,
                            skin_even: 36.,
                            redness: 28.,
                            under_eye: 25.,
                            eye_enhance: 20.,
                            fill_light: 12.,
                            ..Default::default()
                        };
                        *cm = true;
                    }
                    ui.add_space(4.);
                    ui.label(
                        egui::RichText::new("皮肤质感")
                            .font(bold_font(FONT_SM))
                            .color(INK_SUB),
                    );
                    pro_slider(
                        ui,
                        "自然磨皮",
                        &mut pt.skin_smooth,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "纹理保留",
                        &mut pt.pore_keep,
                        0.0..=100.0,
                        80.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "瑕疵修复",
                        &mut pt.blemish,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "光影均匀",
                        &mut pt.dodge_burn,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "油光控制",
                        &mut pt.shine,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    ui.add_space(4.);
                    ui.label(
                        egui::RichText::new("肤色")
                            .font(bold_font(FONT_SM))
                            .color(INK_SUB),
                    );
                    pro_slider(
                        ui,
                        "肤色统一",
                        &mut pt.skin_even,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "减轻泛红",
                        &mut pt.redness,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "肤色明度",
                        &mut pt.skin_light,
                        -100.0..=100.0,
                        0.0,
                        0,
                        locked,
                        None,
                        ch,
                        cm,
                    );
                    ui.add_space(4.);
                    ui.label(
                        egui::RichText::new("五官与光线")
                            .font(bold_font(FONT_SM))
                            .color(INK_SUB),
                    );
                    pro_slider(
                        ui,
                        "黑眼圈淡化",
                        &mut pt.under_eye,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || count == 0,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "眼神光",
                        &mut pt.eye_enhance,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || count == 0,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "眼白净化",
                        &mut pt.sclera,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || count == 0,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "自然齿白",
                        &mut pt.teeth_whiten,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || count == 0,
                        None,
                        ch,
                        cm,
                    );
                    pro_slider(
                        ui,
                        "面部补光",
                        &mut pt.fill_light,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || count == 0,
                        None,
                        ch,
                        cm,
                    );
                    if before != pt {
                        if id == 0 {
                            fx.portrait = pt;
                        } else if let Some(key) = fx.bind_face(id, &app.develop.bounds) {
                            fx.faces.insert(key, pt);
                        }
                        *ch = true;
                    }
                    ui.separator();
                    if !app.onnx_status.clothes {
                        ui.small("衣物平整需要在设置中下载服装分割模型");
                    }
                    pro_slider(
                        ui,
                        "衣物平整",
                        &mut fx.fabric,
                        0.0..=100.0,
                        0.0,
                        0,
                        locked || !app.onnx_status.clothes,
                        None,
                        ch,
                        cm,
                    );
                },
            );

            // 1. 光线 (tone lock)
            let m_tone = app.draft.tone_modified();
            accordion_section(
                app,
                ui,
                "tone",
                Icon::Sun,
                "光线",
                Some("tone"),
                m_tone,
                true,
                Some(|r| {
                    let d = crate::recipe::Tone::default();
                    r.tone.exposure = d.exposure;
                    r.tone.contrast = d.contrast;
                    r.tone.highlights = d.highlights;
                    r.tone.shadows = d.shadows;
                    r.tone.whites = d.whites;
                    r.tone.blacks = d.blacks;
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    pro_slider_styled(
                        ui,
                        "曝光",
                        &mut app.draft.tone.exposure,
                        -5.0..=5.0,
                        0.0,
                        2,
                        locked,
                        None,
                        SliderStyle { unit: " EV", signed: true, perceptual_kelvin: false },
                        ch,
                        cm,
                    );
                    pro_slider(ui, "对比度", &mut app.draft.tone.contrast, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "高光", &mut app.draft.tone.highlights, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "阴影", &mut app.draft.tone.shadows, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "白色色阶", &mut app.draft.tone.whites, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "黑色色阶", &mut app.draft.tone.blacks, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );

            // 2. 白平衡 (whiteBalance lock — perceptual Kelvin mapping!)
            let m_wb = app.draft.wb_modified();
            accordion_section(
                app,
                ui,
                "wb",
                Icon::Thermometer,
                "白平衡",
                Some("whiteBalance"),
                m_wb,
                true,
                Some(|r| r.wb = Default::default()),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    let temp_grad = Some((
                        Color32::from_rgb(92, 148, 214),
                        Color32::from_rgb(168, 168, 168),
                        Color32::from_rgb(232, 184, 102),
                    ));
                    let tint_grad = Some((
                        Color32::from_rgb(112, 174, 128),
                        Color32::from_rgb(168, 168, 168),
                        Color32::from_rgb(202, 118, 182),
                    ));
                    pro_slider_styled(
                        ui,
                        "色温",
                        &mut app.draft.wb.temp,
                        2000.0..=12000.0,
                        5500.0,
                        0,
                        locked,
                        temp_grad,
                        SliderStyle { unit: "K", signed: false, perceptual_kelvin: true },
                        ch,
                        cm,
                    );
                    pro_slider(ui, "色调", &mut app.draft.wb.tint, -150.0..=150.0, 0.0, 0, locked, tint_grad, ch, cm);
                },
            );

            // 3. 颜色与黑白 (color lock — unified Color / B&W segmented switch!)
            let m_col = app.draft.color_modified() || app.draft.bw_modified();
            accordion_section(
                app,
                ui,
                "color",
                Icon::Palette,
                "颜色与黑白",
                Some("color"),
                m_col,
                true,
                Some(|r| {
                    r.color.vibrance = 0.0;
                    r.color.saturation = 0.0;
                    r.color.hsl = Default::default();
                    r.color.bw = Default::default();
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    if !locked {
                        if let Some(pick) = segmented_control(
                            ui,
                            &[(None, "彩色"), (None, "黑白")],
                            usize::from(app.draft.color.bw.enabled),
                        ) {
                            let next_bw = pick == 1;
                            if app.draft.color.bw.enabled != next_bw {
                                app.draft.color.bw.enabled = next_bw;
                                *ch = true;
                                *cm = true;
                            }
                        }
                        ui.add_space(6.0);
                    }
                    if app.draft.color.bw.enabled {
                        pro_slider(ui, "红通道", &mut app.draft.color.bw.red, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "橙通道", &mut app.draft.color.bw.orange, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "黄通道", &mut app.draft.color.bw.yellow, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "绿通道", &mut app.draft.color.bw.green, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "青通道", &mut app.draft.color.bw.aqua, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "蓝通道", &mut app.draft.color.bw.blue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "紫通道", &mut app.draft.color.bw.purple, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "品红通道", &mut app.draft.color.bw.magenta, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    } else {
                        pro_slider(ui, "自然饱和度", &mut app.draft.color.vibrance, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        pro_slider(ui, "饱和度", &mut app.draft.color.saturation, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        ui.add_space(6.0);
                        let swatches = [
                            ("红", Color32::from_rgb(218, 96, 96)),
                            ("橙", Color32::from_rgb(226, 148, 78)),
                            ("黄", Color32::from_rgb(210, 188, 88)),
                            ("绿", Color32::from_rgb(108, 174, 112)),
                            ("青", Color32::from_rgb(88, 188, 184)),
                            ("蓝", Color32::from_rgb(102, 140, 204)),
                            ("紫", Color32::from_rgb(158, 124, 192)),
                            ("品红", Color32::from_rgb(206, 118, 168)),
                        ];
                        let avail_w = ui.available_width();
                        let sw_gap = ((avail_w - 8.0 * 20.0) / 7.0).clamp(4.0, 18.0);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = sw_gap;
                            for (i, (tip, col)) in swatches.iter().enumerate() {
                                let sel = app.hsl_band == i;
                                let (r, resp) =
                                    ui.allocate_exact_size(Vec2::splat(20.0), Sense::click());
                                ui.painter().circle_filled(r.center(), if sel { 8.0 } else { 6.5 }, *col);
                                if sel {
                                    ui.painter().circle_stroke(
                                        r.center(),
                                        9.5,
                                        Stroke::new(1.4_f32, INK),
                                    );
                                }
                                if resp.on_hover_text(*tip).clicked() {
                                    app.hsl_band = i;
                                }
                            }
                        });
                        ui.add_space(4.0);
                        let band_keys = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"];
                        if let Some(b) = app.draft.color.hsl.band_mut(band_keys[app.hsl_band]) {
                            pro_slider(ui, "色相", &mut b.hue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "饱和度", &mut b.saturation, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "明亮度", &mut b.luminance, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        }
                    }
                },
            );

            // 4. 色调曲线 (tone lock)
            let m_crv = app.draft.curve_modified();
            accordion_section(
                app,
                ui,
                "curve",
                Icon::Curve,
                "色调曲线",
                Some("tone"),
                m_crv,
                false,
                Some(|r| {
                    r.tone.curve_master = default_curve();
                    r.tone.curve_r = default_curve();
                    r.tone.curve_g = default_curve();
                    r.tone.curve_b = default_curve();
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    if let Some(pick) = segmented_control(
                        ui,
                        &[(None, "总曲线"), (None, "红"), (None, "绿"), (None, "蓝")],
                        app.curve_channel,
                    ) {
                        app.curve_channel = pick;
                        app.active_curve_pt = None;
                    }
                    ui.add_space(6.0);
                    let (pts, col) = match app.curve_channel {
                        1 => (&mut app.draft.tone.curve_r, Color32::from_rgb(235, 112, 112)),
                        2 => (&mut app.draft.tone.curve_g, Color32::from_rgb(118, 206, 134)),
                        3 => (&mut app.draft.tone.curve_b, Color32::from_rgb(116, 168, 244)),
                        _ => (&mut app.draft.tone.curve_master, INK),
                    };
                    let w = ui.available_width();
                    let (rect, resp) =
                        ui.allocate_exact_size(Vec2::new(w, 164.0), Sense::click_and_drag());
                    let p = ui.painter();
                    p.rect_filled(rect, CornerRadius::same(4), BG_INPUT);
                    for g in 1..4 {
                        let f = g as f32 / 4.0;
                        p.line_segment(
                            [Pos2::new(rect.left() + rect.width() * f, rect.top()), Pos2::new(rect.left() + rect.width() * f, rect.bottom())],
                            Stroke::new(1.0_f32, Color32::from_rgb(38, 38, 38)),
                        );
                        p.line_segment(
                            [Pos2::new(rect.left(), rect.top() + rect.height() * f), Pos2::new(rect.right(), rect.top() + rect.height() * f)],
                            Stroke::new(1.0_f32, Color32::from_rgb(38, 38, 38)),
                        );
                    }
                    p.line_segment(
                        [Pos2::new(rect.left(), rect.bottom()), Pos2::new(rect.right(), rect.top())],
                        Stroke::new(1.0_f32, LINE),
                    );

                    if !locked {
                        if resp.double_clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.02, 0.98) * 255.0;
                                let ny = (1.0 - (pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) * 255.0;
                                if pts.len() < 12 && !pts.iter().any(|pt| (pt[0] - nx).abs() < 8.0) {
                                    pts.push([nx, ny]);
                                    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
                                    *ch = true;
                                    *cm = true;
                                }
                            }
                        }
                        if resp.secondary_clicked() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * 255.0;
                                if pts.len() > 2 {
                                    if let Some((idx, pt)) = pts
                                        .iter()
                                        .enumerate()
                                        .skip(1)
                                        .take(pts.len() - 2)
                                        .min_by(|a, b| (a.1[0] - nx).abs().total_cmp(&(b.1[0] - nx).abs()))
                                    {
                                        if (pt[0] - nx).abs() < 18.0 {
                                            pts.remove(idx);
                                            app.active_curve_pt = None;
                                            *ch = true;
                                            *cm = true;
                                        }
                                    }
                                }
                            }
                        }
                        if resp.drag_started() {
                            if let Some(pos) = resp.interact_pointer_pos() {
                                let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * 255.0;
                                app.active_curve_pt = pts
                                    .iter()
                                    .enumerate()
                                    .min_by(|a, b| (a.1[0] - nx).abs().total_cmp(&(b.1[0] - nx).abs()))
                                    .map(|(i, _)| i);
                            }
                        }
                        if resp.dragged() {
                            if let (Some(idx), Some(pos)) =
                                (app.active_curve_pt, resp.interact_pointer_pos())
                            {
                                if idx < pts.len() {
                                    let ny = (1.0 - (pos.y - rect.top()) / rect.height()).clamp(0.0, 1.0) * 255.0;
                                    pts[idx][1] = ny;
                                    if idx > 0 && idx + 1 < pts.len() {
                                        let lo = pts[idx - 1][0] + 4.0;
                                        let hi = pts[idx + 1][0] - 4.0;
                                        let nx = ((pos.x - rect.left()) / rect.width()).clamp(0.0, 1.0) * 255.0;
                                        if hi > lo {
                                            pts[idx][0] = nx.clamp(lo, hi);
                                        }
                                    }
                                    *ch = true;
                                }
                            }
                        }
                        if resp.drag_stopped() {
                            app.active_curve_pt = None;
                            *cm = true;
                        }
                    }

                    let lut = eval_monotone_curve(pts);
                    let mut poly: Vec<Pos2> = (0..64)
                        .map(|i| {
                            let x = i * 4;
                            Pos2::new(
                                rect.left() + (x as f32 / 255.0) * rect.width(),
                                rect.bottom() - lut[x] * rect.height(),
                            )
                        })
                        .collect();
                    poly.push(Pos2::new(rect.right(), rect.bottom() - lut[255] * rect.height()));
                    p.add(egui::Shape::line(poly, Stroke::new(1.8_f32, col)));
                    for (i, pt) in pts.iter().enumerate() {
                        let c = Pos2::new(
                            rect.left() + (pt[0] / 255.0) * rect.width(),
                            rect.bottom() - (pt[1] / 255.0) * rect.height(),
                        );
                        let is_act = app.active_curve_pt == Some(i);
                        p.circle_filled(c, if is_act { 5.0 } else { 4.0 }, BG_STAGE);
                        p.circle_stroke(
                            c,
                            if is_act { 5.0 } else { 4.0 },
                            Stroke::new(1.8_f32, col),
                        );
                    }
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if !locked && ghost_button(ui, Some(Icon::Reset), "重置通道", false).clicked() {
                            *pts = default_curve();
                            app.active_curve_pt = None;
                            *ch = true;
                            *cm = true;
                        }
                        ui.label(egui::RichText::new("双击加点 · 右键删点").size(FONT_XS).color(MUTED));
                    });
                },
            );

            // 5. 色彩分级 (color lock — real interactive 2D Color Grading Wheel!)
            let m_gr = app.draft.grading_modified();
            accordion_section(
                app,
                ui,
                "grade",
                Icon::Aperture,
                "色彩分级",
                Some("color"),
                m_gr,
                false,
                Some(|r| r.color.grading = Default::default()),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    if let Some(pick) = segmented_control(
                        ui,
                        &[(None, "阴影"), (None, "中间调"), (None, "高光")],
                        app.grade_band,
                    ) {
                        app.grade_band = pick;
                    }
                    ui.add_space(8.0);
                    let (salt, gw) = match app.grade_band {
                        1 => ("mid", &mut app.draft.color.grading.midtones),
                        2 => ("hi", &mut app.draft.color.grading.highlights),
                        _ => ("sh", &mut app.draft.color.grading.shadows),
                    };
                    ui.horizontal(|ui| {
                        color_wheel(ui, salt, &mut gw.hue, &mut gw.saturation, locked, ch, cm);
                        ui.add_space(8.0);
                        ui.vertical(|ui| {
                            ui.add_space(16.0);
                            let preview_col = if gw.saturation > 0.5 {
                                hsv_to_color32(gw.hue, (gw.saturation / 100.0).clamp(0.25, 0.9), 0.9)
                            } else {
                                MUTED
                            };
                            ui.horizontal(|ui| {
                                let (dr, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                                ui.painter().circle_filled(dr.center(), 4.5, preview_col);
                                ui.label(
                                    egui::RichText::new(format!("H {:.0}°", gw.hue))
                                        .font(FontId::monospace(FONT_SM))
                                        .color(INK_SUB),
                                );
                            });
                            ui.label(
                                egui::RichText::new(format!("S {:.0}%", gw.saturation))
                                    .font(FontId::monospace(FONT_SM))
                                    .color(INK_SUB),
                            );
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new("拖拽色轮调色\n双击色轮归零")
                                    .size(FONT_XS)
                                    .color(MUTED),
                            );
                        });
                    });
                    ui.add_space(6.0);
                    pro_slider(ui, "亮度", &mut gw.luminance, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );

            // 6. 质感与细节 (detail lock — 100% consistent with merge_preserving_locks("detail")!)
            let m_det = app.draft.detail_only_modified();
            accordion_section(
                app,
                ui,
                "detail",
                Icon::Sliders,
                "质感与细节",
                Some("detail"),
                m_det,
                false,
                Some(|r| {
                    r.tone.texture = 0.0;
                    r.tone.clarity = 0.0;
                    r.tone.dehaze = 0.0;
                    r.detail = Default::default();
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    pro_slider(ui, "纹理", &mut app.draft.tone.texture, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "清晰度", &mut app.draft.tone.clarity, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "去朦胧", &mut app.draft.tone.dehaze, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "锐化", &mut app.draft.detail.sharpening, 0.0..=150.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "明度降噪", &mut app.draft.detail.noise_reduction, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "彩色降噪", &mut app.draft.detail.chroma_nr, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );

            accordion_section(app,ui,"adaptive_detail",Icon::Film,"智能降噪与纹理",Some("effects"),
                app.draft.effects.smart_denoise>0. || app.draft.effects.micro_detail>0.,false,
                Some(|r|{r.effects.smart_denoise=0.;r.effects.micro_detail=0.;}),&mut changed,&mut committed,
                |app,ui,locked,ch,cm|{
                    pro_slider(ui,"智能降噪",&mut app.draft.effects.smart_denoise,0.0..=100.0,0.0,0,locked,None,ch,cm);
                    pro_slider(ui,"精细纹理",&mut app.draft.effects.micro_detail,0.0..=100.0,0.0,0,locked,None,ch,cm);
                });

            // 7. 胶片与氛围 (effects lock — 100% consistent with merge_preserving_locks("effects")!)
            let m_fx = app.draft.film_effects_modified();
            accordion_section(
                app,
                ui,
                "film_fx",
                Icon::Film,
                "胶片与氛围",
                Some("effects"),
                m_fx,
                false,
                Some(|r| {
                    r.effects.vignette = 0.0;
                    r.effects.grain = 0.0;
                    r.effects.halation = 0.0;
                    r.effects.orton_glow = 0.0;
                    r.effects.lens_blur = 0.0;
                    r.effects.depth_haze = 0.0;
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    pro_slider(ui, "暗角", &mut app.draft.effects.vignette, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "胶片颗粒", &mut app.draft.effects.grain, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "胶片红晕", &mut app.draft.effects.halation, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "柔焦泛光", &mut app.draft.effects.orton_glow, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "景深虚化", &mut app.draft.effects.lens_blur, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    if app.draft.effects.lens_blur > 0.5 {
                        pro_slider(ui, "对焦深度", &mut app.draft.effects.focus_depth, 0.0..=1.0, 0.25, 2, locked, None, ch, cm);
                    }
                    pro_slider(ui, "空气透视", &mut app.draft.effects.depth_haze, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );

            // 9. 光学校正 (optics lock)
            let m_opt = app.draft.optics_modified();
            accordion_section(
                app,
                ui,
                "optics",
                Icon::Lens,
                "光学校正",
                Some("optics"),
                m_opt,
                false,
                Some(|r| r.optics = Default::default()),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    if !locked
                        && ghost_button(ui, Some(Icon::Lens), "自动匹配镜头配置", app.draft.optics.auto_profile)
                            .clicked()
                    {
                        app.draft.optics.auto_profile = !app.draft.optics.auto_profile;
                        if app.draft.optics.auto_profile {
                            app.apply_lensfun_profile(ctx, frame);
                        } else {
                            *ch = true;
                            *cm = true;
                        }
                    }
                    ui.add_space(4.0);
                    pro_slider(ui, "畸变校正", &mut app.draft.optics.distortion, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "镜头暗角", &mut app.draft.optics.lens_vignette, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "去紫边", &mut app.draft.optics.defringe, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "红青色差", &mut app.draft.optics.ca_red, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "蓝黄色差", &mut app.draft.optics.ca_blue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );

            // 10. 局部蒙版 (layers lock — canvas Brush/Heal entry lives cleanly in the top Tool Dock!)
            let m_mask = !app.draft.layers.is_empty() || !app.draft.spots.is_empty();
            accordion_section(
                app,
                ui,
                "masks",
                Icon::Layers,
                "局部蒙版",
                Some("layers"),
                m_mask,
                false,
                Some(|r| {
                    r.layers.clear();
                    r.spots.clear();
                }),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    let active = app.draft.layers.iter().filter(|l| l.enabled).count();
                    let space = active < crate::gpu::MAX_GPU_MASKS;
                    ui.label(format!(
                        "已启用 {active} / 16 层{}",
                        if space { "" } else { " · 请先关闭一层" }
                    ));
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        for kind in [
                            MaskKind::Gradient,
                            MaskKind::Radial,
                            MaskKind::Luminance,
                            MaskKind::ColorRange,
                            MaskKind::Brush,
                        ] {
                            if !locked
                                && space
                                && ghost_button(ui, None, &format!("+ {}", kind.label()), false)
                                    .clicked()
                            {
                                let idx = app.draft.layers.len();
                                app.draft.layers.push(MaskLayer {
                                    id: uuid::Uuid::new_v4().to_string(),
                                    name: format!("{} {}", kind.label(), idx + 1),
                                    kind,
                                    ..Default::default()
                                });
                                app.selected_layer = idx;
                                app.mask_overlay = true;
                                if kind == MaskKind::Brush {
                                    app.canvas_tool = CanvasTool::Brush;
                                }
                                *ch = true;
                                *cm = true;
                            }
                        }
                    });
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        for sem in [
                            SemanticTarget::Sky,
                            SemanticTarget::Subject,
                            SemanticTarget::Skin,
                            SemanticTarget::Background,
                            SemanticTarget::DepthNear,
                            SemanticTarget::DepthFar,
                        ] {
                            if !locked
                                && space
                                && ghost_button(ui, None, &format!("+ {}", sem.label()), false)
                                    .clicked()
                            {
                                let idx = app.draft.layers.len();
                                app.draft.layers.push(MaskLayer {
                                    id: uuid::Uuid::new_v4().to_string(),
                                    name: sem.label().into(),
                                    kind: MaskKind::Semantic,
                                    semantic: sem,
                                    ..Default::default()
                                });
                                app.selected_layer = idx;
                                app.mask_overlay = true;
                                *ch = true;
                                *cm = true;
                            }
                        }
                    });
                    if !app.draft.layers.is_empty() {
                        if app.selected_layer >= app.draft.layers.len() {
                            app.selected_layer = 0;
                        }
                        ui.add_space(6.0);
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                            for i in 0..app.draft.layers.len() {
                                let name = if app.draft.layers[i].enabled {
                                    app.draft.layers[i].name.clone()
                                } else {
                                    format!("{} (关)", app.draft.layers[i].name)
                                };
                                if ghost_button(ui, None, &name, app.selected_layer == i).clicked() {
                                    app.selected_layer = i;
                                }
                            }
                        });
                        let idx = app.selected_layer;
                        let mut delete_me = false;
                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            if !locked
                                && ghost_button(
                                    ui,
                                    None,
                                    if app.draft.layers[idx].enabled { "启用" } else { "已关" },
                                    app.draft.layers[idx].enabled,
                                )
                                .clicked()
                            {
                                if space || app.draft.layers[idx].enabled {
                                    app.draft.layers[idx].enabled = !app.draft.layers[idx].enabled;
                                } else {
                                    return;
                                }
                                *ch = true;
                                *cm = true;
                            }
                            if ghost_button(ui, Some(Icon::Eye), "叠色", app.mask_overlay).clicked() {
                                app.mask_overlay = !app.mask_overlay;
                            }
                            if !locked
                                && ghost_button(ui, None, "反选", app.draft.layers[idx].invert).clicked()
                            {
                                app.draft.layers[idx].invert = !app.draft.layers[idx].invert;
                                *ch = true;
                                *cm = true;
                            }
                            if !locked && icon_button(ui, Icon::Trash, "删除蒙版", false, true).clicked() {
                                delete_me = true;
                            }
                        });
                        if delete_me {
                            app.draft.layers.remove(idx);
                            app.selected_layer = 0;
                            app.mask_overlay = false;
                            if app.canvas_tool == CanvasTool::Brush {
                                app.canvas_tool = CanvasTool::Pan;
                            }
                            *ch = true;
                            *cm = true;
                        } else {
                            if idx > 0 && !locked {
                                ui.add_space(4.0);
                                let cur_c = match app.draft.layers[idx].combine {
                                    MaskCombine::Normal => 0,
                                    MaskCombine::IntersectPrev => 1,
                                    MaskCombine::SubtractPrev => 2,
                                };
                                if let Some(pick) = segmented_control(
                                    ui,
                                    &[
                                        (None, MaskCombine::Normal.label()),
                                        (None, MaskCombine::IntersectPrev.label()),
                                        (None, MaskCombine::SubtractPrev.label()),
                                    ],
                                    cur_c,
                                ) {
                                    app.draft.layers[idx].combine = match pick {
                                        1 => MaskCombine::IntersectPrev,
                                        2 => MaskCombine::SubtractPrev,
                                        _ => MaskCombine::Normal,
                                    };
                                    *ch = true;
                                    *cm = true;
                                }
                            }
                            if app.draft.layers[idx].kind == MaskKind::Brush && !locked {
                                ui.add_space(4.0);
                                let mut br_pct = app.brush_radius * 100.0;
                                let mut bch = false;
                                let mut bcm = false;
                                pro_slider_styled(
                                    ui,
                                    "画笔半径",
                                    &mut br_pct,
                                    1.0..=25.0,
                                    4.5,
                                    1,
                                    false,
                                    None,
                                    SliderStyle { unit: "%", signed: false, perceptual_kelvin: false },
                                    &mut bch,
                                    &mut bcm,
                                );
                                if bch {
                                    app.brush_radius = (br_pct / 100.0).clamp(0.008, 0.25);
                                }
                            }
                            let l = &mut app.draft.layers[idx];
                            match l.kind {
                                MaskKind::Gradient => {
                                    pro_slider(ui, "起点 X", &mut l.start[0], 0.0..=1.0, 0.5, 2, locked, None, ch, cm);
                                    pro_slider(ui, "起点 Y", &mut l.start[1], 0.0..=1.0, 0.0, 2, locked, None, ch, cm);
                                    pro_slider(ui, "终点 X", &mut l.end[0], 0.0..=1.0, 0.5, 2, locked, None, ch, cm);
                                    pro_slider(ui, "终点 Y", &mut l.end[1], 0.0..=1.0, 0.48, 2, locked, None, ch, cm);
                                }
                                MaskKind::Radial => {
                                    pro_slider(ui, "中心 X", &mut l.center[0], 0.0..=1.0, 0.5, 2, locked, None, ch, cm);
                                    pro_slider(ui, "中心 Y", &mut l.center[1], 0.0..=1.0, 0.5, 2, locked, None, ch, cm);
                                    pro_slider(ui, "半径 X", &mut l.radius[0], 0.05..=1.0, 0.35, 2, locked, None, ch, cm);
                                    pro_slider(ui, "半径 Y", &mut l.radius[1], 0.05..=1.0, 0.35, 2, locked, None, ch, cm);
                                }
                                MaskKind::Luminance => {
                                    pro_slider(ui, "最低亮度", &mut l.lum_min, 0.0..=1.0, 0.65, 2, locked, None, ch, cm);
                                    pro_slider(ui, "最高亮度", &mut l.lum_max, 0.0..=1.0, 1.0, 2, locked, None, ch, cm);
                                }
                                MaskKind::ColorRange => {
                                    pro_slider_styled(
                                        ui,
                                        "目标色相",
                                        &mut l.hue,
                                        0.0..=360.0,
                                        25.0,
                                        0,
                                        locked,
                                        None,
                                        SliderStyle { unit: "°", signed: false, perceptual_kelvin: false },
                                        ch,
                                        cm,
                                    );
                                    pro_slider(ui, "色相容差", &mut l.hue_range, 5.0..=120.0, 30.0, 0, locked, None, ch, cm);
                                    pro_slider(ui, "最小饱和度", &mut l.sat_min, 0.0..=1.0, 0.12, 2, locked, None, ch, cm);
                                }
                                MaskKind::Brush | MaskKind::Semantic => {}
                            }
                            pro_slider(ui, "羽化", &mut l.feather, 0.0..=100.0, 35.0, 0, locked, None, ch, cm);
                            pro_slider_styled(
                                ui,
                                "不透明度",
                                &mut l.opacity,
                                0.0..=100.0,
                                100.0,
                                0,
                                locked,
                                None,
                                SliderStyle { unit: "%", signed: false, perceptual_kelvin: false },
                                ch,
                                cm,
                            );
                            pro_slider_styled(
                                ui,
                                "局部曝光",
                                &mut l.adjust.exposure,
                                -2.5..=2.5,
                                0.0,
                                2,
                                locked,
                                None,
                                SliderStyle { unit: " EV", signed: true, perceptual_kelvin: false },
                                ch,
                                cm,
                            );
                            pro_slider(ui, "局部高光", &mut l.adjust.highlights, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部阴影", &mut l.adjust.shadows, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部冷暖", &mut l.adjust.warmth, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部色调", &mut l.adjust.tint, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部对比度", &mut l.adjust.contrast, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部饱和度", &mut l.adjust.saturation, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部清晰度", &mut l.adjust.clarity, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部去朦胧", &mut l.adjust.dehaze, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                            pro_slider(ui, "局部锐化", &mut l.adjust.sharpening, 0.0..=100.0, 0.0, 0, locked, None, ch, cm);
                        }
                    }
                    if !app.draft.spots.is_empty() {
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("污点修复：{} 处", app.draft.spots.len()))
                                    .size(FONT_XS)
                                    .color(MUTED),
                            );
                            if !locked && ghost_button(ui, None, "清空修复点", false).clicked() {
                                app.draft.spots.clear();
                                app.selected_spot = None;
                                *ch = true;
                                *cm = true;
                            }
                        });
                    }
                },
            );

            // 11. 裁切与几何 (crop lock)
            let m_geo = app.draft.geometry_modified();
            accordion_section(
                app,
                ui,
                "crop",
                Icon::Crop,
                "裁切与几何",
                Some("crop"),
                m_geo,
                false,
                Some(super::develop::reset_geometry),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    let staging=app.canvas_tool==CanvasTool::Crop;
                    let (mut angle_changed,mut angle_done)=(false,false);
                    pro_slider_styled(
                        ui,
                        "水平拉直",
                        if staging{&mut app.develop.crop_angle}else{&mut app.draft.geometry.rotate},
                        -45.0..=45.0,
                        0.0,
                        1,
                        locked,
                        None,
                        SliderStyle { unit: "°", signed: true, perceptual_kelvin: false },
                        &mut angle_changed,
                        &mut angle_done,
                    );
                    if !staging {
                        *ch |= angle_changed;
                        *cm |= angle_done;
                    }
                    let geo = if staging {
                        &mut app.develop.crop_geo
                    } else {
                        &mut app.draft.geometry
                    };
                    let (mut changed_geo, mut done_geo) = (false, false);
                    pro_slider(
                        ui,
                        "垂直透视",
                        &mut geo.vertical,
                        -100.0..=100.0,
                        0.,
                        0,
                        locked,
                        None,
                        &mut changed_geo,
                        &mut done_geo,
                    );
                    pro_slider(
                        ui,
                        "水平透视",
                        &mut geo.horizontal,
                        -100.0..=100.0,
                        0.,
                        0,
                        locked,
                        None,
                        &mut changed_geo,
                        &mut done_geo,
                    );
                    if !staging {
                        *ch |= changed_geo;
                        *cm |= done_geo;
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        for (label,steps) in [("左转 90°",3),("右转 90°",1)] {
                            if !locked && ghost_button(ui,None,label,false).clicked() {
                                if app.canvas_tool==CanvasTool::Crop {app.rotate_crop(steps);}
                                else {
                                    app.develop.view_turn=0;
                                    super::develop::rotate_recipe(&mut app.draft,steps);
                                    app.ai_roi=None;
                                    app.reupload_inpainted_async(frame);
                                    *ch=true;*cm=true;
                                }
                            }
                        }
                        let old = app.draft.geometry.clone();
                        let geo = if staging {
                            &mut app.develop.crop_geo
                        } else {
                            &mut app.draft.geometry
                        };
                        for (label, value) in
                            [("水平翻转", &mut geo.flip_h), ("垂直翻转", &mut geo.flip_v)]
                        {
                            if !locked && ghost_button(ui, None, label, *value).clicked() {
                                *value = !*value;
                                if !staging {
                                    *ch = true;
                                    *cm = true;
                                }
                            }
                        }
                        if !staging && old != app.draft.geometry {
                            crate::recipe::remap_local_edits(&mut app.draft, &old);
                            app.ai_roi = None;
                            app.reupload_inpainted_async(frame);
                        }
                    });
                    let (src_w, src_h) = app
                        .active_decoded
                        .as_ref()
                        .map(|d| (d.width, d.height))
                        .unwrap_or((3, 2));
                    let turns=app.draft.geometry.turn+if staging{app.develop.crop_turn}else{0};
                    let (rot_w, rot_h) = if turns % 2 == 1 {
                        (src_h, src_w)
                    } else {
                        (src_w, src_h)
                    };
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                        for (name, ratio_opt) in [
                            ("16:9", Some(16.0 / 9.0)),
                            ("4:3", Some(4.0 / 3.0)),
                            ("3:2", Some(3.0 / 2.0)),
                            ("4:5", Some(4.0 / 5.0)),
                            ("1:1", Some(1.0)),
                            ("原比例", None),
                        ] {
                            let target_crop = ratio_opt.map(|r| compute_aspect_crop(rot_w, rot_h, r));
                            let current=if staging{app.crop_aspect.map(|_|app.crop_draft)}else{app.draft.geometry.crop};
                            let active = match (current, target_crop) {
                                (None, None) => true,
                                (Some(a), Some(b)) => {
                                    (a[0] - b[0]).abs() < 0.01
                                        && (a[1] - b[1]).abs() < 0.01
                                        && (a[2] - b[2]).abs() < 0.01
                                        && (a[3] - b[3]).abs() < 0.01
                                }
                                _ => false,
                            };
                            if !locked && ghost_button(ui, None, name, active).clicked() {
                                if staging{
                                    app.crop_draft=target_crop.unwrap_or([0.,0.,1.,1.]);
                                    app.crop_aspect=ratio_opt;
                                }else{
                                    app.draft.geometry.crop = target_crop;
                                    *ch = true;
                                    *cm = true;
                                }
                            }
                        }
                    });
                },
            );

            // 12. 相机校准 (color lock)
            let m_cal = app.draft.calibration_modified();
            accordion_section(
                app,
                ui,
                "calibration",
                Icon::Palette,
                "相机校准",
                Some("color"),
                m_cal,
                false,
                Some(|r| r.color.calibration = Default::default()),
                &mut changed,
                &mut committed,
                |app, ui, locked, ch, cm| {
                    pro_slider(ui, "红原色色相", &mut app.draft.color.calibration.red_hue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "红原色饱和度", &mut app.draft.color.calibration.red_sat, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "绿原色色相", &mut app.draft.color.calibration.green_hue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "绿原色饱和度", &mut app.draft.color.calibration.green_sat, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "蓝原色色相", &mut app.draft.color.calibration.blue_hue, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                    pro_slider(ui, "蓝原色饱和度", &mut app.draft.color.calibration.blue_sat, -100.0..=100.0, 0.0, 0, locked, None, ch, cm);
                },
            );
        });

    if changed {
        app.draft_dirty = true;
        app.hist_dirty = true;
        if app.active_preset_id.is_some() {
            app.preset_manual_tweak = true;
        }
    }
    if committed {
        app.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
        app.update_histogram(ctx, frame, true);
    }
}

/// Restrained Achromatic Darkroom Presets & 3D LUT Studio (Single canonical LUT home!).
fn show_presets_panel(
    app: &mut PortraitApp,
    ctx: &egui::Context,
    frame: &eframe::Frame,
    ui: &mut egui::Ui,
) {
    let locks = app
        .active_photo
        .as_ref()
        .map(|p| p.locks.clone())
        .unwrap_or_default();
    let look_locked = locks.iter().any(|l| l == "look");
    let cur_pid = app.active_id.unwrap_or(0);

    // Keep search and categories visible while scrolling through presets.
    egui::Frame::NONE
        .inner_margin(Margin {
            left: 14,
            right: 14,
            top: 10,
            bottom: 8,
        })
        .show(ui, |ui| {
            // Search field
            egui::Frame::NONE
                .fill(BG_INPUT)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let (ir, _) = ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                        paint_icon(ui.painter(), ir, Icon::Search, MUTED);
                        let w = (ui.available_width() - if app.preset_search.is_empty() { 4.0 } else { 32.0 }).max(80.0);
                        ui.add(
                            egui::TextEdit::singleline(&mut app.preset_search)
                                .frame(false)
                                .desired_width(w)
                                .hint_text("搜索预设：富士 / Portra / 王家卫 / 黑白…"),
                        );
                        if !app.preset_search.is_empty()
                            && icon_button(ui, Icon::Close, "清空搜索", false, true).clicked()
                        {
                            app.preset_search.clear();
                        }
                    });
                });

            ui.add_space(7.0);
            // Pinned category shortcuts stay available as the preset list scrolls.
            let custom_cnt = app.presets.iter().filter(|p| !p.builtin).count();
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                for category in ["全部", "我的", "富士", "柯达/电影", "经典相机", "人像",
                                 "风光", "大师/旅拍", "创意/复古", "黑白"] {
                    let label = if category == "我的" && custom_cnt > 0 {
                        format!("我的 {custom_cnt}")
                    } else {
                        category.to_owned()
                    };
                    if ui.selectable_label(app.preset_category == category, label).clicked() {
                        app.preset_category = category.into();
                        app.preset_search.clear();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("管理预设").size(FONT_XS).color(MUTED));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if icon_button(
                        ui,
                        Icon::ImagePlus,
                        "从参考样片提取为自定义预设",
                        false,
                        app.active_decoded.is_some(),
                    )
                    .clicked()
                    {
                        if let Some(p) = rfd::FileDialog::new()
                            .add_filter(
                                "参考样片",
                                &["jpg", "jpeg", "png", "webp", "tif", "tiff", "heic"],
                            )
                            .pick_file()
                        {
                            app.extract_preset_from_sample(ctx, frame, &p);
                        }
                    }
                    if icon_button(
                        ui,
                        Icon::Download,
                        "批量导入 Lightroom (.xmp) 预设",
                        false,
                        true,
                    )
                    .clicked()
                    {
                        if let Some(files) = rfd::FileDialog::new()
                            .add_filter("Lightroom 预设 (.xmp)", &["xmp"])
                            .pick_files()
                        {
                            let mut ok = 0usize;
                            let mut fail = 0usize;
                            for f in files {
                                if app.catalog.import_xmp_preset(&f).is_ok() {
                                    ok += 1;
                                } else {
                                    fail += 1;
                                }
                            }
                            app.presets = app.catalog.list_presets();
                            if ok > 0 {
                                app.preset_category = "我的".into();
                            }
                            app.notify(
                                ctx,
                                if fail == 0 {
                                    format!("已导入 {ok} 套 XMP 预设至「我的」")
                                } else {
                                    format!("已导入 {ok} 套 XMP 预设，跳过 {fail} 个")
                                },
                            );
                        }
                    }
                    if ghost_button(ui, Some(Icon::StarOutline), "存为预设", app.show_preset_save_bar)
                        .clicked()
                    {
                        app.show_preset_save_bar = !app.show_preset_save_bar;
                    }
                });
            });

            if app.show_preset_save_bar {
                ui.add_space(6.0);
                egui::Frame::NONE
                    .fill(BG_CARD)
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let w = (ui.available_width() - 64.0).max(100.0);
                            ui.add(
                                egui::TextEdit::singleline(&mut app.new_preset_name)
                                    .desired_width(w)
                                    .hint_text("输入自定义预设名称…"),
                            );
                            if primary_button(ui, None, "保存", !app.new_preset_name.trim().is_empty())
                                .clicked()
                            {
                                match app.catalog.save_preset_with_category(
                                    "我的",
                                    &app.new_preset_name,
                                    "自定义调色预设",
                                    &app.draft,
                                ) {
                                    Ok(_) => {
                                        let saved_name = app.new_preset_name.trim().to_string();
                                        app.new_preset_name.clear();
                                        app.show_preset_save_bar = false;
                                        app.presets = app.catalog.list_presets();
                                        app.preset_category = "我的".into();
                                        app.notify(ctx, format!("已保存预设「{saved_name}」"));
                                    }
                                    Err(e) => app.notify(ctx, format!("保存预设失败: {e}")),
                                }
                            }
                        });
                    });
            }

            ui.add_space(8.0);
            // Neutral Preset Amount & Protection Dock (zero loud colored boxes!)
            egui::Frame::NONE
                .fill(BG_CARD)
                .corner_radius(CornerRadius::same(6))
                .inner_margin(Margin::symmetric(10, 7))
                .show(ui, |ui| {
                    let mut amt_changed = false;
                    let mut amt_committed = false;
                    pro_slider_styled(
                        ui,
                        "预设强度",
                        &mut app.preset_amount,
                        0.0..=100.0,
                        100.0,
                        0,
                        false,
                        None,
                        SliderStyle { unit: "%", signed: false, perceptual_kelvin: false },
                        &mut amt_changed,
                        &mut amt_committed,
                    );
                    ui.add_space(4.0);
                    let mut toggle_reapply = false;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if ghost_button(ui, None, "保留曝光", app.preset_keep_exposure)
                            .on_hover_text("切换预设时不覆盖当前已调好的曝光值")
                            .clicked()
                        {
                            app.preset_keep_exposure = !app.preset_keep_exposure;
                            toggle_reapply = true;
                        }
                        if ghost_button(ui, None, "保留白平衡", app.preset_keep_wb)
                            .on_hover_text("切换预设时不覆盖当前色温与色调")
                            .clicked()
                        {
                            app.preset_keep_wb = !app.preset_keep_wb;
                            toggle_reapply = true;
                        }
                        if app.active_preset_id.is_some() {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icon_button(
                                    ui,
                                    Icon::Reset,
                                    "还原到套用预设前的画面",
                                    false,
                                    true,
                                )
                                .clicked()
                                {
                                    if let Some((pid, base)) = app.preset_base_recipe.clone() {
                                        if pid == cur_pid {
                                            app.draft = merge_preserving_locks(&app.draft, &base, &locks);
                                            app.active_preset_id = None;
                                            app.preset_base_recipe = None;
                                            app.preset_manual_tweak = false;
                                            app.draft_dirty = true;
                                            app.hist_dirty = true;
                                            app.commit_draft_if_dirty_with_frame("还原预设前状态", Some(frame));
                                            app.update_histogram(ctx, frame, true);
                                        }
                                    }
                                }
                            });
                        }
                    });
                    if app.preset_manual_tweak && app.active_preset_id.is_some() {
                        ui.add_space(3.0);
                        ui.label(
                            egui::RichText::new("已手动精修参数 · 拖动强度将从套用前重新混合")
                                .size(FONT_XS)
                                .color(WARN),
                        );
                    }

                    if (amt_changed || toggle_reapply) && app.active_preset_id.is_some() {
                        if let Some(aid) = app.active_preset_id {
                            if let Some(pr) = app.presets.iter().find(|p| p.id == aid).cloned() {
                                if let Some((pid, base)) = app.preset_base_recipe.clone() {
                                    if pid == cur_pid {
                                        app.preset_manual_tweak = false;
                                        app.draft = blend_preset_recipe(
                                            &base,
                                            &pr.recipe,
                                            app.preset_amount / 100.0,
                                            app.preset_keep_exposure,
                                            app.preset_keep_wb,
                                            &locks,
                                        );
                                        app.draft_dirty = true;
                                        app.hist_dirty = true;
                                        if amt_committed || toggle_reapply {
                                            app.commit_draft_if_dirty_with_frame(
                                                &format!("预设 · {} ({:.0}%)", pr.name, app.preset_amount),
                                                Some(frame),
                                            );
                                            app.update_histogram(ctx, frame, true);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
        });

    let sep = ui.available_rect_before_wrap();
    ui.painter().line_segment(
        [sep.left_top(), Pos2::new(sep.right(), sep.top())],
        Stroke::new(1.0_f32, LINE_SUBTLE),
    );

    // 2. Scrollable 2-Column Achromatic Darkroom Preset Grid + Canonical 3D LUT Dock
    let q = app.preset_search.trim().to_lowercase();
    let filtered: Vec<_> = app
        .presets
        .iter()
        .filter(|p| {
            let cat_ok = app.preset_category == "全部"
                || (app.preset_category == "我的" && !p.builtin)
                || p.category == app.preset_category;
            let q_ok = q.is_empty()
                || p.name.to_lowercase().contains(&q)
                || p.description.to_lowercase().contains(&q)
                || p.category.to_lowercase().contains(&q);
            cat_ok && q_ok
        })
        .cloned()
        .collect();

    let base_for_preview = app
        .preset_base_recipe
        .as_ref()
        .filter(|(pid, _)| *pid == cur_pid && !app.preset_manual_tweak)
        .map(|(_, r)| r.clone())
        .unwrap_or_else(|| app.draft.clone());

    let mut apply_req: Option<crate::catalog::PresetRecord> = None;
    let mut delete_req: Option<i64> = None;

    egui::ScrollArea::vertical()
        .id_salt(("preset_grid", &app.preset_category))
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::NONE
                .inner_margin(Margin::symmetric(14, 10))
                .show(ui, |ui| {
                    if filtered.is_empty() {
                        ui.add_space(20.0);
                        ui.vertical_centered(|ui| {
                            ui.label(
                                egui::RichText::new(if app.preset_category == "我的" {
                                    "暂无自定义预设\n点击上方「存为预设 / 导入 XMP / 样片提取」创建"
                                } else {
                                    "未找到匹配的预设"
                                })
                                .size(FONT_SM)
                                .color(MUTED),
                            );
                        });
                        ui.add_space(20.0);
                    } else {
                        let gap = 7.0;
                        let card_w = ((ui.available_width() - gap) * 0.5).max(115.0);
                        let card_h = 64.0;
                        for pair in filtered.chunks(2) {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for pr in pair {
                                    let is_act = app.active_preset_id == Some(pr.id);
                                    let (rect, resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, card_h),
                                        Sense::click(),
                                    );
                                    let hovered = resp.hovered();
                                    let fill = if is_act {
                                        SEL_BG
                                    } else if hovered {
                                        BG_HOVER
                                    } else {
                                        BG_CARD
                                    };
                                    let p = ui.painter();
                                    p.rect_filled(rect, CornerRadius::same(6), fill);

                                    // Restrained 2px bottom Chromatic DNA hairline (zero color cast pollution!)
                                    let bar_h = 2.5;
                                    let seg_w = (rect.width() - 16.0) / 3.0;
                                    let bx = rect.left() + 8.0;
                                    let by = rect.bottom() - bar_h - 4.0;
                                    for si in 0..3 {
                                        let rgb = pr.swatch[si];
                                        let c = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                                        let sr = Rect::from_min_size(
                                            Pos2::new(bx + si as f32 * seg_w, by),
                                            Vec2::new(seg_w + 0.4, bar_h),
                                        );
                                        p.rect_filled(sr, 0.0, c);
                                    }
                                    if is_act {
                                        p.rect_stroke(
                                            rect,
                                            CornerRadius::same(6),
                                            Stroke::new(1.4_f32, ACCENT),
                                            egui::StrokeKind::Inside,
                                        );
                                    }

                                    // Neutral monochrome category micro-label
                                    p.text(
                                        Pos2::new(rect.left() + 9.0, rect.top() + 8.0),
                                        egui::Align2::LEFT_TOP,
                                        &pr.category,
                                        FontId::proportional(10.0),
                                        MUTED,
                                    );

                                    let mut del_clicked = false;
                                    if !pr.builtin && (hovered || is_act) {
                                        let del_r = Rect::from_min_size(
                                            Pos2::new(rect.right() - 21.0, rect.top() + 6.0),
                                            Vec2::splat(16.0),
                                        );
                                        let del_resp = ui.interact(
                                            del_r,
                                            ui.id().with("del_pr").with(pr.id),
                                            Sense::click(),
                                        );
                                        paint_icon(
                                            p,
                                            del_r.shrink(2.0),
                                            Icon::Trash,
                                            if del_resp.hovered() { ERR } else { MUTED },
                                        );
                                        if del_resp.clicked() {
                                            del_clicked = true;
                                            delete_req = Some(pr.id);
                                        }
                                    } else if is_act {
                                        let ck_r = Rect::from_min_size(
                                            Pos2::new(rect.right() - 19.0, rect.top() + 8.0),
                                            Vec2::splat(11.0),
                                        );
                                        paint_icon(p, ck_r, Icon::Check, ACCENT);
                                    }

                                    let title_font = if is_act {
                                        bold_font(FONT_SM)
                                    } else {
                                        FontId::proportional(FONT_SM)
                                    };
                                    let title_short = truncate_to_width(
                                        p,
                                        &pr.name,
                                        title_font.clone(),
                                        card_w - 22.0,
                                    );
                                    let sub_short = truncate_to_width(
                                        p,
                                        &pr.description,
                                        FontId::proportional(FONT_XS),
                                        card_w - 18.0,
                                    );
                                    p.text(
                                        Pos2::new(rect.left() + 9.0, rect.top() + 21.0),
                                        egui::Align2::LEFT_TOP,
                                        title_short,
                                        title_font,
                                        if is_act { Color32::WHITE } else { INK },
                                    );
                                    p.text(
                                        Pos2::new(rect.left() + 9.0, rect.top() + 39.0),
                                        egui::Align2::LEFT_TOP,
                                        sub_short,
                                        FontId::proportional(FONT_XS),
                                        MUTED,
                                    );

                                    if hovered && !del_clicked {
                                        let preview = blend_preset_recipe(
                                            &base_for_preview,
                                            &pr.recipe,
                                            app.preset_amount / 100.0,
                                            app.preset_keep_exposure,
                                            app.preset_keep_wb,
                                            &locks,
                                        );
                                        app.preset_hover = Some((
                                            format!("{} · {:.0}%", pr.name, app.preset_amount),
                                            preview,
                                        ));
                                    }
                                    if resp.clicked() && !del_clicked {
                                        apply_req = Some(pr.clone());
                                    }
                                }
                            });
                            ui.add_space(gap);
                        }
                    }

                    // 3. Single Canonical 3D LUT / HaldCLUT Dock (respects look lock!)
                    ui.add_space(8.0);
                    egui::Frame::NONE
                        .fill(BG_CARD)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(10, 9))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (ir, _) = ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                                paint_icon(ui.painter(), ir, Icon::Film, ACCENT);
                                ui.label(
                                    egui::RichText::new(format!("3D LUT / HaldCLUT ({})", app.luts.len()))
                                        .font(bold_font(FONT_SM))
                                        .color(INK),
                                );
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if icon_button(
                                        ui,
                                        if look_locked { Icon::Lock } else { Icon::Unlock },
                                        if look_locked { "已锁定 3D LUT" } else { "锁定 3D LUT" },
                                        look_locked,
                                        app.active_id.is_some(),
                                    )
                                    .clicked()
                                    {
                                        if let Some(pid) = app.active_id {
                                            if let Ok(u) = app.catalog.toggle_lock(pid, "look") {
                                                app.refresh_active_metadata(u);
                                                app.refresh_catalog();
                                            }
                                        }
                                    }
                                });
                            });
                            if !look_locked {
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    if ghost_button(ui, None, "+ 导入 LUT", false)
                                        .on_hover_text("支持 Adobe .cube 与 RawTherapee HaldCLUT (.png/.tif)")
                                        .clicked()
                                    {
                                        if let Some(files) = rfd::FileDialog::new()
                                            .add_filter("3D LUT / HaldCLUT", &["cube", "png", "tif", "tiff"])
                                            .pick_files()
                                        {
                                            let mut last_entry = None;
                                            let mut ok = 0usize;
                                            for f in files {
                                                if let Ok(entry) = app.catalog.import_lut(&f) {
                                                    ok += 1;
                                                    last_entry = Some(entry);
                                                }
                                            }
                                            app.luts = app.catalog.list_luts();
                                            if let Some(entry) = last_entry {
                                                app.draft.look = Some(crate::recipe::LookLut {
                                                    enabled: true,
                                                    hash: entry.hash,
                                                    name: entry.name,
                                                    strength: 75.0,
                                                });
                                                app.sync_active_lut(frame);
                                                app.draft_dirty = true;
                                                app.hist_dirty = true;
                                                app.commit_draft_if_dirty_with_frame("应用 3D LUT", Some(frame));
                                                app.notify(ctx, format!("已导入 {ok} 个 3D LUT"));
                                            } else {
                                                app.notify(ctx, "所选文件不是有效的 .cube 或 HaldCLUT 查找表");
                                            }
                                        }
                                    }
                                    if ghost_button(ui, None, "导入目录", false)
                                        .on_hover_text("批量扫描文件夹下全部 .cube / HaldCLUT")
                                        .clicked()
                                    {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            let (ok, fail) = app.catalog.import_lut_folder(&dir);
                                            app.luts = app.catalog.list_luts();
                                            app.notify(ctx, format!("已导入 {ok} 个 LUT（跳过 {fail} 个）"));
                                        }
                                    }
                                });
                            }
                            if !app.luts.is_empty() {
                                ui.add_space(6.0);
                                let active_hash = app
                                    .draft
                                    .look
                                    .as_ref()
                                    .filter(|l| l.enabled)
                                    .map(|l| l.hash.clone())
                                    .unwrap_or_default();
                                let mut lut_changed = false;
                                ui.add_enabled_ui(!look_locked, |ui| {
                                    egui::ComboBox::from_id_salt("preset_tab_lut_select")
                                        .width(ui.available_width())
                                        .selected_text(
                                            app.draft
                                                .look
                                                .as_ref()
                                                .filter(|l| l.enabled)
                                                .map(|l| l.name.as_str())
                                                .unwrap_or("不使用外部 3D LUT"),
                                        )
                                        .show_ui(ui, |ui| {
                                            if ui
                                                .selectable_label(active_hash.is_empty(), "不使用外部 3D LUT")
                                                .clicked()
                                            {
                                                app.draft.look = None;
                                                lut_changed = true;
                                            }
                                            for l in app.luts.clone() {
                                                if ui
                                                    .selectable_label(active_hash == l.hash, &l.name)
                                                    .clicked()
                                                {
                                                    app.draft.look = Some(crate::recipe::LookLut {
                                                        enabled: true,
                                                        hash: l.hash,
                                                        name: l.name,
                                                        strength: 75.0,
                                                    });
                                                    lut_changed = true;
                                                }
                                            }
                                        });
                                });
                                let mut lch = false;
                                let mut lcm = false;
                                if let Some(look) = &mut app.draft.look {
                                    if look.enabled {
                                        ui.add_space(4.0);
                                        pro_slider_styled(
                                            ui,
                                            "LUT 强度",
                                            &mut look.strength,
                                            0.0..=100.0,
                                            75.0,
                                            0,
                                            look_locked,
                                            None,
                                            SliderStyle { unit: "%", signed: false, perceptual_kelvin: false },
                                            &mut lch,
                                            &mut lcm,
                                        );
                                    }
                                }
                                if lut_changed || lch {
                                    app.sync_active_lut(frame);
                                    app.draft_dirty = true;
                                    app.hist_dirty = true;
                                }
                                if lut_changed || lcm {
                                    app.commit_draft_if_dirty_with_frame("调整 3D LUT", Some(frame));
                                    app.update_histogram(ctx, frame, true);
                                }
                            }
                        });
                });
        });

    if let Some(id) = delete_req {
        let _ = app.catalog.delete_preset(id);
        if app.active_preset_id == Some(id) {
            app.active_preset_id = None;
        }
        app.presets = app.catalog.list_presets();
    }
    if let Some(pr) = apply_req {
        if app.preset_manual_tweak
            || app.preset_base_recipe.as_ref().is_none_or(|(pid, _)| *pid != cur_pid)
        {
            app.preset_base_recipe = Some((cur_pid, app.draft.clone()));
            app.preset_manual_tweak = false;
        }
        let base = app
            .preset_base_recipe
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| app.draft.clone());
        app.active_preset_id = Some(pr.id);
        app.last_ai_baseline = None;
        app.draft = blend_preset_recipe(
            &base,
            &pr.recipe,
            app.preset_amount / 100.0,
            app.preset_keep_exposure,
            app.preset_keep_wb,
            &locks,
        );
        app.draft_dirty = true;
        app.hist_dirty = true;
        app.commit_draft_if_dirty_with_frame(
            &format!("预设 · {} ({:.0}%)", pr.name, app.preset_amount),
            Some(frame),
        );
        app.update_histogram(ctx, frame, true);
    }
}

/// True Human-AI Co-Pilot Panel:
/// - Clean Scope + Unified Reference Photo Card + Taste Memory Pill
/// - Hover-Previewable 3-Style Candidate Cards (zero undo spam!)
/// - Collapsed Live Reasoning Bar + Structured Parameter Diff Cards
/// - Instant Stop feedback + Steer Echo + Contextual Empty-State Suggestions Only
// Measure each chip before wrapping. Framed labels otherwise wrap Chinese one glyph per line.
fn diff_chips(ui: &mut egui::Ui, diff: &[(String, String)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::splat(4.0);
        let width = ui.max_rect().width().max(48.0);
        for (name, value) in diff {
            let label = format!("{name} {value}");
            let font = FontId::proportional(FONT_XS);
            let short = truncate_to_width(ui.painter(), &label, font.clone(), width - 14.0);
            let text = ui.painter().layout_no_wrap(short, font, INK_SUB);
            let (r, response) = ui.allocate_exact_size(text.size() + Vec2::new(12.0, 6.0), Sense::hover());
            ui.painter().rect_filled(r, 4.0, BG_CARD);
            ui.painter().galley(r.min + Vec2::new(6.0, 3.0), text, INK_SUB);
            response.on_hover_text(label);
        }
    });
}

fn assistant_text(ui: &mut egui::Ui, text: &str) {
    ui.scope(|ui| {
        ui.spacing_mut().item_spacing.y = 3.0;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                ui.add_space(4.0);
                continue;
            }
            let title = trimmed.starts_with('#');
            let mut body = trimmed.trim_start_matches('#').trim().replace("**", "");
            if body.starts_with('|') {
                if body.chars().all(|c| "|-: ".contains(c)) { continue; }
                body = body.trim_matches('|').split('|').map(str::trim).collect::<Vec<_>>().join("   ·   ");
            }
            let mut rich = egui::RichText::new(body).size(FONT_SM).color(INK_SUB);
            if title { rich = rich.font(bold_font(FONT_SM)).color(INK); }
            ui.add(egui::Label::new(rich).wrap());
        }
    });
}

fn show_chat_panel(
    app: &mut PortraitApp,
    ctx: &egui::Context,
    frame: &eframe::Frame,
    ui: &mut egui::Ui,
) {
    app.sync_session(ctx);
    let running = app.ai_rx.is_some();
    let full = ui.available_rect_before_wrap();
    let panel_w = full.width();
    let pad_x = 12.0f32;
    let inner_w = (panel_w - pad_x * 2.0).max(200.0);

    // Compact adaptive layout — composer never permanently eats 224px once chatting starts!
    let show_chips = !running && app.session.entries.is_empty();
    let desired_footer: f32 = if running {
        98.0
    } else if show_chips {
        176.0
    } else {
        118.0
    };
    let footer_h = desired_footer.min((full.height() * 0.45).max(98.0));

    let footer_rect = Rect::from_min_size(
        Pos2::new(full.left(), full.bottom() - footer_h),
        Vec2::new(panel_w, footer_h),
    );
    let top_and_body = Rect::from_min_max(full.min, Pos2::new(full.right(), footer_rect.top()));

    // 1. Scrollable Top Context + Visual Candidates + Structured Timeline
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(top_and_body), |ui| {
        // Fixed minimal Scope Bar at top
        egui::Frame::NONE
            .fill(BG_PANEL)
            .inner_margin(Margin::symmetric(12, 8))
            .show(ui, |ui| {
                app.session_bar(ui, ctx);
                        app.ai_controls(ui,ctx,frame,running);
                ui.horizontal(|ui| {
                    if !running {
                        if let Some(pick) = segmented_control(
                            ui,
                                &[(None,"当前照片"),(Some(Icon::Folder),"多张")],
                            usize::from(app.workspace_mode),
                        ) {
                            app.workspace_mode = pick == 1;
                            app.sync_session(ctx);
                        }
                    } else {
                        ui.label(
                            egui::RichText::new(if app.workspace_mode {
                                    "多张照片"
                            } else {
                                "当前照片"
                            })
                            .font(bold_font(FONT_SM))
                            .color(ACCENT),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if !running
                            && icon_button(
                                ui,
                                Icon::ImagePlus,
                                "附加风格参考图",
                                app.reference_path.is_some(),
                                true,
                            )
                            .clicked()
                        {
                            if let Some(p) = rfd::FileDialog::new()
                                .add_filter(
                                    "参考图",
                                    &["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"],
                                )
                                .pick_file()
                            {
                                app.set_reference_photo(ctx, p);
                            }
                        }
                        if app.taste_profile.samples > 0 && panel_w > 370.0 {
                            ui.label(
                                egui::RichText::new(format!("记忆 {}", app.taste_profile.samples))
                                    .font(FontId::monospace(FONT_XS))
                                    .color(OK),
                            )
                            .on_hover_text(format!(
                                "已学习您的个人审美偏好（{} 次微调：曝光 {:+.2}EV / 反差 {:+.0} / 色温 {:+.0}K）",
                                app.taste_profile.samples,
                                app.taste_profile.exposure_bias,
                                app.taste_profile.contrast_bias,
                                app.taste_profile.warmth_bias_k
                            ));
                        }
                    });
                });
            });

        let sep = ui.available_rect_before_wrap();
        ui.painter().line_segment(
            [sep.left_top(), Pos2::new(sep.right(), sep.top())],
            Stroke::new(1.0_f32, LINE_SUBTLE),
        );

        let mut jump_photo: Option<i64> = None;
        let mut apply_cand: Option<(String, Recipe)> = None;

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .id_salt(("chat_timeline", app.session.id.clone()))
            .stick_to_bottom(true)
            .show(ui, |ui| {
                egui::Frame::NONE
                    .inner_margin(Margin::symmetric(12, 10))
                    .show(ui, |ui| {
                        ui.set_width(inner_w.min(ui.available_width()));

                        // Unified Reference Photo Card (split view + quick match + extract preset)
                        if let Some(ref_path) = app.reference_path.clone() {
                            let ref_name = ref_path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("参考图");
                            let short_name = truncate_to_width(
                                ui.painter(),
                                ref_name,
                                FontId::proportional(FONT_SM),
                                inner_w - 135.0,
                            );
                            egui::Frame::NONE
                                .fill(BG_CARD)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        if let Some(tex) = app.reference_thumb.clone() {
                                            let (tr, _) = ui.allocate_exact_size(
                                                Vec2::new(38.0, 28.0),
                                                Sense::hover(),
                                            );
                                            draw_contained_thumb(ui, tr, &tex, 3);
                                        }
                                        ui.vertical(|ui| {
                                            ui.label(
                                                egui::RichText::new(short_name)
                                                    .font(bold_font(FONT_SM))
                                                    .color(INK),
                                            );
                                            ui.label(
                                                egui::RichText::new("已作为美学参考图")
                                                    .size(FONT_XS)
                                                    .color(MUTED),
                                            );
                                        });
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if !running
                                                    && icon_button(
                                                        ui,
                                                        Icon::Close,
                                                        "移除参考图",
                                                        false,
                                                        true,
                                                    )
                                                    .clicked()
                                                {
                                                    app.reference_path = None;
                                                    app.reference_thumb = None;
                                                    app.ref_split_view = false;
                                                }
                                            },
                                        );
                                    });
                                    if !running {
                                        ui.add_space(6.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 5.0;
                                            if ghost_button(ui, None, "快速色彩匹配", false)
                                                .clicked()
                                            {
                                                app.apply_math_reference_match(ctx, frame);
                                            }
                                            if ghost_button(ui, None, "同屏对照", app.ref_split_view)
                                                .clicked()
                                            {
                                                app.ref_split_view = !app.ref_split_view;
                                            }
                                            if ghost_button(ui, None, "存为预设", false).clicked() {
                                                app.extract_preset_from_sample(ctx, frame, &ref_path);
                                            }
                                        });
                                    }
                                });
                            ui.add_space(8.0);
                        }

                        // Clean ROI indicator (always clearable even after archived!)
                        if app.ai_roi.is_some() {
                            egui::Frame::NONE
                                .fill(BG_CARD)
                                .stroke(Stroke::new(
                                    1.0_f32,
                                    Color32::from_rgba_unmultiplied(
                                        91,
                                        156,
                                        240,
                                        if app.ai_roi_archived { 65 } else { 120 },
                                    ),
                                ))
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(9, 5))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let (ir, _) = ui.allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                                        paint_icon(
                                            ui.painter(),
                                            ir,
                                            Icon::Roi,
                                            if app.ai_roi_archived { MUTED } else { ACCENT },
                                        );
                                        ui.label(
                                            egui::RichText::new(if app.ai_roi_archived {
                                                "上次画布局部聚焦区（已归档）"
                                            } else {
                                                "已锁定画布局部聚焦区"
                                            })
                                            .size(FONT_SM)
                                            .color(if app.ai_roi_archived { MUTED } else { INK }),
                                        );
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ghost_button(ui, None, "清除", false).clicked() {
                                                app.ai_roi = None;
                                                app.ai_roi_archived = false;
                                            }
                                        });
                                    });
                                });
                            ui.add_space(8.0);
                        }

                        // Workspace Batch Progress Bar
                        if let Some((done, total, ref cur_name)) = app.ai_progress {
                            egui::Frame::NONE
                                .fill(BG_CARD)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(format!("批量进度 {done} / {total}"))
                                                .font(bold_font(FONT_XS))
                                                .color(INK),
                                        );
                                        if !cur_name.is_empty() {
                                            let sn = truncate_to_width(
                                                ui.painter(),
                                                cur_name,
                                                FontId::proportional(FONT_XS),
                                                inner_w - 110.0,
                                            );
                                            ui.label(egui::RichText::new(sn).size(FONT_XS).color(MUTED));
                                        }
                                    });
                                    ui.add_space(4.0);
                                    let frac = if total > 0 {
                                        (done as f32 / total as f32).clamp(0.0, 1.0)
                                    } else {
                                        0.0
                                    };
                                    let (bar_r, _) = ui.allocate_exact_size(
                                        Vec2::new(ui.available_width(), 4.0),
                                        Sense::hover(),
                                    );
                                    ui.painter().rect_filled(bar_r, 2.0, BG_INPUT);
                                    if frac > 0.01 {
                                        ui.painter().rect_filled(
                                            Rect::from_min_size(
                                                bar_r.min,
                                                Vec2::new(bar_r.width() * frac, bar_r.height()),
                                            ),
                                            2.0,
                                            ACCENT,
                                        );
                                    }
                                });
                            ui.add_space(8.0);
                        }

                        // Empty Welcome State
                        if app.session.entries.is_empty() && app.streaming_buf.is_empty() && !running {
                            ui.add_space(6.0);
                            ui.label(
                                egui::RichText::new("AI 修图助手")
                                    .font(bold_font(FONT_MD))
                                    .color(INK),
                            );
                            ui.add_space(5.0);
                            ui.label(
                                egui::RichText::new(
                                    "直接描述画面氛围、圈选局部区域，或附加参考图对齐影调。切到「多张」可指定处理范围。",
                                )
                                .size(FONT_SM)
                                .color(MUTED),
                            );
                            if !app.provider_cfg.enabled {
                                ui.add_space(12.0);
                                if primary_button(ui, Some(Icon::Settings), "配置 AI 模型", true)
                                    .clicked()
                                {
                                    app.open_settings();
                                }
                            }
                        }

                        // Chat & Structured Diff Commit Cards
                        for entry in &app.session.entries {
                            match entry.kind.as_str() {
                                "user" => {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Min),
                                        |ui| {
                                            egui::Frame::NONE
                                                .fill(BG_CARD)
                                                .corner_radius(CornerRadius {
                                                    nw: 8,
                                                    ne: 8,
                                                    sw: 8,
                                                    se: 2,
                                                })
                                                .inner_margin(Margin::symmetric(10, 7))
                                                .show(ui, |ui| {
                                                    ui.set_max_width(inner_w * 0.86);
                                                    ui.label(
                                                        egui::RichText::new(&entry.text)
                                                            .size(FONT_SM)
                                                            .color(INK),
                                                    );
                                                });
                                        },
                                    );
                                }
                                "steer" => {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Min),
                                        |ui| {
                                            egui::Frame::NONE
                                                .fill(BG_CARD)
                                                .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(91, 156, 240, 120)))
                                                .corner_radius(CornerRadius::same(6))
                                                .inner_margin(Margin::symmetric(9, 5))
                                                .show(ui, |ui| {
                                                    ui.label(
                                                        egui::RichText::new(format!("补充要求 · {}", entry.text))
                                                            .size(FONT_XS)
                                                            .color(ACCENT),
                                                    );
                                                });
                                        },
                                    );
                                }
                                "commit" => {
                                    // Structured Darkroom Result Card (Photo + Diff chips + Compare action!)
                                    egui::Frame::NONE
                                        .fill(BG_HEADER)
                                        .stroke(Stroke::new(1.0_f32, LINE_SUBTLE))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::same(9))
                                        .show(ui, |ui| {
                                            ui.set_width((ui.available_width() - 2.0).min(inner_w - 22.0));
                                            ui.horizontal(|ui| {
                                                let (ir, _) = ui.allocate_exact_size(
                                                    Vec2::splat(13.0),
                                                    Sense::hover(),
                                                );
                                                paint_icon(ui.painter(), ir, Icon::Check, OK);
                                                let pn = truncate_to_width(
                                                    ui.painter(),
                                                    &entry.text,
                                                    bold_font(FONT_XS),
                                                    inner_w - 110.0,
                                                );
                                                let lbl = ui.add(
                                                    egui::Label::new(
                                                        egui::RichText::new(pn)
                                                            .font(bold_font(FONT_XS))
                                                            .color(INK),
                                                    )
                                                    .sense(Sense::click()),
                                                );
                                                if lbl.clicked() {
                                                    jump_photo = entry.photo_id;
                                                }
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        if ghost_button(
                                                            ui,
                                                            None,
                                                            "分屏对比",
                                                            app.compare_split,
                                                        )
                                                        .clicked()
                                                        {
                                                            if let Some(pid) = entry.photo_id {
                                                                if app.active_id != Some(pid) {
                                                                    jump_photo = Some(pid);
                                                                }
                                                            }
                                                            app.compare_split = !app.compare_split;
                                                        }
                                                    },
                                                );
                                            });
                                            if !entry.diff.is_empty() {
                                                ui.add_space(3.0);
                                                diff_chips(ui, &entry.diff);
                                            }
                                        });
                                }
                                "error" => {
                                    egui::Frame::NONE
                                        .fill(Color32::from_rgba_unmultiplied(180, 52, 52, 32))
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(10, 6))
                                        .show(ui, |ui| {
                                            ui.set_max_width(inner_w - 20.0);
                                            ui.label(
                                                egui::RichText::new(&entry.text)
                                                    .size(FONT_SM)
                                                    .color(ERR),
                                            );
                                        });
                                }
                                _ => assistant_text(ui, &entry.text),
                            }
                            ui.add_space(7.0);
                        }

                        // Collapsed Live Reasoning Steps (expandable on demand instead of log spam!)
                        if let Some(latest) = app.ai_step_log.last() {
                            ui.horizontal(|ui| {
                                let action = if app.ai_steps_expanded { "收起" } else { "展开" };
                                let label = format!("{action}步骤 ({})", app.ai_step_log.len());
                                if ghost_button(ui, None, &label, false).clicked() {
                                    app.ai_steps_expanded = !app.ai_steps_expanded;
                                }
                                if !app.ai_steps_expanded {
                                    let short = truncate_to_width(
                                        ui.painter(),
                                        latest,
                                        FontId::proportional(FONT_XS),
                                        ui.available_width(),
                                    );
                                    ui.label(egui::RichText::new(short).size(FONT_XS).color(MUTED))
                                        .on_hover_text(latest);
                                }
                            });
                            if app.ai_steps_expanded {
                                egui::Frame::NONE
                                    .fill(BG_INPUT)
                                    .corner_radius(CornerRadius::same(5))
                                    .inner_margin(Margin::same(7))
                                    .show(ui, |ui| {
                                        for s in &app.ai_step_log {
                                            ui.label(
                                                egui::RichText::new(format!("· {s}"))
                                                    .size(FONT_XS)
                                                    .color(MUTED),
                                            );
                                        }
                                    });
                            }
                            ui.add_space(6.0);
                        }

                        if !app.streaming_buf.is_empty() {
                            ui.label(
                                egui::RichText::new(&app.streaming_buf)
                                    .size(FONT_SM)
                                    .color(INK),
                            );
                        }
                        // Keep style samples at the visible end of a bottom-aligned conversation.
                        if !app.ai_candidates.is_empty() && app.candidate_photo == app.active_id && running {
                            ui.label(egui::RichText::new("AI 正在比较风格，无需选择。完成后可试用其他方案。")
                                .size(FONT_XS).color(MUTED));
                        } else if !app.ai_candidates.is_empty() && app.candidate_photo == app.active_id {
                            egui::Frame::NONE
                                .fill(BG_CARD)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(8))
                                .show(ui, |ui| {
                                    let applied = app.active_photo.as_ref().and_then(|photo| {
                                        app.ai_candidates.iter().position(|(_,r)| *r == photo.recipe)
                                    });
                                    let status = if app.draft_dirty { "手动调整中" } else if applied.is_some() { "已匹配保存版本" } else { "当前为自定义" };
                                    ui.label(egui::RichText::new(format!("候选风格 · {status}")).font(bold_font(FONT_SM)));
                                    ui.small("悬停预览，点击应用到当前照片");
                                    ui.add_space(4.);
                                    let width = ((ui.available_width()-12.)/3.).floor();
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x=6.;
                                        for (idx,(name,candidate)) in app.ai_candidates.iter().enumerate() {
                                            let (rect,resp)=ui.allocate_exact_size(Vec2::new(width,104.),Sense::click());
                                            let selected=applied==Some(idx);
                                            let paint=ui.painter().clone();
                                            paint.rect_filled(rect,5.,if selected {SEL_BG} else {BG_INPUT});
                                            let preview=Rect::from_min_size(rect.min+Vec2::splat(3.),Vec2::new(width-6.,58.));
                                            if let Some(tex)=app.candidate_thumbs.get(idx) {
                                                draw_contained_thumb(ui,preview,tex,3);
                                            }
                                            let short=name.split_once(" · ").map_or(name.as_str(),|(_,n)|n);
                                            let text=truncate_to_width(&paint,short,FontId::proportional(FONT_SM),width-8.);
                                            paint.text(rect.center_top()+Vec2::new(0.,72.),egui::Align2::CENTER_CENTER,text,FontId::proportional(FONT_SM),INK);
                                            let state=if resp.hovered()&&!selected {"预览中"} else if selected {"已应用"} else {"试用"};
                                            paint.text(rect.center_top()+Vec2::new(0.,91.),egui::Align2::CENTER_CENTER,state,bold_font(FONT_XS),if selected {ACCENT} else {INK_SUB});
                                            if selected || resp.hovered() || resp.has_focus() {
                                                paint.rect_stroke(rect,5.,Stroke::new(1.5_f32,ACCENT),egui::StrokeKind::Inside);
                                            }
                                            let resp = resp.on_hover_text(name).on_hover_cursor(egui::CursorIcon::PointingHand);
                                            if resp.hovered() || resp.clicked() {
                                                let locks=app.active_photo.as_ref().map(|p|p.locks.as_slice()).unwrap_or_default();
                                                let base=applied.map(|i|&app.ai_candidates[i].1)
                                                    .or(app.guard.candidate_base.as_ref()).unwrap_or(&app.draft);
                                                let style=crate::recipe::rebase_candidate(base,candidate,&app.draft,locks);
                                                if resp.clicked() {
                                                    apply_cand = Some((name.clone(),style));
                                                } else {
                                                    app.preset_hover=Some((format!("AI 候选 · {name}"),style));
                                                }
                                            }
                                        }
                                    });
                                });
                            ui.add_space(8.0);
                        }

                    });
            });

        if let Some(pid) = jump_photo {
            app.open_photo(pid, frame, true);
        }
        if let Some((cname, crec)) = apply_cand {
            if app.active_photo.as_ref().is_none_or(|p|Some(p.id)!=app.candidate_photo || matches!(p.state.as_str(),"已确认"|"跳过")){app.notify(ctx,"目标已变化或受保护");return;}
            app.last_ai_baseline=None;
            app.draft = crec;
            app.draft_dirty = true;
            app.hist_dirty = true;
            app.commit_draft_if_dirty_with_frame(&format!("AI 候选 · {cname}"), Some(frame));
            if app.draft_dirty {
                app.notify(ctx, "应用失败，请检查当前照片的版本或保护状态");
            } else {
                // The applied recipe may include retained manual edits. Only
                // label an exact match to a proposal as that saved version.
                app.notify(ctx, format!("已应用 {cname}，可撤销"));
            }
            app.sync_active_lut(frame);
            app.reupload_inpainted_async(frame);
            app.update_histogram(ctx,frame,true);
        }
    });

    // 2. Bottom Composer Footer
    ui.painter().line_segment(
        [
            Pos2::new(footer_rect.left(), footer_rect.top()),
            Pos2::new(footer_rect.right(), footer_rect.top()),
        ],
        Stroke::new(1.0_f32, LINE_SUBTLE),
    );
    ui.allocate_new_ui(egui::UiBuilder::new().max_rect(footer_rect), |ui| {
        egui::Frame::NONE
            .inner_margin(Margin::symmetric(12, 9))
            .show(ui, |ui| {
                ui.set_width(inner_w);
                if running {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(
                            egui::RichText::new(if app.ai_stopping {
                                "正在中止当前任务…"
                            } else {
                                "AI 正在处理请求…"
                            })
                            .size(FONT_SM)
                            .color(if app.ai_stopping { WARN } else { ACCENT }),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ghost_button(
                                ui,
                                Some(Icon::Stop),
                                if app.ai_stopping { "中止中" } else { "停止" },
                                false,
                            )
                            .clicked()
                                && !app.ai_stopping
                            {
                                app.ai_stopping = true;
                                if let Some(flag) = &app.ai_stop {
                                    flag.store(true, Ordering::Relaxed);
                                }
                            }
                        });
                    });
                    ui.add_space(7.0);
                    egui::Frame::NONE
                        .fill(BG_INPUT)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.set_width(inner_w - 16.0);
                            ui.horizontal(|ui| {
                                ui.add_enabled_ui(!app.ai_stopping, |ui| {
                                    let resp = ui.add(
                                        egui::TextEdit::singleline(&mut app.steer_input)
                                            .frame(false)
                                            .desired_width((inner_w - 78.0).max(100.0))
                                            .hint_text(if app.ai_stopping {
                                                "正在中止任务…"
                                            } else {
                                                "随时补充要求（Enter 发送）…"
                                            }),
                                    );
                                    let send = ghost_button(ui, None, "补充", false).clicked()
                                        || (resp.lost_focus()
                                            && ui.input(|i| i.key_pressed(egui::Key::Enter)));
                                    if send && !app.steer_input.trim().is_empty() {
                                        let text = app.steer_input.trim().to_string();
                                        if let Some(q) = &app.ai_steer {
                                            q.lock()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .push(text.clone());
                                        }
                                        // Immediate UI echo so photographer knows steer was accepted!
                                        app.session.entries.push(ChatEntry {
                                            kind: "steer".into(),
                                            text,
                                            diff: Vec::new(),
                                            photo_id: None,
                                        });
                                        app.steer_input.clear();
                                    }
                                });
                            });
                        });
                } else {
                    // Contextual Suggestion Chips ONLY on empty chat!
                    if show_chips {
                        let chips = [
                            ("试三种色调，选最合适的", false),
                            ("让风景更通透、更有层次", false),
                            ("提亮人像，保留肌肤纹理", false),
                            ("批量精修选中的照片", true),
                        ];
                        let chip_w = (inner_w - 6.0) * 0.5;
                        for pair in chips.chunks(2) {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 6.0;
                                for (label, is_ws) in pair {
                                    let (cr, cresp) = ui.allocate_exact_size(
                                        Vec2::new(chip_w, 24.0),
                                        Sense::click(),
                                    );
                                    let bg = if cresp.hovered() { BG_HOVER } else { BG_CARD };
                                    ui.painter().rect_filled(cr, CornerRadius::same(5), bg);
                                    ui.painter().text(
                                        cr.center(),
                                        egui::Align2::CENTER_CENTER,
                                        *label,
                                        FontId::proportional(FONT_XS),
                                        if cresp.hovered() { INK } else { INK_SUB },
                                    );
                                    if cresp.clicked() {
                                        app.workspace_mode = *is_ws;
                                        app.sync_session(ctx);
                                        app.chat_input = (*label).into();
                                    }
                                }
                            });
                            ui.add_space(4.0);
                        }
                        ui.add_space(3.0);
                    }

                    egui::Frame::NONE
                        .fill(BG_INPUT)
                        .corner_radius(CornerRadius::same(6))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            let box_inner_w = (inner_w - 16.0).max(120.0);
                            ui.set_width(box_inner_w);
                            let chat_id = ui.id().with("chat_composer_input");
                            let enter_send = ui.memory(|m| m.has_focus(chat_id))
                                && ui.input_mut(|i| {
                                    i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                                });
                            ui.add(
                                egui::TextEdit::multiline(&mut app.chat_input)
                                    .id(chat_id)
                                    .frame(false)
                                    .desired_width(box_inner_w)
                                    .desired_rows(2)
                                    .hint_text("描述修图目标（Enter 发送，Shift+Enter 换行）"),
                            );
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                let model_lbl = if app.provider_cfg.enabled {
                                    truncate_to_width(
                                        ui.painter(),
                                        &app.provider_cfg.model,
                                        FontId::proportional(FONT_XS),
                                        (box_inner_w - 150.0).max(55.0),
                                    )
                                } else {
                                    "配置 AI 模型".into()
                                };
                                if ghost_button(ui, None, &model_lbl, false)
                                    .on_hover_text("打开 AI 模型与偏好设置")
                                    .clicked()
                                {
                                    app.open_settings();
                                }
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let count = app.ai_targets().len();
                                        let can_send =
                                            !app.chat_input.trim().is_empty() && count > 0;
                                        use crate::harness::pi::Mode;
                                        let mut policy = app.guard.policy;
                                        policy.restrict(&app.chat_input);
                                        let text = match policy.mode {
                                            Mode::Advice => format!("点评 {count} 张"),
                                            Mode::Preview => "生成预览".to_owned(),
                                            Mode::Apply => format!("应用到 {count} 张"),
                                        };
                                        if primary_button(ui, Some(Icon::Send), &text, can_send)
                                            .clicked()
                                            || (can_send && enter_send)
                                        {
                                            app.request_ai_run(ctx);
                                        }
                                    },
                                );
                            });
                        });
                }
            });
    });
}
