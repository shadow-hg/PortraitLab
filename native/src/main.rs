#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(test)]
mod evidence;
mod catalog;
mod gpu;
mod harness;
mod image_io;
mod llm;
mod models;
mod recipe;
mod security;
mod stack;
mod ui;
mod vision;

use crate::gpu::GpuPhotoResources;
use crate::ui::icons;
use std::sync::Arc;

fn load_cjk_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    let regular_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyh.ttf",
        r"C:\Windows\Fonts\Deng.ttf",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ];
    let mut loaded_cjk = false;
    for path in regular_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "cjk_ui".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk_ui".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("cjk_ui".to_owned());
            loaded_cjk = true;
            break;
        }
    }
    // Load bold CJK face as named family with guaranteed fallback to regular CJK & default proportional
    let bold_candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyhbd.ttf",
        r"C:\Windows\Fonts\Dengb.ttf",
    ];
    let prop_fallback = fonts
        .families
        .get(&egui::FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    let bold_family = fonts
        .families
        .entry(egui::FontFamily::Name("bold".into()))
        .or_default();
    for path in bold_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "cjk_bold".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            bold_family.push("cjk_bold".to_owned());
            break;
        }
    }
    if loaded_cjk {
        bold_family.push("cjk_ui".to_owned());
    }
    for f in prop_fallback {
        if !bold_family.contains(&f) {
            bold_family.push(f);
        }
    }
    if !loaded_cjk {
        if let Ok(bytes) = std::fs::read(r"C:\Windows\Fonts\segoeui.ttf") {
            fonts.font_data.insert(
                "latin_ui".to_owned(),
                Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "latin_ui".to_owned());
        }
    }
    ctx.set_fonts(fonts);
}

fn apply_darkroom_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(9.0, 5.0);
    style.spacing.combo_height = 240.0;
    style.interaction.resize_grab_radius_side = 7.0;
    style.spacing.scroll.bar_width = 5.0;
    style.spacing.scroll.floating = true;

    let mut v = egui::Visuals::dark();
    v.window_fill = icons::BG_PANEL;
    v.window_stroke = egui::Stroke::new(1.0_f32, icons::LINE);
    v.window_corner_radius = egui::CornerRadius::same(10);
    v.window_shadow = egui::epaint::Shadow {
        offset: [0, 14],
        blur: 36,
        spread: 0,
        color: egui::Color32::from_rgba_unmultiplied(0, 0, 0, 170),
    };
    v.panel_fill = icons::BG_PANEL;
    v.faint_bg_color = icons::BG_SIDEBAR;
    v.extreme_bg_color = icons::BG_INPUT;
    v.override_text_color = Some(icons::INK);
    v.selection.bg_fill = icons::ACCENT_BG;
    v.selection.stroke = egui::Stroke::new(1.0_f32, icons::ACCENT);

    // Elevation-based neutral surfaces (zero wireframe clutter on resting controls)
    v.widgets.noninteractive.bg_fill = icons::BG_PANEL;
    v.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0_f32, icons::LINE_SUBTLE);
    v.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0_f32, icons::INK_SUB);
    v.widgets.noninteractive.corner_radius = egui::CornerRadius::same(6);

    v.widgets.inactive.bg_fill = icons::BG_CARD;
    v.widgets.inactive.bg_stroke = egui::Stroke::NONE;
    v.widgets.inactive.fg_stroke = egui::Stroke::new(1.0_f32, icons::INK);
    v.widgets.inactive.corner_radius = egui::CornerRadius::same(6);

    v.widgets.hovered.bg_fill = icons::BG_HOVER;
    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(76, 76, 76));
    v.widgets.hovered.fg_stroke = egui::Stroke::new(1.0_f32, egui::Color32::WHITE);
    v.widgets.hovered.corner_radius = egui::CornerRadius::same(6);

    v.widgets.active.bg_fill = icons::SEL_BG;
    v.widgets.active.bg_stroke = egui::Stroke::new(1.0_f32, icons::ACCENT);
    v.widgets.active.fg_stroke = egui::Stroke::new(1.0_f32, icons::SEL_TEXT);
    v.widgets.active.corner_radius = egui::CornerRadius::same(6);

    v.widgets.open.bg_fill = icons::BG_CARD;
    v.widgets.open.bg_stroke = egui::Stroke::new(1.0_f32, icons::ACCENT);
    v.widgets.open.fg_stroke = egui::Stroke::new(1.0_f32, icons::INK);
    v.widgets.open.corner_radius = egui::CornerRadius::same(6);

    style.visuals = v;
    ctx.set_style(style);
}

fn show_fatal_error(msg: &str) {
    rfd::MessageDialog::new()
        .set_level(rfd::MessageLevel::Error)
        .set_title("PortraitLab 启动失败")
        .set_description(msg)
        .show();
}

fn main() -> eframe::Result<()> {
    const GRAPHICS_ERROR: &str = "无法打开修图界面。请更新显卡驱动后重试。";
    // Prefer DirectX 12 on Windows with safe Vulkan fallback instead of hard-crashing.
    let wgpu_options = egui_wgpu::WgpuConfiguration {
        wgpu_setup: egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
            instance_descriptor: wgpu::InstanceDescriptor {
                backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
                ..Default::default()
            },
            power_preference: wgpu::PowerPreference::HighPerformance,
            device_descriptor: Arc::new(gpu::photo_device),
            ..Default::default()
        }),
        ..Default::default()
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("PortraitLab")
            .with_icon(Arc::new(icons::build_app_icon()))
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([980.0, 640.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };

    let res = eframe::run_native(
        "PortraitLab",
        options,
        Box::new(|cc| {
            // Request native Windows 11 dark titlebar to match the darkroom workspace
            cc.egui_ctx
                .send_viewport_cmd(egui::ViewportCommand::SetTheme(egui::SystemTheme::Dark));
            load_cjk_fonts(&cc.egui_ctx);
            apply_darkroom_theme(&cc.egui_ctx);
            let Some(rs) = cc.wgpu_render_state.as_ref() else {
                return Err(GRAPHICS_ERROR.into());
            };
            let dev = Arc::new(rs.device.clone());
            let q = Arc::new(rs.queue.clone());
            let viewport_is_srgb = rs.target_format.is_srgb();
            let gpu_res = GpuPhotoResources::new(dev.clone(), q.clone(), rs.target_format);
            rs.renderer.write().callback_resources.insert(gpu_res);
            match ui::PortraitApp::try_new(cc, (dev, q), viewport_is_srgb) {
                Ok(app) => Ok(Box::new(app)),
                Err(e) => Err(format!("无法打开本地图库。{e}").into()),
            }
        }),
    );
    vision::shutdown_models();
    if let Err(ref e) = res {
        match e {
            eframe::Error::Wgpu(_) => show_fatal_error(GRAPHICS_ERROR),
            eframe::Error::AppCreation(cause) => show_fatal_error(&cause.to_string()),
            _ => show_fatal_error(&format!("无法打开应用窗口。{e}")),
        }
    }
    res
}
