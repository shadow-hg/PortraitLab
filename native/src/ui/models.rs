use super::*;
use crate::models::{Download, Event, BUNDLES};
pub(super) fn scan_background(root: PathBuf) -> mpsc::Receiver<OnnxPackStatus> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(OnnxPackStatus::scan(&root));
    });
    rx
}

fn source_links(ui: &mut egui::Ui, asset: &crate::models::Asset) {
    ui.horizontal_wrapped(|ui| {
        ui.monospace(asset.name);
        if ui.small_button("复制文件名").clicked() {
            ui.ctx().copy_text(asset.name.into());
        }
        // GitHub's API link requires an octet-stream header and is for automatic downloads only.
        for (i, url) in asset
            .sources()
            .into_iter()
            .filter(|url| !url.starts_with("https://api.github.com/"))
            .enumerate()
        {
            let host = url.split('/').nth(2).unwrap_or("来源");
            ui.hyperlink_to(
                if i == 0 {
                    "主源".into()
                } else {
                    format!("备用 {i}")
                },
                url,
            )
            .on_hover_text(host);
        }
        if ui.small_button("复制 SHA-256").clicked() {
            ui.ctx().copy_text(asset.expected_sha().into());
        }
    });
}
impl PortraitApp {
    fn scan_models(&mut self, announce: bool) {
        crate::vision::release_models();
        self.model_scan_notice = announce;
        self.model_scan = Some(scan_background(self.catalog.root_dir.clone()));
    }

    pub(super) fn poll_download(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if let Some(rx) = &self.model_scan {
            match rx.try_recv() {
                Ok(status) => {
                    self.model_scan = None;
                    let n = (0..BUNDLES.len()).filter(|&i| status.installed(i)).count();
                    self.onnx_status = status;
                    let dir = &self.onnx_status.models_dir;
                    if !self.onnx_status.runtime_dll_found
                        && !dir.join("onnxruntime.dll").exists()
                        && n > 0
                        && self.model_task.is_none()
                        && !self.download_message.1
                    {
                        self.download_message = ("发现本地模型，正在自动配置运行库…".into(), false);
                        self.model_task = Some(Download::launch(dir.clone(), vec![]));
                    } else {
                        if self.model_scan_notice {
                            self.download_message =
                                (format!("扫描完成 · 识别 {n} 个模型包"), false);
                        }
                        if self.view == ViewMode::Develop
                            && self.active_decoded.is_some()
                            && (self.develop.requested_maps != 0
                                || self.preview_models().map_bits() != 0
                                || !self.draft.inpaint_strokes.is_empty())
                        {
                            self.reupload_inpainted_async(frame);
                        }
                    }
                }
                Err(mpsc::TryRecvError::Empty) => return,
                Err(_) => {
                    self.model_scan = None;
                    self.download_message = ("扫描失败，请重新扫描".into(), true);
                }
            }
        }
        let Some(task) = &mut self.model_task else {
            return;
        };
        let result = loop {
            match task.rx.try_recv() {
                Ok(Event::Progress(name, p)) => {
                    if p >= task.progress {
                        task.label = name;
                        task.progress = p;
                    }
                }
                Ok(Event::Done(r)) => break r,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => break Err("下载中断，请重试".to_owned()),
            }
        };
        self.model_task = None;
        self.scan_models(false);
        self.download_message = match result {
            Ok(()) => ("安装完成，使用对应功能时自动加载。".into(), false),
            Err(e) => (e, true),
        };
        self.notify(ctx, self.download_message.0.clone());
    }

    pub(super) fn local_models_panel(&mut self, ui: &mut egui::Ui) {
        let dir = self.onnx_status.models_dir.clone();
        let ready = self.onnx_status.runtime_dll_found;
        let busy = self.model_task.is_some() || self.model_scan.is_some();
        let active = crate::vision::resident_models();
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_secs(1));
        ui.horizontal_wrapped(|ui| {
            ui.label(
                egui::RichText::new("本地视觉模型")
                    .font(bold_font(FONT_MD))
                    .color(INK),
            );
            if ghost_button(ui, None, "打开目录", false).clicked() {
                open_in_explorer(&dir);
            }
            if ui
                .add_enabled(!busy, egui::Button::new("本地扫描"))
                .on_hover_text("重新检查目录和模型，自动配置缺少的推理运行库")
                .clicked()
            {
                self.download_message = Default::default();
                self.scan_models(true);
            }
            if !busy
                && (0..BUNDLES.len()).any(|i| !self.onnx_status.installed(i) || !ready)
                && primary_button(ui, None, "全部下载", true).clicked()
            {
                let indices = (0..BUNDLES.len())
                    .filter(|&i| !self.onnx_status.installed(i))
                    .collect();
                self.model_task = Some(Download::launch(dir.clone(), indices));
                self.download_message = Default::default();
            }
        });
        ui.add_space(4.);
        if self.model_scan.is_some() {
            ui.small("正在扫描本地目录…");
        } else if ready {
            let installed = (0..BUNDLES.len()).filter(|&i| self.onnx_status.installed(i)).count();
            ui.small(format!("已安装 {installed} / {} 个模型包", BUNDLES.len()));
        } else {
            ui.small("首次下载会自动安装运行所需的组件（12.7 MB）。");
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("空闲卸载");
            let mut seconds = crate::vision::idle_seconds();
            let old = seconds;
            let text = |s| match s {
                0 => "用完即卸载".to_owned(),
                30 => "30 秒".into(),
                _ => format!("{} 分钟", s / 60),
            };
            egui::ComboBox::from_id_salt("model_idle")
                .width(118.)
                .selected_text(text(seconds))
                .show_ui(ui, |ui| {
                    for s in [0, 30, 60, 180, 300, 600] {
                        ui.selectable_value(&mut seconds, s, text(s));
                    }
                });
            if old != seconds {
                crate::vision::set_idle_seconds(seconds);
                let _ = self
                    .catalog
                    .set_setting("model_idle_secs", &seconds.to_string());
            }
            ui.small(active.as_ref().map_or_else(
                || "正在处理".into(),
                |a| format!("内存中 {} 个", a.len()),
            ));
            if ui
                .add_enabled(
                    active.as_ref().is_none_or(|a| !a.is_empty()),
                    egui::Button::new("立即卸载"),
                )
                .on_hover_text("释放内存，保留本地文件。正在使用的模型会在处理完成后释放。")
                .clicked()
            {
                crate::vision::release_models();
                self.download_message = ("已请求释放模型，下次使用时自动加载".into(), false);
            }
        });
        ui.small("按需加载，关闭软件时全部释放。下载优先使用已校验的缓存，失败自动换源。");
        ui.small("人脸解析的 BiSeNet 权重仅限非商业研究。商用前请核对各模型许可。");
        ui.collapsing("手动下载与文件命名",|ui|{
            ui.label("点击对应下载链接，将完整文件按下列名称放入此目录。点击「本地扫描」或重启即可配置。");
            ui.horizontal_wrapped(|ui|{
                if ui.small_button("复制路径").clicked(){ui.ctx().copy_text(dir.display().to_string());}
                ui.small(dir.display().to_string());
            });
            for b in BUNDLES {
                ui.strong(b.title);
                for a in b.files {source_links(ui,a);}
            }
            ui.strong("推理运行库 · Windows x64");
            ui.small("程序默认自动配置运行库。离线安装时，请先在联网设备上下载下方的 .whl 文件，再解压取出 onnxruntime/capi/onnxruntime.dll，复制到本机模型目录。请勿直接修改 .whl 扩展名。");
            source_links(ui,&crate::models::RUNTIME);
            ui.small("只使用可信来源。模型和 DLL 的校验值对应安装后的文件。");
        });
        if self.onnx_status.custom_runtime || dir.join("DirectML.dll").is_file() {
            ui.label("自备运行库 · 用户确认仅固定文件指纹，兼容性以实际推理为准");
            if let Some(d) = self
                .onnx_status
                .resolve_dll_path()
                .and_then(|p| p.parent().map(Path::to_owned))
            {
                ui.collapsing("核对运行库和 DirectML 的 SHA-256", |ui| {
                    if let Ok(hashes) = crate::models::custom_digests(&d) {
                        ui.monospace(&hashes);
                        if ui.button("已核对来源，信任这两个文件").clicked() {
                            match std::fs::write(d.join(".portraitlab-trusted"), hashes) {
                                Ok(()) => self.scan_models(true),
                                Err(e) => self.download_message = (e.to_string(), true),
                            }
                        }
                    }
                });
            }
        } else if ready {
            ui.small("运行库 · 官方包 SHA-256 已核对");
        }
        for e in &self.onnx_status.warnings {
            ui.colored_label(ERR, e);
        }
        if !self.onnx_status.custom.is_empty() {
            ui.small(format!(
                "自备模型 {} 将在首次使用时检查输入输出是否兼容。",
                self.onnx_status.custom.join("、")
            ));
        }
        if let Some(task) = &self.model_task {
            ui.horizontal(|ui| {
                ui.add(
                    egui::ProgressBar::new(task.progress)
                        .desired_width((ui.available_width() - 72.).max(110.))
                        .text(&task.label),
                );
                if task.stop.load(Ordering::Relaxed) {
                    ui.small("正在取消…");
                } else if ui.button("取消").clicked() {
                    task.stop.store(true, Ordering::Relaxed);
                }
            });
        }
        let (msg, err) = &self.download_message;
        if !msg.is_empty() {
            ui.colored_label(if *err { ERR } else { OK }, msg);
        }
        ui.add_space(5.);
        for (i, b) in BUNDLES.iter().enumerate() {
            let installed = self.onnx_status.installed(i);
            let loaded = active
                .as_ref()
                .is_some_and(|list| b.files.iter().any(|a| list.iter().any(|n| n == a.name)));
            egui::Frame::NONE
                .fill(BG_INPUT)
                .inner_margin(Margin::same(9))
                .corner_radius(6.)
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.set_width((ui.available_width() - 99.).max(155.));
                            ui.label(egui::RichText::new(b.title).color(INK).strong());
                            ui.label(egui::RichText::new(b.note).size(FONT_SM).color(INK_SUB));
                            ui.horizontal(|ui| {
                                ui.small(format!("{:.1} MB", b.mb()));
                                ui.hyperlink_to("模型来源", b.source);
                            });
                        });
                        if installed && ready {
                            if loaded {
                                ui.colored_label(OK, "已加载");
                            } else {
                                ui.label(egui::RichText::new("已安装").color(INK_SUB))
                                    .on_hover_text("模型文件已就绪，使用时按需加载");
                            }
                        } else if ui
                            .add_enabled(
                                !busy,
                                egui::Button::new(if installed {
                                    "配置运行库"
                                } else {
                                    "下载"
                                })
                                .min_size(Vec2::new(70., 30.)),
                            )
                            .clicked()
                        {
                            self.model_task = Some(Download::launch(
                                dir.clone(),
                                if installed { vec![] } else { vec![i] },
                            ));
                            self.download_message = Default::default();
                        }
                    });
                });
            ui.add_space(5.);
        }
        ui.small("内置 · 多尺度磨皮、光影均匀、去油光、降噪、纹理、HDR、景深与多帧合成，无需单独下载。五官和衣物定位使用上方模型。");
        if let Some(error) = onnx_last_error() {
            ui.colored_label(ERR, "部分本地模型运行失败，请检查模型文件或重新扫描。");
            ui.collapsing("查看错误详情", |ui| { ui.small(error); });
        }
    }
}
