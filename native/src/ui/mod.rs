mod bulk;
mod compare;
mod jobs;
mod safety;
use safety::*;
mod develop;
pub mod icons;
mod models;
pub mod panels;
mod series;
mod sessions;
use crate::catalog::chat::{ChatEntry, Session};

use crate::catalog::{
    import::ImportTask, Catalog, FolderSummary, LibraryItem, LutEntry, NamedVersion, PhotoRecord,
    PresetRecord, TasteProfile,
};
use crate::gpu::{effective_dimensions, GpuPhotoResources, HeadlessGpu, LutUniformInfo};
use crate::harness::{detect_scene_bucket, spawn_harness, HarnessEvent, HarnessRequest};
use crate::image_io::{
    apply_text_watermark_rgba8, auto_develop_suggestion, compute_aesthetic_stats_with_skin_mask,
    compute_histogram, decode_photo, encode_jpeg_bytes, export_atomic_highbit, extract_raw_exif,
    extract_raw_fast_preview, lookup_lensfun_profile, parse_cube_lut, read_exif,
    unique_export_path, AestheticStats, DecodedImage, HistogramStats, PhotoMeta,
};
use crate::llm::{list_models, probe_connection, Protocol, ProviderConfig, PRESETS};
use crate::recipe::{apply_style_from, merge_preserving_locks, MaskKind, MaskLayer, Recipe};
use crate::security::{
    dpapi_decrypt_for_url, dpapi_encrypt_for_url, is_loopback_url, validate_provider_url,
};
use crate::ui::icons::{
    bold_font, ghost_button, icon_button, nav_tab, paint_icon, primary_button, pro_slider,
    segmented_control, truncate_to_width, Icon, ACCENT, BG_CARD, BG_HEADER, BG_INPUT, BG_PANEL,
    BG_SIDEBAR, BG_STAGE, ERR, FONT_LG, FONT_MD, FONT_SM, FONT_XS, INK, INK_SUB, LINE, LINE_DARK,
    LINE_SUBTLE, MUTED, OK, SEL_BG, SEL_TEXT, WARN,
};
use crate::vision::{
    analyze_photo_culling, compute_vision_maps_oriented, compute_visual_embedding, onnx_last_error,
    score_semantic_query, solve_reference_recipe, OnnxPackStatus, SemanticRegionStats, VisionMaps,
};
use egui::{
    Color32, ColorImage, CornerRadius, FontId, Margin, Pos2, Rect, Sense, Stroke, TextureHandle,
    TextureOptions, Vec2,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Library,
    Compare,
    Develop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Presets,
    Adjust,
    AiChat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeMode {
    Histogram,
    Waveform,
    Vectorscope,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanvasTool {
    Pan,
    Crop,
    WbDropper,
    Brush,
    Heal,
    Inpaint,
    AiRoi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CropDrag {
    Move,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
    Left,
    Right,
    Top,
    Bottom,
    Rotate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibrarySort {
    Name,
    Time,
    Stars,
    Edited,
}

type LibraryRows = Arc<Vec<Arc<LibraryItem>>>;

#[derive(PartialEq)]
struct LibraryFilter {
    folder: String,
    query: String,
    semantic: bool,
    stars: u8,
    flag: i8,
    color: String,
    state: String,
    sort: LibrarySort,
    desc: bool,
}

fn source_changed(a: &Recipe, b: &Recipe) -> bool {
    a.stack != b.stack
        || a.inpaint_strokes != b.inpaint_strokes
        || (a.geometry.turn, a.geometry.flip_h, a.geometry.flip_v)
            != (b.geometry.turn, b.geometry.flip_h, b.geometry.flip_v)
}

pub struct PortraitApp {
    guard: Safety,
    bulk: bulk::Bulk,

    pub catalog: Catalog,
    pub shared_gpu: (Arc<wgpu::Device>, Arc<wgpu::Queue>),
    pub viewport_is_srgb: bool,
    pub view: ViewMode,
    pub tab: InspectorTab,

    // Workspace chrome visibility (Tab / F)
    pub show_inspector: bool,
    develop: develop::DevelopState,
    pub show_filmstrip: bool,
    pub show_shortcuts: bool,
    pub show_snapshots_popover: bool,
    pub local_models_tab: bool,
    model_task: Option<crate::models::Download>,
    model_scan: Option<mpsc::Receiver<OnnxPackStatus>>,
    model_scan_notice: bool,
    download_message: (String, bool),

    pub photos: Vec<Arc<LibraryItem>>,
    visible_cache: Option<(LibraryFilter, LibraryRows)>,
    pub folders: Vec<FolderSummary>,
    picked_count: usize,
    edited_count: usize,
    pub folder_filter: String,
    pub search_query: String,
    pub semantic_search: bool,
    pub star_filter: u8,
    pub flag_filter: i8,
    pub color_filter: String,
    pub state_filter: String,
    pub lib_sort: LibrarySort,
    pub lib_sort_desc: bool,
    pub selected_ids: HashSet<i64>,
    pub last_clicked_id: Option<i64>,
    pub active_id: Option<i64>,
    pub active_photo: Option<PhotoRecord>,
    pub draft: Recipe,
    pub draft_dirty: bool,
    pub versions: Vec<NamedVersion>,
    pub presets: Vec<PresetRecord>,
    pub new_preset_name: String,
    pub preset_category: String,
    pub preset_search: String,
    pub preset_amount: f32,
    pub preset_keep_exposure: bool,
    pub preset_keep_wb: bool,
    pub active_preset_id: Option<i64>,
    pub preset_base_recipe: Option<(i64, Recipe)>,
    pub preset_manual_tweak: bool,
    pub preset_hover: Option<(String, Recipe)>,
    pub show_preset_save_bar: bool,
    pub luts: Vec<LutEntry>,
    pub clipboard_recipe: Option<Recipe>,

    pub active_decoded: Option<Arc<DecodedImage>>,
    pub decode_lru: VecDeque<(i64, String, Arc<DecodedImage>)>,
    // One running full-frame operation, one pending per kind.
    decode_lane: jobs::Latest,
    vision_lane: jobs::Latest,
    fast_lane: jobs::Latest,
    pub active_decode_error: Option<String>,
    pub active_lut_info: Option<LutUniformInfo>,
    pub decode_seq: u64,
    pub decoding: bool,
    pub decode_rx: Option<mpsc::Receiver<(u64, i64, Result<(DecodedImage, PhotoMeta), String>)>>,
    pub fast_raw_rx: Option<mpsc::Receiver<(u64, i64, DecodedImage)>>,

    // Async background inpaint so big photos never freeze UI thread
    pub inpaint_seq: u64,
    pub inpaint_busy: bool,
    pub inpaint_rx:
        Option<mpsc::Receiver<(u64, i64, Result<(Arc<DecodedImage>, VisionMaps), String>)>>,
    vision_cancel: Option<Arc<AtomicBool>>,

    // High-res compare view textures for real 200% focus inspection
    pub compare_hires: HashMap<String, TextureHandle>,
    pub compare_hires_order: VecDeque<String>,
    pub compare_hires_loading: HashSet<String>,
    compare_hires_failed: HashSet<String>,
    compare_hires_req_tx: mpsc::SyncSender<compare::Request>,
    pub compare_hires_res_rx: mpsc::Receiver<(String, Option<ColorImage>)>,

    pub histogram: HistogramStats,
    pub aesthetics: AestheticStats,
    pub active_sem_stats: SemanticRegionStats,
    pub scope_mode: ScopeMode,
    pub hist_dirty: bool,
    pub last_hist_time: f64,
    pub undo_redo_cache: (bool, bool),

    pub show_original: bool,
    pub hold_original: bool,
    pub show_clipping: bool,
    pub ref_split_view: bool,
    pub stage_bg: u8, // 0=深黑, 1=暗灰, 2=18%灰, 3=浅灰打样
    pub compare_split: bool,
    pub split_pos: f32,
    pub dragging_split: bool,
    pub zoom: f32,
    pub pan: [f32; 2],
    compare_native: bool,
    pub compare_zoom: f32,
    pub compare_pan: [f32; 2],

    pub canvas_tool: CanvasTool,
    pub crop_draft: [f32; 4],
    pub crop_aspect: Option<f32>,
    pub crop_drag: Option<CropDrag>,
    pub brush_radius: f32,
    pub brush_erase: bool,
    pub active_brush_stroke: bool,
    pub inpaint_radius: f32,
    pub active_inpaint_stroke: bool,
    pub inpaint_preview_pts: Vec<[f32; 2]>,
    pub ai_roi: Option<[f32; 4]>,
    pub ai_roi_archived: bool,
    pub ai_roi_anchor: Option<[f32; 2]>,
    pub heal_radius: f32,
    pub heal_clone: bool,
    pub selected_spot: Option<usize>,
    pub dragging_spot: Option<(usize, bool)>,
    pub dragging_mask_handle: Option<u8>,

    pub hsl_band: usize,
    pub grade_band: usize,
    pub curve_channel: usize,
    pub active_curve_pt: Option<usize>,
    pub selected_layer: usize,
    pub mask_overlay: bool,
    pub new_version_name: String,

    pub thumbs: HashMap<String, TextureHandle>,
    pub thumb_order: VecDeque<String>,
    pub failed_thumbs: HashSet<String>,
    pub thumb_loading: HashSet<String>,
    thumb_req_tx: mpsc::SyncSender<(Arc<LibraryItem>, OnnxPackStatus, String)>,
    pub thumb_res_rx: mpsc::Receiver<(String, Option<ColorImage>)>,

    pub import_task: Option<ImportTask>,
    library_rx: Option<mpsc::Receiver<anyhow::Result<Vec<Arc<LibraryItem>>>>>,
    export_rx: Option<mpsc::Receiver<Result<Delivery, String>>>,
    saving_copy: bool,
    pub cull_rx: Option<mpsc::Receiver<Result<CullSummary, String>>>,
    pub probe_rx: Option<mpsc::Receiver<Result<String, String>>>,
    pub models_rx: Option<mpsc::Receiver<Result<Vec<String>, String>>>,
    pub task_progress: Arc<Mutex<(usize, usize)>>,
    pub export_cancel: Option<Arc<AtomicBool>>,
    pub cull_cancel: Option<Arc<AtomicBool>>,
    pub toast: Option<(String, f64, Option<PathBuf>)>,

    pub show_settings: bool,
    pub provider_cfg: ProviderConfig,
    pub draft_cfg: ProviderConfig,
    pub draft_key_input: String,
    pub has_saved_key: bool,
    pub fetched_models: Vec<String>,
    manual_model: bool,
    model_fetch_at: Option<std::time::Instant>,
    pub settings_status: (String, bool),
    pub max_turns: usize,
    pub custom_skill: String,
    pub taste_profile: TasteProfile,
    series: Option<series::Job>,
    pub active_person: u8,
    pub onnx_status: OnnxPackStatus,

    pub show_export: bool,
    pub export_format: String,
    pub export_quality: u8,
    export_scope: ExportScope,
    pub export_max_edge: u32,
    pub export_prefix: String,
    pub export_keep_exif: bool,
    pub export_watermark: String,
    pub export_watermark_opacity: f32,

    pub reference_path: Option<PathBuf>,
    pub reference_thumb: Option<TextureHandle>,
    pub candidate_photo: Option<i64>,
    pub ai_candidates: Vec<(String, Recipe)>,
    pub candidate_thumbs: Vec<TextureHandle>,
    pub last_ai_baseline: Option<(i64, String, Recipe)>,
    pub ai_preview_overlay: Option<(i64, Recipe)>,

    pub workspace_mode: bool,
    pub include_prior_session: bool,
    pub pending_consent_prompt: Option<String>,
    session: Session,
    browser: sessions::SessionBrowser,
    pub ai_step_log: Vec<String>,
    pub ai_steps_expanded: bool,
    pub ai_progress: Option<(usize, usize, String)>,
    pub ai_stopping: bool,
    pub chat_input: String,
    pub steer_input: String,
    pub streaming_buf: String,
    pub ai_rx: Option<mpsc::Receiver<HarnessEvent>>,
    pub ai_stop: Option<Arc<AtomicBool>>,
    pub ai_steer: Option<Arc<Mutex<Vec<String>>>>,
    pub last_batch_id: Option<String>,
}

/// Draw a thumbnail preserving its true aspect ratio (`contain` fit) inside `box_rect` — never squashes portraits!
pub fn draw_contained_thumb(ui: &mut egui::Ui, box_rect: Rect, tex: &TextureHandle, corner: u8) {
    let sz = tex.size_vec2();
    let img_aspect = (sz.x / sz.y.max(1.0)).max(0.05);
    let box_aspect = (box_rect.width() / box_rect.height().max(1.0)).max(0.05);
    let (w, h) = if box_aspect > img_aspect {
        (box_rect.height() * img_aspect, box_rect.height())
    } else {
        (box_rect.width(), box_rect.width() / img_aspect)
    };
    let draw_rect = Rect::from_center_size(box_rect.center(), Vec2::new(w, h));
    egui::Image::new(egui::load::SizedTexture::new(tex.id(), Vec2::new(w, h)))
        .corner_radius(CornerRadius::same(corner))
        .fit_to_exact_size(Vec2::new(w, h))
        .paint_at(ui, draw_rect);
}

/// Cursor-anchored zoom math: keeps the photo point under `cursor_norm` (`0..1` inside draw_rect) fixed!
pub fn zoom_around_cursor(
    old_zoom: f32,
    new_zoom: f32,
    old_pan: [f32; 2],
    cursor_norm: [f32; 2],
) -> [f32; 2] {
    if new_zoom <= 1.01 {
        return [0.0, 0.0];
    }
    let old_vw = 1.0 / old_zoom.max(1.0);
    let new_vw = 1.0 / new_zoom.max(1.0);
    let cx = cursor_norm[0].clamp(0.0, 1.0);
    let cy = cursor_norm[1].clamp(0.0, 1.0);
    // Point in photo UV currently under cursor
    let px = (0.5 - old_vw * 0.5 + old_pan[0]) + cx * old_vw;
    let py = (0.5 - old_vw * 0.5 + old_pan[1]) + cy * old_vw;
    // Solve new_pan so same photo UV stays under cx, cy
    let max_pan = (1.0 - new_vw) * 0.5;
    let nx = (px - cx * new_vw - (0.5 - new_vw * 0.5)).clamp(-max_pan, max_pan);
    let ny = (py - cy * new_vw - (0.5 - new_vw * 0.5)).clamp(-max_pan, max_pan);
    [nx, ny]
}

fn open_in_explorer(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        if path.is_dir() {
            let _ = std::process::Command::new("explorer").arg(path).spawn();
        } else {
            let _ = std::process::Command::new("explorer")
                .arg("/select,")
                .arg(path)
                .spawn();
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = path;
    }
}

impl PortraitApp {
    pub fn try_new(
        _cc: &eframe::CreationContext<'_>,
        shared_gpu: (Arc<wgpu::Device>, Arc<wgpu::Queue>),
        viewport_is_srgb: bool,
    ) -> anyhow::Result<Self> {
        let root = Catalog::default_root();
        let catalog = Catalog::open(root)?;
        let provider_cfg: ProviderConfig = catalog
            .get_setting("direct_config")
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();
        let has_saved_key = catalog
            .get_setting("direct_key")
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        let max_turns = catalog
            .get_setting("max_turns")
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let custom_skill = catalog.get_setting("custom_skill").unwrap_or_default();
        let last_batch_id = catalog.latest_batch_id();
        let taste_profile = catalog.load_taste_profile();
        crate::vision::set_idle_seconds(
            catalog
                .get_setting("model_idle_secs")
                .and_then(|s| s.parse().ok())
                .unwrap_or(60),
        );
        let onnx_status = OnnxPackStatus {
            models_dir: catalog.root_dir.join("models"),
            ..Default::default()
        };
        let model_scan = Some(models::scan_background(catalog.root_dir.clone()));

        // A fast scroll must not queue the entire library. Visible cards retry on repaint.
        let thumb_root = catalog.root_dir.clone();
        let thumb_gpu = shared_gpu.clone();
        let (thumb_req_tx, thumb_req_rx) =
            mpsc::sync_channel::<(Arc<LibraryItem>, OnnxPackStatus, String)>(4);
        let (thumb_res_tx, thumb_res_rx) = mpsc::channel::<(String, Option<ColorImage>)>();
        std::thread::spawn(move || {
            let Ok(db) = Catalog::open(thumb_root) else {
                return;
            };
            let gpu = HeadlessGpu::from_shared(thumb_gpu.0, thumb_gpu.1);
            while let Ok((photo, models, key)) = thumb_req_rx.recv() {
                // One corrupt file must not take the entire thumbnail worker down.
                let ci = std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                    jobs::thumbnail(&photo, &db, &gpu, &models)))
                    .ok()
                    .and_then(Result::ok)
                    .map(|rgba| {
                        let (w, h) = rgba.dimensions();
                        ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba)
                    });
                if thumb_res_tx.send((key, ci)).is_err() {
                    break;
                }
            }
        });

        // Keep heavy comparison rendering serial and bound the queued work.
        let (compare_hires_req_tx, compare_hires_req_rx) =
            mpsc::sync_channel::<compare::Request>(4);
        let (compare_hires_res_tx, compare_hires_res_rx) = mpsc::channel();
        let compare_root = catalog.root_dir.clone();
        let device = shared_gpu.clone();
        std::thread::spawn(move || {
            let gpu = HeadlessGpu::from_shared(device.0, device.1);
            while let Ok(compare::Request {
                photo,
                key,
                window,
                models,
            }) = compare_hires_req_rx.recv()
            {
                let run = || -> anyhow::Result<ColorImage> {
                    let db = Catalog::open(compare_root.clone())?;
                    let _permit = (window.is_some() || photo.raw).then(jobs::full_frame);
                    let p = db.get_photo(photo.id)?;
                    anyhow::ensure!(p.hash == photo.hash && p.rev == photo.rev, "照片版本已更新");
                    db.verify_source(&p)?;
                    let src = crate::stack::decode(
                        &db,
                        &p,
                        p.recipe.stack.as_ref(),
                        window.is_none().then_some(2560),
                        &AtomicBool::new(false),
                    )?;
                    let lut = if let Some(look) = p.recipe.look.as_ref().filter(|l| l.enabled) {
                        let entry = db
                            .list_luts()
                            .into_iter()
                            .find(|e| e.hash == look.hash)
                            .ok_or_else(|| anyhow::anyhow!("缺少 LUT"))?;
                        Some(parse_cube_lut(Path::new(&entry.path))?)
                    } else {
                        None
                    };
                    let (w, h) = effective_dimensions(src.width, src.height, &p.recipe.geometry);
                    if window.is_some() {
                        anyhow::ensure!(
                            src.width >= src.orig_width && src.height >= src.orig_height,
                            "仅能读取代理预览"
                        );
                    }
                    let (w, h, view) =
                        window.map_or((w, h, [0., 0., 1., 1.]), |v| v.viewport(w, h));
                    let rgba = gpu.res.render_offscreen_with_onnx(
                        &src,
                        &p.recipe,
                        lut.as_ref(),
                        w,
                        h,
                        view,
                        None,
                        false,
                        Some(&models),
                    )?;
                    Ok(ColorImage::from_rgba_unmultiplied(
                        [w as usize, h as usize],
                        &rgba,
                    ))
                };
                let ci = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
                    .ok()
                    .and_then(Result::ok);
                if compare_hires_res_tx.send((key, ci)).is_err() {
                    break;
                }
            }
        });

        let mut app = Self {
            guard: Safety::default(),
            bulk: bulk::Bulk::default(),
            catalog,
            shared_gpu,
            viewport_is_srgb,
            view: ViewMode::Library,
            tab: InspectorTab::Adjust,
            show_inspector: true,
            develop: Default::default(),
            show_filmstrip: true,
            show_shortcuts: false,
            show_snapshots_popover: false,
            local_models_tab: false,
            model_task: None,
            model_scan,
            model_scan_notice: false,
            download_message: Default::default(),
            photos: Vec::new(),
            visible_cache: None,
            folders: Vec::new(),
            picked_count: 0,
            edited_count: 0,
            folder_filter: String::new(),
            search_query: String::new(),
            semantic_search: false,
            star_filter: 0,
            flag_filter: 0,
            color_filter: String::new(),
            state_filter: String::new(),
            lib_sort: LibrarySort::Name,
            lib_sort_desc: false,
            selected_ids: HashSet::new(),
            last_clicked_id: None,
            active_id: None,
            active_photo: None,
            draft: Recipe::default(),
            draft_dirty: false,
            versions: Vec::new(),
            presets: Vec::new(),
            new_preset_name: String::new(),
            preset_category: "全部".into(),
            preset_search: String::new(),
            preset_amount: 100.0,
            preset_keep_exposure: true,
            preset_keep_wb: false,
            active_preset_id: None,
            preset_base_recipe: None,
            preset_manual_tweak: false,
            preset_hover: None,
            show_preset_save_bar: false,
            luts: Vec::new(),
            clipboard_recipe: None,
            active_decoded: None,
            decode_lru: VecDeque::new(),
            decode_lane: Default::default(),
            vision_lane: Default::default(),
            fast_lane: Default::default(),
            active_decode_error: None,
            active_lut_info: None,
            decode_seq: 0,
            decoding: false,
            decode_rx: None,
            fast_raw_rx: None,
            inpaint_seq: 0,
            inpaint_busy: false,
            inpaint_rx: None,vision_cancel:None,
            compare_hires: HashMap::new(),
            compare_hires_order: VecDeque::new(),
            compare_hires_loading: HashSet::new(),
            compare_hires_failed: HashSet::new(),
            compare_hires_req_tx,
            compare_hires_res_rx,
            histogram: HistogramStats::default(),
            aesthetics: AestheticStats::default(),
            active_sem_stats: SemanticRegionStats::default(),
            scope_mode: ScopeMode::Histogram,
            hist_dirty: false,
            last_hist_time: 0.0,
            undo_redo_cache: (false, false),
            show_original: false,
            hold_original: false,
            show_clipping: false,
            ref_split_view: false,
            stage_bg: 1,
            compare_split: false,
            split_pos: 0.5,
            dragging_split: false,
            zoom: 1.0,
            pan: [0.0, 0.0],
            compare_native: false,
            compare_zoom: 1.0,
            compare_pan: [0.0, 0.0],
            canvas_tool: CanvasTool::Pan,
            crop_draft: [0.0, 0.0, 1.0, 1.0],
            crop_aspect: None,
            crop_drag: None,
            brush_radius: 0.045,
            brush_erase: false,
            active_brush_stroke: false,
            inpaint_radius: 0.035,
            active_inpaint_stroke: false,
            inpaint_preview_pts: Vec::new(),
            ai_roi: None,
            ai_roi_archived: false,
            ai_roi_anchor: None,
            heal_radius: 0.022,
            heal_clone: false,
            selected_spot: None,
            dragging_spot: None,
            dragging_mask_handle: None,
            hsl_band: 1,
            grade_band: 0,
            curve_channel: 0,
            active_curve_pt: None,
            selected_layer: 0,
            mask_overlay: false,
            new_version_name: String::new(),
            thumbs: HashMap::new(),
            thumb_order: VecDeque::new(),
            failed_thumbs: HashSet::new(),
            thumb_loading: HashSet::new(),
            thumb_req_tx,
            thumb_res_rx,
            import_task: None,
            library_rx: None,
            export_rx: None,
            saving_copy: false,
            cull_rx: None,
            probe_rx: None,
            models_rx: None,
            task_progress: Arc::new(Mutex::new((0, 0))),
            export_cancel: None,
            cull_cancel: None,
            toast: None,
            show_settings: false,
            draft_cfg: provider_cfg.clone(),
            provider_cfg,
            draft_key_input: String::new(),
            has_saved_key,
            fetched_models: Vec::new(),
            manual_model: false,
            model_fetch_at: None,
            settings_status: (String::new(), false),
            max_turns,
            custom_skill,
            taste_profile,
            series: None,
            active_person: 0,
            onnx_status,
            show_export: false,
            export_format: "JPEG".into(),
            export_quality: 95,
            export_scope: ExportScope::Current,
            export_max_edge: 0,
            export_prefix: String::new(),
            export_keep_exif: true,
            export_watermark: String::new(),
            export_watermark_opacity: 0.45,
            reference_path: None,
            reference_thumb: None,
            candidate_photo: None,
            ai_candidates: Vec::new(),
            candidate_thumbs: Vec::new(),
            last_ai_baseline: None,
            ai_preview_overlay: None,
            workspace_mode: false,
            include_prior_session: false,
            pending_consent_prompt: None,
            session: Session::new(None),
            browser: Default::default(),
            ai_step_log: Vec::new(),
            ai_steps_expanded: false,
            ai_progress: None,
            ai_stopping: false,
            chat_input: String::new(),
            steer_input: String::new(),
            streaming_buf: String::new(),
            ai_rx: None,
            ai_stop: None,
            ai_steer: None,
            last_batch_id,
        };
        app.refresh_catalog();
        if let Some(first) = app.photos.first().map(|p| p.id) {
            app.active_id = Some(first);
            app.selected_ids.insert(first);
            app.last_clicked_id = Some(first);
            app.refresh_undo_cache();
        }
        Ok(app)
    }

    pub fn stage_bg_color(&self) -> Color32 {
        match self.stage_bg {
            0 => Color32::from_rgb(10, 10, 10),
            2 => Color32::from_rgb(118, 118, 118),
            3 => Color32::from_rgb(228, 228, 228),
            _ => BG_STAGE,
        }
    }

    pub fn notify(&mut self, ctx: &egui::Context, msg: impl Into<String>) {
        self.toast = Some((msg.into(), ctx.input(|i| i.time) + 4.5, None));
    }

    pub fn notify_with_dir(&mut self, ctx: &egui::Context, msg: impl Into<String>, dir: PathBuf) {
        self.toast = Some((msg.into(), ctx.input(|i| i.time) + 9.0, Some(dir)));
    }

    pub fn clear_library_filters(&mut self) {
        self.folder_filter.clear();
        self.search_query.clear();
        self.star_filter = 0;
        self.flag_filter = 0;
        self.color_filter.clear();
        self.state_filter.clear();
    }

    pub fn has_active_filters(&self) -> bool {
        !self.folder_filter.is_empty()
            || !self.search_query.trim().is_empty()
            || self.star_filter > 0
            || self.flag_filter != 0
            || !self.color_filter.is_empty()
            || !self.state_filter.is_empty()
    }

    pub fn refresh_undo_cache(&mut self) {
        self.undo_redo_cache = self
            .active_id
            .map(|id| self.catalog.can_undo_redo(id))
            .unwrap_or((false, false));
    }

    pub fn refresh_catalog(&mut self) {
        self.library_rx = None;
        if let Ok(photos) = self.catalog.library_items() {
            self.apply_library(photos);
        }
    }

    fn apply_library(&mut self, photos: Vec<Arc<LibraryItem>>) {
        self.last_batch_id = self.catalog.latest_batch_id();
        self.bulk.count = self
            .last_batch_id
            .as_deref()
            .map_or(0, |id| self.catalog.batch_size(id));
        self.guard.archived = self.catalog.archived_count();
        self.guard.pending = self.catalog.pending_sidecars(false);
        self.visible_cache = None;
        self.photos = photos;
        self.folders = Catalog::summarize_folders(&self.photos);
        self.picked_count = self.photos.iter().filter(|p| p.flag > 0).count();
        self.edited_count = self.folders.iter().map(|f| f.edited).sum();
        self.luts = self.catalog.list_luts();
        self.presets = self.catalog.list_presets();
        if let Some(id) = self.active_id {
            if let Ok(row) = self.catalog.get_photo(id) {
                if self
                    .active_photo
                    .as_ref()
                    .is_some_and(|p| p.id == id && p.hash != row.hash)
                {
                    self.deactivate_decoder();
                    self.guard.preview_id = None;
                    self.guard.pending_recipe = None;
                    self.ai_roi = None;
                    self.ai_preview_overlay = None;
                    self.ai_candidates.clear();
                    self.candidate_thumbs.clear();
                }
                if !self.draft_dirty {
                    self.draft = row.recipe.clone();
                    self.active_photo = Some(row);
                }
                self.versions = self.catalog.list_versions(id).unwrap_or_default();
            } else {
                self.active_id = None;
                self.active_photo = None;
                self.active_decoded = None;
            }
        }
        self.refresh_undo_cache();
    }

    /// Settle delayed TasteProfile learning once the photographer finishes tweaking an AI-edited photo
    /// (on photo switch, export, or explicit "已确认"). Avoids noisy per-slider-release updates.
    pub fn settle_taste_profile(&mut self, allow_zero_confirm: bool) {
        let Some((ai_pid, scene, ai_rec)) = self.last_ai_baseline.take() else {
            return;
        };
        if self.active_id != Some(ai_pid) {
            return;
        }
        if allow_zero_confirm {
            self.taste_profile
                .record_observation_for_scene(&scene, &ai_rec, &self.draft);
        } else {
            self.taste_profile
                .record_delta_for_scene(&scene, &ai_rec, &self.draft);
        }
        let _ = self.catalog.save_taste_profile(&self.taste_profile);
    }

    pub fn undo_last_batch(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(bid) = self.last_batch_id.clone() else {
            return;
        };
        self.commit_draft_if_dirty_with_frame("撤销前保存", Some(frame));
        if self.draft_dirty {
            return;
        }
        self.last_ai_baseline = None;
        self.ai_preview_overlay = None;
        match self.catalog.undo_batch(&bid) {
            Ok(res) => {
                self.last_batch_id = self.catalog.latest_batch_id();
                self.draft_dirty = false;
                self.refresh_catalog();
                if let Some(id) = self.active_id {
                    if let Ok(p) = self.catalog.get_photo(id) {
                        self.draft = p.recipe.clone();
                        self.active_photo = Some(p);
                        self.hist_dirty = true;
                        self.sync_active_lut(frame);
                        self.reupload_inpainted_async(frame);
                    }
                }
                self.notify(
                    ctx,
                    format!(
                        "已撤销上轮批次，恢复 {} 张，跳过 {} 张",
                        res.restored, res.skipped
                    ),
                );
            }
            Err(e) => self.notify(ctx, format!("撤销批次失败: {e}")),
        }
    }

    fn visible_photos(&mut self) -> LibraryRows {
        let key = LibraryFilter {
            folder: self.folder_filter.clone(),
            query: self.search_query.trim().to_lowercase(),
            semantic: self.semantic_search,
            stars: self.star_filter,
            flag: self.flag_filter,
            color: self.color_filter.clone(),
            state: self.state_filter.clone(),
            sort: self.lib_sort,
            desc: self.lib_sort_desc,
        };
        if let Some((cached, rows)) = &self.visible_cache {
            if *cached == key {
                return rows.clone();
            }
        }
        let q = key.query.as_str();
        let mut list: Vec<Arc<LibraryItem>> = self
            .photos
            .iter()
            .filter(|p| {
                if !self.folder_filter.is_empty()
                    && !p.folder.eq_ignore_ascii_case(&self.folder_filter)
                {
                    return false;
                }
                if self.star_filter > 0 && p.stars < self.star_filter {
                    return false;
                }
                if self.flag_filter != 0 && p.flag != self.flag_filter {
                    return false;
                }
                if !self.color_filter.is_empty() && p.color_label != self.color_filter {
                    return false;
                }
                if !self.state_filter.is_empty() {
                    if self.state_filter == "已修" {
                        if !p.edited {
                            return false;
                        }
                    } else if p.state != self.state_filter {
                        return false;
                    }
                }
                if !q.is_empty() {
                    if self.semantic_search {
                        let sc = score_semantic_query(q, &p.embed, &p.name, &p.tags, &p.scene);
                        if sc < 0.25 {
                            return false;
                        }
                    } else if !p.name.to_lowercase().contains(q)
                        && !p.tags.to_lowercase().contains(q)
                        && !p.copy_name.to_lowercase().contains(q)
                    {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .collect();
        if !q.is_empty() && self.semantic_search {
            list.sort_by(|a, b| {
                let sa = score_semantic_query(q, &a.embed, &a.name, &a.tags, &a.scene);
                let sb = score_semantic_query(q, &b.embed, &b.name, &b.tags, &b.scene);
                sb.total_cmp(&sa)
            });
        } else if self.lib_sort == LibrarySort::Name {
            list.sort_by_cached_key(|p| (p.name.to_lowercase(), p.id));
            if self.lib_sort_desc {
                list.reverse();
            }
        } else {
            list.sort_by(|a, b| {
                let ord = match self.lib_sort {
                    LibrarySort::Name => unreachable!(),
                    LibrarySort::Time => a.mtime.cmp(&b.mtime).then_with(|| a.id.cmp(&b.id)),
                    LibrarySort::Stars => a
                        .stars
                        .cmp(&b.stars)
                        .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())),
                    LibrarySort::Edited => a
                        .edited
                        .cmp(&b.edited)
                        .then_with(|| a.rev.cmp(&b.rev))
                        .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase())),
                };
                if self.lib_sort_desc {
                    ord.reverse()
                } else {
                    ord
                }
            });
        }
        let rows = Arc::new(list);
        self.visible_cache = Some((key, rows.clone()));
        rows
    }

    pub fn enter_crop_mode(&mut self) {
        self.develop.view_turn = 0;
        self.develop.crop_turn = 0;
        self.develop.crop_angle = self.draft.geometry.rotate;
        self.develop.crop_geo = self.draft.geometry.clone();
        self.crop_draft = self.draft.geometry.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        self.crop_aspect = None;
        self.crop_drag = None;
        self.zoom = 1.0;
        self.pan = [0.0, 0.0];
        self.canvas_tool = CanvasTool::Crop;
    }

    pub fn apply_crop_draft(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let locked = self
            .active_photo
            .as_ref()
            .is_some_and(|p| p.locks.iter().any(|l| l == "crop"));
        if locked {
            self.notify(ctx, "裁切与几何已锁定");
            self.canvas_tool = CanvasTool::Pan;
            return;
        }
        let c = self.crop_draft;
        let is_full = c[0] <= 0.002 && c[1] <= 0.002 && c[2] >= 0.996 && c[3] >= 0.996;
        self.canvas_tool = CanvasTool::Pan;
        let original = self.draft.clone();
        self.develop.stage_geometry(&mut self.draft);
        self.draft.geometry.crop = if is_full { None } else { Some(c) };
        if self.draft != original {
            self.ai_roi = None;
            self.draft_dirty = true;
            self.hist_dirty = true;
            self.commit_draft_if_dirty_with_frame("裁切、旋转与拉直", Some(frame));
            if source_changed(&original, &self.draft) {
                self.reupload_inpainted_async(frame);
            }
        }
        self.crop_drag = None;
    }

    pub fn ensure_brush_layer(&mut self) -> usize {
        if let Some(layer) = self.draft.layers.get(self.selected_layer) {
            if layer.kind == MaskKind::Brush {
                return self.selected_layer;
            }
        }
        if let Some(idx) = self
            .draft
            .layers
            .iter()
            .position(|l| l.kind == MaskKind::Brush)
        {
            self.selected_layer = idx;
            return idx;
        }
        if self.draft.layers.iter().filter(|l| l.enabled).count() >= crate::gpu::MAX_GPU_MASKS {
            return usize::MAX;
        }
        let idx = self.draft.layers.len();
        self.draft.layers.push(MaskLayer {
            id: uuid::Uuid::new_v4().to_string(),
            name: format!("画笔蒙版 {}", idx + 1),
            kind: MaskKind::Brush,
            feather: 40.0,
            ..Default::default()
        });
        self.selected_layer = idx;
        self.mask_overlay = true;
        self.draft_dirty = true;
        idx
    }

    pub fn set_reference_photo(&mut self, ctx: &egui::Context, path: PathBuf) {
        match decode_photo(&path, Some(240)) {
            Ok(decoded) => {
                let srgb8 = decoded.to_srgb_rgba8();
                let ci = ColorImage::from_rgba_unmultiplied(
                    [decoded.width as usize, decoded.height as usize],
                    &srgb8,
                );
                let tex = ctx.load_texture("ai_ref_thumb", ci, TextureOptions::LINEAR);
                self.reference_thumb = Some(tex);
                self.reference_path = Some(path);
                self.notify(
                    ctx,
                    "已载入参考图，可一键色彩匹配、另存预设或让 AI 对齐风格",
                );
            }
            Err(e) => self.notify(ctx, format!("无法载入参考图: {e}")),
        }
    }

    fn deactivate_decoder(&mut self) {
        self.decode_lane.clear();
        self.fast_lane.clear();
        self.vision_lane.clear();
        self.develop.full_rx = None;
        self.inpaint_rx = None;
        self.inpaint_busy = false;
        if let Some(cancel) = self.vision_cancel.take() {
            cancel.store(true, Ordering::Release);
        }
        self.decode_seq = self.decode_seq.wrapping_add(1);
        self.decode_rx = None;
        self.fast_raw_rx = None;
        self.active_decoded = None;
        self.active_decode_error = None;
        self.decoding = false;
    }

    pub fn open_photo(&mut self, id: i64, frame: &eframe::Frame, enter_develop: bool) {
        self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
        if self.draft_dirty {
            return;
        }
        if self.active_id != Some(id) {
            self.settle_taste_profile(false);
        }
        let Ok(row) = self.catalog.get_photo(id) else {
            return;
        };
        self.deactivate_decoder();
        self.active_sem_stats = Default::default();
        self.develop.view_turn = 0;
        self.develop.requested_maps = 0;
        self.develop.full_attempt = None;
        self.develop.full_rx = None;
        self.develop.bounds.clear();
        self.develop.locate = true;
        self.active_person = 0;
        self.active_id = Some(id);
        self.draft = row.recipe.clone();
        self.draft_dirty = false;
        self.ai_preview_overlay = None;
        self.active_photo = Some(row.clone());
        self.versions = self.catalog.list_versions(id).unwrap_or_default();
        self.zoom = 1.0;
        self.pan = [0.0, 0.0];
        self.canvas_tool = CanvasTool::Pan;
        self.crop_drag = None;
        self.selected_spot = None;
        self.dragging_spot = None;
        self.dragging_mask_handle = None;
        self.ai_roi = None;
        self.ai_roi_archived = false;
        self.ai_candidates.clear();
        self.candidate_thumbs.clear();
        self.show_original = false;
        self.hold_original = false;
        self.mask_overlay = false;
        self.selected_layer = 0;
        self.active_curve_pt = None;
        self.active_decode_error = None;
        self.active_preset_id = None;
        self.preset_base_recipe = None;
        self.preset_manual_tweak = false;
        self.preset_hover = None;
        self.inpaint_busy = false;
        self.inpaint_rx = None;
        self.refresh_undo_cache();

        if !enter_develop {
            self.deactivate_decoder();
            return;
        }
        self.view = ViewMode::Develop;
        self.sync_active_lut(frame);

        self.active_decoded = None;
        if let Some(rs) = frame.wgpu_render_state() {
            let mut renderer = rs.renderer.write();
            if let Some(gpu) = renderer.callback_resources.get_mut::<GpuPhotoResources>() {
                gpu.clear_source();
            }
        }

        if let Some(pos) = self
            .decode_lru
            .iter()
            .position(|(pid, key, _)| *pid == id && *key == row.hash)
        {
            if let Some((_, _, cached)) = self.decode_lru.remove(pos) {
                self.decode_lru
                    .push_front((id, row.hash.clone(), cached.clone()));
                self.decoding = false;
                self.decode_rx = None;
                self.fast_raw_rx = None;
                self.active_decoded = Some(cached);
                self.reupload_inpainted_async(frame);
                self.hist_dirty = true;
                return;
            }
        }

        self.decode_seq = self.decode_seq.wrapping_add(1);
        let seq = self.decode_seq;
        let path = row.disk_path().to_path_buf();
        let root = self.catalog.root_dir.clone();
        let key = row.hash.clone();
        let (tx, rx) = mpsc::channel();
        self.decode_rx = Some(rx);
        self.decoding = true;

        if row.raw {
            let fast_path = path.clone();
            let (ftx, frx) = mpsc::channel();
            self.fast_raw_rx = Some(frx);
            self.fast_lane.replace(move || {
                if let Some(fast) = extract_raw_fast_preview(&fast_path, 1600) {
                    let _ = ftx.send((seq, id, fast));
                }
            });
        } else {
            self.fast_raw_rx = None;
        }

        self.decode_lane.replace(move || {
            let res = std::panic::catch_unwind(|| {
                let _permit = row.raw.then(jobs::full_frame);
                decode_photo(&path, Some(2560)).map(|decoded| (decoded, read_exif(&path)))
            })
            .map_err(|_| "解码器异常，请检查原片完整性".to_owned())
            .and_then(|result| result.map_err(|e| e.to_string()));
            let ok = res.is_ok();
            if tx.send((seq, id, res)).is_ok() && ok {
                if let Ok(cat) = Catalog::open(root) {
                    let _ = cat.remember_source(&key, &path);
                }
            }
        });
    }

    pub fn upload_active_with_vision(
        &mut self,
        frame: &eframe::Frame,
        photo_id: i64,
        img: &DecodedImage,
        vm: Option<&VisionMaps>,
    ) {
        self.develop.parsed_map = vm
            .filter(|v| v.stats.parsed && v.stats.face_count > 0)
            .cloned();
        if let Some(v) = vm {
            self.active_sem_stats = v.stats.clone();
            self.develop.bounds = v.face_bounds.clone();
        }
        if let Some(rs) = frame.wgpu_render_state() {
            let mut renderer = rs.renderer.write();
            if let Some(gpu) = renderer.callback_resources.get_mut::<GpuPhotoResources>() {
                let current = self
                    .ai_preview_overlay
                    .as_ref()
                    .filter(|(id, _)| *id == photo_id)
                    .map(|(_, r)| r)
                    .unwrap_or(&self.draft);
                let original = self
                    .active_decoded
                    .as_deref()
                    .filter(|_| !current.inpaint_strokes.is_empty() || current.stack.is_some());
                gpu.upload_source_with_vision(photo_id, img, vm, original);
            }
        }
    }

    fn clear_ai_preview(&mut self, frame: &eframe::Frame) {
        if let Some((id, recipe)) = self.ai_preview_overlay.take() {
            if self.active_id == Some(id) && source_changed(&self.draft, &recipe) {
                self.reupload_inpainted_async(frame);
            }
        }
    }

    fn preview_recipe(&self) -> &Recipe {
        self.ai_preview_overlay
            .as_ref()
            .filter(|(id, _)| Some(*id) == self.active_id)
            .map(|(_, r)| r)
            .unwrap_or(&self.draft)
    }

    fn preview_models(&self) -> OnnxPackStatus {
        self.onnx_status.for_edit(
            self.preview_recipe(),
            self.develop.portrait_open && self.show_inspector && self.tab == InspectorTab::Adjust,
        )
    }

    /// Run ONNX inference, multi-frame fusion and inpainting off the UI thread.
    pub fn reupload_inpainted_async(&mut self, frame: &eframe::Frame) {
        let (Some(pid), Some(base)) = (self.active_id, self.active_decoded.clone()) else {
            return;
        };
        let current = self
            .ai_preview_overlay
            .as_ref()
            .filter(|(id, _)| *id == pid)
            .map(|(_, r)| r)
            .unwrap_or(&self.draft);
        let turn = current.geometry.turn;
        let flip_h = current.geometry.flip_h;
        let flip_v = current.geometry.flip_v;
        let plan = current.stack.clone();
        let strokes = current.inpaint_strokes.clone();
        if let Some(old) = self.vision_cancel.take() {
            old.store(true, Ordering::Relaxed);
        }
        let onnx = self.preview_models();
        self.develop.requested_maps = onnx.map_bits();
        self.develop.requested_orientation = (turn, flip_h, flip_v);
        let has_onnx_vision = self.develop.requested_maps != 0;
        if strokes.is_empty() && !has_onnx_vision && plan.is_none() {
            let vm = compute_vision_maps_oriented(&base, None, turn, flip_h, flip_v);
            self.upload_active_with_vision(frame, pid, &base, Some(&vm));
            self.inpaint_busy = false;
            self.inpaint_rx = None;
            return;
        }
        // Upload fast heuristic preview immediately so canvas never stays blank while ONNX/inpaint runs
        if strokes.is_empty()
            || frame.wgpu_render_state().is_some_and(|rs| {
                rs.renderer
                    .read()
                    .callback_resources
                    .get::<GpuPhotoResources>()
                    .is_none_or(|gpu| gpu.source_id != pid)
            })
        {
            let fast_vm = compute_vision_maps_oriented(&base, None, turn, flip_h, flip_v);
            self.upload_active_with_vision(frame, pid, &base, Some(&fast_vm));
        }
        self.inpaint_seq = self.inpaint_seq.wrapping_add(1);
        let seq = self.inpaint_seq;
        let (tx, rx) = mpsc::channel();
        self.inpaint_rx = Some(rx);
        self.inpaint_busy = true;
        let root = self.catalog.root_dir.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        self.vision_cancel = Some(cancel.clone());
        self.vision_lane.replace(move || {
            let run = || -> anyhow::Result<_> {
                let large = base.width.max(base.height) > 2560 || plan.is_some();
                let _permit = large.then(jobs::full_frame);
                anyhow::ensure!(!cancel.load(Ordering::Acquire), "已取消");
                let src = if let Some(p) = plan {
                    let db = Catalog::open(root)?;
                    Arc::new(crate::stack::decode(
                        &db,
                        &db.get_photo(pid)?,
                        Some(&p),
                        Some(base.width.max(base.height)),
                        &cancel,
                    )?)
                } else {
                    base
                };
                let img = if strokes.is_empty() {
                    src
                } else {
                    Arc::new(
                        crate::vision::inpaint_cancellable(&src, &strokes, Some(&onnx), &cancel)
                            .ok_or_else(|| anyhow::anyhow!("已取消"))?,
                    )
                };
                if cancel.load(Ordering::Relaxed) {
                    anyhow::bail!("已取消");
                }
                let vm = compute_vision_maps_oriented(&img, Some(&onnx), turn, flip_h, flip_v);
                Ok((img, vm))
            };
            let _ = tx.send((seq, pid, run().map_err(|e| e.to_string())));
        });
    }

    pub fn sync_active_lut(&mut self, frame: &eframe::Frame) {
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        let mut renderer = rs.renderer.write();
        let Some(gpu) = renderer.callback_resources.get_mut::<GpuPhotoResources>() else {
            return;
        };
        if let Some(look) = &self.draft.look {
            if look.enabled && !look.hash.is_empty() {
                if gpu.custom_lut_hash == look.hash && gpu.custom_lut_tex.is_some() {
                    self.active_lut_info = gpu.custom_lut_info;
                    return;
                }
                if let Some(entry) = self.luts.iter().find(|l| l.hash == look.hash) {
                    if let Ok(parsed) = parse_cube_lut(Path::new(&entry.path)) {
                        gpu.set_custom_lut(&look.hash, Some(&parsed));
                        self.active_lut_info = gpu.custom_lut_info;
                        return;
                    }
                }
            }
        }
        if gpu.custom_lut_tex.is_some() {
            gpu.set_custom_lut("", None);
        }
        self.active_lut_info = None;
    }

    pub fn update_histogram(&mut self, ctx: &egui::Context, frame: &eframe::Frame, force: bool) {
        if !self.hist_dirty {
            return;
        }
        let now = ctx.input(|i| i.time);
        if !force && (now - self.last_hist_time) < 0.09 {
            ctx.request_repaint_after(std::time::Duration::from_millis(90));
            return;
        }
        let Some(src) = &self.active_decoded else {
            return;
        };
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        self.hist_dirty = false;
        self.last_hist_time = now;

        let renderer = rs.renderer.read();
        let Some(gpu) = renderer.callback_resources.get::<GpuPhotoResources>() else {
            return;
        };
        let active_recipe = self
            .ai_preview_overlay
            .as_ref()
            .filter(|(pid, _)| Some(*pid) == self.active_id)
            .map(|(_, r)| r)
            .unwrap_or(&self.draft);
        let (eff_w, eff_h) = effective_dimensions(src.width, src.height, &active_recipe.geometry);
        let w = 224u32;
        let h = ((eff_h as f32 / eff_w.max(1) as f32) * w as f32)
            .round()
            .clamp(48.0, 224.0) as u32;
        if let Ok(rgba) = gpu.render_histogram_active(active_recipe, w, h) {
            self.histogram = compute_histogram(&rgba);
            // Only semantic skin associated with a detected person contributes.
            // An absent detector must not turn warm scenery into a skin warning.
            let mask = self.develop.parsed_map.as_ref().map(|vm| {
                crate::harness::local::project_mask(
                    vm,
                    active_recipe,
                    [src.width, src.height],
                    w,
                    h,
                    self.active_person,
                )
            });
            self.aesthetics = compute_aesthetic_stats_with_skin_mask(
                &rgba,
                w,
                h,
                Some(
                    mask.as_deref()
                        .map(|m| (m, w, h))
                        .unwrap_or((&[0; 4], 1, 1)),
                ),
            );
            self.develop.scope_person = self.active_person;
        }
    }

    pub fn commit_draft_if_dirty(&mut self, label: &str) {
        self.commit_draft_if_dirty_with_frame(label, None);
    }

    pub fn commit_draft_if_dirty_with_frame(
        &mut self,
        label: &str,
        _frame: Option<&eframe::Frame>,
    ) {
        if !self.draft_dirty {
            return;
        }
        if let Some(row) = &self.active_photo.clone() {
            match self
                .catalog
                .save_recipe(row.id, row.rev, &self.draft, label, None)
            {
                Err(e) => {
                    self.guard.conflict = Some(e.to_string());
                }
                Ok(saved) => {
                    self.guard.conflict = None;
                    if row.recipe.geometry != saved.recipe.geometry
                        || row.recipe.optics.distortion != saved.recipe.optics.distortion
                    {
                        self.ai_roi = None;
                    }
                    if source_changed(&row.recipe, &saved.recipe) {
                        self.hist_dirty = true;
                    }
                    self.draft = saved.recipe.clone();
                    self.active_photo = Some(saved);
                    self.draft_dirty = false;
                    self.refresh_catalog();
                }
            }
        }
    }

    pub fn apply_lensfun_profile(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(row) = &self.active_photo else {
            return;
        };
        let (dist, vig) = lookup_lensfun_profile(&row.meta);
        self.draft.optics.distortion = dist;
        self.draft.optics.lens_vignette = vig;
        self.draft_dirty = true;
        self.hist_dirty = true;
        self.commit_draft_if_dirty_with_frame("自动镜头校正", Some(frame));
        self.notify(
            ctx,
            format!("已按焦段应用镜头校正 · 畸变 {dist:+.0} / 暗角 {vig:+.0}"),
        );
    }

    pub fn apply_math_reference_match(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let (Some(ref_path), Some(decoded), Some(row)) = (
            self.reference_path.clone(),
            self.active_decoded.clone(),
            self.active_photo.clone(),
        ) else {
            self.notify(ctx, "请先载入参考图并打开当前照片");
            return;
        };
        let Ok(ref_img) = decode_photo(&ref_path, Some(480)) else {
            self.notify(ctx, "无法解码参考图");
            return;
        };
        let gpu = HeadlessGpu::from_shared(self.shared_gpu.0.clone(), self.shared_gpu.1.clone());
        let Ok(ref_rgba) = gpu.res.render_offscreen(
            &ref_img,
            &Recipe::default(),
            None,
            ref_img.width,
            ref_img.height,
            [0.0, 0.0, 1.0, 1.0],
        ) else {
            return;
        };
        let (ew, eh) = effective_dimensions(decoded.width, decoded.height, &self.draft.geometry);
        let sc = (480.0 / ew.max(eh).max(1) as f32).min(1.0);
        let tw = ((ew as f32 * sc).round() as u32).max(1);
        let th = ((eh as f32 * sc).round() as u32).max(1);
        let Ok(tgt_rgba) = gpu.res.render_offscreen(
            &decoded,
            &crate::recipe::reference_base(&self.draft),
            None,
            tw,
            th,
            [0., 0., 1., 1.],
        ) else {
            return;
        };
        let solved =
            solve_reference_recipe(&tgt_rgba, tw, th, &ref_rgba, ref_img.width, ref_img.height);
        self.draft = crate::recipe::reference_match(&self.draft, &solved, &row.locks);
        self.last_ai_baseline = None;
        self.draft_dirty = true;
        self.hist_dirty = true;
        self.commit_draft_if_dirty_with_frame("参考图快速色彩匹配", Some(frame));
        self.notify(ctx, "已完成参考图色彩与影调匹配");
    }

    pub fn extract_preset_from_sample(
        &mut self,
        ctx: &egui::Context,
        frame: &eframe::Frame,
        sample_path: &Path,
    ) {
        let (Some(decoded), Some(row)) = (self.active_decoded.clone(), self.active_photo.clone())
        else {
            self.notify(ctx, "请先打开一张照片再从参考图提取预设");
            return;
        };
        let Ok(ref_img) = decode_photo(sample_path, Some(480)) else {
            self.notify(ctx, "无法解码所选参考图");
            return;
        };
        let gpu = HeadlessGpu::from_shared(self.shared_gpu.0.clone(), self.shared_gpu.1.clone());
        let Ok(ref_rgba) = gpu.res.render_offscreen(
            &ref_img,
            &Recipe::default(),
            None,
            ref_img.width,
            ref_img.height,
            [0.0, 0.0, 1.0, 1.0],
        ) else {
            return;
        };
        let (ew, eh) = effective_dimensions(decoded.width, decoded.height, &self.draft.geometry);
        let sc = (480.0 / ew.max(eh).max(1) as f32).min(1.0);
        let tw = ((ew as f32 * sc).round() as u32).max(1);
        let th = ((eh as f32 * sc).round() as u32).max(1);
        let Ok(tgt_rgba) = gpu.res.render_offscreen(
            &decoded,
            &Recipe::default(),
            None,
            tw,
            th,
            [0.0, 0.0, 1.0, 1.0],
        ) else {
            return;
        };
        let solved =
            solve_reference_recipe(&tgt_rgba, tw, th, &ref_rgba, ref_img.width, ref_img.height);
        let stem = sample_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("参考风格");
        let name = format!("参考 · {}", stem.chars().take(12).collect::<String>());
        match self
            .catalog
            .save_preset_with_category("我的", &name, "从参考图提取", &solved)
        {
            Ok(pid) => {
                self.presets = self.catalog.list_presets();
                self.preset_category = "我的".into();
                let base = self
                    .preset_base_recipe
                    .as_ref()
                    .filter(|(id, _)| *id == row.id)
                    .map(|(_, r)| r.clone())
                    .unwrap_or_else(|| self.draft.clone());
                self.preset_base_recipe = Some((row.id, base.clone()));
                self.active_preset_id = Some(pid);
                self.preset_manual_tweak = false;
                self.preset_amount = 100.0;
                self.draft = crate::recipe::blend_preset_recipe(
                    &base,
                    &solved,
                    1.0,
                    self.preset_keep_exposure,
                    self.preset_keep_wb,
                    &row.locks,
                );
                self.draft_dirty = true;
                self.last_ai_baseline = None;
                self.hist_dirty = true;
                self.commit_draft_if_dirty_with_frame(&format!("提取预设 · {name}"), Some(frame));
                self.notify(ctx, format!("已提取并保存预设「{name}」"));
            }
            Err(e) => self.notify(ctx, format!("保存预设失败: {e}")),
        }
    }

    pub fn export_current_as_cube_lut(&mut self, ctx: &egui::Context, dest: PathBuf) {
        let title = dest
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("PortraitLab Look")
            .to_string();
        let lut = self.draft.look.as_ref().and_then(|l| {
            if !l.enabled {
                return None;
            }
            self.luts
                .iter()
                .find(|e| e.hash == l.hash)
                .and_then(|e| parse_cube_lut(Path::new(&e.path)).ok())
        });
        let gpu = HeadlessGpu::from_shared(self.shared_gpu.0.clone(), self.shared_gpu.1.clone());
        match gpu
            .res
            .bake_recipe_to_cube_lut(&self.draft, lut.as_ref(), 33, &title, &dest)
        {
            Ok(()) => {
                let dir = dest.parent().map(|p| p.to_path_buf());
                if let Some(d) = dir {
                    self.notify_with_dir(
                        ctx,
                        format!("已导出 .cube 3D LUT → {}", dest.display()),
                        d,
                    );
                } else {
                    self.notify(ctx, format!("已导出 .cube 3D LUT → {}", dest.display()));
                }
            }
            Err(e) => self.notify(ctx, format!("导出 LUT 失败: {e}")),
        }
    }

    pub fn start_ai_culling(&mut self, index_only: bool) {
        if self.cull_rx.is_some() || self.bulk.running.is_some() {
            return;
        }
        let ids: Vec<i64> = self
            .visible_photos()
            .iter()
            .filter(|p| {
                if index_only {
                    p.embed.is_empty()
                } else {
                    p.state != "已确认" && p.state != "跳过" && p.cull_note.is_empty()
                }
            })
            .map(|p| p.id)
            .collect();
        if ids.is_empty() {
            return;
        }
        let total = ids.len();
        if let Ok(mut pg) = self.task_progress.lock() {
            *pg = (0, total);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.cull_cancel = Some(cancel.clone());
        let progress = self.task_progress.clone();
        let root = self.catalog.root_dir.clone();
        let mut onnx = self.onnx_status.clone();
        onnx.clothes = false;
        onnx.depth_model = false;
        let (tx, rx) = mpsc::channel();
        self.cull_rx = Some(rx);
        std::thread::spawn(move || {
            let res = (|| -> anyhow::Result<CullSummary> {
                let cat = Catalog::open(root)?;
                let mut analyzed = Vec::new();
                let mut indexed = 0;
                for (i, id) in ids.into_iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        anyhow::bail!("已取消选片");
                    }
                    let Ok(p) = cat.get_photo(id) else { continue };
                    if !index_only && (p.state == "已确认" || p.state == "跳过") {
                        continue;
                    }
                    if let Ok(dec) = decode_photo(p.disk_path(), Some(420)) {
                        let vm = compute_vision_maps_oriented(
                            &dec,
                            Some(&onnx),
                            p.recipe.geometry.turn,
                            p.recipe.geometry.flip_h,
                            p.recipe.geometry.flip_v,
                        );
                        let emb = compute_visual_embedding(
                            &dec.to_srgb_rgba8(),
                            dec.width,
                            dec.height,
                            &vm,
                        );
                        cat.set_embed(&p, &emb)?;
                        indexed += 1;
                        if !index_only {
                            analyzed.push((p, analyze_photo_culling(&dec)));
                        }
                    }
                    if let Ok(mut pg) = progress.lock() {
                        pg.0 = i + 1;
                    }
                }
                if cancel.load(Ordering::Relaxed) {
                    anyhow::bail!("已取消选片");
                }
                if index_only {
                    return Ok(CullSummary {
                        indexed,
                        total,
                        suggestions: None,
                    });
                }
                let n = analyzed.len();
                let mut flags: Vec<(i8, String)> = analyzed
                    .iter()
                    .map(|(_, c)| (c.recommended_flag, c.note.clone()))
                    .collect();
                for i in 0..n {
                    for j in (i + 1)..n.min(i + 12) {
                        if !crate::vision::same_burst(&analyzed[i].0, &analyzed[j].0) {
                            continue;
                        }
                        if (analyzed[i].1.dhash ^ analyzed[j].1.dhash).count_ones() <= 9 {
                            let loser = if analyzed[i].1.score >= analyzed[j].1.score {
                                j
                            } else {
                                i
                            };
                            flags[loser] = (-1, "连拍相似重复（已保留更清晰帧）".into());
                        }
                    }
                }
                let mut picks = 0usize;
                let mut rejects = 0usize;
                for ((pid, c), (fl, note)) in analyzed.into_iter().zip(flags) {
                    cat.suggest_cull(&pid, c.score, &note, fl)?;
                    if fl > 0 {
                        picks += 1;
                    } else if fl < 0 {
                        rejects += 1;
                    }
                }
                Ok(CullSummary {
                    indexed,
                    total,
                    suggestions: Some((picks, rejects)),
                })
            })()
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
    }

    pub fn create_virtual_copy_active(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let Some(id) = self.active_id else {
            return;
        };
        self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
        if self.draft_dirty {
            return;
        }
        match self.catalog.create_virtual_copy(id, "虚拟副本") {
            Ok(vc) => {
                self.refresh_catalog();
                self.open_photo(vc.id, frame, self.view == ViewMode::Develop);
                self.notify(ctx, format!("已创建虚拟副本 · {}", vc.name));
            }
            Err(e) => self.notify(ctx, format!("创建虚拟副本失败: {e}")),
        }
    }

    pub fn step_photo(&mut self, delta: isize, frame: &eframe::Frame) {
        let ids: Vec<i64> = self.visible_photos().iter().map(|p| p.id).collect();
        if ids.is_empty() {
            return;
        }
        let cur = self
            .active_id
            .and_then(|id| ids.iter().position(|x| *x == id))
            .unwrap_or(0) as isize;
        let next = (cur + delta).rem_euclid(ids.len() as isize) as usize;
        let next_id = ids[next];
        if self.view == ViewMode::Library {
            self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
            if self.draft_dirty {
                return;
            }
            if self.active_id != Some(next_id) {
                self.settle_taste_profile(false);
            }
            self.selected_ids.clear();
            self.selected_ids.insert(next_id);
            self.last_clicked_id = Some(next_id);
            self.active_id = Some(next_id);
            self.active_photo = self.catalog.get_photo(next_id).ok();
            if let Some(row) = &self.active_photo {
                self.draft = row.recipe.clone();
            }
            self.draft_dirty = false;
            self.ai_preview_overlay = None;
            self.deactivate_decoder();
            self.refresh_undo_cache();
        } else {
            self.open_photo(next_id, frame, self.view == ViewMode::Develop);
        }
    }

    pub fn remove_selected_from_catalog(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if self.draft_dirty || self.ai_rx.is_some() || self.bulk.running.is_some() {
            self.notify(ctx, "请先保存当前调整并结束 AI 操作");
            return;
        }
        let targets: Vec<_> = self
            .visible_photos()
            .iter()
            .filter(|p| self.selected_ids.contains(&p.id))
            .map(|p| p.id)
            .collect();
        if targets.is_empty() {
            self.notify(ctx, "请先选中可见照片");
            return;
        }
        self.guard.removal = targets;
        let _ = frame;
    }
    fn archive_confirmed(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let targets = std::mem::take(&mut self.guard.removal);
        let visible = self.visible_photos();
        if self.draft_dirty
            || self.ai_rx.is_some()
            || targets
                .iter()
                .any(|id| !visible.iter().any(|p| p.id == *id) || !self.selected_ids.contains(id))
        {
            self.notify(ctx, "范围已变化，请重新选择");
            return;
        }
        if let Err(e) = self.catalog.archive(&targets) {
            self.notify(ctx, e.to_string());
            return;
        }
        let count = targets.len();
        self.selected_ids.clear();
        if self.active_id.is_some_and(|id| targets.contains(&id)) {
            self.active_id = None;
            self.active_photo = None;
            self.active_decoded = None;
            if let Some(rs) = frame.wgpu_render_state() {
                let mut renderer = rs.renderer.write();
                if let Some(gpu) = renderer.callback_resources.get_mut::<GpuPhotoResources>() {
                    gpu.clear_source();
                }
            }
        }
        self.refresh_catalog();
        self.notify(ctx, format!("已从图库移除 {count} 张照片（磁盘原片保留）"));
    }

    pub fn start_import(&mut self, paths: Vec<PathBuf>) {
        if self.import_task.is_none() && !paths.is_empty() {
            self.import_task = Some(ImportTask::start(self.catalog.root_dir.clone(), paths));
        }
    }

    fn poll_import(&mut self, ctx: &egui::Context) {
        if let Some(task) = &self.import_task {
            let result = match task.result.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Err("索引线程意外退出".into()),
                Ok(result) => result,
            };
            let changed = task.progress.indexed.load(Ordering::Acquire) > 0;
            self.import_task = None;
            match result {
                Ok(r) if r.cancelled => {
                    self.notify(ctx, format!("已取消导入，已保留 {} 条索引", r.indexed))
                }
                Ok(r) => self.notify(
                    ctx,
                    format!(
                        "索引完成 · 新增或更新 {} 张，未变化 {} 张，失败 {} 张",
                        r.indexed, r.skipped, r.failed
                    ),
                ),
                Err(e) => self.notify(ctx, format!("索引失败 · {e}")),
            }
            self.failed_thumbs.clear();
            self.compare_hires_failed.clear();
            if changed {
                // Fetch large result sets off the UI thread after reporting cancellation.
                self.decode_lru.clear();
                self.compare_hires.clear();
                self.compare_hires_order.clear();
                let root = self.catalog.root_dir.clone();
                let (tx, rx) = mpsc::channel();
                self.library_rx = Some(rx);
                std::thread::spawn(move || {
                    let _ = tx.send(Catalog::read_library(&root));
                });
            }
        }
        if let Some(rx) = &self.library_rx {
            let rows = match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Err(anyhow::anyhow!("读取线程意外退出")),
                Ok(rows) => rows,
            };
            self.library_rx = None;
            match rows {
                Ok(photos) => {
                    if self.active_id.is_none() {
                        if let Some(first) = photos.first() {
                            self.active_id = Some(first.id);
                            self.last_clicked_id = Some(first.id);
                            self.selected_ids.insert(first.id);
                        }
                    }
                    self.apply_library(photos);
                }
                Err(e) => self.notify(ctx, format!("读取图库失败 · {e}")),
            }
        }
    }

    fn save_copy(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if self.export_rx.is_some() || self.decoding || self.active_decoded.is_none() {
            return;
        }
        let Some(photo) = self.active_photo.as_ref() else {
            return;
        };
        let Some(folder) = photo.disk_path().parent() else {
            return;
        };
        let stem = photo
            .disk_path()
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let suggested = unique_export_path(folder, &format!("{stem}_edited"), "jpg");
        let Some(mut path) = rfd::FileDialog::new()
            .set_title("保存当前照片的 JPEG 副本")
            .set_directory(folder)
            .set_file_name(suggested.file_name().unwrap_or_default().to_string_lossy())
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        else {
            return;
        };
        let ext = path
            .extension()
            .unwrap_or_default()
            .to_string_lossy()
            .to_lowercase();
        if !matches!(ext.as_str(), "jpg" | "jpeg") {
            path.as_mut_os_string().push(".jpg");
        }
        if path.exists() {
            self.notify(ctx, "文件已存在，请选择其他名称。原文件未改动。");
            return;
        }
        if let Some(dir) = path.parent() {
            let id = photo.id;
            self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
            if self.draft_dirty {
                return;
            }
            self.start_export(ctx, dir.to_owned(), Some((id, path)));
        }
    }

    fn start_export(
        &mut self,
        ctx: &egui::Context,
        dest_dir: PathBuf,
        copy: Option<(i64, PathBuf)>,
    ) {
        if self.bulk.running.is_some() {
            self.notify(ctx, "标记或样式同步仍在写入，请在结束后重试");
            return;
        }
        if self.export_rx.is_some() {
            return;
        }
        self.commit_draft_if_dirty("手动调整");
        if self.draft_dirty {
            self.notify(
                ctx,
                "编辑参数未能写入图库，已停止导出，请检查磁盘或照片版本。",
            );
            return;
        }
        self.settle_taste_profile(false);
        let targets = if let Some((id, _)) = copy.as_ref() {
            self.catalog
                .get_photo(*id)
                .into_iter()
                .map(|p| (p.id, p.rev))
                .collect()
        } else {
            self.export_targets()
        };
        if targets.is_empty() {
            self.notify(ctx, "当前范围没有可导出的照片");
            return;
        }

        let total = targets.len();
        if let Ok(mut pg) = self.task_progress.lock() {
            *pg = (0, total);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.export_cancel = Some(cancel.clone());
        let progress = self.task_progress.clone();
        let root = self.catalog.root_dir.clone();
        let shared_gpu = self.shared_gpu.clone();
        let onnx = self.onnx_status.clone();
        let (format, quality, max_edge, watermark) = if copy.is_some() {
            ("JPEG".to_owned(), 95, 0, String::new())
        } else {
            (
                self.export_format.clone(),
                self.export_quality,
                self.export_max_edge,
                self.export_watermark.clone(),
            )
        };
        if !crate::image_io::watermark_supported(&watermark) {
            self.notify(ctx, "水印仅支持 48 位以内英文、数字及常用符号");
            return;
        }
        let prefix = if copy.is_some() {
            String::new()
        } else {
            self.export_prefix.trim().to_string()
        };
        if prefix.contains(['/', char::from(92), ':']) {
            self.notify(ctx, "前缀不能包含路径分隔符");
            return;
        }
        let keep_exif = self.export_keep_exif;
        let wm_opacity = self.export_watermark_opacity;
        let (tx, rx) = mpsc::channel();
        self.saving_copy = copy.is_some();
        self.export_rx = Some(rx);
        std::thread::spawn(move || {
            let res = (|| -> anyhow::Result<Delivery> {
                let cat = Catalog::open(root)?;
                let gpu = HeadlessGpu::from_shared(shared_gpu.0, shared_gpu.1);
                let luts = cat.list_luts();
                let mut ok = 0usize;
                let mut fail = 0usize;
                let ext = match format.as_str() {
                    "PNG" => "png",
                    "TIFF" => "tiff",
                    _ => "jpg",
                };
                let highbit =
                    matches!(format.as_str(), "PNG" | "TIFF") && watermark.trim().is_empty();
                let mut failures = Vec::new();
                let mut degraded = Vec::new();
                for (i, (id, rev)) in targets.into_iter().enumerate() {
                    let _permit = jobs::full_frame();
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let result = cat.get_photo(id).and_then(|photo| {
                        anyhow::ensure!(photo.rev == rev, "导出期间版本已变化，请重新确认");
                        cat.verify_source(&photo)?;
                        crate::stack::decode(
                            &cat,
                            &photo,
                            photo.recipe.stack.as_ref(),
                            None,
                            &cancel,
                        )
                        .map(|image| (photo, image))
                    });
                    let (photo, decoded) = match result {
                        Ok(pair) => pair,
                        Err(e) if copy.is_some() => return Err(e),
                        Err(e) => {
                            if cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            failures.push((id, e.to_string()));
                            fail += 1;
                            continue;
                        }
                    };
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let disk_p = photo.disk_path().to_path_buf();
                    let source_exif = if keep_exif {
                        extract_raw_exif(&disk_p)
                    } else {
                        None
                    };
                    let lut = photo.recipe.look.as_ref().and_then(|l| {
                        if !l.enabled {
                            return None;
                        }
                        luts.iter()
                            .find(|e| e.hash == l.hash)
                            .and_then(|e| parse_cube_lut(Path::new(&e.path)).ok())
                    });
                    let (raw_w, raw_h) =
                        effective_dimensions(decoded.width, decoded.height, &photo.recipe.geometry);
                    let (out_w, out_h) = if max_edge > 0 && raw_w.max(raw_h) > max_edge {
                        let scale = max_edge as f32 / raw_w.max(raw_h) as f32;
                        (
                            ((raw_w as f32 * scale).round() as u32).max(1),
                            ((raw_h as f32 * scale).round() as u32).max(1),
                        )
                    } else {
                        (raw_w, raw_h)
                    };
                    let base_stem = Path::new(&photo.name)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("photo");
                    let full_stem = if prefix.is_empty() {
                        base_stem.to_string()
                    } else {
                        format!("{prefix}{base_stem}")
                    };
                    let dest = match &copy {
                        Some((_, path)) => path.clone(),
                        None => unique_export_path(&dest_dir, &full_stem, ext),
                    };
                    if photo.recipe.look.as_ref().is_some_and(|l| l.enabled) && lut.is_none() {
                        fail += 1;
                        failures.push((id, "缺少或无法解析 LUT".into()));
                        continue;
                    }
                    if !watermark.trim().is_empty()
                        && (out_h.min(out_w) < 64
                            || watermark.trim().chars().count()
                                * 6
                                * (out_h.min(out_w) as f32 / 420.).round().clamp(1., 10.) as usize
                                + 12
                                > out_w as usize)
                    {
                        fail += 1;
                        failures.push((id, "输出尺寸无法容纳水印".into()));
                        continue;
                    }

                    let onnx = onnx.for_delivery();
                    let exp_res = if highbit {
                        gpu.res
                            .render_offscreen_u16_with_onnx(
                                &decoded,
                                &photo.recipe,
                                lut.as_ref(),
                                out_w,
                                out_h,
                                [0.0, 0.0, 1.0, 1.0],
                                Some(&onnx),
                            )
                            .and_then(|u16_rgba| {
                                if cancel.load(Ordering::Relaxed) {
                                    anyhow::bail!("已取消");
                                }
                                export_atomic_highbit(
                                    &[],
                                    Some(&u16_rgba),
                                    out_w,
                                    out_h,
                                    &dest,
                                    &format,
                                    quality,
                                    source_exif.as_deref(),
                                )
                            })
                    } else {
                        gpu.res
                            .render_offscreen_with_onnx(
                                &decoded,
                                &photo.recipe,
                                lut.as_ref(),
                                out_w,
                                out_h,
                                [0.0, 0.0, 1.0, 1.0],
                                None,
                                false,
                                Some(&onnx),
                            )
                            .and_then(|mut rgba8| {
                                if !watermark.trim().is_empty() {
                                    apply_text_watermark_rgba8(
                                        &mut rgba8, out_w, out_h, &watermark, wm_opacity,
                                    );
                                }
                                if cancel.load(Ordering::Relaxed) {
                                    anyhow::bail!("已取消");
                                }
                                export_atomic_highbit(
                                    &rgba8,
                                    None,
                                    out_w,
                                    out_h,
                                    &dest,
                                    &format,
                                    quality,
                                    source_exif.as_deref(),
                                )
                            })
                    };
                    if cancel.load(Ordering::Relaxed) && exp_res.is_err() {
                        break;
                    }
                    match exp_res {
                        Ok(()) => {
                            if let Some(reason) = onnx.delivery_warning() {
                                degraded.push((id, format!("{} · {reason}", photo.name)));
                            } else {
                                ok += 1;
                            }
                        }
                        Err(e) if copy.is_some() => return Err(e),
                        Err(e) => {
                            failures.push((id, e.to_string()));
                            fail += 1
                        }
                    }
                    if let Ok(mut pg) = progress.lock() {
                        pg.0 = i + 1;
                    }
                }
                debug_assert_eq!(failures.len(), fail);
                Ok(Delivery {
                    ok,
                    total,
                    failures,
                    degraded,
                    cancelled: cancel.load(Ordering::Relaxed),
                    dir: dest_dir,
                })
            })()
            .map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
    }

    pub fn resolve_api_key(&self, draft_url: &str, typed: &str) -> Result<String, String> {
        let trimmed = typed.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_string());
        }
        let clean = validate_provider_url(draft_url).map_err(|e| e.to_string())?;
        if self.has_saved_key && self.provider_cfg.url == clean {
            let blob = self.catalog.get_setting("direct_key").unwrap_or_default();
            return dpapi_decrypt_for_url(&blob, &clean).map_err(|e| e.to_string());
        }
        if is_loopback_url(&clean) {
            return Ok("ollama".into());
        }
        Err("请填写 API Key".into())
    }

    pub fn save_direct_settings(&mut self) -> Result<String, String> {
        let clean_url = validate_provider_url(&self.draft_cfg.url).map_err(|e| e.to_string())?;
        let model = self.draft_cfg.model.trim().to_string();
        if model.is_empty() {
            return Err("请填写模型 ID".into());
        }
        let key = self.resolve_api_key(&clean_url, &self.draft_key_input)?;
        if !self.draft_key_input.trim().is_empty()
            || !self.has_saved_key
            || self.provider_cfg.url != clean_url
        {
            let enc = dpapi_encrypt_for_url(&key, &clean_url).map_err(|e| e.to_string())?;
            self.catalog
                .set_setting("direct_key", &enc)
                .map_err(|e| e.to_string())?;
            self.has_saved_key = !enc.is_empty();
        }
        if self.provider_cfg.url != clean_url {
            self.include_prior_session = false;
        }
        self.provider_cfg = ProviderConfig {
            enabled: true,
            preset: self.draft_cfg.preset.clone(),
            protocol: self.draft_cfg.protocol,
            url: clean_url,
            model,
        };
        self.draft_cfg = self.provider_cfg.clone();
        self.draft_key_input.clear();
        let json = serde_json::to_string(&self.provider_cfg).map_err(|e| e.to_string())?;
        self.catalog
            .set_setting("direct_config", &json)
            .map_err(|e| e.to_string())?;
        let _ = self
            .catalog
            .set_setting("max_turns", &self.max_turns.to_string());
        let _ = self.catalog.set_setting("custom_skill", &self.custom_skill);
        Ok(format!("已保存并启用 · {}", self.provider_cfg.model))
    }

    fn service_id(&self) -> String {
        use sha2::{Digest, Sha256};
        let c = &self.provider_cfg;
        hex::encode(Sha256::digest(format!(
            "{}\n{}\n{}",
            c.protocol.id(),
            c.url,
            c.model
        )))
    }

    fn refresh_active_metadata(&mut self, row: PhotoRecord) {
        if let Some(active) = self.active_photo.as_mut() {
            active.refresh_metadata(&row);
        }
    }

    pub fn request_ai_run(&mut self, ctx: &egui::Context) {
        if self.bulk.running.is_some() {
            self.notify(ctx, "标记或样式同步仍在写入，请在结束后重试");
            return;
        }
        if self.ai_rx.is_some() {
            return;
        }
        let prompt = self.chat_input.trim().to_string();
        if prompt.is_empty() {
            return;
        }
        if !self.provider_cfg.enabled {
            self.open_settings();
            self.notify(ctx, "请先配置 AI 模型");
            return;
        }
        if self.active_id.is_none() && self.photos.is_empty() {
            self.notify(ctx, "图库暂无照片，请先导入图片");
            return;
        }
        if !self.sync_session(ctx) {
            return;
        }
        self.include_prior_session = false;
        // Consent covers one request only. Keep even loopback destinations
        // isolated from a transcript previously sent to another service.
        if !is_loopback_url(&self.provider_cfg.url) || self.session.foreign_to(&self.service_id()) {
            self.pending_consent_prompt = Some(prompt);
            return;
        }
        self.launch_ai_run(ctx, prompt);
    }

    fn launch_ai_run(&mut self, ctx: &egui::Context, prompt: String) {
        let start_id = self.active_id.or_else(|| self.photos.first().map(|p| p.id));
        let Some(pid) = start_id else {
            self.notify(ctx, "图库暂无照片，请先导入图片");
            return;
        };
        let scope_ids = self.ai_targets();
        if !scope_ids.contains(&pid) {
            self.notify(ctx, "请先选择范围内的主照片");
            return;
        }
        let key = match self.resolve_api_key(&self.provider_cfg.url, "") {
            Ok(k) => k,
            Err(e) => {
                self.notify(ctx, e);
                self.open_settings();
                return;
            }
        };
        self.commit_draft_if_dirty("手动调整");
        if self.draft_dirty {
            return;
        }

        if !self.sync_session(ctx) {
            return;
        }
        let service = self.service_id();
        if self.session.foreign_to(&service) && !self.flush_session(ctx) {
            return;
        }
        let prior_chat = self
            .session
            .begin_request(service, self.include_prior_session);
        self.include_prior_session = false;
        self.session.entries.push(ChatEntry {
            kind: "user".into(),
            text: prompt.clone(),
            diff: Vec::new(),
            photo_id: None,
        });
        self.ai_candidates.clear();
        self.candidate_thumbs.clear();
        self.chat_input.clear();
        self.streaming_buf.clear();
        self.ai_step_log.clear();
        self.ai_stopping = false;
        self.guard.run_previews.clear();
        self.ai_progress = if self.workspace_mode {
            Some((0, scope_ids.len(), String::new()))
        } else {
            None
        };

        let stop = Arc::new(AtomicBool::new(false));
        let steer = Arc::new(Mutex::new(Vec::new()));
        let rx = spawn_harness(HarnessRequest {
            policy: self.guard.policy,
            scope: {
                let allowed: HashSet<_> = scope_ids.into_iter().collect();
                self.photos
                    .iter()
                    .filter(|p| allowed.contains(&p.id))
                    .map(|p| (p.id, (p.hash.clone(), p.rev)))
                    .collect()
            },
            catalog_root: self.catalog.root_dir.clone(),
            shared_gpu: Some(self.shared_gpu.clone()),
            cfg: self.provider_cfg.clone(),
            api_key: key,
            start_photo_id: pid,
            selected_ids: self.selection_for_series(),
            user_prompt: prompt,
            reference_path: self.reference_path.clone(),
            roi_hint: if self.ai_roi_archived {
                None
            } else {
                self.ai_roi
            },
            prior_chat,
            max_turns: self.max_turns,
            workspace_mode: self.workspace_mode,
            custom_skill: self.custom_skill.clone(),
            stop_flag: stop.clone(),
            steer_queue: steer.clone(),
        });
        self.ai_rx = Some(rx);
        self.ai_stop = Some(stop);
        self.ai_steer = Some(steer);
    }

    pub fn poll_background(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        self.poll_bulk(ctx);
        self.inspect_pixels(ctx, frame);
        self.poll_download(ctx, frame);
        self.poll_series(ctx, frame);
        // 1. Drain async thumbnails
        for _ in 0..8 {
            match self.thumb_res_rx.try_recv() {
                Ok((hash, Some(ci))) => {
                    self.thumb_loading.remove(&hash);
                    let handle =
                        ctx.load_texture(format!("thumb_{hash}"), ci, TextureOptions::LINEAR);
                    self.thumbs.insert(hash.clone(), handle);
                    self.thumb_order.push_back(hash);
                    while self.thumbs.len() > 600 {
                        if let Some(old) = self.thumb_order.pop_front() {
                            self.thumbs.remove(&old);
                        } else {
                            break;
                        }
                    }
                }
                Ok((hash, None)) => {
                    self.thumb_loading.remove(&hash);
                    self.failed_thumbs.insert(hash);
                }
                Err(_) => break,
            }
        }

        // 1b. Drain async high-res Compare View textures
        for _ in 0..4 {
            match self.compare_hires_res_rx.try_recv() {
                Ok((pid, Some(ci))) => {
                    self.compare_hires_loading.remove(&pid);
                    let handle =
                        ctx.load_texture(format!("cmp_hires_{pid}"), ci, TextureOptions::LINEAR);
                    self.compare_hires.insert(pid.clone(), handle);
                    self.compare_hires_order.push_back(pid);
                    while self.compare_hires.len() > 8 {
                        if let Some(old) = self.compare_hires_order.pop_front() {
                            self.compare_hires.remove(&old);
                        } else {
                            break;
                        }
                    }
                }
                Ok((pid, None)) => {
                    self.compare_hires_loading.remove(&pid);
                    self.compare_hires_failed.insert(pid);
                }
                Err(_) => break,
            }
        }

        // 1c. Poll async background inpaint + vision maps
        if let Some(rx) = &self.inpaint_rx {
            let result = match rx.try_recv() {
                Ok((seq, id, r)) if seq == self.inpaint_seq && Some(id) == self.active_id => {
                    Some(r)
                }
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("模型推理线程已退出".to_owned())),
                _ => None,
            };
            if let Some(result) = result {
                self.inpaint_rx = None;
                self.inpaint_busy = false;
                match result {
                    Ok((img, vm)) => {
                        if let Some(pid) = self.active_id {
                            self.upload_active_with_vision(frame, pid, &img, Some(&vm));
                            self.hist_dirty = true;
                        }
                    }
                    Err(e) => self.notify(ctx, e),
                }
            }
        }

        // 2a. Poll fast RAW embedded JPEG preview
        if let Some(rx) = &self.fast_raw_rx {
            if let Ok((seq, pid, fast_img)) = rx.try_recv() {
                self.fast_raw_rx = None;
                if seq == self.decode_seq
                    && self.active_id == Some(pid)
                    && self.active_decoded.is_none()
                {
                    let vm = compute_vision_maps_oriented(
                        &fast_img,
                        None,
                        self.draft.geometry.turn,
                        self.draft.geometry.flip_h,
                        self.draft.geometry.flip_v,
                    );
                    self.upload_active_with_vision(frame, pid, &fast_img, Some(&vm));
                    self.active_decoded = Some(Arc::new(fast_img));
                    self.hist_dirty = true;
                }
            }
        }

        // 2b. Poll full-precision 16F linear photo decode
        if let Some(rx) = &self.decode_rx {
            if let Ok((seq, pid, res)) = rx.try_recv() {
                if seq == self.decode_seq && self.active_id == Some(pid) {
                    self.decode_rx = None;
                    self.fast_raw_rx = None;
                    self.decoding = false;
                    match res {
                        Ok((decoded, meta)) => {
                            if let Some(row) = self.active_photo.as_mut() {
                                row.width = decoded.orig_width;
                                row.height = decoded.orig_height;
                                row.meta = meta;
                                let _ = self.catalog.record_decode(
                                    row.parent_id.unwrap_or(row.id),
                                    &row.hash,
                                    row.width,
                                    row.height,
                                    &row.meta,
                                );
                            }
                            let decoded = Arc::new(decoded);
                            self.decode_lru.retain(|(id, _, _)| *id != pid);
                            if decoded.width.max(decoded.height) <= 2560 {
                                if let Some(row) = self.active_photo.as_ref() {
                                    self.decode_lru.push_front((
                                        pid,
                                        row.hash.clone(),
                                        decoded.clone(),
                                    ));
                                }
                            }
                            while self.decode_lru.len() > 4
                                || self
                                    .decode_lru
                                    .iter()
                                    .map(|(_, _, img)| img.rgba16f.len() * 2)
                                    .sum::<usize>()
                                    > 160 * 1024 * 1024
                            {
                                self.decode_lru.pop_back();
                            }
                            self.active_decoded = Some(decoded);
                            self.active_decode_error = None;
                            self.reupload_inpainted_async(frame);
                            self.hist_dirty = true;
                            self.sync_active_lut(frame);
                        }
                        Err(e) => {
                            self.active_decoded = None;
                            self.active_decode_error = Some(e);
                        }
                    }
                }
            }
        }

        // 3. Poll import / export / culling / probe / models
        if let Some(rx) = &self.cull_rx {
            if let Ok(res) = rx.try_recv() {
                self.cull_rx = None;
                self.cull_cancel = None;
                self.refresh_catalog();
                match res {
                    Ok(CullSummary {
                        indexed,
                        total,
                        suggestions,
                    }) => {
                        let skipped = total - indexed;
                        self.notify(ctx,match suggestions {
                            None=>format!("视觉索引已更新 {indexed} 张 · 跳过 {skipped} 张"),
                            Some((picks,rejects))=>format!("分析 {indexed} 张 · 跳过 {skipped} · 建议留用 {picks} · 建议淘汰 {rejects} · 未修改旗标"),
                        });
                    }
                    Err(e) => self.notify(ctx, format!("智能选片：{e}")),
                }
            }
        }
        self.poll_import(ctx);
        if let Some(rx) = &self.export_rx {
            let result = match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("处理线程意外退出".into())),
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(res) = result {
                self.export_rx = None;
                self.export_cancel = None;
                let saving = std::mem::take(&mut self.saving_copy);
                match res {
                    Ok(Delivery {
                        ok,
                        total,
                        failures,
                        degraded,
                        cancelled,
                        dir,
                    }) => {
                        let fail = failures.len();
                        let partial = degraded.len();
                        let msg = if partial > 0 {
                            let status = if cancelled {
                                "已取消"
                            } else {
                                "处理完成"
                            };
                            format!(
                                "{status} · 完整 {ok} · 降级 {partial} · 失败 {fail} · 未处理 {}",
                                total - ok - fail - partial
                            )
                        } else if cancelled {
                            format!(
                                "已取消 · 成功 {ok} · 失败 {fail} · 未处理 {}",
                                total - ok - fail
                            )
                        } else if saving && ok == 1 {
                            "JPEG 副本已保存".to_owned()
                        } else if saving {
                            format!(
                                "保存副本失败 · {}",
                                failures.first().map(|e| e.1.as_str()).unwrap_or("未能输出")
                            )
                        } else if fail == 0 {
                            format!("导出完成：成功 {ok} 张")
                        } else {
                            format!("导出完成：成功 {ok} 张，失败 {fail} 张")
                        };
                        self.guard.failures = failures;
                        self.guard.degraded = degraded;
                        self.notify_with_dir(ctx, msg, dir);
                    }
                    Err(e) if saving => self.notify(ctx, format!("保存副本失败 · {e}")),
                    Err(e) => self.notify(ctx, format!("导出失败 · {e}")),
                }
            }
        }
        if let Some(rx) = &self.probe_rx {
            if let Ok(res) = rx.try_recv() {
                self.probe_rx = None;
                self.settings_status = match res {
                    Ok(s) => (s, false),
                    Err(e) => (format!("测试失败: {e}"), true),
                };
            }
        }
        if self.show_settings
            && self
                .model_fetch_at
                .is_some_and(|when| std::time::Instant::now() >= when)
        {
            self.fetch_models(false);
        }
        if let Some(rx) = &self.models_rx {
            let result = match rx.try_recv() {
                Ok(res) => Some(res),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("请求中断".into())),
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(result) = result {
                self.models_rx = None;
                match result {
                    Ok(list) if !list.is_empty() => {
                        if self.draft_cfg.model.trim().is_empty()
                            || (!list.contains(&self.draft_cfg.model)
                                && self.provider_cfg.url
                                    != self.draft_cfg.url.trim().trim_end_matches('/')
                                && !self.manual_model)
                        {
                            self.draft_cfg.model = list[0].clone();
                        }
                        self.fetched_models = list;
                        if self.probe_rx.is_none() {
                            self.settings_status = (
                                format!(
                                    "已获取 {} 个模型，可在模型下拉框中选择",
                                    self.fetched_models.len()
                                ),
                                false,
                            );
                        }
                    }
                    Ok(_) => {
                        self.settings_status =
                            ("服务未返回可用模型，可手动输入模型 ID".into(), true)
                    }
                    Err(e) => {
                        self.settings_status = (format!("模型列表不可用，可手动输入 · {e}"), true)
                    }
                }
            }
        }

        // 4. Poll AI Harness events
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(rx) = &self.ai_rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => events.push(ev),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        for ev in events {
            match ev {
                HarnessEvent::Delta(d) => self.streaming_buf.push_str(&d),
                HarnessEvent::Step(s) => {
                    self.ai_step_log.push(s);
                }
                HarnessEvent::Progress {
                    done,
                    total,
                    photo_name,
                } => {
                    self.ai_progress = Some((done, total, photo_name));
                }
                HarnessEvent::Assistant(text) => {
                    self.streaming_buf.clear();
                    self.session.entries.push(ChatEntry {
                        kind: "assistant".into(),
                        text,
                        diff: Vec::new(),
                        photo_id: None,
                    });
                }
                HarnessEvent::Preview {
                    photo_id,
                    base,
                    recipe,
                } => {
                    self.remember_preview(photo_id, &base, &recipe);
                    let previous = self
                        .ai_preview_overlay
                        .as_ref()
                        .filter(|(id, _)| *id == photo_id)
                        .map(|(_, r)| r)
                        .unwrap_or(&self.draft);
                    let change_source = source_changed(previous, &recipe);
                    self.ai_preview_overlay = Some((photo_id, recipe));
                    if change_source && self.active_id == Some(photo_id) {
                        self.reupload_inpainted_async(frame);
                    }
                    if self.active_id == Some(photo_id) && !self.draft_dirty {
                        self.hist_dirty = true;
                        self.sync_active_lut(frame);
                    }
                }
                HarnessEvent::Candidates(pid, base, cands, w, h, images) => {
                    self.guard.candidate_base = Some(base);
                    self.candidate_photo = Some(pid);
                    self.ai_candidates = cands;
                    self.candidate_thumbs = images
                        .iter()
                        .enumerate()
                        .map(|(i, img)| {
                            let ci =
                                ColorImage::from_rgba_unmultiplied([w as usize, h as usize], img);
                            ctx.load_texture(
                                format!("candidate_{pid}_{i}"),
                                ci,
                                TextureOptions::LINEAR,
                            )
                        })
                        .collect();
                }
                HarnessEvent::MetaUpdated { photo_id } => {
                    // Metadata-only update (stars/tags/flags/cull): never clobbers recipe batch undo or taste baseline
                    if self.active_id == Some(photo_id) {
                        if let Ok(row) = self.catalog.get_photo(photo_id) {
                            self.refresh_active_metadata(row);
                        }
                    }
                    // Refresh the entire library once on the terminal event.
                }
                HarnessEvent::Committed {
                    photo_id,
                    photo_name,
                    batch_id,
                    diff,
                } => {
                    self.ai_preview_overlay = None;
                    self.last_batch_id = Some(batch_id);
                    if self.guard.run_previews.remove(&photo_id) {
                        self.forget_preview(photo_id);
                    }
                    if !diff.is_empty() {
                        self.session.entries.push(ChatEntry {
                            kind: "commit".into(),
                            text: photo_name,
                            diff,
                            photo_id: Some(photo_id),
                        });
                    }
                    if self.active_id == Some(photo_id) && !self.draft_dirty {
                        if let Ok(row) = self.catalog.get_photo(photo_id) {
                            let scene =
                                detect_scene_bucket(&self.histogram, &self.active_sem_stats);
                            self.last_ai_baseline =
                                Some((photo_id, scene.to_string(), row.recipe.clone()));
                            self.draft = row.recipe.clone();
                            self.active_photo = Some(row);
                            self.hist_dirty = true;
                            self.sync_active_lut(frame);
                            self.reupload_inpainted_async(frame);
                        }
                    }
                }
                HarnessEvent::Aborted => {
                    self.clear_ai_preview(frame);
                    self.streaming_buf.clear();
                    self.ai_step_log
                        .push("任务已停止，未提交的预览可在 AI 面板找回".into());
                    self.ai_rx = None;
                    self.ai_stop = None;
                    self.ai_steer = None;
                    self.ai_stopping = false;
                    self.ai_progress = None;
                    self.hist_dirty = true;
                    self.sync_active_lut(frame);
                    self.refresh_catalog();
                }
                HarnessEvent::Error(e) => {
                    self.clear_ai_preview(frame);
                    self.streaming_buf.clear();
                    self.session.entries.push(ChatEntry {
                        kind: "error".into(),
                        text: e,
                        diff: Vec::new(),
                        photo_id: None,
                    });
                    self.ai_rx = None;
                    self.ai_stop = None;
                    self.ai_steer = None;
                    self.ai_stopping = false;
                    self.ai_progress = None;
                    self.hist_dirty = true;
                    self.sync_active_lut(frame);
                    self.refresh_catalog();
                }
                HarnessEvent::Done {
                    batch_id,
                    committed_count,
                    tokens,
                } => {
                    self.clear_ai_preview(frame);
                    self.streaming_buf.clear();
                    if committed_count > 0 {
                        self.last_batch_id = Some(batch_id);
                        if self.ai_roi.is_some() {
                            self.ai_roi_archived = true;
                        }
                    }
                    self.ai_step_log.push(format!(
                        "任务完成 · 已提交 {committed_count} 张{}",
                        if tokens > 0 {
                            format!(" · {tokens} tokens")
                        } else {
                            String::new()
                        }
                    ));
                    self.ai_rx = None;
                    self.ai_stop = None;
                    self.ai_steer = None;
                    self.ai_stopping = false;
                    self.ai_progress = None;
                    self.hist_dirty = true;
                    self.sync_active_lut(frame);
                    self.refresh_catalog();
                }
            }
        }
        if disconnected && self.ai_rx.is_some() {
            self.clear_ai_preview(frame);
            self.streaming_buf.clear();
            self.ai_rx = None;
            self.ai_stop = None;
            self.ai_steer = None;
            self.ai_stopping = false;
            self.ai_progress = None;
            self.hist_dirty = true;
            self.sync_active_lut(frame);
            self.refresh_catalog();
        }
    }

    fn thumb_key(&self, photo: &LibraryItem) -> String {
        if photo.edited {
            format!("{}:{}", photo.thumb_key(), self.onnx_status.cache_bits())
        } else {
            photo.thumb_key()
        }
    }

    pub fn get_or_queue_thumb_for(&mut self, photo: &Arc<LibraryItem>) -> Option<&TextureHandle> {
        let key = self.thumb_key(photo);
        if self.thumbs.contains_key(&key) {
            return self.thumbs.get(&key);
        }
        if !self.failed_thumbs.contains(&key)
            && !self.thumb_loading.contains(&key)
            && self
                .thumb_req_tx
                .try_send((photo.clone(), self.onnx_status.clone(), key.clone()))
                .is_ok()
        {
            self.thumb_loading.insert(key);
        }
        None
    }

    pub fn open_settings(&mut self) {
        self.local_models_tab = self.model_task.is_some();
        self.draft_cfg = self.provider_cfg.clone();
        self.draft_key_input.clear();
        self.settings_status = (String::new(), false);
        self.show_settings = true;
        self.reset_models(true);
    }

    fn reset_models(&mut self, schedule: bool) {
        // Dropping the receiver prevents stale results when the endpoint, key or protocol changes.
        self.models_rx = None;
        self.fetched_models.clear();
        self.manual_model = false;
        self.model_fetch_at =
            schedule.then(|| std::time::Instant::now() + std::time::Duration::from_millis(380));
    }

    fn fetch_models(&mut self, explicit: bool) {
        self.model_fetch_at = None;
        if self.models_rx.is_some() {
            return;
        }
        let cfg = self.draft_cfg.clone();
        let key = match self.resolve_api_key(&cfg.url, &self.draft_key_input) {
            Ok(key) => key,
            Err(e) => {
                if explicit {
                    self.settings_status = (e, true);
                }
                return;
            }
        };
        let (tx, rx) = mpsc::channel();
        self.models_rx = Some(rx);
        self.settings_status = ("正在获取模型列表…".into(), false);
        std::thread::spawn(move || {
            let result = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())
                .and_then(|rt| {
                    rt.block_on(async {
                        tokio::time::timeout(
                            std::time::Duration::from_secs(15),
                            list_models(&cfg, &key),
                        )
                        .await
                        .map_err(|_| "请求超时".to_string())?
                        .map_err(|e| e.to_string())
                    })
                });
            let _ = tx.send(result);
        });
    }

    pub fn copy_active_recipe(&mut self, ctx: &egui::Context) {
        if self.active_photo.is_some() {
            self.clipboard_recipe = Some(self.draft.clone());
            self.notify(ctx, "已复制调色配方");
        }
    }

    pub fn paste_recipe_to_active(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        if let (Some(src), Some(row)) = (self.clipboard_recipe.clone(), self.active_photo.clone()) {
            let cand = apply_style_from(&self.draft, &src, &[], &row.locks);
            self.draft = merge_preserving_locks(&self.draft, &cand, &row.locks);
            self.last_ai_baseline = None;
            self.draft_dirty = true;
            self.hist_dirty = true;
            self.commit_draft_if_dirty_with_frame("粘贴调色配方", Some(frame));
            self.sync_active_lut(frame);
            self.notify(ctx, "已粘贴调色配方（保留构图与锁定项）");
        }
    }
}

impl eframe::App for PortraitApp {
    fn on_exit(&mut self) {
        if let Some(job) = &self.bulk.running {
            job.stop.store(true, Ordering::Release);
        }
        if let Some(cancel) = &self.vision_cancel {
            cancel.store(true, Ordering::Release);
        }
        if let Some(task) = &self.model_task {
            task.stop.store(true, Ordering::Release);
        }
        if let Some(cancel) = &self.cull_cancel {
            cancel.store(true, Ordering::Release);
        }
        if let Some(cancel) = &self.ai_stop {
            cancel.store(true, Ordering::Release);
        }
        if let Some(job) = &self.series {
            job.cancel.store(true, Ordering::Release);
        }
        crate::vision::shutdown_models();
    }
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.poll_background(ctx, frame);
        if ctx.input(|i| i.viewport().close_requested()) && self.guard.conflict.is_none() {
            self.commit_draft_if_dirty("关闭前保存");
            if self.draft_dirty {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            }
        }

        if self.bulk_prompt(ctx) || self.guard_ui(ctx, frame) {
            return;
        }
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .filter_map(|f| f.path.clone())
                .collect()
        });
        if !dropped.is_empty() {
            self.start_import(dropped);
        }

        if !self.browser.open && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            if self.pending_consent_prompt.is_some() {
                self.pending_consent_prompt = None;
            } else if self.show_shortcuts {
                self.show_shortcuts = false;
            } else if self.show_snapshots_popover {
                self.show_snapshots_popover = false;
            } else if self.show_settings {
                self.show_settings = false;
                self.draft_key_input.clear();
            } else if self.show_export {
                self.show_export = false;
            } else if let Some(task) = &self.import_task {
                task.progress.stop();
            } else if self.canvas_tool != CanvasTool::Pan {
                self.canvas_tool = CanvasTool::Pan;
                self.crop_drag = None;
                self.dragging_spot = None;
                self.dragging_mask_handle = None;
            }
        }

        let modal_open = self.browser.open
            || self.show_settings
            || self.show_export
            || self.pending_consent_prompt.is_some()
            || self.show_shortcuts;

        // Momentary hold '\' for Before/Original view in Develop
        self.hold_original = self.view == ViewMode::Develop
            && !ctx.wants_keyboard_input()
            && !modal_open
            && ctx.input(|i| i.key_down(egui::Key::Backslash));

        if !ctx.wants_keyboard_input() && !modal_open {
            if self.view == ViewMode::Develop && ctx.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::S)) {
                self.save_copy(ctx, frame);
            }
            let mut apply_crop_now = false;
            let mut enter_crop_now = false;
            let mut enter_brush_now = false;
            let mut flag_set: Option<i8> = None;
            let mut star_set: Option<u8> = None;
            let mut color_toggle: Option<&'static str> = None;
            let mut vc_now = false;
            let mut select_all_now = false;
            let mut open_selected_dev = false;

            let mut switch_to_library = false;
            let mut switch_to_compare = false;
            ctx.input(|i| {
                // Shortcuts cheat-sheet: ? or Ctrl+/
                if (i.modifiers.shift && i.key_pressed(egui::Key::Questionmark))
                    || (i.modifiers.ctrl && i.key_pressed(egui::Key::Slash))
                    || (i.modifiers.shift && i.key_pressed(egui::Key::Slash))
                {
                    self.show_shortcuts = !self.show_shortcuts;
                }
                if i.key_pressed(egui::Key::G) && !i.modifiers.ctrl {
                    switch_to_library = true;
                }
                if i.key_pressed(egui::Key::C) && !i.modifiers.ctrl && !self.photos.is_empty() {
                    switch_to_compare = true;
                }
                if i.key_pressed(egui::Key::D) && !i.modifiers.ctrl && self.active_id.is_some() {
                    self.view = ViewMode::Develop;
                }
                if !i.modifiers.ctrl && i.key_pressed(egui::Key::P) {
                    flag_set = Some(1);
                }
                if !i.modifiers.ctrl && i.key_pressed(egui::Key::X) {
                    flag_set = Some(-1);
                }
                if !i.modifiers.ctrl && i.key_pressed(egui::Key::U) {
                    flag_set = Some(0);
                }
                // Standard Lightroom 0-5 Stars & 6-9 Color Labels (press same key to clear)
                if !i.modifiers.ctrl && !i.modifiers.alt {
                    if i.key_pressed(egui::Key::Num0) {
                        star_set = Some(0);
                    } else if i.key_pressed(egui::Key::Num1) {
                        star_set = Some(1);
                    } else if i.key_pressed(egui::Key::Num2) {
                        star_set = Some(2);
                    } else if i.key_pressed(egui::Key::Num3) {
                        star_set = Some(3);
                    } else if i.key_pressed(egui::Key::Num4) {
                        star_set = Some(4);
                    } else if i.key_pressed(egui::Key::Num5) {
                        star_set = Some(5);
                    } else if i.key_pressed(egui::Key::Num6) {
                        color_toggle = Some("red");
                    } else if i.key_pressed(egui::Key::Num7) {
                        color_toggle = Some("yellow");
                    } else if i.key_pressed(egui::Key::Num8) {
                        color_toggle = Some("green");
                    } else if i.key_pressed(egui::Key::Num9) {
                        color_toggle = Some("blue");
                    }
                }
                if i.modifiers.ctrl && i.key_pressed(egui::Key::J) {
                    vc_now = true;
                }
                if self.view == ViewMode::Library {
                    if i.modifiers.ctrl && i.key_pressed(egui::Key::A) {
                        select_all_now = true;
                    }
                    if i.key_pressed(egui::Key::Enter) && self.active_id.is_some() {
                        open_selected_dev = true;
                    }
                }
                if self.view == ViewMode::Develop {
                    if i.key_pressed(egui::Key::Tab) {
                        let any_open = self.show_inspector || self.show_filmstrip;
                        self.show_inspector = !any_open;
                        self.show_filmstrip = !any_open;
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::F) {
                        let any_open = self.show_inspector || self.show_filmstrip;
                        self.show_inspector = !any_open;
                        self.show_filmstrip = !any_open;
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::Y) {
                        self.compare_split = !self.compare_split;
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::J) {
                        self.show_clipping = !self.show_clipping;
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::R) {
                        if self.canvas_tool == CanvasTool::Crop {
                            self.canvas_tool = CanvasTool::Pan;
                        } else {
                            enter_crop_now = true;
                        }
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::W) {
                        self.canvas_tool = if self.canvas_tool == CanvasTool::WbDropper {
                            CanvasTool::Pan
                        } else {
                            CanvasTool::WbDropper
                        };
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::B) {
                        if self.canvas_tool == CanvasTool::Brush {
                            self.canvas_tool = CanvasTool::Pan;
                        } else {
                            enter_brush_now = true;
                        }
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::H) {
                        self.canvas_tool = if self.canvas_tool == CanvasTool::Heal {
                            CanvasTool::Pan
                        } else {
                            CanvasTool::Heal
                        };
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::E) {
                        self.canvas_tool = if self.canvas_tool == CanvasTool::Inpaint {
                            CanvasTool::Pan
                        } else {
                            CanvasTool::Inpaint
                        };
                    }
                    if !i.modifiers.ctrl && i.key_pressed(egui::Key::Q) {
                        self.canvas_tool = if self.canvas_tool == CanvasTool::AiRoi {
                            CanvasTool::Pan
                        } else {
                            CanvasTool::AiRoi
                        };
                    }
                    if i.key_pressed(egui::Key::OpenBracket) {
                        if self.canvas_tool == CanvasTool::Heal {
                            self.heal_radius = (self.heal_radius * 0.82).clamp(0.006, 0.14);
                        } else if self.canvas_tool == CanvasTool::Inpaint {
                            self.inpaint_radius = (self.inpaint_radius * 0.82).clamp(0.008, 0.20);
                        } else {
                            self.brush_radius = (self.brush_radius * 0.82).clamp(0.008, 0.25);
                        }
                    }
                    if i.key_pressed(egui::Key::CloseBracket) {
                        if self.canvas_tool == CanvasTool::Heal {
                            self.heal_radius = (self.heal_radius * 1.22).clamp(0.006, 0.14);
                        } else if self.canvas_tool == CanvasTool::Inpaint {
                            self.inpaint_radius = (self.inpaint_radius * 1.22).clamp(0.008, 0.20);
                        } else {
                            self.brush_radius = (self.brush_radius * 1.22).clamp(0.008, 0.25);
                        }
                    }
                    if self.canvas_tool == CanvasTool::Crop && i.key_pressed(egui::Key::Enter) {
                        apply_crop_now = true;
                    }
                }
            });

            if switch_to_library {
                self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
                if self.draft_dirty {
                    return;
                }
                self.view = ViewMode::Library;
                self.canvas_tool = CanvasTool::Pan;
            }
            if switch_to_compare {
                self.commit_draft_if_dirty_with_frame("手动调整", Some(frame));
                if self.draft_dirty {
                    return;
                }
                self.view = ViewMode::Compare;
                self.compare_native = false;
                self.compare_zoom = 1.0;
                self.compare_pan = [0.0, 0.0];
            }
            if select_all_now {
                self.selected_ids = self.visible_photos().iter().map(|p| p.id).collect();
                self.notify(ctx, format!("已全选 {} 张照片", self.selected_ids.len()));
            }
            if open_selected_dev && self.focus_visible() {
                if let Some(id) = self.active_id {
                    self.open_photo(id, frame, true);
                }
            }
            if let Some(st) = star_set {
                self.mark(ctx, bulk::Action::Stars(st));
            } else if let Some(fl) = flag_set {
                self.mark(ctx, bulk::Action::Flag(fl));
            } else if let Some(cl) = color_toggle {
                self.mark(ctx, bulk::Action::Color(cl.to_owned()));
            }
            if vc_now && self.focus_visible() {
                self.create_virtual_copy_active(ctx, frame);
            }
            if enter_crop_now {
                self.enter_crop_mode();
            }
            if apply_crop_now {
                self.apply_crop_draft(ctx, frame);
            }
            if enter_brush_now {
                if self.ensure_brush_layer() != usize::MAX {
                    self.canvas_tool = CanvasTool::Brush;
                } else {
                    self.notify(ctx, "最多同时启用 16 层蒙版");
                }
            }
            let (undo_k, redo_k, copy_k, paste_k, del_k, left_k, right_k) = ctx.input(|i| {
                (
                    i.modifiers.ctrl && i.key_pressed(egui::Key::Z) && !i.modifiers.shift,
                    i.modifiers.ctrl
                        && (i.key_pressed(egui::Key::Y)
                            || (i.key_pressed(egui::Key::Z) && i.modifiers.shift)),
                    i.modifiers.ctrl && i.key_pressed(egui::Key::C),
                    i.modifiers.ctrl && i.key_pressed(egui::Key::V),
                    self.view == ViewMode::Library && i.key_pressed(egui::Key::Delete),
                    (self.view == ViewMode::Develop || self.view == ViewMode::Library)
                        && i.key_pressed(egui::Key::ArrowLeft),
                    (self.view == ViewMode::Develop || self.view == ViewMode::Library)
                        && i.key_pressed(egui::Key::ArrowRight),
                )
            });
            if undo_k && self.focus_visible() {
                if let Some(id) = self.active_id {
                    self.commit_draft_if_dirty("手动调整");
                    if self.draft_dirty {
                        return;
                    }
                    self.last_ai_baseline = None;
                    if let Ok(p) = self.catalog.undo(id) {
                        self.draft = p.recipe.clone();
                        self.active_photo = Some(p);
                        self.hist_dirty = true;
                        self.sync_active_lut(frame);
                        self.reupload_inpainted_async(frame);
                        self.refresh_catalog();
                    }
                }
            }
            if redo_k && self.focus_visible() {
                if let Some(id) = self.active_id {
                    self.commit_draft_if_dirty("手动调整");
                    if self.draft_dirty {
                        return;
                    }
                    self.last_ai_baseline = None;
                    if let Ok(p) = self.catalog.redo(id) {
                        self.draft = p.recipe.clone();
                        self.active_photo = Some(p);
                        self.hist_dirty = true;
                        self.sync_active_lut(frame);
                        self.reupload_inpainted_async(frame);
                        self.refresh_catalog();
                    }
                }
            }
            if copy_k && self.focus_visible() {
                self.copy_active_recipe(ctx);
            }
            if paste_k && self.focus_visible() {
                self.paste_recipe_to_active(ctx, frame);
            }
            if del_k {
                self.remove_selected_from_catalog(ctx, frame);
            }
            if left_k {
                self.step_photo(-1, frame);
            }
            if right_k {
                self.step_photo(1, frame);
            }
        }

        // Top Header Bar (50px, pure darkroom chrome — no technical DX12 badge, responsive collision-safe layout)
        egui::TopBottomPanel::top("top_header")
            .exact_height(50.0)
            .frame(
                egui::Frame::NONE
                    .fill(BG_HEADER)
                    .stroke(Stroke::new(1.0_f32, LINE_DARK))
                    .inner_margin(Margin::symmetric(16, 0)),
            )
            .show(ctx, |ui| {
                let full_rect = ui.max_rect();
                let compact = full_rect.width() < 1120.0;
                ui.horizontal_centered(|ui| {
                    let (logo_r, _) = ui.allocate_exact_size(Vec2::splat(22.0), Sense::hover());
                    paint_icon(ui.painter(), logo_r, Icon::Aperture, ACCENT);
                    ui.add_space(4.0);
                    ui.label(
                        egui::RichText::new("PortraitLab")
                            .font(bold_font(FONT_LG))
                            .color(INK),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        let can_export = !self.photos.is_empty() && self.export_rx.is_none();
                        if primary_button(ui, Some(Icon::Download), "导出", can_export).clicked() {
                            self.commit_draft_if_dirty("导出前保存");
                            if !self.draft_dirty {
                                self.export_scope=if self.view==ViewMode::Develop {ExportScope::Current} else {ExportScope::Selected};
                                self.guard.preflight=None;
                                self.show_export=true;
                            }
                        }
                        if self.view == ViewMode::Develop
                            && ui.add_enabled_ui(
                                can_export && self.active_decoded.is_some() && !self.decoding,
                                |ui| ghost_button(ui, None, "保存副本", false)
                                    .on_hover_text("保存当前照片的全尺寸 JPEG 副本，不覆盖已有文件 (Ctrl+S)")
                                    .clicked()
                            ).inner
                        {
                            self.save_copy(ctx, frame);
                        }
                        if icon_button(
                            ui,
                            Icon::Settings,
                            "AI 引擎与偏好设置",
                            self.show_settings,
                            true,
                        )
                        .clicked()
                        {
                            self.open_settings();
                        }
                        if icon_button(
                            ui,
                            Icon::Keyboard,
                            "快捷键指南 (?)",
                            self.show_shortcuts,
                            true,
                        )
                        .clicked()
                        {
                            self.show_shortcuts = !self.show_shortcuts;
                        }
                        if self.view == ViewMode::Develop {
                            if icon_button(
                                ui,
                                Icon::PanelRight,
                                "显示/隐藏右侧面板 (Tab)",
                                self.show_inspector,
                                true,
                            )
                            .clicked()
                            {
                                self.show_inspector = !self.show_inspector;
                            }
                            if icon_button(
                                ui,
                                Icon::Filmstrip,
                                "显示/隐藏底部胶片带",
                                self.show_filmstrip,
                                true,
                            )
                            .clicked()
                            {
                                self.show_filmstrip = !self.show_filmstrip;
                            }
                            if icon_button(
                                ui,
                                Icon::History,
                                "命名版本快照",
                                self.show_snapshots_popover,
                                self.active_id.is_some(),
                            )
                            .clicked()
                            {
                                self.show_snapshots_popover = !self.show_snapshots_popover;
                            }
                            if let Some(id) = self.active_id {
                                let (can_undo, can_redo) = self.undo_redo_cache;
                                if icon_button(ui, Icon::Redo, "重做 (Ctrl+Y)", false, can_redo)
                                    .clicked()
                                {
                                    self.commit_draft_if_dirty("手动调整"); if self.draft_dirty {return;}
                                    self.last_ai_baseline = None;
                                    if let Ok(p) = self.catalog.redo(id) {
                                        self.draft = p.recipe.clone();
                                        self.active_photo = Some(p);
                                        self.hist_dirty = true;
                                        self.sync_active_lut(frame);
                                        self.reupload_inpainted_async(frame);
                                        self.refresh_catalog();
                                    }
                                }
                                if icon_button(
                                    ui,
                                    Icon::Undo,
                                    "撤销 (Ctrl+Z)",
                                    false,
                                    can_undo || self.draft_dirty,
                                )
                                .clicked()
                                {
                                    self.commit_draft_if_dirty("手动调整"); if self.draft_dirty {return;}
                                    self.last_ai_baseline = None;
                                    if let Ok(p) = self.catalog.undo(id) {
                                        self.draft = p.recipe.clone();
                                        self.active_photo = Some(p);
                                        self.hist_dirty = true;
                                        self.sync_active_lut(frame);
                                        self.reupload_inpainted_async(frame);
                                        self.refresh_catalog();
                                    }
                                }
                            }
                        }
                        // Global batch-undo entry (always accessible from Library & Develop, even in compact width!)
                        if self.ai_rx.is_none() && self.bulk.running.is_none() && self.bulk.count > 0 {
                            let label = format!("撤销批次 · {} 张",self.bulk.count);
                            let clicked = if compact {
                                let mut undo = false;
                                ui.menu_button(format!("批次 · {}", self.bulk.count), |ui| {
                                    if ui.button(&label).clicked() {
                                        undo = true;
                                        ui.close_menu();
                                    }
                                });
                                undo
                            } else {
                                ghost_button(ui, Some(Icon::Undo), &label, false).clicked()
                            };
                            if clicked { self.undo_last_batch(ctx, frame); }
                        }

                        // Live progress capsule with per-task cancel button
                        let (task_label, active_cancel) = if let Some(job)=&self.bulk.running {
                            (Some("批量写入"),Some(&job.stop))
                        } else if self.export_rx.is_some() {
                            (Some("导出"), self.export_cancel.as_ref())
                        } else if let Some(task)=&self.series{
                            (Some("组照处理"),Some(&task.cancel))
                        } else if self.cull_rx.is_some() {
                            (Some("选片"), self.cull_cancel.as_ref())
                        } else {
                            (None, None)
                        };
                        if let Some(lbl) = task_label {
                            let (done, total) = self
                                .task_progress
                                .lock()
                                .map(|g| *g)
                                .unwrap_or((0, 0));
                            egui::Frame::NONE
                                .fill(BG_CARD)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(8, 3))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 5.0;
                                        ui.spinner();
                                        let txt = if total > 0 {
                                            format!("{lbl} {done}/{total}")
                                        } else {
                                            format!("{lbl}中…")
                                        };
                                        ui.label(
                                            egui::RichText::new(txt)
                                                .font(FontId::monospace(FONT_XS))
                                                .color(INK),
                                        );
                                        if let Some(c) = active_cancel {
                                            if icon_button(ui, Icon::Close, "取消任务", false, true)
                                                .clicked()
                                            {
                                                c.store(true, Ordering::Relaxed);
                                            }
                                        }
                                    });
                                });
                        }
                    });
                });

                // Center navigation tabs (responsive positioning so it never overlaps left/right)
                let nav_w = 246.0;
                let nav_x = if compact {
                    (full_rect.left() + 148.0).min(full_rect.center().x - nav_w * 0.5)
                } else {
                    full_rect.center().x - nav_w * 0.5
                };
                let nav_rect = Rect::from_min_size(
                    Pos2::new(nav_x, full_rect.center().y - 21.0),
                    Vec2::new(nav_w, 42.0),
                );
                ui.allocate_new_ui(egui::UiBuilder::new().max_rect(nav_rect), |ui| {
                    ui.horizontal_centered(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if nav_tab(ui, Icon::Grid, "图库", self.view == ViewMode::Library, true)
                            .on_hover_text("图库网格 (G)")
                            .clicked()
                        {
                            self.commit_draft_if_dirty_with_frame("手动调整", Some(frame)); if self.draft_dirty {return;}
                            self.view = ViewMode::Library;
                        }
                        if nav_tab(
                            ui,
                            Icon::Compare,
                            "对比",
                            self.view == ViewMode::Compare,
                            !self.photos.is_empty(),
                        )
                        .on_hover_text("按住 Ctrl 选择 2–4 张后同步对比 (C)")
                        .clicked()
                        {
                            self.commit_draft_if_dirty_with_frame("手动调整", Some(frame)); if self.draft_dirty {return;}
                            self.view = ViewMode::Compare;
                        }
                        if nav_tab(
                            ui,
                            Icon::Sliders,
                            "修图",
                            self.view == ViewMode::Develop,
                            self.active_id.is_some(),
                        )
                        .on_hover_text("修图 (D)")
                        .clicked()
                        {
                            if let Some(id) = self.active_id {
                                if self.active_decoded.is_none() && !self.decoding {
                                    self.open_photo(id, frame, true);
                                } else {
                                    self.view = ViewMode::Develop;
                                }
                            }
                        }
                    });
                });
            });

        // Main Workspace
        if let Some(task) = &self.import_task {
            egui::TopBottomPanel::top("import_status")
                .exact_height(38.0)
                .frame(
                    egui::Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(Margin::symmetric(16, 0)),
                )
                .show(ctx, |ui| {
                    ui.horizontal_centered(|ui| {
                        let scanned = task.progress.scanned.load(Ordering::Relaxed);
                        let indexed = task.progress.indexed.load(Ordering::Acquire);
                        ui.spinner();
                        ui.label(format!(
                            "正在建立索引 · 已扫描 {scanned} 张，新增或更新 {indexed} 张"
                        ));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if task.progress.stopped() {
                                ui.label("正在停止…");
                            } else if ghost_button(ui, Some(Icon::Close), "取消导入 (Esc)", false)
                                .clicked()
                            {
                                task.progress.stop();
                                ctx.request_repaint();
                            }
                        });
                    });
                });
        }

        if self.view!=ViewMode::Develop || !self.show_filmstrip {self.develop.locate=true;}
        if self.view!=ViewMode::Develop {self.develop.view_turn=0;}
        match self.view {
            ViewMode::Library => self.show_library(ctx, frame),
            ViewMode::Compare => self.show_compare_view(ctx, frame),
            ViewMode::Develop => {
                if self.active_decoded.is_none()
                    && !self.decoding
                    && self.active_decode_error.is_none()
                {
                    if let Some(id) = self.active_id {
                        self.open_photo(id, frame, true);
                    }
                }
                self.hist_dirty |= self.develop.scope_person != self.active_person;
                self.update_histogram(ctx, frame, false);
                self.develop.portrait_open=false;
                panels::show_develop(self, ctx, frame);
                if !self.decoding && self.active_decoded.is_some() {
                    let g = &self.preview_recipe().geometry;
                    if self.preview_models().map_bits() != self.develop.requested_maps
                        || (g.turn, g.flip_h, g.flip_v) != self.develop.requested_orientation
                    {
                        self.reupload_inpainted_async(frame);
                    }
                }
            }
        }

        if self.show_snapshots_popover && self.view == ViewMode::Develop {
            self.show_snapshots_modal(ctx, frame);
        }
        if self.show_settings {
            self.show_settings_modal(ctx, frame);
        }
        if self.show_export {
            self.show_export_modal(ctx);
        }
        if self.pending_consent_prompt.is_some() {
            self.show_consent_modal(ctx);
        }
        if self.show_shortcuts {
            self.show_shortcuts_modal(ctx);
        }

        self.flush_session(ctx);
        if self.browser.open {
            self.session_browser(ctx, frame);
        }

        // Jobs may start while rendering a panel. Keep polling even after the last mouse event.
        if self.ai_rx.is_some()
            || self.import_task.is_some()
            || self.library_rx.is_some()
            || self.bulk.running.is_some()
            || self.export_rx.is_some()
            || self.cull_rx.is_some()
            || self.probe_rx.is_some()
            || self.models_rx.is_some()
            || (self.show_settings && self.model_fetch_at.is_some())
            || self.decoding
            || self.series.is_some()
            || self.model_task.is_some() || self.model_scan.is_some()
            || self.inpaint_busy
            || !self.thumb_loading.is_empty()
            || !self.compare_hires_loading.is_empty()
        {
            ctx.request_repaint_after(std::time::Duration::from_millis(35));
        }
        // Interactive Toast with optional "Open Export Folder" button
        if let Some((msg, until, dir_opt)) = self.toast.clone() {
            if ctx.input(|i| i.time) < until {
                egui::Area::new(egui::Id::new("toast_area"))
                    .anchor(
                        if self.view==ViewMode::Develop {egui::Align2::LEFT_TOP} else {egui::Align2::CENTER_BOTTOM},
                        if self.view==ViewMode::Develop {[14.,66.]} else {[0.,-28.]},
                    )
                    .order(egui::Order::Foreground)
                    .show(ctx, |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(28, 28, 28, 245))
                            .stroke(Stroke::new(1.0_f32, LINE))
                            .corner_radius(CornerRadius::same(8))
                            .inner_margin(Margin::symmetric(14, 8))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(egui::RichText::new(msg).size(FONT_SM).color(INK));
                                    if let Some(dir) = dir_opt {
                                        ui.add_space(6.0);
                                        if ghost_button(ui, Some(Icon::Folder), "打开目录", true)
                                            .clicked()
                                        {
                                            open_in_explorer(&dir);
                                            self.toast = None;
                                        }
                                    }
                                });
                            });
                    });
            } else {
                self.toast = None;
            }
        }
    }
}

impl PortraitApp {
    fn show_library(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        // Pure Navigation Left Sidebar (resizable 190..280px, default 216px)
        egui::SidePanel::left("folders_panel")
            .resizable(true)
            .default_width(216.0)
            .width_range(190.0..=280.0)
            .frame(
                egui::Frame::NONE
                    .fill(BG_SIDEBAR)
                    .stroke(Stroke::new(1.0_f32, LINE_DARK))
                    .inner_margin(Margin::symmetric(12, 14)),
            )
            .show(ctx, |ui| {
                // Single clean Import row (Folder primary + File icon)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    if primary_button(ui, Some(Icon::FolderPlus), "导入文件夹", self.import_task.is_none())
                        .on_hover_text("仅索引原路径，浏览时按需生成缩略图，不复制原片")
                        .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.start_import(vec![dir]);
                        }
                    }
                    if icon_button(ui, Icon::ImagePlus, "导入单张或多张图片", false, self.import_task.is_none()).clicked()
                    {
                        if let Some(files) = rfd::FileDialog::new()
                            .add_filter(
                                "图片与 RAW",
                                &[
                                    "jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "dng",
                                    "cr3", "cr2", "nef", "arw", "raf", "orf", "rw2", "pef", "srw",
                                ],
                            )
                            .pick_files()
                        {
                            self.start_import(files);
                        }
                    }
                });

                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new("快捷视图")
                        .font(bold_font(FONT_XS))
                        .color(MUTED),
                );
                ui.add_space(6.0);

                let total_cnt = self.photos.len();
                let pick_cnt = self.picked_count;
                let edited_cnt = self.edited_count;

                if sidebar_row(
                    ui,
                    Icon::Grid,
                    "全部照片",
                    &total_cnt.to_string(),
                    self.folder_filter.is_empty()
                        && self.flag_filter == 0
                        && self.state_filter.is_empty(),
                )
                .clicked()
                {
                    self.folder_filter.clear();
                    self.flag_filter = 0;
                    self.state_filter.clear();
                }
                if sidebar_row(
                    ui,
                    Icon::Check,
                    "留用精选",
                    &pick_cnt.to_string(),
                    self.flag_filter == 1 && self.folder_filter.is_empty(),
                )
                .clicked()
                {
                    self.folder_filter.clear();
                    self.flag_filter = 1;
                    self.state_filter.clear();
                }
                if sidebar_row(
                    ui,
                    Icon::Sliders,
                    "已编辑",
                    &edited_cnt.to_string(),
                    self.state_filter == "已修" && self.folder_filter.is_empty(),
                )
                .clicked()
                {
                    self.folder_filter.clear();
                    self.flag_filter = 0;
                    self.state_filter = "已修".into();
                }

                ui.add_space(14.0);
                ui.label(
                    egui::RichText::new("本地目录")
                        .font(bold_font(FONT_XS))
                        .color(MUTED),
                );
                ui.add_space(6.0);

                let footer = if self.folder_filter.is_empty() {
                    0.0
                } else {
                    48.0
                };
                egui::ScrollArea::vertical()
                    .max_height((ui.available_height() - footer).max(32.0))
                    .auto_shrink([false, false])
                    .show_rows(ui, 32.0, self.folders.len(), |ui, range| {
                        for f in &self.folders[range] {
                            let short = Path::new(&f.folder)
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or(&f.folder);
                            let badge = format!("{}/{}", f.edited, f.total);
                            if sidebar_row(
                                ui,
                                Icon::Folder,
                                short,
                                &badge,
                                self.folder_filter.eq_ignore_ascii_case(&f.folder),
                            )
                            .on_hover_text(&f.folder)
                            .clicked()
                            {
                                self.folder_filter = f.folder.clone();
                            }
                        }
                    });

                if !self.folder_filter.is_empty() {
                    ui.add_space(10.0);
                    if ghost_button(ui, Some(Icon::Folder), "重新定位目录…", false)
                        .on_hover_text("原图目录移动后重新关联，保留所有调色与历史")
                        .clicked()
                    {
                        if let Some(new_dir) = rfd::FileDialog::new().pick_folder() {
                            match self.catalog.relink_folder(&self.folder_filter, &new_dir) {
                                Ok(n) => {
                                    self.decode_lru.clear();
                                    self.folder_filter = new_dir.to_string_lossy().to_string();
                                    self.refresh_catalog();
                                    self.notify(ctx, format!("已重新关联 {n} 张照片"));
                                }
                                Err(e) => self.notify(ctx, format!("重定位失败: {e}")),
                            }
                        }
                    }
                }
            });

        // Central Library Area: Clean top Filter & Batch Bar + Photo Grid
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_STAGE).inner_margin(Margin::same(0)))
            .show(ctx, |ui| {
                // Wrap filters and actions as the viewport narrows.
                if !self.photos.is_empty() {
                    egui::Frame::NONE
                        .fill(BG_HEADER)
                        .stroke(Stroke::new(1.0_f32, LINE_DARK))
                        .inner_margin(Margin::symmetric(16, 7))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            let search_width = (ui.available_width() - 590.0).clamp(96.0,142.0);
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(8.0, 5.0);

                                // Search + Semantic toggle
                                egui::Frame::NONE
                                    .fill(BG_INPUT)
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(Margin::symmetric(8, 3))
                                    .show(ui, |ui| {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 5.0;
                                            let (ir, _) = ui
                                                .allocate_exact_size(Vec2::splat(13.0), Sense::hover());
                                            paint_icon(ui.painter(), ir, Icon::Search, MUTED);
                                            ui.add(
                                                egui::TextEdit::singleline(&mut self.search_query)
                                                    .frame(false)
                                                    .desired_width(search_width)
                                                    .hint_text(if self.semantic_search {
                                                        "语义搜：日落/逆光人像…"
                                                    } else {
                                                        "搜索文件名或标签…"
                                                    }),
                                            );
                                            if !self.search_query.is_empty()
                                                && icon_button(
                                                    ui,
                                                    Icon::Close,
                                                    "清空搜索",
                                                    false,
                                                    true,
                                                )
                                                .clicked()
                                            {
                                                self.search_query.clear();
                                            }
                                            if ghost_button(ui, None, "语义", self.semantic_search)
                                                .on_hover_text("按名称和标签搜索。建立视觉索引后可按视觉特征搜索，如日落、人像、夜景。")
                                                .clicked()
                                            {
                                                self.semantic_search = !self.semantic_search;
                                            }
                                        });
                                    });

                                // Flag segmented
                                let cur_fl = match self.flag_filter {
                                    1 => 1,
                                    -1 => 2,
                                    _ => 0,
                                };
                                if let Some(pick) = segmented_control(
                                    ui,
                                    &[(None, "全部"), (None, "留用"), (None, "淘汰")],
                                    cur_fl,
                                ) {
                                    self.flag_filter = match pick {
                                        1 => 1,
                                        2 => -1,
                                        _ => 0,
                                    };
                                }

                                // Star filter
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 1.0;
                                    for s in 1..=5u8 {
                                        let on = self.star_filter >= s;
                                        let (sr, sresp) =
                                            ui.allocate_exact_size(Vec2::splat(24.0), Sense::click());
                                        icons::focus_ring(ui,&sresp);
                                        paint_icon(
                                            ui.painter(),
                                            sr.shrink(4.0),
                                            if on { Icon::StarFilled } else { Icon::StarOutline },
                                            if on { WARN } else { MUTED },
                                        );
                                        if sresp
                                            .on_hover_text(format!("筛选 {s} 星及以上"))
                                            .clicked()
                                        {
                                            self.star_filter =
                                                if self.star_filter == s { 0 } else { s };
                                        }
                                    }
                                });

                                // Color label dots
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    for (k, col, tip) in [
                                        ("red", Color32::from_rgb(218, 86, 86), "红色标"),
                                        ("yellow", Color32::from_rgb(226, 190, 78), "黄色标"),
                                        ("green", Color32::from_rgb(92, 186, 112), "绿色标"),
                                        ("blue", Color32::from_rgb(90, 148, 224), "蓝色标"),
                                    ] {
                                        let on = self.color_filter == k;
                                        let (r, resp) =
                                            ui.allocate_exact_size(Vec2::splat(16.0), Sense::click());
                                        ui.painter().circle_filled(
                                            r.center(),
                                            if on { 5.5 } else { 4.2 },
                                            col,
                                        );
                                        if on {
                                            ui.painter().circle_stroke(
                                                r.center(),
                                                7.0,
                                                Stroke::new(1.3_f32, INK),
                                            );
                                        }
                                        if resp.on_hover_text(tip).clicked() {
                                            self.color_filter =
                                                if on { String::new() } else { k.into() };
                                        }
                                    }
                                });

                                // State dropdown
                                let st_lbl = if self.state_filter.is_empty() {
                                    "状态: 全部"
                                } else {
                                    &self.state_filter
                                };
                                egui::ComboBox::from_id_salt("lib_state_cb")
                                    .width(86.0)
                                    .selected_text(st_lbl)
                                    .show_ui(ui, |ui| {
                                        for (k, lbl) in [
                                            ("", "全部状态"),
                                            ("已修", "已编辑"),
                                            ("已确认", "已确认"),
                                            ("跳过", "已跳过"),
                                        ] {
                                            if ui
                                                .selectable_label(self.state_filter == k, lbl)
                                                .clicked()
                                            {
                                                self.state_filter = k.into();
                                            }
                                        }
                                    });

                                // Sort dropdown + direction toggle
                                let sort_lbl = match self.lib_sort {
                                    LibrarySort::Name => "名称",
                                    LibrarySort::Time => "时间",
                                    LibrarySort::Stars => "星级",
                                    LibrarySort::Edited => "已修",
                                };
                                egui::ComboBox::from_id_salt("lib_sort_cb")
                                    .width(68.0)
                                    .selected_text(format!(
                                        "{sort_lbl} {}",
                                        if self.lib_sort_desc { "↓" } else { "↑" }
                                    ))
                                    .show_ui(ui, |ui| {
                                        for (mode, lbl) in [
                                            (LibrarySort::Name, "按名称"),
                                            (LibrarySort::Time, "按时间"),
                                            (LibrarySort::Stars, "按星级"),
                                            (LibrarySort::Edited, "按编辑状态"),
                                        ] {
                                            if ui
                                                .selectable_label(self.lib_sort == mode, lbl)
                                                .clicked()
                                            {
                                                if self.lib_sort == mode {
                                                    self.lib_sort_desc = !self.lib_sort_desc;
                                                } else {
                                                    self.lib_sort = mode;
                                                    self.lib_sort_desc = matches!(
                                                        mode,
                                                        LibrarySort::Time
                                                            | LibrarySort::Stars
                                                            | LibrarySort::Edited
                                                    );
                                                }
                                            }
                                        }
                                    });

                                if self.has_active_filters()
                                    && ghost_button(ui, Some(Icon::Reset), "重置筛选", false)
                                        .clicked()
                                {
                                    self.clear_library_filters();
                                }

                            });
                            ui.horizontal_wrapped(|ui| {
                                        ui.spacing_mut().item_spacing.x = 6.0;
                                        if ghost_button(
                                            ui,
                                            Some(Icon::AutoWand),
                                            if self.cull_rx.is_some() {
                                                "选片中…"
                                            } else {
                                                "智能选片"
                                            },
                                            false,
                                        )
                                        .on_hover_text(
                                                "生成清晰度、曝光与连拍建议。不会更改人工旗标",
                                        )
                                        .clicked()
                                        {
                                            self.start_ai_culling(false);
                                        }
                                    ui.menu_button("选片与索引",|ui|{
                                        if ui.button("仅建立视觉搜索索引").clicked(){self.start_ai_culling(true);ui.close_menu();}
                                        for (apply,label) in [(true,"应用可见建议 · 保留星级和人工旗标"),(false,"撤销上次应用的选片建议")]{
                                            if ui.button(label).clicked(){
                                                let visible:Vec<_>=self.visible_photos().iter().map(|p|p.id).collect();
                                                match self.catalog.apply_suggestions(apply.then_some(visible.as_slice())){
                                                    Ok(n)=>{self.refresh_catalog();self.notify(ctx,format!("已更新 {n} 张照片的旗标"));},
                                                    Err(e)=>self.notify(ctx,e.to_string())
                                                }
                                                ui.close_menu();
                                            }
                                        }
                                    });
                                        let current = self.visible_photos();
                                        let selected = current.iter().filter(|p|self.selected_ids.contains(&p.id)).count();
                                        if selected > 0 {
                                            if icon_button(
                                                ui,
                                                Icon::Trash,
                                                &format!(
                                                    "从图库移除已选 ({}) (Delete)",
                                                    selected
                                                ),
                                                false,
                                                true,
                                            )
                                            .clicked()
                                            {
                                                self.remove_selected_from_catalog(ctx, frame);
                                            }
                                            if selected>1{
                                                ui.menu_button("组照",|ui|self.series_menu(ctx,ui,frame));
                                            }
                                            if selected > 1
                                                && self.active_id.is_some_and(|id| self.selected_ids.contains(&id) && current.iter().any(|p|p.id==id))
                                                && ghost_button(
                                                    ui,
                                                    Some(Icon::Sync),
                                                    &format!(
                                                        "同步到 {} 张",
                                                        selected - 1
                                                    ),
                                                    true,
                                                )
                                                .on_hover_text("将当前主选照片的调色配方同步到所有已选照片")
                                                .clicked()
                                            {
                                                self.batch_sync_selected(ctx);
                                            }
                                        }

                            });
                        });
                }

                // Grid Content Area
                egui::Frame::NONE
                    .fill(BG_STAGE)
                    .inner_margin(Margin::same(16))
                    .show(ui, |ui| {
                        let visible = self.visible_photos();

                        // Distinct Empty Catalog vs Zero Filter Match states!
                        if self.photos.is_empty() {
                            let center = ui.max_rect().center();
                            let hero = Rect::from_center_size(center, Vec2::new(460.0, 240.0));
                            ui.painter().rect_filled(hero, CornerRadius::same(10), BG_HEADER);
                            ui.painter().rect_stroke(
                                hero,
                                CornerRadius::same(10),
                                Stroke::new(1.0_f32, LINE_SUBTLE),
                                egui::StrokeKind::Inside,
                            );
                            ui.allocate_new_ui(
                                egui::UiBuilder::new().max_rect(hero.shrink(28.0)),
                                |ui| {
                                    ui.vertical_centered(|ui| {
                                        let (ir, _) = ui
                                            .allocate_exact_size(Vec2::splat(44.0), Sense::hover());
                                        paint_icon(ui.painter(), ir, Icon::Aperture, ACCENT);
                                        ui.add_space(12.0);
                                        ui.label(
                                            egui::RichText::new("导入照片文件夹，开始修图")
                                                .font(bold_font(16.0))
                                                .color(INK),
                                        );
                                        ui.add_space(6.0);
                                        ui.label(
                                            egui::RichText::new(
                                                "直接拖拽文件夹或图片到窗口 · 支持 RAW (CR3/ARW/NEF/RAF/DNG) 与常见图片格式",
                                            )
                                            .size(FONT_SM)
                                            .color(MUTED),
                                        );
                                        ui.add_space(20.0);
                                        ui.allocate_ui_with_layout(
                                            Vec2::new(250.0, 32.0),
                                            egui::Layout::left_to_right(egui::Align::Center),
                                            |ui| {
                                                if primary_button(
                                                    ui,
                                                    Some(Icon::FolderPlus),
                                                    "导入文件夹",
                                                    self.import_task.is_none(),
                                                )
                                                .clicked()
                                                {
                                                    if let Some(dir) =
                                                        rfd::FileDialog::new().pick_folder()
                                                    {
                                                        self.start_import(vec![dir]);
                                                    }
                                                }
                                                ui.add_space(8.0);
                                                if ghost_button(
                                                    ui,
                                                    Some(Icon::Settings),
                                                    "配置 AI 模型",
                                                    false,
                                                )
                                                .clicked()
                                                {
                                                    self.open_settings();
                                                }
                                            },
                                        );
                                    });
                                },
                            );
                            return;
                        }

                        if visible.is_empty() {
                            let center = ui.max_rect().center();
                            let card = Rect::from_center_size(center, Vec2::new(360.0, 150.0));
                            ui.painter().rect_filled(card, CornerRadius::same(10), BG_HEADER);
                            ui.allocate_new_ui(
                                egui::UiBuilder::new().max_rect(card.shrink(24.0)),
                                |ui| {
                                    ui.vertical_centered(|ui| {
                                        ui.label(
                                            egui::RichText::new("当前筛选条件下没有匹配的照片")
                                                .font(bold_font(FONT_MD))
                                                .color(INK),
                                        );
                                        ui.add_space(6.0);
                                        ui.label(
                                            egui::RichText::new(format!(
                                                "图库共有 {} 张照片，尝试放宽星级、旗标或搜索条件",
                                                self.photos.len()
                                            ))
                                            .size(FONT_SM)
                                            .color(MUTED),
                                        );
                                        ui.add_space(14.0);
                                        if primary_button(
                                            ui,
                                            Some(Icon::Reset),
                                            "清除全部筛选",
                                            true,
                                        )
                                        .clicked()
                                        {
                                            self.clear_library_filters();
                                        }
                                    });
                                },
                            );
                            return;
                        }

                        // Each cell owns its image and caption. The row layout only places cells.
                        let gap = 8.0f32;
                        let avail_w = ui.available_width().max(120.0);
                        let cols = (((avail_w + gap) / (188.0 + gap)).floor() as usize).max(1);
                        let card_w = ((avail_w + gap) / cols as f32 - gap).floor();
                        let card_h = (card_w * 0.78).round() + 32.0;
                        let rows_count = visible.len().div_ceil(cols);

                        let mut clicked_id = None;
                        let mut double_clicked_id = None;
                        let mut ctx_action: Option<(i64, &'static str)> = None;
                        let ctrl = ui.input(|i| i.modifiers.ctrl);
                        let shift = ui.input(|i| i.modifiers.shift);

                        ui.spacing_mut().item_spacing.y = gap;
                        egui::ScrollArea::vertical().show_rows(
                            ui,
                            card_h,
                            rows_count,
                            |ui, row_range| {
                                for r in row_range {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = gap;
                                        for c in 0..cols {
                                            let idx = r * cols + c;
                                            if idx >= visible.len() {
                                                break;
                                            }
                                            let photo = &visible[idx];
                                            let is_sel = self.selected_ids.contains(&photo.id);
                                            let is_act = self.active_id == Some(photo.id);
                                            let stroke = if is_act {
                                                Stroke::new(2.0_f32, ACCENT)
                                            } else if is_sel {
                                                Stroke::new(1.5_f32, Color32::from_rgb(138, 138, 138))
                                            } else {
                                                Stroke::NONE
                                            };
                                            let (cell, resp) = ui.allocate_exact_size(
                                                Vec2::new(card_w, card_h), Sense::click(),
                                            );
                                            ui.painter().rect_filled(cell, 5.0, if resp.hovered() { BG_CARD } else { BG_HEADER });
                                            ui.painter().rect_stroke(cell, 5.0, stroke, egui::StrokeKind::Inside);
                                            let img_rect = Rect::from_min_max(
                                                cell.min + Vec2::splat(4.0),
                                                cell.max - Vec2::new(4.0, 28.0),
                                            );
                                            ui.painter().rect_filled(
                                                img_rect,
                                                CornerRadius::same(4),
                                                BG_STAGE,
                                            );
                                            if ui.is_rect_visible(img_rect) {
                                                if let Some(tex) = self.get_or_queue_thumb_for(photo) {
                                                    draw_contained_thumb(ui, img_rect, tex, 3);
                                                } else if self.failed_thumbs.contains(&self.thumb_key(photo)) {
                                                    ui.painter().text(
                                                        img_rect.center(), egui::Align2::CENTER_CENTER,
                                                        "无预览 · 双击修图", FontId::proportional(FONT_SM), MUTED,
                                                    );
                                                } else if photo.edited {
                                                    ui.painter().text(img_rect.center(), egui::Align2::CENTER_CENTER,
                                                        "生成编辑预览…", FontId::proportional(FONT_SM), INK_SUB);
                                                }
                                            }
                                            // Flag / Color / Cull score subtle overlay
                                            if photo.flag != 0 {
                                                let (ftxt, fcol) = if photo.flag > 0 {
                                                    ("留", OK)
                                                } else {
                                                    ("汰", ERR)
                                                };
                                                let br = Rect::from_min_size(
                                                    img_rect.min + Vec2::new(4.0, 4.0),
                                                    Vec2::new(18.0, 16.0),
                                                );
                                                ui.painter().rect_filled(
                                                    br,
                                                    CornerRadius::same(4),
                                                    Color32::from_rgba_unmultiplied(
                                                        16, 16, 16, 215,
                                                    ),
                                                );
                                                ui.painter().text(
                                                    br.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    ftxt,
                                                    FontId::proportional(FONT_XS),
                                                    fcol,
                                                );
                                            }
                                            if !photo.color_label.is_empty() {
                                                let ccol = match photo.color_label.as_str() {
                                                    "red" => Color32::from_rgb(218, 86, 86),
                                                    "yellow" => {
                                                        Color32::from_rgb(226, 190, 78)
                                                    }
                                                    "green" => {
                                                        Color32::from_rgb(92, 186, 112)
                                                    }
                                                    "blue" => {
                                                        Color32::from_rgb(90, 148, 224)
                                                    }
                                                    _ => ACCENT,
                                                };
                                                let cx = img_rect.left()
                                                    + if photo.flag != 0 {
                                                        30.0
                                                    } else {
                                                        11.0
                                                    };
                                                ui.painter().circle_filled(
                                                    Pos2::new(cx, img_rect.top() + 12.0),
                                                    4.2,
                                                    ccol,
                                                );
                                            }
                                            if photo.cull_score > 0.5 {
                                                let sr = Rect::from_min_size(
                                                    Pos2::new(
                                                        img_rect.right() - 28.0,
                                                        img_rect.top() + 4.0,
                                                    ),
                                                    Vec2::new(24.0, 16.0),
                                                );
                                                ui.painter().rect_filled(
                                                    sr,
                                                    CornerRadius::same(4),
                                                    Color32::from_rgba_unmultiplied(
                                                        16, 16, 16, 215,
                                                    ),
                                                );
                                                ui.painter().text(
                                                    sr.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    format!("{:.0}", photo.cull_score),
                                                    FontId::monospace(FONT_XS),
                                                    INK_SUB,
                                                );
                                            }
                                            let name = truncate_to_width(
                                                ui.painter(), &photo.name, FontId::proportional(FONT_SM), card_w - 16.0,
                                            );
                                            ui.painter().text(
                                                Pos2::new(cell.center().x, cell.bottom() - 14.0),
                                                egui::Align2::CENTER_CENTER, name, FontId::proportional(FONT_SM),
                                                if is_act { INK } else { INK_SUB },
                                            );
                                            let mut tags = Vec::new();
                                            if photo.raw { tags.push("RAW".to_owned()); }
                                            if photo.edited { tags.push("已修".to_owned()); }
                                            if photo.stars > 0 { tags.push(format!("{} 星", photo.stars)); }
                                            if !photo.state.is_empty() { tags.push(photo.state.clone()); }
                                            if !photo.review.is_empty() { tags.push("待复核".to_owned()); }
                                            if !tags.is_empty() {
                                                let font = FontId::proportional(FONT_XS);
                                                let label = truncate_to_width(ui.painter(), &tags.join("  "), font.clone(), img_rect.width()-16.0);
                                                let galley = ui.painter().layout_no_wrap(label, font, Color32::WHITE);
                                                let pos = img_rect.left_bottom() + Vec2::new(7.0, -galley.size().y-5.0);
                                                ui.painter().rect_filled(Rect::from_min_size(pos,galley.size()).expand2(Vec2::new(4.0,2.0)), 3.0, Color32::from_black_alpha(180));
                                                ui.painter().galley(pos, galley, Color32::WHITE);
                                            }
                                            let resp = resp.on_hover_text(if photo.review.is_empty() {
                                                photo.name.clone()
                                            } else { format!("{}\n{}",photo.name,photo.review) });

                                            // Right-click context menu on every photo card
                                            let pid = photo.id;
                                            let has_clip = self.clipboard_recipe.is_some();
                                            let multi = self.selected_ids.len() > 1;
                                            resp.context_menu(|ui| {
                                                if ui.button("进入修图 (Enter)").clicked() {
                                                    ctx_action = Some((pid, "develop"));
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("标记留用 (P)").clicked() {
                                                    ctx_action = Some((pid, "pick"));
                                                    ui.close_menu();
                                                }
                                                if ui.button("标记淘汰 (X)").clicked() {
                                                    ctx_action = Some((pid, "reject"));
                                                    ui.close_menu();
                                                }
                                                if ui.button("创建虚拟副本 (Ctrl+J)").clicked() {
                                                    ctx_action = Some((pid, "vc"));
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("复制调色配方 (Ctrl+C)").clicked() {
                                                    ctx_action = Some((pid, "copy"));
                                                    ui.close_menu();
                                                }
                                                if has_clip
                                                    && ui.button("粘贴调色配方 (Ctrl+V)").clicked()
                                                {
                                                    ctx_action = Some((pid, "paste"));
                                                    ui.close_menu();
                                                }
                                                if multi {
                                                    for (key,name) in series::MODES {
                                                        if ui.button(*name).clicked(){ctx_action=Some((pid,*key));ui.close_menu();}
                                                    }
                                                }
                                                if multi
                                                    && ui
                                                        .button("同步样式到已选照片")
                                                        .clicked()
                                                {
                                                    ctx_action = Some((pid, "sync"));
                                                    ui.close_menu();
                                                }
                                                ui.separator();
                                                if ui.button("在资源管理器中显示").clicked() {
                                                    ctx_action = Some((pid, "reveal"));
                                                    ui.close_menu();
                                                }
                                                if ui.button("从图库移除 (Delete)").clicked() {
                                                    ctx_action = Some((pid, "remove"));
                                                    ui.close_menu();
                                                }
                                            });

                                            if resp.double_clicked() {
                                                double_clicked_id = Some(photo.id);
                                            } else if resp.clicked() {
                                                clicked_id = Some(photo.id);
                                            }
                                        }
                                    });
                                }
                            },
                        );

                        if let Some((pid, act)) = ctx_action {
                            self.open_photo(pid, frame, false);
                            if self.draft_dirty || self.active_id != Some(pid) { return; }
                            if !self.selected_ids.contains(&pid) {
                                self.selected_ids.clear();
                                self.selected_ids.insert(pid);
                            }
                            match act {
                                "develop" => self.open_photo(pid, frame, true),
                                "pick" => self.flag_card(ctx,pid,1),
                                "reject" => self.flag_card(ctx,pid,-1),
                                "vc" => self.create_virtual_copy_active(ctx, frame),
                                "copy" => self.copy_active_recipe(ctx),
                                "paste" => self.paste_recipe_to_active(ctx, frame),
                                "sync" => self.batch_sync_selected(ctx),
                                "focus"|"hdr"|"denoise"|"match_skin" =>self.start_series(ctx,act),
                                "reveal" => {
                                    if let Some(row) = &self.active_photo {
                                        open_in_explorer(row.disk_path());
                                    }
                                }
                                "remove" => self.remove_selected_from_catalog(ctx, frame),
                                _ => {}
                            }
                        } else if let Some(id) = double_clicked_id {
                            if !self.selected_ids.contains(&id){self.selected_ids.clear();}
                            self.selected_ids.insert(id);
                            self.last_clicked_id = Some(id);
                            self.open_photo(id, frame, true);
                        } else if let Some(id) = clicked_id {
                            if shift {
                                if let Some(anchor) = self.last_clicked_id {
                                    let a_pos = visible.iter().position(|p| p.id == anchor);
                                    let b_pos = visible.iter().position(|p| p.id == id);
                                    if let (Some(a), Some(b)) = (a_pos, b_pos) {
                                        let (lo, hi) = (a.min(b), a.max(b));
                                        if !ctrl {
                                            self.selected_ids.clear();
                                        }
                                        for p in &visible[lo..=hi] {
                                            self.selected_ids.insert(p.id);
                                        }
                                    }
                                } else {
                                    self.selected_ids.insert(id);
                                }
                            } else if ctrl {
                                if !self.selected_ids.remove(&id) {
                                    self.selected_ids.insert(id);
                                }
                                self.last_clicked_id = Some(id);
                            } else {
                                self.selected_ids.clear();
                                self.selected_ids.insert(id);
                                self.last_clicked_id = Some(id);
                            }
                            let focus = if self.selected_ids.contains(&id) {id} else {
                                visible.iter().find(|p| self.selected_ids.contains(&p.id)).map_or(id, |p|p.id)
                            };
                            self.open_photo(focus, frame, false);
                        }
                    });
            });
    }

    /// Explicit selection only. Never fill slots with unrelated library items.
    fn show_compare_view(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let visible = self.visible_photos();
        let compare_list: Vec<_> = visible
            .iter()
            .filter(|p| self.selected_ids.contains(&p.id))
            .take(4)
            .cloned()
            .collect();
        let count = self.selected_ids.len();
        if !(2..=4).contains(&count) || count != compare_list.len() {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(BG_STAGE))
                .show(ctx, |ui| {
                    ui.add_space((ui.available_height() * 0.35).max(8.0));
                    ui.vertical_centered(|ui| {
                        ui.label(
                            egui::RichText::new("选择要对比的照片")
                                .font(bold_font(20.0))
                                .color(INK),
                        );
                        ui.add_space(8.0);
                        ui.label(format!(
                            "已选 {count} 张。请在图库中按住 Ctrl 点选 2–4 张，或按住 Shift 连选。"
                        ));
                        ui.label(
                            "只比较当前视图中选中的照片。单张修图前后对比请使用修图页的分屏功能。",
                        );
                        ui.add_space(14.0);
                        if primary_button(ui, Some(Icon::Grid), "回图库选片", true).clicked() {
                            self.view = ViewMode::Library;
                        }
                    });
                });
            return;
        }
        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(BG_STAGE)
                    .inner_margin(Margin::same(14)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(match count { 2 => "左右对比 · A / B", 3 => "三张并排 · A / B / C", _ => "四张同时对比 · 上排 A / B，下排 C / D" })
                            .font(bold_font(FONT_MD))
                            .color(INK),
                    );
                    ui.label(
                        egui::RichText::new(if self.compare_native {
                            "· 原片像素 1∶1".to_owned()
                        } else {
                            format!("· 代理预览 · 适屏 ×{:.1}", self.compare_zoom)
                        })
                        .font(FontId::monospace(FONT_SM))
                        .color(MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        if ghost_button(
                            ui,
                            None,
                            "适屏",
                            !self.compare_native && self.compare_zoom <= 1.05,
                        )
                        .clicked()
                        {
                            self.compare_native = false;
                            self.compare_zoom = 1.0;
                            self.compare_pan = [0.0, 0.0];
                        }
                        if ghost_button(
                            ui,
                            None,
                            "适屏 ×2",
                            !self.compare_native && self.compare_zoom >= 1.9,
                        )
                        .on_hover_text("按需加载最长边 2560 像素的预览。")
                        .clicked()
                        {
                            self.compare_native = false;
                            self.compare_zoom = if self.compare_zoom >= 1.9 { 1.0 } else { 2.0 };
                            if self.compare_zoom <= 1.01 {
                                self.compare_pan = [0.0, 0.0];
                            }
                        }
                        if ghost_button(ui, None, "原片 1∶1", self.compare_native)
                            .on_hover_text(
                                "一个照片像素对应一个屏幕像素。拖动后松开可检查其他位置。",
                            )
                            .clicked()
                        {
                            self.compare_native = true;
                            self.compare_zoom = 1.;
                        }
                    });
                });
                ui.add_space(10.0);

                let cols = if count == 4 { 2 } else { count };
                let rows = compare_list.len().div_ceil(cols).max(1);
                let avail = ui.available_size();
                let gap = 10.0;
                let tile_w = ((avail.x - gap * (cols as f32 - 1.0)) / cols as f32).max(140.0);
                let tile_h = ((avail.y - gap * (rows as f32 - 1.0)) / rows as f32).max(140.0);

                let mut open_dev: Option<i64> = None;
                let mut set_flag_req: Option<(i64, i8)> = None;

                ui.spacing_mut().item_spacing.y = gap;
                for r in 0..rows {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for c in 0..cols {
                            let idx = r * cols + c;
                            let Some(photo) = compare_list.get(idx) else {
                                continue;
                            };
                            let border = if self.active_id == Some(photo.id) {
                                Stroke::new(2.0_f32, ACCENT)
                            } else if photo.flag > 0 {
                                Stroke::new(1.8_f32, OK)
                            } else if photo.flag < 0 {
                                Stroke::new(1.8_f32, ERR)
                            } else {
                                Stroke::new(1.0_f32, LINE_SUBTLE)
                            };
                            egui::Frame::NONE
                                .fill(BG_HEADER)
                                .stroke(border)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::same(6))
                                .show(ui, |ui| {
                                    // A tile inherits the horizontal parent unless its layout is explicit.
                                    let inner = Vec2::new(tile_w - 16.0, tile_h - 16.0);
                                    ui.allocate_ui_with_layout(
                                        inner,
                                        egui::Layout::top_down(egui::Align::Min),
                                        |ui| {
                                            ui.set_width(inner.x);
                                            ui.spacing_mut().item_spacing.y = 4.0;
                                            let (img_rect, resp) = ui.allocate_exact_size(
                                                Vec2::new(inner.x, inner.y - 34.0),
                                                Sense::click_and_drag(),
                                            );
                                            if resp.hovered() {
                                                let sc = ctx.input(|i| i.raw_scroll_delta.y);
                                                if sc.abs() > 0.1 {
                                                    self.compare_native = false;
                                                    let old_z = self.compare_zoom;
                                                    let f =
                                                        if sc > 0.0 { 1.16 } else { 1.0 / 1.16 };
                                                    let new_z = (old_z * f).clamp(1.0, 5.0);
                                                    let cnorm = ctx
                                                        .pointer_hover_pos()
                                                        .map(|p| {
                                                            [
                                                                (p.x - img_rect.left())
                                                                    / img_rect.width().max(1.0),
                                                                (p.y - img_rect.top())
                                                                    / img_rect.height().max(1.0),
                                                            ]
                                                        })
                                                        .unwrap_or([0.5, 0.5]);
                                                    self.compare_pan = zoom_around_cursor(
                                                        old_z,
                                                        new_z,
                                                        self.compare_pan,
                                                        cnorm,
                                                    );
                                                    self.compare_zoom =
                                                        if new_z <= 1.02 { 1.0 } else { new_z };
                                                }
                                            }
                                            if resp.dragged() && self.compare_native {
                                                let d = resp.drag_delta();
                                                self.compare_pan[0] = (self.compare_pan[0]
                                                    - d.x / img_rect.width())
                                                .clamp(-0.5, 0.5);
                                                self.compare_pan[1] = (self.compare_pan[1]
                                                    - d.y / img_rect.height())
                                                .clamp(-0.5, 0.5);
                                            } else if resp.dragged() && self.compare_zoom > 1.01 {
                                                let d = resp.drag_delta();
                                                let max_p = (1.0 - 1.0 / self.compare_zoom) * 0.5;
                                                self.compare_pan[0] = (self.compare_pan[0]
                                                    - d.x / (img_rect.width() * self.compare_zoom))
                                                    .clamp(-max_p, max_p);
                                                self.compare_pan[1] = (self.compare_pan[1]
                                                    - d.y
                                                        / (img_rect.height() * self.compare_zoom))
                                                    .clamp(-max_p, max_p);
                                            }
                                            if resp.clicked() && self.active_id != Some(photo.id) {
                                                self.open_photo(photo.id, frame, false);
                                            }
                                            if resp.double_clicked() {
                                                open_dev = Some(photo.id);
                                            }
                                            ui.painter().rect_filled(
                                                img_rect,
                                                CornerRadius::same(4),
                                                BG_STAGE,
                                            );
                                            let window = self.compare_native.then(|| compare::PixelWindow::new(
                                                img_rect,ctx.pixels_per_point(),self.compare_pan));
                                            let key = self.compare_key(photo,window);
                                            let need_hires = self.compare_native || self.compare_zoom > 1.05 || photo.edited;
                                            let dragging = self.compare_native && ctx.dragged_id().is_some();
                                            let hires = if need_hires && !dragging {
                                                self.compare_image(photo, window, &key)
                                            } else {
                                                None
                                            };
                                            if self.compare_native {
                                                if let Some(tex) = hires {
                                                    compare::PixelWindow::draw(ui, img_rect, &tex);
                                                } else {
                                                    let info = if dragging {
                                                        "松开查看原片"
                                                    } else if self
                                                        .compare_hires_failed
                                                        .contains(&key)
                                                    {
                                                        "原片读取失败，请检查来源或设备上限"
                                                    } else {
                                                        "正在载入原片…"
                                                    };
                                                    ui.painter().text(
                                                        img_rect.center(),
                                                        egui::Align2::CENTER_CENTER,
                                                        info,
                                                        FontId::proportional(FONT_SM),
                                                        INK_SUB,
                                                    );
                                                }
                                            } else if let Some(tex) = hires.or_else(|| self.get_or_queue_thumb_for(photo).cloned()) {
                                                let vw = 1.0 / self.compare_zoom;
                                                let vh = 1.0 / self.compare_zoom;
                                                let cx = (0.5 + self.compare_pan[0])
                                                    .clamp(vw * 0.5, 1.0 - vw * 0.5);
                                                let cy = (0.5 + self.compare_pan[1])
                                                    .clamp(vh * 0.5, 1.0 - vh * 0.5);
                                                let uv = Rect::from_min_max(
                                                    Pos2::new(cx - vw * 0.5, cy - vh * 0.5),
                                                    Pos2::new(cx + vw * 0.5, cy + vh * 0.5),
                                                );
                                                let sz = tex.size_vec2();
                                                let ia = (sz.x / sz.y.max(1.0)).max(0.05);
                                                let ba = (img_rect.width()
                                                    / img_rect.height().max(1.0))
                                                .max(0.05);
                                                let (dw, dh) = if ba > ia {
                                                    (img_rect.height() * ia, img_rect.height())
                                                } else {
                                                    (img_rect.width(), img_rect.width() / ia)
                                                };
                                                let dr = Rect::from_center_size(
                                                    img_rect.center(),
                                                    Vec2::new(dw, dh),
                                                );
                                                ui.painter().image(
                                                    tex.id(),
                                                    dr,
                                                    uv,
                                                    Color32::WHITE,
                                                );
                                            }
                                            if !self.compare_native
                                                && need_hires
                                                && self.compare_hires_loading.contains(&key)
                                            {
                                                let br = Rect::from_min_size(
                                                    img_rect.min + Vec2::new(8.0, 8.0),
                                                    Vec2::new(92.0, 20.0),
                                                );
                                                ui.painter().rect_filled(
                                                    br,
                                                    CornerRadius::same(4),
                                                    Color32::from_rgba_unmultiplied(
                                                        20, 20, 20, 220,
                                                    ),
                                                );
                                                ui.painter().text(
                                                    br.center(),
                                                    egui::Align2::CENTER_CENTER,
                                                    "加载高清核查…",
                                                    FontId::proportional(FONT_XS),
                                                    INK_SUB,
                                                );
                                            }
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 4.0;
                                                ui.label(
                                                    egui::RichText::new(["A", "B", "C", "D"][idx])
                                                        .color(ACCENT)
                                                        .strong(),
                                                );
                                                let short = truncate_to_width(
                                                    ui.painter(),
                                                    &photo.name,
                                                    FontId::proportional(FONT_SM),
                                                    (inner.x - 204.0).max(45.0),
                                                );
                                                ui.label(
                                                    egui::RichText::new(short)
                                                        .size(FONT_SM)
                                                        .color(INK),
                                                )
                                                .on_hover_text(format!(
                                                    "{}\n{}",
                                                    photo.name, photo.cull_note
                                                ));
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(
                                                        egui::Align::Center,
                                                    ),
                                                    |ui| {
                                                        ui.spacing_mut().item_spacing.x = 4.0;
                                                        if ghost_button(ui, None, "修图", false)
                                                            .on_hover_text("打开修图")
                                                            .clicked()
                                                        {
                                                            open_dev = Some(photo.id);
                                                        }
                                                        if ghost_button(
                                                            ui,
                                                            None,
                                                            "淘汰",
                                                            photo.flag < 0,
                                                        )
                                                        .on_hover_text("标记淘汰 (X)")
                                                        .clicked()
                                                        {
                                                            set_flag_req = Some((
                                                                photo.id,
                                                                if photo.flag < 0 { 0 } else { -1 },
                                                            ));
                                                        }
                                                        if ghost_button(
                                                            ui,
                                                            None,
                                                            "留用",
                                                            photo.flag > 0,
                                                        )
                                                        .on_hover_text("标记留用 (P)")
                                                        .clicked()
                                                    {
                                                        set_flag_req = Some((
                                                            photo.id,
                                                            if photo.flag > 0 { 0 } else { 1 },
                                                        ));
                                                    }
                                                },
                                            );
                                        });
                                    });
                                });
                        }
                    });
                }

                if let Some((pid, fl)) = set_flag_req {
                    if self.active_id != Some(pid) {
                        self.open_photo(pid, frame, false);
                    }
                    if self.active_id == Some(pid) {
                        self.mark(ctx, bulk::Action::Flag(fl));
                    }
                }
                if let Some(pid) = open_dev {
                    self.open_photo(pid, frame, true);
                }
            });
    }

    fn show_snapshots_modal(&mut self, ctx: &egui::Context, frame: &eframe::Frame) {
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("snap_scrim"))
            .fixed_pos(screen.min)
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter()
                    .rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(0, 0, 0, 120));
                if resp.clicked() {
                    self.show_snapshots_popover = false;
                }
            });
        egui::Area::new(egui::Id::new("snap_dialog"))
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(20))
                    .show(ui, |ui| {
                        ui.set_width(360.0);
                        ui.horizontal(|ui| {
                            let (ir, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                            paint_icon(ui.painter(), ir, Icon::History, ACCENT);
                            ui.label(
                                egui::RichText::new("命名版本快照")
                                    .font(bold_font(FONT_LG))
                                    .color(INK),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icon_button(ui, Icon::Close, "关闭", false, true).clicked() {
                                    self.show_snapshots_popover = false;
                                }
                            });
                        });
                        ui.add_space(12.0);
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut self.new_version_name)
                                    .desired_width(250.0)
                                    .hint_text("输入快照名称，如：初调 / 胶片版…"),
                            );
                            if primary_button(ui, None, "保存", self.active_id.is_some()).clicked() {
                                if let Some(id) = self.active_id {
                                    let name = if self.new_version_name.trim().is_empty() {
                                        format!("快照 {}", self.versions.len() + 1)
                                    } else {
                                        self.new_version_name.trim().to_string()
                                    };
                                    let _ = self.catalog.save_version(id, &name, &self.draft);
                                    self.new_version_name.clear();
                                    self.versions =
                                        self.catalog.list_versions(id).unwrap_or_default();
                                }
                            }
                        });
                        ui.add_space(12.0);
                        egui::ScrollArea::vertical()
                            .max_height((screen.height() - 240.0).max(160.0))
                            .show(ui, |ui| {
                                if self.versions.is_empty() {
                                    ui.label(
                                        egui::RichText::new("当前照片还没有保存的命名快照")
                                            .size(FONT_SM)
                                            .color(MUTED),
                                    );
                                }
                                for v in self.versions.clone() {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new(&v.label)
                                                .size(FONT_MD)
                                                .color(INK_SUB),
                                        );
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ghost_button(ui, None, "恢复", false).clicked()
                                                {
                                                    let locks = self
                                                        .active_photo
                                                        .as_ref()
                                                        .map(|p| p.locks.clone())
                                                        .unwrap_or_default();
                                                    self.draft = merge_preserving_locks(
                                                        &self.draft,
                                                        &v.recipe,
                                                        &locks,
                                                    );
                                                    self.draft_dirty = true;
                                                    self.hist_dirty = true;
                                                    self.commit_draft_if_dirty_with_frame(
                                                        &format!("恢复快照 · {}", v.label),
                                                        Some(frame),
                                                    );
                                                    self.sync_active_lut(frame);
                                                    self.reupload_inpainted_async(frame);
                                                    self.show_snapshots_popover = false;
                                                }
                                            },
                                        );
                                    });
                                    ui.add_space(4.0);
                                }
                            });
                    });
            });
    }

    fn show_shortcuts_modal(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("kb_scrim"))
            .fixed_pos(screen.min)
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter().rect_filled(
                    screen,
                    0.0,
                    Color32::from_rgba_unmultiplied(0, 0, 0, 165),
                );
                if resp.clicked() {
                    self.show_shortcuts = false;
                }
            });
        egui::Area::new(egui::Id::new("kb_dialog"))
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(22))
                    .show(ui, |ui| {
                        ui.set_width(540.0);
                        ui.horizontal(|ui| {
                            let (ir, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                            paint_icon(ui.painter(), ir, Icon::Keyboard, ACCENT);
                            ui.label(
                                egui::RichText::new("PortraitLab 快捷键")
                                    .font(bold_font(FONT_LG))
                                    .color(INK),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icon_button(ui, Icon::Close, "关闭", false, true).clicked() {
                                    self.show_shortcuts = false;
                                }
                            });
                        });
                        ui.add_space(14.0);
                        egui::ScrollArea::vertical()
                            .max_height((screen.height() - 160.0).max(240.0))
                            .show(ui, |ui| {
                                let sections: &[(&str, &[(&str, &str)])] = &[
                                    (
                                        "视图与导航",
                                        &[
                                            ("G / C / D", "切换 图库 / 多图对比 / 修图"),
                                            ("Tab / F", "一键收起或展开侧栏与胶片带"),
                                            ("← / →", "切换上一张 / 下一张照片"),
                                            ("Enter", "图库中打开当前照片进入修图"),
                                            ("?", "打开 / 关闭此快捷键指南"),
                                        ],
                                    ),
                                    (
                                        "选片与标记",
                                        &[
                                            ("1 – 5 / 0", "评定 1–5 星 / 清除星级"),
                                            ("P / X / U", "标记 留用 / 淘汰 / 清除旗标"),
                                            ("6 – 9", "切换 红 / 黄 / 绿 / 蓝色标"),
                                            ("Ctrl+A / Shift+点选", "全选 / 连续区间多选"),
                                            ("Esc", "停止导入，保留已完成的索引"),
                                            ("Ctrl+J", "创建无损虚拟副本"),
                                        ],
                                    ),
                                    (
                                        "画布与工具",
                                        &[
                                            ("滚轮 / 双击", "以鼠标落点为中心缩放 / 100% 切换"),
                                            ("按住 Space / 中键", "临时抓手平移画布"),
                                            ("按住 \\", "瞬时查看原图（松开即回）"),
                                            ("Y / J", "开关分屏对比 / 高光阴影溢出警报"),
                                            ("R / W / B / H / E / Q", "裁切 / 白平衡吸管 / 画笔 / 修复 / 消除 / AI 圈选"),
                                            ("[ / ]", "缩小 / 放大画笔与修复半径"),
                                            ("Shift + 拖动滑块", "5 倍精细微调；单击数值可直接键入"),
                                            ("Ctrl+C / Ctrl+V", "复制 / 粘贴调色配方"),
                                            ("Ctrl+Z / Ctrl+Y", "撤销 / 重做"),
                                            ("Ctrl+S", "另存当前照片的 JPEG 副本"),
                                        ],
                                    ),
                                ];
                                for (title, rows) in sections {
                                    ui.label(
                                        egui::RichText::new(*title)
                                            .font(bold_font(FONT_SM))
                                            .color(ACCENT),
                                    );
                                    ui.add_space(5.0);
                                    egui::Grid::new(format!("kb_{title}"))
                                        .num_columns(2)
                                        .spacing([18.0, 6.0])
                                        .min_col_width(165.0)
                                        .show(ui, |ui| {
                                            for (k, desc) in *rows {
                                                ui.label(
                                                    egui::RichText::new(*k)
                                                        .font(FontId::monospace(FONT_SM))
                                                        .color(INK),
                                                );
                                                ui.label(
                                                    egui::RichText::new(*desc)
                                                        .size(FONT_SM)
                                                        .color(INK_SUB),
                                                );
                                                ui.end_row();
                                            }
                                        });
                                    ui.add_space(12.0);
                                }
                            });
                    });
            });
    }

    fn show_consent_modal(&mut self, ctx: &egui::Context) {
        let mut approved = false;
        let mut cancelled = false;
        let response = egui::Modal::new("consent_dialog".into()).show(ctx, |ui| {
            egui::Frame::NONE
                .fill(BG_PANEL)
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    ui.set_width(430.);
                    ui.label(egui::RichText::new("确认本次 AI 请求").font(bold_font(FONT_LG)));
                    let current = self.active_photo.as_ref().map_or("未选中", |p| p.name.as_str());
                    ui.label(format!("主照片 · {current}"));
                    if let Some(name) = self.reference_path.as_deref().and_then(|p| p.file_name()) {
                        ui.label(format!("参考照片 · {}", name.to_string_lossy()));
                    }
                    let mode = match self.guard.policy.mode {
                        crate::harness::pi::Mode::Advice => "只点评",
                        crate::harness::pi::Mode::Preview => "出预览",
                        crate::harness::pi::Mode::Apply => "直接应用",
                    };
                    ui.label(format!("处理方式 · {mode}"));
                        let scope_desc = if self.workspace_mode {
                            format!("多张模式 · 本轮最多 {} 张 · 已确认和跳过受保护",self.ai_targets().len())
                        } else {
                            "仅当前照片".into()
                        };
                        let ref_desc = if self.reference_path.is_some() {
                            "\n参考风格图：已载入（将发送参考图压缩预览用于色彩对齐）"
                        } else {
                            ""
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "服务地址：{}\n当前模型：{}\n作用范围：{}{}\n\n发送内容：本次指令、同服务会话上下文、压缩预览图、必要的局部抽样图、直方图/美学统计与基础 EXIF/文件名（不上传完整原片或本机完整目录路径）。",
                                self.provider_cfg.url, self.provider_cfg.model, scope_desc, ref_desc
                            ))
                            .size(FONT_SM)
                            .color(INK_SUB),
                        );
                        if self.session.foreign_to(&self.service_id()) {
                            ui.label("已切换服务或模型。默认开始新会话，旧记录留在本地。");
                            ui.checkbox(&mut self.include_prior_session, "本次也发送旧会话的文字上下文");
                        }
                        ui.add_space(16.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            approved = primary_button(ui, Some(Icon::Check), "授权并开始", true).clicked();
                            cancelled = ghost_button(ui, None, "取消", false).clicked();
                        });
                });
        });
        if cancelled || response.should_close() {
            self.pending_consent_prompt = None;
            self.include_prior_session = false;
        } else if approved {
            if let Some(prompt) = self.pending_consent_prompt.take() {
                self.launch_ai_run(ctx, prompt);
            }
        }
    }

    fn show_settings_modal(&mut self, ctx: &egui::Context, _frame: &eframe::Frame) {
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("settings_scrim"))
            .fixed_pos(screen.min)
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter().rect_filled(
                    screen,
                    0.0,
                    Color32::from_rgba_unmultiplied(0, 0, 0, 165),
                );
                if resp.clicked() {
                    self.show_settings = false;
                    self.draft_key_input.clear();
                }
            });

        egui::Area::new(egui::Id::new("settings_dialog"))
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(22))
                    .show(ui, |ui| {
                        let modal_w = (screen.width() - 60.0).clamp(420.0, 520.0);
                        ui.set_width(modal_w);
                        let field_w = (modal_w - 130.0).max(220.0);

                        // Pinned Header
                        ui.horizontal(|ui| {
                            let (ir, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                            paint_icon(ui.painter(), ir, Icon::Settings, ACCENT);
                            ui.label(
                                egui::RichText::new("AI 引擎与偏好设置")
                                    .font(bold_font(FONT_LG))
                                    .color(INK),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icon_button(ui, Icon::Close, "关闭", false, true).clicked() {
                                    self.show_settings = false;
                                    self.draft_key_input.clear();
                                }
                            });
                        });
                        ui.add_space(10.);
                        ui.horizontal(|ui|{
                            ui.selectable_value(&mut self.local_models_tab,false,"AI 服务与偏好");
                            ui.selectable_value(&mut self.local_models_tab,true,if self.model_task.is_some(){"本地模型 · 下载中"}else{"本地模型与下载"});
                        });
                        ui.add_space(10.);
                        if self.local_models_tab {
                            egui::ScrollArea::vertical().id_salt("vision_store").max_height((screen.height()-205.).max(180.)).show(ui,|ui|self.local_models_panel(ui));
                            ui.add_space(8.);
                            if primary_button(ui,None,"完成",true).clicked(){self.show_settings=false;self.draft_key_input.clear();}
                            return;
                        }
                        ui.small("密钥由 Windows 加密保存在本机。云端请求跟随系统代理，本机模型直连。");
                        ui.add_space(8.);
                        // Scrollable Body — guarantees footer CTA never clips at 640px height or 150% DPI!
                        let body_max_h = (screen.height() - 210.0).max(180.0);
                        egui::ScrollArea::vertical()
                            .max_height(body_max_h)
                            .show(ui, |ui| {
                                egui::Grid::new("direct_settings_grid")
                                    .num_columns(2)
                                    .spacing([12.0, 10.0])
                                    .show(ui, |ui| {
                                        ui.label(egui::RichText::new("服务商").size(FONT_SM).color(INK_SUB));
                                        let cur_name = PRESETS
                                            .iter()
                                            .find(|p| p.id == self.draft_cfg.preset)
                                            .map(|p| p.name)
                                            .unwrap_or("自定义兼容服务");
                                        egui::ComboBox::from_id_salt("preset_cb")
                                            .width(field_w)
                                            .selected_text(cur_name)
                                            .show_ui(ui, |ui| {
                                                for p in PRESETS {
                                                    if ui
                                                        .selectable_label(
                                                            self.draft_cfg.preset == p.id,
                                                            p.name,
                                                        )
                                                        .clicked()
                                                    {
                                                        self.draft_cfg.preset = p.id.into();
                                                        self.draft_cfg.protocol = p.protocol;
                                                        if !p.url.is_empty() {
                                                            self.draft_cfg.url = p.url.into();
                                                        }
                                                        if !p.model.is_empty() {
                                                            self.draft_cfg.model = p.model.into();
                                                        }
                                                        self.draft_key_input.clear();
                                                        self.reset_models(true);
                                                    }
                                                }
                                            });
                                        ui.end_row();

                                        ui.label(egui::RichText::new("协议").size(FONT_SM).color(INK_SUB));
                                        egui::ComboBox::from_id_salt("proto_cb")
                                            .width(field_w)
                                            .selected_text(self.draft_cfg.protocol.label())
                                            .show_ui(ui, |ui| {
                                                for proto in Protocol::ALL {
                                                    if ui
                                                        .selectable_label(
                                                            self.draft_cfg.protocol == *proto,
                                                            proto.label(),
                                                        )
                                                        .clicked()
                                                    {
                                                        self.draft_cfg.protocol = *proto;
                                                        self.reset_models(true);
                                                    }
                                                }
                                            });
                                        ui.end_row();

                                        ui.label(egui::RichText::new("接口地址").size(FONT_SM).color(INK_SUB));
                                        if ui.add(
                                            egui::TextEdit::singleline(&mut self.draft_cfg.url)
                                                .desired_width(field_w)
                                                .margin(Margin::symmetric(8, 6))
                                                .hint_text("https://api.openai.com/v1"),
                                        ).changed() {
                                            // Never reuse a newly typed credential with a different address.
                                            self.draft_key_input.clear();
                                            self.reset_models(true);
                                        }
                                        ui.end_row();

                                        ui.label(egui::RichText::new("API Key").size(FONT_SM).color(INK_SUB));
                                        let hint = if self.has_saved_key
                                            && self.provider_cfg.url
                                                == self.draft_cfg.url.trim().trim_end_matches('/')
                                        {
                                            "已本地加密保存 · 留空保持不变"
                                        } else {
                                            "填写 API Key（本机 Ollama 可留空）"
                                        };
                                        let key_edit = ui.add(
                                            egui::TextEdit::singleline(&mut self.draft_key_input)
                                                .password(true)
                                                .desired_width(field_w)
                                                .margin(Margin::symmetric(8, 6))
                                                .hint_text(hint),
                                        );
                                        if key_edit.changed() {
                                            let pasted = ui.input(|i| i.events.iter().any(|e| matches!(e,egui::Event::Paste(_))));
                                            self.reset_models(pasted || self.draft_key_input.is_empty());
                                        }
                                        if key_edit.lost_focus() && self.fetched_models.is_empty() && self.models_rx.is_none() {
                                            self.reset_models(true);
                                        }
                                        ui.end_row();

                                        ui.label(egui::RichText::new("模型").size(FONT_SM).color(INK_SUB));
                                        ui.horizontal(|ui| {
                                            let has_list = !self.fetched_models.is_empty();
                                            let width = (field_w - 122.0).max(110.0);
                                            if has_list && !self.manual_model {
                                                let current = truncate_to_width(ui.painter(), &self.draft_cfg.model, FontId::proportional(FONT_SM),width-36.0);
                                                egui::ComboBox::from_id_salt("model_choice")
                                                    .width(width).selected_text(current).show_ui(ui,|ui| {
                                                        for model in &self.fetched_models {
                                                            ui.selectable_value(&mut self.draft_cfg.model,model.clone(),model);
                                                        }
                                                    });
                                            } else if ui.add(egui::TextEdit::singleline(&mut self.draft_cfg.model)
                                                .desired_width(width-14.0).margin(Margin::symmetric(7,6))
                                                .hint_text("输入模型 ID 或获取列表")).changed() {
                                                self.manual_model = true;
                                            }
                                            if has_list && ghost_button(ui,None,if self.manual_model {"列表"} else {"手填"},false).clicked(){
                                                self.manual_model = !self.manual_model;
                                            }
                                            if self.models_rx.is_some() {
                                                ui.spinner();
                                            } else if ghost_button(ui,None,if has_list {"刷新"}else{"获取列表"},false).clicked() {
                                                self.fetch_models(true);
                                            }
                                        });
                                        ui.end_row();

                                        ui.label(egui::RichText::new("轮次上限").size(FONT_SM).color(INK_SUB));
                                        let mut turns_f = self.max_turns as f32;
                                        let mut ch = false;
                                        let mut cm = false;
                                        ui.allocate_ui(Vec2::new(field_w, 34.0), |ui| {
                                            pro_slider(
                                                ui,
                                                "单任务最大轮次",
                                                &mut turns_f,
                                                2.0..=40.0,
                                                16.0,
                                                0,
                                                false,
                                                None,
                                                &mut ch,
                                                &mut cm,
                                            );
                                        });
                                        if ch {
                                            self.max_turns = turns_f.round() as usize;
                                        }
                                        ui.end_row();

                                        ui.label(egui::RichText::new("审美偏好").size(FONT_SM).color(INK_SUB));
                                        ui.add(
                                            egui::TextEdit::multiline(&mut self.custom_skill)
                                                .desired_width(field_w)
                                                .desired_rows(2)
                                                .margin(Margin::symmetric(8, 6))
                                                .hint_text("例如，风景要通透，色彩别太浓。人像保留自然肤色和肌肤纹理。"),
                                        );
                                        ui.end_row();

                                        ui.label(egui::RichText::new("审美记忆").size(FONT_SM).color(INK_SUB));
                                        ui.horizontal_wrapped(|ui| {
                                            let desc = if self.taste_profile.samples == 0 {
                                                "暂无记录。AI 修图后，手动微调再切换或确认照片，软件会按场景记录你的偏好。".to_string()
                                            } else if self.taste_profile.samples < 3 {
                                                format!(
                                                    "已记录 {} 次调整，涉及 {} 种场景。累计 3 次后生效。",
                                                    self.taste_profile.samples,
                                                    self.taste_profile.scenes.len().max(1)
                                                )
                                            } else {
                                                format!(
                                                    "已生效 · {} 次调整，{} 种场景（全局偏好 · 曝光 {:+.2} EV · 对比度 {:+.0} · 色温 {:+.0} K）",
                                                    self.taste_profile.samples,
                                                    self.taste_profile.scenes.len().max(1),
                                                    self.taste_profile.exposure_bias,
                                                    self.taste_profile.contrast_bias,
                                                    self.taste_profile.warmth_bias_k
                                                )
                                            };
                                            ui.label(egui::RichText::new(desc).size(FONT_XS).color(MUTED));
                                            if self.taste_profile.samples > 0
                                                && ghost_button(ui, None, "清空", false).clicked()
                                            {
                                                self.taste_profile = TasteProfile::default();
                                                let _ = self.catalog.clear_taste_profile();
                                            }
                                        });
                                        ui.end_row();
                                    });

                                ui.add_space(10.0);
                                if !self.settings_status.0.is_empty() {
                                    ui.add_space(10.0);
                                    let (ref msg, is_err) = self.settings_status;
                                    let (bg, fg) = if is_err {
                                        (Color32::from_rgba_unmultiplied(180, 52, 52, 34), ERR)
                                    } else if msg.contains("成功")
                                        || msg.contains("已保存")
                                        || msg.contains("已获取")
                                    {
                                        (Color32::from_rgba_unmultiplied(64, 168, 102, 34), OK)
                                    } else {
                                        (Color32::from_rgba_unmultiplied(91, 156, 240, 28), ACCENT)
                                    };
                                    egui::Frame::NONE
                                        .fill(bg)
                                        .corner_radius(CornerRadius::same(6))
                                        .inner_margin(Margin::symmetric(10, 7))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.label(egui::RichText::new(msg).size(FONT_SM).color(fg));
                                        });
                                }
                            });

                        // Pinned Footer
                        ui.add_space(14.0);
                        ui.horizontal(|ui| {
                            if self.provider_cfg.enabled
                                && ghost_button(ui, Some(Icon::Trash), "清除配置", false).clicked()
                            {
                                let _ = self.catalog.del_setting("direct_key");
                                let _ = self.catalog.del_setting("direct_config");
                                self.provider_cfg.enabled = false;
                                self.has_saved_key = false;
                                self.reset_models(false);
                                self.draft_key_input.clear();
                                self.include_prior_session = false;
                                self.settings_status = ("已清除本地密钥与模型配置".into(), false);
                            }

                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if primary_button(ui, Some(Icon::Check), "保存并启用", true).clicked()
                                {
                                    match self.save_direct_settings() {
                                        Ok(msg) => self.settings_status = (msg, false),
                                        Err(e) => {
                                            self.settings_status = (format!("保存失败: {e}"), true)
                                        }
                                    }
                                }
                                ui.add_space(6.0);
                                if ghost_button(ui, None, "测试连接", false).clicked()
                                    && self.probe_rx.is_none()
                                {
                                    let cfg = self.draft_cfg.clone();
                                    match self.resolve_api_key(&cfg.url, &self.draft_key_input) {
                                        Ok(key) => {
                                            let (tx, rx) = mpsc::channel();
                                            self.probe_rx = Some(rx);
                                            self.settings_status =
                                                ("正在测试视觉与工具调用连接…".into(), false);
                                            std::thread::spawn(move || {
                                                let rt = tokio::runtime::Builder::new_current_thread()
                                                    .enable_all()
                                                    .build();
                                                let res = rt
                                                    .map_err(|e| e.to_string())
                                                    .and_then(|r| {
                                                        r.block_on(probe_connection(&cfg, &key))
                                                            .map_err(|e| e.to_string())
                                                    });
                                                let _ = tx.send(res);
                                            });
                                        }
                                        Err(e) => self.settings_status = (e, true),
                                    }
                                }
                            });
                        });
                    });
            });
    }

    fn show_export_modal(&mut self, ctx: &egui::Context) {
        let screen = ctx.screen_rect();
        egui::Area::new(egui::Id::new("export_scrim"))
            .fixed_pos(screen.min)
            .order(egui::Order::Middle)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(screen.size(), Sense::click());
                ui.painter().rect_filled(
                    screen,
                    0.0,
                    Color32::from_rgba_unmultiplied(0, 0, 0, 165),
                );
                if resp.clicked() {
                    self.show_export = false;
                }
            });

        let vis_count = self.visible_photos().len();
        let sel_count = self
            .visible_photos()
            .iter()
            .filter(|p| self.selected_ids.contains(&p.id))
            .count();
        let name = self
            .active_photo
            .as_ref()
            .map(|p| p.name.clone())
            .unwrap_or_default();
        let wm_ok = crate::image_io::watermark_supported(&self.export_watermark);
        let mut export_ready = false;
        egui::Area::new(egui::Id::new("export_dialog"))
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, LINE))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(Margin::same(22))
                    .show(ui, |ui| {
                        let modal_w = (screen.width() - 60.0).clamp(380.0, 440.0);
                        ui.set_width(modal_w);

                        // Pinned Header
                        ui.horizontal(|ui| {
                            let (ir, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
                            paint_icon(ui.painter(), ir, Icon::Download, ACCENT);
                            ui.label(
                                egui::RichText::new("导出照片")
                                    .font(bold_font(FONT_LG))
                                    .color(INK),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if icon_button(ui, Icon::Close, "关闭", false, true).clicked()
                                    {
                                        self.show_export = false;
                                    }
                                },
                            );
                        });
                        ui.add_space(12.0);

                        // Scrollable Body
                        let body_max_h = (screen.height() - 190.0).max(180.0);
                        egui::ScrollArea::vertical()
                            .max_height(body_max_h)
                            .show(ui, |ui| {
                                if self.view == ViewMode::Develop {
                                    ui.radio_value(
                                        &mut self.export_scope,
                                        ExportScope::Current,
                                        format!("当前照片 · {name}"),
                                    );
                                }
                                ui.radio_value(
                                    &mut self.export_scope,
                                    ExportScope::Selected,
                                    format!("已选可见照片（{sel_count} 张）"),
                                );
                                ui.radio_value(
                                    &mut self.export_scope,
                                    ExportScope::Visible,
                                    format!("当前筛选全部照片（{vis_count} 张）"),
                                );
                                export_ready = self.preflight_ui(ui) && wm_ok;
                                ui.add_space(12.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        egui::RichText::new("格式").size(FONT_SM).color(INK_SUB),
                                    );
                                    for (fmt, lbl) in [
                                        ("JPEG", "JPEG 8-bit"),
                                        ("PNG", "PNG 16-bit"),
                                        ("TIFF", "TIFF 16-bit"),
                                    ] {
                                        if ghost_button(ui, None, lbl, self.export_format == fmt)
                                            .clicked()
                                        {
                                            self.export_format = fmt.into();
                                        }
                                    }
                                });
                                if self.export_format == "JPEG" {
                                    ui.add_space(6.0);
                                    let mut qf = self.export_quality as f32;
                                    let mut ch = false;
                                    let mut cm = false;
                                    pro_slider(
                                        ui,
                                        "JPEG 质量",
                                        &mut qf,
                                        60.0..=100.0,
                                        95.0,
                                        0,
                                        false,
                                        None,
                                        &mut ch,
                                        &mut cm,
                                    );
                                    if ch {
                                        self.export_quality = qf.round().clamp(60.0, 100.0) as u8;
                                    }
                                }
                                ui.add_space(8.0);
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        egui::RichText::new("尺寸").size(FONT_SM).color(INK_SUB),
                                    );
                                    for (px, lbl) in [
                                        (0u32, "原尺寸"),
                                        (4096, "4096px"),
                                        (2048, "2048px"),
                                        (1600, "1600px"),
                                    ] {
                                        if ghost_button(ui, None, lbl, self.export_max_edge == px)
                                            .clicked()
                                        {
                                            self.export_max_edge = px;
                                        }
                                    }
                                });
                                ui.add_space(8.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("前缀").size(FONT_SM).color(INK_SUB),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.export_prefix)
                                            .desired_width(240.0)
                                            .hint_text("可选，如 PL_ 或 精修_"),
                                    );
                                });
                                ui.add_space(8.0);
                                if self.export_format != "TIFF" {
                                    ui.checkbox(
                                        &mut self.export_keep_exif,
                                        "保留拍摄参数和时间 · 去位置、序列号及原缩略图",
                                    );
                                }
                                if !wm_ok {
                                    ui.colored_label(
                                        WARN,
                                        "不支持此水印，请改用英文、数字及常用符号（最多 48 字符）",
                                    );
                                }
                                ui.add_space(6.0);
                                ui.horizontal(|ui| {
                                    ui.label(
                                        egui::RichText::new("水印").size(FONT_SM).color(INK_SUB),
                                    );
                                    ui.add(
                                        egui::TextEdit::singleline(&mut self.export_watermark)
                                            .desired_width(240.0)
                                            .hint_text("可选英文/版权署名，如 @PortraitLab"),
                                    );
                                });
                                if !self.export_watermark.trim().is_empty() {
                                    ui.add_space(4.0);
                                    let mut op_pct = self.export_watermark_opacity * 100.0;
                                    let mut wch = false;
                                    let mut wcm = false;
                                    pro_slider(
                                        ui,
                                        "水印不透明度",
                                        &mut op_pct,
                                        10.0..=100.0,
                                        45.0,
                                        0,
                                        false,
                                        None,
                                        &mut wch,
                                        &mut wcm,
                                    );
                                    if wch {
                                        self.export_watermark_opacity =
                                            (op_pct / 100.0).clamp(0.1, 1.0);
                                    }
                                    if matches!(self.export_format.as_str(), "PNG" | "TIFF") {
                                        ui.label(
                                            egui::RichText::new(
                                                "提示：叠加文字水印时将以 8-bit sRGB 输出",
                                            )
                                            .size(FONT_XS)
                                            .color(WARN),
                                        );
                                    }
                                }
                                ui.add_space(8.0);
                                ui.label(
                                    egui::RichText::new(if self.export_format == "TIFF" {
                                        "TIFF · sRGB 像素 · 不嵌入 ICC 和 EXIF"
                                    } else {
                                        "内嵌 sRGB 色彩配置 · 同名文件自动编号不覆盖"
                                    })
                                    .size(FONT_XS)
                                    .color(MUTED),
                                );
                            });

                        // Pinned Footer
                        ui.add_space(14.0);
                        ui.horizontal(|ui| {
                            if ghost_button(ui, Some(Icon::Film), "导出 3D LUT", false)
                                .on_hover_text("将当前调色烘焙为标准 33³ .cube 3D LUT 文件")
                                .clicked()
                            {
                                if let Some(dest) = rfd::FileDialog::new()
                                    .add_filter("3D LUT", &["cube"])
                                    .set_file_name("PortraitLab_Look.cube")
                                    .save_file()
                                {
                                    self.export_current_as_cube_lut(ctx, dest);
                                }
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if primary_button(
                                        ui,
                                        Some(Icon::Download),
                                        "选择目录并导出",
                                        export_ready,
                                    )
                                    .clicked()
                                    {
                                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                            self.start_export(ctx, dir, None);
                                            self.show_export = false;
                                        }
                                    }
                                },
                            );
                        });
                    });
            });
    }
}

fn sidebar_row(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    badge: &str,
    active: bool,
) -> egui::Response {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 32.0), Sense::click());
    let bg = if active {
        SEL_BG
    } else if resp.hovered() {
        Color32::from_rgba_unmultiplied(255, 255, 255, 10)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
    }
    if active {
        ui.painter().line_segment(
            [
                Pos2::new(rect.left() + 2.0, rect.top() + 7.0),
                Pos2::new(rect.left() + 2.0, rect.bottom() - 7.0),
            ],
            Stroke::new(2.0_f32, ACCENT),
        );
    }
    let fg = if active { SEL_TEXT } else { INK_SUB };
    let ir = Rect::from_center_size(Pos2::new(rect.left() + 18.0, rect.center().y), Vec2::splat(14.5));
    paint_icon(ui.painter(), ir, icon, if active { ACCENT } else { MUTED });
    let badge_w = ui
        .painter()
        .layout_no_wrap(badge.to_string(), FontId::monospace(FONT_XS), MUTED)
        .size()
        .x;
    let short = truncate_to_width(
        ui.painter(),
        label,
        FontId::proportional(FONT_SM),
        (rect.width() - 48.0 - badge_w).max(32.0),
    );
    ui.painter().text(
        Pos2::new(rect.left() + 33.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        short,
        FontId::proportional(FONT_SM),
        fg,
    );
    ui.painter().text(
        Pos2::new(rect.right() - 10.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        badge,
        FontId::monospace(FONT_XS),
        if active { SEL_TEXT } else { MUTED },
    );
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_anchored_zoom_preserves_point_under_cursor() {
        let old_z = 1.0f32;
        let new_z = 2.0f32;
        let cursor = [0.75f32, 0.25f32]; // upper-right quadrant
        let pan = zoom_around_cursor(old_z, new_z, [0.0, 0.0], cursor);
        // At zoom=2, view_w=0.5. Photo point (0.75, 0.25) should still appear at cursor (0.75, 0.25)
        let view_x = 0.5 - 0.25 + pan[0];
        let view_y = 0.5 - 0.25 + pan[1];
        let px = view_x + cursor[0] * 0.5;
        let py = view_y + cursor[1] * 0.5;
        assert!((px - 0.75).abs() < 1e-4, "px={px}");
        assert!((py - 0.25).abs() < 1e-4, "py={py}");
    }
}
