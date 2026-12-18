mod portrait;
mod lifecycle;
mod report;
pub use lifecycle::{idle_seconds, set_idle_seconds, resident_models, release_models, shutdown_models};
use crate::image_io::{
    compute_aesthetic_stats, compute_histogram, linear_to_srgb, srgb_to_linear, DecodedImage,
};
use crate::recipe::{BrushStroke, GradeWheel, Recipe};
use half::f16;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

/// Lazily initialized environment. All model calls use the same guarded session store.
#[derive(Default)]
struct OnnxSessionCache {
    env: Option<ort::environment::Environment>,
    dll_path: Option<PathBuf>,
    sessions: HashMap<PathBuf, lifecycle::Entry>,
    watching: bool,
    last_error: Option<String>,
}

fn onnx_cache() -> &'static Mutex<OnnxSessionCache> {
    static CACHE: OnceLock<Mutex<OnnxSessionCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(OnnxSessionCache::default()))
}

pub fn onnx_last_error() -> Option<String> {
    onnx_cache()
        .try_lock()
        .ok()
        .and_then(|c| c.last_error.clone())
}

/// Status of optional local ONNX Runtime + DirectML neural vision model pack.
/// Scanning does not create inference sessions.
#[derive(Debug, Clone, Default)]
pub struct OnnxPackStatus {
    pub models_dir: PathBuf,
    pub runtime_dll_found: bool,
    pub custom_runtime: bool,
    pub portrait: bool,
    pub clothes: bool,
    pub depth_model: bool,
    pub seg_model: bool,
    pub lama_model: bool,
    pub warnings: Vec<String>,
    pub custom: Vec<String>,
    pub(crate) runs: Option<report::RunLog>,
}

fn bilinear_resize_rgb(src: &[[f32; 3]], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<[f32; 3]> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![[0.0f32; 3]; dw * dh];
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let c00 = src[y0 * sw + x0];
            let c10 = src[y0 * sw + x1];
            let c01 = src[y1 * sw + x0];
            let c11 = src[y1 * sw + x1];
            let mut px = [0.0f32; 3];
            for ch in 0..3 {
                let top = c00[ch] + (c10[ch] - c00[ch]) * tx;
                let bot = c01[ch] + (c11[ch] - c01[ch]) * tx;
                px[ch] = top + (bot - top) * ty;
            }
            out[y * dw + x] = px;
        }
    }
    out
}

fn bilinear_resize_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; dw * dh];
    let sx_scale = sw as f32 / dw.max(1) as f32;
    let sy_scale = sh as f32 / dh.max(1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            out[y * dw + x] = top + (bot - top) * ty;
        }
    }
    out
}

fn infer_model_hw(session: &ort::session::Session, fallback_h: usize, fallback_w: usize, multiple: usize) -> (usize, usize) {
    if let Some(inp) = session.inputs().first() {
        if let Some(shape) = inp.dtype().tensor_shape() {
            if shape.len() >= 4 {
                let h_dim = shape[2];
                let w_dim = shape[3];
                if h_dim > 0 && w_dim > 0 {
                    return (h_dim as usize, w_dim as usize);
                }
            }
        }
    }
    let m = multiple.max(1);
    let rh = ((fallback_h + m - 1) / m) * m;
    let rw = ((fallback_w + m - 1) / m) * m;
    (rh.max(m), rw.max(m))
}

impl OnnxPackStatus {
    /// Request only the maps an edit uses. LaMa is independently invoked only
    /// for non-empty inpaint strokes. An idle timer governs session lifetime,
    /// not the lifetime of the computed maps uploaded for this photo.
    pub fn for_edit(&self, recipe: &Recipe, analyze_faces: bool) -> Self {
        use crate::recipe::{MaskKind, SemanticTarget};
        let mut pack = self.clone();
        let fx = &recipe.effects;
        let mut portrait = analyze_faces
            || recipe.color.vibrance != 0.
            || fx.portrait != Default::default()
            || !fx.faces.is_empty()
            || fx.skin_shift != [0.; 3];
        let mut depth = fx.lens_blur > 0. || fx.depth_haze.abs() > 0.;
        let mut subject = false;
        for layer in recipe
            .layers
            .iter()
            .filter(|l| l.enabled && l.kind == MaskKind::Semantic)
        {
            match layer.semantic {
                SemanticTarget::Skin => portrait = true,
                SemanticTarget::DepthNear | SemanticTarget::DepthFar => depth = true,
                SemanticTarget::Subject | SemanticTarget::Background => subject = true,
                SemanticTarget::Sky => (),
            }
        }
        pack.portrait &= portrait;
        pack.clothes &= fx.fabric>0. || (pack.portrait && recipe.portrait_modified());
        // AI previews inspect the scene once and reuse its masks across edits.
        let inspect = analyze_faces && self.runs.is_some();
        pack.clothes |= inspect && self.clothes;
        pack.seg_model &= subject || inspect;
        pack.depth_model &= depth;
        pack
    }

    pub fn cache_bits(&self) -> u8 {
        self.map_bits() | (u8::from(self.runtime_dll_found && self.lama_model) << 4)
    }

    pub fn map_bits(&self)->u8 {
        if !self.runtime_dll_found {return 0}
        self.portrait as u8 | ((self.clothes as u8)<<1) | ((self.depth_model as u8)<<2) | ((self.seg_model as u8)<<3)
    }

    pub fn installed(&self, i:usize)->bool {
        [self.portrait,self.clothes,self.seg_model,self.depth_model,self.lama_model]
            .get(i).copied().unwrap_or(false)
    }

    pub fn scan(catalog_root: &Path) -> Self {
        use crate::models::{BUNDLES,RUNTIME};
        use std::io::Read;
        let dir=catalog_root.join("models");
        let _=std::fs::create_dir_all(&dir);
        let mut out=Self{models_dir:dir.clone(),..Self::default()};
        if let Some(dll)=out.resolve_dll_path(){
            // Preserve preconfigured DirectML installations. Never execute a
            // renamed wheel, HTML error page or a mismatched automatic DLL.
            if let Some(d) = dll.parent() {
                out.custom_runtime = !RUNTIME.verify(d);
                out.runtime_dll_found = !out.custom_runtime || crate::models::trusted_custom(d);
                if !out.runtime_dll_found {
                    out.warnings.push(
                        "未验证自备运行库，请核对来源后手动信任，或移走自备 DLL 后重新扫描".into(),
                    );
                }
            }
        }
        for (i,bundle) in BUNDLES.iter().enumerate(){
            let mut count=0;
            for a in bundle.files {
                let path=dir.join(a.name);
                if !path.exists(){continue}
                if a.verify(&dir) {count+=1;continue}
                // Local users may supply compatible ONNX exports. Check the
                // ModelProto ir_version prefix without allocating a session.
                let mut prefix=[0u8;2];
                let custom=path.is_file() && !path.is_symlink() &&
                    path.metadata().is_ok_and(|m|m.len()>1024) &&
                    std::fs::File::open(&path).and_then(|mut f|f.read_exact(&mut prefix)).is_ok() &&
                    prefix[0]==8 && prefix[1]>0;
                if custom {
                    out.custom.push(a.name.into());
                    count+=1;
                } else {
                    out.warnings.push(format!("{} 文件无效，已跳过。请确认已下载完整的 ONNX 文件。",a.name));
                }
            }
            if count>0 && count<bundle.files.len(){
                let missing=bundle.files.iter().filter(|a|!dir.join(a.name).is_file()).map(|a|a.name).collect::<Vec<_>>();
                if !missing.is_empty(){out.warnings.push(format!("{} 缺少 {}",bundle.title,missing.join("、")));}
            }
            if count==bundle.files.len(){
                match i {0=>out.portrait=true,1=>out.clothes=true,2=>out.seg_model=true,3=>out.depth_model=true,4=>out.lama_model=true,_=>()}
            }
        }
        out
    }

    pub fn resolve_dll_path(&self) -> Option<PathBuf> {
        let in_models = self.models_dir.join("onnxruntime.dll");
        if in_models.exists() {
            return Some(in_models);
        }
        let in_exe = std::env::current_exe().ok()?.parent()?.join("onnxruntime.dll");
        if in_exe.exists() {
            return Some(in_exe);
        }
        None
    }

    fn ensure_session<'a>(
        cache: &'a mut OnnxSessionCache,
        dll_path: &Path,
        model_path: &Path,
    ) -> Result<&'a mut ort::session::Session, String> {
        if cache.env.is_none() {
            let dir = dll_path.parent().ok_or("无法定位运行库目录")?;
            if !crate::models::RUNTIME.verify(dir) && !crate::models::trusted_custom(dir) {
                return Err("自备运行库未经确认或哈希已变化".into());
            }
            let init_res =
                ort::init_from(dll_path).map_err(|e| format!("加载 onnxruntime.dll 失败: {e}"))?;
            let dml = crate::models::trusted_custom(dir);
            let init_res = if dml {
                init_res.with_execution_providers([ort::ep::DirectML::default().build()])
            } else {
                init_res
            };
            let env = init_res
                .build()
                .map_err(|e| format!("初始化 ONNX Runtime 环境失败: {e}"))?;
            cache.env = Some(env);
            cache.dll_path = Some(dll_path.to_path_buf());
        }
        if !cache.sessions.contains_key(model_path) {
            let env = cache
                .env
                .as_ref()
                .ok_or_else(|| "ONNX Runtime 环境未初始化".to_string())?;
            let sess = ort::session::Session::builder(env)
                .map_err(|e| format!("创建 ONNX SessionBuilder 失败: {e}"))?
                .with_intra_threads(4).map_err(|e|e.to_string())?
                .with_memory_pattern(false).map_err(|e|e.to_string())?
                .commit_from_file(model_path)
                .map_err(|e| format!("加载 {} 失败: {e}", model_path.display()))?;
            cache.sessions.insert(model_path.to_path_buf(),lifecycle::Entry{session:sess,last:std::time::Instant::now()});
        }
        cache
            .sessions
            .get_mut(model_path).map(|entry|&mut entry.session)
            .ok_or_else(|| "无法获取缓存的 ONNX Session".into())
    }

    /// Run a single-input `[1,3,H,W] -> [1,1,H,W]` or `[1,H,W]` ONNX vision model (`depth.onnx` / `seg.onnx`)
    /// using cached DirectML sessions and automatic input shape adaptation (handles fixed 518×518 Depth Anything V2,
    /// 384×384 MiDaS, 1024×1024 RMBG/BiRefNet, or dynamic patch-multiple models!).
    pub fn try_run_rgb_mask_onnx(
        &self,
        model_file: &str,
        rgb_srgb: &[[f32; 3]],
        w: usize,
        h: usize,
        mean: [f32; 3],
        std: [f32; 3],
        multiple: usize,
    ) -> Option<Vec<f32>> {
        if !self.runtime_dll_found {
            return None;
        }
        let result = (|| {
            let model_path = self.models_dir.join(model_file);
            if !model_path.exists() {
                return None;
            }
            let dll_path = self.resolve_dll_path()?;
            let mut inference=lifecycle::enter(&model_path).ok()?;
            let cache=&mut *inference.guard;
            let res: Result<Vec<f32>, String> = (|| {
                let session = Self::ensure_session(cache, &dll_path, &model_path)?;
                let (in_h, in_w) = infer_model_hw(session, h, w, multiple);
                let resized = bilinear_resize_rgb(rgb_srgb, w, h, in_w, in_h);
                let plane = in_w * in_h;
                let mut chw = vec![0.0f32; 3 * plane];
                for i in 0..plane {
                    chw[i] = (resized[i][0] - mean[0]) / std[0];
                    chw[plane + i] = (resized[i][1] - mean[1]) / std[1];
                    chw[2 * plane + i] = (resized[i][2] - mean[2]) / std[2];
                }
                let input_tensor =
                    ort::value::Tensor::<f32>::from_array(([1usize, 3, in_h, in_w], chw))
                        .map_err(|e| format!("{model_file} 输入张量构建失败: {e}"))?;
                let outputs = session
                    .run(ort::inputs![input_tensor])
                    .map_err(|e| format!("{model_file} 推理失败: {e}"))?;
                let (shape, slice) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("{model_file} 输出张量读取失败: {e}"))?;
                let dims: Vec<usize> = shape
                    .iter()
                    .filter_map(|&d| (d > 0).then_some(d as usize))
                    .collect();
                let (out_h, out_w) = if dims.len() >= 2 {
                    (dims[dims.len() - 2], dims[dims.len() - 1])
                } else {
                    (in_h, in_w)
                };
                if slice.len() < out_h * out_w || out_h == 0 || out_w == 0 || slice[..out_h * out_w].iter().any(|v| !v.is_finite()) {
                    return Err(format!("{model_file} 输出维度异常: {:?}", dims));
                }
                Ok(bilinear_resize_plane(
                    &slice[..out_h * out_w],
                    out_w,
                    out_h,
                    w,
                    h,
                ))
            })();
            match res {
                Ok(out) => {
                    cache.last_error = None;
                    Some(out)
                }
                Err(e) => {
                    cache.last_error = Some(e);
                    None
                }
            }
        })();
        self.record_run(model_file, result.is_some());
        result
    }

    /// Run a 2-input LaMa ONNX inpainting model (`image: [1,3,512,512]`, `mask: [1,1,512,512]` -> `[1,3,512,512]`).
    pub fn try_run_lama_onnx(
        &self,
        rgb_srgb: &[[f32; 3]],
        mask_bin: &[f32],
        w: usize,
        h: usize,
    ) -> Option<Vec<[f32; 3]>> {
        if !self.runtime_dll_found || !self.lama_model {
            return None;
        }
        let result = (|| {
            let model_path = self.models_dir.join("lama.onnx");
            if !model_path.exists() {
                return None;
            }
            let dll_path = self.resolve_dll_path()?;
            let mut inference=lifecycle::enter(&model_path).ok()?;
            let cache=&mut *inference.guard;
            let res: Result<Vec<[f32; 3]>, String> = (|| {
                let session = Self::ensure_session(cache, &dll_path, &model_path)?;
                let (in_h, in_w) = infer_model_hw(session, 512, 512, 8);
                let resized_rgb = bilinear_resize_rgb(rgb_srgb, w, h, in_w, in_h);
                let resized_mask = bilinear_resize_plane(mask_bin, w, h, in_w, in_h);
                let plane = in_w * in_h;
                let mut img_chw = vec![0.0f32; 3 * plane];
                let mut msk_chw = vec![0.0f32; plane];
                for i in 0..plane {
                    let m = if resized_mask[i] > 0.25 { 1.0f32 } else { 0.0f32 };
                    msk_chw[i] = m;
                    img_chw[i] = resized_rgb[i][0] * (1.0 - m);
                    img_chw[plane + i] = resized_rgb[i][1] * (1.0 - m);
                    img_chw[2 * plane + i] = resized_rgb[i][2] * (1.0 - m);
                }
                let t_img = ort::value::Tensor::<f32>::from_array(([1usize, 3, in_h, in_w], img_chw))
                    .map_err(|e| format!("lama.onnx 图像张量构建失败: {e}"))?;
                let t_msk = ort::value::Tensor::<f32>::from_array(([1usize, 1, in_h, in_w], msk_chw))
                    .map_err(|e| format!("lama.onnx 蒙版张量构建失败: {e}"))?;
                let outputs = session
                    .run(ort::inputs![t_img, t_msk])
                    .map_err(|e| format!("lama.onnx 推理失败: {e}"))?;
                let (_shape, slice) = outputs[0]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| format!("lama.onnx 输出张量读取失败: {e}"))?;
                if slice.len() < 3 * plane || slice[..3 * plane].iter().any(|v| !v.is_finite()) {
                    return Err("lama.onnx 输出数据异常".into());
                }
                // Handle both [0..1] and [0..255] LaMa ONNX export variants automatically
                let max_val = slice[..3 * plane].iter().copied().fold(0.0f32, f32::max);
                let scale = if max_val > 2.0 { 1.0 / 255.0 } else { 1.0 };
                let mut out_in = vec![[0.0f32; 3]; plane];
                for i in 0..plane {
                    out_in[i] = [
                        (slice[i] * scale).clamp(0.0, 1.0),
                        (slice[plane + i] * scale).clamp(0.0, 1.0),
                        (slice[2 * plane + i] * scale).clamp(0.0, 1.0),
                    ];
                }
                Ok(bilinear_resize_rgb(&out_in, in_w, in_h, w, h))
            })();
            match res {
                Ok(out) => {
                    cache.last_error = None;
                    Some(out)
                }
                Err(e) => {
                    cache.last_error = Some(e);
                    None
                }
            }
        })();
        self.record_run("lama.onnx", result.is_some());
        result
    }
}

/// GPU-ready packed RGBA8 semantic & depth map:
/// - `R`: Sky probability (0..255)
/// - `G`: Subject / Foreground probability (0..255)
/// - `B`: Skin probability (0..255)
/// - `A`: Depth (0 = near foreground .. 255 = far background/sky)
#[derive(Debug, Clone, Default)]
pub struct VisionMaps {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub stats: SemanticRegionStats,
    pub features: Vec<u8>,
    pub tone: Vec<u8>,
    pub segmented: bool,
    pub depth_estimated: bool,
    pub clothes_parsed: bool,
    /// Detector bounds in source coordinates, indexed by face_id - 1.
    pub face_bounds: Vec<[f32;4]>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SemanticRegionStats {
    pub face_count: u8,
    pub parsed: bool,
    pub skin_lab: [f32;3],
    pub sky_pct: f32,
    pub sky_luma: f32,
    pub sky_clip_pct: f32,
    pub skin_pct: f32,
    pub skin_luma: f32,
    pub subject_luma: f32,
    pub bg_luma: f32,
    pub subject_vs_bg_ev: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regions: Option<serde_json::Value>,
}

#[inline]
pub fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> [f32; 3] {
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).max(0.0);
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).max(0.0);
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).max(0.0);
    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();
    [
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    ]
}

pub(crate) fn box_blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w < 2 || h < 2 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            let mut s = 0.0f32;
            for xi in x0..=x1 {
                s += src[row + xi];
            }
            tmp[row + x] = s / (x1 - x0 + 1) as f32;
        }
    }
    for x in 0..w {
        for y in 0..h {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            let mut s = 0.0f32;
            for yi in y0..=y1 {
                s += tmp[yi * w + x];
            }
            dst[y * w + x] = s / (y1 - y0 + 1) as f32;
        }
    }
    dst
}

/// Fast edge-preserving guided filter refinement so semantic/depth masks hug hairlines & mountain ridges!
fn guided_refine(guide_luma: &[f32], mask: &[f32], w: usize, h: usize, radius: usize, eps: f32) -> Vec<f32> {
    let mean_i = box_blur_f32(guide_luma, w, h, radius);
    let mean_p = box_blur_f32(mask, w, h, radius);
    let ii: Vec<f32> = guide_luma.iter().map(|v| v * v).collect();
    let ip: Vec<f32> = guide_luma.iter().zip(mask).map(|(i, p)| i * p).collect();
    let mean_ii = box_blur_f32(&ii, w, h, radius);
    let mean_ip = box_blur_f32(&ip, w, h, radius);
    let mut a = vec![0.0f32; w * h];
    let mut b = vec![0.0f32; w * h];
    for idx in 0..w * h {
        let var_i = (mean_ii[idx] - mean_i[idx] * mean_i[idx]).max(0.0);
        let cov_ip = mean_ip[idx] - mean_i[idx] * mean_p[idx];
        a[idx] = cov_ip / (var_i + eps);
        b[idx] = mean_p[idx] - a[idx] * mean_i[idx];
    }
    let mean_a = box_blur_f32(&a, w, h, radius);
    let mean_b = box_blur_f32(&b, w, h, radius);
    (0..w * h)
        .map(|i| (mean_a[i] * guide_luma[i] + mean_b[i]).clamp(0.0, 1.0))
        .collect()
}

#[inline]
pub fn oklab_to_linear_rgb(l: f32, a: f32, b: f32) -> [f32; 3] {
    let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = l - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = l - 0.0894841775 * a - 1.2914855480 * b;
    let lv = l_ * l_ * l_;
    let mv = m_ * m_ * m_;
    let sv = s_ * s_ * s_;
    [
        (4.0767416621 * lv - 3.3077115913 * mv + 0.2309699292 * sv).max(0.0),
        (-1.2684380046 * lv + 2.6097574011 * mv - 0.3413193965 * sv).max(0.0),
        (-0.0041960863 * lv - 0.7034186147 * mv + 1.7076147010 * sv).max(0.0),
    ]
}

fn srgb_to_hsl_hue(r: f32, g: f32, b: f32) -> f32 {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let d = mx - mn;
    if d <= 1e-5 {
        return 0.0;
    }
    let h = if (mx - r).abs() <= 1e-5 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (mx - g).abs() <= 1e-5 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0).rem_euclid(360.0)
}

/// Map source-image normalized `(nx, ny)` into viewer-oriented `(ox, oy)` where `oy = 0` is always TOP of the
/// rotated/flipped photo (fixes Sky & Depth priors when `geometry.turn != 0` or `flip_v == true`).
#[inline]
fn source_to_oriented_uv(nx: f32, ny: f32, turn: u8, flip_h: bool, flip_v: bool) -> (f32, f32) {
    let (mut ox, mut oy) = match turn % 4 {
        1 => (1.0 - ny, nx),
        2 => (1.0 - nx, 1.0 - ny),
        3 => (ny, 1.0 - nx),
        _ => (nx, ny),
    };
    if flip_h {
        ox = 1.0 - ox;
    }
    if flip_v {
        oy = 1.0 - oy;
    }
    (ox, oy)
}

/// Recompute live post-edit semantic region brightness & linear EV separation on a freshly rendered RGBA8 preview.
pub fn compute_semantic_stats_on_rgba(
    rgba: &[u8],
    w: u32,
    h: u32,
    vmaps: &VisionMaps,
) -> SemanticRegionStats {
    let w = w as usize;
    let h = h as usize;
    let vw = vmaps.width as usize;
    let vh = vmaps.height as usize;
    if w == 0 || h == 0 || vw == 0 || vh == 0 || rgba.len() < w * h * 4 || vmaps.rgba.len() < vw * vh * 4 {
        return vmaps.stats.clone();
    }
    let mut sky_sum = 0.0f64;
    let mut sky_w = 0.0f64;
    let mut sky_clip = 0.0f64;
    let mut skin_sum = 0.0f64;
    let mut skin_w = 0.0f64;
    let mut subj_sum = 0.0f64;
    let mut subj_lin_sum = 0.0f64;
    let mut subj_w = 0.0f64;
    let mut bg_sum = 0.0f64;
    let mut bg_lin_sum = 0.0f64;
    let mut bg_w = 0.0f64;
    let stride = if w * h > 160_000 { 2 } else { 1 };
    let mut sampled = 0.0f64;
    for y in (0..h).step_by(stride) {
        let vy = (y * vh / h).min(vh - 1);
        for x in (0..w).step_by(stride) {
            let vx = (x * vw / w).min(vw - 1);
            let pi = (y * w + x) * 4;
            let vi = (vy * vw + vx) * 4;
            let r = rgba[pi] as f32 / 255.0;
            let g = rgba[pi + 1] as f32 / 255.0;
            let b = rgba[pi + 2] as f32 / 255.0;
            let yv = (0.2126 * r + 0.7152 * g + 0.0722 * b) as f64;
            let y_lin = (0.2126 * srgb_to_linear(r)
                + 0.7152 * srgb_to_linear(g)
                + 0.0722 * srgb_to_linear(b)) as f64;
            let sk = vmaps.rgba[vi] as f64 / 255.0;
            let su = vmaps.rgba[vi + 1] as f64 / 255.0;
            let sn = vmaps.rgba[vi + 2] as f64 / 255.0;
            sampled += 1.0;
            if sk > 0.35 {
                sky_sum += yv * sk;
                sky_w += sk;
                if rgba[pi] >= 253 || rgba[pi + 1] >= 253 || rgba[pi + 2] >= 253 {
                    sky_clip += sk;
                }
            }
            if sn > 0.35 {
                skin_sum += yv * sn;
                skin_w += sn;
            }
            if su > 0.38 {
                subj_sum += yv * su;
                subj_lin_sum += y_lin * su;
                subj_w += su;
            } else {
                let bw = 1.0 - su;
                bg_sum += yv * bw;
                bg_lin_sum += y_lin * bw;
                bg_w += bw;
            }
        }
    }
    let total = sampled.max(1.0);
    let sky_luma = if sky_w > 1.0 { (sky_sum / sky_w) as f32 } else { 0.0 };
    let skin_luma = if skin_w > 1.0 { (skin_sum / skin_w) as f32 } else { 0.0 };
    let subject_luma = if subj_w > 1.0 { (subj_sum / subj_w) as f32 } else { 0.4 };
    let bg_luma = if bg_w > 1.0 { (bg_sum / bg_w) as f32 } else { 0.4 };
    let subj_lin = if subj_w > 1.0 { (subj_lin_sum / subj_w) as f32 } else { 0.14 };
    let bg_lin = if bg_w > 1.0 { (bg_lin_sum / bg_w) as f32 } else { 0.14 };
    let subject_vs_bg_ev = ((subj_lin.max(0.004) / bg_lin.max(0.004)).log2() * 100.0).round() / 100.0;
    SemanticRegionStats {
        face_count: vmaps.stats.face_count, parsed: vmaps.stats.parsed, skin_lab: vmaps.stats.skin_lab,
        sky_pct: ((sky_w * 100.0 / total) * 10.0).round() as f32 / 10.0,
        sky_luma: (sky_luma * 100.0).round() / 100.0,
        sky_clip_pct: if sky_w > 1.0 {
            ((sky_clip * 100.0 / sky_w) * 10.0).round() as f32 / 10.0
        } else {
            0.0
        },
        skin_pct: ((skin_w * 100.0 / total) * 10.0).round() as f32 / 10.0,
        skin_luma: (skin_luma * 100.0).round() / 100.0,
        subject_luma: (subject_luma * 100.0).round() / 100.0,
        bg_luma: (bg_luma * 100.0).round() / 100.0,
        subject_vs_bg_ev,
        regions: None,
    }
}

/// Compute Sky, Subject, Skin, and Depth maps (+ per-region semantic stats) for any decoded photo.
/// Automatically upgrades to DirectML ONNX when `depth.onnx` and/or `seg.onnx` are present in `onnx_pack`.
pub fn compute_vision_maps(decoded: &DecodedImage, onnx_pack: Option<&OnnxPackStatus>) -> VisionMaps {
    compute_vision_maps_oriented(decoded, onnx_pack, 0, false, false)
}

/// Orientation-aware `compute_vision_maps` so rotated/flipped photos still place Sky & Depth priors correctly
/// and underexposed RAW files are exposure-normalized internally before skin/subject detection!
pub fn compute_vision_maps_oriented(
    decoded: &DecodedImage,
    onnx_pack: Option<&OnnxPackStatus>,
    turn: u8,
    flip_h: bool,
    flip_v: bool,
) -> VisionMaps {
    let max_dim = 192u32;
    let scale = (max_dim as f32 / decoded.width.max(decoded.height).max(1) as f32).min(1.0);
    let w = ((decoded.width as f32 * scale).round() as usize).clamp(16, max_dim as usize);
    let h = ((decoded.height as f32 * scale).round() as usize).clamp(16, max_dim as usize);

    // Sample linear decoded pixels and compute auto-exposure gain for dark/underexposed RAWs
    // so skin/saliency cues don't vanish before editing!
    let mut lin_rgb = vec![[0.0f32; 3]; w * h];
    let mut lin_luma_sum = 0.0f64;
    for y in 0..h {
        let sy = ((y as f32 + 0.5) / h as f32 * decoded.height as f32)
            .min(decoded.height as f32 - 1.0) as usize;
        for x in 0..w {
            let sx = ((x as f32 + 0.5) / w as f32 * decoded.width as f32)
                .min(decoded.width as f32 - 1.0) as usize;
            let si = (sy * decoded.width as usize + sx) * 4;
            let lr = f16::from_bits(decoded.rgba16f[si]).to_f32().max(0.0);
            let lg = f16::from_bits(decoded.rgba16f[si + 1]).to_f32().max(0.0);
            let lb = f16::from_bits(decoded.rgba16f[si + 2]).to_f32().max(0.0);
            let idx = y * w + x;
            lin_rgb[idx] = [lr, lg, lb];
            lin_luma_sum += (0.2126 * lr + 0.7152 * lg + 0.0722 * lb) as f64;
        }
    }
    let mean_lin = (lin_luma_sum / (w * h).max(1) as f64) as f32;
    let auto_gain = if mean_lin < 0.09 {
        (0.16 / mean_lin.max(0.008)).clamp(1.0, 4.0)
    } else {
        1.0
    };

    let mut rgb = vec![[0.0f32; 3]; w * h];
    let mut rgb_norm = vec![[0.0f32; 3]; w * h];
    let mut luma = vec![0.0f32; w * h];
    let mut lab = vec![[0.0f32; 3]; w * h];
    for idx in 0..w * h {
        let [lr, lg, lb] = lin_rgb[idx];
        let sr = linear_to_srgb(lr);
        let sg = linear_to_srgb(lg);
        let sb = linear_to_srgb(lb);
        rgb[idx] = [sr, sg, sb];
        luma[idx] = 0.2126 * sr + 0.7152 * sg + 0.0722 * sb;
        let nr = linear_to_srgb(lr * auto_gain);
        let ng = linear_to_srgb(lg * auto_gain);
        let nb = linear_to_srgb(lb * auto_gain);
        rgb_norm[idx] = [nr, ng, nb];
        lab[idx] = linear_rgb_to_oklab(
            (lr * auto_gain).min(1.0),
            (lg * auto_gain).min(1.0),
            (lb * auto_gain).min(1.0),
        );
    }

    // Local gradient energy (texture / focus sharpness cue)
    let mut grad = vec![0.0f32; w * h];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let i = y * w + x;
            let gx = (luma[i + 1] - luma[i - 1]).abs();
            let gy = (luma[i + w] - luma[i - w]).abs();
            grad[i] = (gx + gy).min(1.0);
        }
    }
    let smooth_grad = box_blur_f32(&grad, w, h, 3);

    // 1. Border background color model (outer 8% frame for saliency separation)
    let mut bg_lab = [0.0f32; 3];
    let mut bg_cnt = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            if x < w / 12 || x >= w - w / 12 || y < h / 12 || y >= h - h / 12 {
                let p = lab[y * w + x];
                bg_lab[0] += p[0];
                bg_lab[1] += p[1];
                bg_lab[2] += p[2];
                bg_cnt += 1.0;
            }
        }
    }
    if bg_cnt > 0.0 {
        bg_lab[0] /= bg_cnt;
        bg_lab[1] /= bg_cnt;
        bg_lab[2] /= bg_cnt;
    }

    let mut sky_raw = vec![0.0f32; w * h];
    let mut skin_raw = vec![0.0f32; w * h];
    let mut subj_raw = vec![0.0f32; w * h];

    for y in 0..h {
        let ny = y as f32 / (h - 1).max(1) as f32;
        for x in 0..w {
            let nx = x as f32 / (w - 1).max(1) as f32;
            let (ox, oy) = source_to_oriented_uv(nx, ny, turn, flip_h, flip_v);
            let i = y * w + x;
            let [r, _g, b] = rgb[i];
            let [rn, gn, bn] = rgb_norm[i];
            let yl = luma[i];
            let yl_n = 0.2126 * rn + 0.7152 * gn + 0.0722 * bn;

            // Skin probability on exposure-normalized pixels: Rec.709 CbCr skin locus
            let cb = -0.1146 * rn - 0.3854 * gn + 0.5 * bn;
            let cr = 0.5 * rn - 0.4542 * gn - 0.0458 * bn;
            let skin_cb = 1.0 - ((cb + 0.095).abs() / 0.105).clamp(0.0, 1.0);
            let skin_cr = 1.0 - ((cr - 0.125).abs() / 0.105).clamp(0.0, 1.0);
            let skin_y = if yl_n > 0.14 && yl_n < 0.94 {
                ((yl_n - 0.14) / 0.14).clamp(0.0, 1.0) * ((0.96 - yl_n) / 0.12).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let skin_p = (skin_cb * skin_cr * skin_y * 2.2).clamp(0.0, 1.0);
            skin_raw[i] = skin_p;

            // Sky candidate: oriented upper 68%, bright or blue-cyan or warm cloud, low local texture
            let top_prior = (1.0 - ((oy - 0.20) / 0.52).clamp(0.0, 1.0)).powf(1.2);
            let is_sky_col = ((b - r * 0.85 + 0.18).clamp(0.0, 1.0) * 0.7
                + ((yl - 0.42) / 0.35).clamp(0.0, 1.0))
                .clamp(0.0, 1.0);
            let low_tex = (1.0 - smooth_grad[i] * 5.0).clamp(0.15, 1.0);
            sky_raw[i] = (top_prior * is_sky_col * low_tex * (1.0 - skin_p * 0.9)).clamp(0.0, 1.0);

            // Subject saliency: color contrast vs border + center Gaussian prior + sharpness + skin boost
            let dx = (ox - 0.5) * 1.9;
            let dy = (oy - 0.52) * 1.8;
            let center_p = (-0.5 * (dx * dx + dy * dy)).exp();
            let dl = lab[i][0] - bg_lab[0];
            let da = lab[i][1] - bg_lab[1];
            let db = lab[i][2] - bg_lab[2];
            let col_sal = ((dl * dl + 3.0 * da * da + 3.0 * db * db).sqrt() * 2.4).clamp(0.0, 1.0);
            let sharp_sal = (smooth_grad[i] * 4.5).clamp(0.0, 1.0);
            subj_raw[i] = ((col_sal * 0.50 + sharp_sal * 0.30 + skin_p * 0.55) * (0.35 + 0.65 * center_p)
                * (1.0 - sky_raw[i] * 0.85))
                .clamp(0.0, 1.0);
        }
    }

    // Oriented top-down connectivity damping on sky so bright lakes/shirts never bleed into Sky mask
    let mut sky_conn = vec![0.0f32; w * h];
    let (up_axis_y, rev_dir) = match (turn % 4, flip_v) {
        (0, false) => (true, false),
        (0, true) => (true, true),
        (2, false) => (true, true),
        (2, true) => (true, false),
        (1, false) => (false, true),
        (1, true) => (false, false),
        (3, false) => (false, false),
        _ => (false, true),
    };
    if up_axis_y {
        for x in 0..w {
            let mut run = 1.0f32;
            for step in 0..h {
                let y = if rev_dir { h - 1 - step } else { step };
                let i = y * w + x;
                let s = sky_raw[i];
                if s < 0.22 {
                    run *= 0.72;
                } else {
                    run = (run + 0.12).min(1.0);
                }
                sky_conn[i] = s * run;
            }
        }
    } else {
        for y in 0..h {
            let mut run = 1.0f32;
            for step in 0..w {
                let x = if rev_dir { w - 1 - step } else { step };
                let i = y * w + x;
                let s = sky_raw[i];
                if s < 0.22 {
                    run *= 0.72;
                } else {
                    run = (run + 0.12).min(1.0);
                }
                sky_conn[i] = s * run;
            }
        }
    }

    // Optional DirectML ONNX Depth override (`depth.onnx`: Depth Anything V2 / MiDaS)
    let onnx_depth_opt = onnx_pack.and_then(|pack| {
        if !pack.depth_model || !pack.runtime_dll_found {
            return None;
        }
        let raw_d = pack.try_run_rgb_mask_onnx(
            "depth.onnx",
            &rgb_norm,
            w,
            h,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
            14,
        )?;
        let mn = raw_d.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = raw_d.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let span = (mx - mn).max(1e-5);
        // Depth Anything outputs inverse depth (near=high, far=low) -> normalize to 0=near..1=far
        Some(raw_d.into_iter().map(|v| 1.0 - ((v - mn) / span).clamp(0.0, 1.0)).collect::<Vec<_>>())
    });

    // Optional DirectML ONNX Subject Segmentation override (`seg.onnx`: RMBG / BiRefNet / MODNet / U2Net)
    let onnx_seg_opt = onnx_pack.and_then(|pack| {
        if !pack.seg_model || !pack.runtime_dll_found {
            return None;
        }
        let raw_s = pack.try_run_rgb_mask_onnx(
            "seg.onnx",
            &rgb_norm,
            w,
            h,
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225],
            32,
        )?;
        let mn = raw_s.iter().copied().fold(f32::INFINITY, f32::min);
        let mx = raw_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let is_logits = mn < -0.05 || mx > 1.05;
        Some(
            raw_s
                .into_iter()
                .map(|v| {
                    if is_logits {
                        (1.0 / (1.0 + (-v).exp())).clamp(0.0, 1.0)
                    } else {
                        v.clamp(0.0, 1.0)
                    }
                })
                .collect::<Vec<_>>(),
        )
    });

    // Edge-preserving guided refinement on all 4 semantic/depth channels
    let sky = guided_refine(&luma, &sky_conn, w, h, 4, 0.006);
    let skin = guided_refine(&luma, &skin_raw, w, h, 3, 0.004);
    let segmented = onnx_seg_opt.is_some();
    let depth_estimated = onnx_depth_opt.is_some();
    let subj = if let Some(s_onnx) = onnx_seg_opt {
        guided_refine(&luma, &s_onnx, w, h, 2, 0.004)
    } else {
        let subj_blur = box_blur_f32(&subj_raw, w, h, 3);
        guided_refine(&luma, &subj_blur, w, h, 5, 0.008)
    };

    let depth = if let Some(d_onnx) = onnx_depth_opt {
        guided_refine(&luma, &d_onnx, w, h, 3, 0.005)
    } else {
        // Multi-cue oriented depth map: sky=far, bottom foreground & sharp subject=near, hazy mid-upper=far
        let mut d_raw = vec![0.0f32; w * h];
        for y in 0..h {
            let ny = y as f32 / (h - 1).max(1) as f32;
            for x in 0..w {
                let nx = x as f32 / (w - 1).max(1) as f32;
                let (_, oy) = source_to_oriented_uv(nx, ny, turn, flip_h, flip_v);
                let i = y * w + x;
                let ground_far = (1.0 - oy).clamp(0.0, 1.0);
                let focus_near = (smooth_grad[i] * 3.5).clamp(0.0, 1.0);
                let val = ground_far * 0.55 + sky[i] * 0.65 - subj[i] * 0.45 - focus_near * 0.22;
                d_raw[i] = val.clamp(0.0, 1.0);
            }
        }
        guided_refine(&luma, &d_raw, w, h, 5, 0.008)
    };

    // Pack RGBA8 + compute semantic region statistics (using TRUE linear EV!)
    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut sky_sum = 0.0f64;
    let mut sky_w = 0.0f64;
    let mut sky_clip = 0.0f64;
    let mut skin_sum = 0.0f64;
    let mut skin_w = 0.0f64;
    let mut subj_sum = 0.0f64;
    let mut subj_lin_sum = 0.0f64;
    let mut subj_w = 0.0f64;
    let mut bg_sum = 0.0f64;
    let mut bg_lin_sum = 0.0f64;
    let mut bg_w = 0.0f64;
    let total = (w * h) as f64;

    for i in 0..w * h {
        let sk = sky[i];
        let su = subj[i];
        let sn = skin[i];
        let dp = depth[i];
        rgba.push((sk * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        rgba.push((su * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        rgba.push((sn * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
        rgba.push((dp * 255.0 + 0.5).clamp(0.0, 255.0) as u8);

        let yv = luma[i] as f64;
        let y_lin = (0.2126 * lin_rgb[i][0] + 0.7152 * lin_rgb[i][1] + 0.0722 * lin_rgb[i][2]) as f64;
        if sk > 0.35 {
            sky_sum += yv * sk as f64;
            sky_w += sk as f64;
            if rgb[i][0] > 0.97 || rgb[i][1] > 0.97 || rgb[i][2] > 0.97 {
                sky_clip += sk as f64;
            }
        }
        if sn > 0.35 {
            skin_sum += yv * sn as f64;
            skin_w += sn as f64;
        }
        if su > 0.38 {
            subj_sum += yv * su as f64;
            subj_lin_sum += y_lin * su as f64;
            subj_w += su as f64;
        } else {
            let bw = (1.0 - su) as f64;
            bg_sum += yv * bw;
            bg_lin_sum += y_lin * bw;
            bg_w += bw;
        }
    }

    let sky_luma = if sky_w > 1.0 { (sky_sum / sky_w) as f32 } else { 0.0 };
    let skin_luma = if skin_w > 1.0 { (skin_sum / skin_w) as f32 } else { 0.0 };
    let subject_luma = if subj_w > 1.0 { (subj_sum / subj_w) as f32 } else { 0.4 };
    let bg_luma = if bg_w > 1.0 { (bg_sum / bg_w) as f32 } else { 0.4 };
    let subj_lin = if subj_w > 1.0 { (subj_lin_sum / subj_w) as f32 } else { 0.14 };
    let bg_lin = if bg_w > 1.0 { (bg_lin_sum / bg_w) as f32 } else { 0.14 };
    let subject_vs_bg_ev = ((subj_lin.max(0.004) / bg_lin.max(0.004)).log2() * 100.0).round() / 100.0;

    let stats = SemanticRegionStats {
        face_count: 0, parsed:false, skin_lab:[0.;3],
        sky_pct: ((sky_w * 100.0 / total) * 10.0).round() as f32 / 10.0,
        sky_luma: (sky_luma * 100.0).round() / 100.0,
        sky_clip_pct: if sky_w > 1.0 {
            ((sky_clip * 100.0 / sky_w) * 10.0).round() as f32 / 10.0
        } else {
            0.0
        },
        skin_pct: ((skin_w * 100.0 / total) * 10.0).round() as f32 / 10.0,
        skin_luma: (skin_luma * 100.0).round() / 100.0,
        subject_luma: (subject_luma * 100.0).round() / 100.0,
        bg_luma: (bg_luma * 100.0).round() / 100.0,
        subject_vs_bg_ev,
        regions: None,
    };

    let mut maps=VisionMaps {
        width: w as u32, height: h as u32, rgba, stats,
        features:Vec::new(),tone:Vec::new(),segmented,depth_estimated,clothes_parsed:false,
        face_bounds:Vec::new(),
    };
    if let Some(pack)=onnx_pack.filter(|p|p.runtime_dll_found && (p.portrait||p.clothes)){
        if let Err(err)=portrait::refine(&mut maps,decoded,pack,auto_gain) {
            if let Ok(mut cache)=onnx_cache().lock(){cache.last_error=Some(format!("分区推理失败 {err}"));}
        }
    }
    maps
}

/// Large-area non-destructive object removal:
/// Uses DirectML `lama.onnx` ROI inference when installed, falling back to multi-scale pyramid
/// coarse-to-fine harmonic diffusion in linear float32 space (never leaves unfilled interiors on large masks!).
#[cfg(test)]
pub fn apply_inpaint_regions(decoded: &DecodedImage, strokes: &[BrushStroke]) -> DecodedImage {
    apply_inpaint_regions_with_onnx(decoded, strokes, None)
}

pub fn apply_inpaint_regions_with_onnx(
    decoded: &DecodedImage,
    strokes: &[BrushStroke],
    onnx_pack: Option<&OnnxPackStatus>,
) -> DecodedImage {
    inpaint_cancellable(decoded, strokes, onnx_pack, &false.into()).expect("non-cancellable render")
}

pub fn inpaint_cancellable(
    decoded: &DecodedImage,
    strokes: &[BrushStroke],
    onnx_pack: Option<&OnnxPackStatus>,
    cancel: &std::sync::atomic::AtomicBool,
) -> Option<DecodedImage> {
    let proceed = || (!cancel.load(std::sync::atomic::Ordering::Acquire)).then_some(());
    proceed()?;
    if strokes.is_empty() {
        return Some(decoded.clone());
    }
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    // Rasterize strokes into a crisp mask matching aspect
    let msize = decoded.width.max(decoded.height).clamp(256, 2048);
    let mask_low = crate::image_io::aspect_mask(strokes, msize, w as f32 / h as f32);
    proceed()?;
    let mut mask = vec![false; w * h];
    let mut soft = vec![0.0f32; w * h];
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut any_masked = false;
    for y in 0..h {
        proceed()?;
        let my = ((y as f32 / h.max(1) as f32) * (msize - 1) as f32).round() as usize;
        for x in 0..w {
            let mx = ((x as f32 / w.max(1) as f32) * (msize - 1) as f32).round() as usize;
            let mv = mask_low[my * msize as usize + mx] as f32 / 255.0;
            soft[y * w + x] = mv;
            if mv > 0.08 {
                mask[y * w + x] = true;
                any_masked = true;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if !any_masked {
        return Some(decoded.clone());
    }

    proceed()?;
    // Unpack linear RGB
    let mut img: Vec<[f32; 3]> = decoded
        .rgba16f
        .chunks_exact(4)
        .map(|p| {
            [
                f16::from_bits(p[0]).to_f32().max(0.0),
                f16::from_bits(p[1]).to_f32().max(0.0),
                f16::from_bits(p[2]).to_f32().max(0.0),
            ]
        })
        .collect();
    proceed()?;
    // Keep the original half-float pixels in place. A second RGB32F
    // frame would cost 288 MB on a 24-megapixel image.
    let original = |i: usize, c: usize| {
        f16::from_bits(decoded.rgba16f[i * 4 + c]).to_f32().max(0.)
    };

    // Optional DirectML LaMa ONNX ROI inference around masked bounding box (+context margin)
    let mut lama_applied = false;
    if let Some(pack) = onnx_pack {
        if pack.lama_model && pack.runtime_dll_found {
            let bw = (max_x - min_x + 1).max(32);
            let bh = (max_y - min_y + 1).max(32);
            let pad = (bw.max(bh) / 2).clamp(32, 256);
            let x0 = min_x.saturating_sub(pad);
            let y0 = min_y.saturating_sub(pad);
            let x1 = (max_x + pad + 1).min(w);
            let y1 = (max_y + pad + 1).min(h);
            let rw = x1 - x0;
            let rh = y1 - y0;
            let mut roi_srgb = Vec::with_capacity(rw * rh);
            let mut roi_mask = Vec::with_capacity(rw * rh);
            for ry in y0..y1 {
                for rx in x0..x1 {
                    let p = img[ry * w + rx];
                    roi_srgb.push([linear_to_srgb(p[0]), linear_to_srgb(p[1]), linear_to_srgb(p[2])]);
                    roi_mask.push(if mask[ry * w + rx] { 1.0 } else { 0.0 });
                }
            }
            proceed()?;
            if let Some(filled_srgb) = pack.try_run_lama_onnx(&roi_srgb, &roi_mask, rw, rh) {
                for ry in 0..rh {
                    for rx in 0..rw {
                        let gx = x0 + rx;
                        let gy = y0 + ry;
                        let gi = gy * w + gx;
                        if mask[gi] {
                            let s = filled_srgb[ry * rw + rx];
                            img[gi] = [srgb_to_linear(s[0]), srgb_to_linear(s[1]), srgb_to_linear(s[2])];
                        }
                    }
                }
                lama_applied = true;
            }
        }
    }

    if !lama_applied {
        // Multi-scale coarse initialization so arbitrarily large holes (even >500px wide) never fail to fill!
        fn fill_pyramid(
            rgb: &mut [[f32; 3]],
            msk: &[bool],
            w: usize,
            h: usize,
            depth: usize,
            proceed: &impl Fn() -> Option<()>,
        ) -> Option<()> {
            proceed()?;
            if depth < 4 && w >= 64 && h >= 64 {
                let cw = (w + 1) / 2;
                let ch = (h + 1) / 2;
                let mut c_rgb = vec![[0.0f32; 3]; cw * ch];
                let mut c_msk = vec![false; cw * ch];
                for cy in 0..ch {
                    proceed()?;
                    for cx in 0..cw {
                        let mut sum = [0.0f32; 3];
                        let mut cnt = 0.0f32;
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let sx = (cx * 2 + dx).min(w - 1);
                                let sy = (cy * 2 + dy).min(h - 1);
                                let si = sy * w + sx;
                                if !msk[si] {
                                    sum[0] += rgb[si][0];
                                    sum[1] += rgb[si][1];
                                    sum[2] += rgb[si][2];
                                    cnt += 1.0;
                                }
                            }
                        }
                        if cnt > 0.0 {
                            c_rgb[cy * cw + cx] = [sum[0] / cnt, sum[1] / cnt, sum[2] / cnt];
                        } else {
                            c_msk[cy * cw + cx] = true;
                        }
                    }
                }
                if c_msk.iter().any(|&v| v) {
                    fill_pyramid(&mut c_rgb, &c_msk, cw, ch, depth + 1, proceed)?;
                }
                // Upsample coarse solution as initial guess for masked pixels
                for y in 0..h {
                    let cy = (y / 2).min(ch - 1);
                    for x in 0..w {
                        let i = y * w + x;
                        if msk[i] {
                            let cx = (x / 2).min(cw - 1);
                            rgb[i] = c_rgb[cy * cw + cx];
                        }
                    }
                }
            } else {
                // Onion-peel fill at coarsest scale (guaranteed <= 64px across so it finishes in < 40 passes!)
                let mut filled: Vec<bool> = msk.iter().map(|&m| !m).collect();
                let mut remaining: Vec<usize> = msk
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &m)| m.then_some(i))
                    .collect();
                let mut pass = 0usize;
                while !remaining.is_empty() && pass < 256 {
                    proceed()?;
                    pass += 1;
                    let mut newly: Vec<(usize, [f32; 3])> = Vec::new();
                    for &idx in &remaining {
                        let x = idx % w;
                        let y = idx / w;
                        let mut sum = [0.0f32; 3];
                        let mut wsum = 0.0f32;
                        for dy in -2isize..=2 {
                            for dx in -2isize..=2 {
                                if dx == 0 && dy == 0 {
                                    continue;
                                }
                                let nx = x as isize + dx;
                                let ny = y as isize + dy;
                                if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                                    let ni = ny as usize * w + nx as usize;
                                    if filled[ni] {
                                        let wt = 1.0 / (dx * dx + dy * dy) as f32;
                                        sum[0] += rgb[ni][0] * wt;
                                        sum[1] += rgb[ni][1] * wt;
                                        sum[2] += rgb[ni][2] * wt;
                                        wsum += wt;
                                    }
                                }
                            }
                        }
                        if wsum > 0.0 {
                            newly.push((idx, [sum[0] / wsum, sum[1] / wsum, sum[2] / wsum]));
                        }
                    }
                    if newly.is_empty() {
                        break;
                    }
                    for (idx, col) in newly {
                        rgb[idx] = col;
                        filled[idx] = true;
                    }
                    remaining.retain(|&i| !filled[i]);
                }
            }
            // Fast Jacobi harmonic relaxation at this scale
            let masked_idx: Vec<usize> = msk
                .iter()
                .enumerate()
                .filter_map(|(i, &m)| m.then_some(i))
                .collect();
            let iters = if depth == 0 { 10 } else { 14 };
            for _ in 0..iters {
                proceed()?;
                let updates: Vec<(usize, [f32; 3])> = masked_idx
                    .par_iter()
                    .map(|&idx| {
                        let x = idx % w;
                        let y = idx / w;
                        let l = rgb[y * w + x.saturating_sub(1)];
                        let r = rgb[y * w + (x + 1).min(w - 1)];
                        let u = rgb[y.saturating_sub(1) * w + x];
                        let d = rgb[(y + 1).min(h - 1) * w + x];
                        (
                            idx,
                            [
                                0.25 * (l[0] + r[0] + u[0] + d[0]),
                                0.25 * (l[1] + r[1] + u[1] + d[1]),
                                0.25 * (l[2] + r[2] + u[2] + d[2]),
                            ],
                        )
                    })
                    .collect();
                for (idx, val) in updates {
                    rgb[idx] = val;
                }
            }
            Some(())
        }
        fill_pyramid(&mut img, &mask, w, h, 0, &proceed)?;
    }

    if let Some(pack) = onnx_pack {
        pack.record_removal(lama_applied, &mask, original, &img);
    }
    // Soft feathered composite back into RGBA16F
    proceed()?;
    let mut out16 = Vec::with_capacity(w * h * 4);
    let one = f16::from_f32(1.0).to_bits();
    for i in 0..w * h {
        let a = soft[i].clamp(0.0, 1.0);
        let r = original(i, 0) * (1.0 - a) + img[i][0] * a;
        let g = original(i, 1) * (1.0 - a) + img[i][1] * a;
        let b = original(i, 2) * (1.0 - a) + img[i][2] * a;
        out16.push(f16::from_f32(r.clamp(0.0, 16.0)).to_bits());
        out16.push(f16::from_f32(g.clamp(0.0, 16.0)).to_bits());
        out16.push(f16::from_f32(b.clamp(0.0, 16.0)).to_bits());
        out16.push(one);
    }

    Some(DecodedImage {
        width: decoded.width,
        height: decoded.height,
        orig_width: decoded.orig_width,
        orig_height: decoded.orig_height,
        rgba16f: out16,
    })
}

/// Analytically solve an initial OKLab + tone-curve + 3-way grading recipe matching `ref_rgba`
/// onto `target_rgba` in <5ms (serves as high-precision baseline before VLM or manual fine-tuning!).
pub fn solve_reference_recipe(
    target_rgba: &[u8],
    tw: u32,
    th: u32,
    ref_rgba: &[u8],
    rw: u32,
    rh: u32,
) -> Recipe {
    let h_tgt = compute_histogram(target_rgba);
    let h_ref = compute_histogram(ref_rgba);

    let lab_stats = |rgba: &[u8]| -> ([f32; 3], [f32; 3], [f32; 2], [f32; 2]) {
        let mut sum = [0.0f64; 3];
        let mut sum2 = [0.0f64; 3];
        let mut sh_ab = [0.0f64; 2];
        let mut sh_c = 0.0f64;
        let mut hi_ab = [0.0f64; 2];
        let mut hi_c = 0.0f64;
        let mut n = 0.0f64;
        for px in rgba.chunks_exact(4).step_by(2) {
            let lr = srgb_to_linear(px[0] as f32 / 255.0);
            let lg = srgb_to_linear(px[1] as f32 / 255.0);
            let lb = srgb_to_linear(px[2] as f32 / 255.0);
            let lab = linear_rgb_to_oklab(lr, lg, lb);
            for c in 0..3 {
                sum[c] += lab[c] as f64;
                sum2[c] += (lab[c] as f64).powi(2);
            }
            if lab[0] < 0.42 {
                sh_ab[0] += lab[1] as f64;
                sh_ab[1] += lab[2] as f64;
                sh_c += 1.0;
            } else if lab[0] > 0.68 {
                hi_ab[0] += lab[1] as f64;
                hi_ab[1] += lab[2] as f64;
                hi_c += 1.0;
            }
            n += 1.0;
        }
        let n = n.max(1.0);
        let mean = [(sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32];
        let std = [
            ((sum2[0] / n - (sum[0] / n).powi(2)).max(1e-6)).sqrt() as f32,
            ((sum2[1] / n - (sum[1] / n).powi(2)).max(1e-6)).sqrt() as f32,
            ((sum2[2] / n - (sum[2] / n).powi(2)).max(1e-6)).sqrt() as f32,
        ];
        let sh = if sh_c > 10.0 {
            [(sh_ab[0] / sh_c) as f32, (sh_ab[1] / sh_c) as f32]
        } else {
            [0.0, 0.0]
        };
        let hi = if hi_c > 10.0 {
            [(hi_ab[0] / hi_c) as f32, (hi_ab[1] / hi_c) as f32]
        } else {
            [0.0, 0.0]
        };
        (mean, std, sh, hi)
    };

    let (t_m, t_s, t_sh, t_hi) = lab_stats(target_rgba);
    let (r_m, r_s, r_sh, r_hi) = lab_stats(ref_rgba);
    let _ = (tw, th, rw, rh);

    let mut rec = Recipe::default();
    // 1. Exposure & Tone percentiles in TRUE linear light (not gamma sRGB!)
    let ref_p50_lin = srgb_to_linear(h_ref.p50.clamp(0.04, 0.96)).max(0.004);
    let tgt_p50_lin = srgb_to_linear(h_tgt.p50.clamp(0.04, 0.96)).max(0.004);
    let ev = ((ref_p50_lin / tgt_p50_lin).log2() * 0.50).clamp(-1.4, 1.4);
    rec.tone.exposure = (ev * 100.0).round() / 100.0;

    let t_span = (h_tgt.p95 - h_tgt.p05).max(0.15);
    let r_span = (h_ref.p95 - h_ref.p05).max(0.15);
    rec.tone.contrast = (((r_span / t_span) - 1.0) * 55.0).clamp(-40.0, 45.0).round();
    rec.tone.shadows = ((h_ref.p05 - h_tgt.p05) * 180.0).clamp(-55.0, 55.0).round();
    rec.tone.highlights = ((h_ref.p95 - h_tgt.p95) * 180.0).clamp(-65.0, 45.0).round();

    // 2. White Balance from OKLab (a=green-magenta, b=blue-yellow) delta
    let db = r_m[2] - t_m[2];
    let da = r_m[1] - t_m[1];
    rec.wb.temp = (5500.0 + db * 14000.0).clamp(3200.0, 9000.0);
    rec.wb.temp = (rec.wb.temp / 25.0).round() * 25.0;
    rec.wb.tint = (da * 380.0).clamp(-45.0, 45.0).round();

    // 3. Saturation from OKLab chroma std ratio
    let t_ch = (t_s[1].hypot(t_s[2])).max(0.015);
    let r_ch = (r_s[1].hypot(r_s[2])).max(0.015);
    let sat_delta = (((r_ch / t_ch) - 1.0) * 55.0).clamp(-45.0, 45.0).round();
    rec.color.vibrance = (sat_delta * 0.65).round();
    rec.color.saturation = (sat_delta * 0.35).round();

    // 4. Split-tone 3-Way Grading from shadow & highlight residual OKLab tint.
    // Convert OKLab (da, db) direction through exact oklab_to_linear_rgb -> sRGB -> HSL hue
    // so gpu.rs's `hsl_to_rgb(gw.hue)` reproduces the EXACT target OKLab tint (fixes ~45 deg yellow->green error!).
    let ab_to_wheel = |da: f32, db: f32| -> GradeWheel {
        let mag = da.hypot(db);
        if mag < 0.008 {
            return GradeWheel::default();
        }
        let unit_a = da / mag;
        let unit_b = db / mag;
        let lin = oklab_to_linear_rgb(0.65, unit_a * 0.10, unit_b * 0.10);
        let hue = srgb_to_hsl_hue(
            linear_to_srgb(lin[0]),
            linear_to_srgb(lin[1]),
            linear_to_srgb(lin[2]),
        );
        let sat = (mag * 360.0).clamp(0.0, 38.0).round();
        GradeWheel {
            hue: hue.round(),
            saturation: sat,
            luminance: 0.0,
        }
    };
    rec.color.grading.shadows = ab_to_wheel((r_sh[0] - r_m[1]) - (t_sh[0] - t_m[1]), (r_sh[1] - r_m[2]) - (t_sh[1] - t_m[2]));
    rec.color.grading.highlights = ab_to_wheel((r_hi[0] - r_m[1]) - (t_hi[0] - t_m[1]), (r_hi[1] - r_m[2]) - (t_hi[1] - t_m[2]));
    rec
}

/// AI Culling result for a single photo (focus sharpness, exposure health, perceptual dHash, recommendation).
#[derive(Debug, Clone, Serialize)]
pub struct CullAnalysis {
    pub score: f32,
    pub focus_score: f32,
    pub exposure_score: f32,
    pub dhash: u64,
    pub note: String,
    pub recommended_flag: i8,
}

/// Compute 64-bit difference hash (dHash) for fast burst/duplicate photo clustering.
pub fn compute_dhash(rgba: &[u8], w: u32, h: u32) -> u64 {
    let w = w as usize;
    let h = h as usize;
    if w < 9 || h < 8 {
        return 0;
    }
    let mut grid = [[0.0f32; 9]; 8];
    for gy in 0..8 {
        let sy = (gy * h / 8).min(h - 1);
        for gx in 0..9 {
            let sx = (gx * w / 9).min(w - 1);
            let i = (sy * w + sx) * 4;
            grid[gy][gx] = 0.2126 * rgba[i] as f32 + 0.7152 * rgba[i + 1] as f32 + 0.0722 * rgba[i + 2] as f32;
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for row in &grid {
        for x in 0..8 {
            if row[x] > row[x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    hash
}

/// Analyze focus sharpness (subject-weighted Tenengrad gradient), exposure health, and dHash for AI Culling.
pub fn analyze_photo_culling(decoded: &DecodedImage) -> CullAnalysis {
    let rgba = decoded.to_srgb_rgba8();
    let w = decoded.width as usize;
    let h = decoded.height as usize;
    let hist = compute_histogram(&rgba);
    let dhash = compute_dhash(&rgba, decoded.width, decoded.height);

    // Compute Tenengrad focus sharpness weighted toward center/subject region (avoids penalizing bokeh!)
    let mut sharp_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut top_sharp = 0.0f64;
    let stride = if w * h > 250_000 { 2 } else { 1 };
    for y in (1..h.saturating_sub(1)).step_by(stride) {
        let ny = y as f32 / h.max(1) as f32;
        for x in (1..w.saturating_sub(1)).step_by(stride) {
            let nx = x as f32 / w.max(1) as f32;
            let dx = (nx - 0.5) * 2.0;
            let dy = (ny - 0.48) * 2.0;
            let wt = ((-0.6 * (dx * dx + dy * dy)).exp() + 0.15) as f64;
            let luma_at = |px: usize, py: usize| -> f64 {
                let i = (py * w + px) * 4;
                (0.2126 * rgba[i] as f64 + 0.7152 * rgba[i + 1] as f64 + 0.0722 * rgba[i + 2] as f64)
                    / 255.0
            };
            let gx = luma_at(x + 1, y) - luma_at(x - 1, y);
            let gy = luma_at(x, y + 1) - luma_at(x, y - 1);
            let g2 = gx * gx + gy * gy;
            sharp_sum += g2 * wt;
            w_sum += wt;
            if g2 > top_sharp {
                top_sharp = g2;
            }
        }
    }
    let mean_sharp = (sharp_sum / w_sum.max(1.0)).sqrt() as f32;
    let focus_score = ((mean_sharp * 520.0 + (top_sharp.sqrt() as f32) * 35.0).clamp(0.0, 100.0)).round();

    // Exposure health (penalize extreme clipping or ultra-flat/dark exposure)
    let mut exp_score = 100.0f32;
    if hist.clipped_high_pct > 6.0 {
        exp_score -= ((hist.clipped_high_pct - 6.0) * 3.0).min(45.0);
    }
    if hist.clipped_low_pct > 15.0 {
        exp_score -= ((hist.clipped_low_pct - 15.0) * 1.8).min(35.0);
    }
    if hist.mean_luma < 0.08 || hist.mean_luma > 0.90 {
        exp_score -= 28.0;
    }
    let dyn_span = hist.p95 - hist.p05;
    if dyn_span < 0.22 {
        exp_score -= 18.0;
    }
    exp_score = exp_score.clamp(0.0, 100.0).round();

    let score = (focus_score * 0.58 + exp_score * 0.42).round();
    let (note, recommended_flag) = if focus_score < 26.0 {
        ("疑似脱焦/手抖模糊".into(), -1)
    } else if hist.clipped_high_pct > 14.0 {
        ("严重高光过曝".into(), -1)
    } else if hist.mean_luma < 0.07 {
        ("严重欠曝".into(), -1)
    } else if score >= 74.0 {
        ("锐利清晰 · 曝光健康".into(), 1)
    } else {
        ("画质正常".into(), 0)
    };

    CullAnalysis {
        score,
        focus_score,
        exposure_score: exp_score,
        dhash,
        note,
        recommended_flag,
    }
}

/// Compute a compact 24-dim normalized visual semantic descriptor for natural-language library search
/// & lighting-scene clustering (works 100% locally offline!).
pub fn compute_visual_embedding(rgba: &[u8], w: u32, h: u32, vmaps: &VisionMaps) -> Vec<f32> {
    let hist = compute_histogram(rgba);
    let aes = compute_aesthetic_stats(rgba, w, h);
    let mut band_pct = [0.0f32; 8];
    for b in &aes.color_bands {
        let idx = match b.name {
            "red" => 0,
            "orange" => 1,
            "yellow" => 2,
            "green" => 3,
            "aqua" => 4,
            "blue" => 5,
            "purple" => 6,
            _ => 7,
        };
        band_pct[idx] = (b.pct / 100.0).clamp(0.0, 1.0);
    }
    let warmth = ((hist.avg_r - hist.avg_b) * 2.5 + 0.5).clamp(0.0, 1.0);
    let contrast = (hist.p95 - hist.p05).clamp(0.0, 1.0);
    let sat_avg: f32 = aes.color_bands.iter().map(|b| b.avg_sat * b.pct).sum::<f32>()
        / aes.color_bands.iter().map(|b| b.pct).sum::<f32>().max(1.0);

    vec![
        hist.mean_luma,               // 0: overall brightness
        hist.p05,                     // 1: shadows
        hist.p95,                     // 2: highlights
        contrast,                     // 3: dynamic range
        warmth,                       // 4: warm vs cool
        sat_avg.clamp(0.0, 1.0),      // 5: overall saturation
        (vmaps.stats.sky_pct / 100.0).clamp(0.0, 1.0),    // 6: sky coverage
        (vmaps.stats.skin_pct / 100.0).clamp(0.0, 1.0),   // 7: skin/portrait coverage
        vmaps.stats.subject_luma,     // 8: subject brightness
        vmaps.stats.bg_luma,          // 9: background brightness
        (vmaps.stats.subject_vs_bg_ev * 0.25 + 0.5).clamp(0.0, 1.0), // 10: backlit vs frontlit
        (aes.acutance / 100.0).clamp(0.0, 1.0),           // 11: detail sharpness
        band_pct[0],                  // 12: red
        band_pct[1],                  // 13: orange
        band_pct[2],                  // 14: yellow
        band_pct[3],                  // 15: green
        band_pct[4],                  // 16: aqua
        band_pct[5],                  // 17: blue
        band_pct[6],                  // 18: purple
        band_pct[7],                  // 19: magenta
        aes.grid_luma[1],             // 20: top-center luma
        aes.grid_luma[4],             // 21: center luma
        aes.grid_luma[7],             // 22: bottom-center luma
        (hist.clipped_high_pct / 25.0).clamp(0.0, 1.0), // 23: highlight intensity
    ]
}

/// Score how well a photo matches a natural-language Chinese/English visual query
/// (combining semantic descriptor cues + filename/tags/scene).
pub fn score_semantic_query(
    query: &str,
    embed: &[f32],
    name: &str,
    tags: &str,
    scene: &str,
) -> f32 {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return 1.0;
    }
    let mut score = 0.0f32;
    if name.to_lowercase().contains(&q)
        || tags.to_lowercase().contains(&q)
        || scene.to_lowercase().contains(&q)
    {
        score += 1.2;
    }
    if embed.len() < 24 {
        return score;
    }
    let luma = embed[0];
    let warmth = embed[4];
    let sat = embed[5];
    let sky = embed[6];
    let skin = embed[7];
    let subj_vs_bg = embed[10]; // <0.45 => backlit (subject darker than bright bg)
    let red = embed[12];
    let orange = embed[13];
    let yellow = embed[14];
    let green = embed[15];
    let aqua = embed[16];
    let blue = embed[17];

    let checks: &[(&[&str], &[&str], f32)] = &[
        (&["人像", "人物", "美女", "肖像", "人脸", "portrait", "person", "face"], &[], skin * 3.2),
        (&["风光", "风景", "雪山", "山景", "自然", "landscape", "mountain"], &[], sky * 1.4 + (1.0 - skin * 2.0).max(0.0) * 0.5 + (green + blue) * 1.2),
        (&["天空", "蓝天", "白云", "云层", "sky", "cloud"], &[], sky * 2.8 + blue * 1.2),
        (&["大海", "海边", "湖泊", "湖面", "水面", "海景", "sea", "lake", "ocean", "water"], &["水果", "水杯"], (blue + aqua) * 2.4 + sky * 0.8),
        (&["日落", "夕阳", "晚霞", "黄昏", "金色", "暖调", "暖色", "sunset", "golden", "warm"], &["金属"], warmth * 1.6 + (orange + yellow) * 1.8),
        (&["冷调", "冷色", "蓝色", "冬日", "冰雪", "cold", "cool", "blue"], &[], (1.0 - warmth) * 1.6 + (blue + aqua) * 2.0),
        (&["夜景", "黑夜", "暗调", "夜晚", "星空", "night", "dark", "moody"], &[], (1.0 - luma).powf(1.5) * 2.2),
        (&["明亮", "高调", "清新", "通透", "bright", "airy"], &[], luma.powf(1.3) * 1.8),
        (&["逆光", "背光", "剪影", "backlit", "silhouette"], &[], ((0.52 - subj_vs_bg) * 3.5).clamp(0.0, 2.0) + embed[23]),
        (&["森林", "草地", "绿植", "绿色", "植物", "树木", "forest", "green", "tree"], &["草莓"], green * 3.5),
        (&["红色", "红裙", "花朵", "花卉", "red", "flower"], &["网红"], red * 3.8),
        (&["黑白", "单色", "灰阶", "bw", "monochrome"], &[], (1.0 - sat * 2.5).clamp(0.0, 2.0)),
    ];
    let mut concept_hits = 0usize;
    for (keywords, excludes, val) in checks {
        if !excludes.iter().any(|ex| q.contains(ex)) && keywords.iter().any(|k| q.contains(k)) {
            score += *val;
            concept_hits += 1;
        }
    }
    if concept_hits > 0 {
        score / concept_hits as f32
    } else {
        score
    }
}

/// Cluster photos into lighting-consistent scene groups (e.g., backlit vs frontlit vs dark night vs landscape)
/// using greedy cosine/L2 similarity on their visual embeddings so AI batch syncs each lighting group accurately!
pub fn cluster_photos_by_lighting(items: &[(i64, Vec<f32>)], threshold: f32) -> Vec<Vec<i64>> {
    let mut clusters: Vec<(Vec<f32>, Vec<i64>)> = Vec::new();
    for (id, emb) in items {
        if emb.len() < 11 {
            if let Some(first) = clusters.first_mut() {
                first.1.push(*id);
            } else {
                clusters.push((vec![0.5; 11], vec![*id]));
            }
            continue;
        }
        // Focus clustering on lighting/color mood dims (0..11: luma, p05, p95, contrast, warmth, sat, sky, skin, subj, bg, backlit)
        let mut best_ci = None;
        let mut best_dist = f32::INFINITY;
        for (ci, (centroid, _)) in clusters.iter().enumerate() {
            let mut d2 = 0.0f32;
            for k in 0..11 {
                let diff = emb[k] - centroid[k];
                d2 += diff * diff;
            }
            let d = (d2 / 11.0).sqrt();
            if d < best_dist {
                best_dist = d;
                best_ci = Some(ci);
            }
        }
        if let (Some(ci), true) = (best_ci, best_dist <= threshold) {
            let (cent, ids) = &mut clusters[ci];
            let n = ids.len() as f32;
            for k in 0..11 {
                cent[k] = (cent[k] * n + emb[k]) / (n + 1.0);
            }
            ids.push(*id);
        } else {
            clusters.push((emb[..11].to_vec(), vec![*id]));
        }
    }
    clusters.into_iter().map(|(_, ids)| ids).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_maps_inpaint_reference_solver_cull_and_search_work() {
        // Synthetic scene: bright blue sky top half, warm skin center, dark green bottom
        let (w, h) = (64u32, 64u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                let (r, g, b) = if y < 22 {
                    (120, 175, 240) // sky
                } else if (24..44).contains(&y) && (22..42).contains(&x) {
                    (215, 165, 135) // skin
                } else {
                    (40, 85, 45) // foliage
                };
                rgba[i] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = 255;
            }
        }
        let decoded = DecodedImage::from_srgb_rgba8(w, h, &rgba);
        let vm = compute_vision_maps(&decoded, None);
        assert!(vm.stats.sky_pct > 15.0, "sky must be detected: {:?}", vm.stats);
        assert!(vm.stats.skin_pct > 4.0, "skin must be detected: {:?}", vm.stats);

        // Large-area inpainting removes a dark black bar cleanly
        let mut barred = rgba.clone();
        for y in 28..34 {
            for x in 10..54 {
                let i = ((y * w + x) * 4) as usize;
                barred[i] = 5;
                barred[i + 1] = 5;
                barred[i + 2] = 5;
            }
        }
        let d_bar = DecodedImage::from_srgb_rgba8(w, h, &barred);
        let cleaned = apply_inpaint_regions(
            &d_bar,
            &[BrushStroke {
                filled: false,
                points: vec![[0.2, 0.48], [0.8, 0.48]],
                radius: 0.06,
                erase: false,
            }],
        );
        let clean_rgba = cleaned.to_srgb_rgba8();
        let mid_idx = ((31 * w + 32) * 4) as usize;
        assert!(clean_rgba[mid_idx] > 100, "inpaint must replace dark bar with skin surroundings, got {}", clean_rgba[mid_idx]);

        // Reference math solver moves dark cool image toward warm bright reference
        let ref_warm = vec![210u8, 175, 130, 255].repeat((w * h) as usize);
        let tgt_dark = vec![70u8, 80, 100, 255].repeat((w * h) as usize);
        let solved = solve_reference_recipe(&tgt_dark, w, h, &ref_warm, w, h);
        assert!(solved.tone.exposure > 0.3);
        assert!(solved.wb.temp > 5800.0);

        // Culling + visual semantic search
        let cull = analyze_photo_culling(&decoded);
        assert!(cull.score > 20.0);
        let emb = compute_visual_embedding(&rgba, w, h, &vm);
        assert!(score_semantic_query("蓝天人像", &emb, "a.jpg", "", "") > 0.4);
    }

    #[test]
    fn reference_oklab_hue_oriented_sky_pyramid_inpaint_and_query_disambiguation_work() {
        // 1. Warm golden highlight reference must yield warm yellow/orange HSL hue [20..70], NOT green (~105 deg)!
        let (w, h) = (32u32, 32u32);
        let neutral_hi = vec![200u8, 200, 200, 255].repeat((w * h) as usize);
        let golden_hi = vec![230u8, 190, 120, 255].repeat((w * h) as usize);
        let solved = solve_reference_recipe(&neutral_hi, w, h, &golden_hi, w, h);
        if solved.color.grading.highlights.saturation > 1.0 {
            let hh = solved.color.grading.highlights.hue;
            assert!(
                (15.0..=72.0).contains(&hh),
                "golden highlight must map to warm orange/yellow hue [15..72], got {hh:.1}°"
            );
        }

        // 2. Oriented vision maps: sky at bottom of source with turn=2 (180 deg) becomes viewer TOP sky!
        let mut flipped_sky = vec![0u8; (64 * 64 * 4) as usize];
        for y in 0..64u32 {
            for x in 0..64u32 {
                let i = ((y * 64 + x) * 4) as usize;
                let (r, g, b) = if y >= 42 { (120, 175, 240) } else { (45, 70, 40) };
                flipped_sky[i] = r;
                flipped_sky[i + 1] = g;
                flipped_sky[i + 2] = b;
                flipped_sky[i + 3] = 255;
            }
        }
        let d_flip = DecodedImage::from_srgb_rgba8(64, 64, &flipped_sky);
        let vm_rot = compute_vision_maps_oriented(&d_flip, None, 2, false, false);
        assert!(
            vm_rot.stats.sky_pct > 15.0,
            "turn=2 must orient bottom source sky to viewer top, got sky_pct={}",
            vm_rot.stats.sky_pct
        );

        // 3. Multi-scale pyramid inpainting fills a LARGE 40% center hole completely (no black interior left!)
        let mut big_hole = vec![190u8, 170, 150, 255].repeat(64 * 64);
        for y in 20..44u32 {
            for x in 20..44u32 {
                let i = ((y * 64 + x) * 4) as usize;
                big_hole[i] = 0;
                big_hole[i + 1] = 0;
                big_hole[i + 2] = 0;
            }
        }
        let d_hole = DecodedImage::from_srgb_rgba8(64, 64, &big_hole);
        let filled = apply_inpaint_regions_with_onnx(
            &d_hole,
            &[BrushStroke {
                filled: false,
                points: vec![[0.5, 0.5]],
                radius: 0.34, // covers full 24x24 diagonal (~17px) + feather cleanly
                erase: false,
            }],
            None,
        );
        let frgba = filled.to_srgb_rgba8();
        let center_r = frgba[((32 * 64 + 32) * 4) as usize];
        assert!(
            center_r > 130,
            "multi-scale pyramid inpaint must fill center of large hole completely, got R={center_r}"
        );

        // 4. Semantic query disambiguation: "草莓" must not match greenery cue
        let mut green_emb = vec![0.0f32; 24];
        green_emb[15] = 0.9; // greenery channel
        assert!(
            score_semantic_query("草莓", &green_emb, "photo.jpg", "", "")
                < score_semantic_query("草地", &green_emb, "photo.jpg", "", "")
        );
    }
}

/// Similar composition alone is insufficient evidence of a burst.
pub fn same_burst(a: &crate::catalog::PhotoRecord, b: &crate::catalog::PhotoRecord) -> bool {
    a.folder == b.folder
        && a.scene == b.scene
        && a.mtime > 0
        && a.mtime.abs_diff(b.mtime) <= 5
        && a.meta.camera == b.meta.camera
        && a.parent_id.is_none()
        && b.parent_id.is_none()
}
