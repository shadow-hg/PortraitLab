use crate::recipe::BrushStroke;
use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use half::f16;
use image::{DynamicImage, GenericImageView, ImageEncoder};
use img_parts::{DynImage, ImageEXIF, ImageICC};
use rawler::decoders::RawDecodeParams;
use rawler::imgop::develop::{Intermediate, ProcessingStep, RawDevelop};
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Write};
use std::path::{Path, PathBuf};

pub const IMAGE_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp", "heic", "heif", "avif",
];
pub const WIC_EXTS: &[&str] = &["heic", "heif", "avif"];
pub const RAW_EXTS: &[&str] = &[
    "dng", "cr3", "cr2", "nef", "arw", "orf", "raf", "rw2", "pef", "srw", "sr2", "rwl", "iiq",
    "3fr",
];

const SRGB_ICC: &[u8] = include_bytes!("../assets/sRGB.icc");

pub fn is_supported_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    IMAGE_EXTS.contains(&lower.as_str()) || RAW_EXTS.contains(&lower.as_str())
}

pub fn is_raw_path(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    RAW_EXTS.contains(&ext.to_ascii_lowercase().as_str())
}

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = c.max(0.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PhotoMeta {
    pub make: String,
    pub camera: String,
    pub lens: String,
    pub iso: Option<u32>,
    pub focal: Option<f32>,
    pub aperture: Option<f32>,
    pub speed: String,
    pub orientation: u32,
    pub as_shot_kelvin: Option<f32>,
}

/// Built-in Lensfun-inspired optical profile lookup returning `(distortion, lens_vignette)`
/// calibrated from camera make/lens/focal-length EXIF metadata.
/// Skips smartphone cameras (whose ISP already bakes optical correction and whose tiny physical focal lengths
/// would otherwise be misclassified as full-frame ultra-wide lenses).
pub fn lookup_lensfun_profile(meta: &PhotoMeta) -> (f32, f32) {
    let make_l = meta.make.to_ascii_lowercase();
    let cam_l = meta.camera.to_ascii_lowercase();
    let is_phone = ["apple", "iphone", "samsung", "xiaomi", "huawei", "google", "pixel", "oppo", "vivo", "oneplus", "honor", "realme"]
        .iter()
        .any(|k| make_l.contains(k) || cam_l.contains(k));
    let fl = match meta.focal {
        Some(f) if f >= 10.0 => f,
        Some(_) => return (0.0, 0.0), // Physical focal length < 10mm is typically a phone/action-cam with baked ISP correction
        None => 35.0,
    };
    if is_phone {
        return (0.0, 0.0);
    }
    let lens_l = meta.lens.to_lowercase();
    let is_zoom = lens_l.contains('-') || lens_l.contains("24-70") || lens_l.contains("24-105") || lens_l.contains("16-35");
    let distortion: f32 = if fl <= 18.0 {
        if is_zoom { 22.0 } else { 15.0 }
    } else if fl <= 26.0 {
        if is_zoom { 14.0 } else { 8.0 }
    } else if fl <= 36.0 {
        if is_zoom { 6.0 } else { 3.0 }
    } else if fl <= 65.0 {
        -2.0
    } else if fl <= 135.0 {
        -6.0
    } else {
        -8.0
    };
    let ap = meta.aperture.unwrap_or(2.8);
    let open_factor = (2.8 / ap.max(1.2)).clamp(0.4, 1.8);
    let lens_vignette = if fl <= 28.0 {
        (20.0 * open_factor).clamp(6.0, 38.0)
    } else if fl <= 55.0 {
        (14.0 * open_factor).clamp(4.0, 28.0)
    } else {
        (10.0 * open_factor).clamp(4.0, 22.0)
    };
    (distortion.round(), lens_vignette.round())
}

/// Extract raw embedded ICC profile bytes from JPEG / PNG / WebP / TIFF containers.
pub fn extract_embedded_icc(path: &Path) -> Option<Vec<u8>> {
    // Prefer `image::ImageReader` decoder ICC support (handles TIFF, JPEG, PNG, WebP in one streaming pass)
    if let Ok(reader) = image::ImageReader::open(path) {
        if let Ok(reader) = reader.with_guessed_format() {
            if let Ok(mut decoder) = reader.into_decoder() {
                if let Ok(Some(icc)) = image::ImageDecoder::icc_profile(&mut decoder) {
                    if !icc.is_empty() {
                        return Some(icc);
                    }
                }
            }
        }
    }
    let bytes = std::fs::read(path).ok()?;
    let dyn_img = DynImage::from_bytes(bytes.into()).ok()??;
    dyn_img.icc_profile().map(|b| b.to_vec())
}

/// Fast check to avoid running `moxcms` on standard sRGB ICC profiles.
fn is_already_srgb_icc(icc: &[u8]) -> bool {
    // Look for common sRGB profile descriptions inside the ICC header/tag table when no wide-gamut token exists
    let lower = String::from_utf8_lossy(icc).to_ascii_lowercase();
    let has_srgb = lower.contains("srgb iec61966") || lower.contains("srgb built-in") || lower.contains("srgb2014");
    let has_wide = lower.contains("display p3")
        || lower.contains("p3 ")
        || lower.contains("adobe rgb")
        || lower.contains("prophoto")
        || lower.contains("rec2020")
        || lower.contains("bt.2020")
        || lower.contains("romm");
    has_srgb && !has_wide
}

/// Extract raw EXIF metadata segment from JPEG / PNG / WebP containers so exports preserve camera metadata!
pub fn extract_raw_exif(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    let dyn_img = DynImage::from_bytes(bytes.into()).ok()??;
    dyn_img.exif().map(|b| b.to_vec())
}

/// Transform non-sRGB encoded RGB float32 `[0..1]` pixels (e.g. Display P3 / Adobe RGB / ProPhoto RGB)
/// into accurate standard sRGB using pure-Rust SIMD `moxcms` before linearizing for the DX12 GPU.
fn convert_icc_to_srgb_inplace(rgb_srgb_encoded: &mut [[f32; 3]], icc_bytes: &[u8]) {
    if icc_bytes.len() < 128 || is_already_srgb_icc(icc_bytes) {
        return;
    }
    let Ok(src_prof) = moxcms::ColorProfile::new_from_slice(icc_bytes) else {
        return;
    };
    let dst_prof = moxcms::ColorProfile::new_srgb();
    let Ok(xform) = src_prof.create_transform_f32(
        moxcms::Layout::Rgb,
        &dst_prof,
        moxcms::Layout::Rgb,
        moxcms::TransformOptions::default(),
    ) else {
        return;
    };
    let flat_in: Vec<f32> = rgb_srgb_encoded
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut flat_out = vec![0.0f32; flat_in.len()];
    if xform.transform(&flat_in, &mut flat_out).is_ok() {
        for (dst, chunk) in rgb_srgb_encoded.iter_mut().zip(flat_out.chunks_exact(3)) {
            *dst = [
                chunk[0].clamp(0.0, 1.0),
                chunk[1].clamp(0.0, 1.0),
                chunk[2].clamp(0.0, 1.0),
            ];
        }
    }
}

/// Native Windows 11 WIC decoder for HEIC / HEIF / AVIF using built-in OS codecs,
/// also extracting any embedded Display P3 / wide-gamut ICC profile via `IWICColorContext`.
#[cfg(windows)]
fn decode_via_wic(path: &Path, preview: Option<u32>) -> Result<(DynamicImage, Option<Vec<u8>>)> {
    use windows::core::{HSTRING, Interface};
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_WICPixelFormat32bppRGBA, IWICColorContext,
        IWICBitmapSource, WICBitmapInterpolationModeFant,
        IWICImagingFactory, WICBitmapDitherTypeNone, WICBitmapPaletteTypeCustom,
        WICColorContextProfile, WICDecodeMetadataCacheOnLoad,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    unsafe {
        let init_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        let did_init = init_hr.is_ok();
        let res = (|| -> Result<(DynamicImage, Option<Vec<u8>>)> {
            let factory: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                    .map_err(|e| anyhow::anyhow!("WIC 初始化失败: {e}"))?;
            let hpath = HSTRING::from(path.as_os_str());
            let decoder = factory
                .CreateDecoderFromFilename(
                    &hpath,
                    None,
                    windows::Win32::Foundation::GENERIC_READ,
                    WICDecodeMetadataCacheOnLoad,
                )
                .map_err(|e| {
                    anyhow::anyhow!(
                        "Windows WIC 无法解码 {}（请确认已安装系统 HEIF/AV1 扩展）: {e}",
                        path.display()
                    )
                })?;
            let frame = decoder.GetFrame(0)?;
            // Extract embedded Display P3 / wide-gamut ICC profile from HEIC/AVIF frame if present
            let mut icc_opt: Option<Vec<u8>> = None;
            let mut ctx_count = 0u32;
            if frame.GetColorContexts(&mut [], &mut ctx_count).is_ok() && ctx_count > 0 {
                let mut ctxs: Vec<Option<IWICColorContext>> = (0..ctx_count)
                    .map(|_| factory.CreateColorContext().ok())
                    .collect();
                let mut fetched = 0u32;
                if frame.GetColorContexts(&mut ctxs, &mut fetched).is_ok() {
                    for cc in ctxs.into_iter().take(fetched as usize).flatten() {
                        if cc.GetType().ok() == Some(WICColorContextProfile) {
                            let mut byte_len = 0u32;
                            if cc.GetProfileBytes(&mut [], &mut byte_len).is_ok()
                                && byte_len >= 128
                            {
                                let mut prof = vec![0u8; byte_len as usize];
                                let mut got = 0u32;
                                if cc.GetProfileBytes(&mut prof, &mut got).is_ok() && got >= 128 {
                                    prof.truncate(got as usize);
                                    icc_opt = Some(prof);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            let mut w = 0u32;
            let mut h = 0u32;
            let mut source: IWICBitmapSource = if preview.is_some_and(|limit| limit <= 360) {
                // Prefer the embedded bitmap. WIC can scale the codec output before
                // CopyPixels, so the library never allocates a full-size RGBA frame.
                frame.GetThumbnail().or_else(|_| frame.cast())?
            } else {
                frame.cast()?
            };
            source.GetSize(&mut w, &mut h)?;
            if let Some(limit) = preview.filter(|&limit| w.max(h) > limit) {
                let scale = limit as f64 / w.max(h) as f64;
                w = ((w as f64 * scale).round() as u32).max(1);
                h = ((h as f64 * scale).round() as u32).max(1);
                let scaler = factory.CreateBitmapScaler()?;
                scaler.Initialize(&source, w, h, WICBitmapInterpolationModeFant)?;
                source = scaler.cast()?;
            }
            let converter = factory.CreateFormatConverter()?;
            converter.Initialize(
                &source,
                &GUID_WICPixelFormat32bppRGBA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )?;
            let stride = w * 4;
            let mut buf = vec![0u8; (stride * h) as usize];
            converter.CopyPixels(std::ptr::null(), stride, &mut buf)?;
            let rgba = image::RgbaImage::from_raw(w, h, buf)
                .ok_or_else(|| anyhow::anyhow!("WIC 像素缓冲无效"))?;
            Ok((DynamicImage::ImageRgba8(rgba), icc_opt))
        })();
        if did_init {
            CoUninitialize();
        }
        res
    }
}

#[cfg(not(windows))]
fn decode_via_wic(path: &Path, _preview: Option<u32>) -> Result<(DynamicImage, Option<Vec<u8>>)> {
    bail!("非 Windows 平台暂不支持 WIC 解码: {}", path.display())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HistogramStats {
    pub r: Vec<u32>,
    pub g: Vec<u32>,
    pub b: Vec<u32>,
    pub luma: Vec<u32>,
    pub mean_luma: f32,
    pub p05: f32,
    pub p50: f32,
    pub p95: f32,
    pub clipped_high_pct: f32,
    pub clipped_low_pct: f32,
    pub clip_r_pct: f32,
    pub clip_g_pct: f32,
    pub clip_b_pct: f32,
    pub avg_r: f32,
    pub avg_g: f32,
    pub avg_b: f32,
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// Full oriented original image dimensions (used for catalog metadata and exact 100% zoom).
    pub orig_width: u32,
    pub orig_height: u32,
    /// Linear-light RGBA16F pixels packed as `u16` bits (`width * height * 4`).
    /// Preserves >1.0 RAW highlight headroom and >8-bit shadow precision.
    pub rgba16f: Vec<u16>,
}

impl DecodedImage {
    /// Area filter in scene-linear light. Weight fractional source pixels so
    /// non-integer reductions and periodic textures are insensitive to phase.
    pub fn area_reduce(&self, width: u32, height: u32) -> Self {
        let (w, h) = (width as usize, height as usize);
        let sw = self.width as usize;
        let sx = self.width as f64 / width as f64;
        let sy = self.height as f64 / height as f64;
        let mut pixels = vec![0; w * h * 4];
        pixels
            .par_chunks_mut(w * 4)
            .enumerate()
            .for_each(|(y, row)| {
                let (t, b) = (y as f64 * sy, (y + 1) as f64 * sy);
                for (x, dst) in row.chunks_exact_mut(4).enumerate() {
                    let (l, r) = (x as f64 * sx, (x + 1) as f64 * sx);
                    let mut sum = [0.; 4];
                    for j in t as usize..(b.ceil() as usize).min(self.height as usize) {
                        let wy = b.min((j + 1) as f64) - t.max(j as f64);
                        for i in l as usize..(r.ceil() as usize).min(sw) {
                            let weight = wy * (r.min((i + 1) as f64) - l.max(i as f64));
                            let offset = (j * sw + i) * 4;
                            for c in 0..4 {
                                sum[c] +=
                                    f16::from_bits(self.rgba16f[offset + c]).to_f64() * weight;
                            }
                        }
                    }
                    for c in 0..4 {
                        dst[c] = f16::from_f64(sum[c] / (sx * sy)).to_bits();
                    }
                }
            });
        Self {
            width,
            height,
            orig_width: self.orig_width,
            orig_height: self.orig_height,
            rgba16f: pixels,
        }
    }

    #[cfg(test)]
    pub fn from_srgb_rgba8(width: u32, height: u32, rgba8: &[u8]) -> Self {
        let mut rgba16f = Vec::with_capacity((width as usize) * (height as usize) * 4);
        let one = f16::from_f32(1.0).to_bits();
        for px in rgba8.chunks_exact(4) {
            rgba16f.push(f16::from_f32(srgb_to_linear(px[0] as f32 / 255.0)).to_bits());
            rgba16f.push(f16::from_f32(srgb_to_linear(px[1] as f32 / 255.0)).to_bits());
            rgba16f.push(f16::from_f32(srgb_to_linear(px[2] as f32 / 255.0)).to_bits());
            rgba16f.push(one);
        }
        Self {
            width,
            height,
            orig_width: width,
            orig_height: height,
            rgba16f,
        }
    }

    pub fn to_srgb_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.width as usize) * (self.height as usize) * 4);
        for px in self.rgba16f.chunks_exact(4) {
            let r = linear_to_srgb(f16::from_bits(px[0]).to_f32());
            let g = linear_to_srgb(f16::from_bits(px[1]).to_f32());
            let b = linear_to_srgb(f16::from_bits(px[2]).to_f32());
            out.push((r * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            out.push((g * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            out.push((b * 255.0 + 0.5).clamp(0.0, 255.0) as u8);
            out.push(255);
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct CubeLut {
    pub size: u32,
    pub title: String,
    /// Input coordinate domain from `.cube` DOMAIN_MIN / DOMAIN_MAX (applied on lookup input).
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Packed RGBA16F 3D volume (`size^3 * 4` u16 f16 bits).
    pub data16f: Vec<u16>,
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("无法打开文件: {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn read_exif(path: &Path) -> PhotoMeta {
    let mut meta = PhotoMeta::default();
    if let Ok(file) = File::open(path) {
        let mut reader = BufReader::new(file);
        if let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) {
            if let Some(f) = exif.get_field(exif::Tag::Make, exif::In::PRIMARY) {
                meta.make = f.display_value().to_string().trim_matches('"').trim().into();
            }
            if let Some(f) = exif.get_field(exif::Tag::Model, exif::In::PRIMARY) {
                meta.camera = f.display_value().to_string().trim_matches('"').trim().into();
            }
            if let Some(f) = exif.get_field(exif::Tag::LensModel, exif::In::PRIMARY) {
                meta.lens = f.display_value().to_string().trim_matches('"').trim().into();
            }
            if let Some(f) = exif.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY) {
                meta.iso = f.value.get_uint(0);
            }
            if let Some(f) = exif.get_field(exif::Tag::FocalLength, exif::In::PRIMARY) {
                if let exif::Value::Rational(ref v) = f.value {
                    if let Some(r) = v.first() {
                        if r.denom != 0 {
                            meta.focal = Some(r.num as f32 / r.denom as f32);
                        }
                    }
                }
            }
            if let Some(f) = exif.get_field(exif::Tag::FNumber, exif::In::PRIMARY) {
                if let exif::Value::Rational(ref v) = f.value {
                    if let Some(r) = v.first() {
                        if r.denom != 0 {
                            meta.aperture = Some(r.num as f32 / r.denom as f32);
                        }
                    }
                }
            }
            if let Some(f) = exif.get_field(exif::Tag::ExposureTime, exif::In::PRIMARY) {
                meta.speed = f.display_value().to_string();
            }
            if let Some(f) = exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
                meta.orientation = f.value.get_uint(0).unwrap_or(1);
            }
        }
    }

    // Fallback for ISO-BMFF RAW formats (e.g., Canon .cr3) where kamadak-exif cannot parse boxes.
    if is_raw_path(path) && meta.camera.is_empty() {
        if let Ok(rawfile) = RawSource::new(path) {
            if let Ok(decoder) = rawler::get_decoder(&rawfile) {
                let params = RawDecodeParams::default();
                if let Ok(md) = decoder.raw_metadata(&rawfile, &params) {
                    if meta.make.is_empty() {
                        meta.make = md.make.clone();
                    }
                    if meta.camera.is_empty() {
                        meta.camera = md.model.clone();
                    }
                    if meta.iso.is_none() {
                        meta.iso = md.exif.iso_speed_ratings.map(|v| v as u32);
                    }
                    if meta.focal.is_none() {
                        meta.focal = md.exif.focal_length.map(|r| r.as_f32());
                    }
                    if meta.aperture.is_none() {
                        meta.aperture = md.exif.fnumber.map(|r| r.as_f32());
                    }
                    if meta.orientation <= 1 {
                        if let Some(o) = md.exif.orientation {
                            meta.orientation = o as u32;
                        }
                    }
                }
            }
        }
    }
    meta
}

fn orient_linear_rgb(data: Vec<[f32; 3]>, w: usize, h: usize, orientation: u32) -> (Vec<[f32; 3]>, usize, usize) {
    match orientation {
        2 => {
            // Flip horizontal
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[y * w + (w - 1 - x)] = data[y * w + x];
                }
            }
            (out, w, h)
        }
        3 => {
            // Rotate 180
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(h - 1 - y) * w + (w - 1 - x)] = data[y * w + x];
                }
            }
            (out, w, h)
        }
        4 => {
            // Flip vertical
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(h - 1 - y) * w + x] = data[y * w + x];
                }
            }
            (out, w, h)
        }
        5 => {
            // Transpose (rotate 90 CW + flip H)
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[x * h + y] = data[y * w + x];
                }
            }
            (out, h, w)
        }
        6 => {
            // Rotate 90 CW
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[x * h + (h - 1 - y)] = data[y * w + x];
                }
            }
            (out, h, w)
        }
        7 => {
            // Transverse (rotate 270 CW + flip H)
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(w - 1 - x) * h + (h - 1 - y)] = data[y * w + x];
                }
            }
            (out, h, w)
        }
        8 => {
            // Rotate 270 CW (90 CCW)
            let mut out = vec![[0.0f32; 3]; w * h];
            for y in 0..h {
                for x in 0..w {
                    out[(w - 1 - x) * h + y] = data[y * w + x];
                }
            }
            (out, h, w)
        }
        _ => (data, w, h),
    }
}

/// Gamma-correct box/area downscaler in linear float32 space (preserves >1.0 HDR values).
fn downscale_linear_rgb(
    src: &[[f32; 3]],
    sw: usize,
    sh: usize,
    max_dim: u32,
) -> (Vec<[f32; 3]>, usize, usize) {
    let longest = sw.max(sh);
    if longest <= max_dim as usize {
        return (src.to_vec(), sw, sh);
    }
    let scale = max_dim as f64 / longest as f64;
    let dw = ((sw as f64 * scale).round() as usize).max(1);
    let dh = ((sh as f64 * scale).round() as usize).max(1);
    let mut dst = vec![[0.0f32; 3]; dw * dh];

    let sx_step = sw as f64 / dw as f64;
    let sy_step = sh as f64 / dh as f64;

    dst.par_chunks_mut(dw).enumerate().for_each(|(dy, row_out)| {
        let y0 = (dy as f64 * sy_step).floor() as usize;
        let y1 = (((dy + 1) as f64 * sy_step).ceil() as usize)
            .min(sh)
            .max(y0 + 1);
        for (dx, out_px) in row_out.iter_mut().enumerate() {
            let x0 = (dx as f64 * sx_step).floor() as usize;
            let x1 = (((dx + 1) as f64 * sx_step).ceil() as usize)
                .min(sw)
                .max(x0 + 1);
            let mut acc = [0.0f32; 3];
            let mut cnt = 0.0f32;
            for sy in y0..y1 {
                let row = sy * sw;
                for sx in x0..x1 {
                    let p = src[row + sx];
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    cnt += 1.0;
                }
            }
            let inv = 1.0 / cnt.max(1.0);
            *out_px = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
        }
    });
    (dst, dw, dh)
}

/// Fast parallel highlight color-propagation reconstruction for RAW linear pixels:
/// when 1 or 2 channels clip (>= 0.98) while another channel remains valid, reconstructs
/// natural chromaticity & highlight headroom instead of magenta/pink/flat clipping!
fn reconstruct_raw_highlights(rgb: &mut [[f32; 3]]) {
    const CLIP_TH: f32 = 0.98;
    rgb.par_iter_mut().for_each(|p| {
        let cr = p[0] >= CLIP_TH;
        let cg = p[1] >= CLIP_TH;
        let cb = p[2] >= CLIP_TH;
        let clipped_cnt = usize::from(cr) + usize::from(cg) + usize::from(cb);
        if clipped_cnt == 1 || clipped_cnt == 2 {
            let max_c = p[0].max(p[1]).max(p[2]);
            let min_c = p[0].min(p[1]).min(p[2]);
            // Smoothly desaturate & extend luminance headroom proportional to unclipped channels
            let unclipped_avg = if clipped_cnt == 1 {
                let sum = if !cr { p[0] } else { 0.0 }
                    + if !cg { p[1] } else { 0.0 }
                    + if !cb { p[2] } else { 0.0 };
                sum * 0.5
            } else {
                min_c
            };
            let blend = ((max_c - CLIP_TH) / 0.25).clamp(0.0, 1.0);
            let luma_est = (max_c * 0.65 + unclipped_avg * 0.45).max(max_c);
            for ch in p.iter_mut() {
                if *ch >= CLIP_TH {
                    *ch = *ch * (1.0 - blend * 0.5) + luma_est * (blend * 0.5);
                } else {
                    // Gently lift lagging unclipped channels toward highlight rolloff to kill magenta casts
                    *ch = *ch + (luma_est - *ch) * (blend * 0.35);
                }
            }
        }
    });
}

/// Instant (~15ms) embedded JPEG preview extractor for RAW files so UI displays immediately
/// while full 16F linear RAW demosaicing runs on a background thread.
pub fn extract_raw_fast_preview(path: &Path, max_dim: u32) -> Option<DecodedImage> {
    if !is_raw_path(path) {
        return None;
    }
    let rawfile = RawSource::new(path).ok()?;
    let decoder = rawler::get_decoder(&rawfile).ok()?;
    let params = RawDecodeParams::default();
    let img = decoder
        .preview_image(&rawfile, &params)
        .ok()
        .flatten()
        .or_else(|| decoder.thumbnail_image(&rawfile, &params).ok().flatten())?;
    let (ow, oh) = img.dimensions();
    let rgb8 = img.to_rgb8();
    let lin: Vec<[f32; 3]> = rgb8
        .pixels()
        .map(|p| {
            [
                srgb_to_linear(p[0] as f32 / 255.0),
                srgb_to_linear(p[1] as f32 / 255.0),
                srgb_to_linear(p[2] as f32 / 255.0),
            ]
        })
        .collect();
    let (scaled, fw, fh) = downscale_linear_rgb(&lin, ow as usize, oh as usize, max_dim);
    Some(DecodedImage {
        width: fw as u32,
        height: fh as u32,
        orig_width: ow,
        orig_height: oh,
        rgba16f: pack_linear_f16(&scaled),
    })
}

/// A library preview never enters the full-resolution RAW development pipeline.
pub fn library_preview(path: &Path, limit: u32) -> Result<image::RgbaImage> {
    let img = if is_raw_path(path) {
        let raw = RawSource::new(path)?;
        let decoder = rawler::get_decoder(&raw)?;
        let params = RawDecodeParams::default();
        let small = || decoder.thumbnail_image(&raw, &params).ok().flatten();
        let large = || decoder.preview_image(&raw, &params).ok().flatten();
        let thumb = if limit <= 360 {
            small().or_else(large)
        } else {
            large().or_else(small)
        }
        .context("RAW 无内嵌预览，请进入修图查看")?;
        if thumb.width().max(thumb.height()) > limit {
            thumb.thumbnail(limit, limit)
        } else {
            thumb
        }
    } else {
        #[cfg(windows)]
        let (img, icc) = decode_via_wic(path, Some(limit))?;
        #[cfg(not(windows))]
        let (img, icc) = {
            let src = image::open(path)?;
            (
                if src.width().max(src.height()) > limit {
                    src.thumbnail(limit, limit)
                } else {
                    src
                },
                None::<Vec<u8>>,
            )
        };
        if let Some(profile) = icc {
            let mut rgb = img.to_rgb32f();
            let mut values: Vec<_> = rgb.pixels().map(|p| p.0).collect();
            convert_icc_to_srgb_inplace(&mut values, &profile);
            for (pixel, color) in rgb.pixels_mut().zip(values) {
                pixel.0 = color;
            }
            DynamicImage::ImageRgb32F(rgb)
        } else {
            img
        }
    };
    Ok(apply_exif_orientation(img, read_exif(path).orientation).into_rgba8())
}

fn pack_linear_f16(rgb: &[[f32; 3]]) -> Vec<u16> {
    let mut out = Vec::with_capacity(rgb.len() * 4);
    let one = f16::from_f32(1.0).to_bits();
    for p in rgb {
        // Clamp only negatives and extreme infinities; keep >1.0 highlight headroom intact (up to 16.0).
        let r = if p[0].is_finite() { p[0].clamp(0.0, 16.0) } else { 0.0 };
        let g = if p[1].is_finite() { p[1].clamp(0.0, 16.0) } else { 0.0 };
        let b = if p[2].is_finite() { p[2].clamp(0.0, 16.0) } else { 0.0 };
        out.push(f16::from_f32(r).to_bits());
        out.push(f16::from_f32(g).to_bits());
        out.push(f16::from_f32(b).to_bits());
        out.push(one);
    }
    out
}

/// Full-resolution linear RAW decoding via `rawler` (PPG Bayer + X-Trans + Bradford D65 camera matrix + EXIF orientation).
/// Keeps full sensor resolution on export (`max_dim = None`) and preserves linear HDR headroom.
fn decode_raw(path: &Path, max_dim: Option<u32>) -> Result<DecodedImage> {
    let rawfile = RawSource::new(path)
        .map_err(|e| anyhow::anyhow!("无法读取 RAW 文件 ({}): {e}", path.display()))?;
    let decoder = rawler::get_decoder(&rawfile)
        .map_err(|e| anyhow::anyhow!("不支持的 RAW 格式 ({}): {e}", path.display()))?;
    let params = RawDecodeParams::default();
    let rawimage = decoder
        .raw_image(&rawfile, &params, false)
        .map_err(|e| anyhow::anyhow!("RAW 解码失败 ({}): {e}", path.display()))?;

    let orientation = rawimage.orientation.to_u16() as u32;

    // Run full camera calibration pipeline WITHOUT sRGB gamma encoding so GPU receives linear light.
    let dev = RawDevelop::new_with(&[
        ProcessingStep::Rescale,
        ProcessingStep::Demosaic,
        ProcessingStep::FujiRotate,
        ProcessingStep::CropActiveArea,
        ProcessingStep::WhiteBalance,
        ProcessingStep::Calibrate,
        ProcessingStep::CropDefault,
    ]);
    let intermediate = dev
        .develop_intermediate(&rawimage)
        .map_err(|e| anyhow::anyhow!("无法处理 RAW 照片「{}」。{e}", path.display()))?;

    let (mut rgb_vec, w, h) = match intermediate {
        Intermediate::ThreeColor(pix) => (pix.data, pix.width, pix.height),
        Intermediate::Monochrome(pix) => {
            let rgb = pix.data.into_iter().map(|v| [v, v, v]).collect();
            (rgb, pix.width, pix.height)
        }
        Intermediate::FourColor(pix) => {
            let rgb = pix
                .data
                .into_iter()
                .map(|p| [p[0], 0.5 * (p[1] + p[3]), p[2]])
                .collect();
            (rgb, pix.width, pix.height)
        }
    };
    if w < 2 || h < 2 {
        bail!("RAW 尺寸无效");
    }
    reconstruct_raw_highlights(&mut rgb_vec);

    let (oriented, orig_w, orig_h) = orient_linear_rgb(rgb_vec, w, h, orientation);
    let (scaled, fw, fh) = if let Some(limit) = max_dim {
        downscale_linear_rgb(&oriented, orig_w, orig_h, limit)
    } else {
        (oriented, orig_w, orig_h)
    };

    Ok(DecodedImage {
        width: fw as u32,
        height: fh as u32,
        orig_width: orig_w as u32,
        orig_height: orig_h as u32,
        rgba16f: pack_linear_f16(&scaled),
    })
}

fn apply_exif_orientation(img: DynamicImage, orientation: u32) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Decode any supported photo (JPEG/PNG/TIFF/WebP/BMP/HEIC/HEIF/AVIF/RAW) into linear RGBA16F,
/// applying embedded ICC profiles (Display P3 / Adobe RGB / ProPhoto -> sRGB via `moxcms`),
/// preserving 16-bit PNG/TIFF precision, RAW highlight headroom, and EXIF orientation.
pub fn decode_photo(path: &Path, max_dim: Option<u32>) -> Result<DecodedImage> {
    if is_raw_path(path) {
        return decode_raw(path, max_dim);
    }
    let meta = read_exif(path);
    let ext_l = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let (mut img, wic_icc) = if WIC_EXTS.contains(&ext_l.as_str()) {
        decode_via_wic(path, None)?
    } else {
        let d = image::open(path).with_context(|| format!("无法解码图片: {}", path.display()))?;
        (d, None)
    };
    if meta.orientation > 1 {
        img = apply_exif_orientation(img, meta.orientation);
    }
    let (orig_w, orig_h) = img.dimensions();
    let icc_opt = wic_icc.or_else(|| extract_embedded_icc(path));

    // Downscale BEFORE moxcms ICC conversion when `max_dim` is requested (huge RAM/CPU speedup for thumbnails & batch)
    if let Some(limit) = max_dim {
        if orig_w.max(orig_h) > limit {
            img = img.resize(limit, limit, image::imageops::FilterType::Triangle);
        }
    }
    let (cur_w, cur_h) = img.dimensions();

    // Extract encoded float32 pixels, convert embedded Display P3 / Adobe RGB ICC -> sRGB if present, then linearize!
    let linear_rgb: Vec<[f32; 3]> = match img {
        DynamicImage::ImageRgb16(buf) => {
            let mut enc: Vec<[f32; 3]> = buf
                .pixels()
                .map(|p| [p[0] as f32 / 65535.0, p[1] as f32 / 65535.0, p[2] as f32 / 65535.0])
                .collect();
            if let Some(ref icc) = icc_opt {
                convert_icc_to_srgb_inplace(&mut enc, icc);
            }
            enc.par_iter_mut()
                .for_each(|p| *p = [srgb_to_linear(p[0]), srgb_to_linear(p[1]), srgb_to_linear(p[2])]);
            enc
        }
        DynamicImage::ImageRgba16(buf) => {
            let mut enc: Vec<[f32; 3]> = buf
                .pixels()
                .map(|p| [p[0] as f32 / 65535.0, p[1] as f32 / 65535.0, p[2] as f32 / 65535.0])
                .collect();
            if let Some(ref icc) = icc_opt {
                convert_icc_to_srgb_inplace(&mut enc, icc);
            }
            enc.par_iter_mut()
                .for_each(|p| *p = [srgb_to_linear(p[0]), srgb_to_linear(p[1]), srgb_to_linear(p[2])]);
            enc
        }
        DynamicImage::ImageRgb32F(buf) => buf
            .pixels()
            .map(|p| [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)])
            .collect(),
        DynamicImage::ImageRgba32F(buf) => buf
            .pixels()
            .map(|p| [p[0].max(0.0), p[1].max(0.0), p[2].max(0.0)])
            .collect(),
        other => {
            let rgb8 = other.to_rgb8();
            let mut enc: Vec<[f32; 3]> = rgb8
                .pixels()
                .map(|p| [p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0])
                .collect();
            if let Some(ref icc) = icc_opt {
                convert_icc_to_srgb_inplace(&mut enc, icc);
            }
            enc.par_iter_mut()
                .for_each(|p| *p = [srgb_to_linear(p[0]), srgb_to_linear(p[1]), srgb_to_linear(p[2])]);
            enc
        }
    };

    Ok(DecodedImage {
        width: cur_w,
        height: cur_h,
        orig_width: orig_w,
        orig_height: orig_h,
        rgba16f: pack_linear_f16(&linear_rgb),
    })
}

/// Encode RGBA8 pixels into a JPEG buffer with embedded sRGB ICC profile.
pub fn encode_jpeg_bytes(rgba: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    if rgba.len() != (width as usize) * (height as usize) * 4 {
        bail!("JPEG 编码尺寸不匹配");
    }
    let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
    for px in rgba.chunks_exact(4) {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    let mut out = Cursor::new(Vec::new());
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    let _ = enc.set_icc_profile(SRGB_ICC.to_vec());
    enc.write_image(&rgb, width, height, image::ExtendedColorType::Rgb8)?;
    Ok(out.into_inner())
}

pub fn encode_jpeg_base64(rgba: &[u8], width: u32, height: u32, quality: u8) -> Result<String> {
    Ok(B64.encode(encode_jpeg_bytes(rgba, width, height, quality)?))
}

/// Find a non-colliding output file path in `dir` so exports NEVER overwrite existing files.
pub fn unique_export_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let clean_stem: String = stem
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            _ => c,
        })
        .take(120)
        .collect();
    let base = if clean_stem.is_empty() {
        "photo"
    } else {
        clean_stem.as_str()
    };
    let first = dir.join(format!("{base}.{ext}"));
    if !first.exists() {
        return first;
    }
    for n in 2..10000 {
        let cand = dir.join(format!("{base}_{n}.{ext}"));
        if !cand.exists() {
            return cand;
        }
    }
    dir.join(format!("{base}_{}.{ext}", uuid::Uuid::new_v4()))
}

/// Inject raw EXIF segment into an encoded JPEG or PNG buffer via `img-parts` (zero re-compression!).
// Rebuild a primary IFD only. Do not ship GPS, maker notes, serial numbers or embedded previews.
fn delivery_exif(bytes: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
    use exif::{experimental::Writer, Field, In, Tag, Value};
    let src = exif::Reader::new().read_raw(bytes.to_vec()).ok()?;
    let mut writer = Writer::new();
    for tag in [
        Tag::Make,
        Tag::Model,
        Tag::LensModel,
        Tag::DateTimeOriginal,
        Tag::FNumber,
        Tag::ExposureTime,
        Tag::PhotographicSensitivity,
        Tag::FocalLength,
    ] {
        if let Some(field) = src.get_field(tag, In::PRIMARY) {
            writer.push_field(field);
        }
    }
    let fields = [
        (Tag::Orientation, Value::Short(vec![1])),
        (Tag::PixelXDimension, Value::Long(vec![w])),
        (Tag::PixelYDimension, Value::Long(vec![h])),
    ]
    .map(|(tag, value)| Field {
        tag,
        ifd_num: In::PRIMARY,
        value,
    });
    for f in &fields {
        writer.push_field(f);
    }
    let mut data = std::io::Cursor::new(Vec::new());
    writer.write(&mut data, true).ok()?;
    Some(data.into_inner())
}

fn inject_exif_into_encoded(encoded: Vec<u8>, exif: &[u8]) -> Vec<u8> {
    if exif.is_empty() {
        return encoded;
    }
    if let Ok(Some(mut dyn_img)) = DynImage::from_bytes(encoded.clone().into()) {
        dyn_img.set_exif(Some(exif.to_vec().into()));
        let mut out = Vec::with_capacity(encoded.len() + exif.len() + 32);
        if dyn_img.encoder().write_to(&mut out).is_ok() {
            return out;
        }
    }
    encoded
}

/// Crisp built-in 5x7 uppercase/ASCII bitmap glyph for zero-dependency export watermarks.
pub fn watermark_supported(text: &str) -> bool {
    text.trim().chars().count() <= 48
        && text
            .trim()
            .chars()
            .all(|c| c == ' ' || glyph_5x7(c) != [0; 7])
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '@' | '©' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110],
        _ => [0; 7],
    }
}

/// Overlay a crisp drop-shadow text watermark onto RGBA8 pixels in the bottom-right corner.
pub fn apply_text_watermark_rgba8(rgba: &mut [u8], w: u32, h: u32, text: &str, opacity: f32) {
    let text = text.trim();
    if text.is_empty() || opacity <= 0.01 || w < 64 || h < 64 {
        return;
    }
    let scale = ((w.min(h) as f32 / 420.0).round() as usize).clamp(1, 10);
    let char_w = 6 * scale;
    let char_h = 7 * scale;
    let chars: Vec<char> = text.chars().take(48).collect();
    let total_w = chars.len() * char_w;
    let margin = (w.min(h) as usize / 36).clamp(12, 96);
    let x0 = (w as usize).saturating_sub(total_w + margin);
    let y0 = (h as usize).saturating_sub(char_h + margin);
    let alpha = opacity.clamp(0.05, 1.0);

    let mut blend_px = |px: usize, py: usize, val: f32, a: f32| {
        if px < w as usize && py < h as usize {
            let i = (py * w as usize + px) * 4;
            for c in 0..3 {
                let bg = rgba[i + c] as f32;
                rgba[i + c] = (bg * (1.0 - a) + val * a).clamp(0.0, 255.0) as u8;
            }
        }
    };

    for (ci, &ch) in chars.iter().enumerate() {
        let g = glyph_5x7(ch);
        let cx = x0 + ci * char_w;
        for (ry, &row_bits) in g.iter().enumerate() {
            for rx in 0..5 {
                if (row_bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            blend_px(cx + rx * scale + sx + scale, y0 + ry * scale + sy + scale, 0.0, alpha * 0.45);
                            blend_px(cx + rx * scale + sx, y0 + ry * scale + sy, 255.0, alpha);
                        }
                    }
                }
            }
        }
    }
}

/// Write a standard Adobe / DaVinci / Lightroom `.cube` 3D LUT file (`size^3` RGB triplets in R-fastest order).
pub fn write_cube_lut_file(path: &Path, title: &str, size: u32, rgb_entries: &[[f32; 3]]) -> Result<()> {
    let expected = (size as usize).pow(3);
    if rgb_entries.len() != expected {
        bail!("导出 LUT 点数不匹配（期望 {expected}，实际 {}）", rgb_entries.len());
    }
    let mut f = File::create(path)?;
    writeln!(f, "# Generated by PortraitLab")?;
    writeln!(f, "TITLE \"{}\"", title.replace('"', ""))?;
    writeln!(f, "LUT_3D_SIZE {size}")?;
    writeln!(f, "DOMAIN_MIN 0.0 0.0 0.0")?;
    writeln!(f, "DOMAIN_MAX 1.0 1.0 1.0")?;
    for c in rgb_entries {
        writeln!(
            f,
            "{:.6} {:.6} {:.6}",
            c[0].clamp(0.0, 1.0),
            c[1].clamp(0.0, 1.0),
            c[2].clamp(0.0, 1.0)
        )?;
    }
    Ok(())
}

/// Atomically export pixels without overwriting existing files:
/// - JPEG: 8-bit dithered RGB + sRGB ICC profile + optional source EXIF preservation
/// - PNG: 16-bit RGB + sRGB ICC profile + optional source EXIF preservation
/// - TIFF: 16-bit RGB (from `rgba16f_srgb`)
#[allow(clippy::too_many_arguments)]
pub fn export_atomic_highbit(
    rgba8: &[u8],
    rgba16_srgb: Option<&[u16]>,
    width: u32,
    height: u32,
    dest: &Path,
    format: &str,
    quality: u8,
    source_exif: Option<&[u8]>,
) -> Result<()> {
    let parent = dest.parent().ok_or_else(|| anyhow::anyhow!("导出目录无效"))?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".portraitlab-exp-{}.tmp", uuid::Uuid::new_v4()));

    let tags = source_exif.and_then(|s| delivery_exif(s, width, height));
    let source_exif = tags.as_deref();
    let write_res = (|| -> Result<()> {
        match format.to_ascii_uppercase().as_str() {
            "PNG" => {
                let mut png_buf = Vec::new();
                {
                    let mut enc = image::codecs::png::PngEncoder::new(&mut png_buf);
                    let _ = enc.set_icc_profile(SRGB_ICC.to_vec());
                    if let Some(u16_rgba) = rgba16_srgb {
                        let mut rgb16_native =
                            Vec::with_capacity((width as usize) * (height as usize) * 6);
                        for px in u16_rgba.chunks_exact(4) {
                            rgb16_native.extend_from_slice(&px[0].to_ne_bytes());
                            rgb16_native.extend_from_slice(&px[1].to_ne_bytes());
                            rgb16_native.extend_from_slice(&px[2].to_ne_bytes());
                        }
                        enc.write_image(
                            &rgb16_native,
                            width,
                            height,
                            image::ExtendedColorType::Rgb16,
                        )?;
                    } else {
                        let mut rgb8 = Vec::with_capacity((width as usize) * (height as usize) * 3);
                        for px in rgba8.chunks_exact(4) {
                            rgb8.extend_from_slice(&px[..3]);
                        }
                        enc.write_image(&rgb8, width, height, image::ExtendedColorType::Rgb8)?;
                    }
                }
                let final_bytes = match source_exif {
                    Some(ex) => inject_exif_into_encoded(png_buf, ex),
                    None => png_buf,
                };
                std::fs::write(&tmp, final_bytes)?;
            }
            "TIFF" | "TIF" => {
                let f = File::create(&tmp)?;
                let enc = image::codecs::tiff::TiffEncoder::new(f);
                if let Some(u16_rgba) = rgba16_srgb {
                    let mut rgb16_bytes =
                        Vec::with_capacity((width as usize) * (height as usize) * 6);
                    for px in u16_rgba.chunks_exact(4) {
                        rgb16_bytes.extend_from_slice(&px[0].to_ne_bytes());
                        rgb16_bytes.extend_from_slice(&px[1].to_ne_bytes());
                        rgb16_bytes.extend_from_slice(&px[2].to_ne_bytes());
                    }
                    enc.write_image(&rgb16_bytes, width, height, image::ExtendedColorType::Rgb16)?;
                } else {
                    let mut rgb8 = Vec::with_capacity((width as usize) * (height as usize) * 3);
                    for px in rgba8.chunks_exact(4) {
                        rgb8.extend_from_slice(&px[..3]);
                    }
                    enc.write_image(&rgb8, width, height, image::ExtendedColorType::Rgb8)?;
                }
            }
            _ => {
                let jpg_bytes = encode_jpeg_bytes(rgba8, width, height, quality)?;
                let final_bytes = match source_exif {
                    Some(ex) => inject_exif_into_encoded(jpg_bytes, ex),
                    None => jpg_bytes,
                };
                std::fs::write(&tmp, final_bytes)?;
            }
        }
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }

    // Atomic non-overwriting publish via hard_link + unlink, fallback to rename only when dest absent.
    match std::fs::hard_link(&tmp, dest) {
        Ok(()) => {
            let _ = std::fs::remove_file(&tmp);
            Ok(())
        }
        Err(_) if !dest.exists() => {
            if let Err(e) = std::fs::rename(&tmp, dest) {
                let _ = std::fs::remove_file(&tmp);
                return Err(e.into());
            }
            Ok(())
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            bail!("目标文件已存在或无法写入 ({}): {e}", dest.display());
        }
    }
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ColorBandStat {
    pub name: &'static str,
    /// Percentage of saturated pixels in this hue band (0..100).
    pub pct: f32,
    /// Average HSL saturation inside this hue band (0..1).
    pub avg_sat: f32,
    /// Percentage of pixels in this band with very high saturation (>0.82) — oversaturation detector.
    pub high_sat_pct: f32,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct AestheticStats {
    /// 3x3 spatial luminance grid (row-major: TL, TC, TR, ML, Center, MR, BL, BC, BR).
    pub grid_luma: [f32; 9],
    /// Luminance difference between Center cell and surrounding 8 cells in EV stops.
    pub center_vs_edge_ev: f32,
    /// Edge micro-contrast / sharpness index (0..100).
    pub acutance: f32,
    /// Deviation of detected skin-range pixels from the ideal Vectorscope Skin Tone I-Line (degrees; +yellow/green, -magenta/red).
    pub skin_hue_delta_deg: Option<f32>,
    /// Average luminance of skin-range pixels (0..1).
    pub skin_luma: Option<f32>,
    /// Estimated horizon / vertical tilt angle in degrees (-12..+12) via gradient orientation histogram.
    pub horizon_tilt_deg: f32,
    /// Color wheel harmony diagnosis ("complementary" | "analogous" | "monochrome" | "balanced").
    pub color_harmony: &'static str,
    /// Per-hue-band coverage and oversaturation statistics.
    pub color_bands: Vec<ColorBandStat>,
    /// 64x64 CbCr Vectorscope density map (omitted from LLM JSON, rendered directly in UI!).
    #[serde(skip)]
    pub vectorscope: Vec<u16>,
    /// 64x32 Luma Waveform density map (omitted from LLM JSON, rendered directly in UI!).
    #[serde(skip)]
    pub waveform: Vec<u16>,
}

/// Compute spatial 3x3 light ratio, 8-band hue/sat, skin I-Line deviation, horizon tilt,
/// color harmony, live 64x64 Vectorscope & 64x32 Waveform scopes!
pub fn compute_aesthetic_stats(rgba: &[u8], w: u32, h: u32) -> AestheticStats {
    compute_aesthetic_stats_with_skin_mask(rgba, w, h, None)
}

/// Same as `compute_aesthetic_stats`, but optionally restricts `skinHueDeltaDeg` & `skinLuma`
/// strictly to pixels where the semantic skin map `(sem_rgba, sw, sh)` reports skin probability > 0.35
/// (preventing wood, brick, sand, or warm sunsets from triggering false skin-tone warnings!).
pub fn compute_aesthetic_stats_with_skin_mask(
    rgba: &[u8],
    w: u32,
    h: u32,
    skin_mask: Option<(&[u8], u32, u32)>,
) -> AestheticStats {
    let w = w as usize;
    let h = h as usize;
    if w < 3 || h < 3 || rgba.len() < w * h * 4 {
        return AestheticStats::default();
    }
    let mut grid_sum = [0.0f64; 9];
    let mut grid_lin_sum = [0.0f64; 9];
    let mut grid_cnt = [0u64; 9];
    let mut band_cnt = [0u64; 8];
    let mut band_sat = [0.0f64; 8];
    let mut band_high = [0u64; 8];
    let mut grad_sum = 0.0f64;
    let mut grad_cnt = 0u64;
    let mut skin_angle_sum = 0.0f64;
    let mut skin_luma_sum = 0.0f64;
    let mut skin_cnt = 0u64;
    // 25 bins covering -12..+12 deg horizon tilt at 1 deg resolution
    let mut tilt_bins = [0.0f64; 25];
    let mut vectorscope = vec![0u16; 64 * 64];
    let mut waveform = vec![0u16; 64 * 32];
    let total_px = (w * h) as f64;

    let stride = if w * h > 300_000 { 2 } else { 1 };
    let luma_at = |px: usize, py: usize| -> f32 {
        let i = (py * w + px) * 4;
        0.2126 * rgba[i] as f32 + 0.7152 * rgba[i + 1] as f32 + 0.0722 * rgba[i + 2] as f32
    };
    for y in (0..h).step_by(stride) {
        let gy = (y * 3 / h).min(2);
        for x in (0..w).step_by(stride) {
            let gx = (x * 3 / w).min(2);
            let idx = (y * w + x) * 4;
            let r = rgba[idx] as f32 / 255.0;
            let g = rgba[idx + 1] as f32 / 255.0;
            let b = rgba[idx + 2] as f32 / 255.0;
            let y_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let y_lin = 0.2126 * srgb_to_linear(r)
                + 0.7152 * srgb_to_linear(g)
                + 0.0722 * srgb_to_linear(b);
            let cell = gy * 3 + gx;
            grid_sum[cell] += y_lum as f64;
            grid_lin_sum[cell] += y_lin as f64;
            grid_cnt[cell] += 1;

            // Live 64x64 Vectorscope (Rec.709 Cb, Cr in [-0.5, 0.5]) & 64x32 Waveform
            let cb = -0.1146 * r - 0.3854 * g + 0.5 * b;
            let cr = 0.5 * r - 0.4542 * g - 0.0458 * b;
            let vx = ((cb + 0.5) * 63.0).round().clamp(0.0, 63.0) as usize;
            let vy = ((0.5 - cr) * 63.0).round().clamp(0.0, 63.0) as usize;
            let vslot = &mut vectorscope[vy * 64 + vx];
            *vslot = vslot.saturating_add(1);

            let wx = (x * 64 / w).min(63);
            let wy = ((1.0 - y_lum) * 31.0).round().clamp(0.0, 31.0) as usize;
            let wslot = &mut waveform[wy * 64 + wx];
            *wslot = wslot.saturating_add(1);

            // True broadcast YUV I-Line check (U = 0.492*(B-Y), V = 0.877*(R-Y), ideal skin axis = 123.0 deg!)
            // Eliminates the +11.5 deg systematic bias caused by comparing unscaled Cb/Cr against 123 deg.
            let mask_allows_skin = match skin_mask {
                Some((sm, sw, sh)) if sw > 0 && sh > 0 => {
                    let sx = (x * sw as usize / w).min(sw as usize - 1);
                    let sy = (y * sh as usize / h).min(sh as usize - 1);
                    sm[(sy * sw as usize + sx) * 4 + 2] >= 90 // channel B = skin prob (>0.35)
                }
                _ => true,
            };
            if mask_allows_skin
                && cr > 0.03
                && cr < 0.26
                && cb < -0.01
                && cb > -0.22
                && y_lum > 0.18
                && y_lum < 0.88
            {
                let u_yuv = 0.492 * (b - y_lum);
                let v_yuv = 0.877 * (r - y_lum);
                let ang = v_yuv.atan2(u_yuv).to_degrees();
                if (92.0..=155.0).contains(&ang) {
                    skin_angle_sum += (ang - 123.0) as f64;
                    skin_luma_sum += y_lum as f64;
                    skin_cnt += 1;
                }
            }

            // Edge acutance + 3x3 Sobel gradient-orientation horizon/vertical tilt estimator
            if x >= stride && x + stride < w && y >= stride && y + stride < h {
                let tl = luma_at(x - stride, y - stride);
                let tc = luma_at(x, y - stride);
                let tr = luma_at(x + stride, y - stride);
                let ml = luma_at(x - stride, y);
                let mr = luma_at(x + stride, y);
                let bl = luma_at(x - stride, y + stride);
                let bc = luma_at(x, y + stride);
                let br = luma_at(x + stride, y + stride);
                let dx_g = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.25;
                let dy_g = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * 0.25;
                let mag = dx_g.abs() + dy_g.abs();
                grad_sum += mag as f64;
                grad_cnt += 1;
                if mag > 26.0 {
                    // Horizontal edge has |dy| >> |dx|; vertical edge has |dx| >> |dy|
                    let deg = if dy_g.abs() > dx_g.abs() * 3.5 {
                        (dx_g / dy_g).atan().to_degrees()
                    } else if dx_g.abs() > dy_g.abs() * 3.5 {
                        (-dy_g / dx_g).atan().to_degrees()
                    } else {
                        99.0
                    };
                    if (-12.0..=12.0).contains(&deg) {
                        let bi = (deg + 12.0).round().clamp(0.0, 24.0) as usize;
                        tilt_bins[bi] += mag as f64;
                    }
                }
            }

            let mx = r.max(g).max(b);
            let mn = r.min(g).min(b);
            let d = mx - mn;
            let l = 0.5 * (mx + mn);
            if d > 0.04 {
                let sat = (d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-4)).clamp(0.0, 1.0);
                if sat >= 0.14 {
                    let mut hue = if (mx - r).abs() < 1e-5 {
                        (g - b) / d + if g < b { 6.0 } else { 0.0 }
                    } else if (mx - g).abs() < 1e-5 {
                        (b - r) / d + 2.0
                    } else {
                        (r - g) / d + 4.0
                    };
                    hue = (hue * 60.0).rem_euclid(360.0);
                    let bi = if !(15.0..340.0).contains(&hue) {
                        0
                    } else if hue < 45.0 {
                        1
                    } else if hue < 85.0 {
                        2
                    } else if hue < 155.0 {
                        3
                    } else if hue < 200.0 {
                        4
                    } else if hue < 255.0 {
                        5
                    } else if hue < 300.0 {
                        6
                    } else {
                        7
                    };
                    band_cnt[bi] += 1;
                    band_sat[bi] += sat as f64;
                    if sat > 0.82 {
                        band_high[bi] += 1;
                    }
                }
            }
        }
    }

    let mut grid_luma = [0.0f32; 9];
    let mut grid_lin = [0.0f32; 9];
    for i in 0..9 {
        if grid_cnt[i] > 0 {
            grid_luma[i] = ((grid_sum[i] / grid_cnt[i] as f64) * 100.0).round() as f32 / 100.0;
            grid_lin[i] = (grid_lin_sum[i] / grid_cnt[i] as f64) as f32;
        }
    }
    // Physical EV ratio MUST be computed in linear light, not gamma-encoded sRGB!
    let center_lin = grid_lin[4].max(0.005);
    let edge_lin = ((grid_lin[0]
        + grid_lin[1]
        + grid_lin[2]
        + grid_lin[3]
        + grid_lin[5]
        + grid_lin[6]
        + grid_lin[7]
        + grid_lin[8])
        / 8.0)
        .max(0.005);
    let center_vs_edge_ev = ((center_lin / edge_lin).log2() * 100.0).round() / 100.0;
    let acutance = if grad_cnt > 0 {
        ((grad_sum / grad_cnt as f64) * 2.5).clamp(0.0, 100.0) as f32
    } else {
        0.0
    };

    let sampled_total = (total_px / (stride * stride) as f64).max(1.0);
    let skin_hue_delta_deg = if (skin_cnt as f64) > sampled_total * 0.012 {
        Some(((skin_angle_sum / skin_cnt as f64) * 10.0).round() as f32 / 10.0)
    } else {
        None
    };
    let skin_luma = if (skin_cnt as f64) > sampled_total * 0.012 {
        Some(((skin_luma_sum / skin_cnt as f64) * 100.0).round() as f32 / 100.0)
    } else {
        None
    };

    let (best_tilt_i, best_tilt_v) = tilt_bins
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((12, &0.0));
    let total_tilt: f64 = tilt_bins.iter().sum();
    // Exact 1-degree bin index (no spurious *0.5 halving!), requiring strong directional consensus
    let horizon_tilt_deg = if total_tilt > 1200.0 && *best_tilt_v > total_tilt * 0.24 {
        best_tilt_i as f32 - 12.0
    } else {
        0.0
    };

    let names = [
        "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
    ];
    let mut color_bands = Vec::new();
    let mut dominant: Vec<(usize, f32)> = Vec::new();
    for i in 0..8 {
        let pct = (band_cnt[i] as f64 * 100.0 / sampled_total) as f32;
        if pct >= 0.5 {
            dominant.push((i, pct));
            color_bands.push(ColorBandStat {
                name: names[i],
                pct: (pct * 10.0).round() / 10.0,
                avg_sat: ((band_sat[i] / band_cnt[i].max(1) as f64) * 100.0).round() as f32
                    / 100.0,
                high_sat_pct: ((band_high[i] as f64 * 100.0 / band_cnt[i].max(1) as f64) * 10.0)
                    .round() as f32
                    / 10.0,
            });
        }
    }
    dominant.sort_by(|a, b| b.1.total_cmp(&a.1));
    let color_harmony = if dominant.is_empty() || dominant[0].1 < 4.0 {
        "monochrome"
    } else if dominant.len() == 1 || dominant[1].1 < dominant[0].1 * 0.18 {
        "monochrome"
    } else {
        let d = (dominant[0].0 as i32 - dominant[1].0 as i32).abs();
        let circ = d.min(8 - d);
        if circ <= 1 {
            "analogous"
        } else if circ >= 3 {
            "complementary"
        } else {
            "balanced"
        }
    };

    AestheticStats {
        grid_luma,
        center_vs_edge_ev,
        acutance: (acutance * 10.0).round() / 10.0,
        skin_hue_delta_deg,
        skin_luma,
        horizon_tilt_deg,
        color_harmony,
        color_bands,
        vectorscope,
        waveform,
    }
}

/// Stamp a high-contrast dark pill badge with crisp white ASCII label onto an RGBA8 canvas at `(ox, oy)`.
pub fn draw_badge_label(canvas: &mut [u8], cw: usize, ch: usize, ox: usize, oy: usize, text: &str) {
    let scale = 2usize;
    let char_w = 6 * scale;
    let pad_x = 6usize;
    let pad_y = 4usize;
    let bw = text.len() * char_w + pad_x * 2;
    let bh = 7 * scale + pad_y * 2;
    for y in oy..(oy + bh).min(ch) {
        for x in ox..(ox + bw).min(cw) {
            let p = (y * cw + x) * 4;
            // Semi-opaque dark neutral pill (75% alpha blend)
            canvas[p] = (canvas[p] as u16 / 4 + 12) as u8;
            canvas[p + 1] = (canvas[p + 1] as u16 / 4 + 12) as u8;
            canvas[p + 2] = (canvas[p + 2] as u16 / 4 + 12) as u8;
            canvas[p + 3] = 255;
        }
    }
    for (ci, ch_c) in text.chars().enumerate() {
        let rows = glyph_5x7(ch_c);
        let gx0 = ox + pad_x + ci * char_w;
        let gy0 = oy + pad_y;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits >> (4 - rx)) & 1 != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx0 + rx * scale + sx;
                            let py = gy0 + ry * scale + sy;
                            if px < cw && py < ch {
                                let p = (py * cw + px) * 4;
                                canvas[p] = 248;
                                canvas[p + 1] = 248;
                                canvas[p + 2] = 248;
                                canvas[p + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Aspect-preserving letterbox resize of RGBA8 `src` (`sw x sh`) into `dst_w x dst_h` with neutral gray bars.
pub fn letterbox_rgba(src: &[u8], sw: u32, sh: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let mut out = vec![42u8; (dst_w * dst_h * 4) as usize];
    for p in out.chunks_exact_mut(4) {
        p[3] = 255;
    }
    let Some(im) = image::RgbaImage::from_raw(sw, sh, src.to_vec()) else {
        return out;
    };
    let scale = (dst_w as f32 / sw.max(1) as f32).min(dst_h as f32 / sh.max(1) as f32);
    let rw = ((sw as f32 * scale).round() as u32).clamp(1, dst_w);
    let rh = ((sh as f32 * scale).round() as u32).clamp(1, dst_h);
    let resized = image::imageops::resize(&im, rw, rh, image::imageops::FilterType::Triangle);
    let raw = resized.into_raw();
    let ox = ((dst_w - rw) / 2) as usize;
    let oy = ((dst_h - rh) / 2) as usize;
    let dw = dst_w as usize;
    for y in 0..rh as usize {
        let s = y * rw as usize * 4;
        let d = ((oy + y) * dw + ox) * 4;
        out[d..d + rw as usize * 4].copy_from_slice(&raw[s..s + rw as usize * 4]);
    }
    out
}

/// Stitch 4 equal-size RGBA8 images into a labeled 2x2 grid (`TL=ORIG, TR=A, BL=B, BR=C`)
/// for AI Best-of-3 Visual Aesthetic Tournament!
pub fn compose_grid_2x2_jpeg(
    tl: &[u8],
    tr: &[u8],
    bl: &[u8],
    br: &[u8],
    w: u32,
    h: u32,
    quality: u8,
) -> Result<String> {
    let w = w as usize;
    let h = h as usize;
    let expected = w * h * 4;
    if tl.len() != expected || tr.len() != expected || bl.len() != expected || br.len() != expected {
        bail!("四宫格尺寸不匹配");
    }
    let gap = 2usize;
    let out_w = w * 2 + gap;
    let out_h = h * 2 + gap;
    let mut canvas = vec![128u8; out_w * out_h * 4];
    for p in canvas.chunks_exact_mut(4) {
        p[3] = 255;
    }
    let mut blit = |src: &[u8], ox: usize, oy: usize| {
        for y in 0..h {
            let s = y * w * 4;
            let d = ((oy + y) * out_w + ox) * 4;
            canvas[d..d + w * 4].copy_from_slice(&src[s..s + w * 4]);
        }
    };
    blit(tl, 0, 0);
    blit(tr, w + gap, 0);
    blit(bl, 0, h + gap);
    blit(br, w + gap, h + gap);
    draw_badge_label(&mut canvas, out_w, out_h, 8, 8, "ORIG");
    draw_badge_label(&mut canvas, out_w, out_h, w + gap + 8, 8, "A");
    draw_badge_label(&mut canvas, out_w, out_h, 8, h + gap + 8, "B");
    draw_badge_label(&mut canvas, out_w, out_h, w + gap + 8, h + gap + 8, "C");
    encode_jpeg_base64(&canvas, out_w as u32, out_h as u32, quality)
}

/// Stitch 3 equal-size RGBA8 images into a labeled horizontal triptych (`BEFORE | AFTER | REF`).
pub fn compose_triptych_jpeg(
    left: &[u8],
    mid: &[u8],
    right: &[u8],
    w: u32,
    h: u32,
    quality: u8,
) -> Result<String> {
    let w = w as usize;
    let h = h as usize;
    let expected = w * h * 4;
    if left.len() != expected || mid.len() != expected || right.len() != expected {
        bail!("三联对比图尺寸不匹配");
    }
    let gap = 2usize;
    let out_w = w * 3 + gap * 2;
    let mut canvas = vec![128u8; out_w * h * 4];
    for p in canvas.chunks_exact_mut(4) {
        p[3] = 255;
    }
    for y in 0..h {
        let s = y * w * 4;
        let d0 = y * out_w * 4;
        let d1 = d0 + (w + gap) * 4;
        let d2 = d0 + (w * 2 + gap * 2) * 4;
        canvas[d0..d0 + w * 4].copy_from_slice(&left[s..s + w * 4]);
        canvas[d1..d1 + w * 4].copy_from_slice(&mid[s..s + w * 4]);
        canvas[d2..d2 + w * 4].copy_from_slice(&right[s..s + w * 4]);
    }
    draw_badge_label(&mut canvas, out_w, h, 8, 8, "BEFORE");
    draw_badge_label(&mut canvas, out_w, h, w + gap + 8, 8, "AFTER");
    draw_badge_label(&mut canvas, out_w, h, w * 2 + gap * 2 + 8, 8, "REF");
    encode_jpeg_base64(&canvas, out_w as u32, h as u32, quality)
}

/// Stitch `before_rgba` (left) and `after_rgba` (right) with a 2px neutral divider and crisp `BEFORE`/`AFTER` badges
/// so AI vision models can judge before-vs-after improvements directly without cross-turn memory drift.
pub fn compose_side_by_side_jpeg(
    before_rgba: &[u8],
    after_rgba: &[u8],
    w: u32,
    h: u32,
    quality: u8,
) -> Result<String> {
    let w = w as usize;
    let h = h as usize;
    if before_rgba.len() != w * h * 4 || after_rgba.len() != w * h * 4 {
        bail!("并排对比图尺寸不匹配");
    }
    let gap = 2usize;
    let out_w = w * 2 + gap;
    let mut stitched = vec![0u8; out_w * h * 4];
    for y in 0..h {
        let src_row = y * w * 4;
        let dst_row = y * out_w * 4;
        stitched[dst_row..dst_row + w * 4].copy_from_slice(&before_rgba[src_row..src_row + w * 4]);
        // Neutral middle-gray 2px divider
        for gx in 0..gap {
            let p = dst_row + (w + gx) * 4;
            stitched[p] = 128;
            stitched[p + 1] = 128;
            stitched[p + 2] = 128;
            stitched[p + 3] = 255;
        }
        let right_off = dst_row + (w + gap) * 4;
        stitched[right_off..right_off + w * 4].copy_from_slice(&after_rgba[src_row..src_row + w * 4]);
    }
    draw_badge_label(&mut stitched, out_w, h, 8, 8, "BEFORE");
    draw_badge_label(&mut stitched, out_w, h, w + gap + 8, 8, "AFTER");
    encode_jpeg_base64(&stitched, out_w as u32, h as u32, quality)
}

/// Sample a 5x5 linear pixel neighborhood around `source_uv` (`[0..1, 0..1]`) to neutralize white balance.
/// Returns `(temp_kelvin, tint)` matching `gpu.rs`'s `wb_gain` formula.
pub fn sample_wb_eyedropper(img: &DecodedImage, source_uv: [f32; 2]) -> (f32, f32) {
    let w = img.width as i32;
    let h = img.height as i32;
    if w <= 0 || h <= 0 || img.rgba16f.len() < (w * h * 4) as usize {
        return (5500.0, 0.0);
    }
    let cx = (source_uv[0].clamp(0.0, 1.0) * (w - 1) as f32).round() as i32;
    let cy = (source_uv[1].clamp(0.0, 1.0) * (h - 1) as f32).round() as i32;
    let mut sum = [0.0f64; 3];
    let mut cnt = 0.0f64;
    for dy in -2..=2 {
        for dx in -2..=2 {
            let x = (cx + dx).clamp(0, w - 1) as usize;
            let y = (cy + dy).clamp(0, h - 1) as usize;
            let idx = (y * w as usize + x) * 4;
            sum[0] += f16::from_bits(img.rgba16f[idx]).to_f32().max(1e-4) as f64;
            sum[1] += f16::from_bits(img.rgba16f[idx + 1]).to_f32().max(1e-4) as f64;
            sum[2] += f16::from_bits(img.rgba16f[idx + 2]).to_f32().max(1e-4) as f64;
            cnt += 1.0;
        }
    }
    let r = (sum[0] / cnt) as f32;
    let g = (sum[1] / cnt) as f32;
    let b = (sum[2] / cnt) as f32;

    // In gpu.rs: r_gain / b_gain = exp2(0.96 * log2(temp / 5500)).
    // To neutralize (r_new == b_new), we want r_gain / b_gain = b / r.
    let log_t = (b / r).log2() / 0.96;
    let temp = (5500.0 * 2.0f32.powf(log_t)).clamp(2000.0, 12000.0);
    // In gpu.rs: g_gain / sqrt(r_gain * b_gain) = exp2(-tint/150 * 0.28).
    // To neutralize g_new == sqrt(r_new * b_new), we want g_gain = sqrt(r*b) / g.
    let g_target_ratio = (r * b).sqrt() / g;
    let tint = (-g_target_ratio.log2() / 0.28 * 150.0).clamp(-150.0, 150.0);
    ((temp / 25.0).round() * 25.0, tint.round())
}

/// Rasterize vector brush strokes (`points`, `radius`, `erase`) into a soft `tex_size x tex_size` R8 mask.
pub fn rasterize_brush_mask(strokes: &[BrushStroke], tex_size: u32) -> Vec<u8> {
    aspect_mask(strokes, tex_size, 1.)
}
pub fn aspect_mask(strokes: &[BrushStroke], tex_size: u32, aspect: f32) -> Vec<u8> {
    let ax = aspect.max(1.);
    let ay = aspect.max(0.001).recip().max(1.);
    let n = tex_size as usize;
    let mut mask = vec![0.0f32; n * n];
    if strokes.is_empty() {
        return vec![0u8; n * n];
    }
    let nf = n as f32;
    for st in strokes {
        if st.filled {
            // Even-odd scanline fill with 2x2 subpixel coverage along the outline.
            let mut hits = Vec::with_capacity(st.points.len());
            let mut coverage = vec![0u8; n];
            for y in 0..n {
                coverage.fill(0);
                for dy in [0.25, 0.75] {
                    hits.clear();
                    let v = (y as f32 + dy) / nf;
                    for (&[x0, y0], &[x1, y1]) in st.points.iter().zip(st.points.iter().cycle().skip(1)) {
                        if (y0 > v) != (y1 > v) {
                            hits.push((x0 + (x1-x0)*(v-y0)/(y1-y0)) * nf);
                        }
                    }
                    hits.sort_unstable_by(f32::total_cmp);
                    for pair in hits.chunks_exact(2) {
                        let start = (pair[0].floor() as usize).min(n);
                        let end = (pair[1].ceil() as usize).min(n);
                        for x in start..end {
                            for dx in [0.25, 0.75] {
                                let u = x as f32 + dx;
                                coverage[x] += (u >= pair[0] && u < pair[1]) as u8;
                            }
                        }
                    }
                }
                for (cell, &samples) in mask[y*n..(y+1)*n].iter_mut().zip(&coverage) {
                    let strength = samples as f32 * 0.25;
                    *cell = if st.erase { *cell * (1.-strength) } else { cell.max(strength) };
                }
            }
            continue;
        }
        let rad = (st.radius.clamp(0.005, 0.35) * nf).max(1.5);
        let rad2 = rad * rad;
        let pts = &st.points;
        if pts.is_empty() {
            continue;
        }
        // Dab along polyline segments spaced by 0.25 * radius for silky-smooth continuous strokes
        let mut stamp = |cx: f32, cy: f32| {
            let x0 = ((cx - rad).floor() as i32).clamp(0, n as i32 - 1) as usize;
            let x1 = ((cx + rad).ceil() as i32).clamp(0, n as i32 - 1) as usize;
            let y0 = ((cy - rad).floor() as i32).clamp(0, n as i32 - 1) as usize;
            let y1 = ((cy + rad).ceil() as i32).clamp(0, n as i32 - 1) as usize;
            for y in y0..=y1 {
                let dy = y as f32 + 0.5 - cy;
                for x in x0..=x1 {
                    let dx = x as f32 + 0.5 - cx;
                    let d2 = (dx * ax).powi(2) + (dy * ay).powi(2);
                    if d2 >= rad2 {
                        continue;
                    }
                    let d = (d2 / rad2).sqrt();
                    // Smooth cosine-like soft brush profile
                    let w = 1.0 - (d * d * (3.0 - 2.0 * d));
                    let cell = &mut mask[y * n + x];
                    if st.erase {
                        *cell = (*cell * (1.0 - w)).clamp(0.0, 1.0);
                    } else {
                        *cell = (*cell).max(w);
                    }
                }
            }
        };

        if pts.len() == 1 {
            stamp(pts[0][0] * nf, pts[0][1] * nf);
        } else {
            for seg in pts.windows(2) {
                let ax = seg[0][0] * nf;
                let ay = seg[0][1] * nf;
                let bx = seg[1][0] * nf;
                let by = seg[1][1] * nf;
                let dist = ((bx - ax) * aspect.max(1.))
                    .hypot((by - ay) * aspect.max(0.001).recip().max(1.));
                let steps = ((dist / (rad * 0.25).max(1.0)).ceil() as usize).max(1);
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    stamp(ax + (bx - ax) * t, ay + (by - ay) * t);
                }
            }
        }
    }
    mask.into_iter()
        .map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8)
        .collect()
}

/// Compute RGB + Luminance histogram, percentiles (P05/P50/P95), and per-channel clipping stats.
pub fn compute_histogram(rgba: &[u8]) -> HistogramStats {
    let mut r = vec![0u32; 256];
    let mut g = vec![0u32; 256];
    let mut b = vec![0u32; 256];
    let mut luma = vec![0u32; 256];
    let mut sum_l = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut hi = 0u64;
    let mut lo = 0u64;
    let mut clip_r = 0u64;
    let mut clip_g = 0u64;
    let mut clip_b = 0u64;
    let count = (rgba.len() / 4).max(1);
    let n = count as f64;

    for px in rgba.chunks_exact(4) {
        let rv = px[0];
        let gv = px[1];
        let bv = px[2];
        let y = ((0.2126 * rv as f32 + 0.7152 * gv as f32 + 0.0722 * bv as f32) + 0.5)
            .clamp(0.0, 255.0) as usize;
        r[rv as usize] += 1;
        g[gv as usize] += 1;
        b[bv as usize] += 1;
        luma[y] += 1;
        sum_l += y as f64 / 255.0;
        sum_r += rv as f64 / 255.0;
        sum_g += gv as f64 / 255.0;
        sum_b += bv as f64 / 255.0;
        if rv >= 253 {
            clip_r += 1;
        }
        if gv >= 253 {
            clip_g += 1;
        }
        if bv >= 253 {
            clip_b += 1;
        }
        if rv >= 253 || gv >= 253 || bv >= 253 {
            hi += 1;
        }
        if rv <= 2 && gv <= 2 && bv <= 2 {
            lo += 1;
        }
    }

    let percentile = |frac: f64| -> f32 {
        let target = (n * frac).round() as u64;
        let mut acc = 0u64;
        for (i, &c) in luma.iter().enumerate() {
            acc += c as u64;
            if acc >= target {
                return i as f32 / 255.0;
            }
        }
        1.0
    };

    HistogramStats {
        p05: percentile(0.05),
        p50: percentile(0.50),
        p95: percentile(0.95),
        r,
        g,
        b,
        luma,
        mean_luma: (sum_l / n) as f32,
        clipped_high_pct: (hi as f64 * 100.0 / n) as f32,
        clipped_low_pct: (lo as f64 * 100.0 / n) as f32,
        clip_r_pct: (clip_r as f64 * 100.0 / n) as f32,
        clip_g_pct: (clip_g as f64 * 100.0 / n) as f32,
        clip_b_pct: (clip_b as f64 * 100.0 / n) as f32,
        avg_r: (sum_r / n) as f32,
        avg_g: (sum_g / n) as f32,
        avg_b: (sum_b / n) as f32,
    }
}

/// Analyze current image statistics and return RELATIVE adjustments `(delta_ev, delta_temp_k, delta_tint)`.
/// Computes physical EV in linear light (not gamma sRGB) with conservative highlight & WB damping.
pub fn auto_develop_suggestion(stats: &HistogramStats) -> (f32, f32, f32) {
    let target_lin = srgb_to_linear(0.45);
    let cur_lin = srgb_to_linear(stats.mean_luma.clamp(0.05, 0.95)).max(0.004);
    let mut delta_ev = ((target_lin / cur_lin).log2() * 0.45).clamp(-1.6, 1.6);
    if stats.clipped_high_pct > 2.0 && delta_ev > 0.0 {
        delta_ev *= 0.35;
    }
    if stats.p95 > 0.92 && delta_ev > 0.0 {
        delta_ev *= 0.5;
    }

    // Gentle relative Gray-World nudge (clamped tightly so intentional warm/cool lighting survives).
    let g = stats.avg_g.max(0.02);
    let rb_ratio = (stats.avg_b.max(0.02) / stats.avg_r.max(0.02)).clamp(0.75, 1.35);
    let delta_temp = (rb_ratio.ln() * 1400.0).clamp(-900.0, 900.0);
    let magenta_ratio = (g / (0.5 * (stats.avg_r + stats.avg_b)).max(0.02)).clamp(0.85, 1.18);
    let delta_tint = (magenta_ratio.ln() * 55.0).clamp(-22.0, 22.0);
    (
        (delta_ev * 100.0).round() / 100.0,
        (delta_temp / 50.0).round() * 50.0,
        delta_tint.round(),
    )
}

/// Parse an Adobe `.cube` 3D LUT file into a GPU-ready RGBA16F volume,
/// preserving exact `DOMAIN_MIN` / `DOMAIN_MAX` as input lookup bounds.
pub fn parse_cube_lut(path: &Path) -> Result<CubeLut> {
    let f = File::open(path).with_context(|| format!("无法读取 LUT: {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut size: u32 = 0;
    let mut title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("LUT")
        .to_string();
    let mut domain_min = [0.0f32; 3];
    let mut domain_max = [1.0f32; 3];
    let mut values: Vec<[f32; 3]> = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if let Some(rest) = s.strip_prefix("TITLE") {
            title = rest.trim().trim_matches('"').to_string();
            continue;
        }
        if let Some(rest) = s.strip_prefix("LUT_3D_SIZE") {
            size = rest.trim().parse::<u32>().context("LUT_3D_SIZE 无效")?;
            if !(2..=65).contains(&size) {
                bail!("LUT 尺寸不支持: {size}");
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix("DOMAIN_MIN") {
            let p: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if p.len() == 3 && p.iter().all(|v| v.is_finite()) {
                domain_min = [p[0], p[1], p[2]];
            }
            continue;
        }
        if let Some(rest) = s.strip_prefix("DOMAIN_MAX") {
            let p: Vec<f32> = rest.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            if p.len() == 3 && p.iter().all(|v| v.is_finite()) {
                domain_max = [p[0], p[1], p[2]];
            }
            continue;
        }
        if s.starts_with("LUT_1D") {
            bail!("暂仅支持 3D .cube LUT");
        }
        let parts: Vec<f32> = s.split_whitespace().filter_map(|t| t.parse().ok()).collect();
        if parts.len() == 3 && parts.iter().all(|v| v.is_finite()) {
            values.push([parts[0], parts[1], parts[2]]);
        }
    }

    for c in 0..3 {
        if domain_max[c] <= domain_min[c] + 1e-5 {
            bail!("LUT DOMAIN_MIN / DOMAIN_MAX 范围无效");
        }
    }

    let expected = (size as usize).pow(3);
    if size == 0 || values.len() != expected {
        bail!("LUT 数据点数不匹配（期望 {expected}，实际 {}）", values.len());
    }
    let mut data16f = Vec::with_capacity(expected * 4);
    let one = f16::from_f32(1.0).to_bits();
    for rgb in values {
        // Store table output values directly without erroneously rescaling by input DOMAIN_MIN/MAX!
        data16f.push(f16::from_f32(rgb[0].clamp(0.0, 1.0)).to_bits());
        data16f.push(f16::from_f32(rgb[1].clamp(0.0, 1.0)).to_bits());
        data16f.push(f16::from_f32(rgb[2].clamp(0.0, 1.0)).to_bits());
        data16f.push(one);
    }
    Ok(CubeLut {
        size,
        title,
        domain_min,
        domain_max,
        data16f,
    })
}

/// Parse a RawTherapee / ImageMagick HaldCLUT image (`.png` / `.tif`, square `L^3 x L^3` encoding an `N^3` 3D LUT
/// with `N = L^2` in R-fastest, G-middle, B-slowest order) into `(title, size, rgb_entries)` ready for GPU / `.cube`!
pub fn parse_hald_clut_image(path: &Path) -> Result<(String, u32, Vec<[f32; 3]>)> {
    let dyn_img = image::open(path)
        .with_context(|| format!("无法读取 HaldCLUT 图片: {}", path.display()))?;
    let rgb = dyn_img.to_rgb16();
    let (w, h) = rgb.dimensions();
    if w != h || w < 8 {
        bail!("HaldCLUT 图片必须为正方形 (如 64×64、216×216、512×512 或 1728×1728)，当前为 {w}×{h}");
    }
    let level = ((w as f64).cbrt().round()) as u32;
    if level < 2 || level.pow(3) != w {
        bail!("HaldCLUT 边长必须是整数立方 L³ (如 64=4³, 512=8³, 1728=12³)，当前为 {w}");
    }
    let n = level * level; // e.g., L=8 => N=64
    let raw = rgb.as_raw();
    let title = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("HaldCLUT")
        .to_string();

    // Target GPU-friendly size (preserve up to 33 or 64; resample huge L=12/144^3 down to 33^3 via trilinear)
    let out_n = if n <= 64 { n } else { 33 };
    let mut entries = Vec::with_capacity((out_n as usize).pow(3));
    if out_n == n {
        for idx in 0..(n as usize).pow(3) {
            let off = idx * 3;
            entries.push([
                raw[off] as f32 / 65535.0,
                raw[off + 1] as f32 / 65535.0,
                raw[off + 2] as f32 / 65535.0,
            ]);
        }
    } else {
        let sample = |ri: usize, gi: usize, bi: usize| -> [f32; 3] {
            let idx = (bi * n as usize + gi) * n as usize + ri;
            let off = idx * 3;
            [
                raw[off] as f32 / 65535.0,
                raw[off + 1] as f32 / 65535.0,
                raw[off + 2] as f32 / 65535.0,
            ]
        };
        let scale = (n - 1) as f32 / (out_n - 1) as f32;
        for b in 0..out_n {
            let fb = b as f32 * scale;
            let b0 = fb.floor() as usize;
            let b1 = (b0 + 1).min(n as usize - 1);
            let tb = fb - b0 as f32;
            for g in 0..out_n {
                let fg = g as f32 * scale;
                let g0 = fg.floor() as usize;
                let g1 = (g0 + 1).min(n as usize - 1);
                let tg = fg - g0 as f32;
                for r in 0..out_n {
                    let fr = r as f32 * scale;
                    let r0 = fr.floor() as usize;
                    let r1 = (r0 + 1).min(n as usize - 1);
                    let tr = fr - r0 as f32;
                    let c000 = sample(r0, g0, b0);
                    let c100 = sample(r1, g0, b0);
                    let c010 = sample(r0, g1, b0);
                    let c110 = sample(r1, g1, b0);
                    let c001 = sample(r0, g0, b1);
                    let c101 = sample(r1, g0, b1);
                    let c011 = sample(r0, g1, b1);
                    let c111 = sample(r1, g1, b1);
                    let mut out = [0.0f32; 3];
                    for ch in 0..3 {
                        let c00 = c000[ch] + (c100[ch] - c000[ch]) * tr;
                        let c10 = c010[ch] + (c110[ch] - c010[ch]) * tr;
                        let c01 = c001[ch] + (c101[ch] - c001[ch]) * tr;
                        let c11 = c011[ch] + (c111[ch] - c011[ch]) * tr;
                        let c0 = c00 + (c10 - c00) * tg;
                        let c1 = c01 + (c11 - c01) * tg;
                        out[ch] = (c0 + (c1 - c0) * tb).clamp(0.0, 1.0);
                    }
                    entries.push(out);
                }
            }
        }
    }
    Ok((title, out_n, entries))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_and_auto_develop_work_accurately() {
        let rgba = vec![60u8, 60, 60, 255].repeat(100);
        let h = compute_histogram(&rgba);
        assert!((h.mean_luma - 60.0 / 255.0).abs() < 0.01);
        assert!((h.p50 - 60.0 / 255.0).abs() < 0.01);
        let (delta_ev, delta_temp, delta_tint) = auto_develop_suggestion(&h);
        assert!(delta_ev > 0.3, "expected positive EV for dark image, got {delta_ev}");
        assert!(delta_temp.abs() <= 50.0, "neutral gray should keep ~0 temp delta, got {delta_temp}");
        assert!(delta_tint.abs() <= 2.0);
    }

    #[test]
    fn cube_lut_preserves_domain_as_input_range() {
        let tmp = std::env::temp_dir().join(format!("pl-lut-{}.cube", uuid::Uuid::new_v4()));
        let content = "\
TITLE \"Test Domain\"
LUT_3D_SIZE 2
DOMAIN_MIN 0.1 0.1 0.1
DOMAIN_MAX 0.9 0.9 0.9
0.0 0.0 0.0
1.0 0.0 0.0
0.0 1.0 0.0
1.0 1.0 0.0
0.0 0.0 1.0
1.0 0.0 1.0
0.0 1.0 1.0
1.0 1.0 1.0
";
        std::fs::write(&tmp, content).unwrap();
        let lut = parse_cube_lut(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(lut.size, 2);
        assert!((lut.domain_min[0] - 0.1).abs() < 1e-5);
        assert!((lut.domain_max[0] - 0.9).abs() < 1e-5);
        // Entry 0 must stay 0.0, entry 7 must stay 1.0 (not rescaled by domain)
        assert!(f16::from_bits(lut.data16f[0]).to_f32().abs() < 1e-3);
        assert!((f16::from_bits(lut.data16f[7 * 4]).to_f32() - 1.0).abs() < 1e-3);

        // Synthetic level-4 (64x64, N=16) identity HaldCLUT PNG roundtrip!
        let n = 16usize;
        let w = 64u32;
        let mut hald = image::RgbImage::new(w, w);
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let idx = (b * n + g) * n + r;
                    let x = (idx % w as usize) as u32;
                    let y = (idx / w as usize) as u32;
                    let rv = ((r as f32 / (n - 1) as f32) * 255.0).round() as u8;
                    let gv = ((g as f32 / (n - 1) as f32) * 255.0).round() as u8;
                    let bv = ((b as f32 / (n - 1) as f32) * 255.0).round() as u8;
                    hald.put_pixel(x, y, image::Rgb([rv, gv, bv]));
                }
            }
        }
        let hpath = std::env::temp_dir().join(format!("pl-hald-{}.png", uuid::Uuid::new_v4()));
        hald.save(&hpath).unwrap();
        let (_title, size, entries) = parse_hald_clut_image(&hpath).unwrap();
        let _ = std::fs::remove_file(&hpath);
        assert_eq!(size, 16);
        assert_eq!(entries.len(), 16 * 16 * 16);
        assert!(entries[0][0] < 0.01 && entries[0][2] < 0.01);
        assert!(entries[15][0] > 0.99 && entries[15][1] < 0.01);
        assert!(entries[16 * 16 * 16 - 1][2] > 0.99);
    }

    #[test]
    fn unique_export_never_overwrites_existing_file() {
        let dir = std::env::temp_dir().join(format!("pl-exp-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let p1 = unique_export_path(&dir, "DSC001", "jpg");
        let rgba = vec![120u8, 130, 140, 255].repeat(16);
        export_atomic_highbit(&rgba, None, 4, 4, &p1, "JPEG", 92, None).unwrap();
        let original = std::fs::read(&p1).unwrap();
        let changed = [20u8, 30, 40, 255].repeat(16);
        assert!(export_atomic_highbit(&changed, None, 4, 4, &p1, "JPEG", 92, None).is_err());
        assert_eq!(std::fs::read(&p1).unwrap(), original);
        let p2 = unique_export_path(&dir, "DSC001", "jpg");
        assert_ne!(p1, p2);
        export_atomic_highbit(&rgba, None, 4, 4, &p2, "JPEG", 92, None).unwrap();
        assert!(p1.exists() && p2.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn aesthetic_stats_eyedropper_and_brush_raster_work() {
        // Bright center on dark background -> positive center_vs_edge_ev
        let mut rgba = vec![30u8, 30, 30, 255].repeat(30 * 30);
        for y in 10..20 {
            for x in 10..20 {
                let i = (y * 30 + x) * 4;
                rgba[i] = 200;
                rgba[i + 1] = 120;
                rgba[i + 2] = 60;
            }
        }
        let st = compute_aesthetic_stats(&rgba, 30, 30);
        assert!(st.center_vs_edge_ev > 1.0, "bright center must have >+1 EV over dark surround");
        assert!(st.color_bands.iter().any(|b| b.name == "orange"));

        // Side-by-side JPEG stitching
        let b64 = compose_side_by_side_jpeg(&rgba, &rgba, 30, 30, 82).unwrap();
        assert!(b64.len() > 200);

        // Warm pixel sampled by WB eyedropper should cool temp below 5500K
        let warm = DecodedImage::from_srgb_rgba8(16, 16, &vec![210u8, 170, 130, 255].repeat(16 * 16));
        let (temp, _tint) = sample_wb_eyedropper(&warm, [0.5, 0.5]);
        assert!(temp < 5000.0, "warm cast should neutralize with cooler Kelvin, got {temp}");

        // Brush rasterization paints center and erases cleanly
        let painted = rasterize_brush_mask(
            &[BrushStroke {
                filled: false,
                points: vec![[0.5, 0.5]],
                radius: 0.2,
                erase: false,
            }],
            64,
        );
        assert!(painted[32 * 64 + 32] > 240);
        assert_eq!(painted[0], 0);
    }

    #[test]
    fn broadcast_skin_iline_lensfun_smartphone_and_labeled_composites_work() {
        // Healthy portrait skin RGB (230, 185, 145) must lie near broadcast YUV I-Line 123 deg (no +11.5 deg bias!)
        let skin_rgba = vec![230u8, 185, 145, 255].repeat(32 * 32);
        let st = compute_aesthetic_stats(&skin_rgba, 32, 32);
        let delta = st.skin_hue_delta_deg.expect("skin hue delta must be measured");
        assert!(
            delta.abs() < 4.5,
            "healthy skin (230,185,145) must have near-zero I-Line delta, got {delta:+.2}°"
        );

        // Smartphone tiny physical focal length must NOT receive ultra-wide full-frame distortion correction
        let iphone = PhotoMeta {
            make: "Apple".into(),
            camera: "iPhone 15 Pro".into(),
            focal: Some(6.765),
            ..Default::default()
        };
        assert_eq!(lookup_lensfun_profile(&iphone), (0.0, 0.0));

        // 2x2 and triptych composites with aspect-preserving letterbox and stamped labels produce valid JPEGs
        let a = vec![200u8, 160, 120, 255].repeat(40 * 30);
        let b = vec![120u8, 160, 210, 255].repeat(30 * 40);
        let b_fit = letterbox_rgba(&b, 30, 40, 40, 30);
        let g2 = compose_grid_2x2_jpeg(&a, &a, &a, &a, 40, 30, 82).unwrap();
        let tri = compose_triptych_jpeg(&a, &a, &b_fit, 40, 30, 82).unwrap();
        assert!(g2.len() > 200 && tri.len() > 200);
    }
}
