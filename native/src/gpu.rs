use crate::image_io::{write_cube_lut_file, CubeLut, DecodedImage};
use crate::recipe::{eval_monotone_curve, Geometry, MaskCombine, MaskKind, Recipe};
use crate::vision::{
    apply_inpaint_regions_with_onnx, compute_vision_maps_oriented, OnnxPackStatus, VisionMaps,
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use half::f16;
use std::path::Path;
use std::sync::Arc;

pub fn photo_device(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
    let limits = adapter.limits();
    wgpu::DeviceDescriptor {
        label: Some("PortraitLab photo device"),
        required_limits: wgpu::Limits {
            max_texture_dimension_2d: limits.max_texture_dimension_2d.min(16384),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub const MAX_GPU_MASKS: usize = 16;
pub const MAX_GPU_SPOTS: usize = 32;
pub const BRUSH_TEX_SIZE: u32 = 512;

/// Compute exact effective output dimensions `(width, height)` after 90-degree `turn` and `crop`.
pub fn effective_dimensions(src_w: u32, src_h: u32, geom: &Geometry) -> (u32, u32) {
    let (rot_w, rot_h) = if geom.turn % 2 == 1 {
        (src_h.max(1), src_w.max(1))
    } else {
        (src_w.max(1), src_h.max(1))
    };
    let crop = geom.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let out_w = ((rot_w as f32 * crop[2].clamp(0.05, 1.0)).round() as u32).max(1);
    let out_h = ((rot_h as f32 * crop[3].clamp(0.05, 1.0)).round() as u32).max(1);
    (out_w, out_h)
}

/// CPU twin of `photo_to_source_uv` so interactive WB Eyedropper samples the exact same pixel as the GPU!
pub fn photo_uv_to_source_uv(
    photo_uv: [f32; 2],
    recipe: &Recipe,
    src_w: u32,
    src_h: u32,
) -> [f32; 2] {
    let geom = &recipe.geometry;
    let (rot_w, rot_h) = if geom.turn % 2 == 1 {
        (src_h.max(1), src_w.max(1))
    } else {
        (src_w.max(1), src_h.max(1))
    };
    let aspect = (rot_w as f32 / rot_h as f32).max(0.05);
    let mut uv = photo_uv;
    let k = recipe.optics.distortion / 100. * 0.22;
    if k.abs() > 1e-4 {
        let a = aspect.max(0.1);
        let fit = 1. / (1. + k.max(0.) * (1. + a * a) * 0.35);
        let x = (uv[0] - 0.5) * 2. * a * fit;
        let y = (uv[1] - 0.5) * 2. * fit;
        let factor = 1. + k * (x * x + y * y) * 0.35;
        uv = [x * factor / a * 0.5 + 0.5, y * factor * 0.5 + 0.5];
    }
    let vp = (geom.vertical / 100.0) * 0.22;
    let hp = (geom.horizontal / 100.0) * 0.22;
    if vp.abs() > 1e-4 || hp.abs() > 1e-4 {
        let qx = uv[0] * 2.0 - 1.0;
        let qy = uv[1] * 2.0 - 1.0;
        let denom = (1.0 + qy * vp + qx * hp).max(0.35);
        uv = [qx / denom * 0.5 + 0.5, qy / denom * 0.5 + 0.5];
    }
    let ang = geom.rotate.to_radians();
    if ang.abs() > 1e-4 {
        let ca = (-ang).cos();
        let sa = (-ang).sin();
        let zoom = 1.0 / (ca.abs() + sa.abs() * aspect.max(1.0 / aspect));
        let qx = (uv[0] - 0.5) * zoom * aspect;
        let qy = (uv[1] - 0.5) * zoom;
        let rx = qx * ca - qy * sa;
        let ry = qx * sa + qy * ca;
        uv = [rx / aspect + 0.5, ry + 0.5];
    }
    if geom.flip_h {
        uv[0] = 1.0 - uv[0];
    }
    if geom.flip_v {
        uv[1] = 1.0 - uv[1];
    }
    match geom.turn % 4 {
        1 => [uv[1], 1.0 - uv[0]],
        2 => [1.0 - uv[0], 1.0 - uv[1]],
        3 => [1.0 - uv[1], uv[0]],
        _ => uv,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuMask {
    /// [kind (0=grad,1=radial,2=luma,3=color,4=brush), combine(0=norm,1=intersect,2=subtract), invert, opacity(0..1)]
    pub info: [f32; 4],
    /// [start.x, start.y, end.x, end.y] or [center.x, center.y, radius.x, radius.y]
    pub geom: [f32; 4],
    /// [lum_min, lum_max, hue_deg, hue_range_deg]
    pub range: [f32; 4],
    /// [sat_min, feather(0..1), exposure, contrast]
    pub adj0: [f32; 4],
    /// [highlights, shadows, warmth, tint]
    pub adj1: [f32; 4],
    /// [saturation, clarity, dehaze, sharpening]
    pub adj2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuSpot {
    /// [dst.x, dst.y, src.x, src.y] in full oriented photo_uv
    pub coords: [f32; 4],
    /// [radius, feather(0..1), clone_mode(0=heal,1=clone), opacity(0..1)]
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GpuParams {
    /// [exposure, contrast, highlights, shadows]
    pub tone0: [f32; 4],
    /// [whites, blacks, texture, clarity]
    pub tone1: [f32; 4],
    /// [dehaze, temp_kelvin, tint_delta, saturation]
    pub tone2: [f32; 4],
    /// [vibrance, sharpening, noise_reduction, vignette]
    pub tone3: [f32; 4],
    /// [grain, lut_strength, mask_count, show_original]
    pub flags: [f32; 4],
    /// [rotate_rad, turn(0..3), flip_h, flip_v]
    pub geom0: [f32; 4],
    /// [vertical_persp, horizontal_persp, post_turn_aspect, split_x(-1=off)]
    pub geom1: [f32; 4],
    /// [crop_x, crop_y, crop_w, crop_h]
    pub crop: [f32; 4],
    /// [sub_x, sub_y, sub_w, sub_h]
    pub view: [f32; 4],
    /// [ref_step_x, ref_step_y, mask_overlay_idx(-1=off), dither_enable]
    pub extra: [f32; 4],
    /// [lut_domain_min.x, lut_domain_min.y, lut_domain_min.z, out_aspect]
    pub lut0: [f32; 4],
    /// [lut_domain_max.x, lut_domain_max.y, lut_domain_max.z, output_linear]
    pub lut1: [f32; 4],
    /// [lut_size, show_clipping, temporary viewport quarter turns, _pad1]
    pub flags_ex: [f32; 4],
    /// [distortion/100, lens_vignette/100, defringe/100, chroma_nr/100]
    pub optics0: [f32; 4],
    /// [ca_red/100, ca_blue/100, spot_count, 0]
    pub optics1: [f32; 4],
    /// Camera Calibration: [red_hue/100, red_sat/100, green_hue/100, green_sat/100]
    pub cal0: [f32; 4],
    /// [blue_hue/100, blue_sat/100, bw_enabled(0/1), 0]
    pub cal1: [f32; 4],
    /// B&W Mixer 0..3: [red, orange, yellow, green] / 100
    pub bw0: [f32; 4],
    /// B&W Mixer 4..7: [aqua, blue, purple, magenta] / 100
    pub bw1: [f32; 4],
    /// Film & Depth FX: [halation/100, orton_glow/100, lens_blur/100, focus_depth(0..1)]
    pub fx0: [f32; 4],
    /// Portrait & Atmosphere FX: [depth_haze/100, skin_smooth/100, eye_enhance/100, teeth_whiten/100]
    pub fx1: [f32; 4],
    pub spatial: [f32;4],
    pub skin_shift: [f32;4],
    pub portrait: [[[f32;4];4];crate::recipe::FACE_LIMIT+1],
    /// 8 HSL bands: [hue/100, sat/100, lum/100, 0]
    pub hsl: [[f32; 4]; 8],
    /// 3 Grading wheels (shadows, midtones, highlights): [hue_deg, sat/100, lum/100, 0]
    pub grading: [[f32; 4]; 3],
    /// Up to 16 universal physical + brush masks
    pub masks: [GpuMask; MAX_GPU_MASKS],
    /// Up to 32 non-destructive heal/clone spots
    pub spots: [GpuSpot; MAX_GPU_SPOTS],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurUniform {
    /// [dir_x, dir_y, texel_x, texel_y]
    step: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
pub struct LutUniformInfo {
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}

impl Default for LutUniformInfo {
    fn default() -> Self {
        Self {
            size: 2,
            domain_min: [0.0, 0.0, 0.0],
            domain_max: [1.0, 1.0, 1.0],
        }
    }
}

impl GpuParams {
    #[allow(clippy::too_many_arguments)]
    pub fn from_recipe(
        recipe: &Recipe,
        src_w: u32,
        src_h: u32,
        show_original: bool,
        show_clipping: bool,
        show_uncropped: bool,
        split_x: f32,
        view: [f32; 4],
        selected_layer_idx: Option<usize>,
        lut_info: Option<LutUniformInfo>,
        output_linear: bool,
        dither_8bit: bool,
    ) -> Self {
        let mut p = Self::zeroed();
        p.tone0 = [
            recipe.tone.exposure,
            recipe.tone.contrast / 100.0,
            recipe.tone.highlights / 100.0,
            recipe.tone.shadows / 100.0,
        ];
        p.tone1 = [
            recipe.tone.whites / 100.0,
            recipe.tone.blacks / 100.0,
            recipe.tone.texture / 100.0,
            recipe.tone.clarity / 100.0,
        ];
        p.tone2 = [
            recipe.tone.dehaze / 100.0,
            recipe.wb.temp.clamp(2000.0, 50000.0),
            recipe.wb.tint / 150.0,
            recipe.color.saturation / 100.0,
        ];
        p.tone3 = [
            recipe.color.vibrance / 100.0,
            recipe.detail.sharpening / 100.0,
            recipe.detail.noise_reduction / 100.0,
            recipe.effects.vignette / 100.0,
        ];
        p.optics0 = [
            recipe.optics.distortion / 100.0,
            recipe.optics.lens_vignette / 100.0,
            recipe.optics.defringe / 100.0,
            recipe.detail.chroma_nr / 100.0,
        ];

        let active_spots = recipe.spots.len().min(MAX_GPU_SPOTS);
        p.optics1 = [
            recipe.optics.ca_red / 100.0,
            recipe.optics.ca_blue / 100.0,
            active_spots as f32,
            0.0,
        ];
        p.cal0 = [
            recipe.color.calibration.red_hue / 100.0,
            recipe.color.calibration.red_sat / 100.0,
            recipe.color.calibration.green_hue / 100.0,
            recipe.color.calibration.green_sat / 100.0,
        ];
        p.cal1 = [
            recipe.color.calibration.blue_hue / 100.0,
            recipe.color.calibration.blue_sat / 100.0,
            if recipe.color.bw.enabled { 1.0 } else { 0.0 },
            0.0,
        ];
        let bw_a = recipe.color.bw.as_array();
        p.bw0 = [bw_a[0] / 100.0, bw_a[1] / 100.0, bw_a[2] / 100.0, bw_a[3] / 100.0];
        p.bw1 = [bw_a[4] / 100.0, bw_a[5] / 100.0, bw_a[6] / 100.0, bw_a[7] / 100.0];
        p.fx0 = [
            recipe.effects.halation / 100.0,
            recipe.effects.orton_glow / 100.0,
            recipe.effects.lens_blur / 100.0,
            recipe.effects.focus_depth.clamp(0.0, 1.0),
        ];
        let e=&recipe.effects;
        p.fx1 = [e.depth_haze/100.0,0.,0.,0.];
        p.spatial=[e.smart_denoise/100.,e.micro_detail/100.,e.fabric/100.,0.];
        p.skin_shift=[e.skin_shift[0].clamp(-0.6,0.6),e.skin_shift[1].clamp(-0.05,0.05),e.skin_shift[2].clamp(-0.05,0.05),0.];
        for (i,params) in p.portrait.iter_mut().enumerate() {
            let pt=e.faces.get(&(i as u8)).unwrap_or(&e.portrait);
            *params=[
                [pt.skin_smooth,pt.pore_keep,pt.blemish,pt.dodge_burn],
                [pt.shine,pt.skin_even,pt.redness,pt.skin_light],
                [pt.under_eye,pt.eye_enhance,pt.sclera,pt.teeth_whiten],
                [pt.fill_light,0.,0.,0.],
            ].map(|v|v.map(|n|(n/100.).clamp(-1.,1.)));
        }
        for (i, s) in recipe.spots.iter().take(MAX_GPU_SPOTS).enumerate() {
            p.spots[i] = GpuSpot {
                coords: [s.dst[0], s.dst[1], s.src[0], s.src[1]],
                params: [
                    s.radius.clamp(0.003, 0.25),
                    (s.feather / 100.0).clamp(0.02, 1.0),
                    if s.clone_mode { 1.0 } else { 0.0 },
                    (s.opacity / 100.0).clamp(0.0, 1.0),
                ],
            };
        }

        let has_lut = lut_info.is_some();
        let lut_str = match &recipe.look {
            Some(l) if l.enabled && has_lut => (l.strength / 100.0).clamp(0.0, 1.0),
            _ => 0.0,
        };

        let mut active_masks = Vec::with_capacity(MAX_GPU_MASKS);
        let mut mapped_overlay: i32 = -1;
        for (orig_idx, l) in recipe.layers.iter().enumerate() {
            if !l.enabled {
                continue;
            }
            if active_masks.len() >= MAX_GPU_MASKS {
                break;
            }
            if selected_layer_idx == Some(orig_idx) {
                mapped_overlay = active_masks.len() as i32;
            }
            active_masks.push(l);
        }

        p.flags = [
            recipe.effects.grain / 100.0,
            lut_str,
            active_masks.len() as f32,
            if show_original { 1.0 } else { 0.0 },
        ];

        let (rot_w, rot_h) = if recipe.geometry.turn % 2 == 1 {
            (src_h.max(1), src_w.max(1))
        } else {
            (src_w.max(1), src_h.max(1))
        };
        let post_turn_aspect = rot_w as f32 / rot_h as f32;
        let eff_geom = if show_uncropped {
            let mut g = recipe.geometry.clone();
            g.crop = None;
            g
        } else {
            recipe.geometry.clone()
        };
        let (eff_w, eff_h) = effective_dimensions(src_w, src_h, &eff_geom);
        let out_aspect = eff_w as f32 / eff_h.max(1) as f32;

        p.geom0 = [
            recipe.geometry.rotate.to_radians(),
            (recipe.geometry.turn % 4) as f32,
            if recipe.geometry.flip_h { 1.0 } else { 0.0 },
            if recipe.geometry.flip_v { 1.0 } else { 0.0 },
        ];
        p.geom1 = [
            recipe.geometry.vertical / 100.0,
            recipe.geometry.horizontal / 100.0,
            post_turn_aspect,
            split_x,
        ];
        p.crop = if show_uncropped {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            recipe.geometry.crop.unwrap_or([0.0, 0.0, 1.0, 1.0])
        };
        p.view = view;

        // Resolution-independent physical step normalized to shortest image edge (1/1400 of short side)
        // Guarantees 100% WYSIWYG parity between 2560px preview and 60MP full-res exports!
        let aspect_src = src_w.max(1) as f32 / src_h.max(1) as f32;
        let step_short = (1.0f32 / 1400.0).max(1.0 / src_w.min(src_h).max(1) as f32);
        let (step_x, step_y) = if aspect_src >= 1.0 {
            (step_short / aspect_src, step_short)
        } else {
            (step_short, step_short * aspect_src)
        };
        p.extra = [
            step_x,
            step_y,
            mapped_overlay as f32,
            if dither_8bit { 1.0 } else { 0.0 },
        ];

        let li = lut_info.unwrap_or_default();
        p.lut0 = [li.domain_min[0], li.domain_min[1], li.domain_min[2], out_aspect];
        p.lut1 = [
            li.domain_max[0],
            li.domain_max[1],
            li.domain_max[2],
            if output_linear { 1.0 } else { 0.0 },
        ];
        p.flags_ex = [
            li.size.max(2) as f32,
            if show_clipping { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];

        for (i, band) in recipe.color.hsl.as_array().iter().enumerate() {
            p.hsl[i] = [
                band.hue / 100.0,
                band.saturation / 100.0,
                band.luminance / 100.0,
                0.0,
            ];
        }
        let gw = [
            recipe.color.grading.shadows,
            recipe.color.grading.midtones,
            recipe.color.grading.highlights,
        ];
        for (i, w) in gw.iter().enumerate() {
            p.grading[i] = [w.hue, w.saturation / 100.0, w.luminance / 100.0, 0.0];
        }

        for (i, l) in active_masks.iter().enumerate() {
            let kind_id = match l.kind {
                MaskKind::Gradient => 0.0,
                MaskKind::Radial => 1.0,
                MaskKind::Luminance => 2.0,
                MaskKind::ColorRange => 3.0,
                MaskKind::Brush => 4.0,
                MaskKind::Semantic => 5.0,
            };
            let combine_id = match l.combine {
                MaskCombine::Normal => 0.0,
                MaskCombine::IntersectPrev => 1.0,
                MaskCombine::SubtractPrev => 2.0,
            };
            let geom = match l.kind {
                MaskKind::Gradient => [l.start[0], l.start[1], l.end[0], l.end[1]],
                _ => [
                    l.center[0],
                    l.center[1],
                    l.radius[0].max(0.02),
                    l.radius[1].max(0.02),
                ],
            };
            let range = if l.kind == MaskKind::Semantic {
                [l.semantic.code(), l.lum_max, l.hue, l.hue_range.max(5.0)]
            } else {
                [l.lum_min, l.lum_max, l.hue, l.hue_range.max(5.0)]
            };
            p.masks[i] = GpuMask {
                info: [
                    kind_id,
                    combine_id,
                    if l.invert { 1.0 } else { 0.0 },
                    (l.opacity / 100.0).clamp(0.0, 1.0),
                ],
                geom,
                range,
                adj0: [
                    l.sat_min,
                    (l.feather / 100.0).clamp(0.01, 1.0),
                    l.adjust.exposure,
                    l.adjust.contrast / 100.0,
                ],
                adj1: [
                    l.adjust.highlights / 100.0,
                    l.adjust.shadows / 100.0,
                    l.adjust.warmth / 100.0,
                    l.adjust.tint / 100.0,
                ],
                adj2: [
                    l.adjust.saturation / 100.0,
                    l.adjust.clarity / 100.0,
                    l.adjust.dehaze / 100.0,
                    l.adjust.sharpening / 100.0,
                ],
            };
        }
        p
    }
}

pub fn build_curve_rgba(recipe: &Recipe) -> Vec<u8> {
    let channels = [
        eval_monotone_curve(&recipe.tone.curve_master),
        eval_monotone_curve(&recipe.tone.curve_r),
        eval_monotone_curve(&recipe.tone.curve_g),
        eval_monotone_curve(&recipe.tone.curve_b),
    ];
    let mut out = vec![0u8; 256 * 4 * 4];
    for (row, ch) in channels.iter().enumerate() {
        for x in 0..256 {
            let v = (ch[x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            let idx = (row * 256 + x) * 4;
            out[idx] = v;
            out[idx + 1] = v;
            out[idx + 2] = v;
            out[idx + 3] = 255;
        }
    }
    out
}

/// Separable 9-tap Gaussian blur shader run in linear RGBA16F space (multi-pass pyramid for halo-free Clarity, Dehaze, Chroma NR & Heal!).
const BLUR_SHADER_WGSL: &str = r#"
struct BlurUniform {
    step: vec4<f32>,
};
@group(0) @binding(0) var in_tex: texture_2d<f32>;
@group(0) @binding(1) var in_sampler: sampler;
@group(0) @binding(2) var<uniform> B: BlurUniform;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blur(@builtin(vertex_index) vid: u32) -> VsOut {
    var pts = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let p = pts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_blur(in: VsOut) -> @location(0) vec4<f32> {
    let dir = B.step.xy * B.step.zw;
    let w0 = 0.2270270270;
    let w1 = 0.1945945946;
    let w2 = 0.1216216216;
    let w3 = 0.0540540541;
    let w4 = 0.0162162162;
    var acc = textureSampleLevel(in_tex, in_sampler, in.uv, 0.0).rgb * w0;
    acc += (textureSampleLevel(in_tex, in_sampler, in.uv + dir * 1.0, 0.0).rgb
          + textureSampleLevel(in_tex, in_sampler, in.uv - dir * 1.0, 0.0).rgb) * w1;
    acc += (textureSampleLevel(in_tex, in_sampler, in.uv + dir * 2.0, 0.0).rgb
          + textureSampleLevel(in_tex, in_sampler, in.uv - dir * 2.0, 0.0).rgb) * w2;
    acc += (textureSampleLevel(in_tex, in_sampler, in.uv + dir * 3.0, 0.0).rgb
          + textureSampleLevel(in_tex, in_sampler, in.uv - dir * 3.0, 0.0).rgb) * w3;
    acc += (textureSampleLevel(in_tex, in_sampler, in.uv + dir * 4.0, 0.0).rgb
          + textureSampleLevel(in_tex, in_sampler, in.uv - dir * 4.0, 0.0).rgb) * w4;
    return vec4<f32>(max(acc, vec3<f32>(0.0)), 1.0);
}
"#;

pub const PHOTO_SHADER_WGSL: &str = r#"
struct GpuMask {
    info: vec4<f32>,
    geom: vec4<f32>,
    range: vec4<f32>,
    adj0: vec4<f32>,
    adj1: vec4<f32>,
    adj2: vec4<f32>,
};

struct GpuSpot {
    coords: vec4<f32>,
    params: vec4<f32>,
};

struct GpuParams {
    tone0: vec4<f32>,
    tone1: vec4<f32>,
    tone2: vec4<f32>,
    tone3: vec4<f32>,
    flags: vec4<f32>,
    geom0: vec4<f32>,
    geom1: vec4<f32>,
    crop: vec4<f32>,
    view: vec4<f32>,
    extra: vec4<f32>,
    lut0: vec4<f32>,
    lut1: vec4<f32>,
    flags_ex: vec4<f32>,
    optics0: vec4<f32>,
    optics1: vec4<f32>,
    cal0: vec4<f32>,
    cal1: vec4<f32>,
    bw0: vec4<f32>,
    bw1: vec4<f32>,
    fx0: vec4<f32>,
    fx1: vec4<f32>,
    spatial: vec4<f32>,
    skin_shift: vec4<f32>,
    portrait: array<array<vec4<f32>, 4>,9>,
    hsl: array<vec4<f32>, 8>,
    grading: array<vec4<f32>, 3>,
    masks: array<GpuMask, 16>,
    spots: array<GpuSpot, 32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var curve_tex: texture_2d<f32>;
@group(0) @binding(3) var lut3d_tex: texture_3d<f32>;
@group(0) @binding(4) var<uniform> P: GpuParams;
@group(0) @binding(5) var blur_tex: texture_2d<f32>;
@group(0) @binding(6) var brush_tex: texture_2d_array<f32>;
@group(0) @binding(7) var sem_tex: texture_2d_array<f32>;
@group(0) @binding(8) var original_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pts = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let p = pts[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn srgb_to_lin(c_in: vec3<f32>) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn lin_to_srgb(c_in: vec3<f32>) -> vec3<f32> {
    let c = clamp(c_in, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn luma709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn filmic_rolloff(lin_in: vec3<f32>) -> vec3<f32> {
    let lin = max(lin_in, vec3<f32>(0.0));
    let peak = max(max(lin.r, lin.g), lin.b);
    // Keep SDR [0..0.95] 100% linear-exact so pure whites aren't crushed to gray and highlight clipping detection stays honest!
    let shoulder = 0.95;
    if (peak <= shoulder) {
        return lin;
    }
    let excess = peak - shoulder;
    let compressed_peak = shoulder + (1.0 - shoulder) * (excess / (excess + (1.0 - shoulder)));
    let scale = compressed_peak / max(peak, 1e-5);
    var out = lin * scale;
    let desat = clamp((peak - 1.0) * 0.28, 0.0, 0.55);
    let y = luma709(out);
    out = mix(out, vec3<f32>(y), desat);
    return clamp(out, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn apply_contrast_srgb(c: vec3<f32>, amt: f32) -> vec3<f32> {
    if (abs(amt) <= 0.001) {
        return c;
    }
    if (amt > 0.0) {
        let k = 1.0 + amt * 4.5;
        let lo = 1.0 / (1.0 + exp(k * 0.5));
        let hi = 1.0 / (1.0 + exp(-k * 0.5));
        let sig = (1.0 / (1.0 + exp(-k * (c - vec3<f32>(0.5)))) - vec3<f32>(lo)) / max(hi - lo, 1e-4);
        return clamp(mix(c, sig, amt), vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        let t = clamp(-amt * 0.65, 0.0, 0.65);
        return clamp(mix(c, vec3<f32>(0.5), t), vec3<f32>(0.0), vec3<f32>(1.0));
    }
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let d = mx - mn;
    let l = 0.5 * (mx + mn);
    var h = 0.0;
    var s = 0.0;
    if (d > 1e-5) {
        s = d / max(1.0 - abs(2.0 * l - 1.0), 1e-5);
        if (mx == c.r) {
            h = (c.g - c.b) / d + select(0.0, 6.0, c.g < c.b);
        } else if (mx == c.g) {
            h = (c.b - c.r) / d + 2.0;
        } else {
            h = (c.r - c.g) / d + 4.0;
        }
        h = h * 60.0;
    }
    return vec3<f32>(h, clamp(s, 0.0, 1.0), clamp(l, 0.0, 1.0));
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let h = ((hsl.x % 360.0) + 360.0) % 360.0;
    let s = clamp(hsl.y, 0.0, 1.0);
    let l = clamp(hsl.z, 0.0, 1.0);
    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(((h / 60.0) % 2.0) - 1.0));
    let m = l - 0.5 * c;
    var rgb = vec3<f32>(0.0);
    if (h < 60.0) { rgb = vec3<f32>(c, x, 0.0); }
    else if (h < 120.0) { rgb = vec3<f32>(x, c, 0.0); }
    else if (h < 180.0) { rgb = vec3<f32>(0.0, c, x); }
    else if (h < 240.0) { rgb = vec3<f32>(0.0, x, c); }
    else if (h < 300.0) { rgb = vec3<f32>(x, 0.0, c); }
    else { rgb = vec3<f32>(c, 0.0, x); }
    return clamp(rgb + vec3<f32>(m), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hue_dist(a: f32, b: f32) -> f32 {
    return abs(((a - b + 540.0) % 360.0) - 180.0);
}

fn wb_gain(temp_k: f32, tint_norm: f32) -> vec3<f32> {
    let log_t = log2(clamp(temp_k, 2000.0, 50000.0) / 5500.0);
    let r_g = exp2(log_t * 0.48);
    let b_g = exp2(-log_t * 0.48);
    let g_g = exp2(-tint_norm * 0.28);
    let raw = vec3<f32>(r_g, g_g, b_g);
    let lum = max(luma709(raw), 1e-4);
    return raw / lum;
}

/// Apply Brown-Conrady radial lens distortion with automatic corner-fit zoom.
fn apply_lens_distortion(uv: vec2<f32>) -> vec2<f32> {
    let k1 = P.optics0.x * 0.22;
    if (abs(k1) <= 1e-4) {
        return uv;
    }
    let aspect = max(P.geom1.z, 0.1);
    var p = (uv - 0.5) * 2.0;
    p.x *= aspect;
    let r2 = dot(p, p);
    // Normalize so corners don't pull black edges when correcting barrel distortion
    let corner_r2 = 1.0 + aspect * aspect;
    let fit = select(1.0, 1.0 / (1.0 + k1 * corner_r2 * 0.35), k1 > 0.0);
    let p_scaled = p * fit;
    let rs2 = dot(p_scaled, p_scaled);
    let distorted = p_scaled * (1.0 + k1 * rs2 * 0.35);
    return vec2<f32>(distorted.x / aspect, distorted.y) * 0.5 + 0.5;
}

fn photo_to_source_uv(photo_uv: vec2<f32>) -> vec2<f32> {
    var uv = apply_lens_distortion(photo_uv);
    let vp = P.geom1.x * 0.22;
    let hp = P.geom1.y * 0.22;
    if (abs(vp) > 1e-4 || abs(hp) > 1e-4) {
        var q = uv * 2.0 - 1.0;
        let denom = max(0.35, 1.0 + q.y * vp + q.x * hp);
        q = q / denom;
        uv = q * 0.5 + 0.5;
    }
    let ang = P.geom0.x;
    if (abs(ang) > 1e-4) {
        let aspect = max(P.geom1.z, 0.05);
        let ca = cos(-ang);
        let sa = sin(-ang);
        let zoom = 1.0 / (abs(ca) + abs(sa) * max(aspect, 1.0 / aspect));
        var q = (uv - 0.5) * zoom;
        q.x *= aspect;
        let r = vec2<f32>(q.x * ca - q.y * sa, q.x * sa + q.y * ca);
        uv = vec2<f32>(r.x / aspect, r.y) + 0.5;
    }
    if (P.geom0.z > 0.5) { uv.x = 1.0 - uv.x; }
    if (P.geom0.w > 0.5) { uv.y = 1.0 - uv.y; }
    let turn = i32(P.geom0.y + 0.5) % 4;
    if (turn == 1) { uv = vec2<f32>(uv.y, 1.0 - uv.x); }
    else if (turn == 2) { uv = vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }
    else if (turn == 3) { uv = vec2<f32>(1.0 - uv.y, uv.x); }
    return uv;
}

/// Sample source texture with optional lateral Red/Blue chromatic aberration correction.
fn sample_source_optics(suv: vec2<f32>) -> vec3<f32> {
    let ca_r = P.optics1.x * 0.008;
    let ca_b = P.optics1.y * 0.008;
    if (abs(ca_r) <= 1e-5 && abs(ca_b) <= 1e-5) {
        return max(textureSampleLevel(src_tex, src_sampler, suv, 0.0).rgb, vec3<f32>(0.0));
    }
    let d = suv - vec2<f32>(0.5);
    let r = max(textureSampleLevel(src_tex, src_sampler, suv + d * ca_r, 0.0).r, 0.0);
    let g = max(textureSampleLevel(src_tex, src_sampler, suv, 0.0).g, 0.0);
    let b = max(textureSampleLevel(src_tex, src_sampler, suv + d * ca_b, 0.0).b, 0.0);
    return vec3<f32>(r, g, b);
}

fn cbrt_safe(x: f32) -> f32 {
    return sign(x) * pow(abs(x), 1.0 / 3.0);
}

/// Exact Bjorn Ottosson linear-sRGB -> OKLab perceptual color transform.
fn lin_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let l = max(0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b, 0.0);
    let m = max(0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b, 0.0);
    let s = max(0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b, 0.0);
    let l_ = cbrt_safe(l);
    let m_ = cbrt_safe(m);
    let s_ = cbrt_safe(s);
    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    );
}

/// Exact inverse OKLab -> linear-sRGB transform.
fn oklab_to_lin(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return max(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
       -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
       -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ), vec3<f32>(0.0));
}

/// Camera Calibration 3x3 RGB Primary Hue & Saturation Matrix in linear light (Lightroom-style film/teal-orange core!).
fn apply_camera_calibration(lin: vec3<f32>) -> vec3<f32> {
    let rh = P.cal0.x; let rs = P.cal0.y;
    let gh = P.cal0.z; let gs = P.cal0.w;
    let bh = P.cal1.x; let bs = P.cal1.y;
    if (abs(rh) + abs(rs) + abs(gh) + abs(gs) + abs(bh) + abs(bs) < 0.001) {
        return lin;
    }
    var r_col = vec3<f32>(1.0 + rs * 0.28, max(0.0, rh) * 0.22 - rs * 0.14, max(0.0, -rh) * 0.22 - rs * 0.14);
    var g_col = vec3<f32>(max(0.0, -gh) * 0.24 - gs * 0.14, 1.0 + gs * 0.28, max(0.0, gh) * 0.24 - gs * 0.14);
    var b_col = vec3<f32>(max(0.0, bh) * 0.24 - bs * 0.14, max(0.0, -bh) * 0.24 - bs * 0.14, 1.0 + bs * 0.28);
    // Preserve neutral white balance sum across rows
    let row_sum = r_col + g_col + b_col;
    let inv_sum = vec3<f32>(1.0) / max(row_sum, vec3<f32>(0.25));
    let out = lin.r * r_col + lin.g * g_col + lin.b * b_col;
    return max(out * inv_sum, vec3<f32>(0.0));
}

/// Evaluate raw mask weight (before combine/opacity) in full oriented photo_uv space.
fn eval_mask_raw(m: GpuMask, mi: i32, photo_uv: vec2<f32>, suv: vec2<f32>, c: vec3<f32>) -> f32 {
    let kind = i32(m.info.x + 0.5);
    let feather = max(0.02, m.adj0.y);
    var w = 0.0;
    if (kind == 0) {
        let a = m.geom.xy;
        let b = m.geom.zw;
        let ab = b - a;
        let len2 = max(dot(ab, ab), 1e-5);
        let t = dot(photo_uv - a, ab) / len2;
        w = 1.0 - smoothstep(0.0 - feather * 0.25, 1.0 + feather * 0.25, t);
    } else if (kind == 1) {
        let d = (photo_uv - m.geom.xy) / max(m.geom.zw, vec2<f32>(0.02));
        let dist = length(d);
        w = 1.0 - smoothstep(max(0.0, 1.0 - feather), 1.0 + feather * 0.35, dist);
    } else if (kind == 2) {
        let y = luma709(c);
        // Boundary-exact luminance mask: lum_min<=0 reaches 1.0 at pure black, lum_max>=1 reaches 1.0 at pure white!
        let lo = select(smoothstep(m.range.x - feather * 0.25, m.range.x + feather * 0.15, y), 1.0, m.range.x <= 0.001);
        let hi = select(1.0 - smoothstep(m.range.y - feather * 0.15, m.range.y + feather * 0.25, y), 1.0, m.range.y >= 0.999);
        w = clamp(lo * hi, 0.0, 1.0);
    } else if (kind == 3) {
        let hsl = rgb_to_hsl(c);
        let hd = hue_dist(hsl.x, m.range.z);
        let hw = 1.0 - smoothstep(m.range.w * (1.0 - feather * 0.5), m.range.w * (1.0 + feather * 0.5), hd);
        let sw = smoothstep(m.adj0.x * 0.5, m.adj0.x + 0.08, hsl.y);
        w = clamp(hw * sw, 0.0, 1.0);
    } else if (kind == 4) {
        w = textureSampleLevel(brush_tex, src_sampler, photo_uv, mi, 0.0).r;
    } else if (kind == 5) {
        // Real semantic / depth GPU mask (R=Sky, G=Subject, B=Skin, A=Depth[0=near..1=far])
        let sem = textureSampleLevel(sem_tex, src_sampler, suv, 0, 0.0);
        let sem_target = i32(m.range.x + 0.5);
        var s = 0.0;
        if (sem_target == 0) {
            s = sem.r;
        } else if (sem_target == 1) {
            s = sem.g;
        } else if (sem_target == 2) {
            s = sem.b;
        } else if (sem_target == 3) {
            s = 1.0 - sem.g;
        } else if (sem_target == 4) {
            s = 1.0 - smoothstep(0.18, 0.65, sem.a);
        } else {
            s = smoothstep(0.35, 0.85, sem.a);
        }
        let edge_lo = clamp(0.45 - feather * 0.42, 0.02, 0.48);
        let edge_hi = clamp(0.55 + feather * 0.42, 0.52, 0.98);
        w = smoothstep(edge_lo, edge_hi, s);
    }
    if (m.info.z > 0.5) {
        w = 1.0 - w;
    }
    return clamp(w, 0.0, 1.0);
}

fn apply_local(c_in: vec3<f32>, lum_detail_mid: f32, lum_detail_fine: f32, m: GpuMask, w: f32) -> vec3<f32> {
    if (w <= 0.001) {
        return c_in;
    }
    let lin_in = srgb_to_lin(c_in);
    var lin = lin_in * exp2(m.adj0.z * w);
    let loc_temp = 5500.0 * exp2(m.adj1.z * 0.55 * w);
    lin = max(lin * wb_gain(loc_temp, m.adj1.w * w), vec3<f32>(0.0));

    let ly = max(luma709(lin), 1e-5);
    let sy = lin_to_srgb(vec3<f32>(ly)).x;
    let hi_m = smoothstep(0.42, 0.95, sy);
    let sh_m = 1.0 - smoothstep(0.05, 0.55, sy);
    let l_gain = exp2((m.adj1.x * 0.85 * hi_m + m.adj1.y * 0.95 * sh_m) * w);
    lin *= l_gain;

    // C1-continuous local highlight shoulder: exact identity at w->0 (zero seam on bright skies!),
    // linear darkening when lin <= lin_in, and smooth asymptotic rolloff to 1.0 when brightening.
    let head = max(vec3<f32>(1.0) - lin_in, vec3<f32>(0.001));
    let pos_delta = max(lin - lin_in, vec3<f32>(0.0));
    let safe_lin = min(lin, lin_in) + head * (pos_delta / (pos_delta + head));

    var c = lin_to_srgb(safe_lin);
    let dh = m.adj2.z * w;
    if (abs(dh) > 0.001) {
        let y = luma709(c);
        c = apply_contrast_srgb(c, dh * 0.35);
        c = clamp(c - vec3<f32>(dh * 0.05 * (1.0 - y) * y * 2.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    c = apply_contrast_srgb(c, m.adj0.w * w);
    let ld = (lum_detail_mid * m.adj2.y * 0.50 + lum_detail_fine * m.adj2.w * 0.55) * w;
    c = clamp(c + vec3<f32>(ld), vec3<f32>(0.0), vec3<f32>(1.0));
    let g = luma709(c);
    c = clamp(mix(vec3<f32>(g), c, max(0.0, 1.0 + m.adj2.x * w)), vec3<f32>(0.0), vec3<f32>(1.0));
    return c;
}

fn finalize_output(c_srgb: vec3<f32>, view_uv: vec2<f32>) -> vec4<f32> {
    var out = clamp(c_srgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (P.extra.w > 0.5) {
        let p = floor(view_uv * 4096.0);
        let n1 = fract(sin(dot(p, vec2<f32>(12.9898, 78.233))) * 43758.5453);
        let n2 = fract(sin(dot(p + vec2<f32>(1.0, 1.0), vec2<f32>(39.346, 11.135))) * 43758.5453);
        out = clamp(out + vec3<f32>((n1 + n2 - 1.0) / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    if (P.lut1.w > 0.5) {
        return vec4<f32>(srgb_to_lin(out), 1.0);
    }
    return vec4<f32>(out, 1.0);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Screen-only rotation is applied after all photo-space edits. Offscreen
    // renders leave flags_ex.z at zero. Split comparison stays screen aligned.
    var view_uv = P.view.xy + in.uv * P.view.zw;
    let display_turn = i32(P.flags_ex.z + 0.5);
    if (display_turn == 1) { view_uv=vec2<f32>(view_uv.y,1.0-view_uv.x); }
    else if (display_turn == 2) { view_uv=vec2<f32>(1.0)-view_uv; }
    else if (display_turn == 3) { view_uv=vec2<f32>(1.0-view_uv.y,view_uv.x); }
    let photo_uv = P.crop.xy + view_uv * P.crop.zw;
    let suv = photo_to_source_uv(photo_uv);
    let out_of_bounds = suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0;
    if (out_of_bounds) {
        return finalize_output(vec3<f32>(0.078, 0.078, 0.078), view_uv);
    }

    var raw_lin = sample_source_optics(suv);

    if (P.flags.w > 0.5 || (P.geom1.w > 0.0 && in.uv.x < P.geom1.w)) {
        let original = textureSampleLevel(original_tex,src_sampler,suv,0.0).rgb;
        return finalize_output(lin_to_srgb(clamp(original, vec3<f32>(0.0), vec3<f32>(1.0))), view_uv);
    }

    // 0a. Pre-crop Optical Lens Vignette Correction in Linear Light
    var opt_gain = 1.0;
    if (abs(P.optics0.y) > 0.001) {
        let aspect = max(P.geom1.z, 0.1);
        var op = (photo_uv - 0.5) * 2.0;
        if (aspect > 1.0) { op.y /= aspect; } else { op.x *= aspect; }
        let r2 = dot(op, op);
        opt_gain = clamp(1.0 + P.optics0.y * 0.65 * smoothstep(0.10, 1.5, r2), 0.25, 2.6);
        raw_lin *= opt_gain;
    }

    // 0b. Non-Destructive GPU Spot Healing & Clone Stamp (in linear space before tone/color!)
    let spot_count = min(i32(P.optics1.z + 0.5), 32);
    let photo_aspect = max(P.geom1.z, 0.1);
    var healed_w = 0.0;
    for (var si = 0; si < spot_count; si = si + 1) {
        let sp = P.spots[si];
        var d = photo_uv - sp.coords.xy;
        if (photo_aspect > 1.0) { d.x *= photo_aspect; } else { d.y /= photo_aspect; }
        let rad = max(sp.params.x, 0.003);
        let dist = length(d) / rad;
        if (dist < 1.0) {
            let feather = max(0.05, sp.params.y);
            let sw = (1.0 - smoothstep(max(0.0, 1.0 - feather), 1.0, dist)) * sp.params.w;
            healed_w = max(healed_w, sw);
            let src_photo_uv = clamp(sp.coords.zw + (photo_uv - sp.coords.xy), vec2<f32>(0.0), vec2<f32>(1.0));
            let src_suv = photo_to_source_uv(src_photo_uv);
            let patch_lin = sample_source_optics(src_suv) * opt_gain;
            if (sp.params.z > 0.5) {
                // Direct Clone Stamp
                raw_lin = mix(raw_lin, patch_lin, sw);
            } else {
                // Frequency-Separated Illumination-Matched Heal (eliminates crescent band-aid seams!)
                let blur_dst = max(textureSampleLevel(blur_tex, src_sampler, suv, 0.0).rgb * opt_gain, vec3<f32>(0.005));
                let blur_src = max(textureSampleLevel(blur_tex, src_sampler, src_suv, 0.0).rgb * opt_gain, vec3<f32>(0.005));
                let illum_ratio = clamp(blur_dst / blur_src, vec3<f32>(0.25), vec3<f32>(4.0));
                let healed = patch_lin * illum_ratio;
                raw_lin = mix(raw_lin, healed, sw);
            }
        }
    }

    // Multi-pass Gaussian wide blur texture (scaled by opt_gain; blended toward healed pixel inside spot heals!)
    let raw_wide_lin = max(textureSampleLevel(blur_tex, src_sampler, suv, 0.0).rgb, vec3<f32>(0.0)) * opt_gain;
    let wide_blur_lin = mix(raw_wide_lin, raw_lin, healed_w * 0.75);

    // Fine 4-tap neighborhood for Texture / Sharpening / Bilateral Luma NR / Defringe (respects opt_gain & heal spots!)
    let t = P.extra.xy;
    let s_r = mix(max(textureSampleLevel(src_tex, src_sampler, suv + vec2<f32>(t.x, 0.0), 0.0).rgb, vec3<f32>(0.0)) * opt_gain, raw_lin, healed_w);
    let s_l = mix(max(textureSampleLevel(src_tex, src_sampler, suv - vec2<f32>(t.x, 0.0), 0.0).rgb, vec3<f32>(0.0)) * opt_gain, raw_lin, healed_w);
    let s_d = mix(max(textureSampleLevel(src_tex, src_sampler, suv + vec2<f32>(0.0, t.y), 0.0).rgb, vec3<f32>(0.0)) * opt_gain, raw_lin, healed_w);
    let s_u = mix(max(textureSampleLevel(src_tex, src_sampler, suv - vec2<f32>(0.0, t.y), 0.0).rgb, vec3<f32>(0.0)) * opt_gain, raw_lin, healed_w);

    var lin = raw_lin;
    // Signal-dependent bilateral denoise with variance shrinkage, before exposure.
    if P.spatial.x>0.001 {
        let level=P.spatial.x;
        let y0=luma709(raw_lin);
        let sigma=(0.005+0.064*sqrt(max(y0,0.0)))*(0.5+level);
        var acc=raw_lin;
        var weight=1.0;
        var variance=0.0;
        for(var j=0;j<12;j=j+1) {
            let a=f32(j)*2.399963;
            let offset=t*sqrt(1.0+f32(j)*0.55)*vec2<f32>(cos(a),sin(a));
            let q=textureSampleLevel(src_tex,src_sampler,suv+offset,0.0).rgb*opt_gain;
            let delta=luma709(q)-y0;
            let wgt=exp(-0.5*delta*delta/(sigma*sigma));
            variance+=wgt*delta*delta;
            acc+=wgt*q;
            weight+=wgt;
        }
        let ratio=clamp(weight*sigma*sigma/(variance+0.000001),0.0,1.0);
        lin=mix(lin,acc/weight,ratio*level*(1.0-healed_w));
    }

    // 1a. Dedicated Chrominance Noise Reduction (wipes out high-ISO color blotches while preserving 100% luma sharpness!)
    if (P.optics0.w > 0.001) {
        let cnr = clamp(P.optics0.w, 0.0, 1.0);
        let y_cur = luma709(lin);
        let y_bl = luma709(wide_blur_lin);
        let chroma_cur = lin - vec3<f32>(y_cur);
        let chroma_bl = wide_blur_lin - vec3<f32>(y_bl);
        // Edge-aware chroma protection so saturated small details don't bleed
        let ch_diff = length(chroma_cur - chroma_bl);
        let ch_w = exp(-ch_diff * ch_diff / max(0.008 + cnr * 0.08, 1e-5));
        let clean_chroma = mix(chroma_cur, chroma_bl, cnr * 0.90 * ch_w);
        lin = max(vec3<f32>(y_cur) + clean_chroma, vec3<f32>(0.0));
    }

    // 1b. Edge-Preserving Bilateral Luminance Noise Reduction
    if (P.tone3.z > 0.001) {
        let nr = clamp(P.tone3.z, 0.0, 1.0);
        let sigma_r = 0.015 + nr * 0.08;
        let inv_2s = 1.0 / max(2.0 * sigma_r * sigma_r, 1e-6);
        let y_c = luma709(lin);
        let wr = exp(-pow(luma709(s_r) - y_c, 2.0) * inv_2s);
        let wl = exp(-pow(luma709(s_l) - y_c, 2.0) * inv_2s);
        let wd = exp(-pow(luma709(s_d) - y_c, 2.0) * inv_2s);
        let wu = exp(-pow(luma709(s_u) - y_c, 2.0) * inv_2s);
        let wsum = 1.0 + wr + wl + wd + wu;
        let bilateral = (lin + s_r * wr + s_l * wl + s_d * wd + s_u * wu) / wsum;
        lin = mix(lin, bilateral, nr * 0.85);
    }

    // 1c. Purple / Green Fringe Defringing along High-Contrast Edges
    if (P.optics0.z > 0.001) {
        let df = clamp(P.optics0.z, 0.0, 1.0);
        let edge = abs(luma709(s_r) - luma709(s_l)) + abs(luma709(s_d) - luma709(s_u));
        let edge_m = smoothstep(0.04, 0.30, edge);
        let purple_excess = max(0.0, 0.5 * (lin.r + lin.b) - lin.g);
        let green_excess = max(0.0, lin.g - 0.5 * (lin.r + lin.b));
        let fringe = smoothstep(0.015, 0.14, purple_excess + green_excess * 0.7) * edge_m * df;
        let y_f = luma709(lin);
        lin = mix(lin, vec3<f32>(y_f), clamp(fringe * 0.92, 0.0, 0.92));
    }

    // 2. Linear Exposure + Luminance-Preserving White Balance + Camera Calibration 3x3 Matrix
    let sem_sample = textureSampleLevel(sem_tex, src_sampler, suv, 0, 0.0);
    let exp_mul = exp2(P.tone0.x);
    let wb = wb_gain(P.tone2.y, P.tone2.z);
    let lin_mul = wb * exp_mul;
    lin = apply_camera_calibration(max(lin * lin_mul, vec3<f32>(0.0)));

    // 2b. Depth-Driven Physical Bokeh Lens Blur (12-tap Vogel disc driven by |depth - focus_depth|)
    if (P.fx0.z > 0.005 && healed_w < 0.5) {
        let coc = abs(sem_sample.a - P.fx0.w);
        let blur_rad = smoothstep(0.08, 0.65, coc) * P.fx0.z * 0.018;
        if (blur_rad > 0.0004) {
            var b_acc = lin;
            var b_w = 1.0;
            let turn_odd = (i32(P.geom0.y + 0.5) % 2) == 1;
            let aspect_b = max(select(P.geom1.z, 1.0 / max(P.geom1.z, 0.2), turn_odd), 0.2);
            let rad_uv = vec2<f32>(blur_rad / aspect_b, blur_rad);
            let golden = 2.39996323;
            for (var bi = 1; bi <= 12; bi = bi + 1) {
                let f = sqrt(f32(bi) / 12.0);
                let ang = f32(bi) * golden;
                let off = vec2<f32>(cos(ang), sin(ang)) * rad_uv * f;
                let suv2 = clamp(suv + off, vec2<f32>(0.0), vec2<f32>(1.0));
                let d2 = textureSampleLevel(sem_tex, src_sampler, suv2, 0, 0.0).a;
                // Foreground bleed protection: crisp foreground does not bleed into far background
                let fg_ok = smoothstep(-0.08, 0.12, abs(d2 - P.fx0.w) - 0.04);
                let sample_c = apply_camera_calibration(max(textureSampleLevel(src_tex, src_sampler, suv2, 0.0).rgb * opt_gain * lin_mul, vec3<f32>(0.0)));
                // Highlight bokeh weight boosts circular specular highlights
                let bok_w = (1.0 + max(luma709(sample_c) - 0.7, 0.0) * 1.5) * max(fg_ok, 0.15);
                b_acc += sample_c * bok_w;
                b_w += bok_w;
            }
            lin = b_acc / b_w;
        }
    }

    let fine_avg_lin = apply_camera_calibration(max(0.25 * (s_r + s_l + s_d + s_u) * lin_mul, vec3<f32>(0.0)));
    let wide_avg_lin = apply_camera_calibration(max(wide_blur_lin * lin_mul, vec3<f32>(0.0)));

    // Adaptive multi-scale retouch. All masks follow the same inverse geometry as the source.
    let feature = textureSampleLevel(sem_tex,src_sampler,suv,1,0.0);
    let material = textureSampleLevel(sem_tex,src_sampler,suv,2,0.0);
    let tex_size = textureDimensions(sem_tex);
    let coord = vec2<i32>(clamp(suv * vec2<f32>(tex_size),vec2<f32>(0.0),vec2<f32>(tex_size)-1.0));
    let person = min(8u,u32(round(textureLoad(sem_tex,coord,1,0).a * 255.0)));
    let smooth_ctl = P.portrait[person][0];
    let color_ctl = P.portrait[person][1];
    let eye_ctl = P.portrait[person][2];
    let fill = P.portrait[person][3].x;
    let guard = abs(luma709(lin) - luma709(wide_avg_lin)) / sqrt(max(luma709(wide_avg_lin),0.025));
    let skin = sem_sample.b * (1.0-smoothstep(0.065,0.235,guard));
    let base_y = luma709(lin);
    let fine_y = luma709(fine_avg_lin);
    let wide_y = luma709(wide_avg_lin);
    let scale_y = sqrt(max(base_y,0.012));
    let edge_protect = 1.0 - smoothstep(0.036,0.165,abs(base_y-fine_y)/scale_y);
    let fabric = P.spatial.z * material.r;
    let pt_active = smooth_ctl.x + smooth_ctl.z + smooth_ctl.w + dot(abs(color_ctl),vec4<f32>(1.0)) + fill + eye_ctl.x + dot(abs(P.skin_shift.xyz),vec3<f32>(1.0));
    if (fabric>0.001 || (skin>0.0 && pt_active>0.0001)) {
        // Edge-aware ring samples from the coarse scale keep cheek shadows and silhouettes separate.
        let dims=vec2<f32>(textureDimensions(src_tex));
        let step_uv = max(dims.x,dims.y)*0.0075/dims;
        var sum = wide_avg_lin;
        var weights = 1.0;
        for(var n=0;n<8;n=n+1) {
            let a=f32(n)*0.78539816;
            let q=suv+step_uv*vec2<f32>(cos(a),sin(a));
            let around=textureSampleLevel(blur_tex,src_sampler,q,0.0).rgb;
            let value=apply_camera_calibration(max(around*opt_gain*lin_mul,vec3<f32>(0.0)));
            let dif=(luma709(value)-wide_y)/(0.115*scale_y+0.006);
            let local_mask=select(textureSampleLevel(sem_tex,src_sampler,q,0,0.0).b, textureSampleLevel(sem_tex,src_sampler,q,2,0.0).r, fabric>0.001);
            let wgt=local_mask/(1.0+dif*dif);
            sum+=value*wgt;
            weights+=wgt;
        }
        let coarse=sum/weights;
        let coarse_y=luma709(coarse);
        let micro=lin-fine_avg_lin;
        let mid=fine_avg_lin-wide_avg_lin;
        let shape=wide_avg_lin-coarse;
        // Selective band attenuation, keeping the original high frequency residual.
        let atten = skin*smooth_ctl.x*edge_protect*0.59;
        lin-=atten*((1.0-smooth_ctl.y)*micro+0.75*mid+0.25*shape);
        if fabric>0.001 {
            let crease = (fine_y-coarse_y)/scale_y;
            let gate = edge_protect*(1.0-smoothstep(0.10,0.32,abs(crease)));
            lin*=1.0-fabric*gate*clamp(0.74*(fine_y-coarse_y)/(base_y+0.035),-0.4,0.45);
        }
        if skin>0.0 && pt_active>0.0001 {
            // Prefer reddish, localized outliers over neutral/dark marks such as beauty spots.
            let lab=lin_to_oklab(max(lin,vec3<f32>(0.0)));
            let local=lin_to_oklab(max(coarse,vec3<f32>(0.0)));
            let median=select(local.yz,material.ba-0.5,material.g>0.02);
            let redness = max(0.0,lab.y-median.x);
            let red_spot = smoothstep(0.006,0.043,lab.y-local.y+0.15*redness);
            let contrast = abs(fine_y-coarse_y)/scale_y;
            let blemish = smooth_ctl.z * red_spot * smoothstep(0.002,0.036,contrast+redness) * edge_protect;
            lin=mix(lin,coarse+micro*smooth_ctl.y*0.65,skin*blemish*0.78);
            // Dodge and burn only on small scale deviations, never globally flatten facial relief.
            let db=clamp((coarse_y-fine_y)/(fine_y+0.05),-0.34,0.38)*smooth_ctl.w*edge_protect*0.48;
            let shadow=1.0-smoothstep(0.05,0.70,coarse_y);
            let spec=smoothstep(0.67,0.97,local.x)*(1.0-smoothstep(0.018,0.09,length(lab.yz)));
            let lift=0.72*fill*shadow+color_ctl.w*0.55+feature.b*eye_ctl.x*0.44+P.skin_shift.x;
            lin*=exp2(skin*(lift+db-0.85*spec*color_ctl.x));
            var corrected=lin_to_oklab(max(lin,vec3<f32>(0.0)));
            let uv_delta=clamp(median-lab.yz,vec2<f32>(-0.055),vec2<f32>(0.055));
            let balance=uv_delta*color_ctl.y*0.54+P.skin_shift.yz;
            corrected.y+=skin*(balance.x-color_ctl.z*min(0.065,redness*0.57+max(0.0,lab.y-0.04)*0.12));
            corrected.z+=skin*balance.y;
            lin=oklab_to_lin(corrected);
        }
    }
    if P.spatial.y>0.0 {
        let gain=P.spatial.y*edge_protect*smoothstep(0.001,0.018,abs(base_y-wide_y))*(1.0-0.72*skin);
        lin+=vec3<f32>(gain*clamp(0.8*(base_y-fine_y)+0.48*(fine_y-wide_y),-0.06,0.06));
    }
    lin=max(lin,vec3<f32>(0.0));

    // 3. Multi-Scale Local-Contrast-Preserving Highlights / Shadows / Whites / Blacks
    let y_lin = max(luma709(lin), 1e-5);
    let y_wide_lin = max(luma709(wide_avg_lin), 1e-5);
    let y_srgb_ref = lin_to_srgb(vec3<f32>(min(y_lin, 1.0))).x;
    let hi_w = smoothstep(0.42, 0.96, y_srgb_ref) + max(0.0, y_lin - 1.0) * 0.5;
    let sh_w = 1.0 - smoothstep(0.04, 0.56, y_srgb_ref);
    let wh_w = smoothstep(0.70, 1.0, y_srgb_ref);
    let bl_w = 1.0 - smoothstep(0.0, 0.28, y_srgb_ref);

    let stops_delta =
        P.tone0.z * 0.95 * clamp(hi_w, 0.0, 1.5) +
        P.tone0.w * 1.15 * sh_w +
        P.tone1.x * 0.65 * wh_w +
        P.tone1.y * 0.75 * bl_w;
    // Preserve local micro-contrast during strong shadow lift or highlight recovery (prevents flat HDR look!)
    let local_ratio = clamp(y_lin / y_wide_lin, 0.55, 1.85);
    let micro_guard = pow(local_ratio, abs(P.tone0.w) * 0.16 * sh_w + abs(P.tone0.z) * 0.12 * clamp(hi_w, 0.0, 1.0));
    lin *= exp2(stops_delta) * micro_guard;

    // 3b. Analog Film Halation (warm red-orange specular scatter) & Orton Soft Atmosphere Glow
    if (P.fx0.x > 0.005 || P.fx0.y > 0.005) {
        let blur_exp = wide_avg_lin * exp2(stops_delta);
        if (P.fx0.x > 0.005) {
            let spec = max(blur_exp - vec3<f32>(0.55), vec3<f32>(0.0));
            let spec_l = luma709(spec);
            let halation_tint = vec3<f32>(1.0, 0.24, 0.06);
            lin += halation_tint * spec_l * P.fx0.x * 0.58;
        }
        if (P.fx0.y > 0.005) {
            let glow = max(blur_exp - vec3<f32>(0.22), vec3<f32>(0.0));
            lin = mix(lin, lin + glow * 0.45, P.fx0.y * 0.55);
        }
    }

    // 3c. Depth-Driven Atmospheric Perspective Haze
    if (abs(P.fx1.x) > 0.005) {
        let far_w = smoothstep(0.28, 0.95, sem_sample.a);
        if (P.fx1.x > 0.0) {
            let air_col = vec3<f32>(0.58, 0.68, 0.82);
            lin = mix(lin, air_col, far_w * P.fx1.x * 0.42);
        } else {
            // Negative depth haze clears distant mountain/aerial mist selectively!
            lin = max(lin * (1.0 - P.fx1.x * 0.18 * far_w) + vec3<f32>(P.fx1.x * 0.03 * far_w), vec3<f32>(0.0));
        }
    }

    // 4. Filmic Highlight Roll-off -> Perceptual sRGB
    var c = lin_to_srgb(filmic_rolloff(lin));

    // Post-exposure multi-scale luminance detail from true Gaussian pyramid!
    let y_now = luma709(c);
    let y_fine = luma709(lin_to_srgb(filmic_rolloff(fine_avg_lin * exp2(stops_delta))));
    let wide_srgb = lin_to_srgb(filmic_rolloff(wide_avg_lin * exp2(stops_delta)));
    let y_wide = luma709(wide_srgb);
    let lum_detail_fine = y_now - y_fine;
    let lum_detail_mid = y_now - y_wide;

    // 5. True Spatial Dark-Channel Dehaze + Monotone Contrast + Halo-Free Multi-Scale Clarity/Texture/Sharpening
    let dehaze = P.tone2.x;
    if (abs(dehaze) > 0.001) {
        let local_dark = min(min(wide_srgb.r, wide_srgb.g), wide_srgb.b);
        let haze_est = clamp(local_dark * 0.72, 0.0, 0.58);
        if (dehaze > 0.0) {
            let t_tr = max(1.0 - dehaze * haze_est * 0.85, 0.42);
            c = clamp((c - vec3<f32>(dehaze * haze_est * 0.36)) / t_tr, vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            c = mix(c, vec3<f32>(0.78), -dehaze * 0.35 * (1.0 - y_now * 0.4));
        }
    }
    c = apply_contrast_srgb(c, P.tone0.y);
    let clarity_env = 1.0 - 0.5 * abs(2.0 * y_now - 1.0);
    let iris=feature.r*(1.0-smoothstep(0.45,0.85,y_now));
    let eye_boost = iris*eye_ctl.y*(lum_detail_fine*0.90+0.045*smoothstep(0.08,0.48,y_now));
    let lum_boost = lum_detail_fine * (P.tone1.z * 0.55 + P.tone3.y * 0.75)
                  + lum_detail_mid * (P.tone1.w * 0.62 * clarity_env)
                  + eye_boost;
    c = clamp(c + vec3<f32>(lum_boost), vec3<f32>(0.0), vec3<f32>(1.0));

    // 6. Tone Curves (Master + R/G/B Fritsch-Carlson LUT with half-texel alignment)
    let cr_u = (c * 255.0 + vec3<f32>(0.5)) / 256.0;
    c.r = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u.r, 0.125), 0.0).r;
    c.g = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u.g, 0.125), 0.0).r;
    c.b = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u.b, 0.125), 0.0).r;
    let cr_u2 = (c * 255.0 + vec3<f32>(0.5)) / 256.0;
    c.r = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u2.r, 0.375), 0.0).r;
    c.g = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u2.g, 0.625), 0.0).r;
    c.b = textureSampleLevel(curve_tex, src_sampler, vec2<f32>(cr_u2.b, 0.875), 0.0).r;

    // 7. Perceptual OKLab Global Saturation & Skin-Safe Vibrance (zero hue drift!)
    if (abs(P.tone2.w) > 0.001 || abs(P.tone3.x) > 0.001 || eye_ctl.w*feature.g+eye_ctl.z*feature.r > 0.005) {
        var lab = lin_to_oklab(srgb_to_lin(c));
        let chroma = length(lab.yz);
        let skin_guard = 1.0 - 0.42 * smoothstep(0.12, 0.65, sem_sample.b);
        let vib_w = (1.0 - clamp(chroma * 4.5, 0.0, 1.0)) * skin_guard;
        var ch_scale = max(0.0, 1.0 + P.tone2.w + P.tone3.x * 0.85 * vib_w);
        let neutral=eye_ctl.z*feature.r+eye_ctl.w*feature.g;
        let clean=neutral*smoothstep(0.46,0.78,lab.x)*(1.0-smoothstep(0.035,0.105,chroma));
        lab.z-=max(0.0,lab.z)*clean*0.73;
        lab.y*=1.0-0.42*clean;
        lab.x+=0.053*clean*(1.0-smoothstep(0.91,1.0,lab.x));
        lab.y *= ch_scale;
        lab.z *= ch_scale;
        c = lin_to_srgb(clamp(oklab_to_lin(lab), vec3<f32>(0.0), vec3<f32>(1.0)));
    }

    // 8. Hue-Preserving 8-Band HSL in OKLCH Perceptual Space (no blue->purple shift!)
    let hsl_ref = rgb_to_hsl(c);
    let centers = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 320.0);
    let left_w  = array<f32, 8>(40.0, 30.0, 30.0, 60.0, 60.0, 45.0, 50.0, 45.0);
    let right_w = array<f32, 8>(30.0, 30.0, 60.0, 60.0, 45.0, 50.0, 45.0, 40.0);
    var dh = 0.0;
    var ds = 0.0;
    var dl = 0.0;
    var bw_w_delta = 0.0;
    let bw_arr = array<f32, 8>(P.bw0.x, P.bw0.y, P.bw0.z, P.bw0.w, P.bw1.x, P.bw1.y, P.bw1.z, P.bw1.w);
    for (var i = 0; i < 8; i = i + 1) {
        let b = P.hsl[i];
        let bw_v = bw_arr[i];
        if (abs(b.x) + abs(b.y) + abs(b.z) + abs(bw_v) > 0.001) {
            let signed_d = ((hsl_ref.x - centers[i] + 540.0) % 360.0) - 180.0;
            let span = select(left_w[i], right_w[i], signed_d >= 0.0);
            let w = clamp(1.0 - abs(signed_d) / span, 0.0, 1.0);
            let sw = w * w * (3.0 - 2.0 * w);
            dh += b.x * 28.0 * sw;
            ds += b.y * sw;
            dl += b.z * 0.24 * sw;
            bw_w_delta += bw_v * 0.34 * sw;
        }
    }
    if (abs(dh) + abs(ds) + abs(dl) > 0.0005 && hsl_ref.y > 0.015) {
        var lab = lin_to_oklab(srgb_to_lin(c));
        let rad = dh * 0.0174532925;
        let cr = cos(rad);
        let sr = sin(rad);
        let na = lab.y * cr - lab.z * sr;
        let nb = lab.y * sr + lab.z * cr;
        let ch_mul = max(0.0, 1.0 + ds);
        lab.y = na * ch_mul;
        lab.z = nb * ch_mul;
        let sat_gate = clamp(length(lab.yz) * 6.0, 0.0, 1.0);
        lab.x = clamp(lab.x + dl * sat_gate * (1.0 - abs(2.0 * lab.x - 1.0) * 0.45), 0.0, 1.0);
        c = lin_to_srgb(clamp(oklab_to_lin(lab), vec3<f32>(0.0), vec3<f32>(1.0)));
    }

    // 8b. Perceptual 8-Channel Black & White Mixer
    if (P.cal1.z > 0.5) {
        let lab_bw = lin_to_oklab(srgb_to_lin(c));
        let sat_m = clamp(length(lab_bw.yz) * 5.5, 0.0, 1.0);
        let gray_l = clamp(lab_bw.x + bw_w_delta * sat_m, 0.0, 1.0);
        let gray_lin = oklab_to_lin(vec3<f32>(gray_l, 0.0, 0.0));
        c = lin_to_srgb(clamp(gray_lin, vec3<f32>(0.0), vec3<f32>(1.0)));
    }

    // 9. Perceptual OKLab Luminance-Neutral 3-Way Color Grading
    var lab_g = lin_to_oklab(srgb_to_lin(c));
    let y2 = lab_g.x;
    let gw_w = array<f32, 3>(
        (1.0 - smoothstep(0.0, 0.58, y2)) * smoothstep(0.0, 0.06, y2),
        1.0 - abs(y2 - 0.5) * 2.0,
        smoothstep(0.45, 1.0, y2) * (1.0 - smoothstep(0.95, 1.0, y2))
    );
    var graded = false;
    for (var gi = 0; gi < 3; gi = gi + 1) {
        let gw = P.grading[gi];
        if (gw.y > 0.001 || abs(gw.z) > 0.001) {
            graded = true;
            let pure_rgb = hsl_to_rgb(vec3<f32>(gw.x, 1.0, 0.5));
            let pure_lab = lin_to_oklab(srgb_to_lin(pure_rgb));
            let ww = clamp(gw_w[gi], 0.0, 1.0);
            lab_g.y += pure_lab.y * gw.y * 0.24 * ww;
            lab_g.z += pure_lab.z * gw.y * 0.24 * ww;
            lab_g.x = clamp(lab_g.x + gw.z * 0.14 * ww, 0.0, 1.0);
        }
    }
    if (graded) {
        c = lin_to_srgb(clamp(oklab_to_lin(lab_g), vec3<f32>(0.0), vec3<f32>(1.0)));
    }

    // 10. Universal Physical + GPU Brush + Semantic/Depth Masks with Boolean Intersect/Subtract Combine!
    let mcount = min(i32(P.flags.z + 0.5), 16);
    var overlay_w = 0.0;
    let ov_idx = i32(P.extra.z);
    var prev_raw_w = 1.0;
    for (var mi = 0; mi < mcount; mi = mi + 1) {
        let m = P.masks[mi];
        let raw_w = eval_mask_raw(m, mi, photo_uv, suv, c);
        let combine = i32(m.info.y + 0.5);
        var eff_raw = raw_w;
        if (mi > 0 && combine == 1) {
            eff_raw = min(raw_w, prev_raw_w);
        } else if (mi > 0 && combine == 2) {
            eff_raw = clamp(raw_w - prev_raw_w, 0.0, 1.0);
        }
        prev_raw_w = eff_raw;
        let mw = clamp(eff_raw * m.info.w, 0.0, 1.0);
        if (mi == ov_idx) {
            overlay_w = mw;
        }
        c = apply_local(c, lum_detail_mid, lum_detail_fine, m, mw);
    }

    // 11. 3D Creative .cube LUT
    if (P.flags.y > 0.001) {
        let dom_span = max(P.lut1.xyz - P.lut0.xyz, vec3<f32>(1e-5));
        let lut_u = clamp((c - P.lut0.xyz) / dom_span, vec3<f32>(0.0), vec3<f32>(1.0));
        let n = max(P.flags_ex.x, 2.0);
        let lut_coord = lut_u * ((n - 1.0) / n) + vec3<f32>(0.5 / n);
        let lut_c = textureSampleLevel(lut3d_tex, src_sampler, lut_coord, 0.0).rgb;
        c = mix(c, lut_c, P.flags.y);
    }

    // 12. Aspect-Correct Post-Crop OKLab-Lightness Vignette (no corner oversaturation!) & Shadow-Damped Grain
    if (abs(P.tone3.w) > 0.001) {
        let aspect = max(P.lut0.w, 0.1);
        var vp = (view_uv - 0.5) * 2.0;
        if (aspect > 1.0) { vp.y /= aspect; } else { vp.x *= aspect; }
        let r2 = dot(vp, vp);
        let vig_delta = P.tone3.w * 0.32 * smoothstep(0.18, 1.45, r2);
        var vlab = lin_to_oklab(srgb_to_lin(c));
        vlab.x = clamp(vlab.x * (1.0 + vig_delta), 0.0, 1.0);
        c = lin_to_srgb(clamp(oklab_to_lin(vlab), vec3<f32>(0.0), vec3<f32>(1.0)));
    }
    if (P.flags.x > 0.001) {
        let gp = floor(view_uv * 2048.0);
        let h = fract(sin(dot(gp, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
        let yg = luma709(c);
        let film_env = smoothstep(0.02, 0.15, yg) * (1.0 - smoothstep(0.85, 0.99, yg));
        c = clamp(c + vec3<f32>(h * P.flags.x * 0.14 * film_env), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    if (P.flags_ex.y > 0.5) {
        if (c.r >= 0.992 || c.g >= 0.992 || c.b >= 0.992) {
            c = vec3<f32>(0.96, 0.20, 0.20);
        } else if (c.r <= 0.004 && c.g <= 0.004 && c.b <= 0.004) {
            c = vec3<f32>(0.22, 0.48, 0.98);
        }
    }

    if (overlay_w > 0.01) {
        c = mix(c, vec3<f32>(0.95, 0.22, 0.25), overlay_w * 0.42);
    }

    return finalize_output(c, view_uv);
}
"#;

pub struct GpuPhotoResources {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub viewport_pipeline: wgpu::RenderPipeline,
    pub offscreen_pipeline_u8: wgpu::RenderPipeline,
    pub offscreen_pipeline_f16: wgpu::RenderPipeline,
    blur_bgl: wgpu::BindGroupLayout,
    blur_pipeline: wgpu::RenderPipeline,
    pub sampler: wgpu::Sampler,
    pub params_buffer: wgpu::Buffer,
    pub curve_tex: wgpu::Texture,
    pub curve_view: wgpu::TextureView,
    pub brush_tex: wgpu::Texture,
    pub brush_view: wgpu::TextureView,
    _identity_lut_tex: wgpu::Texture,
    pub identity_lut_view: wgpu::TextureView,
    pub custom_lut_hash: String,
    pub custom_lut_info: Option<LutUniformInfo>,
    pub custom_lut_tex: Option<wgpu::Texture>,
    pub custom_lut_view: Option<wgpu::TextureView>,
    pub source_id: i64,
    source_bounds: Vec<[f32; 4]>,
    pub source_size: (u32, u32),
    original_view: Option<wgpu::TextureView>,
    pub source_tex: Option<wgpu::Texture>,
    pub source_view: Option<wgpu::TextureView>,
    pub blur_tex: Option<wgpu::Texture>,
    pub blur_view: Option<wgpu::TextureView>,
    pub sem_tex: Option<wgpu::Texture>,
    pub sem_view: Option<wgpu::TextureView>,
    pub bind_group: Option<wgpu::BindGroup>,
}

impl GpuPhotoResources {
    fn check_size(&self, img: &DecodedImage, w: u32, h: u32) -> Result<()> {
        let cap = self.device.limits().max_texture_dimension_2d;
        anyhow::ensure!(
            img.width.max(img.height).max(w).max(h) <= cap,
            "原片 {}×{} 或输出 {}×{} 超过当前设备单边 {} 像素限制",
            img.width,
            img.height,
            w,
            h,
            cap
        );
        Ok(())
    }

    // Keep the shader's global coordinates and blur kernels intact. Only copy
    // completed rows in strips, so no seams and no frame-sized staging buffer.
    fn read_rows(
        &self,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
        bpp: u32,
        mut row: impl FnMut(&[u8]),
    ) -> Result<()> {
        let stride = (w * bpp).div_ceil(256) * 256;
        let cap = self.device.limits().max_buffer_size.min(32 * 1024 * 1024);
        let rows = (cap / stride as u64).max(1).min(h as u64) as u32;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bounded photo readback"),
            size: stride as u64 * rows as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for top in (0..h).step_by(rows as usize) {
            let count = rows.min(h - top);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: top, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: Some(count),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: count,
                    depth_or_array_layers: 1,
                },
            );
            self.queue.submit(Some(encoder.finish()));
            let slice = readback.slice(..count as u64 * stride as u64);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .context("读取照片时中断")?
                .context("显卡读回失败")?;
            {
                let map = slice.get_mapped_range();
                for bytes in map.chunks_exact(stride as usize) {
                    row(&bytes[..(w * bpp) as usize]);
                }
            }
            readback.unmap();
        }
        Ok(())
    }
    pub fn new(
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        viewport_format: wgpu::TextureFormat,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PortraitLab Photo Shader"),
            source: wgpu::ShaderSource::Wgsl(PHOTO_SHADER_WGSL.into()),
        });
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("PortraitLab Separable Gaussian Blur Shader"),
            source: wgpu::ShaderSource::Wgsl(BLUR_SHADER_WGSL.into()),
        });

        let blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blur_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blur_pl"),
            bind_group_layouts: &[&blur_bgl],
            push_constant_ranges: &[],
        });
        let blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blur_pipeline_f16"),
            layout: Some(&blur_pl),
            vertex: wgpu::VertexState {
                module: &blur_shader,
                entry_point: Some("vs_blur"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blur_shader,
                entry_point: Some("fs_blur"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("photo_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("photo_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make_pipeline = |format: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };

        let viewport_pipeline = make_pipeline(viewport_format, "photo_viewport_pipeline");
        let offscreen_pipeline_u8 =
            make_pipeline(wgpu::TextureFormat::Rgba8Unorm, "photo_offscreen_u8");
        let offscreen_pipeline_f16 =
            make_pipeline(wgpu::TextureFormat::Rgba16Float, "photo_offscreen_f16");

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("photo_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("photo_params_uniform"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let curve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("curve_lut_tex"),
            size: wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curve_view = curve_tex.create_view(&Default::default());

        let brush_tex = Self::create_brush_tex(&device);
        let brush_view = brush_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        let mut id_lut = Vec::with_capacity(8 * 4);
        let one = f16::from_f32(1.0).to_bits();
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    id_lut.push(f16::from_f32(r as f32).to_bits());
                    id_lut.push(f16::from_f32(g as f32).to_bits());
                    id_lut.push(f16::from_f32(b as f32).to_bits());
                    id_lut.push(one);
                }
            }
        }
        let identity_lut_tex = Self::upload_lut3d_tex(&device, &queue, 2, &id_lut);
        let identity_lut_view = identity_lut_tex.create_view(&Default::default());

        Self {
            device,
            queue,
            bind_group_layout,
            viewport_pipeline,
            offscreen_pipeline_u8,
            offscreen_pipeline_f16,
            blur_bgl,
            blur_pipeline,
            sampler,
            params_buffer,
            curve_tex,
            curve_view,
            brush_tex,
            brush_view,
            _identity_lut_tex: identity_lut_tex,
            identity_lut_view,
            custom_lut_hash: String::new(),
            custom_lut_info: None,
            custom_lut_tex: None,
            custom_lut_view: None,
            source_id: -1,
            source_bounds: Vec::new(),
            source_size: (1, 1),
            original_view: None,
            source_tex: None,
            source_view: None,
            blur_tex: None,
            blur_view: None,
            sem_tex: None,
            sem_view: None,
            bind_group: None,
        }
    }

    fn create_brush_tex(device: &wgpu::Device) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("brush_mask_array_r8"),
            size: wgpu::Extent3d {
                width: BRUSH_TEX_SIZE,
                height: BRUSH_TEX_SIZE,
                depth_or_array_layers: MAX_GPU_MASKS as u32,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
    }

    fn upload_brush_masks_to(&self, tex: &wgpu::Texture, recipe: &Recipe, (w, h): (u32, u32)) {
        let aspect = w.max(1) as f32 / h.max(1) as f32;
        let aspect = if recipe.geometry.turn % 2 == 0 {
            aspect
        } else {
            aspect.recip()
        };
        let mut active_slot = 0u32;
        for l in &recipe.layers {
            if !l.enabled {
                continue;
            }
            if active_slot >= MAX_GPU_MASKS as u32 {
                break;
            }
            if l.kind == MaskKind::Brush {
                let data = crate::image_io::aspect_mask(&l.strokes, BRUSH_TEX_SIZE, aspect);
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: active_slot,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(BRUSH_TEX_SIZE),
                        rows_per_image: Some(BRUSH_TEX_SIZE),
                    },
                    wgpu::Extent3d {
                        width: BRUSH_TEX_SIZE,
                        height: BRUSH_TEX_SIZE,
                        depth_or_array_layers: 1,
                    },
                );
            }
            active_slot += 1;
        }
    }

    /// Generate a resolution-independent wide-radius linear Gaussian blur texture (fixed 512px reference scale
    /// so 2560px preview and 60MP full-res export share 100% identical Clarity/Dehaze/Halation physical radius!).
    fn generate_gaussian_blur(
        &self,
        src_view: &wgpu::TextureView,
        src_w: u32,
        src_h: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let scale = (512.0 / src_w.max(src_h).max(1) as f32).min(1.0);
        let bw = ((src_w as f32 * scale).round() as u32).max(16);
        let bh = ((src_h as f32 * scale).round() as u32).max(16);

        let make_rt = |label: &str| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: bw,
                    height: bh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
        };

        let ping_tex = make_rt("gaussian_ping_f16");
        let pong_tex = make_rt("gaussian_pong_f16");
        let ping_view = ping_tex.create_view(&Default::default());
        let pong_view = pong_tex.create_view(&Default::default());

        let tx = 1.0 / bw as f32;
        let ty = 1.0 / bh as f32;
        // 4 separable passes: H(1.5), V(1.5), H(3.5), V(3.5) -> smooth wide isotropic Gaussian!
        let passes: [(&wgpu::TextureView, &wgpu::TextureView, [f32; 4]); 4] = [
            (src_view, &ping_view, [1.5, 0.0, tx, ty]),
            (&ping_view, &pong_view, [0.0, 1.5, tx, ty]),
            (&pong_view, &ping_view, [3.5, 0.0, tx, ty]),
            (&ping_view, &pong_view, [0.0, 3.5, tx, ty]),
        ];

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gaussian_pyramid_encoder"),
            });
        for (in_v, out_v, step) in passes {
            let ubuf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("blur_step_uniform"),
                size: std::mem::size_of::<BlurUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue
                .write_buffer(&ubuf, 0, bytemuck::bytes_of(&BlurUniform { step }));
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("blur_bg"),
                layout: &self.blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(in_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ubuf.as_entire_binding(),
                    },
                ],
            });
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("blur_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: out_v,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.blur_pipeline);
            rpass.set_bind_group(0, &bg, &[]);
            rpass.draw(0..4, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        (pong_tex, pong_view)
    }

    fn upload_lut3d_tex(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: u32,
        data16f: &[u16],
    ) -> wgpu::Texture {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("lut3d_tex_f16"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(data16f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 8),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: size,
            },
        );
        tex
    }

    pub fn set_custom_lut(&mut self, hash: &str, lut: Option<&CubeLut>) {
        if let Some(l) = lut {
            if self.custom_lut_hash == hash && self.custom_lut_tex.is_some() {
                return;
            }
            let tex = Self::upload_lut3d_tex(&self.device, &self.queue, l.size, &l.data16f);
            self.custom_lut_view = Some(tex.create_view(&Default::default()));
            self.custom_lut_tex = Some(tex);
            self.custom_lut_hash = hash.to_string();
            self.custom_lut_info = Some(LutUniformInfo {
                size: l.size,
                domain_min: l.domain_min,
                domain_max: l.domain_max,
            });
        } else {
            self.custom_lut_hash.clear();
            self.custom_lut_info = None;
            self.custom_lut_tex = None;
            self.custom_lut_view = None;
        }
        self.rebuild_bind_group();
    }

    pub fn clear_source(&mut self) {
        self.source_id = -1;
        self.source_tex = None;
        self.original_view = None;
        self.source_view = None;
        self.blur_tex = None;
        self.blur_view = None;
        self.sem_tex = None;
        self.sem_view = None;
        self.bind_group = None;
    }

    fn upload_sem_tex(&self, vm: &VisionMaps) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("semantic_depth_tex_rgba8"),
            size: wgpu::Extent3d {
                width: vm.width,
                height: vm.height,
                depth_or_array_layers: 3,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for (layer,data) in [&vm.rgba,&vm.features,&vm.tone].into_iter().enumerate(){
        if data.is_empty(){ continue; }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d{x:0, y:0, z:layer as u32},
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(vm.width * 4),
                rows_per_image: Some(vm.height),
            },
            wgpu::Extent3d {
                width: vm.width,
                height: vm.height,
                depth_or_array_layers: 1,
            },
        );
        }
        let view = tex.create_view(&Default::default());
        (tex, view)
    }

    pub fn upload_source_with_vision(
        &mut self,
        photo_id: i64,
        img: &DecodedImage,
        vmaps_opt: Option<&VisionMaps>,
        original: Option<&DecodedImage>,
    ) {
        self.original_view =
            original.map(|img| self.upload_linear(img).create_view(&Default::default()));
        let tex = self.upload_linear(img);
        self.install_source(photo_id, img, vmaps_opt, tex);
    }
    fn upload_linear(&self, img: &DecodedImage) -> wgpu::Texture {
        let tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("active_photo_tex_f16"),
            size: wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&img.rgba16f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(img.width * 8),
                rows_per_image: Some(img.height),
            },
            wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
        );
        tex
    }
    fn install_source(
        &mut self,
        photo_id: i64,
        img: &DecodedImage,
        vmaps_opt: Option<&VisionMaps>,
        tex: wgpu::Texture,
    ) {
        let view = tex.create_view(&Default::default());
        let (btex, bview) = self.generate_gaussian_blur(&view, img.width, img.height);
        let owned_vm;
        let vm = match vmaps_opt {
            Some(v) => v,
            None => {
                owned_vm = compute_vision_maps_oriented(img, None, 0, false, false);
                &owned_vm
            }
        };
        let (stex, sview) = self.upload_sem_tex(vm);
        self.source_bounds = vm.face_bounds.clone();
        self.source_view = Some(view);
        self.source_tex = Some(tex);
        self.blur_tex = Some(btex);
        self.blur_view = Some(bview);
        self.sem_tex = Some(stex);
        self.sem_view = Some(sview);
        self.source_id = photo_id;
        self.source_size = (img.width, img.height);
        self.rebuild_bind_group();
    }

    fn rebuild_bind_group(&mut self) {
        let (Some(src_view), Some(blur_view), Some(sem_view)) =
            (&self.source_view, &self.blur_view, &self.sem_view)
        else {
            self.bind_group = None;
            return;
        };
        let lut_view = self
            .custom_lut_view
            .as_ref()
            .unwrap_or(&self.identity_lut_view);
        self.bind_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("photo_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.curve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.brush_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(sem_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(
                        self.original_view.as_ref().unwrap_or(src_view),
                    ),
                },
            ],
        }));
    }

    pub fn update_uniforms(&self, recipe: &Recipe, params: &GpuParams) {
        let curve_data = build_curve_rgba(recipe);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.curve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &curve_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        self.upload_brush_masks_to(&self.brush_tex, recipe, self.source_size);
        self.queue
            .write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(params));
    }

    /// Fast zero-reupload histogram/scope/thumbnail render reusing the ALREADY UPLOADED GPU textures!
    pub fn render_histogram_active(
        &self,
        recipe: &Recipe,
        out_w: u32,
        out_h: u32,
    ) -> Result<Vec<u8>> {
        let (Some(src_view), Some(blur_view), Some(sem_view)) =
            (&self.source_view, &self.blur_view, &self.sem_view)
        else {
            anyhow::bail!("尚未上传照片纹理");
        };
        let lut_view = self
            .custom_lut_view
            .as_ref()
            .unwrap_or(&self.identity_lut_view);
        self.upload_brush_masks_to(&self.brush_tex, recipe, self.source_size);
        let params = GpuParams::from_recipe(
            &recipe.resolved_faces(&self.source_bounds),
            self.source_size.0,
            self.source_size.1,
            false,
            false,
            false,
            -1.0,
            [0.0, 0.0, 1.0, 1.0],
            None,
            self.custom_lut_info,
            false,
            false,
        );
        self.render_with_views_u8(
            src_view,
            blur_view,
            &self.brush_view,
            sem_view,
            lut_view,
            recipe,
            &params,
            out_w,
            out_h,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_with_views_u8(
        &self,
        src_view: &wgpu::TextureView,
        blur_view: &wgpu::TextureView,
        brush_view: &wgpu::TextureView,
        sem_view: &wgpu::TextureView,
        lut_view: &wgpu::TextureView,
        recipe: &Recipe,
        params: &GpuParams,
        out_w: u32,
        out_h: u32,
    ) -> Result<Vec<u8>> {
        let out_w = out_w.max(1);
        let out_h = out_h.max(1);

        let curve_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_curve"),
            size: wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curve_data = build_curve_rgba(recipe);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &curve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &curve_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        let curve_view = curve_tex.create_view(&Default::default());

        let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_params"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(params));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("offscreen_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&curve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(brush_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(sem_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
            ],
        });

        let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_target_u8"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&Default::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen_encoder_u8"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("offscreen_pass_u8"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.offscreen_pipeline_u8);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..4, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        let mut rgba = Vec::with_capacity(out_w as usize * out_h as usize * 4);
        self.read_rows(&target_tex, out_w, out_h, 4, |bytes| {
            rgba.extend_from_slice(bytes)
        })?;
        Ok(rgba)
    }

    fn filtered_size(
        img: &DecodedImage,
        recipe: &Recipe,
        out_w: u32,
        out_h: u32,
        view: [f32; 4],
    ) -> (u32, u32) {
        let (w, h) = effective_dimensions(img.width, img.height, &recipe.geometry);
        let scale = (out_w as f32 / (w as f32 * view[2]))
            .max(out_h as f32 / (h as f32 * view[3]))
            .min(1.);
        let dim = |d: u32| ((d as f32 * scale).round() as u32).clamp(1, d);
        (dim(img.width), dim(img.height))
    }

    fn upload_temp_src_ex(
        &self,
        full: &DecodedImage,
        filtered: (u32, u32),
        turn: u8,
        flip_h: bool,
        flip_v: bool,
        onnx_pack: Option<&OnnxPackStatus>,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
        VisionMaps,
    ) {
        let reduced;
        let img = if filtered != (full.width, full.height) {
            reduced = full.area_reduce(filtered.0, filtered.1);
            &reduced
        } else {
            full
        };
        let src_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_src_f16"),
            size: wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&img.rgba16f),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(img.width * 8),
                rows_per_image: Some(img.height),
            },
            wgpu::Extent3d {
                width: img.width,
                height: img.height,
                depth_or_array_layers: 1,
            },
        );
        let view = src_tex.create_view(&Default::default());
        let (btex, bview) = self.generate_gaussian_blur(&view, img.width, img.height);
        let vm = compute_vision_maps_oriented(full, onnx_pack, turn, flip_h, flip_v);
        let (stex, sview) = self.upload_sem_tex(&vm);
        (src_tex, view, btex, bview, stex, sview, vm)
    }

    /// Render any decoded image + recipe offscreen to dithered RGBA8 on DX12 GPU.
    pub fn render_offscreen(
        &self,
        img: &DecodedImage,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
    ) -> Result<Vec<u8>> {
        self.render_offscreen_with_onnx(img, recipe, lut, out_w, out_h, view_rect, None, false, None)
    }

    /// Full-control offscreen render supporting optional ONNX DirectML pack, mask overlay preview, and uncropped mode.
    pub fn render_offscreen_with_onnx(
        &self,
        img: &DecodedImage,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
        selected_layer_idx: Option<usize>,
        show_uncropped: bool,
        onnx_pack: Option<&OnnxPackStatus>,
    ) -> Result<Vec<u8>> {
        self.check_size(img, out_w, out_h)?;
        let cleaned;
        let effective_img = if !recipe.inpaint_strokes.is_empty() {
            cleaned = apply_inpaint_regions_with_onnx(img, &recipe.inpaint_strokes, onnx_pack);
            &cleaned
        } else {
            img
        };
        let maps=onnx_pack.map(|p|p.for_edit(recipe,false));
        let (_src_tex, src_view, _btex, blur_view, _stex, sem_view, _vm) = self.upload_temp_src_ex(
            effective_img,
            Self::filtered_size(effective_img, recipe, out_w, out_h, view_rect),
            recipe.geometry.turn,
            recipe.geometry.flip_h,
            recipe.geometry.flip_v,
            maps.as_ref(),
        );
        if let Some(pack) = onnx_pack {
            pack.record_delivery_maps(recipe, &_vm);
        }
        self.render_from_uploaded_u8(
            &src_view,
            &blur_view,
            &sem_view,
            effective_img.width,
            effective_img.height,
            &recipe.resolved_faces(&_vm.face_bounds),
            lut,
            out_w,
            out_h,
            view_rect,
            selected_layer_idx,
            show_uncropped,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_from_uploaded_u8(
        &self,
        src_view: &wgpu::TextureView,
        blur_view: &wgpu::TextureView,
        sem_view: &wgpu::TextureView,
        src_w: u32,
        src_h: u32,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
        selected_layer_idx: Option<usize>,
        show_uncropped: bool,
    ) -> Result<Vec<u8>> {
        let brush_tex = Self::create_brush_tex(&self.device);
        self.upload_brush_masks_to(&brush_tex, recipe, (src_w, src_h));
        let brush_view = brush_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let local_lut_tex =
            lut.map(|l| Self::upload_lut3d_tex(&self.device, &self.queue, l.size, &l.data16f));
        let local_lut_view = local_lut_tex
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let lut_view = local_lut_view.as_ref().unwrap_or(&self.identity_lut_view);
        let lut_info = lut.map(|l| LutUniformInfo {
            size: l.size,
            domain_min: l.domain_min,
            domain_max: l.domain_max,
        });
        let params = GpuParams::from_recipe(
            recipe,
            src_w,
            src_h,
            false,
            false,
            show_uncropped,
            -1.0,
            view_rect,
            selected_layer_idx,
            lut_info,
            false,
            true,
        );
        self.render_with_views_u8(
            src_view,
            blur_view,
            &brush_view,
            sem_view,
            lut_view,
            recipe,
            &params,
            out_w,
            out_h,
        )
    }

    /// Render any decoded image + recipe offscreen at 16-bit sRGB precision (for 16-bit PNG & TIFF export).
    pub fn render_offscreen_u16(
        &self,
        img: &DecodedImage,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
    ) -> Result<Vec<u16>> {
        self.render_offscreen_u16_with_onnx(img, recipe, lut, out_w, out_h, view_rect, None)
    }

    pub fn render_offscreen_u16_with_onnx(
        &self,
        img: &DecodedImage,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
        onnx_pack: Option<&OnnxPackStatus>,
    ) -> Result<Vec<u16>> {
        let out_w = out_w.max(1);
        let out_h = out_h.max(1);
        self.check_size(img, out_w, out_h)?;
        let cleaned;
        let effective_img = if !recipe.inpaint_strokes.is_empty() {
            cleaned = apply_inpaint_regions_with_onnx(img, &recipe.inpaint_strokes, onnx_pack);
            &cleaned
        } else {
            img
        };
        let maps=onnx_pack.map(|p|p.for_edit(recipe,false));
        let (_src_tex, src_view, _btex, blur_view, _stex, sem_view, _vm) = self.upload_temp_src_ex(
            effective_img,
            Self::filtered_size(effective_img, recipe, out_w, out_h, view_rect),
            recipe.geometry.turn,
            recipe.geometry.flip_h,
            recipe.geometry.flip_v,
            maps.as_ref(),
        );
        if let Some(pack) = onnx_pack {
            pack.record_delivery_maps(recipe, &_vm);
        }
        let brush_tex = Self::create_brush_tex(&self.device);
        self.upload_brush_masks_to(&brush_tex, recipe, (img.width, img.height));
        let brush_view = brush_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let local_lut_tex =
            lut.map(|l| Self::upload_lut3d_tex(&self.device, &self.queue, l.size, &l.data16f));
        let local_lut_view = local_lut_tex
            .as_ref()
            .map(|t| t.create_view(&Default::default()));
        let lut_view = local_lut_view.as_ref().unwrap_or(&self.identity_lut_view);
        let lut_info = lut.map(|l| LutUniformInfo {
            size: l.size,
            domain_min: l.domain_min,
            domain_max: l.domain_max,
        });

        let curve_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_curve_16"),
            size: wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let curve_data = build_curve_rgba(recipe);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &curve_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &curve_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256 * 4),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 256,
                height: 4,
                depth_or_array_layers: 1,
            },
        );
        let curve_view = curve_tex.create_view(&Default::default());

        let params = GpuParams::from_recipe(
            &recipe.resolved_faces(&_vm.face_bounds),
            img.width,
            img.height,
            false,
            false,
            false,
            -1.0,
            view_rect,
            None,
            lut_info,
            false,
            false,
        );
        let pbuf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen_params_16"),
            size: std::mem::size_of::<GpuParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&pbuf, 0, bytemuck::bytes_of(&params));

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("offscreen_bg_16"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&curve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&blur_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&brush_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&sem_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
            ],
        });

        let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_target_f16"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&Default::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("offscreen_encoder_f16"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("offscreen_pass_f16"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.offscreen_pipeline_f16);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..4, 0..1);
        }
        self.queue.submit(Some(encoder.finish()));
        let mut out_u16 = Vec::with_capacity(out_w as usize * out_h as usize * 4);
        self.read_rows(&target_tex, out_w, out_h, 8, |bytes| {
            for &bits in bytemuck::cast_slice::<u8, u16>(bytes) {
                out_u16.push((f16::from_bits(bits).to_f32().clamp(0., 1.) * 65535. + 0.5) as u16);
            }
        })?;
        Ok(out_u16)
    }

    /// Bake any PortraitLab color grade into a standard `.cube` 3D LUT file (`size^3` lattice rendered on DX12 GPU).
    pub fn bake_recipe_to_cube_lut(
        &self,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        size: u32,
        title: &str,
        dest: &Path,
    ) -> Result<()> {
        let n = size.clamp(9, 65);
        // Strip spatial/geometry/detail controls so the baked LUT is a pure 3D color transform
        let mut pure = recipe.clone();
        pure.geometry = Default::default();
        pure.optics = Default::default();
        pure.detail = Default::default();
        pure.effects = Default::default();
        pure.layers.clear();
        pure.spots.clear();
        pure.inpaint_strokes.clear();
        pure.tone.texture = 0.0;
        pure.tone.clarity = 0.0;
        pure.tone.dehaze = 0.0;

        // Pack (N*N) x N identity sRGB lattice -> linear RGBA16F
        let w = n * n;
        let h = n;
        let mut rgba16f = Vec::with_capacity((w * h * 4) as usize);
        let one = f16::from_f32(1.0).to_bits();
        let denom = (n - 1) as f32;
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let sr = r as f32 / denom;
                    let sg = g as f32 / denom;
                    let sb = b as f32 / denom;
                    rgba16f.push(f16::from_f32(crate::image_io::srgb_to_linear(sr)).to_bits());
                    rgba16f.push(f16::from_f32(crate::image_io::srgb_to_linear(sg)).to_bits());
                    rgba16f.push(f16::from_f32(crate::image_io::srgb_to_linear(sb)).to_bits());
                    rgba16f.push(one);
                }
            }
        }
        let lattice = DecodedImage {
            width: w,
            height: h,
            orig_width: w,
            orig_height: h,
            rgba16f,
        };
        let out_u16 = self.render_offscreen_u16(&lattice, &pure, lut, w, h, [0.0, 0.0, 1.0, 1.0])?;
        let mut entries = Vec::with_capacity((n * n * n) as usize);
        for px in out_u16.chunks_exact(4) {
            entries.push([
                px[0] as f32 / 65535.0,
                px[1] as f32 / 65535.0,
                px[2] as f32 / 65535.0,
            ]);
        }
        write_cube_lut_file(dest, title, n, &entries)
    }
}

struct CachedOffscreenSrc {
    key: (
        i64,
        u32,
        u32,
        u8,
        bool,
        bool,
        Vec<crate::recipe::BrushStroke>,
        Option<crate::stack::Plan>,
        u8,
        (u32, u32),
    ),
    _src_tex: wgpu::Texture,
    src_view: wgpu::TextureView,
    _blur_tex: wgpu::Texture,
    blur_view: wgpu::TextureView,
    _sem_tex: wgpu::Texture,
    sem_view: wgpu::TextureView,
    vmaps: VisionMaps,
}

pub struct HeadlessGpu {
    pub res: GpuPhotoResources,
    cached: Option<CachedOffscreenSrc>,
}

impl HeadlessGpu {
    pub fn from_shared(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        Self {
            res: GpuPhotoResources::new(device, queue, wgpu::TextureFormat::Rgba8Unorm),
            cached: None,
        }
    }

    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .or_else(|| {
            let fallback = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends: wgpu::Backends::PRIMARY,
                ..Default::default()
            });
            pollster::block_on(fallback.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            }))
        })
        .ok_or_else(|| anyhow::anyhow!("无法处理照片，请检查显卡驱动是否已正确安装"))?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&photo_device(&adapter), None))
                .context("无法开始处理照片，请更新显卡驱动后重试")?;
        Ok(Self {
            res: GpuPhotoResources::new(
                Arc::new(device),
                Arc::new(queue),
                wgpu::TextureFormat::Rgba8Unorm,
            ),
            cached: None,
        })
    }

    /// Cached offscreen render reusing uploaded source texture, Gaussian blur pyramid & VisionMaps
    /// across repeated AI turns (4x faster on `propose_three_looks`, 100% WYSIWYG with ONNX!).
    #[allow(clippy::too_many_arguments)]
    pub fn render_cached(
        &mut self,
        photo_id: i64,
        img: &DecodedImage,
        recipe: &Recipe,
        lut: Option<&CubeLut>,
        out_w: u32,
        out_h: u32,
        view_rect: [f32; 4],
        selected_layer_idx: Option<usize>,
        show_uncropped: bool,
        onnx_pack: Option<&OnnxPackStatus>,
    ) -> Result<(Vec<u8>, VisionMaps)> {
        self.res.check_size(img, out_w, out_h)?;
        let maps = onnx_pack.map(|p| p.for_edit(recipe, true));
        let filtered = GpuPhotoResources::filtered_size(img, recipe, out_w, out_h, view_rect);
        let key = (
            photo_id,
            img.width,
            img.height,
            recipe.geometry.turn % 4,
            recipe.geometry.flip_h,
            recipe.geometry.flip_v,
            recipe.inpaint_strokes.clone(),
            recipe.stack.clone(),
            maps.as_ref().map_or(0,OnnxPackStatus::map_bits),
            filtered,
        );
        let hit = self.cached.as_ref().is_some_and(|c| c.key == key);
        if !hit {
            let cleaned;
            let effective_img = if !recipe.inpaint_strokes.is_empty() {
                cleaned = apply_inpaint_regions_with_onnx(img, &recipe.inpaint_strokes, onnx_pack);
                &cleaned
            } else {
                img
            };
            let (st, sv, bt, bv, semt, semv, vm) = self.res.upload_temp_src_ex(
                effective_img,
                filtered,
                recipe.geometry.turn,
                recipe.geometry.flip_h,
                recipe.geometry.flip_v,
                maps.as_ref(),
            );
            self.cached = Some(CachedOffscreenSrc {
                key,
                _src_tex: st,
                src_view: sv,
                _blur_tex: bt,
                blur_view: bv,
                _sem_tex: semt,
                sem_view: semv,
                vmaps: vm,
            });
        }
        let c = self.cached.as_ref().unwrap();
        let rgba = self.res.render_from_uploaded_u8(
            &c.src_view,
            &c.blur_view,
            &c.sem_view,
            img.width,
            img.height,
            &recipe.resolved_faces(&c.vmaps.face_bounds),
            lut,
            out_w,
            out_h,
            view_rect,
            selected_layer_idx,
            show_uncropped,
        )?;
        Ok((rgba, c.vmaps.clone()))
    }
}

pub struct ViewportPaintCallback {
    pub photo_id: i64,
    pub recipe: Recipe,
    pub params: GpuParams,
}

impl egui_wgpu::CallbackTrait for ViewportPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        _queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources
            .get::<GpuPhotoResources>()
            .filter(|g| g.source_id == self.photo_id)
        {
            gpu.update_uniforms(&self.recipe, &self.params);
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(gpu) = resources
            .get::<GpuPhotoResources>()
            .filter(|g| g.source_id == self.photo_id)
        {
            if let Some(bg) = &gpu.bind_group {
                render_pass.set_pipeline(&gpu.viewport_pipeline);
                render_pass.set_bind_group(0, bg, &[]);
                render_pass.draw(0..4, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{BrushStroke, MaskLayer, SpotHeal};

    #[test]
    fn dx12_gpu_renders_exposure_negative_contrast_and_mask_zoom_invariance() {
        let gpu = HeadlessGpu::new().expect("DX12 GPU adapter must be available");
        let img = DecodedImage::from_srgb_rgba8(32, 32, &vec![100u8, 100, 100, 255].repeat(32 * 32));
        let r0 = Recipe::default();
        let out0 = gpu
            .res
            .render_offscreen(&img, &r0, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        let mut r1 = Recipe::default();
        r1.tone.exposure = 1.0;
        let out1 = gpu
            .res
            .render_offscreen(&img, &r1, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        assert!(out1[0] > out0[0] + 30);

        // Negative contrast -100 stays monotone
        let mut grad = Vec::with_capacity(32 * 32 * 4);
        for _ in 0..32 {
            for x in 0..32 {
                let v = ((x as f32 / 31.0) * 255.0).round() as u8;
                grad.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let gimg = DecodedImage::from_srgb_rgba8(32, 32, &grad);
        let mut r_neg = Recipe::default();
        r_neg.tone.contrast = -100.0;
        let out_neg = gpu
            .res
            .render_offscreen(&gimg, &r_neg, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        for x in 1..32 {
            assert!(out_neg[(16 * 32 + x) * 4] + 2 >= out_neg[(16 * 32 + x - 1) * 4]);
        }

        // Brush mask renders selectively where painted!
        let mut r_brush = Recipe::default();
        let mut bm = MaskLayer::default();
        bm.kind = MaskKind::Brush;
        bm.strokes.push(BrushStroke {
            filled: false,
            points: vec![[0.5, 0.5]],
            radius: 0.2,
            erase: false,
        });
        bm.adjust.exposure = 2.0;
        r_brush.layers.push(bm);
        let out_b = gpu
            .res
            .render_offscreen(&img, &r_brush, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        assert!(
            out_b[(16 * 32 + 16) * 4] > out_b[0] + 40,
            "GPU brush mask must brighten center where painted ({} vs {})",
            out_b[(16 * 32 + 16) * 4],
            out_b[0]
        );

        // Spot healing removes a dark dust speck using neighboring clean pixels!
        let mut dusty = vec![180u8, 180, 180, 255].repeat(32 * 32);
        for y in 14..18 {
            for x in 14..18 {
                let idx = (y * 32 + x) * 4;
                dusty[idx] = 10;
                dusty[idx + 1] = 10;
                dusty[idx + 2] = 10;
            }
        }
        let dimg = DecodedImage::from_srgb_rgba8(32, 32, &dusty);
        let mut r_heal = Recipe::default();
        r_heal.spots.push(SpotHeal {
            dst: [0.5, 0.5],
            src: [0.2, 0.2],
            radius: 0.14,
            feather: 30.0,
            clone_mode: true,
            opacity: 100.0,
        });
        let out_h = gpu
            .res
            .render_offscreen(&dimg, &r_heal, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        assert!(
            out_h[(16 * 32 + 16) * 4] > 140,
            "Spot heal/clone must remove dust speck (got {})",
            out_h[(16 * 32 + 16) * 4]
        );

        // Regression test: local gradient mask boundary on bright sky (248,248,248) must have ZERO step seam at w->0!
        let bright_sky = DecodedImage::from_srgb_rgba8(32, 32, &vec![248u8, 248, 248, 255].repeat(32 * 32));
        let mut r_grad = Recipe::default();
        let mut gm = MaskLayer::default();
        gm.kind = MaskKind::Gradient;
        gm.start = [0.5, 0.0];
        gm.end = [0.5, 0.5];
        gm.feather = 60.0;
        gm.adjust.exposure = -0.25;
        r_grad.layers.push(gm);
        let out_g = gpu
            .res
            .render_offscreen(&bright_sky, &r_grad, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        let mut max_row_jump = 0i32;
        for y in 1..32 {
            let a = out_g[(y * 32 + 16) * 4] as i32;
            let b = out_g[((y - 1) * 32 + 16) * 4] as i32;
            max_row_jump = max_row_jump.max((a - b).abs());
        }
        assert!(
            max_row_jump <= 6,
            "Gradient mask on bright sky must be C1-smooth with zero step seam (max_row_jump={max_row_jump})"
        );

        // 8-channel B&W mixer turns a saturated red/blue image into neutral grayscale
        let mut color_px = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32 {
            for _x in 0..32 {
                if y < 16 {
                    color_px.extend_from_slice(&[70, 145, 240, 255]); // blue sky top
                } else {
                    color_px.extend_from_slice(&[210, 80, 60, 255]); // warm ground bottom
                }
            }
        }
        let cimg = DecodedImage::from_srgb_rgba8(32, 32, &color_px);
        let mut r_bw = Recipe::default();
        r_bw.color.bw.enabled = true;
        r_bw.color.bw.blue = -60.0;
        r_bw.color.bw.red = 40.0;
        let out_bw = gpu
            .res
            .render_offscreen(&cimg, &r_bw, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        let top_idx = (4 * 32 + 16) * 4;
        let bot_idx = (24 * 32 + 16) * 4;
        assert!((out_bw[top_idx] as i32 - out_bw[top_idx + 1] as i32).abs() <= 2);
        assert!((out_bw[top_idx] as i32 - out_bw[top_idx + 2] as i32).abs() <= 2);
        assert!(out_bw[bot_idx] > out_bw[top_idx] + 20, "B&W mixer red+40/blue-60 must separate warm ground over blue sky");

        // Semantic Sky mask + Camera Calibration + Halation + Depth Bokeh all execute cleanly on DX12
        let mut r_sem = Recipe::default();
        r_sem.color.calibration.blue_hue = -25.0;
        r_sem.effects.halation = 40.0;
        r_sem.effects.lens_blur = 30.0;
        let mut sm = MaskLayer::default();
        sm.kind = MaskKind::Semantic;
        sm.semantic = crate::recipe::SemanticTarget::Sky;
        sm.adjust.exposure = -1.2;
        r_sem.layers.push(sm);
        let out_sem = gpu
            .res
            .render_offscreen(&cimg, &r_sem, None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        let out_base = gpu
            .res
            .render_offscreen(&cimg, &Recipe::default(), None, 32, 32, [0.0, 0.0, 1.0, 1.0])
            .unwrap();
        assert!(out_sem[top_idx + 2] < out_base[top_idx + 2], "Semantic Sky mask must darken blue sky region");

        // Bake recipe to .cube 3D LUT and roundtrip parse
        let lut_path = std::env::temp_dir().join(format!("pl-baked-{}.cube", uuid::Uuid::new_v4()));
        let mut r_lut = Recipe::default();
        r_lut.tone.contrast = 25.0;
        r_lut.color.calibration.red_hue = 15.0;
        gpu.res
            .bake_recipe_to_cube_lut(&r_lut, None, 9, "Test Bake", &lut_path)
            .unwrap();
        let parsed = crate::image_io::parse_cube_lut(&lut_path).unwrap();
        assert_eq!(parsed.size, 9);
        assert_eq!(parsed.data16f.len(), 9 * 9 * 9 * 4);
        let _ = std::fs::remove_file(&lut_path);
    }

    #[test]
    fn effective_dimensions_applies_turn_before_crop() {
        let mut g = Geometry::default();
        g.turn = 1;
        g.crop = Some([0.0, 0.0, 0.5, 1.0]);
        assert_eq!(effective_dimensions(6000, 4000, &g), (2000, 6000));
    }

    #[test]
    fn filmic_white_headroom_luma_mask_boundary_and_render_cached_work() {
        let mut gpu = HeadlessGpu::new().expect("Headless DX12 GPU init");
        // 1. Crisp SDR white (255,255,255) must not be crushed below 248 by filmic rolloff
        let white_img = DecodedImage::from_srgb_rgba8(16, 16, &vec![255u8, 255, 255, 255].repeat(16 * 16));
        let (out_w, _) = gpu
            .render_cached(9001, &white_img, &Recipe::default(), None, 16, 16, [0.0, 0.0, 1.0, 1.0], None, false, None)
            .unwrap();
        assert!(out_w[0] >= 248, "default recipe must preserve crisp SDR white, got {}", out_w[0]);

        // 2. +0.8 EV on near-white (240) must trigger real highlight clipping (> 0%) so clippedHighPct isn't masked!
        let mut r_over = Recipe::default();
        r_over.tone.exposure = 0.8;
        let bright_img = DecodedImage::from_srgb_rgba8(16, 16, &vec![240u8, 240, 240, 255].repeat(16 * 16));
        let (out_over, _) = gpu
            .render_cached(9002, &bright_img, &r_over, None, 16, 16, [0.0, 0.0, 1.0, 1.0], None, false, None)
            .unwrap();
        let hst = crate::image_io::compute_histogram(&out_over);
        assert!(
            hst.clipped_high_pct > 50.0,
            "+0.8 EV on sRGB 240 must register highlight clipping, got {:.1}%",
            hst.clipped_high_pct
        );

        // 3. Luminance mask with lum_max=1.0 must reach full weight on pure white (not attenuated!)
        let mut r_luma = Recipe::default();
        let mut lm = MaskLayer::default();
        lm.kind = MaskKind::Luminance;
        lm.lum_min = 0.6;
        lm.lum_max = 1.0;
        lm.feather = 50.0;
        lm.adjust.exposure = -1.5;
        r_luma.layers.push(lm);
        let (out_lm, _) = gpu
            .render_cached(9001, &white_img, &r_luma, None, 16, 16, [0.0, 0.0, 1.0, 1.0], None, false, None)
            .unwrap();
        assert!(
            out_lm[0] < 190,
            "Luminance mask with lum_max=1.0 must fully darken pure white, got {}",
            out_lm[0]
        );
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;
    const FULL: [f32; 4] = [0., 0., 1., 1.];

    #[test]
    fn fourfold_reduction_averages_in_linear_light_at_any_phase() -> Result<()> {
        let mut gpu = HeadlessGpu::new()?;
        let recipe = Recipe::default();
        for phase in 0..3 {
            let data: Vec<_> = (0..6400 * 320).flat_map(|x| {
                let c = if matches!((x + phase) % 4, 1 | 2) {255u8} else {0};
                [c,c,c,255]
            }).collect();
            let source = DecodedImage::from_srgb_rgba8(6400,320,&data);
            let out = gpu.res.render_offscreen(&source, &recipe, None, 1600,80,FULL)?;
            let deep = gpu.res.render_offscreen_u16(&source, &recipe, None, 1600,80,FULL)?;
            let cached = gpu.render_cached(phase, &source, &recipe, None, 1600,80,FULL,None,false,None)?.0;
            let mean = |rgba: &[u8]| rgba.chunks_exact(4).map(|p| p[0] as f64).sum::<f64>() / (1600.*80.);
            let mean16 = deep.chunks_exact(4).map(|p| p[0] as f64).sum::<f64>() / (1600.*80.*257.);
            let values = [mean(&out), mean16, mean(&cached)];
            println!("phase {phase}, 8-bit, 16-bit and cached red channel means: {values:?}");
            for v in values {
                assert!((v - 187.52).abs() < 1., "phase={phase}, mean={v}");
            }
        }
        Ok(())
    }

    #[test]
    fn absent_model_is_reported_separately_for_both_output_depths() -> Result<()> {
        let gpu = HeadlessGpu::new()?;
        let mut r = Recipe::default();
        r.effects.depth_haze = 45.;
        let src = DecodedImage::from_srgb_rgba8(48, 32, &[60, 140, 255, 255].repeat(48 * 32));
        let pack = OnnxPackStatus::default();
        let a = pack.for_delivery();
        let b = pack.for_delivery();
        gpu.res
            .render_offscreen_with_onnx(&src, &r, None, 48, 32, FULL, None, false, Some(&a))?;
        gpu.res
            .render_offscreen_u16_with_onnx(&src, &r, None, 48, 32, FULL, Some(&b))?;
        for result in [a, b] {
            assert!(result.delivery_warning().unwrap().contains("深度"));
            assert!(result.delivery_warning().is_none());
        }
        Ok(())
    }
}
