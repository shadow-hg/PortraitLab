use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Tone {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub curve_master: Vec<[f32; 2]>,
    pub curve_r: Vec<[f32; 2]>,
    pub curve_g: Vec<[f32; 2]>,
    pub curve_b: Vec<[f32; 2]>,
}

impl Default for Tone {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            curve_master: default_curve(),
            curve_r: default_curve(),
            curve_g: default_curve(),
            curve_b: default_curve(),
        }
    }
}

pub fn default_curve() -> Vec<[f32; 2]> {
    vec![
        [0.0, 0.0],
        [64.0, 64.0],
        [128.0, 128.0],
        [192.0, 192.0],
        [255.0, 255.0],
    ]
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct WhiteBalance {
    pub temp: f32,
    pub tint: f32,
}

impl Default for WhiteBalance {
    fn default() -> Self {
        Self {
            temp: 5500.0,
            tint: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HslBand {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct HslAll {
    pub red: HslBand,
    pub orange: HslBand,
    pub yellow: HslBand,
    pub green: HslBand,
    pub aqua: HslBand,
    pub blue: HslBand,
    pub purple: HslBand,
    pub magenta: HslBand,
}

impl HslAll {
    pub fn as_array(&self) -> [HslBand; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }
    pub fn band_mut(&mut self, name: &str) -> Option<&mut HslBand> {
        match name {
            "red" => Some(&mut self.red),
            "orange" => Some(&mut self.orange),
            "yellow" => Some(&mut self.yellow),
            "green" => Some(&mut self.green),
            "aqua" => Some(&mut self.aqua),
            "blue" => Some(&mut self.blue),
            "purple" => Some(&mut self.purple),
            "magenta" => Some(&mut self.magenta),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GradeWheel {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ColorGrading {
    pub shadows: GradeWheel,
    pub midtones: GradeWheel,
    pub highlights: GradeWheel,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CameraCalibration {
    pub red_hue: f32,
    pub red_sat: f32,
    pub green_hue: f32,
    pub green_sat: f32,
    pub blue_hue: f32,
    pub blue_sat: f32,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct BlackAndWhite {
    pub enabled: bool,
    pub red: f32,
    pub orange: f32,
    pub yellow: f32,
    pub green: f32,
    pub aqua: f32,
    pub blue: f32,
    pub purple: f32,
    pub magenta: f32,
}

impl BlackAndWhite {
    pub fn as_array(&self) -> [f32; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Color {
    pub saturation: f32,
    pub vibrance: f32,
    pub hsl: HslAll,
    pub grading: ColorGrading,
    pub calibration: CameraCalibration,
    pub bw: BlackAndWhite,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Detail {
    pub sharpening: f32,
    /// Luminance edge-preserving noise reduction (0..100).
    pub noise_reduction: f32,
    /// Dedicated chrominance noise reduction (0..100) for high-ISO color blotches.
    pub chroma_nr: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Optics {
    /// Auto-match Lensfun built-in optical profile from camera/focal EXIF.
    pub auto_profile: bool,
    /// Barrel/pincushion lens distortion (-100..100).
    pub distortion: f32,
    /// Pre-crop optical vignette correction (-100..100).
    pub lens_vignette: f32,
    /// Purple/green edge defringe strength (0..100).
    pub defringe: f32,
    /// Lateral Red/Cyan chromatic aberration radial shift (-100..100).
    pub ca_red: f32,
    /// Lateral Blue/Yellow chromatic aberration radial shift (-100..100).
    pub ca_blue: f32,
}

/// Face 0 is the shared style. Numbered overrides are private to the photo.
pub const FACE_LIMIT: usize = 8;
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Portrait {
    pub skin_smooth: f32,
    pub pore_keep: f32,
    pub blemish: f32,
    pub dodge_burn: f32,
    pub shine: f32,
    pub skin_even: f32,
    pub redness: f32,
    pub skin_light: f32,
    pub under_eye: f32,
    pub eye_enhance: f32,
    pub sclera: f32,
    pub teeth_whiten: f32,
    pub fill_light: f32,
}

impl Default for Portrait {
    fn default() -> Self {
        Self {
            skin_smooth: 0.0,
            pore_keep: 80.0,
            blemish: 0.0,
            dodge_burn: 0.0,
            shine: 0.0,
            skin_even: 0.0,
            redness: 0.0,
            skin_light: 0.0,
            under_eye: 0.0,
            eye_enhance: 0.0,
            sclera: 0.0,
            teeth_whiten: 0.0,
            fill_light: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Effects {
    pub vignette: f32,
    pub grain: f32,
    /// Analog film halation glow (0..100).
    pub halation: f32,
    /// Luminous Orton soft-focus atmosphere glow (0..100).
    pub orton_glow: f32,
    /// Depth-driven physical bokeh lens blur (0..100).
    pub lens_blur: f32,
    /// Focus plane depth in [0..1] for depth lens blur (0=near, 1=far).
    pub focus_depth: f32,
    /// Atmospheric depth haze (-100..100).
    pub depth_haze: f32,
    #[serde(flatten)]
    pub portrait: Portrait,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub faces: std::collections::BTreeMap<u8, Portrait>,
    /// Normalized source bounds, independent of crop and preview orientation.
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub anchors: std::collections::BTreeMap<u8, [f32; 4]>,
    /// EV and OKLab chroma offsets, estimated from selected reference photos.
    pub skin_shift: [f32; 3],
    pub smart_denoise: f32,
    pub micro_detail: f32,
    pub fabric: f32,
}

impl Default for Effects {
    fn default() -> Self {
        Self {
            vignette: 0.0,
            grain: 0.0,
            halation: 0.0,
            orton_glow: 0.0,
            lens_blur: 0.0,
            focus_depth: 0.25,
            depth_haze: 0.0,
            portrait: Portrait::default(),
            faces: Default::default(),
            anchors: Default::default(),
            skin_shift: [0.0; 3],
            smart_denoise: 0.0,
            micro_detail: 0.0,
            fabric: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Geometry {
    pub rotate: f32,
    pub turn: u8,
    pub flip_h: bool,
    pub flip_v: bool,
    pub vertical: f32,
    pub horizontal: f32,
    pub crop: Option<[f32; 4]>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LookLut {
    pub enabled: bool,
    pub hash: String,
    pub name: String,
    pub strength: f32,
}

impl Default for LookLut {
    fn default() -> Self {
        Self {
            enabled: false,
            hash: String::new(),
            name: String::new(),
            strength: 70.0,
        }
    }
}

/// Non-destructive GPU spot healing / clone stamp (frequency-separated illumination matching in Heal mode).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SpotHeal {
    pub dst: [f32; 2],
    pub src: [f32; 2],
    /// Normalized radius relative to shortest edge (0.004..0.25).
    pub radius: f32,
    /// Edge feather (0..100).
    pub feather: f32,
    /// False = illumination-matched Heal; True = direct Clone.
    pub clone_mode: bool,
    /// Opacity (0..100).
    pub opacity: f32,
}

impl Default for SpotHeal {
    fn default() -> Self {
        Self {
            dst: [0.5, 0.5],
            src: [0.55, 0.5],
            radius: 0.025,
            feather: 45.0,
            clone_mode: false,
            opacity: 100.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SemanticTarget {
    #[default]
    Sky,
    Subject,
    Skin,
    Background,
    DepthNear,
    DepthFar,
}

impl SemanticTarget {
    pub fn label(self) -> &'static str {
        match self {
            SemanticTarget::Sky => "智能天空",
            SemanticTarget::Subject => "智能主体",
            SemanticTarget::Skin => "智能皮肤",
            SemanticTarget::Background => "智能背景",
            SemanticTarget::DepthNear => "前景深度",
            SemanticTarget::DepthFar => "远景深度",
        }
    }
    pub fn code(self) -> f32 {
        match self {
            SemanticTarget::Sky => 0.0,
            SemanticTarget::Subject => 1.0,
            SemanticTarget::Skin => 2.0,
            SemanticTarget::Background => 3.0,
            SemanticTarget::DepthNear => 4.0,
            SemanticTarget::DepthFar => 5.0,
        }
    }
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s {
            "sky" => Some(SemanticTarget::Sky),
            "subject" | "person" | "portrait" => Some(SemanticTarget::Subject),
            "skin" | "face" => Some(SemanticTarget::Skin),
            "background" | "bg" => Some(SemanticTarget::Background),
            "depth_near" | "foreground" => Some(SemanticTarget::DepthNear),
            "depth_far" | "far" => Some(SemanticTarget::DepthFar),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MaskKind {
    Gradient,
    Radial,
    Luminance,
    ColorRange,
    Brush,
    Semantic,
}

impl MaskKind {
    pub fn label(self) -> &'static str {
        match self {
            MaskKind::Gradient => "线性渐变",
            MaskKind::Radial => "径向渐变",
            MaskKind::Luminance => "亮度范围",
            MaskKind::ColorRange => "颜色范围",
            MaskKind::Brush => "画笔",
            MaskKind::Semantic => "语义深度",
        }
    }
    pub fn from_str_loose(s: &str) -> Option<Self> {
        match s {
            "gradient" => Some(MaskKind::Gradient),
            "radial" => Some(MaskKind::Radial),
            "luminance" => Some(MaskKind::Luminance),
            "color_range" => Some(MaskKind::ColorRange),
            "brush" => Some(MaskKind::Brush),
            "semantic" | "sky" | "subject" | "skin" | "background" | "depth_near" | "depth_far" => {
                Some(MaskKind::Semantic)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MaskCombine {
    #[default]
    Normal,
    /// Intersect this mask with the previous enabled mask (e.g., Top Gradient ∩ Blue ColorRange).
    IntersectPrev,
    /// Subtract the previous enabled mask from this mask (or refine via brush subtraction).
    SubtractPrev,
}

impl MaskCombine {
    pub fn label(self) -> &'static str {
        match self {
            MaskCombine::Normal => "独立",
            MaskCombine::IntersectPrev => "与上层相交",
            MaskCombine::SubtractPrev => "减去上层",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BrushStroke {
    /// Closed object outlines are filled; legacy and manual strokes remain brush paths.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub filled: bool,
    pub points: Vec<[f32; 2]>,
    pub radius: f32,
    pub erase: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct LocalAdjust {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub warmth: f32,
    pub tint: f32,
    pub saturation: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub sharpening: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct MaskLayer {
    pub id: String,
    pub name: String,
    pub kind: MaskKind,
    pub combine: MaskCombine,
    pub enabled: bool,
    pub invert: bool,
    pub opacity: f32,
    pub feather: f32,
    pub start: [f32; 2],
    pub end: [f32; 2],
    pub center: [f32; 2],
    pub radius: [f32; 2],
    pub lum_min: f32,
    pub lum_max: f32,
    pub hue: f32,
    pub hue_range: f32,
    pub sat_min: f32,
    pub semantic: SemanticTarget,
    pub strokes: Vec<BrushStroke>,
    pub adjust: LocalAdjust,
}

impl Default for MaskLayer {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: "蒙版".into(),
            kind: MaskKind::Gradient,
            combine: MaskCombine::Normal,
            enabled: true,
            invert: false,
            opacity: 100.0,
            feather: 35.0,
            start: [0.5, 0.0],
            end: [0.5, 0.48],
            center: [0.5, 0.5],
            radius: [0.35, 0.35],
            lum_min: 0.65,
            lum_max: 1.0,
            hue: 25.0,
            hue_range: 30.0,
            sat_min: 0.12,
            semantic: SemanticTarget::Sky,
            strokes: Vec::new(),
            adjust: LocalAdjust::default(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Recipe {
    #[serde(skip_serializing_if="Option::is_none")]
    pub stack: Option<crate::stack::Plan>,
    pub tone: Tone,
    pub wb: WhiteBalance,
    pub color: Color,
    pub detail: Detail,
    pub optics: Optics,
    pub effects: Effects,
    pub geometry: Geometry,
    pub look: Option<LookLut>,
    pub spots: Vec<SpotHeal>,
    /// Large-area object removal strokes (processed by LaMa ONNX or PatchMatch exemplar inpainting).
    pub inpaint_strokes: Vec<BrushStroke>,
    #[serde(default, deserialize_with = "restore_layers")]
    pub layers: Vec<MaskLayer>,
}

impl Recipe {
    pub fn tone_modified(&self) -> bool {
        let d = Tone::default();
        (self.tone.exposure - d.exposure).abs() > 1e-4
            || (self.tone.contrast - d.contrast).abs() > 1e-4
            || (self.tone.highlights - d.highlights).abs() > 1e-4
            || (self.tone.shadows - d.shadows).abs() > 1e-4
            || (self.tone.whites - d.whites).abs() > 1e-4
            || (self.tone.blacks - d.blacks).abs() > 1e-4
    }

    pub fn wb_modified(&self) -> bool {
        self.wb != WhiteBalance::default()
    }

    pub fn color_modified(&self) -> bool {
        let d = Color::default();
        (self.color.saturation - d.saturation).abs() > 1e-4
            || (self.color.vibrance - d.vibrance).abs() > 1e-4
            || self.color.hsl != d.hsl
    }

    pub fn curve_modified(&self) -> bool {
        let dc = default_curve();
        self.tone.curve_master != dc
            || self.tone.curve_r != dc
            || self.tone.curve_g != dc
            || self.tone.curve_b != dc
    }

    pub fn grading_modified(&self) -> bool {
        self.color.grading != ColorGrading::default()
    }

    pub fn calibration_modified(&self) -> bool {
        self.color.calibration != CameraCalibration::default()
    }

    pub fn bw_modified(&self) -> bool {
        self.color.bw.enabled
    }

    pub fn detail_only_modified(&self) -> bool {
        let dt = Tone::default();
        (self.tone.texture - dt.texture).abs() > 1e-4
            || (self.tone.clarity - dt.clarity).abs() > 1e-4
            || (self.tone.dehaze - dt.dehaze).abs() > 1e-4
            || self.detail != Detail::default()
    }

    pub fn film_effects_modified(&self) -> bool {
        let d = Effects::default();
        (self.effects.vignette - d.vignette).abs() > 1e-4
            || (self.effects.grain - d.grain).abs() > 1e-4
            || (self.effects.halation - d.halation).abs() > 1e-4
            || (self.effects.orton_glow - d.orton_glow).abs() > 1e-4
            || (self.effects.lens_blur - d.lens_blur).abs() > 1e-4
            || (self.effects.depth_haze - d.depth_haze).abs() > 1e-4
    }

    pub fn portrait_modified(&self) -> bool {
        let d = Effects::default();
        self.effects.portrait != d.portrait || !self.effects.faces.is_empty()
            || self.effects.skin_shift != d.skin_shift || self.effects.fabric != 0.0
    }

    /// Concise human-readable adjustment summary comparing `before` -> `after` for AI Co-Pilot cards.
    pub fn diff_summary(before: &Recipe, after: &Recipe) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        let mut push_f = |name: &str, a: f32, b: f32, eps: f32, fmt: String| {
            if (b - a).abs() >= eps {
                out.push((name.to_string(), fmt));
            }
        };
        if before.stack!=after.stack {push_f("多帧合成",0.0,1.0,0.01,after.stack.as_ref().map_or_else(||"关闭".to_owned(),|v|format!("{} · {} 张",v.mode.label(),v.frames.len()+1)));}
        push_f("曝光", before.tone.exposure, after.tone.exposure, 0.02, format!("{:+.2} EV", after.tone.exposure));
        push_f("对比度", before.tone.contrast, after.tone.contrast, 1.0, format!("{:+.0}", after.tone.contrast));
        push_f("高光", before.tone.highlights, after.tone.highlights, 1.0, format!("{:+.0}", after.tone.highlights));
        push_f("阴影", before.tone.shadows, after.tone.shadows, 1.0, format!("{:+.0}", after.tone.shadows));
        push_f("白色", before.tone.whites, after.tone.whites, 1.0, format!("{:+.0}", after.tone.whites));
        push_f("黑色", before.tone.blacks, after.tone.blacks, 1.0, format!("{:+.0}", after.tone.blacks));
        push_f("色温", before.wb.temp, after.wb.temp, 30.0, format!("{:.0}K", after.wb.temp));
        push_f("色调", before.wb.tint, after.wb.tint, 1.0, format!("{:+.0}", after.wb.tint));
        push_f("自然饱和", before.color.vibrance, after.color.vibrance, 1.0, format!("{:+.0}", after.color.vibrance));
        push_f("饱和度", before.color.saturation, after.color.saturation, 1.0, format!("{:+.0}", after.color.saturation));
        push_f("清晰度", before.tone.clarity, after.tone.clarity, 1.0, format!("{:+.0}", after.tone.clarity));
        push_f("去朦胧", before.tone.dehaze, after.tone.dehaze, 1.0, format!("{:+.0}", after.tone.dehaze));
        push_f("锐化", before.detail.sharpening, after.detail.sharpening, 2.0, format!("{:.0}", after.detail.sharpening));
        push_f("暗角", before.effects.vignette, after.effects.vignette, 1.0, format!("{:+.0}", after.effects.vignette));
        push_f("颗粒", before.effects.grain, after.effects.grain, 1.0, format!("{:.0}", after.effects.grain));
        push_f("红晕", before.effects.halation, after.effects.halation, 1.0, format!("{:.0}", after.effects.halation));
        let src = &before.effects.portrait;
        let dst = &after.effects.portrait;
        push_f("磨皮", src.skin_smooth, dst.skin_smooth, 0.01, format!("{:.0}", dst.skin_smooth));
        push_f("纹理保留", src.pore_keep, dst.pore_keep, 0.01, format!("{:.0}", dst.pore_keep));
        push_f("瑕疵修复", src.blemish, dst.blemish, 0.01, format!("{:.0}", dst.blemish));
        push_f("光影均匀", src.dodge_burn, dst.dodge_burn, 0.01, format!("{:.0}", dst.dodge_burn));
        push_f("油光控制", src.shine, dst.shine, 0.01, format!("{:.0}", dst.shine));
        push_f("肤色统一", src.skin_even, dst.skin_even, 0.01, format!("{:.0}", dst.skin_even));
        push_f("减轻泛红", src.redness, dst.redness, 0.01, format!("{:.0}", dst.redness));
        push_f("肤色明度", src.skin_light, dst.skin_light, 0.01, format!("{:.0}", dst.skin_light));
        push_f("黑眼圈淡化", src.under_eye, dst.under_eye, 0.01, format!("{:.0}", dst.under_eye));
        push_f("眼神光", src.eye_enhance, dst.eye_enhance, 0.01, format!("{:.0}", dst.eye_enhance));
        push_f("眼白净化", src.sclera, dst.sclera, 0.01, format!("{:.0}", dst.sclera));
        push_f("自然齿白", src.teeth_whiten, dst.teeth_whiten, 0.01, format!("{:.0}", dst.teeth_whiten));
        push_f("面部补光", src.fill_light, dst.fill_light, 0.01, format!("{:.0}", dst.fill_light));
        push_f("智能降噪", before.effects.smart_denoise, after.effects.smart_denoise, 0.01, format!("{:.0}", after.effects.smart_denoise));
        push_f("精细纹理", before.effects.micro_detail, after.effects.micro_detail, 0.01, format!("{:.0}", after.effects.micro_detail));
        push_f("衣物平整", before.effects.fabric, after.effects.fabric, 0.01, format!("{:.0}", after.effects.fabric));
        if before.effects.faces != after.effects.faces {push_f("分人精修", 0.0, 1.0, 0.01, format!("{} 人",after.effects.faces.len()));}
        if before.effects.skin_shift != after.effects.skin_shift {push_f("组照肤色",0.0,1.0,0.01,"匹配".into());}
        if before.color.hsl != after.color.hsl {
            out.push(("HSL".into(), "已微调".into()));
        }
        if before.tone.curve_master != after.tone.curve_master
            || before.tone.curve_r != after.tone.curve_r
            || before.tone.curve_g != after.tone.curve_g
            || before.tone.curve_b != after.tone.curve_b
        {
            out.push(("曲线".into(), "已微调".into()));
        }
        if before.color.grading != after.color.grading {
            out.push(("色彩分级".into(), "已调整".into()));
        }
        if before.color.bw != after.color.bw && after.color.bw.enabled {
            out.push(("黑白".into(), "已开启".into()));
        }
        if before.inpaint_strokes != after.inpaint_strokes {
            out.insert(0, ("局部消除".into(), format!("{} 处", after.inpaint_strokes.len())));
        }
        if before.layers != after.layers && !after.layers.is_empty() {
            out.push(("局部蒙版".into(), format!("{} 层", after.layers.len())));
        }
        if before.geometry != after.geometry {
            out.push(("构图/几何".into(), "已校正".into()));
        }
        if before.look != after.look {
            if let Some(l) = after.look.as_ref().filter(|l| l.enabled) {
                out.push(("3D LUT".into(), l.name.clone()));
            }
        }
        out.truncate(10);
        out
    }

    pub fn optics_modified(&self) -> bool {
        self.optics != Optics::default()
    }

    pub fn geometry_modified(&self) -> bool {
        self.geometry != Geometry::default()
    }

    /// Compact sparse JSON containing ONLY non-default fields (cuts LLM tool-result token bloat by ~75%!).
    pub fn sparse_json(&self) -> Value {
        let d = Recipe::default();
        let mut root = serde_json::Map::new();
        let mut tone = serde_json::Map::new();
        let push_nz = |m: &mut serde_json::Map<String, Value>, k: &str, v: f32, def: f32| {
            if (v - def).abs() > 1e-4 {
                m.insert(k.into(), serde_json::json!((v * 100.0).round() / 100.0));
            }
        };
        push_nz(&mut tone, "exposure", self.tone.exposure, d.tone.exposure);
        push_nz(&mut tone, "contrast", self.tone.contrast, d.tone.contrast);
        push_nz(&mut tone, "highlights", self.tone.highlights, d.tone.highlights);
        push_nz(&mut tone, "shadows", self.tone.shadows, d.tone.shadows);
        push_nz(&mut tone, "whites", self.tone.whites, d.tone.whites);
        push_nz(&mut tone, "blacks", self.tone.blacks, d.tone.blacks);
        push_nz(&mut tone, "texture", self.tone.texture, d.tone.texture);
        push_nz(&mut tone, "clarity", self.tone.clarity, d.tone.clarity);
        push_nz(&mut tone, "dehaze", self.tone.dehaze, d.tone.dehaze);
        let dc = default_curve();
        if self.tone.curve_master != dc {
            tone.insert("curve_master".into(), serde_json::json!(self.tone.curve_master));
        }
        if self.tone.curve_r != dc {
            tone.insert("curve_r".into(), serde_json::json!(self.tone.curve_r));
        }
        if self.tone.curve_g != dc {
            tone.insert("curve_g".into(), serde_json::json!(self.tone.curve_g));
        }
        if self.tone.curve_b != dc {
            tone.insert("curve_b".into(), serde_json::json!(self.tone.curve_b));
        }
        if !tone.is_empty() {
            root.insert("tone".into(), Value::Object(tone));
        }

        if self.wb != d.wb {
            root.insert(
                "wb".into(),
                serde_json::json!({"temp": self.wb.temp.round(), "tint": self.wb.tint.round()}),
            );
        }

        let mut color = serde_json::Map::new();
        push_nz(&mut color, "saturation", self.color.saturation, 0.0);
        push_nz(&mut color, "vibrance", self.color.vibrance, 0.0);
        if self.color.hsl != HslAll::default() {
            let mut hm = serde_json::Map::new();
            for (name, b) in [
                ("red", self.color.hsl.red),
                ("orange", self.color.hsl.orange),
                ("yellow", self.color.hsl.yellow),
                ("green", self.color.hsl.green),
                ("aqua", self.color.hsl.aqua),
                ("blue", self.color.hsl.blue),
                ("purple", self.color.hsl.purple),
                ("magenta", self.color.hsl.magenta),
            ] {
                if b != HslBand::default() {
                    hm.insert(name.into(), serde_json::json!(b));
                }
            }
            if !hm.is_empty() {
                color.insert("hsl".into(), Value::Object(hm));
            }
        }
        if self.color.grading != ColorGrading::default() {
            let mut gm = serde_json::Map::new();
            if self.color.grading.shadows != GradeWheel::default() {
                gm.insert("shadows".into(), serde_json::json!(self.color.grading.shadows));
            }
            if self.color.grading.midtones != GradeWheel::default() {
                gm.insert("midtones".into(), serde_json::json!(self.color.grading.midtones));
            }
            if self.color.grading.highlights != GradeWheel::default() {
                gm.insert("highlights".into(), serde_json::json!(self.color.grading.highlights));
            }
            color.insert("grading".into(), Value::Object(gm));
        }
        if self.color.calibration != CameraCalibration::default() {
            color.insert("calibration".into(), serde_json::json!(self.color.calibration));
        }
        if self.color.bw.enabled {
            color.insert("bw".into(), serde_json::json!(self.color.bw));
        }
        if !color.is_empty() {
            root.insert("color".into(), Value::Object(color));
        }

        if self.detail != Detail::default() {
            root.insert("detail".into(), serde_json::json!(self.detail));
        }
        if self.optics != Optics::default() {
            root.insert("optics".into(), serde_json::json!(self.optics));
        }
        if self.effects != Effects::default() {
            let mut em = serde_json::Map::new();
            push_nz(&mut em, "vignette", self.effects.vignette, 0.0);
            push_nz(&mut em, "grain", self.effects.grain, 0.0);
            push_nz(&mut em, "halation", self.effects.halation, 0.0);
            push_nz(&mut em, "orton_glow", self.effects.orton_glow, 0.0);
            push_nz(&mut em, "lens_blur", self.effects.lens_blur, 0.0);
            if self.effects.lens_blur > 0.01 || (self.effects.focus_depth - 0.25).abs() > 1e-3 {
                push_nz(&mut em, "focus_depth", self.effects.focus_depth, -1.0);
            }
            push_nz(&mut em, "depth_haze", self.effects.depth_haze, 0.0);
            push_nz(&mut em, "skin_smooth", self.effects.portrait.skin_smooth, 0.0);
            push_nz(&mut em, "pore_keep", self.effects.portrait.pore_keep, 80.0);
            push_nz(&mut em, "blemish", self.effects.portrait.blemish, 0.0);
            push_nz(&mut em, "dodge_burn", self.effects.portrait.dodge_burn, 0.0);
            push_nz(&mut em, "shine", self.effects.portrait.shine, 0.0);
            push_nz(&mut em, "skin_even", self.effects.portrait.skin_even, 0.0);
            push_nz(&mut em, "redness", self.effects.portrait.redness, 0.0);
            push_nz(&mut em, "skin_light", self.effects.portrait.skin_light, 0.0);
            push_nz(&mut em, "under_eye", self.effects.portrait.under_eye, 0.0);
            push_nz(&mut em, "eye_enhance", self.effects.portrait.eye_enhance, 0.0);
            push_nz(&mut em, "sclera", self.effects.portrait.sclera, 0.0);
            push_nz(&mut em, "teeth_whiten", self.effects.portrait.teeth_whiten, 0.0);
            push_nz(&mut em, "fill_light", self.effects.portrait.fill_light, 0.0);
            push_nz(&mut em, "smart_denoise", self.effects.smart_denoise, 0.0);
            push_nz(&mut em, "micro_detail", self.effects.micro_detail, 0.0);
            push_nz(&mut em, "fabric", self.effects.fabric, 0.0);
            if !self.effects.faces.is_empty(){em.insert("faces".into(),serde_json::json!(self.effects.faces));}
            if self.effects.skin_shift != [0.0;3]{em.insert("skin_shift".into(),serde_json::json!(self.effects.skin_shift));}
            if !em.is_empty() {
                root.insert("effects".into(), Value::Object(em));
            }
        }
        if let Some(plan)=&self.stack {
            root.insert("stack".into(),serde_json::json!({"mode":plan.mode,"frames":plan.frames.len()+1}));
        }
        if self.geometry != Geometry::default() {
            root.insert("geometry".into(), serde_json::json!(self.geometry));
        }
        if let Some(ref l) = self.look {
            if l.enabled {
                root.insert("look".into(), serde_json::json!(l));
            }
        }
        if !self.spots.is_empty() {
            root.insert("spotsCount".into(), serde_json::json!(self.spots.len()));
        }
        if !self.inpaint_strokes.is_empty() {
            root.insert("inpaintStrokesCount".into(), serde_json::json!(self.inpaint_strokes.len()));
        }
        if !self.layers.is_empty() {
            let ls: Vec<Value> = self
                .layers
                .iter()
                .map(|l| {
                    serde_json::json!({
                        "id": l.id,
                        "kind": l.kind,
                        "semantic": if l.kind == MaskKind::Semantic { Some(l.semantic) } else { None },
                        "combine": l.combine,
                        "enabled": l.enabled,
                        "invert": l.invert,
                        "opacity": l.opacity,
                        "feather": l.feather,
                        "adjust": l.adjust,
                    })
                })
                .collect();
            root.insert("layers".into(), Value::Array(ls));
        }
        Value::Object(root)
    }
}

pub(crate) fn rotate_point([x, y]: [f32; 2], turns: u8) -> [f32; 2] {
    match turns % 4 {
        1 => [1. - y, x],
        2 => [1. - x, 1. - y],
        3 => [y, 1. - x],
        _ => [x, y],
    }
}
pub(crate) fn rotate_box([x, y, w, h]: [f32; 4], steps: u8) -> [f32; 4] {
    let [x1, y1] = rotate_point([x, y], steps);
    let [x2, y2] = rotate_point([x + w, y + h], steps);
    let (w, h) = if steps % 2 == 1 { (h, w) } else { (w, h) };
    [x1.min(x2).max(0.), y1.min(y2).max(0.), w, h]
}

/// Masks, heal points and the crop box are in post-turn coordinates.
/// Inpainting is in source coordinates and must stay unchanged.
pub(crate) fn rotate_recipe(recipe: &mut Recipe, steps: u8) {
    let steps = steps % 4;
    if steps == 0 {
        return;
    }
    let old = recipe.geometry.clone();
    let g = &mut recipe.geometry;
    g.turn = (g.turn + steps) % 4;
    g.crop = g.crop.map(|c| rotate_box(c, steps));
    for _ in 0..steps {
        std::mem::swap(&mut g.flip_h, &mut g.flip_v);
        (g.horizontal, g.vertical) = (-g.vertical, g.horizontal);
    }
    remap_local_edits(recipe, &old);
}

pub(crate) fn remap_local_edits(recipe: &mut Recipe, old: &Geometry) {
    let new = &recipe.geometry;
    let steps = (new.turn + 4 - old.turn % 4) % 4;
    if steps == 0 && (new.flip_h, new.flip_v) == (old.flip_h, old.flip_v) {
        return;
    }
    let flip = |mut p: [f32; 2], g: &Geometry| {
        if g.flip_h {
            p[0] = 1. - p[0];
        }
        if g.flip_v {
            p[1] = 1. - p[1];
        }
        p
    };
    let map = |p| flip(rotate_point(flip(p, old), steps), new);
    for layer in &mut recipe.layers {
        layer.start = map(layer.start);
        layer.end = map(layer.end);
        layer.center = map(layer.center);
        if steps % 2 == 1 {
            layer.radius.swap(0, 1);
        }
        for stroke in &mut layer.strokes {
            for p in &mut stroke.points {
                *p = map(*p);
            }
        }
    }
    for spot in &mut recipe.spots {
        spot.dst = map(spot.dst);
        spot.src = map(spot.src);
    }
}

/// Merge `candidate` onto `current` while strictly preserving any locked sections.
pub fn merge_preserving_locks(current: &Recipe, candidate: &Recipe, locks: &[String]) -> Recipe {
    if locks.is_empty() {
        return candidate.clone();
    }
    let locked = |k: &str| locks.iter().any(|l| l == k);
    let mut out = candidate.clone();
    if locked("tone") {
        let cand_tex = out.tone.texture;
        let cand_cla = out.tone.clarity;
        let cand_deh = out.tone.dehaze;
        out.tone = current.tone.clone();
        // Locking `tone` must NOT silently lock `detail`'s texture/clarity/dehaze when `detail` is unlocked!
        if !locked("detail") {
            out.tone.texture = cand_tex;
            out.tone.clarity = cand_cla;
            out.tone.dehaze = cand_deh;
        }
    }
    if locked("whiteBalance") {
        out.wb = current.wb.clone();
    }
    if locked("color") {
        out.color = current.color.clone();
    }
    if locked("detail") {
        out.detail = current.detail.clone();
        out.tone.texture = current.tone.texture;
        out.tone.clarity = current.tone.clarity;
        out.tone.dehaze = current.tone.dehaze;
    }
    if locked("optics") {
        out.optics = current.optics.clone();
    }
    if locked("effects") {
        out.stack=current.stack.clone();
        out.effects = current.effects.clone();
    }
    if locked("crop") {
        out.geometry = current.geometry.clone();
        if !locked("layers") {
            remap_local_edits(&mut out, &candidate.geometry);
        }
    }
    if locked("look") {
        out.look = current.look.clone();
    }
    if locked("layers") {
        out.layers = current.layers.clone();
        out.spots = current.spots.clone();
        out.inpaint_strokes = current.inpaint_strokes.clone();
        remap_local_edits(&mut out, &current.geometry);
    }
    out
}

/// Compute an exact centered normalized crop `[x, y, w, h]` for `target_ratio` (`width / height`)
/// given the photo's post-turn pixel dimensions `(rot_w, rot_h)`.
pub fn compute_aspect_crop(rot_w: u32, rot_h: u32, target_ratio: f32) -> [f32; 4] {
    let cur_ratio = (rot_w.max(1) as f32) / (rot_h.max(1) as f32);
    let target = target_ratio.max(0.1);
    if cur_ratio > target {
        let w = (target / cur_ratio).clamp(0.05, 1.0);
        [(1.0 - w) * 0.5, 0.0, w, 1.0]
    } else {
        let h = (cur_ratio / target).clamp(0.05, 1.0);
        [0.0, (1.0 - h) * 0.5, 1.0, h]
    }
}

/// Fritsch-Carlson monotone cubic Hermite spline interpolation for 256-step tone curve LUT.
pub fn eval_monotone_curve(points: &[[f32; 2]]) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut pts: Vec<[f32; 2]> = points
        .iter()
        .map(|p| [p[0].clamp(0.0, 255.0), p[1].clamp(0.0, 255.0)])
        .collect();
    if pts.len() < 2 {
        for (i, v) in lut.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }
        return lut;
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 0.5);
    let n = pts.len();
    if n < 2 {
        for (i, v) in lut.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }
        return lut;
    }
    let mut dx = vec![0.0f32; n - 1];
    let mut slope = vec![0.0f32; n - 1];
    for i in 0..n - 1 {
        dx[i] = (pts[i + 1][0] - pts[i][0]).max(1e-4);
        slope[i] = (pts[i + 1][1] - pts[i][1]) / dx[i];
    }
    let mut m = vec![0.0f32; n];
    m[0] = slope[0];
    m[n - 1] = slope[n - 2];
    for i in 1..n - 1 {
        if slope[i - 1] * slope[i] <= 0.0 {
            m[i] = 0.0;
        } else {
            m[i] = 0.5 * (slope[i - 1] + slope[i]);
        }
    }
    for i in 0..n - 1 {
        if slope[i].abs() < 1e-6 {
            m[i] = 0.0;
            m[i + 1] = 0.0;
        } else {
            let a = m[i] / slope[i];
            let b = m[i + 1] / slope[i];
            let h = (a * a + b * b).sqrt();
            if h > 3.0 {
                let t = 3.0 / h;
                m[i] = t * a * slope[i];
                m[i + 1] = t * b * slope[i];
            }
        }
    }

    let mut seg = 0usize;
    for i in 0..256 {
        let x = i as f32;
        if x <= pts[0][0] {
            lut[i] = (pts[0][1] / 255.0).clamp(0.0, 1.0);
            continue;
        }
        if x >= pts[n - 1][0] {
            lut[i] = (pts[n - 1][1] / 255.0).clamp(0.0, 1.0);
            continue;
        }
        while seg + 1 < n - 1 && x > pts[seg + 1][0] {
            seg += 1;
        }
        let h = dx[seg];
        let t = ((x - pts[seg][0]) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let y = h00 * pts[seg][1]
            + h10 * h * m[seg]
            + h01 * pts[seg + 1][1]
            + h11 * h * m[seg + 1];
        lut[i] = (y / 255.0).clamp(0.0, 1.0);
    }
    lut
}

fn f32_field(
    obj: &serde_json::Map<String, Value>,
    key: &str,
    min: f32,
    max: f32,
) -> Result<Option<f32>> {
    let Some(v) = obj.get(key) else {
        return Ok(None);
    };
    let n = v
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("参数 {key} 需为数值"))? as f32;
    if !n.is_finite() || n < min || n > max {
        bail!("参数 {key} 需在 [{min}, {max}] 范围内");
    }
    Ok(Some(n))
}

fn pair_field(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<[f32; 2]>> {
    let Some(v) = obj.get(key) else {
        return Ok(None);
    };
    let arr = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| anyhow::anyhow!("参数 {key} 需为 [x, y]"))?;
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("{key}[0] 非数值"))? as f32;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("{key}[1] 非数值"))? as f32;
    if !x.is_finite() || !y.is_finite() {
        bail!("{key} 坐标无效");
    }
    Ok(Some([x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)]))
}

/// Apply an AI or scripted `adjust` tool call onto a Recipe, enforcing locks and bounds.
#[cfg(test)]
pub fn apply_adjust(recipe: &Recipe, args: &Value, locks: &[String]) -> Result<(Recipe, String)> {
    apply_adjust_with_meta(recipe, args, locks, None)
}

/// Same as `apply_adjust`, with optional EXIF `PhotoMeta` so `auto_profile: true` genuinely populates
/// `distortion` & `lens_vignette` via `lookup_lensfun_profile` instead of being a dead boolean!
pub fn apply_adjust_with_meta(
    recipe: &Recipe,
    args: &Value,
    locks: &[String],
    meta: Option<&crate::image_io::PhotoMeta>,
) -> Result<(Recipe, String)> {
    let obj = args
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("adjust 参数需为对象"))?;
    let region = obj
        .get("region")
        .and_then(|v| v.as_str())
        .unwrap_or("global");
    let mut next = recipe.clone();
    let mut notes: Vec<String> = Vec::new();
    let locked = |k: &str| locks.iter().any(|l| l == k);

    if region == "global" {
        if let Some(v) = f32_field(obj, "exposure", -5.0, 5.0)? {
            if locked("tone") {
                bail!("光线调整已锁定");
            }
            next.tone.exposure = v;
            notes.push(format!("曝光 {v:+.2}EV"));
        }
        for (k, label, slot) in [
            ("contrast", "对比度", &mut next.tone.contrast),
            ("highlights", "高光", &mut next.tone.highlights),
            ("shadows", "阴影", &mut next.tone.shadows),
            ("whites", "白色色阶", &mut next.tone.whites),
            ("blacks", "黑色色阶", &mut next.tone.blacks),
        ] {
            if let Some(v) = f32_field(obj, k, -100.0, 100.0)? {
                if locked("tone") {
                    bail!("光线调整已锁定");
                }
                *slot = v;
                notes.push(format!("{label} {v:+.0}"));
            }
        }
        // `texture`, `clarity`, `dehaze` belong to the `"detail"` lock section (aligned with UI & merge_preserving_locks!)
        for (k, label, slot) in [
            ("texture", "纹理", &mut next.tone.texture),
            ("clarity", "清晰度", &mut next.tone.clarity),
            ("dehaze", "去朦胧", &mut next.tone.dehaze),
        ] {
            if let Some(v) = f32_field(obj, k, -100.0, 100.0)? {
                if locked("detail") {
                    bail!("细节调整已锁定");
                }
                *slot = v;
                notes.push(format!("{label} {v:+.0}"));
            }
        }

        if obj.get("warmth").is_some() {
            bail!("全局白平衡请使用 temperature (2000..50000K) 与 tint (-150..150)，warmth 仅用于局部蒙版");
        }
        if let Some(v) = f32_field(obj, "temperature", 2000.0, 50000.0)?
            .or(f32_field(obj, "temp", 2000.0, 50000.0)?)
        {
            if locked("whiteBalance") {
                bail!("白平衡已锁定");
            }
            next.wb.temp = v;
            notes.push(format!("色温 {:.0}K", v));
        }
        if let Some(v) = f32_field(obj, "tint", -150.0, 150.0)? {
            if locked("whiteBalance") {
                bail!("白平衡已锁定");
            }
            next.wb.tint = v;
            notes.push(format!("色调 {v:+.0}"));
        }
        if let Some(v) = f32_field(obj, "saturation", -100.0, 100.0)? {
            if locked("color") {
                bail!("颜色调整已锁定");
            }
            next.color.saturation = v;
            notes.push(format!("饱和度 {v:+.0}"));
        }
        if let Some(v) = f32_field(obj, "vibrance", -100.0, 100.0)? {
            if locked("color") {
                bail!("颜色调整已锁定");
            }
            next.color.vibrance = v;
            notes.push(format!("自然饱和度 {v:+.0}"));
        }
        if let Some(hsl_val) = obj.get("hsl") {
            if locked("color") {
                bail!("颜色调整已锁定");
            }
            let hmap = hsl_val
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("hsl 需为对象"))?;
            for (band_name, band_val) in hmap {
                let band = next
                    .color
                    .hsl
                    .band_mut(band_name)
                    .ok_or_else(|| anyhow::anyhow!("未知 HSL 色相段: {band_name}"))?;
                let bobj = band_val
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("HSL {band_name} 需为对象"))?;
                if let Some(v) = f32_field(bobj, "hue", -100.0, 100.0)? {
                    band.hue = v;
                }
                if let Some(v) = f32_field(bobj, "saturation", -100.0, 100.0)? {
                    band.saturation = v;
                }
                if let Some(v) = f32_field(bobj, "luminance", -100.0, 100.0)? {
                    band.luminance = v;
                }
                notes.push(format!("HSL({band_name})"));
            }
        }
        if let Some(gr_val) = obj.get("grading") {
            if locked("color") {
                bail!("颜色调整已锁定");
            }
            let gmap = gr_val
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("grading 需为对象"))?;
            for (slot_name, wheel) in [
                ("shadows", &mut next.color.grading.shadows),
                ("midtones", &mut next.color.grading.midtones),
                ("highlights", &mut next.color.grading.highlights),
            ] {
                if let Some(wv) = gmap.get(slot_name).and_then(|v| v.as_object()) {
                    if let Some(v) = f32_field(wv, "hue", 0.0, 360.0)? {
                        wheel.hue = v;
                    }
                    if let Some(v) = f32_field(wv, "saturation", 0.0, 100.0)? {
                        wheel.saturation = v;
                    }
                    if let Some(v) = f32_field(wv, "luminance", -100.0, 100.0)? {
                        wheel.luminance = v;
                    }
                    notes.push(format!("分级({slot_name})"));
                }
            }
        }
        if let Some(curves) = obj.get("curves").and_then(|v| v.as_object()) {
            if locked("tone") {
                bail!("光线/曲线已锁定");
            }
            for (ch, target) in [
                ("master", &mut next.tone.curve_master),
                ("red", &mut next.tone.curve_r),
                ("green", &mut next.tone.curve_g),
                ("blue", &mut next.tone.curve_b),
            ] {
                if let Some(arr) = curves.get(ch).and_then(|v| v.as_array()) {
                    let mut pts = Vec::new();
                    for p in arr {
                        let pa = p
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .ok_or_else(|| anyhow::anyhow!("曲线点格式错误"))?;
                        let x = pa[0].as_f64().unwrap_or(0.0) as f32;
                        let y = pa[1].as_f64().unwrap_or(0.0) as f32;
                        pts.push([x.clamp(0.0, 255.0), y.clamp(0.0, 255.0)]);
                    }
                    if pts.len() >= 2 {
                        *target = pts;
                        notes.push(format!("曲线({ch})"));
                    }
                }
            }
        }
        if let Some(v) = f32_field(obj, "vignette", -100.0, 100.0)? {
            if locked("effects") {
                bail!("效果已锁定");
            }
            next.effects.vignette = v;
            notes.push(format!("暗角 {v:+.0}"));
        }
        if let Some(v) = f32_field(obj, "grain", 0.0, 100.0)? {
            if locked("effects") {
                bail!("效果已锁定");
            }
            next.effects.grain = v;
            notes.push(format!("颗粒 {:.0}", v));
        }
        for (k, label, slot, mn, mx) in [
            ("halation", "胶片红晕", &mut next.effects.halation, 0.0, 100.0),
            ("orton_glow", "柔焦泛光", &mut next.effects.orton_glow, 0.0, 100.0),
            ("lens_blur", "景深虚化", &mut next.effects.lens_blur, 0.0, 100.0),
            ("focus_depth", "对焦深度", &mut next.effects.focus_depth, 0.0, 1.0),
            ("depth_haze", "空气透视", &mut next.effects.depth_haze, -100.0, 100.0),
            ("smart_denoise", "智能降噪", &mut next.effects.smart_denoise, 0.0, 100.0),
            ("micro_detail", "精细纹理", &mut next.effects.micro_detail, 0.0, 100.0),
            ("fabric", "衣物平整", &mut next.effects.fabric, 0.0, 100.0),
        ] {
            if let Some(v) = f32_field(obj, k, mn, mx)? {
                if locked("effects") {
                    bail!("效果已锁定");
                }
                *slot = v;
                notes.push(format!("{label} {v:.2}"));
            }
        }
        let person = match obj.get("face_id") {
            None | Some(Value::Null) => 0,
            Some(v) => v.as_u64().filter(|i| *i <= FACE_LIMIT as u64)
                .ok_or_else(||anyhow::anyhow!("人物编号必须为 0–{FACE_LIMIT}"))? as u8,
        };
        let mut pt = next.effects.faces.get(&person).copied().unwrap_or(next.effects.portrait);
        let mut edited = false;
        for (key,label,slot,lo) in [
            ("skin_smooth","自然磨皮", &mut pt.skin_smooth, 0.0),
            ("pore_keep","纹理保留", &mut pt.pore_keep, 0.0),
            ("blemish","瑕疵修复", &mut pt.blemish, 0.0),
            ("dodge_burn","光影均匀", &mut pt.dodge_burn, 0.0),
            ("shine","油光控制", &mut pt.shine, 0.0),
            ("skin_even","肤色统一", &mut pt.skin_even, 0.0),
            ("redness","减轻泛红", &mut pt.redness, 0.0),
            ("skin_light","肤色明度", &mut pt.skin_light, -100.0),
            ("under_eye","黑眼圈淡化", &mut pt.under_eye, 0.0),
            ("eye_enhance","眼神光", &mut pt.eye_enhance, 0.0),
            ("sclera","眼白净化", &mut pt.sclera, 0.0),
            ("teeth_whiten","自然齿白", &mut pt.teeth_whiten, 0.0),
            ("fill_light","面部补光", &mut pt.fill_light, 0.0),
        ] {
            if let Some(v) = f32_field(obj, key, lo, 100.0)? {
                if locked("effects") { bail!("效果已锁定"); }
                *slot=v;
                edited=true;
                notes.push(format!("{label} {v:.0}"));
            }
        }
        if edited {
            if person==0 { next.effects.portrait=pt; }
            else { next.effects.faces.insert(person,pt); notes.push(format!("人物 {person}")); }
        }
        if let Some(cal) = obj.get("calibration").and_then(|v| v.as_object()) {
            if locked("color") {
                bail!("颜色与校准已锁定");
            }
            for (k, slot) in [
                ("red_hue", &mut next.color.calibration.red_hue),
                ("red_sat", &mut next.color.calibration.red_sat),
                ("green_hue", &mut next.color.calibration.green_hue),
                ("green_sat", &mut next.color.calibration.green_sat),
                ("blue_hue", &mut next.color.calibration.blue_hue),
                ("blue_sat", &mut next.color.calibration.blue_sat),
            ] {
                if let Some(v) = f32_field(cal, k, -100.0, 100.0)? {
                    *slot = v;
                }
            }
            notes.push("相机校准".into());
        }
        if let Some(bw) = obj.get("bw").and_then(|v| v.as_object()) {
            if locked("color") {
                bail!("颜色与黑白已锁定");
            }
            if let Some(en) = bw.get("enabled").and_then(|v| v.as_bool()) {
                next.color.bw.enabled = en;
            }
            for (k, slot) in [
                ("red", &mut next.color.bw.red),
                ("orange", &mut next.color.bw.orange),
                ("yellow", &mut next.color.bw.yellow),
                ("green", &mut next.color.bw.green),
                ("aqua", &mut next.color.bw.aqua),
                ("blue", &mut next.color.bw.blue),
                ("purple", &mut next.color.bw.purple),
                ("magenta", &mut next.color.bw.magenta),
            ] {
                if let Some(v) = f32_field(bw, k, -100.0, 100.0)? {
                    *slot = v;
                }
            }
            notes.push(if next.color.bw.enabled { "黑白混色" } else { "关闭黑白" }.into());
        }
        if let Some(v) = f32_field(obj, "sharpening", 0.0, 150.0)? {
            if locked("detail") {
                bail!("细节已锁定");
            }
            next.detail.sharpening = v;
            notes.push(format!("锐化 {:.0}", v));
        }
        if let Some(v) = f32_field(obj, "noise_reduction", 0.0, 100.0)? {
            if locked("detail") {
                bail!("细节已锁定");
            }
            next.detail.noise_reduction = v;
            notes.push(format!("明度降噪 {:.0}", v));
        }
        if let Some(v) = f32_field(obj, "chroma_nr", 0.0, 100.0)? {
            if locked("detail") {
                bail!("细节已锁定");
            }
            next.detail.chroma_nr = v;
            notes.push(format!("彩色降噪 {:.0}", v));
        }
        // Lens & Optics controls
        if let Some(b) = obj.get("auto_profile").and_then(|v| v.as_bool()) {
            if locked("optics") {
                bail!("镜头光学已锁定");
            }
            next.optics.auto_profile = b;
            if b {
                if let Some(m) = meta {
                    let (dist, vig) = crate::image_io::lookup_lensfun_profile(m);
                    next.optics.distortion = dist;
                    next.optics.lens_vignette = vig;
                    notes.push(format!("自动镜头配置 (畸变 {dist:+.0}/暗角 {vig:+.0})"));
                } else {
                    notes.push("自动镜头配置".into());
                }
            } else {
                next.optics.distortion = 0.0;
                next.optics.lens_vignette = 0.0;
                notes.push("关闭自动镜头配置".into());
            }
        }
        for (k, label, slot, mn, mx) in [
            ("distortion", "畸变校正", &mut next.optics.distortion, -100.0, 100.0),
            ("lens_vignette", "镜头暗角校正", &mut next.optics.lens_vignette, -100.0, 100.0),
            ("defringe", "去紫边", &mut next.optics.defringe, 0.0, 100.0),
            ("ca_red", "红青色差", &mut next.optics.ca_red, -100.0, 100.0),
            ("ca_blue", "蓝黄色差", &mut next.optics.ca_blue, -100.0, 100.0),
        ] {
            if let Some(v) = f32_field(obj, k, mn, mx)? {
                if locked("optics") {
                    bail!("镜头光学已锁定");
                }
                *slot = v;
                notes.push(format!("{label} {v:+.0}"));
            }
        }
        if notes.is_empty() {
            bail!("未提供任何有效的全局调色参数");
        }
        return Ok((next, format!("全局: {}", notes.join(" · "))));
    }

    // Local universal physical mask layer (supports boolean combine with previous layer!)
    if locked("layers") {
        bail!("局部蒙版已锁定");
    }
    for bad_global in [
        "temperature", "temp", "whites", "blacks", "texture", "vibrance", "hsl",
        "grading", "curves", "calibration", "bw", "vignette", "grain", "halation",
        "orton_glow", "lens_blur", "focus_depth", "depth_haze", "skin_smooth",
        "face_id", "pore_keep", "blemish", "dodge_burn", "shine", "skin_even", "redness", "skin_light", "under_eye", "eye_enhance", "sclera", "teeth_whiten", "fill_light", "smart_denoise", "micro_detail", "fabric", "noise_reduction", "chroma_nr", "auto_profile",
        "distortion", "lens_vignette", "defringe", "ca_red", "ca_blue",
    ] {
        if obj.get(bad_global).is_some() {
            bail!("参数 {bad_global} 仅支持 region='global'，不可用于局部蒙版 region='{region}'");
        }
    }
    let kind = MaskKind::from_str_loose(region)
        .ok_or_else(|| anyhow::anyhow!("不支持的区域类型: {region}"))?;
    if kind == MaskKind::Brush {
        bail!("画笔蒙版需由摄影师在画布手动绘制，AI 请使用 radial/gradient/luminance/color_range 或语义蒙版");
    }
    let mask_id = obj
        .get("maskId")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(|| format!("agent:{region}"));
    let idx = if let Some(pos) = next.layers.iter().position(|l| l.id == mask_id) {
        pos
    } else {
        let enabled_cnt = next.layers.iter().filter(|l| l.enabled).count();
        if enabled_cnt >= 16 {
            bail!("最多同时启用 16 层局部蒙版，请先关闭或删除不需要的蒙版");
        }
        let mut layer = MaskLayer {
            id: mask_id.clone(),
            name: format!("AI · {}", kind.label()),
            kind,
            ..Default::default()
        };
        if let Some(sem) = SemanticTarget::from_str_loose(region) {
            layer.kind = MaskKind::Semantic;
            layer.semantic = sem;
            layer.name = format!("AI · {}", sem.label());
        }
        next.layers.push(layer);
        next.layers.len() - 1
    };

    let layer = &mut next.layers[idx];
    layer.kind = kind;
    layer.enabled = true;
    let mut geom_changed = false;
    if let Some(sem) = SemanticTarget::from_str_loose(region)
        .or_else(|| obj.get("semantic").and_then(|v| v.as_str()).and_then(SemanticTarget::from_str_loose))
    {
        layer.kind = MaskKind::Semantic;
        layer.semantic = sem;
        geom_changed = true;
    }
    if let Some(c) = obj.get("combine").and_then(|v| v.as_str()) {
        layer.combine = match c {
            "intersect" | "intersect_prev" => MaskCombine::IntersectPrev,
            "subtract" | "subtract_prev" => MaskCombine::SubtractPrev,
            _ => MaskCombine::Normal,
        };
        geom_changed = true;
    }
    if let Some(p) = pair_field(obj, "start")? {
        layer.start = p;
        geom_changed = true;
    }
    if let Some(p) = pair_field(obj, "end")? {
        layer.end = p;
        geom_changed = true;
    }
    if let Some(p) = pair_field(obj, "center")? {
        layer.center = p;
        geom_changed = true;
    }
    if let Some(p) = pair_field(obj, "radius")? {
        layer.radius = [p[0].max(0.02), p[1].max(0.02)];
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "lumMin", 0.0, 1.0)? {
        layer.lum_min = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "lumMax", 0.0, 1.0)? {
        layer.lum_max = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "hue", 0.0, 360.0)? {
        layer.hue = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "hueRange", 5.0, 180.0)? {
        layer.hue_range = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "satMin", 0.0, 1.0)? {
        layer.sat_min = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "feather", 0.0, 100.0)? {
        layer.feather = v;
        geom_changed = true;
    }
    if let Some(v) = f32_field(obj, "opacity", 0.0, 100.0)? {
        layer.opacity = v;
        geom_changed = true;
    }
    if let Some(b) = obj.get("invert").and_then(|v| v.as_bool()) {
        layer.invert = b;
        geom_changed = true;
    }

    if let Some(v) = f32_field(obj, "exposure", -2.5, 2.5)? {
        layer.adjust.exposure = v;
        notes.push(format!("曝光 {v:+.2}"));
    }
    for (k, label, slot) in [
        ("contrast", "对比度", &mut layer.adjust.contrast),
        ("highlights", "高光", &mut layer.adjust.highlights),
        ("shadows", "阴影", &mut layer.adjust.shadows),
        ("warmth", "冷暖", &mut layer.adjust.warmth),
        ("tint", "色调", &mut layer.adjust.tint),
        ("saturation", "饱和度", &mut layer.adjust.saturation),
        ("clarity", "清晰度", &mut layer.adjust.clarity),
        ("dehaze", "去朦胧", &mut layer.adjust.dehaze),
    ] {
        if let Some(v) = f32_field(obj, k, -100.0, 100.0)? {
            *slot = v;
            notes.push(format!("{label} {v:+.0}"));
        }
    }
    if let Some(v) = f32_field(obj, "sharpening", 0.0, 100.0)? {
        layer.adjust.sharpening = v;
        notes.push(format!("锐化 {:.0}", v));
    }
    if notes.is_empty() && !geom_changed {
        bail!("局部蒙版未提供调色或选区参数");
    }
    let desc = if notes.is_empty() {
        "选区蒙版".to_string()
    } else {
        notes.join(" · ")
    };
    Ok((next, format!("局部({}): {desc}", kind.label())))
}

/// Manage existing mask layers (`delete`, `toggle`, `reorder`, `clear`, `preview`) with lock enforcement.
pub fn apply_manage_mask(
    recipe: &Recipe,
    args: &Value,
    locks: &[String],
) -> Result<(Recipe, String, Option<usize>)> {
    let obj = args
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("manage_mask 参数需为对象"))?;
    let action = obj
        .get("action")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("manage_mask 缺少 action (delete|toggle|reorder|clear|preview)"))?;
    let mut next = recipe.clone();
    if action == "preview" {
        let mid = obj
            .get("maskId")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("preview 缺少 maskId"))?;
        let pos = next
            .layers
            .iter()
            .position(|l| l.id == mid)
            .ok_or_else(|| anyhow::anyhow!("找不到蒙版 maskId={mid}"))?;
        return Ok((next, format!("预览蒙版覆盖: {mid}"), Some(pos)));
    }
    if locks.iter().any(|l| l == "layers") {
        bail!("局部蒙版已锁定");
    }
    match action {
        "clear" => {
            next.layers.clear();
            Ok((next, "已清空全部局部蒙版".into(), None))
        }
        "delete" => {
            let mid = obj
                .get("maskId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("delete 缺少 maskId"))?;
            let at = next
                .layers
                .iter()
                .position(|l| l.id == mid)
                .ok_or_else(|| anyhow::anyhow!("未找到蒙版"))?;
            next.layers.remove(at);
            Ok((next, format!("已删除蒙版 {mid}"), None))
        }
        "toggle" => {
            let mid = obj
                .get("maskId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("toggle 缺少 maskId"))?;
            let enabled = obj
                .get("enabled")
                .and_then(|v| v.as_bool())
                .ok_or_else(|| anyhow::anyhow!("toggle 缺少布尔参数 enabled"))?;
            if enabled {
                let already = next.layers.iter().any(|l| l.id == mid && l.enabled);
                let enabled_cnt = next.layers.iter().filter(|l| l.enabled).count();
                if !already && enabled_cnt >= 16 {
                    bail!("最多同时启用 16 层局部蒙版");
                }
            }
            let layer = next
                .layers
                .iter_mut()
                .find(|l| l.id == mid)
                .ok_or_else(|| anyhow::anyhow!("找不到蒙版 maskId={mid}"))?;
            layer.enabled = enabled;
            Ok((
                next,
                format!("{}蒙版 {mid}", if enabled { "已启用" } else { "已禁用" }),
                None,
            ))
        }
        "reorder" => {
            let mid = obj
                .get("maskId")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("reorder 缺少 maskId"))?;
            let target = obj
                .get("moveTo")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| anyhow::anyhow!("reorder 缺少整数 moveTo"))? as usize;
            let pos = next
                .layers
                .iter()
                .position(|l| l.id == mid)
                .ok_or_else(|| anyhow::anyhow!("找不到蒙版 maskId={mid}"))?;
            let item = next.layers.remove(pos);
            let dst = target.min(next.layers.len());
            next.layers.insert(dst, item);
            Ok((next, format!("已将蒙版 {mid} 移至第 {} 层", dst + 1), None))
        }
        other => bail!("未知 manage_mask 操作: {other}"),
    }
}

/// Apply composition / geometry tool (`compose`) with lock enforcement.
pub fn apply_compose(recipe: &Recipe, args: &Value, locks: &[String]) -> Result<(Recipe, String)> {
    if locks.iter().any(|l| l == "crop") {
        bail!("裁切与几何构图已锁定");
    }
    let obj = args
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("compose 参数需为对象"))?;
    let mut next = recipe.clone();
    let mut notes = Vec::new();
    if let Some(v) = f32_field(obj, "rotate", -45.0, 45.0)? {
        next.geometry.rotate = v;
        notes.push(format!("拉直 {v:+.1}°"));
    }
    if let Some(tv) = obj.get("turn") {
        let t = tv
            .as_u64()
            .or_else(|| tv.as_f64().filter(|f| f.is_finite() && f.fract() == 0.0 && *f >= 0.0).map(|f| f as u64))
            .ok_or_else(|| anyhow::anyhow!("turn 需为 0..3 的整数"))?;
        if t > 3 {
            bail!("turn 需为 0..3");
        }
        let steps = (t as u8 + 4 - recipe.geometry.turn % 4) % 4;
        rotate_recipe(&mut next, steps);
        notes.push(format!("旋转 {}°", t * 90));
    }
    let prior = next.geometry.clone();
    if let Some(b) = obj.get("flipH").and_then(|v| v.as_bool()) {
        next.geometry.flip_h = b;
        notes.push(if b { "水平翻转" } else { "取消水平翻转" }.into());
    }
    if let Some(b) = obj.get("flipV").and_then(|v| v.as_bool()) {
        next.geometry.flip_v = b;
        notes.push(if b { "垂直翻转" } else { "取消垂直翻转" }.into());
    }
    remap_local_edits(&mut next, &prior);
    if let Some(v) = f32_field(obj, "vertical", -100.0, 100.0)? {
        next.geometry.vertical = v;
        notes.push(format!("垂直透视 {v:+.0}"));
    }
    if let Some(v) = f32_field(obj, "horizontal", -100.0, 100.0)? {
        next.geometry.horizontal = v;
        notes.push(format!("水平透视 {v:+.0}"));
    }
    if let Some(cv) = obj.get("crop") {
        if cv.is_null() {
            next.geometry.crop = None;
            notes.push("重置裁切".into());
        } else {
            let arr = cv
                .as_array()
                .filter(|a| a.len() == 4)
                .ok_or_else(|| anyhow::anyhow!("crop 需为 [x, y, w, h]"))?;
            let x = arr[0].as_f64().unwrap_or(0.0) as f32;
            let y = arr[1].as_f64().unwrap_or(0.0) as f32;
            let w = arr[2].as_f64().unwrap_or(1.0) as f32;
            let h = arr[3].as_f64().unwrap_or(1.0) as f32;
            if x < 0.0 || y < 0.0 || w < 0.05 || h < 0.05 || x + w > 1.001 || y + h > 1.001 {
                bail!("crop 坐标超出 [0,1] 范围");
            }
            next.geometry.crop = Some([x, y, w.min(1.0 - x), h.min(1.0 - y)]);
            notes.push(format!("裁切 {:.0}%×{:.0}%", w * 100.0, h * 100.0));
        }
    }
    if notes.is_empty() {
        bail!("未提供构图调整参数");
    }
    Ok((next, format!("构图: {}", notes.join(" · "))))
}

/// Apply a spot heal/clone addition via AI tool (`heal_spot`).
pub fn apply_heal_spot(
    recipe: &Recipe,
    args: &Value,
    locks: &[String],
) -> Result<(Recipe, String)> {
    if locks.iter().any(|l| l == "layers") {
        bail!("局部蒙版与修复已锁定");
    }
    let obj = args
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("heal_spot 参数需为对象"))?;
    let mut next = recipe.clone();
    if obj.get("clear").and_then(|v| v.as_bool()).unwrap_or(false) {
        next.spots.clear();
        return Ok((next, "已清空全部污点修复".into()));
    }
    if let Some(rm_idx) = obj.get("removeIndex").and_then(|v| v.as_u64()) {
        let i = rm_idx as usize;
        if i >= next.spots.len() {
            bail!("removeIndex {i} 超出当前污点数量 {}", next.spots.len());
        }
        next.spots.remove(i);
        return Ok((next, format!("已移除第 {} 个污点修复", i + 1)));
    }
    let dst = pair_field(obj, "dst")?.ok_or_else(|| anyhow::anyhow!("缺少目标坐标 dst [x, y]"))?;
    let radius = f32_field(obj, "radius", 0.004, 0.25)?.unwrap_or(0.025);
    let src = pair_field(obj, "src")?.unwrap_or_else(|| {
        let sx = if dst[0] + radius * 2.5 <= 0.96 {
            dst[0] + radius * 2.5
        } else {
            (dst[0] - radius * 2.5).max(0.04)
        };
        [sx, dst[1]]
    });
    let feather = f32_field(obj, "feather", 0.0, 100.0)?.unwrap_or(45.0);
    let clone_mode = obj
        .get("clone")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let opacity = f32_field(obj, "opacity", 0.0, 100.0)?.unwrap_or(100.0);
    if next.spots.len() >= 32 {
        bail!("单张照片污点修复数量已达 32 个上限");
    }
    next.spots.push(SpotHeal {
        dst,
        src,
        radius,
        feather,
        clone_mode,
        opacity,
    });
    Ok((
        next,
        format!(
            "{} [{:.2},{:.2}] r={:.3}",
            if clone_mode { "仿制" } else { "修复" },
            dst[0],
            dst[1],
            radius
        ),
    ))
}

/// Merge selected style sections from `source` into `target`, respecting `locks`.
/// Never copies photo-specific crop/spots/masks by default.
pub fn apply_style_from(
    target: &Recipe,
    source: &Recipe,
    include: &[String],
    locks: &[String],
) -> Recipe {
    let mut out = target.clone();
    let has = |k: &str| include.is_empty() || include.iter().any(|s| s == k);
    let locked = |k: &str| locks.iter().any(|l| l == k);
    if has("tone") && !locked("tone") {
        let keep_tex = out.tone.texture;
        let keep_cla = out.tone.clarity;
        let keep_deh = out.tone.dehaze;
        out.tone = source.tone.clone();
        // Keep texture/clarity/dehaze governed strictly by the `detail` section & lock!
        if !has("detail") || locked("detail") {
            out.tone.texture = keep_tex;
            out.tone.clarity = keep_cla;
            out.tone.dehaze = keep_deh;
        }
    }
    if has("whiteBalance") && !locked("whiteBalance") {
        out.wb = source.wb.clone();
    }
    if has("color") && !locked("color") {
        out.color = source.color.clone();
    }
    if has("detail") && !locked("detail") {
        out.detail = source.detail.clone();
        out.tone.texture = source.tone.texture;
        out.tone.clarity = source.tone.clarity;
        out.tone.dehaze = source.tone.dehaze;
    }
    if has("optics") && !locked("optics") {
        out.optics = source.optics.clone();
    }
    if has("effects") && !locked("effects") {
        out.effects = source.effects.clone();
        out.effects.faces = target.effects.faces.clone();
        out.effects.anchors = target.effects.anchors.clone();
        out.effects.skin_shift = target.effects.skin_shift;
    }
    if has("look") && !locked("look") {
        out.look = source.look.clone();
    }
    out
}

#[derive(Debug, Clone)]
pub struct BuiltinPreset {
    pub category: String,
    pub name: String,
    pub subtitle: String,
    pub swatch: [[u8; 3]; 3],
    pub recipe: Recipe,
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn blend_curve(a: &[[f32; 2]], b: &[[f32; 2]], t: f32) -> Vec<[f32; 2]> {
    if t >= 0.999 {
        return b.to_vec();
    }
    if t <= 0.001 {
        return a.to_vec();
    }
    let la = eval_monotone_curve(a);
    let lb = eval_monotone_curve(b);
    [0usize, 32, 64, 96, 128, 160, 192, 224, 255]
        .into_iter()
        .map(|x| {
            let y = lerp_f32(la[x], lb[x], t) * 255.0;
            [x as f32, y.clamp(0.0, 255.0)]
        })
        .collect()
}

fn blend_wheel(a: GradeWheel, b: GradeWheel, t: f32) -> GradeWheel {
    if a.saturation < 0.5 {
        return GradeWheel {
            hue: b.hue,
            saturation: lerp_f32(0.0, b.saturation, t),
            luminance: lerp_f32(a.luminance, b.luminance, t),
        };
    }
    if b.saturation < 0.5 {
        return GradeWheel {
            hue: a.hue,
            saturation: lerp_f32(a.saturation, 0.0, t),
            luminance: lerp_f32(a.luminance, b.luminance, t),
        };
    }
    let mut dh = (b.hue - a.hue) % 360.0;
    if dh > 180.0 {
        dh -= 360.0;
    } else if dh < -180.0 {
        dh += 360.0;
    }
    GradeWheel {
        hue: (a.hue + dh * t).rem_euclid(360.0),
        saturation: lerp_f32(a.saturation, b.saturation, t),
        luminance: lerp_f32(a.luminance, b.luminance, t),
    }
}

fn blend_hsl_band(a: HslBand, b: HslBand, t: f32) -> HslBand {
    HslBand {
        hue: lerp_f32(a.hue, b.hue, t),
        saturation: lerp_f32(a.saturation, b.saturation, t),
        luminance: lerp_f32(a.luminance, b.luminance, t),
    }
}

/// Smoothly blend a preset onto `base` at `amount` (0.0..=1.0), optionally preserving
/// user's carefully tuned Exposure / White Balance and always preserving Geometry, Spots, Inpaint, and Locks.
pub fn blend_preset_recipe(
    base: &Recipe,
    preset: &Recipe,
    amount: f32,
    keep_exposure: bool,
    keep_wb: bool,
    locks: &[String],
) -> Recipe {
    let t = amount.clamp(0.0, 1.0);
    if t <= 0.001 {
        return base.clone();
    }
    let mut cand = base.clone();
    cand.tone = Tone {
        exposure: if keep_exposure {
            base.tone.exposure
        } else {
            lerp_f32(base.tone.exposure, preset.tone.exposure, t)
        },
        contrast: lerp_f32(base.tone.contrast, preset.tone.contrast, t),
        highlights: lerp_f32(base.tone.highlights, preset.tone.highlights, t),
        shadows: lerp_f32(base.tone.shadows, preset.tone.shadows, t),
        whites: lerp_f32(base.tone.whites, preset.tone.whites, t),
        blacks: lerp_f32(base.tone.blacks, preset.tone.blacks, t),
        texture: lerp_f32(base.tone.texture, preset.tone.texture, t),
        clarity: lerp_f32(base.tone.clarity, preset.tone.clarity, t),
        dehaze: lerp_f32(base.tone.dehaze, preset.tone.dehaze, t),
        curve_master: blend_curve(&base.tone.curve_master, &preset.tone.curve_master, t),
        curve_r: blend_curve(&base.tone.curve_r, &preset.tone.curve_r, t),
        curve_g: blend_curve(&base.tone.curve_g, &preset.tone.curve_g, t),
        curve_b: blend_curve(&base.tone.curve_b, &preset.tone.curve_b, t),
    };
    if !keep_wb {
        cand.wb = WhiteBalance {
            temp: lerp_f32(base.wb.temp, preset.wb.temp, t),
            tint: lerp_f32(base.wb.tint, preset.wb.tint, t),
        };
    }
    cand.color = Color {
        vibrance: lerp_f32(base.color.vibrance, preset.color.vibrance, t),
        saturation: lerp_f32(base.color.saturation, preset.color.saturation, t),
        hsl: HslAll {
            red: blend_hsl_band(base.color.hsl.red, preset.color.hsl.red, t),
            orange: blend_hsl_band(base.color.hsl.orange, preset.color.hsl.orange, t),
            yellow: blend_hsl_band(base.color.hsl.yellow, preset.color.hsl.yellow, t),
            green: blend_hsl_band(base.color.hsl.green, preset.color.hsl.green, t),
            aqua: blend_hsl_band(base.color.hsl.aqua, preset.color.hsl.aqua, t),
            blue: blend_hsl_band(base.color.hsl.blue, preset.color.hsl.blue, t),
            purple: blend_hsl_band(base.color.hsl.purple, preset.color.hsl.purple, t),
            magenta: blend_hsl_band(base.color.hsl.magenta, preset.color.hsl.magenta, t),
        },
        grading: ColorGrading {
            shadows: blend_wheel(base.color.grading.shadows, preset.color.grading.shadows, t),
            midtones: blend_wheel(base.color.grading.midtones, preset.color.grading.midtones, t),
            highlights: blend_wheel(base.color.grading.highlights, preset.color.grading.highlights, t),
        },
        calibration: CameraCalibration {
            red_hue: lerp_f32(base.color.calibration.red_hue, preset.color.calibration.red_hue, t),
            red_sat: lerp_f32(base.color.calibration.red_sat, preset.color.calibration.red_sat, t),
            green_hue: lerp_f32(base.color.calibration.green_hue, preset.color.calibration.green_hue, t),
            green_sat: lerp_f32(base.color.calibration.green_sat, preset.color.calibration.green_sat, t),
            blue_hue: lerp_f32(base.color.calibration.blue_hue, preset.color.calibration.blue_hue, t),
            blue_sat: lerp_f32(base.color.calibration.blue_sat, preset.color.calibration.blue_sat, t),
        },
        bw: BlackAndWhite {
            enabled: preset.color.bw.enabled && t > 0.05 || (base.color.bw.enabled && !preset.color.bw.enabled && t < 0.95),
            red: lerp_f32(base.color.bw.red, preset.color.bw.red, t),
            orange: lerp_f32(base.color.bw.orange, preset.color.bw.orange, t),
            yellow: lerp_f32(base.color.bw.yellow, preset.color.bw.yellow, t),
            green: lerp_f32(base.color.bw.green, preset.color.bw.green, t),
            aqua: lerp_f32(base.color.bw.aqua, preset.color.bw.aqua, t),
            blue: lerp_f32(base.color.bw.blue, preset.color.bw.blue, t),
            purple: lerp_f32(base.color.bw.purple, preset.color.bw.purple, t),
            magenta: lerp_f32(base.color.bw.magenta, preset.color.bw.magenta, t),
        },
    };
    cand.detail = Detail {
        sharpening: lerp_f32(base.detail.sharpening, preset.detail.sharpening, t),
        noise_reduction: lerp_f32(base.detail.noise_reduction, preset.detail.noise_reduction, t),
        chroma_nr: lerp_f32(base.detail.chroma_nr, preset.detail.chroma_nr, t),
    };
    cand.effects = Effects {
        vignette: lerp_f32(base.effects.vignette, preset.effects.vignette, t),
        grain: lerp_f32(base.effects.grain, preset.effects.grain, t),
        halation: lerp_f32(base.effects.halation, preset.effects.halation, t),
        orton_glow: lerp_f32(base.effects.orton_glow, preset.effects.orton_glow, t),
        lens_blur: lerp_f32(base.effects.lens_blur, preset.effects.lens_blur, t),
        focus_depth: lerp_f32(base.effects.focus_depth, preset.effects.focus_depth, t),
        depth_haze: lerp_f32(base.effects.depth_haze, preset.effects.depth_haze, t),
        portrait: Portrait {
            skin_smooth: lerp_f32(base.effects.portrait.skin_smooth, preset.effects.portrait.skin_smooth, t),
            pore_keep: lerp_f32(base.effects.portrait.pore_keep, preset.effects.portrait.pore_keep, t),
            blemish: lerp_f32(base.effects.portrait.blemish, preset.effects.portrait.blemish, t),
            dodge_burn: lerp_f32(base.effects.portrait.dodge_burn, preset.effects.portrait.dodge_burn, t),
            shine: lerp_f32(base.effects.portrait.shine, preset.effects.portrait.shine, t),
            skin_even: lerp_f32(base.effects.portrait.skin_even, preset.effects.portrait.skin_even, t),
            redness: lerp_f32(base.effects.portrait.redness, preset.effects.portrait.redness, t),
            skin_light: lerp_f32(base.effects.portrait.skin_light, preset.effects.portrait.skin_light, t),
            under_eye: lerp_f32(base.effects.portrait.under_eye, preset.effects.portrait.under_eye, t),
            eye_enhance: lerp_f32(base.effects.portrait.eye_enhance, preset.effects.portrait.eye_enhance, t),
            sclera: lerp_f32(base.effects.portrait.sclera, preset.effects.portrait.sclera, t),
            teeth_whiten: lerp_f32(base.effects.portrait.teeth_whiten, preset.effects.portrait.teeth_whiten, t),
            fill_light: lerp_f32(base.effects.portrait.fill_light, preset.effects.portrait.fill_light, t),
        },
        smart_denoise: lerp_f32(base.effects.smart_denoise, preset.effects.smart_denoise, t),
        micro_detail: lerp_f32(base.effects.micro_detail, preset.effects.micro_detail, t),
        fabric: lerp_f32(base.effects.fabric, preset.effects.fabric, t),
        faces: base.effects.faces.clone(),
        anchors: base.effects.anchors.clone(),
        skin_shift: base.effects.skin_shift,
    };
    // Preserve photo-specific crop/geometry/layers/spots/inpaint
    cand.stack=base.stack.clone();
    cand.geometry = base.geometry.clone();
    cand.layers = base.layers.clone();
    cand.spots = base.spots.clone();
    cand.inpaint_strokes = base.inpaint_strokes.clone();
    merge_preserving_locks(base, &cand, locks)
}

fn hsl_to_rgb_u8(h_deg: f32, s: f32, l: f32) -> [u8; 3] {
    let h = h_deg.rem_euclid(360.0) / 360.0;
    let s = s.clamp(0.0, 1.0);
    let l = l.clamp(0.0, 1.0);
    if s < 1e-4 {
        let v = (l * 255.0).round() as u8;
        return [v, v, v];
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    let hue2rgb = |mut t: f32| {
        if t < 0.0 { t += 1.0; }
        if t > 1.0 { t -= 1.0; }
        if t < 1.0 / 6.0 { p + (q - p) * 6.0 * t }
        else if t < 0.5 { q }
        else if t < 2.0 / 3.0 { p + (q - p) * (2.0 / 3.0 - t) * 6.0 }
        else { p }
    };
    [
        (hue2rgb(h + 1.0 / 3.0) * 255.0).round() as u8,
        (hue2rgb(h) * 255.0).round() as u8,
        (hue2rgb(h - 1.0 / 3.0) * 255.0).round() as u8,
    ]
}

/// Derive a 3-swatch color mood bar `[shadow, midtone, highlight]` from any custom/imported Recipe.
pub fn compute_recipe_swatch(r: &Recipe) -> [[u8; 3]; 3] {
    if r.color.bw.enabled {
        let lift = ((r.tone.blacks + 30.0) * 0.45).clamp(18.0, 62.0) as u8;
        let mid = (124.0 + r.tone.exposure * 24.0).clamp(90.0, 165.0) as u8;
        let hi = (224.0 + r.tone.whites * 0.3).clamp(190.0, 245.0) as u8;
        return [[lift, lift, lift], [mid, mid, mid], [hi, hi, hi]];
    }
    let warm_shift = ((r.wb.temp - 5500.0) / 1400.0).clamp(-1.0, 1.0);
    let sh = if r.color.grading.shadows.saturation > 4.0 {
        hsl_to_rgb_u8(r.color.grading.shadows.hue, (r.color.grading.shadows.saturation / 75.0).clamp(0.18, 0.55), 0.27)
    } else if warm_shift < -0.15 {
        [48, 66, 86]
    } else if warm_shift > 0.15 {
        [72, 60, 50]
    } else {
        [54, 62, 68]
    };
    let mid_hue = if r.color.grading.midtones.saturation > 4.0 {
        r.color.grading.midtones.hue
    } else if warm_shift >= 0.0 {
        32.0 - r.color.calibration.green_hue * 0.3
    } else {
        205.0 + r.color.calibration.blue_hue * 0.4
    };
    let mid_sat = (0.24 + (r.color.vibrance + r.color.saturation) * 0.004 + warm_shift.abs() * 0.2).clamp(0.10, 0.58);
    let mid = hsl_to_rgb_u8(mid_hue, mid_sat, 0.52);
    let hi = if r.color.grading.highlights.saturation > 4.0 {
        hsl_to_rgb_u8(r.color.grading.highlights.hue, (r.color.grading.highlights.saturation / 65.0).clamp(0.18, 0.62), 0.78)
    } else if r.effects.halation > 15.0 {
        [232, 168, 146]
    } else if warm_shift > 0.1 {
        [234, 212, 178]
    } else {
        [208, 222, 232]
    };
    [sh, mid, hi]
}

/// Parse an Adobe Lightroom / Camera Raw `.xmp` preset file directly into a native editable `Recipe`!
pub fn parse_lightroom_xmp(xml: &str, fallback_name: &str) -> Result<(String, Recipe)> {
    let mut r = Recipe::default();
    let mut matched = 0usize;

    let find_attr = |key: &str| -> Option<String> {
        let pat1 = format!("crs:{key}=\"");
        if let Some(i) = xml.find(&pat1) {
            let rest = &xml[i + pat1.len()..];
            if let Some(end) = rest.find('"') {
                return Some(rest[..end].trim().to_string());
            }
        }
        let pat2 = format!("<crs:{key}>");
        if let Some(i) = xml.find(&pat2) {
            let rest = &xml[i + pat2.len()..];
            if let Some(end) = rest.find('<') {
                return Some(rest[..end].trim().to_string());
            }
        }
        None
    };
    let mut get_f = |key: &str| -> Option<f32> {
        let v = find_attr(key)?.trim_start_matches('+').parse::<f32>().ok()?;
        if v.is_finite() {
            matched += 1;
            Some(v)
        } else {
            None
        }
    };

    // Extract title from <crs:Name><rdf:Alt><rdf:li ...>Name</rdf:li> or <dc:title>
    let extract_title = || -> Option<String> {
        for tag in ["<crs:Name>", "<dc:title>"] {
            if let Some(i) = xml.find(tag) {
                let rest = &xml[i..];
                if let Some(li) = rest.find("<rdf:li") {
                    let after_li = &rest[li..];
                    if let Some(gt) = after_li.find('>') {
                        let inner = &after_li[gt + 1..];
                        if let Some(end) = inner.find("</rdf:li>") {
                            let s = inner[..end].trim();
                            if !s.is_empty() {
                                return Some(s.to_string());
                            }
                        }
                    }
                }
            }
        }
        find_attr("Name").filter(|s| !s.is_empty())
    };
    let unescape_xml = |s: &str| -> String {
        s.replace("&amp;", "&")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
    };
    let name = unescape_xml(&extract_title().unwrap_or_else(|| fallback_name.to_string()));

    if let Some(v) = get_f("Exposure2012").or_else(|| get_f("Exposure")) { r.tone.exposure = v.clamp(-5.0, 5.0); }
    if let Some(v) = get_f("Contrast2012").or_else(|| get_f("Contrast")) { r.tone.contrast = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Highlights2012") { r.tone.highlights = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Shadows2012") { r.tone.shadows = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Whites2012") { r.tone.whites = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Blacks2012") { r.tone.blacks = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Texture") { r.tone.texture = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Clarity2012").or_else(|| get_f("Clarity")) { r.tone.clarity = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Dehaze") { r.tone.dehaze = v.clamp(-100.0, 100.0); }

    if let Some(v) = get_f("Temperature") {
        if v >= 2000.0 {
            r.wb.temp = v.clamp(2000.0, 15000.0);
        } else {
            // Incremental relative temperature (-100..100)
            r.wb.temp = (5500.0 + v * 28.0).clamp(2400.0, 11000.0);
        }
    } else if let Some(v) = get_f("IncrementalTemperature") {
        r.wb.temp = (5500.0 + v * 28.0).clamp(2400.0, 11000.0);
    }
    if let Some(v) = get_f("Tint").or_else(|| get_f("IncrementalTint")) {
        r.wb.tint = v.clamp(-150.0, 150.0);
    }

    if let Some(v) = get_f("Vibrance") { r.color.vibrance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("Saturation") { r.color.saturation = v.clamp(-100.0, 100.0); }

    // 8-band HSL
    if let Some(v) = get_f("HueAdjustmentRed") { r.color.hsl.red.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentOrange") { r.color.hsl.orange.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentYellow") { r.color.hsl.yellow.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentGreen") { r.color.hsl.green.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentAqua") { r.color.hsl.aqua.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentBlue") { r.color.hsl.blue.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentPurple") { r.color.hsl.purple.hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("HueAdjustmentMagenta") { r.color.hsl.magenta.hue = v.clamp(-100.0, 100.0); }

    if let Some(v) = get_f("SaturationAdjustmentRed") { r.color.hsl.red.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentOrange") { r.color.hsl.orange.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentYellow") { r.color.hsl.yellow.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentGreen") { r.color.hsl.green.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentAqua") { r.color.hsl.aqua.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentBlue") { r.color.hsl.blue.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentPurple") { r.color.hsl.purple.saturation = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("SaturationAdjustmentMagenta") { r.color.hsl.magenta.saturation = v.clamp(-100.0, 100.0); }

    if let Some(v) = get_f("LuminanceAdjustmentRed") { r.color.hsl.red.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentOrange") { r.color.hsl.orange.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentYellow") { r.color.hsl.yellow.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentGreen") { r.color.hsl.green.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentAqua") { r.color.hsl.aqua.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentBlue") { r.color.hsl.blue.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentPurple") { r.color.hsl.purple.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LuminanceAdjustmentMagenta") { r.color.hsl.magenta.luminance = v.clamp(-100.0, 100.0); }

    // Camera Calibration
    if let Some(v) = get_f("RedHue") { r.color.calibration.red_hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("RedSaturation") { r.color.calibration.red_sat = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GreenHue") { r.color.calibration.green_hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GreenSaturation") { r.color.calibration.green_sat = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("BlueHue") { r.color.calibration.blue_hue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("BlueSaturation") { r.color.calibration.blue_sat = v.clamp(-100.0, 100.0); }

    // 3-way Color Grading / Legacy Split Toning
    if let Some(v) = get_f("ColorGradeShadowHue").or_else(|| get_f("SplitToningShadowHue")) { r.color.grading.shadows.hue = v.rem_euclid(360.0); }
    if let Some(v) = get_f("ColorGradeShadowSat").or_else(|| get_f("SplitToningShadowSaturation")) { r.color.grading.shadows.saturation = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("ColorGradeShadowLum") { r.color.grading.shadows.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("ColorGradeMidtoneHue") { r.color.grading.midtones.hue = v.rem_euclid(360.0); }
    if let Some(v) = get_f("ColorGradeMidtoneSat") { r.color.grading.midtones.saturation = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("ColorGradeMidtoneLum") { r.color.grading.midtones.luminance = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("ColorGradeHighlightHue").or_else(|| get_f("SplitToningHighlightHue")) { r.color.grading.highlights.hue = v.rem_euclid(360.0); }
    if let Some(v) = get_f("ColorGradeHighlightSat").or_else(|| get_f("SplitToningHighlightSaturation")) { r.color.grading.highlights.saturation = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("ColorGradeHighlightLum") { r.color.grading.highlights.luminance = v.clamp(-100.0, 100.0); }
    if r.color.grading.midtones.saturation < 0.5 {
        if let (Some(gh), Some(gs)) = (get_f("ColorGradeGlobalHue"), get_f("ColorGradeGlobalSat")) {
            if gs > 0.5 {
                r.color.grading.midtones.hue = gh.rem_euclid(360.0);
                r.color.grading.midtones.saturation = (gs * 0.7).clamp(0.0, 100.0);
            }
        }
    }

    // B&W channels
    if let Some(v) = get_f("GrayMixerRed") { r.color.bw.red = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerOrange") { r.color.bw.orange = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerYellow") { r.color.bw.yellow = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerGreen") { r.color.bw.green = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerAqua") { r.color.bw.aqua = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerBlue") { r.color.bw.blue = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerPurple") { r.color.bw.purple = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("GrayMixerMagenta") { r.color.bw.magenta = v.clamp(-100.0, 100.0); }

    // Detail & Effects
    if let Some(v) = get_f("Sharpness") { r.detail.sharpening = (v * 0.7).clamp(0.0, 100.0); }
    if let Some(v) = get_f("LuminanceSmoothing") { r.detail.noise_reduction = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("ColorNoiseReduction") { r.detail.chroma_nr = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("GrainAmount") { r.effects.grain = v.clamp(0.0, 100.0); }
    if let Some(v) = get_f("PostCropVignetteAmount") { r.effects.vignette = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("VignetteAmount") { r.optics.lens_vignette = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("LensManualDistortionAmount") { r.optics.distortion = v.clamp(-100.0, 100.0); }
    if let Some(v) = get_f("DefringePurpleAmount") { r.optics.defringe = (v * 5.0).clamp(0.0, 100.0); }
    if find_attr("ConvertToGrayscale").is_some_and(|s| s.eq_ignore_ascii_case("true"))
        || find_attr("Treatment").is_some_and(|s| {
            let low = s.to_lowercase();
            low.contains("monochrome") || low.contains("black")
        })
    {
        r.color.bw.enabled = true;
        matched += 1;
    }

    // Tone Curves (<crs:ToneCurvePV2012> etc.)
    let parse_curve_tag = |tag: &str| -> Option<Vec<[f32; 2]>> {
        let open = format!("<crs:{tag}>");
        let close = format!("</crs:{tag}>");
        let s = xml.find(&open)?;
        let e = xml[s..].find(&close)?;
        let block = &xml[s + open.len()..s + e];
        let mut pts = Vec::new();
        let mut rest = block;
        while let Some(li) = rest.find("<rdf:li>") {
            let after = &rest[li + 8..];
            let Some(end) = after.find("</rdf:li>") else { break };
            let pair = after[..end].trim();
            if let Some((xs, ys)) = pair.split_once(',') {
                if let (Ok(x), Ok(y)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>()) {
                    pts.push([x.clamp(0.0, 255.0), y.clamp(0.0, 255.0)]);
                }
            }
            rest = &after[end + 9..];
        }
        if pts.len() >= 2 { Some(pts) } else { None }
    };
    let cm = parse_curve_tag("ToneCurvePV2012");
    let cr = parse_curve_tag("ToneCurvePV2012Red");
    let cg = parse_curve_tag("ToneCurvePV2012Green");
    let cb = parse_curve_tag("ToneCurvePV2012Blue");
    if let Some(c) = &cm {
        r.tone.curve_master = c.clone();
        matched += 1;
    }
    // Avoid doubling contrast when an XMP file duplicates ToneCurvePV2012 verbatim into R/G/B!
    let duplicated_master = cm.is_some() && cr == cm && cg == cm && cb == cm;
    if !duplicated_master {
        if let Some(c) = cr { r.tone.curve_r = c; matched += 1; }
        if let Some(c) = cg { r.tone.curve_g = c; matched += 1; }
        if let Some(c) = cb { r.tone.curve_b = c; matched += 1; }
    }

    if matched == 0 {
        bail!("未在该 .xmp 文件中识别到有效的 Lightroom / ACR 调色参数");
    }
    Ok((name, r))
}

#[derive(Deserialize)]
struct PackedXmpPreset {
    c: String,
    n: String,
    s: String,
    x: String,
}

/// 120 Built-in presets: 32 hand-crafted brand/camera recipes + 88 curated MIT-licensed Lightroom `.xmp` presets
/// (EmulsionPresets & lrpresets), parsed once and cached in memory via `OnceLock`.
pub fn builtin_presets() -> &'static [BuiltinPreset] {
    static CACHE: std::sync::OnceLock<Vec<BuiltinPreset>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        let mut out = Vec::with_capacity(128);
        let mut push = |category: &str, name: &str, subtitle: &str, swatch: [[u8; 3]; 3], recipe: Recipe| {
            out.push(BuiltinPreset {
                category: category.into(),
                name: name.into(),
                subtitle: subtitle.into(),
                swatch,
                recipe,
            });
        };

    // ==================== 1. 富士胶片 (Fujifilm Simulations) ====================
    {
        let mut r = Recipe::default();
        r.tone.contrast = 16.0; r.tone.highlights = -26.0; r.tone.shadows = -8.0; r.tone.blacks = 6.0;
        r.tone.curve_master = vec![[0.0, 6.0], [64.0, 56.0], [128.0, 128.0], [192.0, 198.0], [255.0, 248.0]];
        r.wb.temp = 5400.0; r.wb.tint = -2.0;
        r.color.vibrance = -10.0; r.color.saturation = -8.0;
        r.color.calibration = CameraCalibration { red_hue: 6.0, red_sat: -8.0, green_hue: 16.0, green_sat: -12.0, blue_hue: -18.0, blue_sat: -10.0 };
        r.color.hsl.blue = HslBand { hue: -14.0, saturation: -22.0, luminance: -6.0 };
        r.color.hsl.green = HslBand { hue: 14.0, saturation: -24.0, luminance: -4.0 };
        r.color.hsl.red = HslBand { hue: 6.0, saturation: -10.0, luminance: -2.0 };
        r.color.grading.shadows = GradeWheel { hue: 202.0, saturation: 14.0, luminance: -2.0 };
        r.color.grading.highlights = GradeWheel { hue: 44.0, saturation: 8.0, luminance: 0.0 };
        r.effects.grain = 12.0;
        push("富士", "Classic Chrome", "经典正片 · 青暗克制纪实", [[42, 62, 74], [126, 132, 128], [224, 218, 204]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 26.0; r.tone.highlights = -22.0; r.tone.shadows = -14.0; r.tone.whites = 8.0; r.tone.blacks = 8.0;
        r.tone.curve_master = vec![[0.0, 10.0], [64.0, 50.0], [128.0, 126.0], [192.0, 202.0], [255.0, 246.0]];
        r.wb.temp = 5650.0; r.wb.tint = 6.0;
        r.color.vibrance = 6.0; r.color.saturation = -6.0;
        r.color.calibration = CameraCalibration { red_hue: 12.0, red_sat: 8.0, green_hue: 22.0, green_sat: -16.0, blue_hue: -14.0, blue_sat: 6.0 };
        r.color.hsl.red = HslBand { hue: 10.0, saturation: 8.0, luminance: -6.0 };
        r.color.hsl.orange = HslBand { hue: -4.0, saturation: 4.0, luminance: 4.0 };
        r.color.hsl.green = HslBand { hue: 26.0, saturation: -30.0, luminance: -12.0 };
        r.color.hsl.blue = HslBand { hue: -12.0, saturation: -14.0, luminance: -10.0 };
        r.color.grading.shadows = GradeWheel { hue: 178.0, saturation: 18.0, luminance: -4.0 };
        r.color.grading.highlights = GradeWheel { hue: 28.0, saturation: 16.0, luminance: 2.0 };
        r.effects.grain = 18.0; r.effects.halation = 14.0;
        push("富士", "Classic Neg", "经典负片 · 红棕胶片反差", [[38, 66, 62], [154, 108, 86], [234, 206, 178]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 12.0; r.tone.highlights = -30.0; r.tone.shadows = 14.0; r.tone.blacks = 10.0;
        r.wb.temp = 6150.0; r.wb.tint = 6.0;
        r.color.vibrance = 10.0; r.color.saturation = -4.0;
        r.color.calibration = CameraCalibration { red_hue: 10.0, red_sat: 12.0, green_hue: 10.0, green_sat: -8.0, blue_hue: -10.0, blue_sat: -8.0 };
        r.color.hsl.orange = HslBand { hue: 6.0, saturation: 8.0, luminance: 8.0 };
        r.color.hsl.yellow = HslBand { hue: -10.0, saturation: 6.0, luminance: 4.0 };
        r.color.grading.shadows = GradeWheel { hue: 195.0, saturation: 10.0, luminance: 0.0 };
        r.color.grading.highlights = GradeWheel { hue: 38.0, saturation: 24.0, luminance: 4.0 };
        r.effects.halation = 18.0; r.effects.grain = 14.0;
        push("富士", "Nostalgic Neg", "怀旧负片 · 琥珀高光暖调", [[58, 64, 68], [176, 134, 96], [242, 208, 154]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.22; r.tone.contrast = -8.0; r.tone.highlights = -26.0; r.tone.shadows = 28.0; r.tone.clarity = -6.0;
        r.wb.temp = 5150.0; r.wb.tint = -5.0;
        r.color.vibrance = 12.0;
        r.color.calibration = CameraCalibration { red_hue: -4.0, red_sat: 4.0, green_hue: 16.0, green_sat: -14.0, blue_hue: -18.0, blue_sat: 16.0 };
        r.color.hsl.green = HslBand { hue: 14.0, saturation: -18.0, luminance: 10.0 };
        r.color.hsl.blue = HslBand { hue: -10.0, saturation: 6.0, luminance: 8.0 };
        r.color.grading.shadows = GradeWheel { hue: 196.0, saturation: 18.0, luminance: 5.0 };
        r.effects.orton_glow = 16.0;
        push("富士", "NC 日系空气", "低反差青调 · 氧气通透感", [[72, 108, 122], [148, 186, 192], [234, 240, 242]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 24.0; r.tone.highlights = -20.0; r.tone.shadows = 6.0; r.tone.whites = 10.0; r.tone.blacks = -10.0;
        r.tone.clarity = 14.0; r.tone.dehaze = 12.0;
        r.wb.temp = 5550.0; r.wb.tint = 8.0;
        r.color.vibrance = 28.0; r.color.saturation = 14.0;
        r.color.calibration = CameraCalibration { red_hue: -6.0, red_sat: 16.0, green_hue: 8.0, green_sat: 18.0, blue_hue: -8.0, blue_sat: 18.0 };
        r.color.hsl.green = HslBand { hue: 6.0, saturation: 14.0, luminance: -6.0 };
        r.color.hsl.blue = HslBand { hue: -4.0, saturation: 16.0, luminance: -12.0 };
        r.detail.sharpening = 34.0;
        push("富士", "Velvia 50", "反转艳彩 · 浓郁风光胶片", [[30, 56, 72], [68, 154, 112], [228, 152, 118]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 10.0; r.tone.highlights = -16.0; r.tone.shadows = 12.0; r.tone.clarity = 6.0;
        r.wb.temp = 5500.0; r.wb.tint = 2.0;
        r.color.vibrance = 12.0;
        r.color.calibration = CameraCalibration { red_hue: 2.0, red_sat: 4.0, green_hue: 4.0, green_sat: 2.0, blue_hue: -4.0, blue_sat: 6.0 };
        r.detail.sharpening = 24.0;
        push("富士", "Provia 100F", "标准正片 · 忠实自然色彩", [[46, 56, 66], [116, 146, 134], [226, 224, 218]], r);
    }

    // ==================== 2. 柯达与电影 (Kodak & Cinema) ====================
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.16; r.tone.contrast = -10.0; r.tone.highlights = -32.0; r.tone.shadows = 24.0;
        r.tone.texture = -4.0; r.tone.clarity = -10.0;
        r.tone.curve_master = vec![[0.0, 14.0], [64.0, 68.0], [128.0, 132.0], [192.0, 198.0], [255.0, 250.0]];
        r.wb.temp = 5850.0; r.wb.tint = 4.0;
        r.color.vibrance = 10.0; r.color.saturation = -4.0;
        r.color.calibration = CameraCalibration { red_hue: 6.0, red_sat: -4.0, green_hue: 16.0, green_sat: -10.0, blue_hue: -12.0, blue_sat: -12.0 };
        r.color.hsl.orange = HslBand { hue: 4.0, saturation: -4.0, luminance: 10.0 };
        r.color.hsl.yellow = HslBand { hue: 14.0, saturation: -12.0, luminance: 8.0 };
        r.color.hsl.green = HslBand { hue: 26.0, saturation: -28.0, luminance: 8.0 };
        r.color.hsl.blue = HslBand { hue: -6.0, saturation: -18.0, luminance: 8.0 };
        r.color.grading.highlights = GradeWheel { hue: 40.0, saturation: 14.0, luminance: 2.0 };
        r.effects.grain = 14.0; r.effects.halation = 10.0;
        push("柯达/电影", "Kodak Portra 400", "奶油暖肤 · 柔榄绿轻雾黑", [[64, 72, 62], [198, 162, 134], [244, 224, 194]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 14.0; r.tone.highlights = -28.0; r.tone.shadows = 16.0; r.tone.blacks = 8.0;
        r.wb.temp = 6100.0; r.wb.tint = 6.0;
        r.color.vibrance = 16.0;
        r.color.calibration = CameraCalibration { red_hue: 8.0, red_sat: 8.0, green_hue: 12.0, green_sat: -6.0, blue_hue: -14.0, blue_sat: 10.0 };
        r.color.hsl.orange = HslBand { hue: -2.0, saturation: 6.0, luminance: 6.0 };
        r.color.hsl.green = HslBand { hue: 18.0, saturation: -18.0, luminance: -6.0 };
        r.color.grading.shadows = GradeWheel { hue: 205.0, saturation: 14.0, luminance: -2.0 };
        r.color.grading.highlights = GradeWheel { hue: 36.0, saturation: 20.0, luminance: 2.0 };
        r.effects.halation = 24.0; r.effects.grain = 24.0;
        push("柯达/电影", "Kodak Portra 800", "浓郁暖黄 · 室内故事胶片", [[50, 62, 74], [194, 146, 102], [246, 214, 162]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 16.0; r.tone.highlights = -24.0; r.tone.shadows = 14.0; r.tone.blacks = 10.0;
        r.tone.curve_master = vec![[0.0, 12.0], [64.0, 60.0], [128.0, 130.0], [192.0, 200.0], [255.0, 248.0]];
        r.wb.temp = 6250.0; r.wb.tint = 2.0;
        r.color.vibrance = 14.0;
        r.color.calibration = CameraCalibration { red_hue: 10.0, red_sat: 10.0, green_hue: 16.0, green_sat: -4.0, blue_hue: -16.0, blue_sat: 8.0 };
        r.color.hsl.yellow = HslBand { hue: -8.0, saturation: 12.0, luminance: 6.0 };
        r.color.hsl.blue = HslBand { hue: -14.0, saturation: -10.0, luminance: -6.0 };
        r.color.grading.shadows = GradeWheel { hue: 186.0, saturation: 12.0, luminance: -2.0 };
        r.color.grading.highlights = GradeWheel { hue: 44.0, saturation: 22.0, luminance: 4.0 };
        r.effects.halation = 20.0; r.effects.grain = 20.0;
        push("柯达/电影", "Kodak Gold 200", "复古金阳 · 温暖童年胶卷", [[62, 66, 56], [208, 166, 98], [248, 224, 158]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 20.0; r.tone.highlights = -22.0; r.tone.shadows = 10.0; r.tone.clarity = 12.0;
        r.wb.temp = 5700.0; r.wb.tint = 4.0;
        r.color.vibrance = 24.0; r.color.saturation = 10.0;
        r.color.calibration = CameraCalibration { red_hue: -4.0, red_sat: 18.0, green_hue: 6.0, green_sat: 6.0, blue_hue: -12.0, blue_sat: 16.0 };
        r.color.hsl.red = HslBand { hue: -4.0, saturation: 16.0, luminance: -4.0 };
        r.color.hsl.blue = HslBand { hue: -8.0, saturation: 14.0, luminance: -10.0 };
        r.detail.sharpening = 32.0; r.effects.grain = 10.0;
        push("柯达/电影", "Kodak Ektar 100", "锐利高饱 · 鲜明红蓝旅拍", [[36, 62, 92], [198, 92, 74], [238, 198, 148]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = -0.15; r.tone.contrast = 18.0; r.tone.highlights = -24.0; r.tone.shadows = -8.0; r.tone.clarity = 10.0;
        r.wb.temp = 4100.0; r.wb.tint = 4.0;
        r.color.vibrance = 16.0;
        r.color.calibration = CameraCalibration { red_hue: -10.0, red_sat: 12.0, green_hue: -18.0, green_sat: -12.0, blue_hue: 22.0, blue_sat: 12.0 };
        r.color.hsl.red = HslBand { hue: -8.0, saturation: 22.0, luminance: 0.0 };
        r.color.hsl.green = HslBand { hue: 10.0, saturation: -55.0, luminance: -30.0 };
        r.color.hsl.blue = HslBand { hue: -14.0, saturation: 16.0, luminance: -8.0 };
        r.color.grading.shadows = GradeWheel { hue: 198.0, saturation: 26.0, luminance: -6.0 };
        r.color.grading.highlights = GradeWheel { hue: 26.0, saturation: 16.0, luminance: 4.0 };
        r.effects.halation = 44.0; r.effects.grain = 34.0; r.effects.vignette = -18.0;
        r.detail.chroma_nr = 32.0;
        push("柯达/电影", "CineStill 800T", "钨丝青暗 · 霓虹电影红晕", [[26, 68, 86], [76, 114, 130], [238, 118, 96]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 24.0; r.tone.highlights = -28.0; r.tone.shadows = 10.0; r.tone.blacks = -6.0;
        r.tone.curve_master = vec![[0.0, 8.0], [64.0, 52.0], [128.0, 128.0], [192.0, 204.0], [255.0, 248.0]];
        r.wb.temp = 5300.0; r.wb.tint = 2.0;
        r.color.vibrance = 14.0;
        r.color.calibration = CameraCalibration { red_hue: 18.0, red_sat: 10.0, green_hue: 14.0, green_sat: -10.0, blue_hue: -28.0, blue_sat: 24.0 };
        r.color.grading.shadows = GradeWheel { hue: 204.0, saturation: 24.0, luminance: -4.0 };
        r.color.grading.highlights = GradeWheel { hue: 34.0, saturation: 20.0, luminance: 2.0 };
        r.effects.halation = 18.0; r.effects.grain = 16.0; r.effects.vignette = -14.0;
        push("柯达/电影", "Kodak 2383 青橙", "好莱坞院线 · 青暗橙高", [[28, 66, 84], [144, 124, 108], [238, 186, 134]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 18.0; r.tone.highlights = -26.0; r.tone.shadows = 12.0; r.tone.blacks = 12.0;
        r.tone.curve_master = vec![[0.0, 14.0], [64.0, 56.0], [128.0, 124.0], [192.0, 198.0], [255.0, 242.0]];
        r.wb.temp = 5450.0; r.wb.tint = -18.0;
        r.color.vibrance = 10.0; r.color.saturation = -8.0;
        r.color.calibration = CameraCalibration { red_hue: 8.0, red_sat: 12.0, green_hue: -14.0, green_sat: 8.0, blue_hue: -16.0, blue_sat: -8.0 };
        r.color.grading.shadows = GradeWheel { hue: 152.0, saturation: 28.0, luminance: -6.0 };
        r.color.grading.highlights = GradeWheel { hue: 44.0, saturation: 24.0, luminance: 2.0 };
        r.effects.halation = 28.0; r.effects.grain = 26.0; r.effects.vignette = -20.0;
        push("柯达/电影", "港风绿调胶片", "王家卫氛围 · 暗绿琥珀灯", [[30, 68, 52], [118, 132, 92], [234, 196, 132]], r);
    }

    // ==================== 3. 经典相机色彩 (Camera Color Science) ====================
    {
        let mut r = Recipe::default();
        r.tone.contrast = 28.0; r.tone.highlights = -18.0; r.tone.shadows = -12.0; r.tone.blacks = -10.0;
        r.tone.clarity = 16.0; r.tone.dehaze = 10.0;
        r.wb.temp = 5350.0; r.wb.tint = 2.0;
        r.color.vibrance = 16.0; r.color.saturation = 8.0;
        r.color.calibration = CameraCalibration { red_hue: 4.0, red_sat: 10.0, green_hue: 10.0, green_sat: -6.0, blue_hue: -14.0, blue_sat: 16.0 };
        r.color.hsl.blue = HslBand { hue: -10.0, saturation: 12.0, luminance: -14.0 };
        r.color.grading.shadows = GradeWheel { hue: 212.0, saturation: 14.0, luminance: -6.0 };
        r.effects.vignette = -24.0; r.effects.grain = 14.0;
        push("经典相机", "理光 GR 正片", "Positive Film · 硬朗街头暗角", [[32, 42, 54], [112, 128, 136], [224, 212, 196]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 22.0; r.tone.highlights = -24.0; r.tone.shadows = -10.0; r.tone.blacks = -14.0;
        r.tone.texture = 12.0; r.tone.clarity = 16.0;
        r.wb.temp = 5600.0; r.wb.tint = 4.0;
        r.color.vibrance = 14.0; r.color.saturation = 4.0;
        r.color.calibration = CameraCalibration { red_hue: -4.0, red_sat: 14.0, green_hue: 8.0, green_sat: -6.0, blue_hue: -8.0, blue_sat: 12.0 };
        r.color.hsl.red = HslBand { hue: -4.0, saturation: 12.0, luminance: -10.0 };
        r.color.hsl.blue = HslBand { hue: -6.0, saturation: 10.0, luminance: -16.0 };
        r.detail.sharpening = 30.0; r.effects.vignette = -18.0;
        push("经典相机", "徕卡德味浓彩", "Leica Vivid · 深邃油润微反差", [[28, 34, 42], [142, 86, 76], [222, 208, 192]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 10.0; r.tone.highlights = -28.0; r.tone.shadows = 18.0; r.tone.clarity = 6.0;
        r.wb.temp = 5500.0; r.wb.tint = 2.0;
        r.color.vibrance = 12.0;
        r.color.calibration = CameraCalibration { red_hue: 4.0, red_sat: 2.0, green_hue: 10.0, green_sat: -8.0, blue_hue: -6.0, blue_sat: 4.0 };
        r.color.hsl.orange = HslBand { hue: 2.0, saturation: -4.0, luminance: 6.0 };
        r.color.hsl.green = HslBand { hue: 8.0, saturation: -12.0, luminance: 2.0 };
        r.color.hsl.blue = HslBand { hue: -6.0, saturation: -4.0, luminance: -6.0 };
        r.detail.sharpening = 26.0;
        push("经典相机", "哈苏自然色彩", "HNCS · 丝滑阶调精准肤色", [[48, 56, 64], [156, 138, 124], [234, 228, 220]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.14; r.tone.contrast = 8.0; r.tone.highlights = -20.0; r.tone.shadows = 20.0;
        r.wb.temp = 5550.0; r.wb.tint = 10.0;
        r.color.vibrance = 10.0;
        r.color.hsl.red = HslBand { hue: 4.0, saturation: 4.0, luminance: 6.0 };
        r.color.hsl.orange = HslBand { hue: -4.0, saturation: -6.0, luminance: 12.0 };
        r.color.hsl.yellow = HslBand { hue: -8.0, saturation: -14.0, luminance: 6.0 };
        push("经典相机", "佳能清透人像", "白里透粉 · 明亮自然直出", [[64, 62, 68], [208, 170, 162], [246, 236, 232]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 14.0; r.tone.highlights = -20.0; r.tone.shadows = 14.0; r.tone.dehaze = 8.0;
        r.wb.temp = 5100.0; r.wb.tint = -6.0;
        r.color.vibrance = 16.0;
        r.color.calibration = CameraCalibration { red_hue: -4.0, red_sat: 0.0, green_hue: 12.0, green_sat: 6.0, blue_hue: -10.0, blue_sat: 14.0 };
        r.color.hsl.green = HslBand { hue: 10.0, saturation: 6.0, luminance: 2.0 };
        r.color.hsl.aqua = HslBand { hue: -6.0, saturation: 12.0, luminance: 4.0 };
        r.color.grading.shadows = GradeWheel { hue: 200.0, saturation: 12.0, luminance: 0.0 };
        push("经典相机", "宾得清冽蓝绿", "通透冷翠 · 清爽自然空气", [[42, 72, 82], [96, 152, 146], [218, 234, 238]], r);
    }

    // ==================== 4. 人像精修 (Portrait Editorial) ====================
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.14; r.tone.contrast = 12.0; r.tone.highlights = -24.0; r.tone.shadows = 20.0; r.tone.clarity = -4.0;
        r.wb.temp = 5450.0; r.wb.tint = 8.0;
        r.color.vibrance = 10.0;
        r.color.hsl.orange = HslBand { hue: -2.0, saturation: -4.0, luminance: 10.0 };
        r.color.hsl.yellow = HslBand { hue: -10.0, saturation: -18.0, luminance: 4.0 };
        r.effects.portrait.skin_smooth = 22.0; r.effects.portrait.eye_enhance = 16.0; r.effects.portrait.teeth_whiten = 14.0;
        r.effects.vignette = -10.0;
        push("人像", "杂志棚拍精修", "通透奶油肤 · 保毛孔眼神光", [[58, 56, 60], [206, 170, 152], [244, 236, 228]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.28; r.tone.contrast = -12.0; r.tone.highlights = -30.0; r.tone.shadows = 32.0; r.tone.clarity = -8.0;
        r.wb.temp = 5200.0; r.wb.tint = -2.0;
        r.color.vibrance = 8.0; r.color.saturation = -8.0;
        r.color.hsl.orange = HslBand { hue: 0.0, saturation: -8.0, luminance: 14.0 };
        r.color.hsl.green = HslBand { hue: 18.0, saturation: -24.0, luminance: 12.0 };
        r.color.grading.shadows = GradeWheel { hue: 188.0, saturation: 14.0, luminance: 8.0 };
        r.effects.portrait.skin_smooth = 18.0; r.effects.orton_glow = 18.0;
        push("人像", "日系森女清透", "轻盈高调 · 柔青绿氧气感", [[82, 108, 102], [178, 198, 184], [242, 244, 240]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = 0.18; r.tone.contrast = 8.0; r.tone.highlights = -42.0; r.tone.shadows = 38.0; r.tone.clarity = -6.0;
        r.wb.temp = 6150.0; r.wb.tint = 8.0;
        r.color.vibrance = 14.0;
        r.color.hsl.orange = HslBand { hue: 2.0, saturation: 4.0, luminance: 8.0 };
        r.color.grading.highlights = GradeWheel { hue: 38.0, saturation: 24.0, luminance: 4.0 };
        r.effects.orton_glow = 22.0; r.effects.halation = 20.0; r.effects.portrait.skin_smooth = 16.0;
        push("人像", "逆光黄金人像", "提暗保高光 · 暖金柔光晕", [[70, 56, 46], [208, 162, 118], [250, 224, 170]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = -8.0; r.tone.highlights = -24.0; r.tone.shadows = 22.0; r.tone.blacks = 14.0;
        r.tone.curve_master = vec![[0.0, 18.0], [64.0, 68.0], [128.0, 130.0], [192.0, 194.0], [255.0, 244.0]];
        r.wb.temp = 5400.0; r.wb.tint = 4.0;
        r.color.vibrance = -16.0; r.color.saturation = -18.0;
        r.color.hsl.orange = HslBand { hue: 2.0, saturation: -10.0, luminance: 8.0 };
        r.color.grading.midtones = GradeWheel { hue: 34.0, saturation: 10.0, luminance: 0.0 };
        r.effects.portrait.skin_smooth = 20.0;
        push("人像", "高级莫兰迪", "低饱灰调 · 温柔极简质感", [[88, 84, 80], [164, 152, 144], [226, 220, 214]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = -0.18; r.tone.contrast = 20.0; r.tone.highlights = -28.0; r.tone.shadows = -12.0; r.tone.blacks = -10.0;
        r.wb.temp = 5700.0; r.wb.tint = 6.0;
        r.color.vibrance = 6.0; r.color.saturation = -10.0;
        r.color.hsl.orange = HslBand { hue: 2.0, saturation: 4.0, luminance: 6.0 };
        r.color.hsl.green = HslBand { hue: 12.0, saturation: -35.0, luminance: -20.0 };
        r.color.grading.shadows = GradeWheel { hue: 210.0, saturation: 16.0, luminance: -8.0 };
        r.effects.portrait.skin_smooth = 16.0; r.effects.portrait.eye_enhance = 22.0; r.effects.vignette = -28.0;
        push("人像", "暗调情绪人像", "压暗背景 · 聚焦肤色眼神光", [[28, 36, 44], [146, 114, 96], [216, 194, 172]], r);
    }

    // ==================== 5. 风光与建筑 (Landscape & Architecture) ====================
    {
        let mut r = Recipe::default();
        r.tone.contrast = 18.0; r.tone.highlights = -42.0; r.tone.shadows = 36.0; r.tone.whites = 10.0; r.tone.blacks = -10.0;
        r.tone.texture = 14.0; r.tone.clarity = 22.0; r.tone.dehaze = 22.0;
        r.color.vibrance = 20.0;
        r.color.hsl.blue = HslBand { hue: -6.0, saturation: 14.0, luminance: -14.0 };
        r.color.hsl.green = HslBand { hue: 8.0, saturation: -8.0, luminance: 4.0 };
        r.detail.sharpening = 38.0; r.effects.orton_glow = 12.0; r.effects.vignette = -14.0;
        push("风光", "阿尔卑斯通透", "高动态去雾 · 深邃蓝天雪山", [[36, 62, 88], [86, 144, 152], [224, 236, 246]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 16.0; r.tone.highlights = -46.0; r.tone.shadows = 32.0; r.tone.dehaze = 14.0;
        r.wb.temp = 6600.0; r.wb.tint = 10.0;
        r.color.vibrance = 22.0;
        r.color.hsl.orange = HslBand { hue: -6.0, saturation: 16.0, luminance: 2.0 };
        r.color.hsl.yellow = HslBand { hue: -14.0, saturation: 14.0, luminance: 4.0 };
        r.color.hsl.blue = HslBand { hue: -8.0, saturation: 8.0, luminance: -14.0 };
        r.color.grading.highlights = GradeWheel { hue: 32.0, saturation: 26.0, luminance: 4.0 };
        r.effects.orton_glow = 18.0; r.effects.halation = 16.0;
        push("风光", "日落黄金时刻", "漫天橙霞 · 温暖柔光层次", [[68, 48, 56], [214, 134, 82], [250, 210, 142]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.exposure = -0.15; r.tone.contrast = 20.0; r.tone.highlights = -30.0; r.tone.shadows = 12.0; r.tone.clarity = 16.0; r.tone.dehaze = 14.0;
        r.wb.temp = 5250.0; r.wb.tint = -4.0;
        r.color.vibrance = -6.0; r.color.saturation = -10.0;
        r.color.hsl.yellow = HslBand { hue: -16.0, saturation: -35.0, luminance: -12.0 };
        r.color.hsl.green = HslBand { hue: 24.0, saturation: -26.0, luminance: -28.0 };
        r.color.grading.shadows = GradeWheel { hue: 174.0, saturation: 16.0, luminance: -6.0 };
        r.effects.vignette = -22.0;
        push("风光", "暗调情绪森林", "Moody Green · 墨绿北欧林地", [[28, 48, 42], [68, 96, 76], [176, 186, 174]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 22.0; r.tone.highlights = -38.0; r.tone.shadows = 28.0; r.tone.dehaze = 16.0;
        r.wb.temp = 4500.0; r.wb.tint = 8.0;
        r.color.vibrance = 18.0;
        r.color.hsl.blue = HslBand { hue: -4.0, saturation: 18.0, luminance: -10.0 };
        r.color.hsl.orange = HslBand { hue: -6.0, saturation: 16.0, luminance: 6.0 };
        r.color.grading.shadows = GradeWheel { hue: 218.0, saturation: 22.0, luminance: -4.0 };
        r.color.grading.highlights = GradeWheel { hue: 36.0, saturation: 18.0, luminance: 2.0 };
        r.detail.chroma_nr = 38.0; r.detail.noise_reduction = 20.0;
        push("风光", "蓝调时刻夜景", "深蓝幕布 · 温暖万家灯火", [[24, 46, 84], [74, 108, 152], [244, 192, 124]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 22.0; r.tone.highlights = -24.0; r.tone.shadows = 16.0; r.tone.texture = 16.0; r.tone.clarity = 24.0;
        r.wb.temp = 4900.0; r.wb.tint = 0.0;
        r.color.vibrance = -18.0; r.color.saturation = -22.0;
        r.color.hsl.blue = HslBand { hue: -6.0, saturation: -8.0, luminance: -12.0 };
        r.color.grading.shadows = GradeWheel { hue: 212.0, saturation: 12.0, luminance: -4.0 };
        r.detail.sharpening = 38.0;
        push("风光", "极简冷调建筑", "克制灰蓝 · 硬朗几何线条", [[42, 52, 64], [122, 134, 146], [218, 224, 232]], r);
    }

    // ==================== 6. 黑白艺术 (Monochrome Film) ====================
    {
        let mut r = Recipe::default();
        r.tone.contrast = 22.0; r.tone.highlights = -20.0; r.tone.shadows = 14.0; r.tone.whites = 12.0; r.tone.blacks = -12.0;
        r.tone.clarity = 16.0;
        r.color.bw = BlackAndWhite { enabled: true, red: 16.0, orange: 14.0, yellow: 8.0, green: -6.0, aqua: -14.0, blue: -22.0, purple: -8.0, magenta: 4.0 };
        r.effects.grain = 14.0; r.effects.vignette = -12.0;
        push("黑白", "富士 Acros", "丝滑高光 · 细腻中灰银盐", [[32, 32, 32], [128, 128, 128], [234, 234, 234]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 36.0; r.tone.highlights = -14.0; r.tone.shadows = -8.0; r.tone.whites = 18.0; r.tone.blacks = -22.0;
        r.tone.clarity = 24.0;
        r.color.bw = BlackAndWhite { enabled: true, red: 22.0, orange: 12.0, yellow: 4.0, green: -12.0, aqua: -18.0, blue: -32.0, purple: -14.0, magenta: 6.0 };
        r.effects.grain = 34.0; r.effects.vignette = -22.0;
        push("黑白", "Kodak Tri-X 400", "经典纪实 · 硬朗反差粗颗粒", [[18, 18, 18], [110, 110, 110], [242, 242, 242]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 12.0; r.tone.highlights = -24.0; r.tone.shadows = 24.0; r.tone.blacks = 14.0;
        r.tone.curve_master = vec![[0.0, 16.0], [64.0, 64.0], [128.0, 130.0], [192.0, 198.0], [255.0, 246.0]];
        r.color.bw = BlackAndWhite { enabled: true, red: 10.0, orange: 14.0, yellow: 6.0, green: 2.0, aqua: -8.0, blue: -16.0, purple: -4.0, magenta: 2.0 };
        r.effects.grain = 24.0; r.effects.orton_glow = 10.0;
        push("黑白", "Ilford HP5 Plus", "宽容柔阶 · 轻抬黑位文艺感", [[48, 48, 48], [138, 138, 138], [228, 228, 228]], r);
    }
    {
        let mut r = Recipe::default();
        r.tone.contrast = 42.0; r.tone.highlights = -10.0; r.tone.shadows = -18.0; r.tone.whites = 22.0; r.tone.blacks = -26.0;
        r.tone.texture = 18.0; r.tone.clarity = 28.0;
        r.color.bw = BlackAndWhite { enabled: true, red: 26.0, orange: 16.0, yellow: 8.0, green: -16.0, aqua: -22.0, blue: -36.0, purple: -18.0, magenta: 4.0 };
        r.detail.sharpening = 36.0; r.effects.vignette = -24.0;
        push("黑白", "徕卡高反差黑白", "Monochrom · 纯黑深邃雕塑感", [[14, 14, 14], [98, 98, 98], [248, 248, 248]], r);
    }

    // ==================== 7. 精选 88 套 MIT 开源 Lightroom .xmp 预设包 ====================
    const XMP_PACK_JSON: &str = include_str!("xmp_presets_pack.json");
    if let Ok(items) = serde_json::from_str::<Vec<PackedXmpPreset>>(XMP_PACK_JSON) {
        for item in items {
            if let Ok((_xmp_name, recipe)) = parse_lightroom_xmp(&item.x, &item.n) {
                let swatch = compute_recipe_swatch(&recipe);
                out.push(BuiltinPreset {
                    category: item.c,
                    name: item.n,
                    subtitle: item.s,
                    swatch,
                    recipe,
                });
            }
        }
    }

    out
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn monotone_curve_preserves_identity_and_monotonicity() {
        let id = eval_monotone_curve(&default_curve());
        assert!((id[0] - 0.0).abs() < 1e-4);
        assert!((id[128] - 128.0 / 255.0).abs() < 1e-3);
        assert!((id[255] - 1.0).abs() < 1e-4);

        let scurve = eval_monotone_curve(&[[0.0, 0.0], [64.0, 40.0], [192.0, 220.0], [255.0, 255.0]]);
        for w in scurve.windows(2) {
            assert!(w[1] + 1e-5 >= w[0], "curve must remain monotone");
        }
    }

    #[test]
    fn adjust_compose_optics_and_heal_enforce_locks() {
        let base = Recipe::default();
        let (r1, msg) = apply_adjust(
            &base,
            &json!({"region":"global","exposure":0.45,"contrast":18,"vibrance":15,"chroma_nr":40,"defringe":50}),
            &[],
        )
        .unwrap();
        assert!((r1.tone.exposure - 0.45).abs() < 1e-5);
        assert_eq!(r1.detail.chroma_nr, 40.0);
        assert_eq!(r1.optics.defringe, 50.0);
        assert!(msg.contains("去紫边"));

        assert!(apply_adjust(&base, &json!({"region":"global","defringe":30}), &["optics".into()]).is_err());

        let (r2, _) = apply_adjust(
            &r1,
            &json!({"region":"color_range","combine":"intersect","hue":210,"hueRange":35,"exposure":-0.4}),
            &[],
        )
        .unwrap();
        assert_eq!(r2.layers[0].combine, MaskCombine::IntersectPrev);

        let (r3, _) = apply_heal_spot(&r2, &json!({"dst":[0.4,0.4],"radius":0.02}), &[]).unwrap();
        assert_eq!(r3.spots.len(), 1);
        assert!(apply_heal_spot(&r3, &json!({"dst":[0.5,0.5]}), &["layers".into()]).is_err());

        let c11 = compute_aspect_crop(2000, 3000, 1.0);
        assert!((c11[2] * 2000.0 - c11[3] * 3000.0).abs() < 1.0);
        assert!(apply_adjust(&base, &json!({"region":"global","warmth":20}), &[]).is_err());
    }

    #[test]
    fn builtin_presets_blending_and_lightroom_xmp_work() {
        let all = builtin_presets();
        assert_eq!(all.len(), 120, "32 hand-crafted + 88 MIT XMP presets must all parse cleanly");
        for cat in ["富士", "柯达/电影", "经典相机", "人像", "风光", "大师/旅拍", "创意/复古", "黑白"] {
            assert!(all.iter().any(|p| p.category == cat), "missing category {cat}");
        }
        // Verify bundled MIT XMP presets actually parsed non-default parameters & B&W flags
        let k64 = all.iter().find(|p| p.name == "Kodachrome 64").expect("Kodachrome 64 XMP");
        assert!(k64.recipe.tone.contrast > 10.0);
        // Verify double-curve protection: Kodachrome 64 had identical Master/R/G/B curves in XMP -> R must stay identity!
        assert_eq!(k64.recipe.tone.curve_r, default_curve());
        let delta400 = all.iter().find(|p| p.name == "Ilford Delta 400").expect("Ilford Delta 400 XMP");
        assert!(delta400.recipe.color.bw.enabled);

        // Verify blend_preset_recipe respects amount, keep_exposure, keep_wb, and locks
        let mut base = Recipe::default();
        base.tone.exposure = 0.75;
        base.wb.temp = 6200.0;
        base.geometry.rotate = 2.5;
        let portra = &all.iter().find(|p| p.name.contains("Portra 400")).unwrap().recipe;
        let half = blend_preset_recipe(&base, portra, 0.5, true, true, &[]);
        assert!((half.tone.exposure - 0.75).abs() < 1e-4, "keep_exposure must preserve base EV");
        assert!((half.wb.temp - 6200.0).abs() < 1e-3, "keep_wb must preserve base WB");
        assert!((half.geometry.rotate - 2.5).abs() < 1e-4, "preset must preserve crop/rotate");
        assert!((half.tone.highlights - portra.tone.highlights * 0.5).abs() < 1e-3);

        // Verify Lightroom .xmp parser parses attributes, HSL, calibration, and tone curve
        let xmp = r#"<x:xmpmeta><rdf:RDF><rdf:Description
            crs:Exposure2012="+0.35" crs:Contrast2012="18" crs:Highlights2012="-30"
            crs:Temperature="5900" crs:Tint="+6" crs:Vibrance="15"
            crs:HueAdjustmentGreen="+24" crs:SaturationAdjustmentBlue="-18"
            crs:RedHue="+8" crs:BlueHue="-12" crs:GrainAmount="22"
            crs:ColorGradeShadowHue="205" crs:ColorGradeShadowSat="16">
            <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Test Film XMP</rdf:li></rdf:Alt></crs:Name>
            <crs:ToneCurvePV2012><rdf:Seq><rdf:li>0, 12</rdf:li><rdf:li>128, 134</rdf:li><rdf:li>255, 248</rdf:li></rdf:Seq></crs:ToneCurvePV2012>
        </rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let (title, parsed) = parse_lightroom_xmp(xmp, "fallback").unwrap();
        assert_eq!(title, "Test Film XMP");
        assert!((parsed.tone.exposure - 0.35).abs() < 1e-4);
        assert_eq!(parsed.color.hsl.green.hue, 24.0);
        assert_eq!(parsed.color.calibration.blue_hue, -12.0);
        assert_eq!(parsed.tone.curve_master.len(), 3);
        let sw = compute_recipe_swatch(&parsed);
        assert!(sw[2][0] > sw[0][0]);
    }

    #[test]
    fn recipe_section_flags_and_diff_summary_work() {
        let before = Recipe::default();
        let mut after = Recipe::default();
        after.tone.exposure = 0.45;
        after.wb.temp = 6100.0;
        after.detail.sharpening = 25.0;
        after.effects.grain = 18.0;
        after.effects.portrait.skin_smooth = 30.0;
        assert!(after.detail_only_modified());
        assert!(after.film_effects_modified());
        assert!(after.portrait_modified());
        let diff = Recipe::diff_summary(&before, &after);
        assert!(diff.iter().any(|(k, v)| k == "曝光" && v == "+0.45 EV"));
        assert!(diff.iter().any(|(k, v)| k == "色温" && v == "6100K"));
        assert!(diff.iter().any(|(k, _)| k == "颗粒"));
        assert!(diff.iter().any(|(k, _)| k == "磨皮"));
    }

    #[test]
    fn detail_lock_auto_profile_manage_mask_and_sparse_json_work() {
        let base = Recipe::default();
        // texture/clarity/dehaze are governed by "detail" lock, NOT "tone" lock!
        assert!(apply_adjust(&base, &json!({"region":"global","clarity":20}), &["detail".into()]).is_err());
        let (ok_with_tone_lock, _) =
            apply_adjust(&base, &json!({"region":"global","clarity":20,"texture":10}), &["tone".into()])
                .unwrap();
        assert_eq!(ok_with_tone_lock.tone.clarity, 20.0);
        assert_eq!(ok_with_tone_lock.tone.texture, 10.0);

        // auto_profile populates real lens distortion/vignette when PhotoMeta is provided
        let wide_meta = crate::image_io::PhotoMeta {
            make: "Sony".into(),
            camera: "ILCE-7M4".into(),
            focal: Some(24.0),
            ..Default::default()
        };
        let (r_opt, _) = apply_adjust_with_meta(
            &base,
            &json!({"region":"global","auto_profile":true}),
            &[],
            Some(&wide_meta),
        )
        .unwrap();
        assert!(r_opt.optics.auto_profile);
        assert!(r_opt.optics.distortion.abs() > 0.5 || r_opt.optics.lens_vignette.abs() > 0.5);

        // manage_mask: add 2 masks, reorder, toggle, preview, delete
        let (r_m1, _) = apply_adjust(&base, &json!({"region":"sky","maskId":"m_sky","exposure":-0.5}), &[]).unwrap();
        let (r_m2, _) = apply_adjust(&r_m1, &json!({"region":"subject","maskId":"m_sub","exposure":0.3}), &[]).unwrap();
        assert_eq!(r_m2.layers.len(), 2);
        let (r_reord, _, _) = apply_manage_mask(&r_m2, &json!({"action":"reorder","maskId":"m_sub","moveTo":0}), &[]).unwrap();
        assert_eq!(r_reord.layers[0].id, "m_sub");
        let (r_tog, _, _) = apply_manage_mask(&r_reord, &json!({"action":"toggle","maskId":"m_sky","enabled":false}), &[]).unwrap();
        assert!(!r_tog.layers[1].enabled);
        let (_, _, prev_idx) = apply_manage_mask(&r_tog, &json!({"action":"preview","maskId":"m_sub"}), &[]).unwrap();
        assert_eq!(prev_idx, Some(0));
        let (r_del, _, _) = apply_manage_mask(&r_tog, &json!({"action":"delete","maskId":"m_sky"}), &[]).unwrap();
        assert_eq!(r_del.layers.len(), 1);

        // Float-integer turn=1.0 accepted by apply_compose
        let (r_turn, _) = apply_compose(&base, &json!({"turn": 1.0}), &[]).unwrap();
        assert_eq!(r_turn.geometry.turn, 1);

        // sparse_json omits unmodified sections
        let sp = r_turn.sparse_json();
        assert!(sp.get("geometry").is_some());
        assert!(sp.get("tone").is_none());
        assert!(sp.get("color").is_none());
    }
}

/// Only the parameters the reference solver actually estimates participate.
pub fn reference_match(target: &Recipe, solved: &Recipe, locks: &[String]) -> Recipe {
    let mut r = target.clone();
    r.tone.exposure = solved.tone.exposure;
    r.tone.contrast = solved.tone.contrast;
    r.tone.shadows = solved.tone.shadows;
    r.tone.highlights = solved.tone.highlights;
    r.wb = solved.wb.clone();
    r.color.vibrance = solved.color.vibrance;
    r.color.saturation = solved.color.saturation;
    r.color.grading.shadows = solved.color.grading.shadows.clone();
    r.color.grading.highlights = solved.color.grading.highlights.clone();
    merge_preserving_locks(target, &r, locks)
}
pub fn reference_base(target: &Recipe) -> Recipe {
    reference_match(target, &Recipe::default(), &[])
}

/// Three-way merge: a later manual change wins. Arrays (curves, masks) are indivisible.
pub fn rebase_candidate(
    base: &Recipe,
    candidate: &Recipe,
    now: &Recipe,
    locks: &[String],
) -> Recipe {
    fn merge(
        base: &serde_json::Value,
        candidate: &serde_json::Value,
        current: &mut serde_json::Value,
    ) {
        if candidate == base {
            return;
        }
        if current == base {
            *current = candidate.clone();
            return;
        }
        if let (Some(before), Some(after), Some(now)) = (
            base.as_object(),
            candidate.as_object(),
            current.as_object_mut(),
        ) {
            for (k, v) in after {
                if let (Some(b), Some(n)) = (before.get(k), now.get_mut(k)) {
                    merge(b, v, n);
                }
            }
        }
    }
    let mut current = serde_json::json!(now);
    merge(
        &serde_json::json!(base),
        &serde_json::json!(candidate),
        &mut current,
    );
    let next = serde_json::from_value(current).unwrap_or_else(|_| now.clone());
    merge_preserving_locks(now, &next, locks)
}

fn restore_layers<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Vec<MaskLayer>, D::Error> {
    let mut layers = Vec::<MaskLayer>::deserialize(de)?;
    let mut ids = std::collections::HashSet::new();
    let mut enabled = 0;
    for (index, l) in layers.iter_mut().enumerate() {
        while l.id.is_empty() || !ids.insert(l.id.clone()) {
            l.id = format!("{}~{}", l.id, index);
        }
        if l.enabled {
            enabled += 1;
            if enabled > crate::gpu::MAX_GPU_MASKS {
                l.enabled = false;
            }
        }
    }
    Ok(layers)
}

impl Effects {
    // Only accept a unique, high-overlap match. A missed detection cannot transfer
    // one person's corrections to the next detector slot.
    pub fn face_slot(&self, detected: u8, bounds: &[[f32; 4]]) -> Option<u8> {
        let rect = bounds.get(detected.checked_sub(1)? as usize)?;
        let mut matches = self
            .anchors
            .iter()
            .filter(|(id, b)| self.faces.contains_key(id) && overlap(**b, *rect) > 0.55);
        let (id, anchor) = matches.next()?;
        if matches.next().is_some()
            || bounds
                .iter()
                .filter(|b| overlap(**b, *anchor) > 0.55)
                .count()
                != 1
        {
            return None;
        }
        Some(*id)
    }
    pub fn bind_face(&mut self, face: u8, bounds: &[[f32; 4]]) -> Option<u8> {
        let rect = *bounds.get(face.checked_sub(1)? as usize)?;
        let key = self
            .face_slot(face, bounds)
            .or_else(|| (1..=u8::MAX).find(|i| !self.faces.contains_key(i)))?;
        self.anchors.insert(key, rect);
        Some(key)
    }
}
fn overlap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.) * (r[3] - r[1]).max(0.);
    let common = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    common / (area(a) + area(b) - common).max(f32::EPSILON)
}
impl Recipe {
    pub fn resolved_faces<'a>(&'a self, bounds: &[[f32; 4]]) -> std::borrow::Cow<'a, Self> {
        if self.effects.faces.is_empty() {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut out = self.clone();
        out.effects.faces.clear();
        for face in 1..=bounds.len().min(FACE_LIMIT) as u8 {
            if let Some(key) = self.effects.face_slot(face, bounds) {
                out.effects.faces.insert(face, self.effects.faces[&key]);
            }
        }
        std::borrow::Cow::Owned(out)
    }
}
