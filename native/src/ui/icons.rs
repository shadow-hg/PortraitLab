use egui::{Color32, CornerRadius, FontFamily, FontId, Pos2, Rect, Response, Sense, Stroke, Ui, Vec2};
use std::f32::consts::PI;

// Strictly achromatic ISO-3664 neutral darkroom grays (R == G == B) — zero chromatic cast on photos.
pub const BG_STAGE: Color32 = Color32::from_rgb(20, 20, 20);
pub const BG_INPUT: Color32 = Color32::from_rgb(26, 26, 26);
pub const BG_HEADER: Color32 = Color32::from_rgb(30, 30, 30);
pub const BG_SIDEBAR: Color32 = Color32::from_rgb(33, 33, 33);
pub const BG_PANEL: Color32 = Color32::from_rgb(37, 37, 37);
pub const BG_CARD: Color32 = Color32::from_rgb(45, 45, 45);
pub const BG_HOVER: Color32 = Color32::from_rgb(54, 54, 54);
pub const LINE_DARK: Color32 = Color32::from_rgb(18, 18, 18);
pub const LINE_SUBTLE: Color32 = Color32::from_rgb(46, 46, 46);
pub const LINE: Color32 = Color32::from_rgb(56, 56, 56);

// Restrained studio accent — reserved strictly for active indicators & primary CTAs.
pub const ACCENT: Color32 = Color32::from_rgb(91, 156, 240);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(116, 174, 246);
pub const ACCENT_TEXT: Color32 = Color32::from_rgb(15, 22, 32);
pub const ACCENT_BG: Color32 = Color32::from_rgba_premultiplied(24, 40, 62, 255);

// Neutral selection fills so surrounding chrome never tints color perception.
pub const SEL_BG: Color32 = Color32::from_rgb(54, 54, 54);
pub const SEL_TEXT: Color32 = Color32::from_rgb(242, 242, 242);

// Achromatic typography ramp (4 clear steps).
pub const INK: Color32 = Color32::from_rgb(232, 232, 232);
pub const INK_SUB: Color32 = Color32::from_rgb(188, 188, 188);
pub const MUTED: Color32 = Color32::from_rgb(138, 138, 138);
pub const DISABLED: Color32 = Color32::from_rgb(94, 94, 94);

// Semantic status signals (used sparingly).
pub const WARN: Color32 = Color32::from_rgb(232, 174, 86);
pub const ERR: Color32 = Color32::from_rgb(228, 108, 104);
pub const OK: Color32 = Color32::from_rgb(108, 196, 136);

/// 4-tier typographic scale + real bold weight (`msyhbd.ttc` registered as `Name("bold")`).
pub const FONT_XS: f32 = 11.0;
pub const FONT_SM: f32 = 12.0;
pub const FONT_MD: f32 = 13.0;
pub const FONT_LG: f32 = 15.0;

pub fn bold_font(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

/// Pixel-accurate ellipsis truncation so CJK and Latin strings never overflow or clip mid-box.
pub fn truncate_to_width(painter: &egui::Painter, text: &str, font: FontId, max_w: f32) -> String {
    if max_w <= 12.0 || text.is_empty() {
        return String::new();
    }
    let full = painter.layout_no_wrap(text.to_string(), font.clone(), INK);
    if full.size().x <= max_w {
        return text.to_string();
    }
    let ell_w = painter
        .layout_no_wrap("…".to_string(), font.clone(), INK)
        .size()
        .x;
    let budget = (max_w - ell_w).max(0.0);
    let chars: Vec<char> = text.chars().collect();
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let cand: String = chars[..mid].iter().collect();
        let w = painter.layout_no_wrap(cand, font.clone(), INK).size().x;
        if w <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut out: String = chars[..lo].iter().collect();
    out.push('…');
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Aperture,
    Grid,
    Sliders,
    FolderPlus,
    ImagePlus,
    Folder,
    Undo,
    Redo,
    Settings,
    Download,
    Sparkles,
    Sun,
    Thermometer,
    Palette,
    Curve,
    Layers,
    Crop,
    Film,
    History,
    Lock,
    Unlock,
    Eye,
    Compare,
    ChevronLeft,
    ChevronRight,
    Trash,
    Close,
    Send,
    Stop,
    Check,
    StarFilled,
    StarOutline,
    Reset,
    Search,
    // Dedicated semantic icons (eliminates Sparkles overuse)
    Hand,
    Pipette,
    Brush,
    Heal,
    Eraser,
    Roi,
    AutoWand,
    Sync,
    Lens,
    Keyboard,
    PanelRight,
    Filmstrip,
    Portrait,
}

/// Draw crisp darkroom-instrument vector icons with `egui::Painter`.
pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height());
    let r = s * 0.42;
    let sw = (s * 0.092).clamp(1.2, 1.9);
    let st = Stroke::new(sw, color);

    match icon {
        Icon::Aperture => {
            painter.circle_stroke(c, r, st);
            for i in 0..6 {
                let a = i as f32 * PI / 3.0 - 0.3;
                let p0 = c + Vec2::angled(a) * (r * 0.36);
                let p1 = c + Vec2::angled(a + 0.95) * (r * 0.96);
                painter.line_segment([p0, p1], Stroke::new(sw * 0.88, color));
            }
        }
        Icon::Grid => {
            let g = s * 0.13;
            let b = s * 0.27;
            for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let center = c + Vec2::new(dx * (g + b * 0.5) * 0.58, dy * (g + b * 0.5) * 0.58);
                let box_r = Rect::from_center_size(center, Vec2::splat(b));
                painter.rect_stroke(box_r, 1.5, st, egui::StrokeKind::Inside);
            }
        }
        Icon::Sliders => {
            for (dy, knob_x) in [(-0.28, -0.14), (0.0, 0.18), (0.28, -0.04)] {
                let y = c.y + dy * s;
                painter.line_segment([Pos2::new(c.x - r, y), Pos2::new(c.x + r, y)], st);
                let kp = Pos2::new(c.x + knob_x * s, y);
                painter.circle_filled(kp, s * 0.095, BG_HEADER);
                painter.circle_stroke(kp, s * 0.095, st);
            }
        }
        Icon::Folder | Icon::FolderPlus => {
            let w = r * 1.92;
            let h = r * 1.42;
            let top = c.y - h * 0.45;
            let left = c.x - w * 0.5;
            let pts = vec![
                Pos2::new(left, top),
                Pos2::new(left + w * 0.38, top),
                Pos2::new(left + w * 0.48, top + h * 0.20),
                Pos2::new(left + w, top + h * 0.20),
                Pos2::new(left + w, top + h),
                Pos2::new(left, top + h),
                Pos2::new(left, top),
            ];
            painter.add(egui::Shape::line(pts, st));
            if icon == Icon::FolderPlus {
                let pc = Pos2::new(c.x, top + h * 0.62);
                let pr = r * 0.32;
                painter.line_segment([Pos2::new(pc.x - pr, pc.y), Pos2::new(pc.x + pr, pc.y)], st);
                painter.line_segment([Pos2::new(pc.x, pc.y - pr), Pos2::new(pc.x, pc.y + pr)], st);
            }
        }
        Icon::ImagePlus => {
            let box_r = Rect::from_center_size(c, Vec2::new(r * 1.85, r * 1.52));
            painter.rect_stroke(box_r, 2.0, st, egui::StrokeKind::Inside);
            let p0 = Pos2::new(box_r.left() + 2.0, box_r.bottom() - 2.0);
            let p1 = Pos2::new(box_r.left() + box_r.width() * 0.36, box_r.center().y + 1.0);
            let p2 = Pos2::new(box_r.left() + box_r.width() * 0.60, box_r.bottom() - 3.0);
            let p3 = Pos2::new(box_r.right() - 2.0, box_r.center().y - 1.0);
            painter.add(egui::Shape::line(vec![p0, p1, p2, p3], st));
            painter.circle_filled(
                Pos2::new(box_r.left() + box_r.width() * 0.28, box_r.top() + box_r.height() * 0.32),
                s * 0.075,
                color,
            );
        }
        Icon::Undo | Icon::Redo => {
            // Smooth curved arc arrow
            let dir = if icon == Icon::Undo { -1.0 } else { 1.0 };
            let mut pts = Vec::with_capacity(10);
            let arc_c = Pos2::new(c.x - dir * r * 0.05, c.y + r * 0.16);
            let arc_r = r * 0.56;
            for i in 0..=8 {
                let t = i as f32 / 8.0;
                let a = if dir < 0.0 {
                    PI * 0.25 - t * PI * 0.95
                } else {
                    PI * 0.75 + t * PI * 0.95
                };
                pts.push(arc_c + Vec2::new(a.cos() * arc_r, a.sin() * arc_r));
            }
            let tip = *pts.last().unwrap_or(&c);
            painter.add(egui::Shape::line(pts, st));
            painter.line_segment(
                [tip, tip + Vec2::new(-dir * r * 0.36, -r * 0.14)],
                st,
            );
            painter.line_segment(
                [tip, tip + Vec2::new(dir * r * 0.08, -r * 0.38)],
                st,
            );
        }
        Icon::Settings => {
            painter.circle_stroke(c, r * 0.34, st);
            painter.circle_stroke(c, r * 0.72, Stroke::new(sw * 0.9, color));
            for i in 0..8 {
                let a = i as f32 * PI / 4.0;
                painter.line_segment(
                    [c + Vec2::angled(a) * (r * 0.72), c + Vec2::angled(a) * (r * 1.0)],
                    st,
                );
            }
        }
        Icon::Download => {
            painter.line_segment([Pos2::new(c.x, c.y - r * 0.78), Pos2::new(c.x, c.y + r * 0.35)], st);
            painter.line_segment(
                [Pos2::new(c.x - r * 0.42, c.y - r * 0.05), Pos2::new(c.x, c.y + r * 0.38)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x + r * 0.42, c.y - r * 0.05), Pos2::new(c.x, c.y + r * 0.38)],
                st,
            );
            painter.line_segment(
                [Pos2::new(c.x - r * 0.76, c.y + r * 0.76), Pos2::new(c.x + r * 0.76, c.y + r * 0.76)],
                st,
            );
        }
        Icon::Sparkles => {
            let star = |center: Pos2, rad: f32| {
                let pts = vec![
                    Pos2::new(center.x, center.y - rad),
                    Pos2::new(center.x + rad * 0.28, center.y - rad * 0.28),
                    Pos2::new(center.x + rad, center.y),
                    Pos2::new(center.x + rad * 0.28, center.y + rad * 0.28),
                    Pos2::new(center.x, center.y + rad),
                    Pos2::new(center.x - rad * 0.28, center.y + rad * 0.28),
                    Pos2::new(center.x - rad, center.y),
                    Pos2::new(center.x - rad * 0.28, center.y - rad * 0.28),
                    Pos2::new(center.x, center.y - rad),
                ];
                painter.add(egui::Shape::line(pts, st));
            };
            star(c + Vec2::new(-r * 0.14, r * 0.08), r * 0.72);
            let s2 = c + Vec2::new(r * 0.56, -r * 0.54);
            painter.line_segment([s2 + Vec2::new(-r * 0.24, 0.0), s2 + Vec2::new(r * 0.24, 0.0)], st);
            painter.line_segment([s2 + Vec2::new(0.0, -r * 0.24), s2 + Vec2::new(0.0, r * 0.24)], st);
        }
        Icon::Sun => {
            painter.circle_stroke(c, r * 0.44, st);
            for i in 0..8 {
                let a = i as f32 * PI / 4.0;
                painter.line_segment(
                    [c + Vec2::angled(a) * (r * 0.70), c + Vec2::angled(a) * (r * 0.98)],
                    st,
                );
            }
        }
        Icon::Thermometer => {
            // Crisp Kelvin thermometer bulb + stem
            let bulb_c = Pos2::new(c.x, c.y + r * 0.46);
            painter.circle_filled(bulb_c, r * 0.26, color);
            painter.circle_stroke(bulb_c, r * 0.40, st);
            let stem = Rect::from_min_max(
                Pos2::new(c.x - r * 0.22, c.y - r * 0.88),
                Pos2::new(c.x + r * 0.22, c.y + r * 0.14),
            );
            painter.rect_stroke(stem, r * 0.20, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(c.x, c.y - r * 0.35), bulb_c], st);
        }
        Icon::Palette => {
            painter.circle_stroke(c, r * 0.84, st);
            for (dx, dy) in [(-0.34, -0.24), (0.06, -0.38), (0.38, -0.08), (-0.28, 0.24)] {
                painter.circle_filled(c + Vec2::new(dx * r, dy * r), r * 0.13, color);
            }
        }
        Icon::Curve => {
            let pts = vec![
                Pos2::new(c.x - r * 0.84, c.y + r * 0.78),
                Pos2::new(c.x - r * 0.26, c.y + r * 0.40),
                Pos2::new(c.x + r * 0.26, c.y - r * 0.40),
                Pos2::new(c.x + r * 0.84, c.y - r * 0.78),
            ];
            painter.add(egui::Shape::line(pts, st));
            painter.circle_filled(c, r * 0.16, color);
        }
        Icon::Layers => {
            let diamond = |yc: f32| {
                vec![
                    Pos2::new(c.x, yc - r * 0.34),
                    Pos2::new(c.x + r * 0.84, yc),
                    Pos2::new(c.x, yc + r * 0.34),
                    Pos2::new(c.x - r * 0.84, yc),
                    Pos2::new(c.x, yc - r * 0.34),
                ]
            };
            painter.add(egui::Shape::line(diamond(c.y - r * 0.26), st));
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.84, c.y + r * 0.24),
                    Pos2::new(c.x, c.y + r * 0.58),
                    Pos2::new(c.x + r * 0.84, c.y + r * 0.24),
                ],
                st,
            ));
        }
        Icon::Crop => {
            painter.line_segment([Pos2::new(c.x - r * 0.45, c.y - r * 0.88), Pos2::new(c.x - r * 0.45, c.y + r * 0.52)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.45, c.y + r * 0.52), Pos2::new(c.x + r * 0.88, c.y + r * 0.52)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.88, c.y - r * 0.45), Pos2::new(c.x + r * 0.52, c.y - r * 0.45)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.52, c.y - r * 0.45), Pos2::new(c.x + r * 0.52, c.y + r * 0.88)], st);
        }
        Icon::Film => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.8, r * 1.48));
            painter.rect_stroke(b, 2.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(b.left() + r * 0.4, b.top()), Pos2::new(b.left() + r * 0.4, b.bottom())], st);
            painter.line_segment([Pos2::new(b.right() - r * 0.4, b.top()), Pos2::new(b.right() - r * 0.4, b.bottom())], st);
        }
        Icon::History => {
            painter.circle_stroke(c, r * 0.80, st);
            painter.line_segment([c, c + Vec2::new(0.0, -r * 0.45)], st);
            painter.line_segment([c, c + Vec2::new(r * 0.36, r * 0.20)], st);
        }
        Icon::Lock | Icon::Unlock => {
            let body = Rect::from_center_size(c + Vec2::new(0.0, r * 0.28), Vec2::new(r * 1.32, r * 0.92));
            painter.rect_stroke(body, 2.0, st, egui::StrokeKind::Inside);
            let sh_l = body.center().x - r * 0.35;
            let sh_r = body.center().x + r * 0.35;
            let sh_top = c.y - r * 0.70;
            painter.line_segment([Pos2::new(sh_l, body.top()), Pos2::new(sh_l, sh_top)], st);
            painter.line_segment([Pos2::new(sh_l, sh_top), Pos2::new(sh_r, sh_top)], st);
            if icon == Icon::Lock {
                painter.line_segment([Pos2::new(sh_r, sh_top), Pos2::new(sh_r, body.top())], st);
            }
        }
        Icon::Eye => {
            let pts_top = vec![
                Pos2::new(c.x - r * 0.92, c.y),
                Pos2::new(c.x - r * 0.35, c.y - r * 0.50),
                Pos2::new(c.x + r * 0.35, c.y - r * 0.50),
                Pos2::new(c.x + r * 0.92, c.y),
            ];
            let pts_bot = vec![
                Pos2::new(c.x - r * 0.92, c.y),
                Pos2::new(c.x - r * 0.35, c.y + r * 0.50),
                Pos2::new(c.x + r * 0.35, c.y + r * 0.50),
                Pos2::new(c.x + r * 0.92, c.y),
            ];
            painter.add(egui::Shape::line(pts_top, st));
            painter.add(egui::Shape::line(pts_bot, st));
            painter.circle_stroke(c, r * 0.26, st);
        }
        Icon::Compare => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.82, r * 1.42));
            painter.rect_stroke(b, 2.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(c.x, b.top() - 1.5), Pos2::new(c.x, b.bottom() + 1.5)], st);
        }
        Icon::ChevronLeft => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x + r * 0.34, c.y - r * 0.64),
                    Pos2::new(c.x - r * 0.34, c.y),
                    Pos2::new(c.x + r * 0.34, c.y + r * 0.64),
                ],
                st,
            ));
        }
        Icon::ChevronRight => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.34, c.y - r * 0.64),
                    Pos2::new(c.x + r * 0.34, c.y),
                    Pos2::new(c.x - r * 0.34, c.y + r * 0.64),
                ],
                st,
            ));
        }
        Icon::Trash => {
            painter.line_segment([Pos2::new(c.x - r * 0.70, c.y - r * 0.46), Pos2::new(c.x + r * 0.70, c.y - r * 0.46)], st);
            let b = Rect::from_min_max(
                Pos2::new(c.x - r * 0.50, c.y - r * 0.46),
                Pos2::new(c.x + r * 0.50, c.y + r * 0.76),
            );
            painter.rect_stroke(b, 1.5, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(c.x - r * 0.24, c.y - r * 0.76), Pos2::new(c.x + r * 0.24, c.y - r * 0.76)], st);
        }
        Icon::Close => {
            let d = r * 0.60;
            painter.line_segment([c + Vec2::new(-d, -d), c + Vec2::new(d, d)], st);
            painter.line_segment([c + Vec2::new(d, -d), c + Vec2::new(-d, d)], st);
        }
        Icon::Send => {
            painter.line_segment([Pos2::new(c.x, c.y + r * 0.70), Pos2::new(c.x, c.y - r * 0.66)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.46, c.y - r * 0.16), Pos2::new(c.x, c.y - r * 0.68)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.46, c.y - r * 0.16), Pos2::new(c.x, c.y - r * 0.68)], st);
        }
        Icon::Stop => {
            let b = Rect::from_center_size(c, Vec2::splat(r * 1.10));
            painter.rect_filled(b, 2.0, color);
        }
        Icon::Check => {
            painter.add(egui::Shape::line(
                vec![
                    Pos2::new(c.x - r * 0.64, c.y + r * 0.05),
                    Pos2::new(c.x - r * 0.12, c.y + r * 0.56),
                    Pos2::new(c.x + r * 0.70, c.y - r * 0.50),
                ],
                st,
            ));
        }
        Icon::StarFilled | Icon::StarOutline => {
            let mut pts = Vec::with_capacity(11);
            for i in 0..=10 {
                let rad = if i % 2 == 0 { r * 0.90 } else { r * 0.39 };
                let a = -PI * 0.5 + (i as f32) * PI / 5.0;
                pts.push(c + Vec2::angled(a) * rad);
            }
            if icon == Icon::StarFilled {
                for i in 0..10 {
                    painter.add(egui::Shape::convex_polygon(
                        vec![c, pts[i], pts[i + 1]],
                        color,
                        Stroke::NONE,
                    ));
                }
            } else {
                painter.add(egui::Shape::line(pts, st));
            }
        }
        Icon::Reset => {
            // Crisp counter-clockwise circular arrow
            let mut pts = Vec::with_capacity(12);
            let rad = r * 0.68;
            for i in 0..=10 {
                let a = -PI * 0.78 + (i as f32 / 10.0) * PI * 1.56;
                pts.push(c + Vec2::new(a.cos() * rad, a.sin() * rad));
            }
            let tip = pts[0];
            painter.add(egui::Shape::line(pts, st));
            painter.line_segment([tip, tip + Vec2::new(r * 0.38, -r * 0.06)], st);
            painter.line_segment([tip, tip + Vec2::new(r * 0.04, r * 0.38)], st);
        }
        Icon::Search => {
            let sc = c + Vec2::new(-r * 0.14, -r * 0.14);
            painter.circle_stroke(sc, r * 0.55, st);
            painter.line_segment([sc + Vec2::new(r * 0.39, r * 0.39), c + Vec2::new(r * 0.82, r * 0.82)], st);
        }
        Icon::Hand => {
            // Clean pointer/pan cross-arrows
            let d = r * 0.78;
            painter.line_segment([Pos2::new(c.x - d, c.y), Pos2::new(c.x + d, c.y)], st);
            painter.line_segment([Pos2::new(c.x, c.y - d), Pos2::new(c.x, c.y + d)], st);
            let a = r * 0.25;
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let tip = c + Vec2::new(dx * d, dy * d);
                if dx != 0.0 {
                    painter.line_segment([tip, tip + Vec2::new(-dx * a, -a)], st);
                    painter.line_segment([tip, tip + Vec2::new(-dx * a, a)], st);
                } else {
                    painter.line_segment([tip, tip + Vec2::new(-a, -dy * a)], st);
                    painter.line_segment([tip, tip + Vec2::new(a, -dy * a)], st);
                }
            }
        }
        Icon::Pipette => {
            // Diagonal eyedropper pipette
            let tip = c + Vec2::new(-r * 0.78, r * 0.78);
            let mid = c + Vec2::new(r * 0.18, -r * 0.18);
            let bulb = c + Vec2::new(r * 0.58, -r * 0.58);
            painter.line_segment([tip, mid], st);
            painter.line_segment([mid + Vec2::new(-r * 0.25, -r * 0.25), mid + Vec2::new(r * 0.25, r * 0.25)], st);
            painter.circle_stroke(bulb, r * 0.28, st);
        }
        Icon::Brush => {
            // Mask brush stroke + tip
            let p0 = c + Vec2::new(r * 0.75, -r * 0.75);
            let p1 = c + Vec2::new(-r * 0.15, r * 0.15);
            painter.line_segment([p0, p1], Stroke::new(sw * 1.25, color));
            let tip = c + Vec2::new(-r * 0.52, r * 0.52);
            painter.circle_stroke(tip, r * 0.30, st);
        }
        Icon::Heal => {
            // Bandage / dual spot heal circles
            painter.circle_stroke(c + Vec2::new(-r * 0.24, r * 0.20), r * 0.44, st);
            painter.circle_stroke(c + Vec2::new(r * 0.34, -r * 0.28), r * 0.28, Stroke::new(sw * 0.85, color));
            painter.line_segment([c + Vec2::new(-r * 0.04, 0.0), c + Vec2::new(r * 0.16, -r * 0.14)], st);
        }
        Icon::Eraser => {
            // Tilted eraser block + baseline
            let pts = vec![
                c + Vec2::new(-r * 0.65, r * 0.20),
                c + Vec2::new(r * 0.15, -r * 0.60),
                c + Vec2::new(r * 0.75, 0.0),
                c + Vec2::new(-r * 0.05, r * 0.80),
                c + Vec2::new(-r * 0.65, r * 0.20),
            ];
            painter.add(egui::Shape::line(pts, st));
            painter.line_segment([c + Vec2::new(-r * 0.20, r * 0.80), c + Vec2::new(r * 0.80, r * 0.80)], st);
        }
        Icon::Roi => {
            // 4 corner bracket reticle + center dot
            let d = r * 0.80;
            let l = r * 0.38;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                let p = c + Vec2::new(sx * d, sy * d);
                painter.line_segment([p, p + Vec2::new(-sx * l, 0.0)], st);
                painter.line_segment([p, p + Vec2::new(0.0, -sy * l)], st);
            }
            painter.circle_filled(c, r * 0.14, color);
        }
        Icon::AutoWand => {
            // Tone equalizer bars (auto exposure/develop without Sparkles)
            for (dx, h_frac) in [(-0.55, 0.45), (0.0, 0.82), (0.55, 0.62)] {
                let x = c.x + dx * r;
                painter.line_segment(
                    [Pos2::new(x, c.y + r * 0.72), Pos2::new(x, c.y + r * 0.72 - r * 1.44 * h_frac)],
                    Stroke::new(sw * 1.3, color),
                );
            }
        }
        Icon::Sync => {
            // Dual horizontal transfer arrows
            let y1 = c.y - r * 0.34;
            let y2 = c.y + r * 0.34;
            painter.line_segment([Pos2::new(c.x - r * 0.72, y1), Pos2::new(c.x + r * 0.72, y1)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.40, y1 - r * 0.26), Pos2::new(c.x + r * 0.74, y1)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.40, y1 + r * 0.26), Pos2::new(c.x + r * 0.74, y1)], st);
            painter.line_segment([Pos2::new(c.x + r * 0.72, y2), Pos2::new(c.x - r * 0.72, y2)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.40, y2 - r * 0.26), Pos2::new(c.x - r * 0.74, y2)], st);
            painter.line_segment([Pos2::new(c.x - r * 0.40, y2 + r * 0.26), Pos2::new(c.x - r * 0.74, y2)], st);
        }
        Icon::Lens => {
            painter.circle_stroke(c, r * 0.84, st);
            painter.circle_stroke(c, r * 0.42, Stroke::new(sw * 0.85, color));
            painter.circle_filled(c + Vec2::new(-r * 0.16, -r * 0.16), r * 0.11, color);
        }
        Icon::Keyboard => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.86, r * 1.24));
            painter.rect_stroke(b, 2.0, st, egui::StrokeKind::Inside);
            for ix in [-0.45, 0.0, 0.45] {
                painter.circle_filled(Pos2::new(c.x + ix * r, c.y - r * 0.18), r * 0.09, color);
            }
            painter.line_segment(
                [Pos2::new(c.x - r * 0.48, c.y + r * 0.26), Pos2::new(c.x + r * 0.48, c.y + r * 0.26)],
                st,
            );
        }
        Icon::PanelRight => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.76, r * 1.44));
            painter.rect_stroke(b, 2.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(b.right() - r * 0.56, b.top()), Pos2::new(b.right() - r * 0.56, b.bottom())], st);
        }
        Icon::Filmstrip => {
            let b = Rect::from_center_size(c, Vec2::new(r * 1.76, r * 1.44));
            painter.rect_stroke(b, 2.0, st, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(b.left(), b.bottom() - r * 0.46), Pos2::new(b.right(), b.bottom() - r * 0.46)], st);
        }
        Icon::Portrait => {
            painter.circle_stroke(c + Vec2::new(0.0, -r * 0.34), r * 0.34, st);
            let pts = vec![
                Pos2::new(c.x - r * 0.68, c.y + r * 0.78),
                Pos2::new(c.x - r * 0.46, c.y + r * 0.26),
                Pos2::new(c.x + r * 0.46, c.y + r * 0.26),
                Pos2::new(c.x + r * 0.68, c.y + r * 0.78),
            ];
            painter.add(egui::Shape::line(pts, st));
        }
    }
}

/// Top navigation / inspector tab with crisp 2px indicator bar.
pub fn nav_tab(ui: &mut Ui, icon: Icon, label: &str, active: bool, enabled: bool) -> Response {
    nav_tab_sized(ui, icon, label, active, enabled, None)
}

pub fn nav_tab_sized(
    ui: &mut Ui,
    icon: Icon,
    label: &str,
    active: bool,
    enabled: bool,
    fixed_w: Option<f32>,
) -> Response {
    let fg_base = if !enabled {
        DISABLED
    } else if active {
        INK
    } else {
        MUTED
    };
    let font = if active {
        bold_font(FONT_MD)
    } else {
        FontId::proportional(FONT_MD)
    };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, fg_base);
    let content_w = 15.0 + 6.0 + galley.size().x;
    let w = fixed_w.unwrap_or(content_w + 24.0);
    let h = 42.0;
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(w, h),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let fg = if !enabled {
        DISABLED
    } else if active {
        INK
    } else if resp.hovered() {
        INK_SUB
    } else {
        MUTED
    };
    if enabled && resp.hovered() && !active {
        ui.painter().rect_filled(
            rect.shrink2(Vec2::new(4.0, 6.0)),
            CornerRadius::same(6),
            Color32::from_rgba_unmultiplied(255, 255, 255, 10),
        );
    }
    let start_x = rect.center().x - content_w * 0.5;
    let icon_rect = Rect::from_center_size(Pos2::new(start_x + 7.5, rect.center().y), Vec2::splat(15.0));
    paint_icon(ui.painter(), icon_rect, icon, if active { ACCENT } else { fg });
    let text_pos = Pos2::new(start_x + 21.0, rect.center().y - galley.size().y * 0.5);
    ui.painter().galley(text_pos, galley, fg);
    if active {
        ui.painter().line_segment(
            [
                Pos2::new(rect.left() + 14.0, rect.bottom() - 1.5),
                Pos2::new(rect.right() - 14.0, rect.bottom() - 1.5),
            ],
            Stroke::new(2.0_f32, ACCENT),
        );
    }
    resp
}

/// Clean segmented control (`[ A | B ]`) on a recessed neutral dark track (zero harsh stroke).
pub fn focus_ring(ui: &Ui, response: &Response) {
    if response.has_focus() {
        ui.painter().rect_stroke(
            response.rect,
            CornerRadius::same(4),
            Stroke::new(1.5_f32, ACCENT),
            egui::StrokeKind::Inside,
        );
    }
}

pub fn segmented_control(ui: &mut Ui, options: &[(Option<Icon>, &str)], active: usize) -> Option<usize> {
    let mut clicked = None;
    egui::Frame::NONE
        .fill(BG_INPUT)
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                for (i, (ic, lbl)) in options.iter().enumerate() {
                    let on = i == active;
                    let fg = if on { SEL_TEXT } else { MUTED };
                    let galley = ui
                        .painter()
                        .layout_no_wrap((*lbl).to_string(), FontId::proportional(FONT_SM), fg);
                    let extra = if ic.is_some() { 16.0 } else { 0.0 };
                    let size = Vec2::new(galley.size().x + extra + 16.0, 24.0);
                    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
                    let bg = if on {
                        BG_CARD
                    } else if resp.hovered() {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 10)
                    } else {
                        Color32::TRANSPARENT
                    };
                    if bg != Color32::TRANSPARENT {
                        ui.painter().rect_filled(rect, CornerRadius::same(4), bg);
                    }
                    if on {
                        ui.painter().line_segment(
                            [
                                rect.left_bottom() + Vec2::new(5., -1.),
                                rect.right_bottom() - Vec2::new(5., 1.),
                            ],
                            Stroke::new(2.0_f32, ACCENT),
                        );
                    }
                    focus_ring(ui, &resp);
                    let mut x = rect.left() + 8.0;
                    if let Some(icon) = ic {
                        paint_icon(
                            ui.painter(),
                            Rect::from_center_size(Pos2::new(x + 6.0, rect.center().y), Vec2::splat(12.5)),
                            *icon,
                            if on { ACCENT } else { MUTED },
                        );
                        x += 16.0;
                    }
                    ui.painter().galley(
                        Pos2::new(x, rect.center().y - galley.size().y * 0.5),
                        galley,
                        if !on && resp.hovered() { INK_SUB } else { fg },
                    );
                    if resp.clicked() {
                        clicked = Some(i);
                    }
                }
            });
        });
    clicked
}

/// Primary studio CTA button (Export, Save & Enable, Import).
pub fn primary_button(ui: &mut Ui, icon: Option<Icon>, label: &str, enabled: bool) -> Response {
    let fg = if enabled { ACCENT_TEXT } else { DISABLED };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), bold_font(FONT_MD), fg);
    let extra = if icon.is_some() { 20.0 } else { 0.0 };
    let size = Vec2::new(galley.size().x + extra + 24.0, 30.0);
    let (rect, resp) = ui.allocate_exact_size(
        size,
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let bg = if !enabled {
        BG_CARD
    } else if resp.is_pointer_button_down_on() {
        Color32::from_rgb(76, 138, 222)
    } else if resp.hovered() {
        ACCENT_HOVER
    } else {
        ACCENT
    };
    ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
    let mut x = rect.left() + 12.0;
    if let Some(ic) = icon {
        let ir = Rect::from_center_size(Pos2::new(x + 6.5, rect.center().y), Vec2::splat(14.5));
        paint_icon(ui.painter(), ir, ic, fg);
        x += 20.0;
    }
    ui.painter().galley(
        Pos2::new(x, rect.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    resp
}

/// Borderless darkroom toolbar/chip button with restrained neutral active highlight.
pub fn ghost_button(ui: &mut Ui, icon: Option<Icon>, label: &str, active: bool) -> Response {
    let fg = if active { INK } else { INK_SUB };
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), FontId::proportional(FONT_SM), fg);
    let extra = if icon.is_some() { 18.0 } else { 0.0 };
    let size = Vec2::new(galley.size().x + extra + 16.0, 28.0);
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let bg = if active {
        SEL_BG
    } else if resp.hovered() {
        Color32::from_rgba_unmultiplied(255, 255, 255, 14)
    } else {
        Color32::TRANSPARENT
    };
    if bg != Color32::TRANSPARENT {
        ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
    }
    if active {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(91, 156, 240, 150)),
            egui::StrokeKind::Inside,
        );
    }
    let mut x = rect.left() + 8.0;
    if let Some(ic) = icon {
        let ir = Rect::from_center_size(Pos2::new(x + 6.5, rect.center().y), Vec2::splat(14.0));
        paint_icon(
            ui.painter(),
            ir,
            ic,
            if active {
                ACCENT
            } else if resp.hovered() {
                INK
            } else {
                INK_SUB
            },
        );
        x += 18.0;
    }
    ui.painter().galley(
        Pos2::new(x, rect.center().y - galley.size().y * 0.5),
        galley,
        if resp.hovered() && !active { INK } else { fg },
    );
    resp
}

/// Compact 30x30 icon-only button for header / tool dock actions.
pub fn icon_button(ui: &mut Ui, icon: Icon, tooltip: &str, active: bool, enabled: bool) -> Response {
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::splat(30.0),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let fg = if !enabled {
        DISABLED
    } else if active {
        ACCENT
    } else if resp.hovered() {
        INK
    } else {
        INK_SUB
    };
    if enabled && (active || resp.hovered()) {
        let bg = if active {
            SEL_BG
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 14)
        };
        ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
        if active {
            ui.painter().rect_stroke(
                rect,
                CornerRadius::same(6),
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(91, 156, 240, 140)),
                egui::StrokeKind::Inside,
            );
        }
    }
    paint_icon(
        ui.painter(),
        Rect::from_center_size(rect.center(), Vec2::splat(15.5)),
        icon,
        fg,
    );
    resp.on_hover_text(tooltip)
}

/// Perceptual Mired-space mapping for Kelvin temperature (2000K..12000K)
/// so the photographer's core 4500K..6500K range has generous precision instead of being squashed.
pub fn kelvin_to_norm(k: f32) -> f32 {
    let min_m = 1_000_000.0 / 12000.0; // ~83.3 mired (cool)
    let max_m = 1_000_000.0 / 2000.0; // 500 mired (warm)
    let m = 1_000_000.0 / k.clamp(2000.0, 12000.0);
    // Reverse so left = cool (low K), right = warm (high K) like Lightroom/C1
    // Wait: in Lightroom, left=2000K (blue/cool output), right=12000K (amber/warm output).
    // Use logarithmic mapping around 5500K so 2000..5500 and 5500..12000 are balanced!
    let _ = (min_m, max_m, m);
    let ln_min = 2000.0f32.ln();
    let ln_max = 12000.0f32.ln();
    ((k.clamp(2000.0, 12000.0).ln() - ln_min) / (ln_max - ln_min)).clamp(0.0, 1.0)
}

pub fn norm_to_kelvin(t: f32) -> f32 {
    let ln_min = 2000.0f32.ln();
    let ln_max = 12000.0f32.ln();
    (ln_min + t.clamp(0.0, 1.0) * (ln_max - ln_min)).exp().round().clamp(2000.0, 12000.0)
}

#[derive(Clone, Copy)]
pub struct SliderStyle<'a> {
    pub unit: &'a str,
    pub signed: bool,
    pub perceptual_kelvin: bool,
}

impl Default for SliderStyle<'_> {
    fn default() -> Self {
        Self {
            unit: "",
            signed: false,
            perceptual_kelvin: false,
        }
    }
}

/// Precision two-row Capture One / Dehancer darkroom slider:
/// - Top row: full-width label (zero CJK truncation!) + clickable/editable monospace value with sign & unit
/// - Bottom row: full-width 3px precision track + center tick (even on gradients) + Shift-drag 5x fine tune
/// - Double-click label or track to reset to default.
#[allow(clippy::too_many_arguments)]
pub fn pro_slider(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    decimals: usize,
    disabled: bool,
    gradient: Option<(Color32, Color32, Color32)>,
    changed: &mut bool,
    committed: &mut bool,
) {
    let signed = *range.start() < 0.0 && *range.end() > 0.0;
    pro_slider_styled(
        ui,
        label,
        val,
        range,
        default,
        decimals,
        disabled,
        gradient,
        SliderStyle {
            unit: "",
            signed,
            perceptual_kelvin: false,
        },
        changed,
        committed,
    );
}

#[allow(clippy::too_many_arguments)]
pub fn pro_slider_styled(
    ui: &mut Ui,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    default: f32,
    decimals: usize,
    disabled: bool,
    gradient: Option<(Color32, Color32, Color32)>,
    style: SliderStyle<'_>,
    changed: &mut bool,
    committed: &mut bool,
) {
    let min = *range.start();
    let max = *range.end();
    let span = (max - min).max(1e-5);
    let to_t = |v: f32| -> f32 {
        if style.perceptual_kelvin {
            kelvin_to_norm(v)
        } else {
            ((v - min) / span).clamp(0.0, 1.0)
        }
    };
    let from_t = |t: f32| -> f32 {
        if style.perceptual_kelvin {
            norm_to_kelvin(t)
        } else {
            min + t.clamp(0.0, 1.0) * span
        }
    };
    let quantize = |v: f32| -> f32 {
        let clamped = v.clamp(min, max);
        if decimals == 0 {
            clamped.round()
        } else {
            let mul = 10f32.powi(decimals as i32);
            (clamped * mul).round() / mul
        }
    };

    let row_w = ui.available_width().max(160.0);
    let row_h = if ui.ctx().screen_rect().height() < 760. {
        30.0
    } else {
        34.0
    };
    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(row_w, row_h), Sense::hover());

    let top_rect = Rect::from_min_max(row_rect.min, Pos2::new(row_rect.right(), row_rect.top() + 17.0));
    let val_rect = Rect::from_min_max(
        Pos2::new(row_rect.right() - 68.0, row_rect.top()),
        Pos2::new(row_rect.right(), row_rect.top() + 17.0),
    );
    let label_rect = Rect::from_min_max(
        row_rect.min,
        Pos2::new(val_rect.left() - 4.0, row_rect.top() + 17.0),
    );
    let track_rect = Rect::from_min_max(
        Pos2::new(row_rect.left(), row_rect.top() + 17.0),
        row_rect.max,
    );

    let base_id = ui.id().with("psl").with(label);
    let edit_flag_id = base_id.with("editing");
    let edit_buf_id = base_id.with("buf");
    let drag_anchor_id = base_id.with("anchor");
    let mut is_editing = !disabled && ui.data(|d| d.get_temp::<bool>(edit_flag_id).unwrap_or(false));

    let label_resp = ui.interact(label_rect, base_id.with("lbl"), Sense::click());
    let track_resp = ui.interact(
        track_rect,
        base_id.with("trk"),
        if disabled { Sense::hover() } else { Sense::click_and_drag() },
    );

    if !disabled && (label_resp.double_clicked() || track_resp.double_clicked()) {
        *val = default;
        *changed = true;
        *committed = true;
        is_editing = false;
        ui.data_mut(|d| d.insert_temp(edit_flag_id, false));
    } else if !disabled {
        let shift = ui.input(|i| i.modifiers.shift);
        let pad = 5.0;
        let usable = (track_rect.width() - pad * 2.0).max(1.0);
        if track_resp.drag_started() {
            if let Some(pos) = track_resp.interact_pointer_pos() {
                if shift {
                    ui.data_mut(|d| d.insert_temp(drag_anchor_id, (pos.x, to_t(*val))));
                } else {
                    let t = ((pos.x - (track_rect.left() + pad)) / usable).clamp(0.0, 1.0);
                    let next = quantize(from_t(t));
                    ui.data_mut(|d| d.insert_temp(drag_anchor_id, (pos.x, to_t(next))));
                    if (next - *val).abs() > 1e-5 {
                        *val = next;
                        *changed = true;
                    }
                }
            }
        } else if track_resp.dragged() {
            if let Some(pos) = track_resp.interact_pointer_pos() {
                let next = if shift {
                    let (ax, at) = ui
                        .data(|d| d.get_temp::<(f32, f32)>(drag_anchor_id))
                        .unwrap_or((pos.x, to_t(*val)));
                    let dt = (pos.x - ax) / (usable * 5.0);
                    quantize(from_t((at + dt).clamp(0.0, 1.0)))
                } else {
                    let t = ((pos.x - (track_rect.left() + pad)) / usable).clamp(0.0, 1.0);
                    let nv = quantize(from_t(t));
                    ui.data_mut(|d| d.insert_temp(drag_anchor_id, (pos.x, to_t(nv))));
                    nv
                };
                if (next - *val).abs() > 1e-5 {
                    *val = next;
                    *changed = true;
                }
            }
        } else if track_resp.clicked() {
            if let Some(pos) = track_resp.interact_pointer_pos() {
                let t = ((pos.x - (track_rect.left() + pad)) / usable).clamp(0.0, 1.0);
                let next = quantize(from_t(t));
                if (next - *val).abs() > 1e-5 {
                    *val = next;
                    *changed = true;
                }
            }
        }
        if track_resp.drag_stopped() || track_resp.clicked() {
            *committed = true;
        }
    }

    let is_modified = (*val - default).abs() > if decimals == 0 { 0.4 } else { 0.004 };

    // Top-left label
    let lcol = if disabled {
        DISABLED
    } else if track_resp.hovered() || track_resp.dragged() {
        INK
    } else {
        INK_SUB
    };
    ui.painter().text(
        Pos2::new(label_rect.left(), top_rect.center().y),
        egui::Align2::LEFT_CENTER,
        label,
        FontId::proportional(FONT_SM),
        lcol,
    );

    // Top-right clickable / inline-editable tabular value readout
    if is_editing {
        let mut buf = ui.data(|d| d.get_temp::<String>(edit_buf_id)).unwrap_or_else(|| {
            if decimals == 0 {
                format!("{:.0}", *val)
            } else {
                format!("{:.prec$}", *val, prec = decimals)
            }
        });
        let edit_id = base_id.with("val_input");
        let mut done = false;
        let mut cancel = false;
        ui.allocate_new_ui(egui::UiBuilder::new().max_rect(val_rect), |ui| {
            let te = ui.add(
                egui::TextEdit::singleline(&mut buf)
                    .id(edit_id)
                    .font(FontId::monospace(FONT_XS))
                    .horizontal_align(egui::Align::RIGHT)
                    .margin(egui::Margin::symmetric(4, 1))
                    .desired_width(val_rect.width()),
            );
            if !te.has_focus() && !te.lost_focus() {
                te.request_focus();
            }
            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancel = true;
            } else if ui.input(|i| i.key_pressed(egui::Key::Enter)) || te.lost_focus() {
                done = true;
            }
        });
        if cancel {
            ui.data_mut(|d| d.insert_temp(edit_flag_id, false));
        } else if done {
            let cleaned = buf
                .trim()
                .trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if let Ok(parsed) = cleaned.parse::<f32>() {
                let next = quantize(parsed);
                if (next - *val).abs() > 1e-5 {
                    *val = next;
                    *changed = true;
                }
                *committed = true;
            }
            ui.data_mut(|d| d.insert_temp(edit_flag_id, false));
        } else {
            ui.data_mut(|d| d.insert_temp(edit_buf_id, buf));
        }
    } else {
        let vresp = ui.interact(
            val_rect,
            base_id.with("val_click"),
            if disabled { Sense::hover() } else { Sense::click() },
        );
        if !disabled && vresp.clicked() {
            let init = if decimals == 0 {
                format!("{:.0}", *val)
            } else {
                format!("{:.prec$}", *val, prec = decimals)
            };
            ui.data_mut(|d| {
                d.insert_temp(edit_flag_id, true);
                d.insert_temp(edit_buf_id, init);
            });
        }
        let num_str = if decimals == 0 {
            if style.signed && val.round() > 0.0 {
                format!("+{:.0}", *val)
            } else {
                format!("{:.0}", *val)
            }
        } else if style.signed && *val > 0.0005 {
            format!("+{:.prec$}", *val, prec = decimals)
        } else {
            format!("{:.prec$}", *val, prec = decimals)
        };
        let txt = if style.unit.is_empty() {
            num_str
        } else {
            format!("{num_str}{}", style.unit)
        };
        if vresp.hovered() && !disabled {
            ui.painter().rect_filled(val_rect, CornerRadius::same(4), BG_HOVER);
        }
        ui.painter().text(
            Pos2::new(val_rect.right() - 2.0, top_rect.center().y),
            egui::Align2::RIGHT_CENTER,
            txt,
            FontId::monospace(FONT_XS),
            if disabled {
                DISABLED
            } else if is_modified {
                ACCENT
            } else {
                MUTED
            },
        );
    }

    let p = ui.painter();
    // Bottom full-width 3px track
    let pad = 5.0;
    let x0 = track_rect.left() + pad;
    let x1 = track_rect.right() - pad;
    let cy = track_rect.center().y;
    let bar = Rect::from_min_max(Pos2::new(x0, cy - 1.5), Pos2::new(x1, cy + 1.5));
    let t_def = to_t(default);
    let t_val = to_t(*val);

    if let Some((c0, c1, c2)) = gradient {
        let steps = 24usize;
        for i in 0..steps {
            let ta = i as f32 / steps as f32;
            let tb = (i + 1) as f32 / steps as f32;
            let tm = (ta + tb) * 0.5;
            let col = if tm < 0.5 {
                lerp_color(c0, c1, tm * 2.0)
            } else {
                lerp_color(c1, c2, (tm - 0.5) * 2.0)
            };
            let seg = Rect::from_min_max(
                Pos2::new(x0 + ta * (x1 - x0), bar.top()),
                Pos2::new(x0 + tb * (x1 - x0) + 0.5, bar.bottom()),
            );
            p.rect_filled(seg, 0.0, col);
        }
        // Subtle default/center notch even on gradient tracks
        if t_def > 0.05 && t_def < 0.95 {
            let tx = x0 + t_def * (x1 - x0);
            p.line_segment(
                [Pos2::new(tx, cy - 4.0), Pos2::new(tx, cy + 4.0)],
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(232, 232, 232, 130)),
            );
        }
    } else {
        p.rect_filled(bar, 1.5, Color32::from_rgb(66, 66, 66));
        if t_def > 0.05 && t_def < 0.95 {
            let tx = x0 + t_def * (x1 - x0);
            p.line_segment(
                [Pos2::new(tx, cy - 3.8), Pos2::new(tx, cy + 3.8)],
                Stroke::new(1.0_f32, Color32::from_rgb(104, 104, 104)),
            );
        }
        let fx0 = x0 + t_def.min(t_val) * (x1 - x0);
        let fx1 = x0 + t_def.max(t_val) * (x1 - x0);
        if (fx1 - fx0) > 1.0 {
            p.rect_filled(
                Rect::from_min_max(Pos2::new(fx0, bar.top()), Pos2::new(fx1, bar.bottom())),
                1.5,
                if disabled { DISABLED } else { ACCENT },
            );
        }
    }

    // Precision 10px circular thumb
    let thumb_c = Pos2::new(x0 + t_val * (x1 - x0), cy);
    let active = !disabled && (track_resp.hovered() || track_resp.dragged());
    if active {
        p.circle_filled(thumb_c, 8.5, Color32::from_rgba_unmultiplied(91, 156, 240, 48));
    }
    p.circle_filled(
        thumb_c,
        4.8,
        if disabled {
            DISABLED
        } else if active {
            Color32::WHITE
        } else {
            Color32::from_rgb(220, 220, 220)
        },
    );
    p.circle_stroke(thumb_c, 4.8, Stroke::new(1.0_f32, LINE_DARK));
}

/// Interactive 2D Color Grading Wheel (Shadows / Midtones / Highlights).
/// Drag inside the wheel to set hue (0..360) and saturation (0..100); double-click to reset.
pub fn color_wheel(
    ui: &mut Ui,
    id_salt: &str,
    hue: &mut f32,
    sat: &mut f32,
    disabled: bool,
    changed: &mut bool,
    committed: &mut bool,
) {
    let size = 136.0;
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::splat(size),
        if disabled { Sense::hover() } else { Sense::click_and_drag() },
    );
    let center = rect.center();
    let outer_r = size * 0.46;
    let inner_r = outer_r - 8.0;

    if !disabled {
        if resp.double_clicked() {
            *hue = 0.0;
            *sat = 0.0;
            *changed = true;
            *committed = true;
        } else if resp.clicked() || resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let d = pos - center;
                let dist = d.length();
                let mut angle = (-d.y).atan2(d.x).to_degrees();
                if angle < 0.0 {
                    angle += 360.0;
                }
                let next_sat = ((dist / inner_r).clamp(0.0, 1.0) * 100.0).round();
                let next_hue = if next_sat < 0.5 { 0.0 } else { angle.round() % 360.0 };
                if (next_hue - *hue).abs() > 0.1 || (next_sat - *sat).abs() > 0.1 {
                    *hue = next_hue;
                    *sat = next_sat;
                    *changed = true;
                }
            }
        }
        if resp.drag_stopped() || resp.clicked() {
            *committed = true;
        }
    }

    let p = ui.painter();
    // Neutral recessed darkroom disc
    p.circle_filled(center, outer_r, BG_INPUT);

    // Subtle 36-segment calibrated hue ring on perimeter
    let segs = 36usize;
    for i in 0..segs {
        let a0 = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let deg = (i as f32 + 0.5) / segs as f32 * 360.0;
        let col = hsv_to_color32(deg, 0.58, 0.72);
        let p0 = center + Vec2::new(a0.cos() * (outer_r - 3.5), -a0.sin() * (outer_r - 3.5));
        let p1 = center + Vec2::new(a1.cos() * (outer_r - 3.5), -a1.sin() * (outer_r - 3.5));
        p.line_segment([p0, p1], Stroke::new(5.5_f32, col));
    }
    p.circle_stroke(center, inner_r, Stroke::new(1.0_f32, LINE));
    p.circle_stroke(center, inner_r * 0.5, Stroke::new(1.0_f32, LINE_SUBTLE));
    p.line_segment(
        [Pos2::new(center.x - inner_r, center.y), Pos2::new(center.x + inner_r, center.y)],
        Stroke::new(1.0_f32, LINE_SUBTLE),
    );
    p.line_segment(
        [Pos2::new(center.x, center.y - inner_r), Pos2::new(center.x, center.y + inner_r)],
        Stroke::new(1.0_f32, LINE_SUBTLE),
    );

    // Vector line from center to current hue/sat puck
    let rad = (*sat / 100.0).clamp(0.0, 1.0) * inner_r;
    let ang = hue.to_radians();
    let puck = center + Vec2::new(ang.cos() * rad, -ang.sin() * rad);
    let puck_col = if *sat > 0.5 {
        hsv_to_color32(*hue, (*sat / 100.0).clamp(0.25, 0.9), 0.92)
    } else {
        INK_SUB
    };
    if rad > 2.0 {
        p.line_segment([center, puck], Stroke::new(1.2_f32, puck_col));
    }
    p.circle_filled(puck, 5.5, puck_col);
    p.circle_stroke(puck, 5.5, Stroke::new(1.5_f32, Color32::WHITE));
    let _ = id_salt;
}

pub fn hsv_to_color32(h_deg: f32, s: f32, v: f32) -> Color32 {
    let h = ((h_deg % 360.0) + 360.0) % 360.0;
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as i32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b + m) * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgb(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()))
}

/// Generate PortraitLab's signature 64x64 6-blade aperture icon for the native OS titlebar & taskbar.
pub fn build_app_icon() -> egui::IconData {
    let n = 64u32;
    let mut rgba = vec![0u8; (n * n * 4) as usize];
    for j in 0..n {
        for i in 0..n {
            let mut rgb = [0.0f32; 3];
            let mut count = 0.0f32;
            for k in 0..16 {
                let x = (i as f32 + ((k % 4) as f32 + 0.5) / 4.0) * 2.0 / n as f32 - 1.0;
                let y = (j as f32 + ((k / 4) as f32 + 0.5) / 4.0) * 2.0 / n as f32 - 1.0;
                let ox = (x.abs() - 0.74).max(0.0);
                let oy = (y.abs() - 0.74).max(0.0);
                if ox.hypot(oy) > 0.234 {
                    continue;
                }
                let radius = x.hypot(y);
                let bg = [24.0 - 8.0 * y, 32.0 - 9.0 * y, 46.0 - 10.0 * y];
                let col = if radius > 0.76 {
                    bg
                } else {
                    let turn = PI / 3.0;
                    let phase = y.atan2(x) - (0.295 / radius.max(0.295)).acos();
                    let sector = (phase / turn).floor();
                    let angle = (sector + 1.0) * turn;
                    let a = x * angle.cos() + y * angle.sin();
                    let b = x * (angle - turn).cos() + y * (angle - turn).sin();
                    if a < 0.295 + 0.032 || b > 0.295 - 0.032 {
                        bg
                    } else {
                        let light = (1.0 - y) * 0.5;
                        [66.0 + 102.0 * light, 139.0 + 76.0 * light, 245.0 + 10.0 * light]
                    }
                };
                count += 1.0;
                for t in 0..3 {
                    rgb[t] += col[t];
                }
            }
            let p = ((j * n + i) * 4) as usize;
            if count > 0.0 {
                for t in 0..3 {
                    rgba[p + t] = (rgb[t] / count).clamp(0.0, 255.0) as u8;
                }
            }
            rgba[p + 3] = (count * 255.0 / 16.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    egui::IconData {
        rgba,
        width: n,
        height: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kelvin_perceptual_roundtrip_gives_generous_midrange() {
        for &k in &[2000.0f32, 3200.0, 4500.0, 5500.0, 6500.0, 9000.0, 12000.0] {
            let back = norm_to_kelvin(kelvin_to_norm(k));
            assert!((back - k).abs() <= 2.0, "kelvin {k} -> {back}");
        }
        // 4500K..6500K should occupy >20% of the track (vs 20% linear) and 5500K near center
        let t55 = kelvin_to_norm(5500.0);
        assert!(t55 > 0.50 && t55 < 0.62, "5500K norm={t55}");
    }
}
