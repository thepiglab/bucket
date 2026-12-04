//! Pure-Rust QC PNG renderer (--qc): dark 2x3 hemisphere diagnostic panel with
//! endocranial relief hillshade, inferno V(x) likelihood, Strahler-colored connected
//! arterial tree polylines, and crisp bitmap labels.

use crate::img::gradient_2d;
use crate::math::median_f32;
use crate::tree::{HemisphereQc, Segment3d};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

struct Canvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for p in rgb.chunks_exact_mut(3) {
            p.copy_from_slice(&bg);
        }
        Self { w, h, rgb }
    }

    #[inline]
    fn set_px(&mut self, x: isize, y: isize, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = (y as usize * self.w + x as usize) * 3;
            self.rgb[i] = c[0];
            self.rgb[i + 1] = c[1];
            self.rgb[i + 2] = c[2];
        }
    }

    #[inline]
    fn blend_px(&mut self, x: isize, y: isize, c: [u8; 3], a: f32) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let a = a.clamp(0.0, 1.0);
            let i = (y as usize * self.w + x as usize) * 3;
            for ch in 0..3 {
                let dst = self.rgb[i + ch] as f32;
                let src = c[ch] as f32;
                self.rgb[i + ch] = (dst * (1.0 - a) + src * a).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    fn draw_disc(&mut self, cx: f32, cy: f32, r: f32, c: [u8; 3], alpha: f32) {
        let r_ceil = (r + 1.0).ceil() as isize;
        let x0 = cx.round() as isize;
        let y0 = cy.round() as isize;
        for dy in -r_ceil..=r_ceil {
            for dx in -r_ceil..=r_ceil {
                let d = ((x0 + dx) as f32 - cx).hypot((y0 + dy) as f32 - cy);
                if d <= r + 0.6 {
                    let cov = (r + 0.6 - d).clamp(0.0, 1.0) * alpha;
                    self.blend_px(x0 + dx, y0 + dy, c, cov);
                }
            }
        }
    }

    fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, width: f32, c: [u8; 3], alpha: f32) {
        let dist = (x1 - x0).hypot(y1 - y0);
        let steps = (dist * 2.0).ceil().max(1.0) as usize;
        let rad = width * 0.5;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let px = x0 + (x1 - x0) * t;
            let py = y0 + (y1 - y0) * t;
            self.draw_disc(px, py, rad, c, alpha);
        }
    }

    fn draw_star(&mut self, cx: f32, cy: f32, r: f32, fill: [u8; 3], rim: [u8; 3]) {
        self.draw_disc(cx, cy, r + 1.4, rim, 1.0);
        self.draw_disc(cx, cy, r, fill, 1.0);
        for k in 0..4 {
            let ang = (k as f32) * std::f32::consts::FRAC_PI_4;
            let dx = ang.cos() * (r + 3.0);
            let dy = ang.sin() * (r + 3.0);
            self.draw_line(cx - dx, cy - dy, cx + dx, cy + dy, 1.4, fill, 0.95);
        }
    }

    fn draw_text(&mut self, x: isize, y: isize, scale: isize, text: &str, color: [u8; 3]) {
        let mut cursor = x;
        for ch in text.chars() {
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                self.set_px(
                                    cursor + col as isize * scale + sx,
                                    y + row as isize * scale + sy,
                                    color,
                                );
                            }
                        }
                    }
                }
            }
            cursor += 6 * scale;
        }
    }
}

/// 9-stop inferno colormap approximation.
fn inferno_rgb(v: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 9] = [
        [0.0, 0.0, 4.0],
        [28.0, 12.0, 68.0],
        [87.0, 16.0, 110.0],
        [146.0, 38.0, 102.0],
        [203.0, 65.0, 73.0],
        [237.0, 105.0, 37.0],
        [251.0, 155.0, 6.0],
        [247.0, 211.0, 64.0],
        [252.0, 255.0, 164.0],
    ];
    let t = v.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i = (t.floor() as usize).min(STOPS.len() - 2);
    let f = t - i as f32;
    [
        (STOPS[i][0] * (1.0 - f) + STOPS[i + 1][0] * f) as u8,
        (STOPS[i][1] * (1.0 - f) + STOPS[i + 1][1] * f) as u8,
        (STOPS[i][2] * (1.0 - f) + STOPS[i + 1][2] * f) as u8,
    ]
}

fn strahler_style(order: u32) -> ([u8; 3], f32) {
    if order >= 4 {
        ([0, 255, 119], 2.6)
    } else if order == 3 {
        ([0, 229, 255], 2.1)
    } else if order == 2 {
        ([85, 204, 255], 1.6)
    } else {
        ([255, 238, 51], 1.2)
    }
}

pub fn save_qc_png(
    path: &Path,
    stem: &str,
    left: &HemisphereQc,
    right: &HemisphereQc,
) -> Result<(), String> {
    let n = left.n_grid;
    let pad = 20usize;
    let top_bar = 44usize;
    let row_hdr = 24usize;
    let w = pad * 4 + n * 3;
    let h = top_bar + pad * 2 + (row_hdr + n) * 2 + pad;

    let mut c = Canvas::new(w, h, [17, 17, 20]);
    c.draw_text(
        pad as isize,
        14,
        2,
        &format!("{} - ROOTED GEODESIC CONNECTED MMA TREE (RUST)", stem.to_uppercase()),
        [240, 244, 250],
    );

    for (row_idx, (side_label, qc)) in [("LEFT", left), ("RIGHT", right)].iter().enumerate() {
        let y_hdr = top_bar + row_idx * (row_hdr + n + pad);
        let y_img = y_hdr + row_hdr;

        // Compute hillshade from valid r_in
        let mut valid_vals: Vec<f32> = qc
            .r_in
            .iter()
            .zip(qc.valid.iter())
            .filter_map(|(&r, &ok)| if ok && r.is_finite() { Some(r) } else { None })
            .collect();
        let med = median_f32(&mut valid_vals) as f32;
        let r_fill: Vec<f32> = qc
            .r_in
            .iter()
            .zip(qc.valid.iter())
            .map(|(&r, &ok)| if ok && r.is_finite() { r } else { med })
            .collect();
        let (gy, gx) = gradient_2d(&r_fill, n, n);

        let x_cols = [pad, pad * 2 + n, pad * 3 + n * 2];

        c.draw_text(
            x_cols[0] as isize,
            y_hdr as isize + 5,
            2,
            &format!("{} - ENDOCRANIAL RELIEF", side_label),
            [230, 230, 235],
        );
        c.draw_text(
            x_cols[1] as isize,
            y_hdr as isize + 5,
            2,
            "VASCULAR LIKELIHOOD V(X) + ROOT",
            [230, 230, 235],
        );
        c.draw_text(
            x_cols[2] as isize,
            y_hdr as isize + 5,
            2,
            &format!(
                "{} COMP | {} EDGES | {:.0}MM (S{})",
                qc.components_3d, qc.edges, qc.total_mm, qc.max_strahler
            ),
            [170, 255, 204],
        );

        // Render pixels (origin="lower" -> flip Y inside each panel)
        for py in 0..n {
            let canvas_y = y_img + (n - 1 - py);
            for px in 0..n {
                let idx = py * n + px;
                let hill = (-(gx[idx] * 0.7 + gy[idx] * 0.7)).clamp(-0.45, 0.45);
                let g = (((hill + 0.45) / 0.90) * 255.0).round().clamp(0.0, 255.0) as u8;
                let gray = [g, g, g];
                c.set_px((x_cols[0] + px) as isize, canvas_y as isize, gray);
                c.set_px((x_cols[1] + px) as isize, canvas_y as isize, inferno_rgb(qc.v_field[idx]));
                c.set_px((x_cols[2] + px) as isize, canvas_y as isize, gray);
            }
        }

        // Root star on V(x)
        let rx = (x_cols[1] + qc.root_yx.1) as f32;
        let ry = (y_img + (n - 1 - qc.root_yx.0)) as f32;
        c.draw_star(rx, ry, 4.0, [0, 255, 102], [0, 0, 0]);

        // Connected tree polylines (low order first so main trunks sit on top)
        let mut ordered: Vec<&Segment3d> = qc.vault_segments.iter().collect();
        ordered.sort_by_key(|s| s.strahler_order);
        for seg in ordered {
            let (col, lw) = strahler_style(seg.strahler_order);
            for w2 in seg.path_2d.windows(2) {
                let x0 = (x_cols[2] + w2[0].1) as f32;
                let y0 = (y_img + (n - 1 - w2[0].0)) as f32;
                let x1 = (x_cols[2] + w2[1].1) as f32;
                let y1 = (y_img + (n - 1 - w2[1].0)) as f32;
                c.draw_line(x0, y0, x1, y1, lw, col, 0.95);
            }
        }
        let rx2 = (x_cols[2] + qc.root_yx.1) as f32;
        let ry2 = (y_img + (n - 1 - qc.root_yx.0)) as f32;
        c.draw_star(rx2, ry2, 4.0, [255, 68, 255], [255, 255, 255]);
    }

    let file = File::create(path).map_err(|e| format!("create QC {}: {e}", path.display()))?;
    let bw = BufWriter::new(file);
    let mut enc = png::Encoder::new(bw, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(&c.rgb).map_err(|e| e.to_string())?;
    Ok(())
}

/// Minimal 5x7 uppercase ASCII bitmap font for panel headers.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        _ => [0x00; 7],
    }
}
