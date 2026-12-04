//! Pure non-ML Classical Motor Cortex (M1) Segmentation Engine (Native CLI + Browser WASM).
//!
//! Zero neural networks, zero learned weights — 100% classical geometry, PDE registration,
//! and graph-geodesic image processing ported directly from `tools/m1_classical/`:
//!   Stage 0: 3-axis anatomical `BrainFrame` (closed-ring skull cavity + surgical vault-only
//!            2D convex-hull open-ring rescue + adaptive HU/CTA calibration + intact-ring
//!            midsagittal plane + bone-defined whole-cavity PCA sagittal pitch).
//!   Stage 1: 4 modality-invariant structural channels on canonical 1.5 mm grid (`102x120x80`):
//!            `[sdf_ic, hu_norm, csf_vent, sulc_3d]` + clipped-FOV air-cut mask (`in_fov`).
//!   Stage 2: Multi-scale 12-DOF hydrocephalus-safe, FOV-aware Levenberg-Marquardt affine.
//!   Stage 3: Multi-scale Symmetric Diffeomorphic Thirion Demons (`6 mm -> 3 mm -> 1.5 mm`
//!            upper-vault crop) with scaling-and-squaring `exp(u)` updates.
//!   Stage 4A: 3D Geodesic Sulcal-Barrier Snap (multi-source binary-heap Dijkstra) snapping
//!            the M1/S1 boundary onto the patient's darkest 3D CSF cleft.
//!   Stage 4B: Native-resolution upsampling + M1-vs-S1 competition + CTA-safe parenchyma gate
//!            + ~1 mm physical closing + connected-component pruning.

use crate::img::{
    binary_fill_holes_2d, edt_3d_aniso, for_each_chunk_mut, gaussian_filter_3d,
    gaussian_filter_3d_into, label_2d, label_3d, map_range, reflect_idx, trilinear_sample_c,
};
use crate::math::{mat4_inv_affine, mat4_mul_pt, percentile_f32, Mat4};
use crate::tree::VolumeGrid;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

pub const TPL_ISO: f64 = 1.5;
pub const TPL_LO: [f64; 3] = [-76.5, -93.0, -114.0];
pub const TPL_DIMS: [usize; 3] = [102, 120, 80];

/// Decoded canonical classical template (`M1CT` binary format, zero ML weights).
pub struct M1ClassicalTemplate {
    pub dims: [usize; 3],
    pub iso: f64,
    pub lo: [f64; 3],
    /// 4 structural channels: `[sdf_ic, hu_norm, csf_vent, sulc_3d]` (C-order `[nx, ny, nz]`).
    pub channels: [Vec<f32>; 4],
    /// 4 canonical solid-gyrus label priors: `[m1_l, m1_r, s1_l, s1_r]`.
    pub labels: [Vec<f32>; 4],
}

impl M1ClassicalTemplate {
    /// Parse an uncompressed `M1CT` v1 byte stream.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 104 {
            return Err("M1CT template too short".to_string());
        }
        if &bytes[0..4] != b"M1CT" {
            return Err("Invalid M1CT magic header (decompress gzip first if needed)".to_string());
        }
        let u32_le = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let f32_le = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());

        let version = u32_le(4);
        if version != 1 {
            return Err(format!("Unsupported M1CT version {version}"));
        }
        let dims = [u32_le(8) as usize, u32_le(12) as usize, u32_le(16) as usize];
        if dims != TPL_DIMS {
            return Err(format!("Expected template dims {:?}, got {:?}", TPL_DIMS, dims));
        }
        let iso = f32_le(20) as f64;
        let lo = [f32_le(24) as f64, f32_le(28) as f64, f32_le(32) as f64];
        let n_ch = u32_le(36) as usize;
        if n_ch != 8 {
            return Err(format!("Expected 8 template channels, got {n_ch}"));
        }

        let n_vox = dims[0] * dims[1] * dims[2];
        let expect_len = 104 + 8 * n_vox;
        if bytes.len() < expect_len {
            return Err(format!("Truncated M1CT payload: {} < {}", bytes.len(), expect_len));
        }

        let mut quant = [(0.0f32, 0.0f32); 8];
        for c in 0..8 {
            quant[c] = (f32_le(40 + c * 8), f32_le(44 + c * 8));
        }

        let decode = |c: usize| -> Vec<f32> {
            let (vmin, scale) = quant[c];
            let src = &bytes[104 + c * n_vox..104 + (c + 1) * n_vox];
            src.iter().map(|&q| vmin + (q as f32) * scale).collect()
        };

        Ok(Self {
            dims,
            iso,
            lo,
            channels: [decode(0), decode(1), decode(2), decode(3)],
            labels: [decode(4), decode(5), decode(6), decode(7)],
        })
    }
}

#[derive(Clone, Debug)]
pub struct M1ClassicalConfig {
    pub affine_iters_coarse: usize,
    pub affine_iters_mid: usize,
    pub iters_4x: usize,
    pub iters_2x: usize,
    pub iters_1x: usize,
    pub sigma_fluid: f64,
    pub sigma_diff_coarse: f64,
    pub sigma_diff_fine: f64,
    pub max_step_vox: f32,
    pub alpha_reg: f32,
    pub prob_thr: f32,
    pub s1_margin: f32,
    pub use_sulc_snap: bool,
    pub csf_cut_rel_hu: f32,
}

impl Default for M1ClassicalConfig {
    fn default() -> Self {
        Self {
            affine_iters_coarse: 18,
            affine_iters_mid: 14,
            iters_4x: 24,
            iters_2x: 20,
            iters_1x: 12,
            sigma_fluid: 1.6,
            sigma_diff_coarse: 1.8,
            sigma_diff_fine: 1.15,
            max_step_vox: 1.25,
            alpha_reg: 1.8,
            prob_thr: 0.34,
            s1_margin: 0.0,
            use_sulc_snap: true,
            csf_cut_rel_hu: -11.5,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct M1ClassicalStats {
    pub left_cm3: f64,
    pub right_cm3: f64,
    pub vertex_cut: bool,
    pub is_cta: bool,
    pub yaw_deg: f64,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub hu_par: f64,
    pub hu_mad: f64,
}

#[derive(Clone)]
pub struct BrainFrame {
    pub r: [[f64; 3]; 3],
    pub origin_w: [f64; 3],
    pub hu_par: f64,
    pub hu_mad: f64,
    pub is_cta: bool,
    pub yaw_deg: f64,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub vertex_cut: bool,
    pub ic_d: Vec<bool>,
    pub dims_d: [usize; 3],
    pub aff_d: Mat4,
    pub sp_d: [f64; 3],
}

impl BrainFrame {
    #[inline]
    pub fn brain_to_world(&self, b: [f64; 3]) -> [f64; 3] {
        [
            self.origin_w[0] + self.r[0][0] * b[0] + self.r[1][0] * b[1] + self.r[2][0] * b[2],
            self.origin_w[1] + self.r[0][1] * b[0] + self.r[1][1] * b[1] + self.r[2][1] * b[2],
            self.origin_w[2] + self.r[0][2] * b[0] + self.r[1][2] * b[1] + self.r[2][2] * b[2],
        ]
    }
}

// ============================================================================
// Low-level 2D/3D morphological, sampling, gradient, and linear algebra ops
// ============================================================================

#[inline]
fn idx3(x: usize, y: usize, z: usize, ny: usize, nz: usize) -> usize {
    (x * ny + y) * nz + z
}

/// Fast trilinear sampling matching `scipy.ndimage.map_coordinates(..., order=1, mode="nearest")`.
#[inline]
fn trilinear_nearest(vol: &[f32], dims: [usize; 3], x: f32, y: f32, z: f32) -> f32 {
    let [nx, ny, nz] = dims;
    let xc = x.clamp(0.0, (nx - 1) as f32);
    let yc = y.clamp(0.0, (ny - 1) as f32);
    let zc = z.clamp(0.0, (nz - 1) as f32);
    let x0 = xc as usize;
    let y0 = yc as usize;
    let z0 = zc as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);
    let fx = xc - x0 as f32;
    let fy = yc - y0 as f32;
    let fz = zc - z0 as f32;
    let mx = 1.0 - fx;
    let my = 1.0 - fy;
    let mz = 1.0 - fz;

    let yz = ny * nz;
    let i00 = x0 * yz + y0 * nz;
    let i01 = x0 * yz + y1 * nz;
    let i10 = x1 * yz + y0 * nz;
    let i11 = x1 * yz + y1 * nz;

    let c00 = vol[i00 + z0] * mz + vol[i00 + z1] * fz;
    let c01 = vol[i01 + z0] * mz + vol[i01 + z1] * fz;
    let c10 = vol[i10 + z0] * mz + vol[i10 + z1] * fz;
    let c11 = vol[i11 + z0] * mz + vol[i11 + z1] * fz;
    let c0 = c00 * my + c01 * fy;
    let c1 = c10 * my + c11 * fy;
    c0 * mx + c1 * fx
}

/// 2D separable 8-connected (3x3 square) dilation with zero border.
fn binary_dilate_2d_sq(src: &[bool], nx: usize, ny: usize, iters: usize) -> Vec<bool> {
    let mut cur = src.to_vec();
    let mut tmp = vec![false; nx * ny];
    for _ in 0..iters {
        for x in 0..nx {
            let row = x * ny;
            for y in 0..ny {
                tmp[row + y] = cur[row + y]
                    || (y > 0 && cur[row + y - 1])
                    || (y + 1 < ny && cur[row + y + 1]);
            }
        }
        for x in 0..nx {
            let row = x * ny;
            for y in 0..ny {
                cur[row + y] = tmp[row + y]
                    || (x > 0 && tmp[(x - 1) * ny + y])
                    || (x + 1 < nx && tmp[(x + 1) * ny + y]);
            }
        }
    }
    cur
}

/// 2D separable 8-connected (3x3 square) erosion with zero border.
fn binary_erode_2d_sq(src: &[bool], nx: usize, ny: usize, iters: usize) -> Vec<bool> {
    let mut cur = src.to_vec();
    let mut tmp = vec![false; nx * ny];
    for _ in 0..iters {
        for x in 0..nx {
            let row = x * ny;
            for y in 0..ny {
                tmp[row + y] = cur[row + y]
                    && (y > 0 && cur[row + y - 1])
                    && (y + 1 < ny && cur[row + y + 1]);
            }
        }
        for x in 0..nx {
            let row = x * ny;
            for y in 0..ny {
                cur[row + y] = tmp[row + y]
                    && (x > 0 && tmp[(x - 1) * ny + y])
                    && (x + 1 < nx && tmp[(x + 1) * ny + y]);
            }
        }
    }
    cur
}

fn binary_closing_2d_sq(src: &[bool], nx: usize, ny: usize, iters: usize) -> Vec<bool> {
    let d = binary_dilate_2d_sq(src, nx, ny, iters);
    binary_erode_2d_sq(&d, nx, ny, iters)
}

fn binary_opening_2d_sq(src: &[bool], nx: usize, ny: usize, iters: usize) -> Vec<bool> {
    let e = binary_erode_2d_sq(src, nx, ny, iters);
    binary_dilate_2d_sq(&e, nx, ny, iters)
}

/// 3D 6-connected binary dilation (border=false).
fn binary_dilate_3d_6(src: &[bool], dims: [usize; 3], iters: usize) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let mut cur = src.to_vec();
    let mut next = vec![false; nx * ny * nz];
    for _ in 0..iters {
        for x in 0..nx {
            for y in 0..ny {
                let row = (x * ny + y) * nz;
                for z in 0..nz {
                    let i = row + z;
                    next[i] = cur[i]
                        || (x > 0 && cur[i - ny * nz])
                        || (x + 1 < nx && cur[i + ny * nz])
                        || (y > 0 && cur[i - nz])
                        || (y + 1 < ny && cur[i + nz])
                        || (z > 0 && cur[i - 1])
                        || (z + 1 < nz && cur[i + 1]);
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// 3D 6-connected binary erosion (border=false).
fn binary_erode_3d_6(src: &[bool], dims: [usize; 3], iters: usize) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let mut cur = src.to_vec();
    let mut next = vec![false; nx * ny * nz];
    for _ in 0..iters {
        for x in 0..nx {
            for y in 0..ny {
                let row = (x * ny + y) * nz;
                for z in 0..nz {
                    let i = row + z;
                    next[i] = cur[i]
                        && x > 0
                        && x + 1 < nx
                        && y > 0
                        && y + 1 < ny
                        && z > 0
                        && z + 1 < nz
                        && cur[i - ny * nz]
                        && cur[i + ny * nz]
                        && cur[i - nz]
                        && cur[i + nz]
                        && cur[i - 1]
                        && cur[i + 1];
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Fast pure-Rust 2D Convex Hull rasterization via Andrew's monotone chain (< 0.1 ms/slice).
fn convex_hull_mask_2d(mask: &[bool], nx: usize, ny: usize) -> Vec<bool> {
    // Scanning x in 0..nx, y in 0..ny already produces lexicographically sorted points!
    let mut pts: Vec<(i32, i32)> = Vec::new();
    let (mut min_x, mut max_x) = (nx, 0usize);
    let (mut min_y, mut max_y) = (ny, 0usize);
    for x in 0..nx {
        let row = x * ny;
        for y in 0..ny {
            if mask[row + y] {
                pts.push((x as i32, y as i32));
                if x < min_x { min_x = x; }
                if x > max_x { max_x = x; }
                if y < min_y { min_y = y; }
                if y > max_y { max_y = y; }
            }
        }
    }
    let mut out = vec![false; nx * ny];
    if pts.len() < 10 {
        return out;
    }
    let cross = |o: (i32, i32), a: (i32, i32), b: (i32, i32)| -> i64 {
        (a.0 - o.0) as i64 * (b.1 - o.1) as i64 - (a.1 - o.1) as i64 * (b.0 - o.0) as i64
    };
    let mut lower: Vec<(i32, i32)> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i32, i32)> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend_from_slice(&upper);
    let m = lower.len();
    if m < 3 {
        return out;
    }

    // Half-plane edge equations: for CCW hull, cross(p_i, p_{i+1}, q) >= 0 inside
    let mut edges = Vec::with_capacity(m);
    for i in 0..m {
        let a = lower[i];
        let b = lower[(i + 1) % m];
        edges.push((a.0, a.1, b.0 - a.0, b.1 - a.1));
    }
    for x in min_x..=max_x {
        let xi = x as i32;
        let row = x * ny;
        for y in min_y..=max_y {
            let yi = y as i32;
            let mut inside = true;
            for &(ax, ay, dx, dy) in &edges {
                if (dx as i64) * ((yi - ay) as i64) - (dy as i64) * ((xi - ax) as i64) < 0 {
                    inside = false;
                    break;
                }
            }
            if inside {
                out[row + y] = true;
            }
        }
    }
    out
}

/// Fast separable 3D box grey dilation / erosion with branchless interior slices
/// (exact match to `scipy.ndimage.grey_closing(size=(sx,sy,sz))`).
fn grey_extremum_3d_box(src: &[f32], dims: [usize; 3], size: [usize; 3], is_max: bool) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let mut cur = src.to_vec();

    if size[2] > 1 {
        let r_lo = size[2] / 2;
        let r_hi = size[2] - r_lo - 1;
        let r_loi = r_lo as isize;
        let r_hii = r_hi as isize;
        let mut next = vec![0.0f32; nx * yz];
        for_each_chunk_mut(&mut next, nz, |xy, out_line| {
            let in_line = &cur[xy * nz..(xy + 1) * nz];
            if nz > r_lo + r_hi {
                for z in 0..r_lo {
                    let mut best = if is_max { f32::NEG_INFINITY } else { f32::INFINITY };
                    for d in -r_loi..=r_hii {
                        let v = in_line[reflect_idx(z as isize + d, nz)];
                        if (is_max && v > best) || (!is_max && v < best) { best = v; }
                    }
                    out_line[z] = best;
                }
                if is_max {
                    for z in r_lo..(nz - r_hi) {
                        let mut best = in_line[z - r_lo];
                        for zz in (z - r_lo + 1)..=(z + r_hi) {
                            let v = in_line[zz];
                            if v > best { best = v; }
                        }
                        out_line[z] = best;
                    }
                } else {
                    for z in r_lo..(nz - r_hi) {
                        let mut best = in_line[z - r_lo];
                        for zz in (z - r_lo + 1)..=(z + r_hi) {
                            let v = in_line[zz];
                            if v < best { best = v; }
                        }
                        out_line[z] = best;
                    }
                }
                for z in (nz - r_hi)..nz {
                    let mut best = if is_max { f32::NEG_INFINITY } else { f32::INFINITY };
                    for d in -r_loi..=r_hii {
                        let v = in_line[reflect_idx(z as isize + d, nz)];
                        if (is_max && v > best) || (!is_max && v < best) { best = v; }
                    }
                    out_line[z] = best;
                }
            } else {
                for z in 0..nz {
                    let mut best = if is_max { f32::NEG_INFINITY } else { f32::INFINITY };
                    for d in -r_loi..=r_hii {
                        let v = in_line[reflect_idx(z as isize + d, nz)];
                        if (is_max && v > best) || (!is_max && v < best) { best = v; }
                    }
                    out_line[z] = best;
                }
            }
        });
        cur = next;
    }

    if size[1] > 1 {
        let r_lo = (size[1] / 2) as isize;
        let r_hi = size[1] as isize - r_lo - 1;
        let mut next = vec![0.0f32; nx * yz];
        for_each_chunk_mut(&mut next, yz, |x, out_slab| {
            let in_slab = &cur[x * yz..(x + 1) * yz];
            for y in 0..ny {
                let dst = &mut out_slab[y * nz..(y + 1) * nz];
                let y0 = reflect_idx(y as isize - r_lo, ny);
                dst.copy_from_slice(&in_slab[y0 * nz..(y0 + 1) * nz]);
                for d in (-r_lo + 1)..=r_hi {
                    let yi = reflect_idx(y as isize + d, ny);
                    let src_l = &in_slab[yi * nz..(yi + 1) * nz];
                    if is_max {
                        for z in 0..nz { if src_l[z] > dst[z] { dst[z] = src_l[z]; } }
                    } else {
                        for z in 0..nz { if src_l[z] < dst[z] { dst[z] = src_l[z]; } }
                    }
                }
            }
        });
        cur = next;
    }

    if size[0] > 1 {
        let r_lo = (size[0] / 2) as isize;
        let r_hi = size[0] as isize - r_lo - 1;
        let mut next = vec![0.0f32; nx * yz];
        for_each_chunk_mut(&mut next, yz, |x, out_slab| {
            let x0 = reflect_idx(x as isize - r_lo, nx);
            out_slab.copy_from_slice(&cur[x0 * yz..(x0 + 1) * yz]);
            for d in (-r_lo + 1)..=r_hi {
                let xi = reflect_idx(x as isize + d, nx);
                let src_s = &cur[xi * yz..(xi + 1) * yz];
                if is_max {
                    for i in 0..yz { if src_s[i] > out_slab[i] { out_slab[i] = src_s[i]; } }
                } else {
                    for i in 0..yz { if src_s[i] < out_slab[i] { out_slab[i] = src_s[i]; } }
                }
            }
        });
        cur = next;
    }

    cur
}

fn grey_closing_3d_box(src: &[f32], dims: [usize; 3], size: [usize; 3]) -> Vec<f32> {
    let dil = grey_extremum_3d_box(src, dims, size, true);
    grey_extremum_3d_box(&dil, dims, size, false)
}

/// Parallel 3D central finite-difference gradient matching `np.gradient(vol)` into pre-allocated buffers.
fn gradient_3d_into(vol: &[f32], dims: [usize; 3], gx: &mut [f32], gy: &mut [f32], gz: &mut [f32]) {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;

    for_each_chunk_mut(gx, yz, |x, out_x| {
        let xm = x.saturating_sub(1);
        let xp = (x + 1).min(nx - 1);
        let sx = if x > 0 && x + 1 < nx { 0.5f32 } else { 1.0f32 };
        let sm = &vol[xm * yz..(xm + 1) * yz];
        let sp = &vol[xp * yz..(xp + 1) * yz];
        for i in 0..yz {
            out_x[i] = sx * (sp[i] - sm[i]);
        }
    });

    for_each_chunk_mut(gy, yz, |x, out_y| {
        let slab = &vol[x * yz..(x + 1) * yz];
        for y in 0..ny {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ny - 1);
            let sy = if y > 0 && y + 1 < ny { 0.5f32 } else { 1.0f32 };
            let sm = &slab[ym * nz..(ym + 1) * nz];
            let sp = &slab[yp * nz..(yp + 1) * nz];
            let dst = &mut out_y[y * nz..(y + 1) * nz];
            for z in 0..nz {
                dst[z] = sy * (sp[z] - sm[z]);
            }
        }
    });

    for_each_chunk_mut(gz, nz, |xy, out_z| {
        let row = &vol[xy * nz..(xy + 1) * nz];
        if nz <= 1 {
            out_z.fill(0.0);
        } else {
            out_z[0] = row[1] - row[0];
            for z in 1..(nz - 1) {
                out_z[z] = 0.5 * (row[z + 1] - row[z - 1]);
            }
            out_z[nz - 1] = row[nz - 1] - row[nz - 2];
        }
    });
}

fn gradient_3d(vol: &[f32], dims: [usize; 3]) -> [Vec<f32>; 3] {
    let n = dims[0] * dims[1] * dims[2];
    let mut gx = vec![0.0f32; n];
    let mut gy = vec![0.0f32; n];
    let mut gz = vec![0.0f32; n];
    gradient_3d_into(vol, dims, &mut gx, &mut gy, &mut gz);
    [gx, gy, gz]
}

fn solve_linear_12(mut a: [[f64; 12]; 12], mut b: [f64; 12]) -> Option<[f64; 12]> {
    for col in 0..12 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..12 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if !best.is_finite() || best < 1e-14 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let inv = 1.0 / a[col][col];
        for c in col..12 {
            a[col][c] *= inv;
        }
        b[col] *= inv;
        for r in 0..12 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            if f != 0.0 {
                for c in col..12 {
                    a[r][c] -= f * a[col][c];
                }
                b[r] -= f * b[col];
            }
        }
    }
    Some(b)
}

#[inline]
fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Rotation matrix R = (Rz(yaw) * Ry(roll) * Rx(pitch))^T matching `geometry.py::_rot_matrix`.
fn rot_matrix(yaw_rad: f64, roll_rad: f64, pitch_rad: f64) -> [[f64; 3]; 3] {
    let (cz, sz) = (yaw_rad.cos(), yaw_rad.sin());
    let (cy, sy) = (roll_rad.cos(), roll_rad.sin());
    let (cx, sx) = (pitch_rad.cos(), pitch_rad.sin());
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let mut rzy = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            rzy[i][j] = rz[i][0] * ry[0][j] + rz[i][1] * ry[1][j] + rz[i][2] * ry[2][j];
        }
    }
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = rzy[i][0] * rx[0][j] + rzy[i][1] * rx[1][j] + rzy[i][2] * rx[2][j];
        }
    }
    // Transpose
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

// ============================================================================
// Stage 0: Canonical 3-Axis Anatomical BrainFrame (matches `geometry.py`)
// ============================================================================

fn fill_ic_slices(vol_d: &[f32], dims: [usize; 3], sp_d: [f64; 3]) -> Result<(Vec<bool>, Vec<bool>), String> {
    let [nx, ny, nz] = dims;
    let slice_n = nx * ny;
    let mut ic = vec![false; nx * ny * nz];

    // Pass 1: exact slice-wise closed skull bone ring (450 HU -> 280 HU faint-bone fallback), parallel across slices!
    let pass1 = map_range(nz, |k| {
        let mut b_sl = vec![false; slice_n];
        let mut hu_sl = vec![0.0f32; slice_n];
        let mut b_cnt = 0usize;
        for x in 0..nx {
            for y in 0..ny {
                let v = vol_d[idx3(x, y, k, ny, nz)];
                hu_sl[x * ny + y] = v;
                let is_b = v > 450.0;
                b_sl[x * ny + y] = is_b;
                if is_b { b_cnt += 1; }
            }
        }
        if b_cnt < 40 {
            return None;
        }
        let bc = binary_closing_2d_sq(&b_sl, nx, ny, 1);
        let filled = binary_fill_holes_2d(&bc, nx, ny);
        let mut cand = vec![false; slice_n];
        let mut c_cnt = 0usize;
        for i in 0..slice_n {
            if filled[i] && !bc[i] && hu_sl[i] > -150.0 && hu_sl[i] < 280.0 {
                cand[i] = true;
                c_cnt += 1;
            }
        }
        if c_cnt < 60 {
            let b2: Vec<bool> = hu_sl.iter().map(|&v| v > 280.0).collect();
            let bc2 = binary_closing_2d_sq(&b2, nx, ny, 2);
            let f2 = binary_fill_holes_2d(&bc2, nx, ny);
            let mut c2 = vec![false; slice_n];
            let mut c2_cnt = 0usize;
            for i in 0..slice_n {
                if f2[i] && !bc2[i] && hu_sl[i] > -150.0 && hu_sl[i] < 280.0 {
                    c2[i] = true;
                    c2_cnt += 1;
                }
            }
            if (c2_cnt as f64) > (c_cnt as f64) * 1.5 && (c2_cnt as f64) < 0.75 * (slice_n as f64) {
                cand = c2;
            }
        }
        Some(cand)
    });
    for (k, sl_opt) in pass1.into_iter().enumerate() {
        if let Some(cand) = sl_opt {
            for x in 0..nx {
                for y in 0..ny {
                    ic[idx3(x, y, k, ny, nz)] = cand[x * ny + y];
                }
            }
        }
    }

    let ic_closed_raw = ic.clone();

    // Pass 2: Surgical cranial-vault-only open-ring / oblique-FOV-clip rescue via 2D convex hull
    let slice_count = |mask: &[bool], k: usize| -> usize {
        let mut c = 0usize;
        for x in 0..nx {
            for y in 0..ny {
                if mask[idx3(x, y, k, ny, nz)] { c += 1; }
            }
        }
        c
    };
    let get_slice = |mask: &[bool], k: usize| -> Vec<bool> {
        let mut sl = vec![false; slice_n];
        for x in 0..nx {
            for y in 0..ny {
                sl[x * ny + y] = mask[idx3(x, y, k, ny, nz)];
            }
        }
        sl
    };
    let set_slice = |mask: &mut [bool], k: usize, sl: &[bool]| {
        for x in 0..nx {
            for y in 0..ny {
                mask[idx3(x, y, k, ny, nz)] = sl[x * ny + y];
            }
        }
    };

    let ok_idxs: Vec<usize> = (0..nz).filter(|&k| slice_count(&ic, k) >= 120).collect();
    if !ok_idxs.is_empty() {
        let z_top_k = *ok_idxs.last().unwrap();
        let z_bot_k = *ok_idxs.first().unwrap();
        let closed_height_mm = (z_top_k - z_bot_k) as f64 * sp_d[2];
        let z_vault_floor = z_top_k.saturating_sub((92.0 / sp_d[2]).round() as usize);

        let sp_xy = sp_d[0].max(sp_d[1]);
        let dil_r = ((12.0 / sp_xy).round() as usize).max(2);
        let env_r = ((8.0 / sp_xy).round() as usize).max(2);
        let open_r = ((2.5 / sp_xy).round() as usize).max(1);

        let rescue_slice = |k: usize, ref_mask: &[bool]| -> Option<Vec<bool>> {
            let env = binary_dilate_2d_sq(ref_mask, nx, ny, dil_r);
            let mut b_near = vec![false; slice_n];
            let mut b_cnt = 0usize;
            for x in 0..nx {
                for y in 0..ny {
                    let i = x * ny + y;
                    if env[i] && vol_d[idx3(x, y, k, ny, nz)] > 280.0 {
                        b_near[i] = true;
                        b_cnt += 1;
                    }
                }
            }
            if b_cnt < 80 {
                return None;
            }
            let bc2 = binary_closing_2d_sq(&b_near, nx, ny, 2);
            let hull = convex_hull_mask_2d(&bc2, nx, ny);
            let env_tiss = binary_dilate_2d_sq(ref_mask, nx, ny, env_r);
            let mut cand = vec![false; slice_n];
            let mut c_cnt = 0usize;
            for x in 0..nx {
                for y in 0..ny {
                    let i = x * ny + y;
                    let v = vol_d[idx3(x, y, k, ny, nz)];
                    if hull[i] && env_tiss[i] && !bc2[i] && v > -150.0 && v < 280.0 {
                        cand[i] = true;
                        c_cnt += 1;
                    }
                }
            }
            if c_cnt < 80 {
                return None;
            }
            let mut cand_op = binary_opening_2d_sq(&cand, nx, ny, open_r);
            if cand_op.iter().filter(|&&b| b).count() < 60 {
                cand_op = cand.clone();
            }
            let (lab_c, ncc_c) = label_2d(&cand_op, nx, ny);
            let mut best_cid = 0u32;
            let mut best_ov = 0usize;
            let mut best_sz = 0usize;
            for cid in 1..=ncc_c {
                let mut ov = 0usize;
                let mut sz = 0usize;
                for i in 0..slice_n {
                    if lab_c[i] == cid {
                        sz += 1;
                        if ref_mask[i] { ov += 1; }
                    }
                }
                if ov > best_ov {
                    best_ov = ov;
                    best_cid = cid;
                    best_sz = sz;
                }
            }
            if best_cid == 0 || best_ov < 40.max((0.18 * best_sz as f64) as usize) {
                return None;
            }
            let main_cc: Vec<bool> = lab_c.iter().map(|&l| l == best_cid).collect();
            let dil_cc = binary_dilate_2d_sq(&main_cc, nx, ny, open_r);
            let rescued: Vec<bool> = (0..slice_n).map(|i| dil_cc[i] && cand[i]).collect();
            if rescued.iter().filter(|&&b| b).count() >= 60 { Some(rescued) } else { None }
        };

        let z_stop_dn = if closed_height_mm < 78.0 { z_vault_floor } else { z_vault_floor.max(z_bot_k) };
        for k in (z_stop_dn..z_top_k).rev() {
            if slice_count(&ic, k) < 60 && slice_count(&ic, k + 1) >= 120 {
                let ref_m = get_slice(&ic, k + 1);
                if let Some(r) = rescue_slice(k, &ref_m) {
                    set_slice(&mut ic, k, &r);
                }
            }
        }
        for k in (z_top_k + 1)..nz {
            if slice_count(&ic, k) < 60 && slice_count(&ic, k - 1) >= 120 {
                let ref_m = get_slice(&ic, k - 1);
                if let Some(r) = rescue_slice(k, &ref_m) {
                    set_slice(&mut ic, k, &r);
                }
            }
        }
    }

    // Z-gap bridging (<= 20 mm)
    let max_gap = ((20.0 / sp_d[2]).round() as usize).max(1);
    let has: Vec<bool> = (0..nz).map(|k| slice_count(&ic, k) >= 40).collect();
    let mut k = 0usize;
    while k < nz {
        if !has[k] {
            let k0 = k;
            while k < nz && !has[k] { k += 1; }
            let k1 = k;
            if k0 > 0 && k1 < nz && (k1 - k0) <= max_gap {
                for kk in k0..k1 {
                    for x in 0..nx {
                        for y in 0..ny {
                            let v = vol_d[idx3(x, y, kk, ny, nz)];
                            if ic[idx3(x, y, k0 - 1, ny, nz)]
                                && ic[idx3(x, y, k1, ny, nz)]
                                && v > -150.0
                                && v < 280.0
                            {
                                ic[idx3(x, y, kk, ny, nz)] = true;
                            }
                        }
                    }
                }
            }
        } else {
            k += 1;
        }
    }

    let (lab, sizes) = label_3d(&ic, dims);
    if sizes.len() <= 1 {
        return Err("No intracranial cavity found in CT scan".to_string());
    }
    let best_id = (1..sizes.len()).max_by_key(|&i| sizes[i]).unwrap() as u32;
    let ic_final: Vec<bool> = lab.iter().map(|&l| l == best_id).collect();
    let ic_closed: Vec<bool> = (0..ic_final.len()).map(|i| ic_closed_raw[i] && ic_final[i]).collect();
    Ok((ic_final, ic_closed))
}

fn calibrate_brain_hu(vol_d: &[f32], ic_d: &[bool], dims: [usize; 3], sp_d: [f64; 3]) -> (f64, f64, bool) {
    let er_it = ((6.0 / sp_d[0].max(sp_d[1])).round() as usize).max(1);
    let core_er = binary_erode_3d_6(ic_d, dims, er_it);
    let core = if core_er.iter().filter(|&&b| b).count() >= 200 { &core_er } else { ic_d };

    let mut vals: Vec<f32> = Vec::new();
    let mut par: Vec<f32> = Vec::new();
    for (i, &c) in core.iter().enumerate() {
        if c {
            let v = vol_d[i];
            vals.push(v);
            if (18.0..=72.0).contains(&v) {
                par.push(v);
            }
        }
    }

    let (hu_par, hu_mad) = if par.len() < 100 {
        let mut sub: Vec<f32> = vals.iter().copied().filter(|&v| (10.0..=85.0).contains(&v)).collect();
        let med = if sub.is_empty() { 32.0 } else { percentile_f32(&mut sub, 50.0) };
        (med, 6.0)
    } else {
        // 54-bin histogram on [18, 72] smoothed by 1D Gaussian sigma=1.8
        let mut hist = [0.0f64; 54];
        for &v in &par {
            let bin = (((v as f64) - 18.0).floor() as isize).clamp(0, 53) as usize;
            hist[bin] += 1.0;
        }
        let mut sm = [0.0f64; 54];
        let k = crate::img::gaussian_kernel_1d(1.8, 4.0);
        let r = (k.len() / 2) as isize;
        for i in 0..54 {
            let mut s = 0.0;
            for (ki, &w) in k.iter().enumerate() {
                let ii = reflect_idx(i as isize + ki as isize - r, 54);
                s += w * hist[ii];
            }
            sm[i] = s;
        }
        let pk = (0..54).max_by(|&a, &b| sm[a].total_cmp(&sm[b])).unwrap();
        let hp = 18.0 + pk as f64 + 0.5;
        let mut dev: Vec<f32> = par
            .iter()
            .filter_map(|&v| {
                let d = (v as f64 - hp).abs();
                if d <= 15.0 { Some(d as f32) } else { None }
            })
            .collect();
        let hm = if dev.len() > 20 {
            (1.4826 * percentile_f32(&mut dev, 50.0)).clamp(3.0, 14.0)
        } else {
            5.0
        };
        (hp, hm)
    };

    let cta_cnt = vals
        .iter()
        .filter(|&&v| (v as f64) > hu_par + 45.0 && (v as f64) < 350.0)
        .count();
    let cta_frac = if vals.is_empty() { 0.0 } else { cta_cnt as f64 / vals.len() as f64 };
    let is_cta = cta_frac > 0.008 || hu_par > 38.5;
    (hu_par, hu_mad, is_cta)
}

fn find_midsagittal_plane(
    ic_sym: &[bool],
    vol_d: &[f32],
    dims: [usize; 3],
    aff_d: &Mat4,
    hu_par: f64,
) -> Result<([f64; 3], f64, f64), String> {
    let [nx, ny, nz] = dims;
    let mut pts_w: Vec<[f64; 3]> = Vec::new();
    let mut z_hi = f64::NEG_INFINITY;
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                if ic_sym[idx3(x, y, z, ny, nz)] {
                    let p = mat4_mul_pt(aff_d, [x as f64, y as f64, z as f64]);
                    if p[2] > z_hi { z_hi = p[2]; }
                    pts_w.push(p);
                }
            }
        }
    }
    let mut c0 = [0.0f64; 3];
    let mut n_up = 0usize;
    for &p in &pts_w {
        if p[2] >= z_hi - 85.0 {
            c0[0] += p[0]; c0[1] += p[1]; c0[2] += p[2];
            n_up += 1;
        }
    }
    if n_up < 200 {
        c0 = [0.0; 3];
        for &p in &pts_w {
            c0[0] += p[0]; c0[1] += p[1]; c0[2] += p[2];
        }
        n_up = pts_w.len().max(1);
    }
    c0[0] /= n_up as f64;
    c0[1] /= n_up as f64;
    c0[2] /= n_up as f64;

    let mut dist_in = edt_3d_aniso(ic_sym, dims, [1.0, 1.0, 1.0]);
    let dmax = dist_in.iter().copied().fold(1.0f32, f32::max);
    let mut feat_raw = vec![0.0f32; ic_sym.len()];
    for i in 0..ic_sym.len() {
        dist_in[i] /= dmax;
        let csf = if ic_sym[i] && (vol_d[i] as f64 - hu_par) < -14.0 && vol_d[i] > -20.0 && dist_in[i] > 0.18 {
            1.0f32
        } else {
            0.0f32
        };
        feat_raw[i] = dist_in[i] + 0.35 * csf;
    }
    let feat = gaussian_filter_3d(&feat_raw, dims, [1.1, 1.1, 1.1]);
    let ainv = mat4_inv_affine(aff_d)?;

    // Sample grid matching geometry.py
    let mut p_pos: Vec<[f64; 3]> = Vec::new();
    let mut x = 4.0;
    while x < 68.0 {
        let mut y = -84.0;
        while y < 88.0 {
            let mut z = -40.0;
            while z < 58.0 {
                p_pos.push([x, y, z]);
                z += 7.0;
            }
            y += 7.0;
        }
        x += 6.0;
    }

    let sym_loss = |p: [f64; 3]| -> f64 {
        let (dx, yaw_d, roll_d) = (p[0], p[1], p[2]);
        if dx.abs() > 28.0 || yaw_d.abs() > 48.0 || roll_d.abs() > 30.0 {
            return 1e3;
        }
        let r = rot_matrix(yaw_d.to_radians(), roll_d.to_radians(), 0.0);
        let orig = [c0[0] + dx * r[0][0], c0[1] + dx * r[0][1], c0[2] + dx * r[0][2]];
        // Map brain point q -> voxel: ainv * (orig + R^T * q) = ainv_orig + M * q
        let mut m = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = ainv[i][0] * r[j][0] + ainv[i][1] * r[j][1] + ainv[i][2] * r[j][2];
            }
        }
        let t = mat4_mul_pt(&ainv, orig);
        let mut num = 0.0f64;
        let mut den = 1e-6f64;
        for &[qx, qy, qz] in &p_pos {
            let by = m[0][1] * qy + m[0][2] * qz + t[0];
            let cy = m[1][1] * qy + m[1][2] * qz + t[1];
            let dy = m[2][1] * qy + m[2][2] * qz + t[2];
            let fp = trilinear_sample_c(&feat, dims, by + m[0][0] * qx, cy + m[1][0] * qx, dy + m[2][0] * qx, 0.0) as f64;
            let fn_ = trilinear_sample_c(&feat, dims, by - m[0][0] * qx, cy - m[1][0] * qx, dy - m[2][0] * qx, 0.0) as f64;
            let diff = fp - fn_;
            num += diff * diff;
            den += fp * fp + fn_ * fn_;
        }
        num / den
    };

    // Coarse grid search (parallel across 35 candidates on multi-core CPU!)
    let mut grid_cands = Vec::with_capacity(35);
    for &yaw_d in &[-36.0, -24.0, -12.0, 0.0, 12.0, 24.0, 36.0] {
        for &roll_d in &[-18.0, -9.0, 0.0, 9.0, 18.0] {
            grid_cands.push([0.0, yaw_d, roll_d]);
        }
    }
    let grid_vals = map_range(grid_cands.len(), |i| sym_loss(grid_cands[i]));
    let best_gi = (0..grid_vals.len()).min_by(|&a, &b| grid_vals[a].total_cmp(&grid_vals[b])).unwrap();
    let best_p = grid_cands[best_gi];

    // Standard 3D Nelder-Mead simplex refinement (matching scipy.optimize.minimize)
    let mut sx = [
        best_p,
        [best_p[0] + 4.0, best_p[1], best_p[2]],
        [best_p[0], best_p[1] + 6.0, best_p[2]],
        [best_p[0], best_p[1], best_p[2] + 5.0],
    ];
    let mut sv = [sym_loss(sx[0]), sym_loss(sx[1]), sym_loss(sx[2]), sym_loss(sx[3])];

    for _ in 0..180 {
        let mut ord = [0usize, 1, 2, 3];
        ord.sort_by(|&a, &b| sv[a].total_cmp(&sv[b]));
        let (i0, i2, i3) = (ord[0], ord[2], ord[3]);
        if (sv[i3] - sv[i0]).abs() < 1e-4 {
            let max_d = (1..4)
                .map(|k| {
                    let j = ord[k];
                    (sx[j][0] - sx[i0][0])
                        .abs()
                        .max((sx[j][1] - sx[i0][1]).abs())
                        .max((sx[j][2] - sx[i0][2]).abs())
                })
                .fold(0.0f64, f64::max);
            if max_d < 0.15 {
                break;
            }
        }
        let mut cent = [0.0; 3];
        for &j in &ord[0..3] {
            for a in 0..3 { cent[a] += sx[j][a] / 3.0; }
        }
        let xr = [0, 1, 2].map(|a| cent[a] + (cent[a] - sx[i3][a]));
        let fr = sym_loss(xr);
        if fr < sv[i0] {
            let xe = [0, 1, 2].map(|a| cent[a] + 2.0 * (xr[a] - cent[a]));
            let fe = sym_loss(xe);
            if fe < fr { sx[i3] = xe; sv[i3] = fe; } else { sx[i3] = xr; sv[i3] = fr; }
        } else if fr < sv[i2] {
            sx[i3] = xr;
            sv[i3] = fr;
        } else {
            let xc = if fr < sv[i3] {
                [0, 1, 2].map(|a| cent[a] + 0.5 * (xr[a] - cent[a]))
            } else {
                [0, 1, 2].map(|a| cent[a] + 0.5 * (sx[i3][a] - cent[a]))
            };
            let fc = sym_loss(xc);
            if fc < sv[i3].min(fr) {
                sx[i3] = xc;
                sv[i3] = fc;
            } else {
                for &j in &ord[1..4] {
                    for a in 0..3 {
                        sx[j][a] = sx[i0][a] + 0.5 * (sx[j][a] - sx[i0][a]);
                    }
                    sv[j] = sym_loss(sx[j]);
                }
            }
        }
    }
    let best_i = (0..4).min_by(|&a, &b| sv[a].total_cmp(&sv[b])).unwrap();
    let [dx, yaw_d, roll_d] = sx[best_i];
    let r = rot_matrix(yaw_d.to_radians(), roll_d.to_radians(), 0.0);
    let orig = [c0[0] + dx * r[0][0], c0[1] + dx * r[0][1], c0[2] + dx * r[0][2]];
    Ok((orig, yaw_d.to_radians(), roll_d.to_radians()))
}

fn estimate_cranial_cavity_pitch(pts_b: &[[f64; 3]], z_top: f64) -> f64 {
    let mut sel: Vec<[f64; 2]> = pts_b
        .iter()
        .filter(|p| p[2] >= z_top - 115.0)
        .map(|p| [p[1], p[2]])
        .collect();
    if sel.len() < 300 {
        sel = pts_b.iter().map(|p| [p[1], p[2]]).collect();
    }
    let n = sel.len().max(1) as f64;
    let (mut my, mut mz) = (0.0, 0.0);
    for &[y, z] in &sel {
        my += y;
        mz += z;
    }
    my /= n;
    mz /= n;
    let (mut cyy, mut cyz, mut czz) = (0.0, 0.0, 0.0);
    for &[y, z] in &sel {
        let dy = y - my;
        let dz = z - mz;
        cyy += dy * dy;
        cyz += dy * dz;
        czz += dz * dz;
    }
    // Analytic 2x2 symmetric major eigenvector
    let tr = cyy + czz;
    let diff = cyy - czz;
    let lmax = 0.5 * (tr + diff.hypot(2.0 * cyz));
    let (mut vy, mut vz) = if (lmax - cyy).abs() >= (lmax - czz).abs() {
        (cyz, lmax - cyy)
    } else {
        (lmax - czz, cyz)
    };
    if vy < 0.0 {
        vy = -vy;
        vz = -vz;
    }
    let ang = vz.atan2(vy).to_degrees() - 9.5;
    ang.clamp(-24.0, 24.0)
}

pub fn build_brain_frame(vol: &impl VolumeGrid) -> Result<BrainFrame, String> {
    let [nx, ny, nz] = vol.dims();
    let sp = vol.spacing();
    let aff = vol.affine();

    let ds_xy = ((1.5 / sp[0].min(sp[1])).round() as usize).max(1);
    let ds_z = ((1.5 / sp[2]).round() as usize).max(1);
    let nx_d = (nx + ds_xy - 1) / ds_xy;
    let ny_d = (ny + ds_xy - 1) / ds_xy;
    let nz_d = (nz + ds_z - 1) / ds_z;
    let dims_d = [nx_d, ny_d, nz_d];

    let mut vol_d = vec![0.0f32; nx_d * ny_d * nz_d];
    for_each_chunk_mut(&mut vol_d, ny_d * nz_d, |x, slab| {
        let sx = x * ds_xy;
        for y in 0..ny_d {
            let sy = y * ds_xy;
            let row = y * nz_d;
            for z in 0..nz_d {
                slab[row + z] = vol.get_f32(sx, sy, z * ds_z);
            }
        }
    });

    let mut aff_d = aff;
    for r in 0..3 {
        aff_d[r][0] *= ds_xy as f64;
        aff_d[r][1] *= ds_xy as f64;
        aff_d[r][2] *= ds_z as f64;
    }
    let sp_d = [sp[0] * ds_xy as f64, sp[1] * ds_xy as f64, sp[2] * ds_z as f64];

    let (ic_d, ic_closed) = fill_ic_slices(&vol_d, dims_d, sp_d)?;
    let (hu_par, hu_mad, is_cta) = calibrate_brain_hu(&vol_d, &ic_d, dims_d, sp_d);

    let mut top_cnt = 0usize;
    for x in 0..nx_d {
        for y in 0..ny_d {
            if ic_d[idx3(x, y, nz_d - 1, ny_d, nz_d)] {
                top_cnt += 1;
            }
        }
    }
    let top_area_cm2 = top_cnt as f64 * sp_d[0] * sp_d[1] / 100.0;
    let vertex_cut = top_area_cm2 > 90.0;

    let closed_cm3 = ic_closed.iter().filter(|&&b| b).count() as f64 * sp_d[0] * sp_d[1] * sp_d[2] / 1000.0;
    let ic_sym = if closed_cm3 >= 250.0 { &ic_closed } else { &ic_d };
    let (orig_mid, yaw_rad, roll_rad) = find_midsagittal_plane(ic_sym, &vol_d, dims_d, &aff_d, hu_par)?;
    let r_mid = rot_matrix(yaw_rad, roll_rad, 0.0);

    let mut pts_w = Vec::new();
    let mut pts_m = Vec::new();
    let mut zs_m = Vec::new();
    for x in 0..nx_d {
        for y in 0..ny_d {
            for z in 0..nz_d {
                if ic_d[idx3(x, y, z, ny_d, nz_d)] {
                    let pw = mat4_mul_pt(&aff_d, [x as f64, y as f64, z as f64]);
                    let d = [pw[0] - orig_mid[0], pw[1] - orig_mid[1], pw[2] - orig_mid[2]];
                    let pm = [
                        r_mid[0][0] * d[0] + r_mid[0][1] * d[1] + r_mid[0][2] * d[2],
                        r_mid[1][0] * d[0] + r_mid[1][1] * d[1] + r_mid[1][2] * d[2],
                        r_mid[2][0] * d[0] + r_mid[2][1] * d[1] + r_mid[2][2] * d[2],
                    ];
                    zs_m.push(pm[2] as f32);
                    pts_w.push(pw);
                    pts_m.push(pm);
                }
            }
        }
    }
    let z_top_m = percentile_f32(&mut zs_m, 99.8);
    let mut ys_v: Vec<f32> = pts_m
        .iter()
        .filter(|p| p[2] >= z_top_m - 110.0)
        .map(|p| p[1] as f32)
        .collect();
    if ys_v.len() < 200 {
        ys_v = pts_m.iter().map(|p| p[1] as f32).collect();
    }
    let ap_lo_m = percentile_f32(&mut ys_v, 0.5);
    let ap_hi_m = percentile_f32(&mut ys_v, 99.5);
    let ap_mid_m = 0.5 * (ap_lo_m + ap_hi_m);

    // 100% bone-defined whole-cavity PCA pitch (NCCT == CTA to <0.8 deg)
    let pitch_deg = estimate_cranial_cavity_pitch(&pts_m, z_top_m);
    let pitch_rad = pitch_deg.to_radians();
    let r = rot_matrix(yaw_rad, roll_rad, pitch_rad);

    // Fixed intracranial pivot so ellipsoidal skull rotation never cancels pitch correction
    let pivot_w = [
        orig_mid[0] + ap_mid_m * r_mid[1][0] + (z_top_m - 58.0) * r_mid[2][0],
        orig_mid[1] + ap_mid_m * r_mid[1][1] + (z_top_m - 58.0) * r_mid[2][1],
        orig_mid[2] + ap_mid_m * r_mid[1][2] + (z_top_m - 58.0) * r_mid[2][2],
    ];
    let mut zs_b: Vec<f32> = pts_w
        .iter()
        .map(|pw| {
            let d = [pw[0] - pivot_w[0], pw[1] - pivot_w[1], pw[2] - pivot_w[2]];
            (r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2]) as f32
        })
        .collect();
    let z_top = percentile_f32(&mut zs_b, 99.8);
    let origin_w = [
        pivot_w[0] + z_top * r[2][0],
        pivot_w[1] + z_top * r[2][1],
        pivot_w[2] + z_top * r[2][2],
    ];

    Ok(BrainFrame {
        r,
        origin_w,
        hu_par,
        hu_mad,
        is_cta,
        yaw_deg: yaw_rad.to_degrees(),
        roll_deg: roll_rad.to_degrees(),
        pitch_deg,
        vertex_cut,
        ic_d,
        dims_d,
        aff_d,
        sp_d,
    })
}

// ============================================================================
// Stage 1: Extract 4 Modality-Invariant Structural Channels + Valid FOV Mask
// ============================================================================

fn extract_canonical_channels(
    vol: &impl VolumeGrid,
    bf: &BrainFrame,
) -> Result<([Vec<f32>; 4], Vec<bool>), String> {
    let [nx, ny, nz] = TPL_DIMS;
    let n_vox = nx * ny * nz;
    let [vnx, vny, vnz] = vol.dims();
    let ainv = mat4_inv_affine(&vol.affine())?;
    let ainv_d = mat4_inv_affine(&bf.aff_d)?;

    let ic_df: Vec<f32> = bf.ic_d.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();

    // Compose grid index (i,j,k) -> voxel coords directly:
    // w = origin_w + R^T * (lo + iso * [i,j,k])
    let compose_to_vox = |inv_m: &Mat4| -> ([[f64; 3]; 3], [f64; 3]) {
        let w0 = bf.brain_to_world(TPL_LO);
        let t = mat4_mul_pt(inv_m, w0);
        let mut m = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                m[r][c] = TPL_ISO
                    * (inv_m[r][0] * bf.r[c][0]
                        + inv_m[r][1] * bf.r[c][1]
                        + inv_m[r][2] * bf.r[c][2]);
            }
        }
        (m, t)
    };
    let (mv, tv) = compose_to_vox(&ainv);
    let (md, td) = compose_to_vox(&ainv_d);

    let yz = ny * nz;
    let slabs = map_range(nx, |x| {
        let xf = x as f64;
        let mut hu_s = vec![-1000.0f32; yz];
        let mut ic_s = vec![false; yz];
        let mut ib_s = vec![false; yz];
        for y in 0..ny {
            let yf = y as f64;
            let row = y * nz;
            let vx_xy = mv[0][0] * xf + mv[0][1] * yf + tv[0];
            let vy_xy = mv[1][0] * xf + mv[1][1] * yf + tv[1];
            let vz_xy = mv[2][0] * xf + mv[2][1] * yf + tv[2];
            let dx_xy = md[0][0] * xf + md[0][1] * yf + td[0];
            let dy_xy = md[1][0] * xf + md[1][1] * yf + td[1];
            let dz_xy = md[2][0] * xf + md[2][1] * yf + td[2];
            for z in 0..nz {
                let zf = z as f64;
                let vx = vx_xy + mv[0][2] * zf;
                let vy = vy_xy + mv[1][2] * zf;
                let vz = vz_xy + mv[2][2] * zf;
                let i = row + z;
                ib_s[i] = vx >= 1.0
                    && vx <= (vnx as f64 - 2.0)
                    && vy >= 1.0
                    && vy <= (vny as f64 - 2.0)
                    && vz >= 1.0
                    && vz <= (vnz as f64 - 2.0);
                hu_s[i] = vol.sample_trilinear(vx, vy, vz, -1000.0);
                let ic_v = trilinear_sample_c(
                    &ic_df,
                    bf.dims_d,
                    dx_xy + md[0][2] * zf,
                    dy_xy + md[1][2] * zf,
                    dz_xy + md[2][2] * zf,
                    0.0,
                );
                ic_s[i] = ic_v > 0.40;
            }
        }
        (hu_s, ic_s, ib_s)
    });
    let mut hu = Vec::with_capacity(n_vox);
    let mut ic = Vec::with_capacity(n_vox);
    let mut in_bounds = Vec::with_capacity(n_vox);
    for (h, c, b) in slabs {
        hu.extend_from_slice(&h);
        ic.extend_from_slice(&c);
        in_bounds.extend_from_slice(&b);
    }

    // Clipped-FOV air-cut detection inside resampled volumes (e.g. oblique CTA cut)
    let ic_d2 = binary_dilate_3d_6(&ic, TPL_DIMS, 2);
    let bone_raw: Vec<bool> = hu.iter().map(|&v| v > 250.0).collect();
    let bone_d3 = binary_dilate_3d_6(&bone_raw, TPL_DIMS, 3);
    let mut air_cut = vec![false; n_vox];
    let mut air_cut_cnt = 0usize;
    for x in 0..nx {
        for y in 0..ny {
            let row = (x * ny + y) * nz;
            for z in 0..nz {
                let bz = TPL_LO[2] + z as f64 * TPL_ISO;
                let i = row + z;
                if ic_d2[i] && hu[i] < -300.0 && bz > -85.0 && !bone_d3[i] {
                    air_cut[i] = true;
                    air_cut_cnt += 1;
                }
            }
        }
    }
    let in_fov = if air_cut_cnt >= 30 {
        let cut_d5 = binary_dilate_3d_6(&air_cut, TPL_DIMS, 5);
        (0..n_vox).map(|i| in_bounds[i] && !cut_d5[i]).collect()
    } else {
        in_bounds
    };

    // Channel 0: Signed Distance Field of intracranial cavity
    let dt_in = edt_3d_aniso(&ic, TPL_DIMS, [TPL_ISO; 3]);
    let not_ic: Vec<bool> = ic.iter().map(|&b| !b).collect();
    let dt_out = edt_3d_aniso(&not_ic, TPL_DIMS, [TPL_ISO; 3]);
    let sdf_ic: Vec<f32> = (0..n_vox)
        .map(|i| ((dt_in[i] - dt_out[i]) / 25.0).clamp(-1.0, 1.0))
        .collect();

    // CTA-safe normalized parenchyma HU
    let ves_thr = (40.0f64).max(4.5 * bf.hu_mad) as f32;
    let hu_par = bf.hu_par as f32;
    let cl: Vec<f32> = (0..n_vox)
        .map(|i| {
            let rel = hu[i] - hu_par;
            if bf.is_cta && ic[i] && rel > ves_thr && hu[i] < 280.0 {
                0.0
            } else {
                rel.clamp(-40.0, 50.0)
            }
        })
        .collect();
    let sm = gaussian_filter_3d(&cl, TPL_DIMS, [0.75, 0.75, 0.75]);

    // Channel 1: Normalized brain parenchyma intensity inside cavity
    let hu_norm: Vec<f32> = (0..n_vox)
        .map(|i| if ic[i] { ((sm[i] + 30.0) / 45.0).clamp(0.0, 1.0) } else { 0.0 })
        .collect();

    // Channel 2: Deep lateral ventricle CSF probability
    let mut csf_vent_raw = vec![0.0f32; n_vox];
    for x in 0..nx {
        for y in 0..ny {
            let row = (x * ny + y) * nz;
            for z in 0..nz {
                let bz = TPL_LO[2] + z as f64 * TPL_ISO;
                let i = row + z;
                if ic[i] && dt_in[i] >= 13.0 && bz < -24.0 && bz > -98.0 {
                    csf_vent_raw[i] = ((-sm[i] - 8.0) / 16.0).clamp(0.0, 1.0);
                }
            }
        }
    }
    let csf_vent = gaussian_filter_3d(&csf_vent_raw, TPL_DIMS, [1.0, 1.0, 1.0]);

    // Channel 3: 3D cortical sulcal trench field (separable 7x7x5 grey closing black-tophat)
    let sl_cl: Vec<f32> = (0..n_vox)
        .map(|i| if ic[i] { sm[i].clamp(-35.0, 12.0) } else { 12.0 })
        .collect();
    let crown_3d = grey_closing_3d_box(&sl_cl, TPL_DIMS, [7, 7, 5]);
    let t_den = (14.0f64).max(2.0 * bf.hu_mad) as f32;
    let mut sulc_3d = vec![0.0f32; n_vox];
    let mut sulc_vals: Vec<f32> = Vec::new();
    for x in 0..nx {
        for y in 0..ny {
            let row = (x * ny + y) * nz;
            for z in 0..nz {
                let bz = TPL_LO[2] + z as f64 * TPL_ISO;
                let i = row + z;
                if ic[i] && dt_in[i] <= 24.0 {
                    let v = if dt_in[i] >= 1.5 && bz > -82.0 {
                        ((crown_3d[i] - sl_cl[i]) / t_den).clamp(0.0, 1.5)
                    } else {
                        0.0
                    };
                    sulc_3d[i] = v;
                    sulc_vals.push(v);
                }
            }
        }
    }
    let p96 = if sulc_vals.is_empty() { 1.0 } else { percentile_f32(&mut sulc_vals, 96.0).max(0.1) as f32 };
    for v in &mut sulc_3d {
        *v = (*v / p96).clamp(0.0, 1.2);
    }

    Ok(([sdf_ic, hu_norm, csf_vent, sulc_3d], in_fov))
}

// ============================================================================
// Stage 2 & 3: Multi-Scale 12-DOF Affine + Symmetric Diffeomorphic Demons
// ============================================================================

fn downsample_4ch(ch: &[Vec<f32>; 4], dims: [usize; 3], factor: usize) -> ([Vec<f32>; 4], [usize; 3]) {
    if factor <= 1 {
        return (ch.clone(), dims);
    }
    let [nx, ny, nz] = dims;
    let nx2 = (nx + factor - 1) / factor;
    let ny2 = (ny + factor - 1) / factor;
    let nz2 = (nz + factor - 1) / factor;
    let d2 = [nx2, ny2, nz2];
    let sig = 0.55 * factor as f64;
    let ds_one = |src: &[f32]| -> Vec<f32> {
        let sm = gaussian_filter_3d(src, dims, [sig, sig, sig]);
        let mut out = vec![0.0f32; nx2 * ny2 * nz2];
        for x in 0..nx2 {
            for y in 0..ny2 {
                for z in 0..nz2 {
                    out[idx3(x, y, z, ny2, nz2)] = sm[idx3(x * factor, y * factor, z * factor, ny, nz)];
                }
            }
        }
        out
    };
    ([ds_one(&ch[0]), ds_one(&ch[1]), ds_one(&ch[2]), ds_one(&ch[3])], d2)
}

fn downsample_mask(m: &[bool], dims: [usize; 3], factor: usize) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let nx2 = (nx + factor - 1) / factor;
    let ny2 = (ny + factor - 1) / factor;
    let nz2 = (nz + factor - 1) / factor;
    let mut out = vec![false; nx2 * ny2 * nz2];
    for x in 0..nx2 {
        for y in 0..ny2 {
            for z in 0..nz2 {
                out[idx3(x, y, z, ny2, nz2)] = m[idx3(x * factor, y * factor, z * factor, ny, nz)];
            }
        }
    }
    out
}

fn fit_affine_3d(
    fixed: &[Vec<f32>; 4],
    moving: &[Vec<f32>; 4],
    valid_fov: &[bool],
    weights: [f64; 4],
    iters_coarse: usize,
    iters_mid: usize,
) -> ([[f64; 3]; 3], [f64; 3]) {
    let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut t_full = [0.0f64; 3];

    for (factor, n_it) in [(4usize, iters_coarse), (2usize, iters_mid)] {
        let (f_ds, dims) = downsample_4ch(fixed, TPL_DIMS, factor);
        let (t_ds, _) = downsample_4ch(moving, TPL_DIMS, factor);
        let [nx, ny, nz] = dims;
        let c_loc = [(nx - 1) as f64 * 0.5, (ny - 1) as f64 * 0.5, (nz - 1) as f64 * 0.5];
        let mut t_loc = [t_full[0] / factor as f64, t_full[1] / factor as f64, t_full[2] / factor as f64];

        let fov_ds = downsample_mask(valid_fov, TPL_DIMS, factor);
        let fov_er = if fov_ds.iter().filter(|&&b| b).count() > 800 {
            binary_erode_3d_6(&fov_ds, dims, 1)
        } else {
            fov_ds
        };

        let mut roi_idx = Vec::new();
        let mut roi_xyz = Vec::new();
        for x in 0..nx {
            for y in 0..ny {
                let row = (x * ny + y) * nz;
                for z in 0..nz {
                    let i = row + z;
                    if fov_er[i] && (f_ds[0][i].abs() < 0.96 || f_ds[1][i] > 0.05) {
                        roi_idx.push(i);
                        roi_xyz.push([x as f64 - c_loc[0], y as f64 - c_loc[1], z as f64 - c_loc[2]]);
                    }
                }
            }
        }
        let n_roi = roi_idx.len();
        if n_roi < 300 {
            continue;
        }
        let gt: [[Vec<f32>; 3]; 4] = [
            gradient_3d(&t_ds[0], dims),
            gradient_3d(&t_ds[1], dims),
            gradient_3d(&t_ds[2], dims),
            gradient_3d(&t_ds[3], dims),
        ];

        // Pack AoS [n][4] (values) and [n][16] (values + 3D grads) once per scale level:
        // turns 16 scattered array lookups per corner into 1 single cache-line SIMD load (16x fewer misses!).
        let n_vol = nx * ny * nz;
        let mut t_aos = vec![[0.0f32; 4]; n_vol];
        let mut tg_aos = vec![[0.0f32; 16]; n_vol];
        for i in 0..n_vol {
            t_aos[i] = [t_ds[0][i], t_ds[1][i], t_ds[2][i], t_ds[3][i]];
            tg_aos[i] = [
                t_ds[0][i], gt[0][0][i], gt[0][1][i], gt[0][2][i],
                t_ds[1][i], gt[1][0][i], gt[1][1][i], gt[1][2][i],
                t_ds[2][i], gt[2][0][i], gt[2][1][i], gt[2][2][i],
                t_ds[3][i], gt[3][0][i], gt[3][1][i], gt[3][2][i],
            ];
        }
        let f_roi: Vec<[f32; 4]> = roi_idx
            .iter()
            .map(|&idx| [f_ds[0][idx], f_ds[1][idx], f_ds[2][idx], f_ds[3][idx]])
            .collect();

        let yz = ny * nz;
        let max_x = (nx - 1) as f32;
        let max_y = (ny - 1) as f32;
        let max_z = (nz - 1) as f32;
        let chunk = 2048usize;
        let n_chunks = (n_roi + chunk - 1) / chunk;

        // AoS-4 fused loss evaluator (1 single 128-bit SIMD load per corner!)
        let eval_loss = |mm: &[[f64; 3]; 3], tt: &[f64; 3]| -> f64 {
            let parts = map_range(n_chunks, |ci| {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(n_roi);
                let mut acc = 0.0f64;
                for ri in lo..hi {
                    let [xr, yr, zr] = roi_xyz[ri];
                    let p0 = ((mm[0][0] * xr + mm[0][1] * yr + mm[0][2] * zr + c_loc[0] + tt[0]) as f32).clamp(0.0, max_x);
                    let p1 = ((mm[1][0] * xr + mm[1][1] * yr + mm[1][2] * zr + c_loc[1] + tt[1]) as f32).clamp(0.0, max_y);
                    let p2 = ((mm[2][0] * xr + mm[2][1] * yr + mm[2][2] * zr + c_loc[2] + tt[2]) as f32).clamp(0.0, max_z);
                    let x0 = p0 as usize; let y0 = p1 as usize; let z0 = p2 as usize;
                    let x1 = (x0 + 1).min(nx - 1); let y1 = (y0 + 1).min(ny - 1); let z1 = (z0 + 1).min(nz - 1);
                    let fx = p0 - x0 as f32; let fy = p1 - y0 as f32; let fz = p2 - z0 as f32;
                    let mx = 1.0 - fx; let my = 1.0 - fy; let mz = 1.0 - fz;
                    let i00 = x0 * yz + y0 * nz; let i01 = x0 * yz + y1 * nz;
                    let i10 = x1 * yz + y0 * nz; let i11 = x1 * yz + y1 * nz;
                    let w000 = mx * my * mz; let w001 = mx * my * fz;
                    let w010 = mx * fy * mz; let w011 = mx * fy * fz;
                    let w100 = fx * my * mz; let w101 = fx * my * fz;
                    let w110 = fx * fy * mz; let w111 = fx * fy * fz;
                    let a0 = t_aos[i00 + z0]; let a1 = t_aos[i00 + z1];
                    let a2 = t_aos[i01 + z0]; let a3 = t_aos[i01 + z1];
                    let a4 = t_aos[i10 + z0]; let a5 = t_aos[i10 + z1];
                    let a6 = t_aos[i11 + z0]; let a7 = t_aos[i11 + z1];
                    let fv = f_roi[ri];
                    for c in 0..4 {
                        let tv = a0[c] * w000 + a1[c] * w001 + a2[c] * w010 + a3[c] * w011
                            + a4[c] * w100 + a5[c] * w101 + a6[c] * w110 + a7[c] * w111;
                        let d = (fv[c] - tv) as f64;
                        acc += weights[c] * d * d;
                    }
                }
                acc
            });
            parts.into_iter().sum::<f64>() / n_roi as f64
        };

        let mut cur_loss = eval_loss(&m, &t_loc);
        let mut damp = 1e-2f64;

        for _ in 0..n_it {
            let inv_n = 1.0 / n_roi as f64;
            // AoS-16 fused Gauss-Newton normal equations (1 cache line per corner, 100% SIMD!)
            let partials = map_range(n_chunks, |ci| {
                let lo = ci * chunk;
                let hi = (lo + chunk).min(n_roi);
                let mut hl = [[0.0f64; 12]; 12];
                let mut bl = [0.0f64; 12];
                for ri in lo..hi {
                    let [xr, yr, zr] = roi_xyz[ri];
                    let p0 = ((m[0][0] * xr + m[0][1] * yr + m[0][2] * zr + c_loc[0] + t_loc[0]) as f32).clamp(0.0, max_x);
                    let p1 = ((m[1][0] * xr + m[1][1] * yr + m[1][2] * zr + c_loc[1] + t_loc[1]) as f32).clamp(0.0, max_y);
                    let p2 = ((m[2][0] * xr + m[2][1] * yr + m[2][2] * zr + c_loc[2] + t_loc[2]) as f32).clamp(0.0, max_z);
                    let x0 = p0 as usize; let y0 = p1 as usize; let z0 = p2 as usize;
                    let x1 = (x0 + 1).min(nx - 1); let y1 = (y0 + 1).min(ny - 1); let z1 = (z0 + 1).min(nz - 1);
                    let fx = p0 - x0 as f32; let fy = p1 - y0 as f32; let fz = p2 - z0 as f32;
                    let mx = 1.0 - fx; let my = 1.0 - fy; let mz = 1.0 - fz;
                    let i00 = x0 * yz + y0 * nz; let i01 = x0 * yz + y1 * nz;
                    let i10 = x1 * yz + y0 * nz; let i11 = x1 * yz + y1 * nz;
                    let w000 = mx * my * mz; let w001 = mx * my * fz;
                    let w010 = mx * fy * mz; let w011 = mx * fy * fz;
                    let w100 = fx * my * mz; let w101 = fx * my * fz;
                    let w110 = fx * fy * mz; let w111 = fx * fy * fz;
                    let b0 = &tg_aos[i00 + z0]; let b1 = &tg_aos[i00 + z1];
                    let b2 = &tg_aos[i01 + z0]; let b3 = &tg_aos[i01 + z1];
                    let b4 = &tg_aos[i10 + z0]; let b5 = &tg_aos[i10 + z1];
                    let b6 = &tg_aos[i11 + z0]; let b7 = &tg_aos[i11 + z1];
                    let mut s = [0.0f32; 16];
                    for k in 0..16 {
                        s[k] = b0[k] * w000 + b1[k] * w001 + b2[k] * w010 + b3[k] * w011
                            + b4[k] * w100 + b5[k] * w101 + b6[k] * w110 + b7[k] * w111;
                    }
                    let fv = f_roi[ri];
                    let mut ggg = [[0.0f64; 3]; 3];
                    let mut gres = [0.0f64; 3];
                    for c in 0..4 {
                        let wc = weights[c];
                        let off = c * 4;
                        let res = (fv[c] - s[off]) as f64;
                        let gx = s[off + 1] as f64;
                        let gy = s[off + 2] as f64;
                        let gz = s[off + 3] as f64;
                        let wg0 = wc * gx; let wg1 = wc * gy; let wg2 = wc * gz;
                        gres[0] += wg0 * res; gres[1] += wg1 * res; gres[2] += wg2 * res;
                        ggg[0][0] += wg0 * gx; ggg[0][1] += wg0 * gy; ggg[0][2] += wg0 * gz;
                        ggg[1][1] += wg1 * gy; ggg[1][2] += wg1 * gz;
                        ggg[2][2] += wg2 * gz;
                    }
                    let u = [xr, yr, zr, 1.0];
                    for a in 0..3 {
                        let gra = gres[a];
                        for p in 0..4 {
                            bl[a * 4 + p] += gra * u[p];
                        }
                        for b_ax in a..3 {
                            let gab = ggg[a][b_ax];
                            for p in 0..4 {
                                let gu = gab * u[p];
                                let q_lo = if a == b_ax { p } else { 0 };
                                for q in q_lo..4 {
                                    hl[a * 4 + p][b_ax * 4 + q] += gu * u[q];
                                }
                            }
                        }
                    }
                }
                (hl, bl)
            });

            let mut h = [[0.0f64; 12]; 12];
            let mut b = [0.0f64; 12];
            for (hl, bl) in partials {
                for r in 0..12 {
                    b[r] += bl[r] * inv_n;
                    for cc in r..12 {
                        h[r][cc] += hl[r][cc] * inv_n;
                    }
                }
            }
            for r in 0..12 {
                for cc in 0..r {
                    h[r][cc] = h[cc][r];
                }
                h[r][r] += damp * (h[r][r] + 1e-4);
            }
            let Some(dp) = solve_linear_12(h, b) else { break };
            let dm = [
                [dp[0], dp[1], dp[2]],
                [dp[4], dp[5], dp[6]],
                [dp[8], dp[9], dp[10]],
            ];
            let dt = [dp[3], dp[7], dp[11]];

            let mut accepted = false;
            let mut rel_imp = 0.0f64;
            for &step in &[1.0, 0.5, 0.25] {
                let mut m_try = [[0.0; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 { m_try[r][c] = m[r][c] + step * dm[r][c]; }
                }
                let det = det3(&m_try);
                if !(0.55..=1.75).contains(&det) { continue; }
                let t_try = [t_loc[0] + step * dt[0], t_loc[1] + step * dt[1], t_loc[2] + step * dt[2]];
                let l_try = eval_loss(&m_try, &t_try);
                if l_try < cur_loss - 1e-7 {
                    rel_imp = (cur_loss - l_try) / cur_loss.max(1e-8);
                    m = m_try;
                    t_loc = t_try;
                    cur_loss = l_try;
                    damp = (damp * 0.5).max(1e-4);
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                damp = (damp * 4.0).min(10.0);
                if damp >= 9.9 { break; }
            } else if rel_imp < 1e-4 {
                break;
            }
        }
        t_full = [t_loc[0] * factor as f64, t_loc[1] * factor as f64, t_loc[2] * factor as f64];
    }
    (m, t_full)
}

fn affine_coords(dims: [usize; 3], m: &[[f64; 3]; 3], t: &[f64; 3]) -> [Vec<f32>; 3] {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let c = [(nx - 1) as f64 * 0.5, (ny - 1) as f64 * 0.5, (nz - 1) as f64 * 0.5];
    let mut out = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for x in 0..nx {
        let xr = x as f64 - c[0];
        for y in 0..ny {
            let yr = y as f64 - c[1];
            let row = (x * ny + y) * nz;
            let b0 = m[0][0] * xr + m[0][1] * yr + c[0] + t[0];
            let b1 = m[1][0] * xr + m[1][1] * yr + c[1] + t[1];
            let b2 = m[2][0] * xr + m[2][1] * yr + c[2] + t[2];
            for z in 0..nz {
                let zr = z as f64 - c[2];
                out[0][row + z] = (b0 + m[0][2] * zr) as f32;
                out[1][row + z] = (b1 + m[1][2] * zr) as f32;
                out[2][row + z] = (b2 + m[2][2] * zr) as f32;
            }
        }
    }
    out
}

/// Fused parallel 4-channel trilinear warp: computes 8-corner weights ONCE for all 4 channels!
fn warp_4ch_into(src: &[Vec<f32>; 4], dims: [usize; 3], coords: &[Vec<f32>; 3], out: &mut [Vec<f32>; 4]) {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let max_x = (nx - 1) as f32;
    let max_y = (ny - 1) as f32;
    let max_z = (nz - 1) as f32;
    let slabs = map_range(nx, |x| {
        let base = x * yz;
        let mut s0 = vec![0.0f32; yz];
        let mut s1 = vec![0.0f32; yz];
        let mut s2 = vec![0.0f32; yz];
        let mut s3 = vec![0.0f32; yz];
        for li in 0..yz {
            let i = base + li;
            let cx = coords[0][i].clamp(0.0, max_x);
            let cy = coords[1][i].clamp(0.0, max_y);
            let cz = coords[2][i].clamp(0.0, max_z);
            let x0 = cx as usize; let y0 = cy as usize; let z0 = cz as usize;
            let x1 = (x0 + 1).min(nx - 1); let y1 = (y0 + 1).min(ny - 1); let z1 = (z0 + 1).min(nz - 1);
            let fx = cx - x0 as f32; let fy = cy - y0 as f32; let fz = cz - z0 as f32;
            let mx = 1.0 - fx; let my = 1.0 - fy; let mz = 1.0 - fz;
            let i00 = x0 * yz + y0 * nz; let i01 = x0 * yz + y1 * nz;
            let i10 = x1 * yz + y0 * nz; let i11 = x1 * yz + y1 * nz;
            let w000 = mx * my * mz; let w001 = mx * my * fz;
            let w010 = mx * fy * mz; let w011 = mx * fy * fz;
            let w100 = fx * my * mz; let w101 = fx * my * fz;
            let w110 = fx * fy * mz; let w111 = fx * fy * fz;
            let samp = |v: &[f32]| -> f32 {
                v[i00 + z0] * w000 + v[i00 + z1] * w001
                    + v[i01 + z0] * w010 + v[i01 + z1] * w011
                    + v[i10 + z0] * w100 + v[i10 + z1] * w101
                    + v[i11 + z0] * w110 + v[i11 + z1] * w111
            };
            s0[li] = samp(&src[0]);
            s1[li] = samp(&src[1]);
            s2[li] = samp(&src[2]);
            s3[li] = samp(&src[3]);
        }
        (s0, s1, s2, s3)
    });
    let [o0, o1, o2, o3] = out;
    for (x, (s0, s1, s2, s3)) in slabs.into_iter().enumerate() {
        let base = x * yz;
        o0[base..base + yz].copy_from_slice(&s0);
        o1[base..base + yz].copy_from_slice(&s1);
        o2[base..base + yz].copy_from_slice(&s2);
        o3[base..base + yz].copy_from_slice(&s3);
    }
}

fn warp_4ch(src: &[Vec<f32>; 4], src_dims: [usize; 3], coords: &[Vec<f32>; 3]) -> [Vec<f32>; 4] {
    let n = coords[0].len();
    let mut out = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    warp_4ch_into(src, src_dims, coords, &mut out);
    out
}

/// Zero-allocation AoS-3 displacement composition: `out(x) = d_base(x + u(x)) + u(x)`.
/// Packing `(dx, dy, dz)` into `[f32; 3]` cuts cache-line misses 3x and eliminates all per-slab allocs.
fn compose_disp_aos_into(d_base: &[[f32; 3]], u: &[[f32; 3]], dims: [usize; 3], out: &mut [[f32; 3]]) {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let max_x = (nx - 1) as f32;
    let max_y = (ny - 1) as f32;
    let max_z = (nz - 1) as f32;
    for_each_chunk_mut(out, yz, |x, out_slab| {
        let xf = x as f32;
        let xbase = x * yz;
        for y in 0..ny {
            let yf = y as f32;
            let row = y * nz;
            for z in 0..nz {
                let li = row + z;
                let [ux, uy, uz] = u[xbase + li];
                let cx = (xf + ux).clamp(0.0, max_x);
                let cy = (yf + uy).clamp(0.0, max_y);
                let cz = (z as f32 + uz).clamp(0.0, max_z);
                let x0 = cx as usize;
                let y0 = cy as usize;
                let z0 = cz as usize;
                let x1 = (x0 + 1).min(nx - 1);
                let y1 = (y0 + 1).min(ny - 1);
                let z1 = (z0 + 1).min(nz - 1);
                let fx = cx - x0 as f32;
                let fy = cy - y0 as f32;
                let fz = cz - z0 as f32;
                let mx = 1.0 - fx;
                let my = 1.0 - fy;
                let mz = 1.0 - fz;
                let w000 = mx * my * mz; let w001 = mx * my * fz;
                let w010 = mx * fy * mz; let w011 = mx * fy * fz;
                let w100 = fx * my * mz; let w101 = fx * my * fz;
                let w110 = fx * fy * mz; let w111 = fx * fy * fz;
                let i00 = x0 * yz + y0 * nz; let i01 = x0 * yz + y1 * nz;
                let i10 = x1 * yz + y0 * nz; let i11 = x1 * yz + y1 * nz;
                let a0 = d_base[i00 + z0]; let a1 = d_base[i00 + z1];
                let a2 = d_base[i01 + z0]; let a3 = d_base[i01 + z1];
                let a4 = d_base[i10 + z0]; let a5 = d_base[i10 + z1];
                let a6 = d_base[i11 + z0]; let a7 = d_base[i11 + z1];
                out_slab[li] = [
                    a0[0] * w000 + a1[0] * w001 + a2[0] * w010 + a3[0] * w011
                        + a4[0] * w100 + a5[0] * w101 + a6[0] * w110 + a7[0] * w111 + ux,
                    a0[1] * w000 + a1[1] * w001 + a2[1] * w010 + a3[1] * w011
                        + a4[1] * w100 + a5[1] * w101 + a6[1] * w110 + a7[1] * w111 + uy,
                    a0[2] * w000 + a1[2] * w001 + a2[2] * w010 + a3[2] * w011
                        + a4[2] * w100 + a5[2] * w101 + a6[2] * w110 + a7[2] * w111 + uz,
                ];
            }
        }
    });
}

/// Zero-allocation AoS-4 trilinear warp driven directly by `disp` (no intermediate `coords` buffer!).
fn warp_4ch_aos_into(m0_aos: &[[f32; 4]], disp: &[Vec<f32>; 3], dims: [usize; 3], out: &mut [[f32; 4]]) {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let max_x = (nx - 1) as f32;
    let max_y = (ny - 1) as f32;
    let max_z = (nz - 1) as f32;
    let d0 = &disp[0];
    let d1 = &disp[1];
    let d2 = &disp[2];
    for_each_chunk_mut(out, yz, |x, out_slab| {
        let xf = x as f32;
        let xbase = x * yz;
        for y in 0..ny {
            let yf = y as f32;
            let row = y * nz;
            for z in 0..nz {
                let li = row + z;
                let i = xbase + li;
                let cx = (xf + d0[i]).clamp(0.0, max_x);
                let cy = (yf + d1[i]).clamp(0.0, max_y);
                let cz = (z as f32 + d2[i]).clamp(0.0, max_z);
                let x0 = cx as usize;
                let y0 = cy as usize;
                let z0 = cz as usize;
                let x1 = (x0 + 1).min(nx - 1);
                let y1 = (y0 + 1).min(ny - 1);
                let z1 = (z0 + 1).min(nz - 1);
                let fx = cx - x0 as f32;
                let fy = cy - y0 as f32;
                let fz = cz - z0 as f32;
                let mx = 1.0 - fx;
                let my = 1.0 - fy;
                let mz = 1.0 - fz;
                let w000 = mx * my * mz; let w001 = mx * my * fz;
                let w010 = mx * fy * mz; let w011 = mx * fy * fz;
                let w100 = fx * my * mz; let w101 = fx * my * fz;
                let w110 = fx * fy * mz; let w111 = fx * fy * fz;
                let i00 = x0 * yz + y0 * nz; let i01 = x0 * yz + y1 * nz;
                let i10 = x1 * yz + y0 * nz; let i11 = x1 * yz + y1 * nz;
                let a0 = m0_aos[i00 + z0]; let a1 = m0_aos[i00 + z1];
                let a2 = m0_aos[i01 + z0]; let a3 = m0_aos[i01 + z1];
                let a4 = m0_aos[i10 + z0]; let a5 = m0_aos[i10 + z1];
                let a6 = m0_aos[i11 + z0]; let a7 = m0_aos[i11 + z1];
                let mut v = [0.0f32; 4];
                for c in 0..4 {
                    v[c] = a0[c] * w000 + a1[c] * w001 + a2[c] * w010 + a3[c] * w011
                        + a4[c] * w100 + a5[c] * w101 + a6[c] * w110 + a7[c] * w111;
                }
                out_slab[li] = v;
            }
        }
    });
}

fn upsample_disp(disp: &[Vec<f32>; 3], src_dims: [usize; 3], dst_dims: [usize; 3]) -> [Vec<f32>; 3] {
    let [nx, ny, nz] = dst_dims;
    let n = nx * ny * nz;
    let zf = [
        dst_dims[0] as f32 / src_dims[0] as f32,
        dst_dims[1] as f32 / src_dims[1] as f32,
        dst_dims[2] as f32 / src_dims[2] as f32,
    ];
    // Match scipy.ndimage.zoom(order=1): src_coord = i * (src_n - 1) / (dst_n - 1)
    let sx_scale = (src_dims[0] - 1) as f32 / (dst_dims[0] - 1).max(1) as f32;
    let sy_scale = (src_dims[1] - 1) as f32 / (dst_dims[1] - 1).max(1) as f32;
    let sz_scale = (src_dims[2] - 1) as f32 / (dst_dims[2] - 1).max(1) as f32;

    let mut out = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
    for x in 0..nx {
        let sx = x as f32 * sx_scale;
        for y in 0..ny {
            let sy = y as f32 * sy_scale;
            let row = (x * ny + y) * nz;
            for z in 0..nz {
                let sz = z as f32 * sz_scale;
                let i = row + z;
                out[0][i] = trilinear_nearest(&disp[0], src_dims, sx, sy, sz) * zf[0];
                out[1][i] = trilinear_nearest(&disp[1], src_dims, sx, sy, sz) * zf[1];
                out[2][i] = trilinear_nearest(&disp[2], src_dims, sx, sy, sz) * zf[2];
            }
        }
    }
    out
}

struct DemonsLevelState {
    dims: [usize; 3],
    f_aos: Vec<[f32; 4]>,
    m0_aos: Vec<[f32; 4]>,
    gf_aos: Vec<[f32; 12]>,
    fov_loc: Vec<bool>,
    disp: [Vec<f32>; 3],
    // Reusable zero-allocation scratch buffers across all iterations
    mc_aos: Vec<[f32; 4]>,
    u_aos: Vec<[f32; 3]>,
    u_soa: [Vec<f32>; 3],
    disp_aos: Vec<[f32; 3]>,
    exp_a: Vec<[f32; 3]>,
    exp_b: Vec<[f32; 3]>,
    g_out: Vec<f32>,
    g_tmp: Vec<f32>,
    ch_w: [f32; 4],
    sig_fl: f64,
    sig_df: f64,
    n_sq: usize,
    iter_done: usize,
    iter_total: usize,
}

impl DemonsLevelState {
    fn new(
        dims: [usize; 3],
        f_loc: [Vec<f32>; 4],
        m0_loc: [Vec<f32>; 4],
        fov_loc: Vec<bool>,
        disp: [Vec<f32>; 3],
        ch_w: [f32; 4],
        sig_fl: f64,
        sig_df: f64,
        n_sq: usize,
        iter_total: usize,
    ) -> Self {
        let gf = [
            gradient_3d(&f_loc[0], dims),
            gradient_3d(&f_loc[1], dims),
            gradient_3d(&f_loc[2], dims),
            gradient_3d(&f_loc[3], dims),
        ];
        let n = dims[0] * dims[1] * dims[2];
        let mut f_aos = vec![[0.0f32; 4]; n];
        let mut m0_aos = vec![[0.0f32; 4]; n];
        let mut gf_aos = vec![[0.0f32; 12]; n];
        for i in 0..n {
            f_aos[i] = [f_loc[0][i], f_loc[1][i], f_loc[2][i], f_loc[3][i]];
            m0_aos[i] = [m0_loc[0][i], m0_loc[1][i], m0_loc[2][i], m0_loc[3][i]];
            gf_aos[i] = [
                gf[0][0][i], gf[0][1][i], gf[0][2][i],
                gf[1][0][i], gf[1][1][i], gf[1][2][i],
                gf[2][0][i], gf[2][1][i], gf[2][2][i],
                gf[3][0][i], gf[3][1][i], gf[3][2][i],
            ];
        }
        Self {
            dims,
            f_aos,
            m0_aos,
            gf_aos,
            fov_loc,
            disp,
            mc_aos: vec![[0.0; 4]; n],
            u_aos: vec![[0.0; 3]; n],
            u_soa: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
            disp_aos: vec![[0.0; 3]; n],
            exp_a: vec![[0.0; 3]; n],
            exp_b: vec![[0.0; 3]; n],
            g_out: vec![0.0; n],
            g_tmp: vec![0.0; n],
            ch_w,
            sig_fl,
            sig_df,
            n_sq,
            iter_done: 0,
            iter_total,
        }
    }

    fn run_one_iter(&mut self, cfg: &M1ClassicalConfig) {
        let [nx, ny, nz] = self.dims;
        let yz = ny * nz;
        let n = nx * yz;
        let alpha2 = cfg.alpha_reg * cfg.alpha_reg;
        let max_step = cfg.max_step_vox;
        let ch_w = self.ch_w;

        // 1. Zero-alloc AoS-4 parallel warp (1 SIMD vector per corner, no `coords` buffer!)
        warp_4ch_aos_into(&self.m0_aos, &self.disp, self.dims, &mut self.mc_aos);

        // 2. Fused zero-alloc parallel gradient + symmetric Demons force + step clamp directly into `u_aos`!
        // Eliminates 7 full-volume buffers (`gm[0..3]`, `num[0..3]`, `den`) = ~10.5 MB traffic per iter!
        let mc_aos = &self.mc_aos;
        let f_aos = &self.f_aos;
        let gf_aos = &self.gf_aos;
        let fov_loc = &self.fov_loc;
        for_each_chunk_mut(&mut self.u_aos, yz, |x, u_slab| {
            let xbase = x * yz;
            let xm = if x > 0 { (x - 1) * yz } else { 0 };
            let xp = if x + 1 < nx { (x + 1) * yz } else { (nx - 1) * yz };
            let inv_dx = if x > 0 && x + 1 < nx { 0.5f32 } else { 1.0f32 };
            for y in 0..ny {
                let row = y * nz;
                let ym_off = if y > 0 { (y - 1) * nz } else { 0 };
                let yp_off = if y + 1 < ny { (y + 1) * nz } else { (ny - 1) * nz };
                let inv_dy = if y > 0 && y + 1 < ny { 0.5f32 } else { 1.0f32 };
                for z in 0..nz {
                    let li = row + z;
                    let i = xbase + li;
                    if !fov_loc[i] {
                        u_slab[li] = [0.0, 0.0, 0.0];
                        continue;
                    }
                    let mc_xm = mc_aos[xm + li];
                    let mc_xp = mc_aos[xp + li];
                    let mc_ym = mc_aos[xbase + ym_off + z];
                    let mc_yp = mc_aos[xbase + yp_off + z];
                    let zm = if z > 0 { z - 1 } else { 0 };
                    let zp = if z + 1 < nz { z + 1 } else { nz - 1 };
                    let inv_dz = if z > 0 && z + 1 < nz { 0.5f32 } else { 1.0f32 };
                    let mc_zm = mc_aos[xbase + row + zm];
                    let mc_zp = mc_aos[xbase + row + zp];

                    let fc = f_aos[i];
                    let mc = mc_aos[i];
                    let gfi = gf_aos[i];
                    let (mut n0, mut n1, mut n2, mut den) = (0.0f32, 0.0f32, 0.0f32, 1e-4f32);
                    for c in 0..4 {
                        let wc = ch_w[c];
                        let diff = fc[c] - mc[c];
                        let gmx = (mc_xp[c] - mc_xm[c]) * inv_dx;
                        let gmy = (mc_yp[c] - mc_ym[c]) * inv_dy;
                        let gmz = (mc_zp[c] - mc_zm[c]) * inv_dz;
                        let gxs = 0.5 * (gfi[c * 3] + gmx);
                        let gys = 0.5 * (gfi[c * 3 + 1] + gmy);
                        let gzs = 0.5 * (gfi[c * 3 + 2] + gmz);
                        let wd = wc * diff;
                        n0 += wd * gxs;
                        n1 += wd * gys;
                        n2 += wd * gzs;
                        den += wc * (gxs * gxs + gys * gys + gzs * gzs + alpha2 * diff * diff);
                    }
                    let inv_d = 1.0 / den;
                    let ux = n0 * inv_d;
                    let uy = n1 * inv_d;
                    let uz = n2 * inv_d;
                    let mag = (ux * ux + uy * uy + uz * uz).sqrt() + 1e-6;
                    let sc = (max_step / mag).min(1.0);
                    u_slab[li] = [ux * sc, uy * sc, uz * sc];
                }
            }
        });

        // 3. Zero-alloc ping-pong fluid Gaussian smoothing (truncate=3.0)
        for i in 0..n {
            let v = self.u_aos[i];
            self.u_soa[0][i] = v[0];
            self.u_soa[1][i] = v[1];
            self.u_soa[2][i] = v[2];
        }
        for a in 0..3 {
            gaussian_filter_3d_into(
                &self.u_soa[a],
                self.dims,
                [self.sig_fl; 3],
                3.0,
                &mut self.g_out,
                &mut self.g_tmp,
            );
            std::mem::swap(&mut self.u_soa[a], &mut self.g_out);
        }

        // 4. Zero-alloc AoS-3 scaling-and-squaring exp(u) + composition disp o exp(u)
        let scale = 1.0f32 / (1usize << self.n_sq) as f32;
        for i in 0..n {
            self.exp_a[i] = [
                self.u_soa[0][i] * scale,
                self.u_soa[1][i] * scale,
                self.u_soa[2][i] * scale,
            ];
            self.disp_aos[i] = [self.disp[0][i], self.disp[1][i], self.disp[2][i]];
        }
        for _ in 0..self.n_sq {
            compose_disp_aos_into(&self.exp_a, &self.exp_a, self.dims, &mut self.exp_b);
            std::mem::swap(&mut self.exp_a, &mut self.exp_b);
        }
        compose_disp_aos_into(&self.disp_aos, &self.exp_a, self.dims, &mut self.exp_b);

        // 5. Zero-alloc ping-pong diffusive Gaussian smoothing (truncate=3.0)
        for i in 0..n {
            let v = self.exp_b[i];
            self.u_soa[0][i] = v[0];
            self.u_soa[1][i] = v[1];
            self.u_soa[2][i] = v[2];
        }
        for a in 0..3 {
            gaussian_filter_3d_into(
                &self.u_soa[a],
                self.dims,
                [self.sig_df; 3],
                3.0,
                &mut self.disp[a],
                &mut self.g_tmp,
            );
        }
        self.iter_done += 1;
    }
}

// ============================================================================
// Stage 4A: 3D Geodesic Sulcal-Barrier Boundary Snap (Binary-Heap Dijkstra)
// ============================================================================

#[derive(Copy, Clone)]
struct HeapItem {
    dist: f32,
    node: u32,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool { self.dist == other.dist }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.dist.total_cmp(&self.dist)
    }
}

fn solve_geodesic_3d_competition(
    act: &[bool],
    node_cost: &[f32],
    seed_m1: &[bool],
    seed_ot: &[bool],
    dims: [usize; 3],
) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    let mut id_map = vec![u32::MAX; n];
    let mut act_coords: Vec<(usize, usize, usize, usize)> = Vec::new();
    for x in 0..nx {
        for y in 0..ny {
            let row = (x * ny + y) * nz;
            for z in 0..nz {
                let i = row + z;
                if act[i] {
                    id_map[i] = act_coords.len() as u32;
                    act_coords.push((x, y, z, i));
                }
            }
        }
    }
    let m = act_coords.len();
    if m == 0 {
        return vec![0.0; n];
    }

    // 18-connected offsets (6 face + 12 edge) matching segment_m1.py::_solve_geodesic_3d_competition
    let mut nbr_offs: Vec<(isize, isize, isize, f32)> = Vec::with_capacity(18);
    for dx in -1isize..=1 {
        for dy in -1isize..=1 {
            for dz in -1isize..=1 {
                let s = dx.abs() + dy.abs() + dz.abs();
                if s == 1 || s == 2 {
                    nbr_offs.push((dx, dy, dz, (s as f32).sqrt()));
                }
            }
        }
    }

    let run_dijkstra = |seeds: &[bool]| -> Vec<f32> {
        let mut dist = vec![f32::INFINITY; m];
        let mut heap = BinaryHeap::new();
        for (u, &(_, _, _, gi)) in act_coords.iter().enumerate() {
            if seeds[gi] {
                dist[u] = 0.0;
                heap.push(HeapItem { dist: 0.0, node: u as u32 });
            }
        }
        while let Some(HeapItem { dist: d, node }) = heap.pop() {
            let u = node as usize;
            if d > dist[u] {
                continue;
            }
            let (x, y, z, gi) = act_coords[u];
            let cu = node_cost[gi];
            for &(dx, dy, dz, step_len) in &nbr_offs {
                let xx = x as isize + dx;
                let yy = y as isize + dy;
                let zz = z as isize + dz;
                if xx < 0 || xx >= nx as isize || yy < 0 || yy >= ny as isize || zz < 0 || zz >= nz as isize {
                    continue;
                }
                let ngi = idx3(xx as usize, yy as usize, zz as usize, ny, nz);
                let v = id_map[ngi];
                if v == u32::MAX {
                    continue;
                }
                let w = 0.5 * (cu + node_cost[ngi]) * step_len;
                let nd = d + w;
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    heap.push(HeapItem { dist: nd, node: v });
                }
            }
        }
        dist
    };

    let d_m1 = run_dijkstra(seed_m1);
    let d_ot = run_dijkstra(seed_ot);

    let mut margin = vec![0.0f32; n];
    for (u, &(_, _, _, gi)) in act_coords.iter().enumerate() {
        let a = d_m1[u];
        let b = d_ot[u];
        let raw = if a.is_finite() && b.is_finite() {
            b - a
        } else if a.is_finite() {
            50.0
        } else {
            -50.0
        };
        margin[gi] = raw.clamp(-50.0, 50.0);
    }
    margin
}

fn apply_sulcal_snap(pat_ch: &[Vec<f32>; 4], p_m1l: &mut Vec<f32>, p_m1r: &mut Vec<f32>, p_s1l: &[f32], p_s1r: &[f32]) {
    let n = pat_ch[0].len();
    let mut node_cost = vec![1.0f32; n];
    for i in 0..n {
        let sb = pat_ch[3][i].max(((0.40 - pat_ch[1][i]) * 3.0).clamp(0.0, 1.5));
        node_cost[i] = 1.0 + 22.0 * sb.powf(1.5);
    }
    for side in 0..2 {
        let (pm, ps) = if side == 0 { (&mut *p_m1l, p_s1l) } else { (&mut *p_m1r, p_s1r) };
        let mut act = vec![false; n];
        let mut s_m1 = vec![false; n];
        let mut s_ot = vec![false; n];
        let (mut n_m1, mut n_ot) = (0usize, 0usize);
        for i in 0..n {
            if pat_ch[0][i] > -0.02 && (pm[i] >= 0.04 || ps[i] >= 0.08) {
                act[i] = true;
                if pm[i] >= 0.50 && pm[i] > ps[i] + 0.15 && pat_ch[1][i] >= 0.35 {
                    s_m1[i] = true;
                    n_m1 += 1;
                } else if ps[i] >= 0.32 || (pm[i] <= 0.08 && pat_ch[1][i] >= 0.35) {
                    s_ot[i] = true;
                    n_ot += 1;
                }
            }
        }
        if n_m1 >= 20 && n_ot >= 20 {
            let mg = solve_geodesic_3d_competition(&act, &node_cost, &s_m1, &s_ot, TPL_DIMS);
            for i in 0..n {
                if act[i] {
                    let p_geo = 1.0 / (1.0 + (-(mg[i] * 0.45).clamp(-10.0, 10.0)).exp());
                    pm[i] = 0.55 * pm[i] + 0.45 * p_geo;
                }
            }
        }
    }
}

// ============================================================================
// Stage 4B: Native-Resolution Upsampling + CTA-Safe Parenchyma Gate
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn extract_native_mask(
    vol: &impl VolumeGrid,
    bf: &BrainFrame,
    pat_ch: &[Vec<f32>; 4],
    p_m1l: &[f32],
    p_m1r: &[f32],
    p_s1l: &[f32],
    p_s1r: &[f32],
    cfg: &M1ClassicalConfig,
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
) -> Result<(Vec<u8>, M1ClassicalStats), String> {
    let [nx_v, ny_v, nz_v] = vol.dims();
    let sp = vol.spacing();
    let aff = vol.affine();
    let ainv = mat4_inv_affine(&aff)?;
    let mut out = vec![0u8; nx_v * ny_v * nz_v];

    let mut stats = M1ClassicalStats {
        vertex_cut: bf.vertex_cut,
        is_cta: bf.is_cta,
        yaw_deg: bf.yaw_deg,
        roll_deg: bf.roll_deg,
        pitch_deg: bf.pitch_deg,
        hu_par: bf.hu_par,
        hu_mad: bf.hu_mad,
        ..Default::default()
    };

    let [tnx, tny, tnz] = TPL_DIMS;
    let tyz = tny * tnz;
    let tmax_x = (tnx - 1) as f64;
    let tmax_y = (tny - 1) as f64;
    let tmax_z = (tnz - 1) as f64;
    let pat_sdf = &pat_ch[0];
    let hu_par = bf.hu_par as f32;
    let ves_thr = (40.0f64).max(4.5 * bf.hu_mad) as f32;
    let sigs = [
        if sp[0] < 1.25 { 0.75 / sp[0] } else { 0.0 },
        if sp[1] < 1.25 { 0.75 / sp[1] } else { 0.0 },
        if sp[2] < 1.25 { 0.75 / sp[2] } else { 0.0 },
    ];
    let rad_cl = [
        if sp[0] <= 1.2 { ((1.0 / sp[0]).round() as usize).max(1) } else { 0 },
        if sp[1] <= 1.2 { ((1.0 / sp[1]).round() as usize).max(1) } else { 0 },
        if sp[2] <= 1.2 { ((1.0 / sp[2]).round() as usize).max(1) } else { 0 },
    ];
    let do_close = rad_cl[0] > 0 || rad_cl[1] > 0 || rad_cl[2] > 0;
    let vox_cm3 = sp[0] * sp[1] * sp[2] / 1000.0;

    // Process each hemisphere in its own tight native bounding box (~3.5x smaller crop on high-res CTA!)
    for (is_left, pm_self, pm_other, ps_self, oid) in [
        (true, p_m1l, p_m1r, p_s1l, left_id),
        (false, p_m1r, p_m1l, p_s1r, right_id),
    ] {
        let mut tlo = [tnx, tny, tnz];
        let mut thi = [0usize, 0, 0];
        let mut any_m1 = false;
        for x in 0..tnx {
            for y in 0..tny {
                let row = (x * tny + y) * tnz;
                for z in 0..tnz {
                    if pm_self[row + z] >= 0.28 && pat_sdf[row + z] > -0.02 {
                        any_m1 = true;
                        if x < tlo[0] { tlo[0] = x; }
                        if x > thi[0] { thi[0] = x; }
                        if y < tlo[1] { tlo[1] = y; }
                        if y > thi[1] { thi[1] = y; }
                        if z < tlo[2] { tlo[2] = z; }
                        if z > thi[2] { thi[2] = z; }
                    }
                }
            }
        }
        if !any_m1 {
            continue;
        }
        let b_lo = [
            TPL_LO[0] + (tlo[0] as f64 - 3.0) * TPL_ISO,
            TPL_LO[1] + (tlo[1] as f64 - 3.0) * TPL_ISO,
            TPL_LO[2] + (tlo[2] as f64 - 3.0) * TPL_ISO,
        ];
        let b_hi = [
            TPL_LO[0] + (thi[0] as f64 + 4.0) * TPL_ISO,
            TPL_LO[1] + (thi[1] as f64 + 4.0) * TPL_ISO,
            TPL_LO[2] + (thi[2] as f64 + 4.0) * TPL_ISO,
        ];
        let mut vmin = [f64::INFINITY; 3];
        let mut vmax = [f64::NEG_INFINITY; 3];
        for &bx in &[b_lo[0], b_hi[0]] {
            for &by in &[b_lo[1], b_hi[1]] {
                for &bz in &[b_lo[2], b_hi[2]] {
                    let cv = mat4_mul_pt(&ainv, bf.brain_to_world([bx, by, bz]));
                    for a in 0..3 {
                        if cv[a] < vmin[a] { vmin[a] = cv[a]; }
                        if cv[a] > vmax[a] { vmax[a] = cv[a]; }
                    }
                }
            }
        }
        let lo = [
            (vmin[0].floor() as isize).clamp(0, nx_v as isize - 1) as usize,
            (vmin[1].floor() as isize).clamp(0, ny_v as isize - 1) as usize,
            (vmin[2].floor() as isize).clamp(0, nz_v as isize - 1) as usize,
        ];
        let hi = [
            (vmax[0].ceil() as isize + 1).clamp(lo[0] as isize + 1, nx_v as isize) as usize,
            (vmax[1].ceil() as isize + 1).clamp(lo[1] as isize + 1, ny_v as isize) as usize,
            (vmax[2].ceil() as isize + 1).clamp(lo[2] as isize + 1, nz_v as isize) as usize,
        ];
        let cdims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        let [cx, cy, cz] = cdims;
        let cyz = cy * cz;
        let cn = cx * cyz;

        let crop_slabs = map_range(cx, |x| {
            let mut r_s = vec![0.0f32; cyz];
            let mut v_s = vec![false; cyz];
            let mut c_s = vec![0.0f32; cyz];
            for y in 0..cy {
                let row = y * cz;
                for z in 0..cz {
                    let v = vol.get_f32(lo[0] + x, lo[1] + y, lo[2] + z);
                    let i = row + z;
                    r_s[i] = v;
                    let rel = v - hu_par;
                    if bf.is_cta && rel > ves_thr && v < 280.0 {
                        v_s[i] = true;
                        c_s[i] = 0.0;
                    } else {
                        c_s[i] = rel.clamp(-45.0, 65.0);
                    }
                }
            }
            (r_s, v_s, c_s)
        });
        let mut raw_crop = Vec::with_capacity(cn);
        let mut ves_c = Vec::with_capacity(cn);
        let mut cl_c = Vec::with_capacity(cn);
        for (r, v, c) in crop_slabs {
            raw_crop.extend_from_slice(&r);
            ves_c.extend_from_slice(&v);
            cl_c.extend_from_slice(&c);
        }
        let sm_crop = gaussian_filter_3d(&cl_c, cdims, sigs);
        let nat_tissue: Vec<bool> = (0..cn)
            .map(|i| sm_crop[i] >= cfg.csf_cut_rel_hu && sm_crop[i] <= 38.0 && raw_crop[i] < 150.0 && !ves_c[i])
            .collect();

        let mut aff_t = [0.0; 3];
        for r in 0..3 {
            aff_t[r] = aff[r][3]
                + aff[r][0] * lo[0] as f64
                + aff[r][1] * lo[1] as f64
                + aff[r][2] * lo[2] as f64
                - bf.origin_w[r];
        }
        let mut m_c2t = [[0.0f64; 3]; 3];
        let mut t_c2t = [0.0f64; 3];
        for r in 0..3 {
            t_c2t[r] = (bf.r[r][0] * aff_t[0] + bf.r[r][1] * aff_t[1] + bf.r[r][2] * aff_t[2] - TPL_LO[r]) / TPL_ISO;
            for c in 0..3 {
                m_c2t[r][c] = (bf.r[r][0] * aff[0][c] + bf.r[r][1] * aff[1][c] + bf.r[r][2] * aff[2][c]) / TPL_ISO;
            }
        }

        let mut m = vec![false; cn];
        for_each_chunk_mut(&mut m, cyz, |x, m_slab| {
            let xf = x as f64;
            let xbase = x * cyz;
            for y in 0..cy {
                let yf = y as f64;
                let row = y * cz;
                let fx_xy = m_c2t[0][0] * xf + m_c2t[0][1] * yf + t_c2t[0];
                let fy_xy = m_c2t[1][0] * xf + m_c2t[1][1] * yf + t_c2t[1];
                let fz_xy = m_c2t[2][0] * xf + m_c2t[2][1] * yf + t_c2t[2];
                for z in 0..cz {
                    let li = row + z;
                    if !nat_tissue[xbase + li] { continue; }
                    let zf = z as f64;
                    let fx = fx_xy + m_c2t[0][2] * zf;
                    let fy = fy_xy + m_c2t[1][2] * zf;
                    let fz = fz_xy + m_c2t[2][2] * zf;
                    if fx < 0.0 || fy < 0.0 || fz < 0.0 || fx > tmax_x || fy > tmax_y || fz > tmax_z {
                        continue;
                    }
                    let x0 = fx as usize; let y0 = fy as usize; let z0 = fz as usize;
                    let x1 = (x0 + 1).min(tnx - 1); let y1 = (y0 + 1).min(tny - 1); let z1 = (z0 + 1).min(tnz - 1);
                    let tx = (fx - x0 as f64) as f32; let ty = (fy - y0 as f64) as f32; let tz = (fz - z0 as f64) as f32;
                    let mx = 1.0 - tx; let my = 1.0 - ty; let mz = 1.0 - tz;
                    let i00 = x0 * tyz + y0 * tnz; let i01 = x0 * tyz + y1 * tnz;
                    let i10 = x1 * tyz + y0 * tnz; let i11 = x1 * tyz + y1 * tnz;
                    let samp = |v: &[f32]| -> f32 {
                        let c00 = v[i00 + z0] * mz + v[i00 + z1] * tz;
                        let c01 = v[i01 + z0] * mz + v[i01 + z1] * tz;
                        let c10 = v[i10 + z0] * mz + v[i10 + z1] * tz;
                        let c11 = v[i11 + z0] * mz + v[i11 + z1] * tz;
                        (c00 * my + c01 * ty) * mx + (c10 * my + c11 * ty) * tx
                    };
                    if samp(pat_sdf) <= -0.02 { continue; }
                    let ms = samp(pm_self);
                    if ms < cfg.prob_thr { continue; }
                    let mo = samp(pm_other);
                    let ss = samp(ps_self);
                    let win_other = if is_left { ms >= mo } else { ms > mo };
                    if ms > ss + cfg.s1_margin && win_other {
                        m_slab[li] = true;
                    }
                }
            }
        });

        if !m.iter().any(|&b| b) {
            continue;
        }
        if do_close {
            let morph_1d = |src: &[bool], dilate: bool| -> Vec<bool> {
                let mut cur = src.to_vec();
                if rad_cl[2] > 0 {
                    let r = rad_cl[2];
                    let win = 2 * r + 1;
                    let mut nxt = vec![false; cn];
                    for xy in 0..(cx * cy) {
                        let base = xy * cz;
                        let mut sum = 0usize;
                        for z in 0..cz.min(r + 1) { if cur[base + z] { sum += 1; } }
                        for z in 0..cz {
                            nxt[base + z] = if dilate { sum > 0 } else { sum == win };
                            if z >= r && cur[base + z - r] { sum -= 1; }
                            if z + r + 1 < cz && cur[base + z + r + 1] { sum += 1; }
                        }
                    }
                    cur = nxt;
                }
                if rad_cl[1] > 0 {
                    let r = rad_cl[1];
                    let win = 2 * r + 1;
                    let mut nxt = vec![false; cn];
                    for x in 0..cx {
                        for z in 0..cz {
                            let mut sum = 0usize;
                            for y in 0..cy.min(r + 1) { if cur[(x * cy + y) * cz + z] { sum += 1; } }
                            for y in 0..cy {
                                nxt[(x * cy + y) * cz + z] = if dilate { sum > 0 } else { sum == win };
                                if y >= r && cur[(x * cy + y - r) * cz + z] { sum -= 1; }
                                if y + r + 1 < cy && cur[(x * cy + y + r + 1) * cz + z] { sum += 1; }
                            }
                        }
                    }
                    cur = nxt;
                }
                if rad_cl[0] > 0 {
                    let r = rad_cl[0];
                    let win = 2 * r + 1;
                    let mut nxt = vec![false; cn];
                    for yz_i in 0..cyz {
                        let mut sum = 0usize;
                        for x in 0..cx.min(r + 1) { if cur[x * cyz + yz_i] { sum += 1; } }
                        for x in 0..cx {
                            nxt[x * cyz + yz_i] = if dilate { sum > 0 } else { sum == win };
                            if x >= r && cur[(x - r) * cyz + yz_i] { sum -= 1; }
                            if x + r + 1 < cx && cur[(x + r + 1) * cyz + yz_i] { sum += 1; }
                        }
                    }
                    cur = nxt;
                }
                cur
            };
            let dil = morph_1d(&m, true);
            let cl = morph_1d(&dil, false);
            for i in 0..cn {
                m[i] = cl[i] && nat_tissue[i];
            }
        }
        let (lab_cc, sizes) = label_3d(&m, cdims);
        if sizes.len() > 2 {
            let mx = sizes[1..].iter().copied().max().unwrap_or(0);
            let min_keep = ((0.10 * mx as f64) as usize).max(1);
            for i in 0..cn {
                let l = lab_cc[i] as usize;
                m[i] = l > 0 && sizes[l] >= min_keep;
            }
        }
        let mut cnt = 0usize;
        for x in 0..cx {
            let gx = lo[0] + x;
            for y in 0..cy {
                let gy = lo[1] + y;
                let row = (x * cy + y) * cz;
                for z in 0..cz {
                    if m[row + z] {
                        let gz = lo[2] + z;
                        let oi = if fortran_order {
                            (gz * ny_v + gy) * nx_v + gx
                        } else {
                            (gx * ny_v + gy) * nz_v + gz
                        };
                        out[oi] = oid;
                        cnt += 1;
                    }
                }
            }
        }
        let cm3 = cnt as f64 * vox_cm3;
        if is_left { stats.left_cm3 = cm3; } else { stats.right_cm3 = cm3; }
    }

    Ok((out, stats))
}

// ============================================================================
// Incremental Non-Blocking Session for Smooth 60 FPS Browser WASM Execution
// ============================================================================

enum Stage {
    Init,
    Channels,
    Affine,
    Demons4x(DemonsLevelState),
    Demons2x(DemonsLevelState),
    Demons1x {
        full_disp: [Vec<f32>; 3],
        crop_lo: [usize; 3],
        crop_hi: [usize; 3],
        level: DemonsLevelState,
    },
    SnapAndUpsample([Vec<f32>; 3]),
    Done,
}

pub struct M1ClassicalSession {
    cfg: M1ClassicalConfig,
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
    stage: Stage,
    bf: Option<BrainFrame>,
    pat_ch: Option<[Vec<f32>; 4]>,
    in_fov: Option<Vec<bool>>,
    aff_coords: Option<[Vec<f32>; 3]>,
    tpl_ch_aff: Option<[Vec<f32>; 4]>,
    result: Option<(Vec<u8>, M1ClassicalStats)>,
}

impl M1ClassicalSession {
    pub fn new(left_id: u8, right_id: u8, fortran_order: bool, cfg: M1ClassicalConfig) -> Self {
        Self {
            cfg,
            left_id,
            right_id,
            fortran_order,
            stage: Stage::Init,
            bf: None,
            pat_ch: None,
            in_fov: None,
            aff_coords: None,
            tpl_ch_aff: None,
            result: None,
        }
    }

    pub fn take_result(&mut self) -> Option<(Vec<u8>, M1ClassicalStats)> {
        self.result.take()
    }

    /// Execute one bounded chunk of classical M1 segmentation; returns progress in `[0.0, 1.0]`.
    pub fn step(&mut self, vol: &impl VolumeGrid, tpl: &M1ClassicalTemplate) -> Result<f32, String> {
        match std::mem::replace(&mut self.stage, Stage::Done) {
            Stage::Init => {
                self.bf = Some(build_brain_frame(vol)?);
                self.stage = Stage::Channels;
                Ok(0.12)
            }
            Stage::Channels => {
                let bf = self.bf.as_ref().unwrap();
                let (pat_ch, in_fov) = extract_canonical_channels(vol, bf)?;
                self.pat_ch = Some(pat_ch);
                self.in_fov = Some(in_fov);
                self.stage = Stage::Affine;
                Ok(0.24)
            }
            Stage::Affine => {
                let pat_ch = self.pat_ch.as_ref().unwrap();
                let in_fov = self.in_fov.as_ref().unwrap();
                let (m_aff, t_aff) = fit_affine_3d(
                    pat_ch,
                    &tpl.channels,
                    in_fov,
                    [2.2, 0.9, 0.35, 0.45],
                    self.cfg.affine_iters_coarse,
                    self.cfg.affine_iters_mid,
                );
                let ac = affine_coords(TPL_DIMS, &m_aff, &t_aff);
                let tpl_aff = warp_4ch(&tpl.channels, TPL_DIMS, &ac);
                self.aff_coords = Some(ac);

                let (f4, d4) = downsample_4ch(pat_ch, TPL_DIMS, 4);
                let (m4, _) = downsample_4ch(&tpl_aff, TPL_DIMS, 4);
                let fov4 = downsample_mask(in_fov, TPL_DIMS, 4);
                let n4 = d4[0] * d4[1] * d4[2];
                let disp4 = [vec![0.0f32; n4], vec![0.0f32; n4], vec![0.0f32; n4]];
                let lvl4 = DemonsLevelState::new(
                    d4,
                    f4,
                    m4,
                    fov4,
                    disp4,
                    [1.6, 1.0, 0.75, 0.40],
                    self.cfg.sigma_fluid,
                    self.cfg.sigma_diff_coarse,
                    2,
                    self.cfg.iters_4x,
                );
                self.tpl_ch_aff = Some(tpl_aff);
                self.stage = Stage::Demons4x(lvl4);
                Ok(0.32)
            }
            Stage::Demons4x(mut lvl) => {
                for _ in 0..6 {
                    if lvl.iter_done < lvl.iter_total {
                        lvl.run_one_iter(&self.cfg);
                    }
                }
                if lvl.iter_done < lvl.iter_total {
                    let frac = lvl.iter_done as f32 / lvl.iter_total.max(1) as f32;
                    self.stage = Stage::Demons4x(lvl);
                    Ok(0.32 + 0.12 * frac)
                } else {
                    let pat_ch = self.pat_ch.as_ref().unwrap();
                    let tpl_aff = self.tpl_ch_aff.as_ref().unwrap();
                    let in_fov = self.in_fov.as_ref().unwrap();
                    let (f2, d2) = downsample_4ch(pat_ch, TPL_DIMS, 2);
                    let (m2, _) = downsample_4ch(tpl_aff, TPL_DIMS, 2);
                    let fov2 = downsample_mask(in_fov, TPL_DIMS, 2);
                    let disp2 = upsample_disp(&lvl.disp, lvl.dims, d2);
                    let lvl2 = DemonsLevelState::new(
                        d2,
                        f2,
                        m2,
                        fov2,
                        disp2,
                        [1.1, 1.0, 0.85, 1.35],
                        self.cfg.sigma_fluid,
                        self.cfg.sigma_diff_coarse * 0.85,
                        1,
                        self.cfg.iters_2x,
                    );
                    self.stage = Stage::Demons2x(lvl2);
                    Ok(0.44)
                }
            }
            Stage::Demons2x(mut lvl) => {
                for _ in 0..2 {
                    if lvl.iter_done < lvl.iter_total {
                        lvl.run_one_iter(&self.cfg);
                    }
                }
                if lvl.iter_done < lvl.iter_total {
                    let frac = lvl.iter_done as f32 / lvl.iter_total.max(1) as f32;
                    self.stage = Stage::Demons2x(lvl);
                    Ok(0.44 + 0.18 * frac)
                } else {
                    let full_disp = upsample_disp(&lvl.disp, lvl.dims, TPL_DIMS);
                    if self.cfg.iters_1x == 0 {
                        self.stage = Stage::SnapAndUpsample(full_disp);
                        return Ok(0.86);
                    }
                    // Extract upper-vault fine crop matching demons_m1.py
                    let [nx, ny, nz] = TPL_DIMS;
                    let lo = [4usize, 10, nz.saturating_sub(56)];
                    let hi = [nx - 4, ny - 8, nz];
                    let cdims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
                    let crop_f = |src: &[f32]| -> Vec<f32> {
                        let mut out = vec![0.0f32; cdims[0] * cdims[1] * cdims[2]];
                        for x in 0..cdims[0] {
                            for y in 0..cdims[1] {
                                let dst = (x * cdims[1] + y) * cdims[2];
                                let s = ((lo[0] + x) * ny + (lo[1] + y)) * nz + lo[2];
                                out[dst..dst + cdims[2]].copy_from_slice(&src[s..s + cdims[2]]);
                            }
                        }
                        out
                    };
                    let crop_b = |src: &[bool]| -> Vec<bool> {
                        let mut out = vec![false; cdims[0] * cdims[1] * cdims[2]];
                        for x in 0..cdims[0] {
                            for y in 0..cdims[1] {
                                let dst = (x * cdims[1] + y) * cdims[2];
                                let s = ((lo[0] + x) * ny + (lo[1] + y)) * nz + lo[2];
                                out[dst..dst + cdims[2]].copy_from_slice(&src[s..s + cdims[2]]);
                            }
                        }
                        out
                    };
                    let pat_ch = self.pat_ch.as_ref().unwrap();
                    let tpl_aff = self.tpl_ch_aff.as_ref().unwrap();
                    let in_fov = self.in_fov.as_ref().unwrap();
                    let f1 = [crop_f(&pat_ch[0]), crop_f(&pat_ch[1]), crop_f(&pat_ch[2]), crop_f(&pat_ch[3])];
                    let m1 = [crop_f(&tpl_aff[0]), crop_f(&tpl_aff[1]), crop_f(&tpl_aff[2]), crop_f(&tpl_aff[3])];
                    let d1 = [crop_f(&full_disp[0]), crop_f(&full_disp[1]), crop_f(&full_disp[2])];
                    let fov1 = crop_b(in_fov);
                    let lvl1 = DemonsLevelState::new(
                        cdims,
                        f1,
                        m1,
                        fov1,
                        d1,
                        [0.5, 1.1, 0.45, 2.4],
                        self.cfg.sigma_fluid * 0.85,
                        self.cfg.sigma_diff_fine,
                        1,
                        self.cfg.iters_1x,
                    );
                    self.stage = Stage::Demons1x {
                        full_disp,
                        crop_lo: lo,
                        crop_hi: hi,
                        level: lvl1,
                    };
                    Ok(0.62)
                }
            }
            Stage::Demons1x {
                mut full_disp,
                crop_lo,
                crop_hi,
                mut level,
            } => {
                if level.iter_done < level.iter_total {
                    level.run_one_iter(&self.cfg);
                }
                if level.iter_done < level.iter_total {
                    let frac = level.iter_done as f32 / level.iter_total.max(1) as f32;
                    self.stage = Stage::Demons1x {
                        full_disp,
                        crop_lo,
                        crop_hi,
                        level,
                    };
                    Ok(0.62 + 0.24 * frac)
                } else {
                    let [_, ny, nz] = TPL_DIMS;
                    let cdims = [crop_hi[0] - crop_lo[0], crop_hi[1] - crop_lo[1], crop_hi[2] - crop_lo[2]];
                    for a in 0..3 {
                        for x in 0..cdims[0] {
                            for y in 0..cdims[1] {
                                let src = (x * cdims[1] + y) * cdims[2];
                                let dst = ((crop_lo[0] + x) * ny + (crop_lo[1] + y)) * nz + crop_lo[2];
                                full_disp[a][dst..dst + cdims[2]]
                                    .copy_from_slice(&level.disp[a][src..src + cdims[2]]);
                            }
                        }
                    }
                    self.stage = Stage::SnapAndUpsample(full_disp);
                    Ok(0.86)
                }
            }
            Stage::SnapAndUpsample(disp) => {
                let [nx, ny, nz] = TPL_DIMS;
                let n = nx * ny * nz;
                let aff_c = self.aff_coords.as_ref().unwrap();
                let mut tot = [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
                for x in 0..nx {
                    let xf = x as f32;
                    for y in 0..ny {
                        let yf = y as f32;
                        let row = (x * ny + y) * nz;
                        for z in 0..nz {
                            let i = row + z;
                            let dx = xf + disp[0][i];
                            let dy = yf + disp[1][i];
                            let dz = z as f32 + disp[2][i];
                            tot[0][i] = trilinear_nearest(&aff_c[0], TPL_DIMS, dx, dy, dz);
                            tot[1][i] = trilinear_nearest(&aff_c[1], TPL_DIMS, dx, dy, dz);
                            tot[2][i] = trilinear_nearest(&aff_c[2], TPL_DIMS, dx, dy, dz);
                        }
                    }
                }
                let mut warped = warp_4ch(&tpl.labels, TPL_DIMS, &tot);
                let pat_ch = self.pat_ch.as_ref().unwrap();
                if self.cfg.use_sulc_snap {
                    let (left_half, right_half) = warped.split_at_mut(2);
                    let (p_m1l, p_m1r) = left_half.split_at_mut(1);
                    apply_sulcal_snap(pat_ch, &mut p_m1l[0], &mut p_m1r[0], &right_half[0], &right_half[1]);
                }
                let bf = self.bf.as_ref().unwrap();
                let res = extract_native_mask(
                    vol,
                    bf,
                    pat_ch,
                    &warped[0],
                    &warped[1],
                    &warped[2],
                    &warped[3],
                    &self.cfg,
                    self.left_id,
                    self.right_id,
                    self.fortran_order,
                )?;
                self.result = Some(res);
                // Free large intermediate buffers immediately
                self.pat_ch = None;
                self.in_fov = None;
                self.aff_coords = None;
                self.tpl_ch_aff = None;
                self.stage = Stage::Done;
                Ok(1.0)
            }
            Stage::Done => Ok(1.0),
        }
    }
}

/// Convenience one-shot runner (for native CLI).
pub fn segment_m1_classical(
    vol: &impl VolumeGrid,
    tpl: &M1ClassicalTemplate,
    cfg: M1ClassicalConfig,
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
) -> Result<(Vec<u8>, M1ClassicalStats), String> {
    let mut sess = M1ClassicalSession::new(left_id, right_id, fortran_order, cfg);
    while sess.step(vol, tpl)? < 1.0 {}
    sess.take_result().ok_or_else(|| "Classical M1 produced no result".to_string())
}
