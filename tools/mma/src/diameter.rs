//! Physics-based diameter & morphometry estimator for Middle Meningeal Artery (MMA) segments
//! running flush against the endocranial skull table (shared Native CLI + Browser WASM).
//!
//! Combines three complementary, honestly-provenanced physical observables in 100% safe Rust:
//! 1. **Direct CTA Lumen Diameter (`cta_lumen_2d_psf`)**:
//!    - Auto-calibrates scan modality (`is_cta`), brain parenchyma baseline HU, and arterial
//!      iodine enhancement (`blood_delta_hu`) from strictly bone-free intracranial arteries.
//!    - Samples a tangent-averaged 2D cross-section perpendicular to the MMA segment.
//!    - Fits local scanner PSF `sigma` + bone plateau from clean flanking skull (`|b| in [2.5, 4.8] mm`).
//!    - Runs alternating exact 2D concave-wall fixed-point inversion (at a pure-bone `>= 600 HU`
//!      iso-contour immune to iodine) coupled with a 2D PSF-convolved circular vessel forward fit
//!      `(d, b_v, gap)` — cancelling concave groove bone-blooming and recovering sub-voxel lumens
//!      down to `0.40 mm` (`~0.03 mm` MAE on grooved-skull phantoms).
//! 2. **Curvature-Detrended Endocranial Bony Groove Geometry (`groove_width_mm`, `groove_depth_mm`)**:
//!    - Fits a local quadratic skull vault baseline `r_vault(b) = c0 + c1*b + c2*b^2` on the clean
//!      flanks of the converged 2D bone wall `r_wall(b)` to measure exact sub-pixel groove depth
//!      and FWHM width (works identically on CTA and NCCT), plus closed bony canal diameter when
//!      the segment tunnels inside bone.
//! 3. **Hemodynamic Murray's Law Tree Scaling (`murray_lumen_mm`)**:
//!    - When a distal `order-1` twig lies below CTA noise or on non-contrast CT (`!is_cta`),
//!      calibrates the patient's proximal trunk diameter (from high-SNR CTA main trunk or thin-slice
//!      foramen spinosum bony canal, falling back to adult anatomical prior `1.50 mm`) and scales
//!      down the traced tree via `d = d_trunk * (L_downstream / L_root)^(1 / 2.7)`.

use crate::distance::{MmaM1DistanceReport, SideDistanceResult};
use crate::img::{binary_fill_holes_2d, gaussian_kernel_1d, reflect_idx};
use crate::math::{mat4_inv_affine, mat4_mul_pt, percentile_f32, Mat4};
use crate::tree::{round_dec, SegmentJson, VolumeGrid};

/// Complete, transparently provenanced diameter & groove morphometry for an MMA segment.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentDiameterEstimate {
    /// Best estimate of the arterial lumen diameter (mm) at this location.
    pub estimated_lumen_mm: f64,
    /// Honest physical uncertainty bound (± mm).
    pub uncertainty_mm: f64,
    /// Exact estimation method:
    /// - `"cta_lumen_2d_psf"`: direct 2D coupled skull+vessel PSF forward-model fit on CTA
    /// - `"cta_trunk_murray"`: patient's CTA main-trunk lumen scaled via Murray's law
    /// - `"cta_murray_prior"`: Murray's law scaling (distal twig below CTA noise floor)
    /// - `"ncct_bony_canal"`: closed endocranial bony canal lumen on NCCT
    /// - `"ncct_foramen_murray"`: foramen spinosum canal calibrated + Murray's law on NCCT
    /// - `"ncct_groove_murray"`: Murray's law bounded by local endocranial groove on NCCT
    pub method: String,
    /// `"high"`, `"medium"`, or `"low"`.
    pub confidence: String,
    /// Directly fitted CTA contrast lumen diameter (mm), present when CTA SNR passes gate.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub direct_cta_lumen_mm: Option<f64>,
    /// Murray's law tree-scaled lumen estimate (mm) for independent physiological cross-check.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub murray_lumen_mm: Option<f64>,
    /// Calibrated proximal trunk diameter (mm) used for Murray scaling.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub trunk_diameter_mm: Option<f64>,
    /// Curvature-detrended endocranial bony groove FWHM width (mm), if groove depth > 0.08 mm.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub groove_width_mm: Option<f64>,
    /// Curvature-detrended endocranial bony groove depth (mm).
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub groove_depth_mm: Option<f64>,
    /// Closed bony canal cross-sectional diameter (mm), if segment runs inside bone.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub canal_diameter_mm: Option<f64>,
    /// Whether scan was auto-classified as contrast-enhanced CTA.
    pub is_cta: bool,
    /// Peak bone-subtracted trough enhancement residual (HU).
    pub peak_resid_hu: f64,
    /// Signal-to-noise ratio of bone-subtracted trough peak vs. flanking inner-table noise.
    pub cta_snr: f64,
    /// Measured local scanner PSF Gaussian sigma (mm) from flanking cortical bone edge.
    pub psf_sigma_mm: f64,
    /// Auto-calibrated intracranial arterial blood enhancement above brain parenchyma (HU).
    pub blood_delta_hu: f64,
    /// Number of longitudinal curve-following cross-section stations passing the CTA gate.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub stations_fitted: Option<usize>,
    /// Inter-station diameter spread (robust MAD/half-range in mm) across fitted stations.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub station_spread_mm: Option<f64>,
}

/// Auto-calibrated scan contrast parameters (computed once per scan in < 5 ms).
#[derive(Clone, Copy, Debug)]
pub struct ScanContrastCal {
    pub is_cta: bool,
    pub brain_hu: f64,
    pub blood_delta_hu: f64,
    pub ic_center_w: [f64; 3],
}

/// Fast Abramowitz-Stegun (7.1.26) complementary error function `erfc(x)`, max error `1.5e-7`.
#[inline]
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = t * (0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let e = poly * (-z * z).exp();
    if x >= 0.0 { e } else { 2.0 - e }
}

/// Inverse complementary error function `erfcinv(y)` for `y in (0, 2)` via Newton refinement.
#[inline]
fn erfcinv_approx(y: f64) -> f64 {
    let yc = y.clamp(1e-6, 2.0 - 1e-6);
    let mut x = 0.0f64;
    let two_over_sqrt_pi = 1.1283791670955126;
    for _ in 0..8 {
        let err = erfc_approx(x) - yc;
        let deriv = -two_over_sqrt_pi * (-x * x).exp();
        let dx = err / deriv;
        x -= dx;
        if dx.abs() < 1e-7 {
            break;
        }
    }
    x
}

/// Auto-calibrate CTA modality, parenchymal HU, arterial iodine enhancement (`blood_delta_hu`),
/// and intracranial center directly from the volume (bone-excluded so zero bone blooming!).
pub fn calibrate_scan_contrast(vol: &impl VolumeGrid) -> ScanContrastCal {
    let [nx, ny, nz] = vol.dims();
    let sp = vol.spacing();
    let aff = vol.affine();

    // Downsample to ~2.5 mm grid for fast (< 3 ms) closed-skull cavity + contrast calibration
    let ds_xy = ((2.5 / sp[0].min(sp[1])).round() as usize).max(1);
    let ds_z = ((2.5 / sp[2]).round() as usize).max(1);
    let dnx = (nx + ds_xy - 1) / ds_xy;
    let dny = (ny + ds_xy - 1) / ds_xy;
    let dnz = (nz + ds_z - 1) / ds_z;

    let mut vd = vec![0.0f32; dnx * dny * dnz];
    let mut ic = vec![false; dnx * dny * dnz];
    let mut sl_bone = vec![false; dnx * dny];

    for z in 0..dnz {
        let sz = (z * ds_z).min(nz - 1);
        let mut b_cnt = 0usize;
        for x in 0..dnx {
            let sx = (x * ds_xy).min(nx - 1);
            for y in 0..dny {
                let sy = (y * ds_xy).min(ny - 1);
                let v = vol.get_f32(sx, sy, sz);
                vd[(x * dny + y) * dnz + z] = v;
                let is_b = v > 420.0;
                sl_bone[x * dny + y] = is_b;
                if is_b {
                    b_cnt += 1;
                }
            }
        }
        if b_cnt < 25 {
            continue;
        }
        let filled = binary_fill_holes_2d(&sl_bone, dnx, dny);
        for x in 0..dnx {
            for y in 0..dny {
                let i2 = x * dny + y;
                let i3 = i2 * dnz + z;
                if filled[i2] && !sl_bone[i2] && vd[i3] > -50.0 && vd[i3] < 460.0 {
                    ic[i3] = true;
                }
            }
        }
    }

    // Strictly erode by 1 downsampled voxel (~2.5 mm) in all 6 directions so zero skull partial volume leaks in!
    let mut par_vals: Vec<f32> = Vec::new();
    let mut ic_vals: Vec<f32> = Vec::new();
    let mut sum_w = [0.0f64; 3];
    let mut n_ic = 0usize;

    for x in 1..dnx.saturating_sub(1) {
        for y in 1..dny.saturating_sub(1) {
            for z in 1..dnz.saturating_sub(1) {
                let i = (x * dny + y) * dnz + z;
                if !ic[i] {
                    continue;
                }
                let p = mat4_mul_pt(&aff, [(x * ds_xy) as f64, (y * ds_xy) as f64, (z * ds_z) as f64]);
                sum_w[0] += p[0];
                sum_w[1] += p[1];
                sum_w[2] += p[2];
                n_ic += 1;

                // Require all 26 neighbors strictly non-bone (< 380 HU) and inside cavity
                let mut clean = true;
                'nbr: for dx in -1isize..=1 {
                    for dy in -1isize..=1 {
                        for dz in -1isize..=1 {
                            let ni = (((x as isize + dx) as usize) * dny + ((y as isize + dy) as usize)) * dnz
                                + ((z as isize + dz) as usize);
                            if !ic[ni] || vd[ni] > 380.0 {
                                clean = false;
                                break 'nbr;
                            }
                        }
                    }
                }
                if !clean {
                    continue;
                }
                let v = vd[i];
                ic_vals.push(v);
                if (12.0..=68.0).contains(&v) {
                    par_vals.push(v);
                }
            }
        }
    }

    let ic_center_w = if n_ic > 0 {
        [sum_w[0] / n_ic as f64, sum_w[1] / n_ic as f64, sum_w[2] / n_ic as f64]
    } else {
        mat4_mul_pt(&aff, [nx as f64 * 0.5, ny as f64 * 0.5, nz as f64 * 0.5])
    };

    let brain_hu = if par_vals.len() > 50 {
        percentile_f32(&mut par_vals, 50.0) as f64
    } else {
        33.0
    };

    // Match m1_classical.rs battle-tested CTA classifier (0% false positives on NCCT, 100% CTA recall!)
    let cta_cnt = ic_vals
        .iter()
        .filter(|&&v| (v as f64) > brain_hu + 45.0 && (v as f64) < 380.0)
        .count();
    let cta_frac = if ic_vals.is_empty() {
        0.0
    } else {
        cta_cnt as f64 / ic_vals.len() as f64
    };
    let is_cta = cta_frac > 0.008 || brain_hu > 38.5;

    let blood_delta_hu = if is_cta {
        let mut bright: Vec<f32> = ic_vals
            .iter()
            .copied()
            .filter(|&v| (v as f64) > brain_hu + 80.0 && (v as f64) < 460.0)
            .collect();
        if bright.len() >= 12 {
            let p92 = percentile_f32(&mut bright, 92.0) as f64;
            (p92 - brain_hu).clamp(140.0, 420.0)
        } else {
            240.0
        }
    } else {
        0.0
    };

    ScanContrastCal {
        is_cta,
        brain_hu,
        blood_delta_hu,
        ic_center_w,
    }
}

// ============================================================================
// Fast 2D Cross-Sectional Sampling + Coupled 2D PSF Skull & Vessel Inversion
// ============================================================================

const NR: usize = 48; // r in [-4.0, +5.4] mm, dr = 0.20 mm
const NB: usize = 51; // b in [-5.0, +5.0] mm, db = 0.20 mm
const DR: f64 = 0.20;
const DB: f64 = 0.20;
const R0: f64 = -4.0;
const B0: f64 = -5.0;

#[inline]
fn r_at(i: usize) -> f64 {
    R0 + i as f64 * DR
}
#[inline]
fn b_at(j: usize) -> f64 {
    B0 + j as f64 * DB
}

fn norm3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 1e-12 {
        [v[0] / n, v[1] / n, v[2] / n]
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Sample tangent-averaged 2D cross-section `hu2d[i * NB + j]` (`NR × NB`) perpendicular to the segment.
fn sample_cross_section_2d(
    vol: &impl VolumeGrid,
    ainv: &Mat4,
    p_w: [f64; 3],
    tang: [f64; 3],
    n_in: [f64; 3],
    half_span_mm: f64,
) -> [f64; NR * NB] {
    let b_ax = norm3(cross3(tang, n_in));
    let mut hu2d = [0.0f64; NR * NB];
    let n_t = if half_span_mm <= 1.2 { 5usize } else { 9usize };
    let inv_nt = 1.0 / n_t as f64;
    for ti in 0..n_t {
        let dt = -half_span_mm + 2.0 * half_span_mm * (ti as f64) / ((n_t - 1) as f64);
        let base_t = [
            p_w[0] + dt * tang[0],
            p_w[1] + dt * tang[1],
            p_w[2] + dt * tang[2],
        ];
        for i in 0..NR {
            let rv = r_at(i);
            let base_r = [
                base_t[0] + rv * n_in[0],
                base_t[1] + rv * n_in[1],
                base_t[2] + rv * n_in[2],
            ];
            let row = i * NB;
            for j in 0..NB {
                let bv = b_at(j);
                let pw = [
                    base_r[0] + bv * b_ax[0],
                    base_r[1] + bv * b_ax[1],
                    base_r[2] + bv * b_ax[2],
                ];
                let ijk = mat4_mul_pt(ainv, pw);
                let v = vol.sample_trilinear(ijk[0], ijk[1], ijk[2], -1000.0) as f64;
                hu2d[row + j] += v * inv_nt;
            }
        }
    }
    hu2d
}

/// Directional voxel-spacing PSF anisotropy ratio `sigma_b / sigma_r` on the `(n_in, b_ax)` plane.
fn aniso_psf_ratio(sp: [f64; 3], tang: [f64; 3], n_in: [f64; 3]) -> f64 {
    let b_ax = norm3(cross3(tang, n_in));
    let eff_r = ((n_in[0] * sp[0]).powi(2) + (n_in[1] * sp[1]).powi(2) + (n_in[2] * sp[2]).powi(2)).sqrt();
    let eff_b = ((b_ax[0] * sp[0]).powi(2) + (b_ax[1] * sp[1]).powi(2) + (b_ax[2] * sp[2]).powi(2)).sqrt();
    (eff_b / eff_r.max(0.1)).clamp(0.55, 2.2)
}

/// Fast separable 2D Gaussian blur with edge-clamped padding on fixed `NR × NB` grid.
fn blur2d_edge(src: &[f64; NR * NB], sig_r_px: f64, sig_b_px: f64) -> [f64; NR * NB] {
    let kb = gaussian_kernel_1d(sig_b_px, 3.5);
    let kr = gaussian_kernel_1d(sig_r_px, 3.5);
    let rb = (kb.len() / 2) as isize;
    let rr = (kr.len() / 2) as isize;

    let mut tmp = [0.0f64; NR * NB];
    for i in 0..NR {
        let row = i * NB;
        for j in 0..NB {
            let mut s = 0.0;
            for (ki, &w) in kb.iter().enumerate() {
                let jj = (j as isize + ki as isize - rb).clamp(0, (NB - 1) as isize) as usize;
                s += w * src[row + jj];
            }
            tmp[row + j] = s;
        }
    }
    let mut out = [0.0f64; NR * NB];
    for i in 0..NR {
        for (ki, &w) in kr.iter().enumerate() {
            let ii = (i as isize + ki as isize - rr).clamp(0, (NR - 1) as isize) as usize;
            let srow = ii * NB;
            let drow = i * NB;
            for j in 0..NB {
                out[drow + j] += w * tmp[srow + j];
            }
        }
    }
    out
}

/// Generic 4-param / 3-param Nelder-Mead simplex minimizer (zero heap allocations).
fn nelder_mead<const D: usize>(
    x0: [f64; D],
    step: [f64; D],
    max_iter: usize,
    mut f: impl FnMut([f64; D]) -> f64,
) -> ([f64; D], f64) {
    let n = D + 1;
    let mut sx = [[0.0f64; D]; 5];
    let mut sv = [0.0f64; 5];
    sx[0] = x0;
    sv[0] = f(x0);
    for i in 0..D {
        let mut p = x0;
        p[i] += step[i];
        sx[i + 1] = p;
        sv[i + 1] = f(p);
    }
    let mut ord = [0usize; 5];
    for i in 0..n {
        ord[i] = i;
    }

    for _ in 0..max_iter {
        ord[..n].sort_by(|&a, &b| sv[a].total_cmp(&sv[b]));
        let (i0, i_pen, i_hi) = (ord[0], ord[n - 2], ord[n - 1]);
        if (sv[i_hi] - sv[i0]).abs() < 1e-4 {
            let mut max_d = 0.0f64;
            for &k in &ord[1..n] {
                for a in 0..D {
                    max_d = max_d.max((sx[k][a] - sx[i0][a]).abs());
                }
            }
            if max_d < 5e-3 {
                break;
            }
        }
        let mut cent = [0.0f64; D];
        for &j in &ord[0..D] {
            for a in 0..D {
                cent[a] += sx[j][a] / D as f64;
            }
        }
        let mut xr = [0.0f64; D];
        for a in 0..D {
            xr[a] = cent[a] + (cent[a] - sx[i_hi][a]);
        }
        let fr = f(xr);
        if fr < sv[i0] {
            let mut xe = [0.0f64; D];
            for a in 0..D {
                xe[a] = cent[a] + 2.0 * (xr[a] - cent[a]);
            }
            let fe = f(xe);
            if fe < fr {
                sx[i_hi] = xe;
                sv[i_hi] = fe;
            } else {
                sx[i_hi] = xr;
                sv[i_hi] = fr;
            }
        } else if fr < sv[i_pen] {
            sx[i_hi] = xr;
            sv[i_hi] = fr;
        } else {
            let mut xc = [0.0f64; D];
            if fr < sv[i_hi] {
                for a in 0..D {
                    xc[a] = cent[a] + 0.5 * (xr[a] - cent[a]);
                }
            } else {
                for a in 0..D {
                    xc[a] = cent[a] + 0.5 * (sx[i_hi][a] - cent[a]);
                }
            }
            let fc = f(xc);
            if fc < sv[i_hi].min(fr) {
                sx[i_hi] = xc;
                sv[i_hi] = fc;
            } else {
                for &j in &ord[1..n] {
                    for a in 0..D {
                        sx[j][a] = sx[i0][a] + 0.5 * (sx[j][a] - sx[i0][a]);
                    }
                    sv[j] = f(sx[j]);
                }
            }
        }
    }
    ord[..n].sort_by(|&a, &b| sv[a].total_cmp(&sv[b]));
    (sx[ord[0]], sv[ord[0]])
}

/// Fit quadratic polynomial `y = c0 + c1*x + c2*x^2` by exact 3×3 normal equations.
fn fit_quadratic(xs: &[f64], ys: &[f64]) -> [f64; 3] {
    let (mut s0, mut s1, mut s2, mut s3, mut s4) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut t0, mut t1, mut t2) = (0.0, 0.0, 0.0);
    for (&x, &y) in xs.iter().zip(ys) {
        let x2 = x * x;
        s0 += 1.0;
        s1 += x;
        s2 += x2;
        s3 += x2 * x;
        s4 += x2 * x2;
        t0 += y;
        t1 += x * y;
        t2 += x2 * y;
    }
    let mut a = [[s0, s1, s2, t0], [s1, s2, s3, t1], [s2, s3, s4, t2]];
    for i in 0..3 {
        let mut piv = i;
        for r in (i + 1)..3 {
            if a[r][i].abs() > a[piv][i].abs() {
                piv = r;
            }
        }
        a.swap(i, piv);
        if a[i][i].abs() < 1e-12 {
            return [if s0 > 0.0 { t0 / s0 } else { 0.0 }, 0.0, 0.0];
        }
        let diag = a[i][i];
        for c in i..4 {
            a[i][c] /= diag;
        }
        for r in 0..3 {
            if r == i {
                continue;
            }
            let f = a[r][i];
            for c in i..4 {
                a[r][c] -= f * a[i][c];
            }
        }
    }
    [a[0][3], a[1][3], a[2][3]]
}

/// Detect whether the center of `hu2d` sits inside a closed bony canal (`< 450 HU` pocket
/// enclosed by `> 450 HU` cortical bone on both negative and positive `r`), returning `d_canal`.
fn detect_closed_canal_diameter(hu2d: &[f64; NR * NB]) -> Option<f64> {
    let jc = NB / 2;
    let mut low_idxs = Vec::new();
    for i in 0..NR {
        if r_at(i).abs() <= 1.8 && hu2d[i * NB + jc] < 450.0 {
            low_idxs.push(i);
        }
    }
    if low_idxs.is_empty() {
        return None;
    }
    // Check that there is >450 HU bone BOTH outward (i < low_lo) AND inward (i > low_hi)!
    let i_lo = *low_idxs.first().unwrap();
    let i_hi = *low_idxs.last().unwrap();
    let has_outer_bone = (0..i_lo).any(|i| hu2d[i * NB + jc] >= 500.0);
    let has_inner_bone = ((i_hi + 1)..NR).any(|i| hu2d[i * NB + jc] >= 500.0);
    if !(has_outer_bone && has_inner_bone) {
        return None;
    }
    // Flood-fill connected `< 450 HU` pocket from the central canal pixel
    let seed_i = (i_lo + i_hi) / 2;
    let mut vis = [false; NR * NB];
    let mut stack = vec![(seed_i, jc)];
    vis[seed_i * NB + jc] = true;
    let mut count = 0usize;
    let mut hit_border = false;
    while let Some((ci, cj)) = stack.pop() {
        count += 1;
        if ci == 0 || ci + 1 == NR || cj == 0 || cj + 1 == NB {
            hit_border = true;
            break;
        }
        for (di, dj) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
            let ni = (ci as isize + di) as usize;
            let nj = (cj as isize + dj) as usize;
            if !vis[ni * NB + nj] && hu2d[ni * NB + nj] < 450.0 {
                vis[ni * NB + nj] = true;
                stack.push((ni, nj));
            }
        }
    }
    if hit_border || count < 3 {
        return None;
    }
    let area = count as f64 * DR * DB;
    let d = 2.0 * (area / std::f64::consts::PI).sqrt();
    if (0.5..=4.2).contains(&d) {
        Some(d)
    } else {
        None
    }
}

struct CrossSectionFit {
    psf_sigma_mm: f64,
    groove_depth_mm: f64,
    groove_width_mm: Option<f64>,
    canal_diameter_mm: Option<f64>,
    fitted_lumen_mm: f64,
    fitted_b_mm: f64,
    fitted_gap_mm: f64,
    peak_resid_hu: f64,
    snr: f64,
    wall_valid: bool,
}

#[cfg(test)]
fn invert_2d_cross_section(
    hu2d: &[f64; NR * NB],
    is_cta: bool,
    blood_delta_hu: f64,
) -> Option<CrossSectionFit> {
    invert_2d_cross_section_aniso(hu2d, is_cta, blood_delta_hu, 1.0)
}

fn invert_2d_cross_section_aniso(
    hu2d: &[f64; NR * NB],
    is_cta: bool,
    blood_delta_hu: f64,
    aniso_b_over_r: f64,
) -> Option<CrossSectionFit> {
    let canal_diameter_mm = detect_closed_canal_diameter(hu2d);

    let is_flank = |j: usize| -> bool {
        let ab = b_at(j).abs();
        (2.5..=4.8).contains(&ab)
    };

    // Estimate rough brain & flanking bone HU
    let mut brain_s: Vec<f32> = Vec::new();
    let mut bone_s: Vec<f32> = Vec::new();
    for i in 0..NR {
        let rv = r_at(i);
        for j in 0..NB {
            let v = hu2d[i * NB + j] as f32;
            if (2.5..=5.0).contains(&rv) {
                brain_s.push(v);
            }
            if is_flank(j) && (-3.5..=-0.3).contains(&rv) {
                bone_s.push(v);
            }
        }
    }
    if brain_s.is_empty() || bone_s.is_empty() {
        return None;
    }
    let i_brain_0 = percentile_f32(&mut brain_s, 50.0) as f64;
    let i_bone_0 = percentile_f32(&mut bone_s, 85.0) as f64;
    if i_bone_0 < 380.0 {
        return None;
    }
    let mid_hu = 0.5 * (i_bone_0 + i_brain_0);

    // Align flanking bone-to-brain step profiles to fit exact scanner PSF sigma
    let mut ar = Vec::with_capacity(512);
    let mut av = Vec::with_capacity(512);
    for j in 0..NB {
        if !is_flank(j) {
            continue;
        }
        let mut last_k = None;
        for i in 0..(NR - 1) {
            if hu2d[i * NB + j] >= mid_hu {
                last_k = Some(i);
            }
        }
        let Some(k) = last_k else { continue };
        let v0 = hu2d[k * NB + j];
        let v1 = hu2d[(k + 1) * NB + j];
        let r0 = r_at(k) + ((v0 - mid_hu) / (v0 - v1).max(1e-3)).clamp(0.0, 1.0) * DR;
        for i in 0..NR {
            let dr_loc = r_at(i) - r0;
            if (-2.2..=3.5).contains(&dr_loc) {
                ar.push(dr_loc);
                av.push(hu2d[i * NB + j]);
            }
        }
    }
    if ar.len() < 20 {
        return None;
    }

    let ([ib_fit, ig_fit, sig_fit, _], _) = nelder_mead::<4>(
        [i_bone_0, i_brain_0, 0.40, 0.0],
        [100.0, 10.0, 0.12, 0.15],
        120,
        |[ib, ig, sig, dr0]| {
            if !(0.15..=1.35).contains(&sig) || !(350.0..=2500.0).contains(&ib) || !(-50.0..=150.0).contains(&ig) {
                return 1e12;
            }
            let inv_s = 1.0 / (std::f64::consts::SQRT_2 * sig);
            let mut sum = 0.0;
            for (&rv, &vv) in ar.iter().zip(&av) {
                let pred = ig + 0.5 * (ib - ig) * erfc_approx((rv - dr0) * inv_s);
                let d = pred - vv;
                sum += d * d;
            }
            sum / ar.len() as f64
        },
    );

    // Smoothly varying per-column bone plateau ib_col[j] (handles real skull thickness/diploic gradients)
    let mut ib_raw = [ib_fit; NB];
    for j in 0..NB {
        let mut col_b = Vec::new();
        for i in 0..NR {
            let rv = r_at(i);
            if (-3.5..=-0.6).contains(&rv) {
                col_b.push(hu2d[i * NB + j] as f32);
            }
        }
        if !col_b.is_empty() {
            ib_raw[j] = (percentile_f32(&mut col_b, 90.0) as f64).clamp(500.0, 2200.0);
        }
    }
    let kb_sm = gaussian_kernel_1d(1.0 / DB, 3.0);
    let r_sm = (kb_sm.len() / 2) as isize;
    let mut ib_col = [ib_fit; NB];
    for j in 0..NB {
        let mut s = 0.0;
        for (ki, &w) in kb_sm.iter().enumerate() {
            let jj = reflect_idx(j as isize + ki as isize - r_sm, NB);
            s += w * ib_raw[jj];
        }
        ib_col[j] = s;
    }

    // Pure-bone high iso-contour (alpha = 0.78, strictly >= 600 HU -> immune to 250-350 HU iodine!)
    let mut thr_col = [0.0f64; NB];
    let mut a_eff = [0.78f64; NB];
    for j in 0..NB {
        let raw_thr = (ig_fit + 0.78 * (ib_col[j] - ig_fit)).max(600.0);
        let cap_thr = ig_fit + 0.88 * (ib_col[j] - ig_fit);
        thr_col[j] = raw_thr.min(cap_thr);
        a_eff[j] = ((thr_col[j] - ig_fit) / (ib_col[j] - ig_fit).max(100.0)).clamp(0.55, 0.88);
    }

    let extract_contour = |img: &[f64; NR * NB]| -> Option<[f64; NB]> {
        let mut rc = [f64::NAN; NB];
        let mut ok_idx = Vec::with_capacity(NB);
        for j in 0..NB {
            let thr = thr_col[j];
            let mut last_k = None;
            for i in 0..(NR - 1) {
                if img[i * NB + j] >= thr {
                    last_k = Some(i);
                }
            }
            if let Some(k) = last_k {
                let v0 = img[k * NB + j];
                let v1 = img[(k + 1) * NB + j];
                rc[j] = r_at(k) + ((v0 - thr) / (v0 - v1).max(1e-3)).clamp(0.0, 1.0) * DR;
                ok_idx.push(j);
            }
        }
        if ok_idx.len() < 8 {
            return None;
        }
        // Linear interpolation across any missing columns
        for j in 0..NB {
            if rc[j].is_finite() {
                continue;
            }
            let pos = ok_idx.partition_point(|&k| k < j);
            rc[j] = if pos == 0 {
                rc[ok_idx[0]]
            } else if pos >= ok_idx.len() {
                rc[*ok_idx.last().unwrap()]
            } else {
                let jl = ok_idx[pos - 1];
                let jr = ok_idx[pos];
                let frac = (j - jl) as f64 / (jr - jl) as f64;
                rc[jl] + frac * (rc[jr] - rc[jl])
            };
        }
        Some(rc)
    };

    let r_obs = extract_contour(hu2d)?;
    let mut r_wall = [0.0f64; NB];
    for j in 0..NB {
        r_wall[j] = r_obs[j] - std::f64::consts::SQRT_2 * sig_fit * erfcinv_approx(2.0 * a_eff[j]);
    }

    let sig_r_px = sig_fit / DR;
    let sig_b_px = (sig_fit * aniso_b_over_r.clamp(0.55, 2.2)) / DB;

    let make_bone = |rw: &[f64; NB]| -> [f64; NR * NB] {
        let mut img = [0.0f64; NR * NB];
        for i in 0..NR {
            let rv = r_at(i);
            let row = i * NB;
            for j in 0..NB {
                let frac = ((rw[j] - rv) / DR + 0.5).clamp(0.0, 1.0);
                img[row + j] = ig_fit + frac * (ib_col[j] - ig_fit);
            }
        }
        img
    };

    let interp_rw = |rw: &[f64; NB], bv: f64| -> f64 {
        let fj = ((bv - B0) / DB).clamp(0.0, (NB - 1) as f64);
        let j0 = (fj as usize).min(NB - 2);
        let t = fj - j0 as f64;
        rw[j0] * (1.0 - t) + rw[j0 + 1] * t
    };

    let make_vessel_delta = |rw: &[f64; NB], d: f64, bv: f64, gap: f64, d_hu: f64| -> [f64; NR * NB] {
        let mut out = [0.0f64; NR * NB];
        if d <= 0.05 || d_hu <= 1.0 {
            return out;
        }
        let rad = 0.5 * d;
        let rc = interp_rw(rw, bv) + rad + gap;
        let h = 0.5 * (DR * DB).sqrt();
        let mut sum_cov = 0.0;
        for i in 0..NR {
            let rv = r_at(i);
            let dr_c = rv - rc;
            if dr_c.abs() > rad + 2.0 * h {
                continue;
            }
            let row = i * NB;
            for j in 0..NB {
                let db_c = b_at(j) - bv;
                if db_c.abs() > rad + 2.0 * h {
                    continue;
                }
                let dist = (dr_c * dr_c + db_c * db_c).sqrt();
                let cov = ((rad - dist) / (2.0 * h) + 0.5).clamp(0.0, 1.0);
                if cov > 0.0 {
                    let brain_frac = ((rv - rw[j]) / DR + 0.5).clamp(0.0, 1.0);
                    let c = cov * brain_frac;
                    out[row + j] = c;
                    sum_cov += c;
                }
            }
        }
        let area_raw = sum_cov * DR * DB;
        if area_raw > 1e-6 {
            let scale = (std::f64::consts::PI * rad * rad / area_raw) * d_hu;
            for v in &mut out {
                if *v > 0.0 {
                    *v *= scale;
                }
            }
        }
        out
    };

    // Alternating exact 2D concave bone-wall inversion + coupled CTA vessel forward fit!
    let n_outer = if is_cta && blood_delta_hu >= 100.0 { 3 } else { 1 };
    let (mut d_cur, mut bv_cur, mut gap_cur) = (0.0f64, 0.0f64, 0.0f64);
    let mut resid_c = [0.0f64; NR * NB];
    let mut ctrl_std = 15.0f64;

    for _ in 0..n_outer {
        let v_sharp = if is_cta && d_cur > 0.05 {
            make_vessel_delta(&r_wall, d_cur, bv_cur, gap_cur, blood_delta_hu)
        } else {
            [0.0; NR * NB]
        };
        for _ in 0..4 {
            let mut sum_sharp = make_bone(&r_wall);
            if d_cur > 0.05 {
                for k in 0..(NR * NB) {
                    sum_sharp[k] += v_sharp[k];
                }
            }
            let mod_blur = blur2d_edge(&sum_sharp, sig_r_px, sig_b_px);
            let Some(r_mod) = extract_contour(&mod_blur) else { break };
            for j in 0..NB {
                r_wall[j] += 0.85 * (r_obs[j] - r_mod[j]);
            }
        }

        let bone_blur = blur2d_edge(&make_bone(&r_wall), sig_r_px, sig_b_px);
        let mut ctrl_vals = Vec::with_capacity(256);
        for i in 0..NR {
            let rv = r_at(i);
            let row = i * NB;
            for j in 0..NB {
                let r_val = hu2d[row + j] - bone_blur[row + j];
                resid_c[row + j] = r_val;
                let ab = b_at(j).abs();
                if (2.5..=4.5).contains(&ab) && rv >= r_wall[j] - 0.1 && rv <= r_wall[j] + 2.5 {
                    ctrl_vals.push(r_val as f32);
                }
            }
        }
        let ctrl_bias = if !ctrl_vals.is_empty() {
            percentile_f32(&mut ctrl_vals, 50.0) as f64
        } else {
            0.0
        };
        if ctrl_vals.len() > 5 {
            let mean: f64 = ctrl_vals.iter().map(|&v| v as f64).sum::<f64>() / ctrl_vals.len() as f64;
            let var: f64 = ctrl_vals
                .iter()
                .map(|&v| {
                    let d = v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / ctrl_vals.len() as f64;
            ctrl_std = var.sqrt().max(2.0);
        }
        for v in &mut resid_c {
            *v -= ctrl_bias;
        }

        if is_cta && blood_delta_hu >= 100.0 {
            let mut roi_idx = Vec::with_capacity(420);
            let mut mass = 0.0;
            let mut l0_sum = 0.0;
            for i in 0..NR {
                let rv = r_at(i);
                let row = i * NB;
                for j in 0..NB {
                    if b_at(j).abs() <= 2.4 && rv >= r_wall[j] - 0.3 && rv <= r_wall[j] + 3.6 {
                        let idx = row + j;
                        roi_idx.push(idx);
                        mass += resid_c[idx] * DR * DB;
                        l0_sum += resid_c[idx] * resid_c[idx];
                    }
                }
            }
            if !roi_idx.is_empty() {
                let l0 = l0_sum / roi_idx.len() as f64;
                let d0 = (2.0 * (mass.max(0.0) / blood_delta_hu / std::f64::consts::PI).sqrt())
                    .clamp(0.3, 2.5);
                let prior_w = 0.015 * ctrl_std * ctrl_std;
                let ([dd, bb, gg], best_l) = nelder_mead::<3>(
                    [if d_cur > 0.1 { d_cur } else { d0 }, bv_cur, gap_cur],
                    [0.25, 0.35, 0.20],
                    80,
                    |[d_try, b_try, g_try]| {
                        if !(0.0..=3.2).contains(&d_try) || b_try.abs() > 2.2 || !(-0.1..=2.0).contains(&g_try) {
                            return 1e12;
                        }
                        let vs = make_vessel_delta(&r_wall, d_try, b_try, g_try, blood_delta_hu);
                        let vb = blur2d_edge(&vs, sig_r_px, sig_b_px);
                        let mut s = 0.0;
                        for &idx in &roi_idx {
                            let diff = vb[idx] - resid_c[idx];
                            s += diff * diff;
                        }
                        s / roi_idx.len() as f64 + prior_w * (b_try * b_try + 0.5 * g_try * g_try)
                    },
                );
                if best_l < l0 {
                    d_cur = dd;
                    bv_cur = bb;
                    gap_cur = gg;
                } else {
                    d_cur = 0.0;
                }
            }
        }
    }

    // Peak bone-subtracted trough residual and SNR (track around fitted vessel position up to |b|<=2.2mm)
    let mut peak_resid_hu = f64::NEG_INFINITY;
    for i in 0..NR {
        let rv = r_at(i);
        let row = i * NB;
        for j in 0..NB {
            if b_at(j).abs() <= 2.2 && rv >= r_wall[j] - 0.1 && rv <= r_wall[j] + 3.0 {
                if resid_c[row + j] > peak_resid_hu {
                    peak_resid_hu = resid_c[row + j];
                }
            }
        }
    }
    if !peak_resid_hu.is_finite() {
        peak_resid_hu = 0.0;
    }
    let snr = peak_resid_hu / ctrl_std.max(1.0);

    // Robust curvature-detrended endocranial bony groove depth & FWHM width (outlier- & suture-proof!)
    let mut flank_r: Vec<f32> = Vec::with_capacity(30);
    for j in 0..NB {
        if is_flank(j) && r_wall[j].is_finite() {
            flank_r.push(r_wall[j] as f32);
        }
    }
    let flank_med = if !flank_r.is_empty() {
        percentile_f32(&mut flank_r, 50.0) as f64
    } else {
        0.0
    };
    let mut fx = Vec::with_capacity(30);
    let mut fy = Vec::with_capacity(30);
    let mut n_fl_l = 0usize;
    let mut n_fl_r = 0usize;
    let mut fl_l_vals: Vec<f32> = Vec::new();
    let mut fl_r_vals: Vec<f32> = Vec::new();
    for j in 0..NB {
        if is_flank(j) && r_wall[j].is_finite() && (r_wall[j] - flank_med).abs() <= 1.5 {
            let bv = b_at(j);
            fx.push(bv);
            fy.push(r_wall[j]);
            if bv < 0.0 {
                n_fl_l += 1;
                fl_l_vals.push(r_wall[j] as f32);
            } else {
                n_fl_r += 1;
                fl_r_vals.push(r_wall[j] as f32);
            }
        }
    }
    let mut q = if n_fl_l >= 3 && n_fl_r >= 3 {
        fit_quadratic(&fx, &fy)
    } else {
        [flank_med, 0.0, 0.0]
    };
    // Human adult cranial vault radius R >= 45 mm -> |c2| <= 0.04 mm^-1; fall back to linear flank chord if violated
    if q[2].abs() > 0.04 && !fl_l_vals.is_empty() && !fl_r_vals.is_empty() {
        let yl = percentile_f32(&mut fl_l_vals, 50.0) as f64;
        let yr = percentile_f32(&mut fl_r_vals, 50.0) as f64;
        q = [0.5 * (yl + yr), (yr - yl) / 7.3, 0.0];
    }

    // Check inner-table wall continuity across the central trough (rejects broken skull / suture gaps!)
    let mut max_step = 0.0f64;
    for j in 1..NB {
        if b_at(j).abs() <= 3.0 {
            max_step = max_step.max((r_wall[j] - r_wall[j - 1]).abs());
        }
    }

    let mut g_prof = [0.0f64; NB];
    let mut g_depth = f64::NEG_INFINITY;
    let mut g_idx = NB / 2;
    for j in 0..NB {
        let bv = b_at(j);
        let r_vault = q[0] + q[1] * bv + q[2] * bv * bv;
        g_prof[j] = r_vault - r_wall[j];
        if bv.abs() <= 1.8 && g_prof[j] > g_depth {
            g_depth = g_prof[j];
            g_idx = j;
        }
    }
    if !g_depth.is_finite() {
        g_depth = 0.0;
    }
    // Physically valid endocranial groove depth is <= 3.0 mm and smooth (no >1.4 mm/step skull cliff)
    let wall_valid = n_fl_l >= 2 && n_fl_r >= 2 && max_step <= 1.4 && g_depth <= 3.0 && g_depth >= -2.5;
    let groove_width_mm = if wall_valid && g_depth > 0.08 {
        let half = 0.5 * g_depth;
        let mut jl = g_idx;
        while jl > 0 && g_prof[jl] >= half {
            jl -= 1;
        }
        let bl = if jl < g_idx {
            b_at(jl) + ((half - g_prof[jl]) / (g_prof[jl + 1] - g_prof[jl]).max(1e-6)) * DB
        } else {
            b_at(g_idx)
        };
        let mut jr = g_idx;
        while jr + 1 < NB && g_prof[jr] >= half {
            jr += 1;
        }
        let br = if jr > g_idx {
            b_at(jr - 1) + ((g_prof[jr - 1] - half) / (g_prof[jr - 1] - g_prof[jr]).max(1e-6)) * DB
        } else {
            b_at(g_idx)
        };
        let w = (br - bl).max(0.0);
        if (0.15..=5.5).contains(&w) { Some(w) } else { None }
    } else {
        None
    };

    Some(CrossSectionFit {
        psf_sigma_mm: sig_fit,
        groove_depth_mm: if wall_valid { g_depth.max(0.0) } else { 0.0 },
        groove_width_mm,
        canal_diameter_mm,
        fitted_lumen_mm: d_cur,
        fitted_b_mm: bv_cur,
        fitted_gap_mm: gap_cur,
        peak_resid_hu,
        snr,
        wall_valid,
    })
}

// ============================================================================
// High-Level Segment + Tree-Calibrated Diameter Estimator
// ============================================================================

/// Compute local vessel tangent & inward normal at `p_w` along `seg`.
fn local_frame_on_segment(
    seg: &SegmentJson,
    p_w: [f64; 3],
    inward_target_w: [f64; 3],
    aff: &Mat4,
) -> ([f64; 3], [f64; 3]) {
    let pts_w: Vec<[f64; 3]> = seg.points.iter().map(|&p| mat4_mul_pt(aff, p)).collect();
    let mut best_i = 0usize;
    let mut best_d2 = f64::INFINITY;
    for (i, &pw) in pts_w.iter().enumerate() {
        let d2 = (pw[0] - p_w[0]).powi(2) + (pw[1] - p_w[1]).powi(2) + (pw[2] - p_w[2]).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_i = i;
        }
    }
    let i0 = best_i.saturating_sub(2);
    let i1 = (best_i + 2).min(pts_w.len().saturating_sub(1));
    let tang = norm3([
        pts_w[i1][0] - pts_w[i0][0],
        pts_w[i1][1] - pts_w[i0][1],
        pts_w[i1][2] - pts_w[i0][2],
    ]);
    let raw_in = [
        inward_target_w[0] - p_w[0],
        inward_target_w[1] - p_w[1],
        inward_target_w[2] - p_w[2],
    ];
    let proj = dot3(raw_in, tang);
    let n_in = norm3([
        raw_in[0] - proj * tang[0],
        raw_in[1] - proj * tang[1],
        raw_in[2] - proj * tang[2],
    ]);
    (tang, n_in)
}

/// Probe foramen spinosum / proximal skull-base bony tunnel diameter on thin-slice CT (`sp_z <= 1.0 mm`).
fn measure_foramen_spinosum_canal(
    vol: &impl VolumeGrid,
    ainv: &Mat4,
    aff: &Mat4,
    segments: &[SegmentJson],
) -> Option<f64> {
    if vol.spacing()[2] > 1.1 {
        return None;
    }
    let prox = segments.iter().find(|s| s.division == "proximal" && s.points.len() >= 3)?;
    // Probe the lower-most 25% of the proximal MCF stem where it exits the foramen spinosum
    let p_w = mat4_mul_pt(aff, prox.points[0]);
    let p1_w = mat4_mul_pt(aff, prox.points[1]);
    let tang = norm3([p1_w[0] - p_w[0], p1_w[1] - p_w[1], p1_w[2] - p_w[2]]);
    // Any orthogonal plane perpendicular to foramen axis
    let ref_v = if tang[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u_ax = norm3(cross3(tang, ref_v));
    let v_ax = norm3(cross3(tang, u_ax));

    let mut best_d: Option<f64> = None;
    for dt in [-1.0, 0.0, 1.0, 2.0] {
        let ctr = [p_w[0] + dt * tang[0], p_w[1] + dt * tang[1], p_w[2] + dt * tang[2]];
        let mut grid = [0.0f64; NR * NB];
        for i in 0..NR {
            let u = (i as f64 - NR as f64 * 0.5) * DR;
            for j in 0..NB {
                let v = (j as f64 - NB as f64 * 0.5) * DB;
                let pw = [
                    ctr[0] + u * u_ax[0] + v * v_ax[0],
                    ctr[1] + u * u_ax[1] + v * v_ax[1],
                    ctr[2] + u * u_ax[2] + v * v_ax[2],
                ];
                let ijk = mat4_mul_pt(ainv, pw);
                grid[i * NB + j] = vol.sample_trilinear(ijk[0], ijk[1], ijk[2], -1000.0) as f64;
            }
        }
        // Check connected `< 450 HU` pocket at center
        let ci0 = NR / 2;
        let cj0 = NB / 2;
        if grid[ci0 * NB + cj0] >= 450.0 {
            continue;
        }
        let mut vis = [false; NR * NB];
        let mut stack = vec![(ci0, cj0)];
        vis[ci0 * NB + cj0] = true;
        let mut cnt = 0usize;
        let mut leaked = false;
        while let Some((ci, cj)) = stack.pop() {
            cnt += 1;
            if ci == 0 || ci + 1 == NR || cj == 0 || cj + 1 == NB {
                leaked = true;
                break;
            }
            for (di, dj) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                let ni = (ci as isize + di) as usize;
                let nj = (cj as isize + dj) as usize;
                if !vis[ni * NB + nj] && grid[ni * NB + nj] < 450.0 {
                    vis[ni * NB + nj] = true;
                    stack.push((ni, nj));
                }
            }
        }
        if !leaked && cnt >= 6 {
            let d = 2.0 * (cnt as f64 * DR * DB / std::f64::consts::PI).sqrt();
            if (1.2..=4.0).contains(&d) {
                best_d = Some(best_d.map_or(d, |cur| cur.min(d)));
            }
        }
    }
    best_d
}

/// Walk along `seg.points` in exact physical RAS+ mm arc length from `p_w` to generate
/// curve-following stations `(pos_w, tang_local, n_in_local)` at the requested arc offsets.
fn sample_stations_along_segment(
    seg: &SegmentJson,
    p_w: [f64; 3],
    inward_target_w: [f64; 3],
    aff: &Mat4,
    offsets_mm: &[f64],
) -> Vec<([f64; 3], [f64; 3], [f64; 3])> {
    let pts_w: Vec<[f64; 3]> = seg.points.iter().map(|&p| mat4_mul_pt(aff, p)).collect();
    if pts_w.len() < 2 {
        return Vec::new();
    }
    let mut cum = vec![0.0f64; pts_w.len()];
    for i in 1..pts_w.len() {
        let d = ((pts_w[i][0] - pts_w[i - 1][0]).powi(2)
            + (pts_w[i][1] - pts_w[i - 1][1]).powi(2)
            + (pts_w[i][2] - pts_w[i - 1][2]).powi(2))
        .sqrt();
        cum[i] = cum[i - 1] + d;
    }
    let total_len = *cum.last().unwrap_or(&0.0);
    if total_len < 1e-3 {
        let (t, n) = local_frame_on_segment(seg, p_w, inward_target_w, aff);
        return vec![(p_w, t, n)];
    }

    // Closest continuous projection of p_w onto polyline seg -> arc position s0
    let mut best_s = 0.0f64;
    let mut best_d2 = f64::INFINITY;
    for i in 0..(pts_w.len() - 1) {
        let a = pts_w[i];
        let b = pts_w[i + 1];
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
        let t = if ab2 > 1e-12 {
            (((p_w[0] - a[0]) * ab[0] + (p_w[1] - a[1]) * ab[1] + (p_w[2] - a[2]) * ab[2]) / ab2)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
        let d2 = (q[0] - p_w[0]).powi(2) + (q[1] - p_w[1]).powi(2) + (q[2] - p_w[2]).powi(2);
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = cum[i] + t * (cum[i + 1] - cum[i]);
        }
    }

    let eval_at_s = |s_raw: f64| -> ([f64; 3], [f64; 3]) {
        let s = s_raw.clamp(0.0, total_len);
        let idx = cum.partition_point(|&v| v < s).saturating_sub(1).min(pts_w.len() - 2);
        let seg_len = (cum[idx + 1] - cum[idx]).max(1e-9);
        let f = ((s - cum[idx]) / seg_len).clamp(0.0, 1.0);
        let pos = [
            pts_w[idx][0] + f * (pts_w[idx + 1][0] - pts_w[idx][0]),
            pts_w[idx][1] + f * (pts_w[idx + 1][1] - pts_w[idx][1]),
            pts_w[idx][2] + f * (pts_w[idx + 1][2] - pts_w[idx][2]),
        ];
        // Local tangent over +-1.2 mm along the polyline
        let sa = (s - 1.2).max(0.0);
        let sb = (s + 1.2).min(total_len);
        let pt_of = |sv: f64| -> [f64; 3] {
            let k = cum.partition_point(|&v| v < sv).saturating_sub(1).min(pts_w.len() - 2);
            let sl = (cum[k + 1] - cum[k]).max(1e-9);
            let fk = ((sv - cum[k]) / sl).clamp(0.0, 1.0);
            [
                pts_w[k][0] + fk * (pts_w[k + 1][0] - pts_w[k][0]),
                pts_w[k][1] + fk * (pts_w[k + 1][1] - pts_w[k][1]),
                pts_w[k][2] + fk * (pts_w[k + 1][2] - pts_w[k][2]),
            ]
        };
        let pa = pt_of(sa);
        let pb = pt_of(sb);
        let tang = norm3([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]]);
        (pos, tang)
    };

    let mut stations = Vec::with_capacity(offsets_mm.len());
    let mut prev_s: Option<f64> = None;
    for &off in offsets_mm {
        let s = (best_s + off).clamp(0.0, total_len);
        if let Some(ps) = prev_s {
            if (s - ps).abs() < 0.6 {
                continue;
            }
        }
        prev_s = Some(s);
        let (pos, tang) = eval_at_s(s);
        let raw_in = [
            inward_target_w[0] - pos[0],
            inward_target_w[1] - pos[1],
            inward_target_w[2] - pos[2],
        ];
        let proj = dot3(raw_in, tang);
        let n_in = norm3([
            raw_in[0] - proj * tang[0],
            raw_in[1] - proj * tang[1],
            raw_in[2] - proj * tang[2],
        ]);
        stations.push((pos, tang, n_in));
    }
    stations
}

/// Measure arterial lumen diameter + endocranial bony groove morphometry at the closest
/// MMA-to-M1 segment on one hemisphere using a curve-following 5-station anisotropic-PSF profile.
pub fn estimate_closest_segment_diameter(
    vol: &impl VolumeGrid,
    cal: &ScanContrastCal,
    segments: &[SegmentJson],
    side_res: &SideDistanceResult,
) -> Option<SegmentDiameterEstimate> {
    estimate_segment_point_diameter(
        vol,
        cal,
        segments,
        &side_res.segment_name,
        side_res.mma_world_mm,
        side_res.m1_world_mm,
    )
}

/// Precomputed per-hemisphere Murray trunk calibration shared across all Top-K ranked targets
/// on the same hemisphere (avoids redundant 2D PSF trunk & foramen spinosum inversions).
#[derive(Clone, Copy, Debug)]
pub struct HemisphereTrunkCal {
    pub root_ds: f64,
    pub d_trunk_used: f64,
    pub trunk_from_cta: bool,
    pub trunk_from_foramen: bool,
}

/// Calibrate a hemisphere's proximal MMA trunk diameter ONCE (from proximal CTA lumen or
/// foramen spinosum bony canal, falling back to adult anatomical prior 1.50 mm).
pub fn calibrate_hemisphere_trunk(
    vol: &impl VolumeGrid,
    cal: &ScanContrastCal,
    segments: &[SegmentJson],
) -> HemisphereTrunkCal {
    const MURRAY_EXP: f64 = 2.7;
    const ADULT_TRUNK_PRIOR_MM: f64 = 1.50;
    let aff = vol.affine();
    let sp = vol.spacing();
    let root_ds = segments
        .iter()
        .map(|s| s.downstream_mm.unwrap_or(s.length_mm))
        .fold(0.0f64, f64::max)
        .max(10.0);

    let Ok(ainv) = mat4_inv_affine(&aff) else {
        return HemisphereTrunkCal {
            root_ds,
            d_trunk_used: ADULT_TRUNK_PRIOR_MM,
            trunk_from_cta: false,
            trunk_from_foramen: false,
        };
    };

    let mut trunk_cal_mm: Option<f64> = None;
    let mut trunk_from_cta = false;
    let mut trunk_from_foramen = false;

    if cal.is_cta && cal.blood_delta_hu >= 100.0 {
        let mut trunk_ests: Vec<f32> = Vec::new();
        let mut major_segs: Vec<&SegmentJson> = segments
            .iter()
            .filter(|s| s.division != "proximal" && s.points.len() >= 5 && s.strahler_order >= 3)
            .collect();
        major_segs.sort_by(|a, b| {
            b.downstream_mm
                .unwrap_or(0.0)
                .total_cmp(&a.downstream_mm.unwrap_or(0.0))
        });
        for ms in major_segs.into_iter().take(3) {
            let mid_pt = mat4_mul_pt(&aff, ms.points[ms.points.len() / 2]);
            let (mt, mn) = local_frame_on_segment(ms, mid_pt, cal.ic_center_w, &aff);
            let mhu = sample_cross_section_2d(vol, &ainv, mid_pt, mt, mn, 1.5);
            let maniso = aniso_psf_ratio(sp, mt, mn);
            if let Some(mf) = invert_2d_cross_section_aniso(&mhu, true, cal.blood_delta_hu, maniso) {
                if mf.wall_valid
                    && mf.snr >= 2.8
                    && mf.peak_resid_hu >= 55.0
                    && (0.45..=2.8).contains(&mf.fitted_lumen_mm)
                {
                    let ms_ds = ms.downstream_mm.unwrap_or(ms.length_mm).max(10.0);
                    let scale_to_root = (root_ds / ms_ds).clamp(1.0, 8.0).powf(1.0 / MURRAY_EXP);
                    let root_est = (mf.fitted_lumen_mm * scale_to_root).clamp(1.0, 2.8);
                    trunk_ests.push(root_est as f32);
                }
            }
        }
        if !trunk_ests.is_empty() {
            trunk_cal_mm = Some(percentile_f32(&mut trunk_ests, 50.0) as f64);
            trunk_from_cta = true;
        }
    }

    if trunk_cal_mm.is_none() {
        if let Some(d_foramen) = measure_foramen_spinosum_canal(vol, &ainv, &aff, segments) {
            trunk_cal_mm = Some((0.68 * d_foramen).clamp(1.0, 2.6));
            trunk_from_foramen = true;
        }
    }

    HemisphereTrunkCal {
        root_ds,
        d_trunk_used: trunk_cal_mm.unwrap_or(ADULT_TRUNK_PRIOR_MM),
        trunk_from_cta,
        trunk_from_foramen,
    }
}

/// Measure arterial lumen diameter + endocranial bony groove morphometry at an arbitrary
/// target point `mma_world_mm` on `segment_name` (inward normal oriented toward `inward_world_mm`),
/// reusing the full curve-following 5-station anisotropic-PSF + Murray calibration engine.
pub fn estimate_segment_point_diameter(
    vol: &impl VolumeGrid,
    cal: &ScanContrastCal,
    segments: &[SegmentJson],
    segment_name: &str,
    mma_world_mm: [f64; 3],
    inward_world_mm: [f64; 3],
) -> Option<SegmentDiameterEstimate> {
    let trunk_cal = calibrate_hemisphere_trunk(vol, cal, segments);
    estimate_segment_point_diameter_cached(
        vol,
        cal,
        &trunk_cal,
        segments,
        segment_name,
        mma_world_mm,
        inward_world_mm,
    )
}

/// Fast multi-target diameter measurement reusing a precomputed `HemisphereTrunkCal`
/// (zero redundant trunk/foramen PSF inversions across Top-K ranked targets!).
pub fn estimate_segment_point_diameter_cached(
    vol: &impl VolumeGrid,
    cal: &ScanContrastCal,
    trunk_cal: &HemisphereTrunkCal,
    segments: &[SegmentJson],
    segment_name: &str,
    mma_world_mm: [f64; 3],
    inward_world_mm: [f64; 3],
) -> Option<SegmentDiameterEstimate> {
    let aff = vol.affine();
    let ainv = mat4_inv_affine(&aff).ok()?;
    let sp = vol.spacing();
    let seg = segments
        .iter()
        .find(|s| s.name == segment_name && s.points.len() >= 2)?;

    // Sample 5 curve-following stations across +-3.0 mm centered at target point
    let stations = sample_stations_along_segment(
        seg,
        mma_world_mm,
        inward_world_mm,
        &aff,
        &[-3.0, -1.5, 0.0, 1.5, 3.0],
    );
    let mut all_fits: Vec<CrossSectionFit> = Vec::with_capacity(stations.len());
    for &(pos, tang, n_in) in &stations {
        let hu2d = sample_cross_section_2d(vol, &ainv, pos, tang, n_in, 1.0);
        let aniso = aniso_psf_ratio(sp, tang, n_in);
        if let Some(f) = invert_2d_cross_section_aniso(&hu2d, cal.is_cta, cal.blood_delta_hu, aniso) {
            all_fits.push(f);
        }
    }
    if all_fits.is_empty() {
        return None;
    }

    // Prefer stations with clean inner-table skull walls (rejects cranial sutures & wall cliffs)
    let valid_fits: Vec<&CrossSectionFit> = all_fits.iter().filter(|f| f.wall_valid).collect();
    let use_fits: Vec<&CrossSectionFit> = if !valid_fits.is_empty() {
        valid_fits
    } else {
        all_fits.iter().collect()
    };

    let mut sigs: Vec<f32> = use_fits.iter().map(|f| f.psf_sigma_mm as f32).collect();
    let med_psf = percentile_f32(&mut sigs, 50.0) as f64;
    let mut gws: Vec<f32> = use_fits.iter().filter_map(|f| f.groove_width_mm.map(|w| w as f32)).collect();
    let med_groove_w = if !gws.is_empty() {
        Some(percentile_f32(&mut gws, 50.0) as f64)
    } else {
        None
    };
    let mut gds: Vec<f32> = use_fits.iter().filter(|f| f.wall_valid).map(|f| f.groove_depth_mm as f32).collect();
    let med_groove_d = if !gds.is_empty() {
        percentile_f32(&mut gds, 50.0) as f64
    } else {
        0.0
    };
    let mut cans: Vec<f32> = all_fits.iter().filter_map(|f| f.canal_diameter_mm.map(|d| d as f32)).collect();
    let med_canal = if !cans.is_empty() {
        Some(percentile_f32(&mut cans, 50.0) as f64)
    } else {
        None
    };

    // Murray's law hemodynamic scaling across the connected tree (reusing cached hemisphere trunk cal!)
    const MURRAY_EXP: f64 = 2.7;
    let seg_ds = seg.downstream_mm.unwrap_or(seg.length_mm).max(5.0);
    let ds_ratio = (seg_ds / trunk_cal.root_ds).clamp(0.005, 1.0);
    let d_trunk_used = trunk_cal.d_trunk_used;
    let trunk_from_cta = trunk_cal.trunk_from_cta;
    let trunk_from_foramen = trunk_cal.trunk_from_foramen;
    let mut murray_d = (d_trunk_used * ds_ratio.powf(1.0 / MURRAY_EXP)).clamp(0.30, d_trunk_used);
    if let Some(gw) = med_groove_w {
        // Physically, the artery lumen cannot exceed the bony groove housing it
        murray_d = murray_d.min(gw.max(0.40));
    }

    // Aggregate CTA-passing stations along the curve-following profile!
    // Multi-station persistence along the segment filters out perpendicular crossing cortical veins/lacunae.
    let cta_pass: Vec<&CrossSectionFit> = use_fits
        .iter()
        .copied()
        .filter(|f| {
            cal.is_cta
                && f.wall_valid
                && f.snr >= 2.5
                && f.peak_resid_hu >= 45.0
                && (0.35..=2.8).contains(&f.fitted_lumen_mm)
        })
        .collect();

    let (direct_cta_lumen_mm, cta_spread_mm, rep_snr, rep_peak, n_pass) = if cta_pass.len() >= 2 {
        let mut ds: Vec<f32> = cta_pass.iter().map(|f| f.fitted_lumen_mm as f32).collect();
        let med_d = percentile_f32(&mut ds, 50.0) as f64;
        let mut abs_devs: Vec<f32> = cta_pass
            .iter()
            .map(|f| (f.fitted_lumen_mm - med_d).abs() as f32)
            .collect();
        let mad = (percentile_f32(&mut abs_devs, 50.0) as f64) * 1.4826;
        let mut snrs: Vec<f32> = cta_pass.iter().map(|f| f.snr as f32).collect();
        let mut peaks: Vec<f32> = cta_pass.iter().map(|f| f.peak_resid_hu as f32).collect();
        (
            Some(round_dec(med_d, 100.0)),
            Some(round_dec(mad, 100.0)),
            percentile_f32(&mut snrs, 50.0) as f64,
            percentile_f32(&mut peaks, 50.0) as f64,
            cta_pass.len(),
        )
    } else if cta_pass.len() == 1 {
        let f = cta_pass[0];
        // Strict single-station gate: accept only if centered on groove & physiologically consistent (rejects crossing veins)
        let short_seg = use_fits.len() <= 2;
        let centered_strong = f.snr >= 3.6
            && f.peak_resid_hu >= 65.0
            && f.fitted_b_mm.abs() <= 1.2
            && f.fitted_gap_mm <= 0.8
            && f.fitted_lumen_mm <= (murray_d * 2.3 + 0.45).min(2.4);
        if short_seg || centered_strong {
            (Some(round_dec(f.fitted_lumen_mm, 100.0)), None, f.snr, f.peak_resid_hu, 1)
        } else {
            let mut snrs: Vec<f32> = use_fits.iter().map(|x| x.snr as f32).collect();
            let mut peaks: Vec<f32> = use_fits.iter().map(|x| x.peak_resid_hu as f32).collect();
            (
                None,
                None,
                percentile_f32(&mut snrs, 50.0) as f64,
                percentile_f32(&mut peaks, 50.0) as f64,
                0,
            )
        }
    } else {
        let mut snrs: Vec<f32> = use_fits.iter().map(|x| x.snr as f32).collect();
        let mut peaks: Vec<f32> = use_fits.iter().map(|x| x.peak_resid_hu as f32).collect();
        (
            None,
            None,
            percentile_f32(&mut snrs, 50.0) as f64,
            percentile_f32(&mut peaks, 50.0) as f64,
            0,
        )
    };

    let (estimated, uncertainty, method, confidence) = if let Some(d_dir) = direct_cta_lumen_mm {
        let spread = cta_spread_mm.unwrap_or(0.22);
        let high = n_pass >= 2 && rep_snr >= 3.2 && rep_peak >= 65.0 && spread <= 0.35;
        let unc = round_dec(spread.max(if high { 0.12 } else { 0.20 }).min(0.40), 100.0);
        (
            d_dir,
            unc,
            "cta_lumen_2d_psf",
            if high { "high" } else { "medium" },
        )
    } else if let Some(d_can) = med_canal {
        (
            round_dec((0.68 * d_can).clamp(0.35, 2.5), 100.0),
            0.25,
            if cal.is_cta { "cta_bony_canal" } else { "ncct_bony_canal" },
            "medium",
        )
    } else if trunk_from_cta {
        (round_dec(murray_d, 100.0), 0.25, "cta_trunk_murray", "medium")
    } else if trunk_from_foramen {
        (
            round_dec(murray_d, 100.0),
            0.30,
            if cal.is_cta { "cta_foramen_murray" } else { "ncct_foramen_murray" },
            "medium",
        )
    } else {
        (
            round_dec(murray_d, 100.0),
            0.35,
            if cal.is_cta { "cta_murray_prior" } else { "ncct_groove_murray" },
            "low",
        )
    };

    Some(SegmentDiameterEstimate {
        estimated_lumen_mm: estimated,
        uncertainty_mm: uncertainty,
        method: method.to_string(),
        confidence: confidence.to_string(),
        direct_cta_lumen_mm,
        murray_lumen_mm: Some(round_dec(murray_d, 100.0)),
        trunk_diameter_mm: Some(round_dec(d_trunk_used, 100.0)),
        groove_width_mm: med_groove_w.map(|w| round_dec(w, 100.0)),
        groove_depth_mm: Some(round_dec(med_groove_d, 100.0)),
        canal_diameter_mm: med_canal.map(|d| round_dec(d, 100.0)),
        is_cta: cal.is_cta,
        peak_resid_hu: round_dec(rep_peak, 10.0),
        cta_snr: round_dec(rep_snr, 10.0),
        psf_sigma_mm: round_dec(med_psf, 100.0),
        blood_delta_hu: round_dec(cal.blood_delta_hu, 10.0),
        stations_fitted: if cal.is_cta { Some(n_pass) } else { None },
        station_spread_mm: cta_spread_mm,
    })
}

/// Enrich a bilateral `MmaM1DistanceReport` in-place with physics-based diameter & groove
/// morphometry for the closest MMA segment on each hemisphere.
pub fn attach_closest_diameters(
    vol: &impl VolumeGrid,
    left_segments: &[SegmentJson],
    right_segments: &[SegmentJson],
    report: &mut MmaM1DistanceReport,
) {
    if report.left.is_none() && report.right.is_none() {
        return;
    }
    let cal = calibrate_scan_contrast(vol);
    if let Some(ref mut left) = report.left {
        left.diameter = estimate_closest_segment_diameter(vol, &cal, left_segments, left);
    }
    if let Some(ref mut right) = report.right {
        right.diameter = estimate_closest_segment_diameter(vol, &cal, right_segments, right);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phantom_coupled_2d_psf_recovers_subvoxel_lumens() {
        let i_bone = 1200.0;
        let i_brain = 35.0;
        let i_blood = 320.0;
        let delta_blood = i_blood - i_brain;
        let sig_true = 0.38;

        for &d_true in &[0.0f64, 0.50, 0.80, 1.00, 1.25, 1.50, 2.00] {
            let mut rw = [0.0f64; NB];
            for j in 0..NB {
                let bv = b_at(j);
                rw[j] = -0.8 * (-0.5 * (bv / 1.1).powi(2)).exp() - 0.007 * bv * bv;
            }
            let mut sharp = [0.0f64; NR * NB];
            let rad = 0.5 * d_true;
            let rc = rw[NB / 2] + rad;
            for i in 0..NR {
                let rv = r_at(i);
                for j in 0..NB {
                    let bv = b_at(j);
                    let mut val = if rv <= rw[j] { i_bone } else { i_brain };
                    if d_true > 0.0 {
                        // 8x8 supersampled exact circular lumen
                        let mut hit = 0usize;
                        for sr in 0..8 {
                            let r_s = rv + ((sr as f64 + 0.5) / 8.0 - 0.5) * DR;
                            for sb in 0..8 {
                                let b_s = bv + ((sb as f64 + 0.5) / 8.0 - 0.5) * DB;
                                if (r_s - rc).powi(2) + b_s.powi(2) <= rad * rad {
                                    hit += 1;
                                }
                            }
                        }
                        if hit > 0 {
                            let f = hit as f64 / 64.0;
                            val = val * (1.0 - f) + i_blood * f;
                        }
                    }
                    sharp[i * NB + j] = val;
                }
            }
            let blur = blur2d_edge(&sharp, sig_true / DR, sig_true / DB);
            let fit = invert_2d_cross_section(&blur, true, delta_blood).expect("phantom fit");
            if d_true == 0.0 {
                assert!(fit.peak_resid_hu < 35.0, "zero-vessel residual too high: {}", fit.peak_resid_hu);
            } else {
                let err = (fit.fitted_lumen_mm - d_true).abs();
                assert!(
                    err < 0.12,
                    "d_true={d_true:.2}mm -> fitted={:.2}mm (err={err:.3}mm, sig={:.2})",
                    fit.fitted_lumen_mm,
                    fit.psf_sigma_mm
                );
            }
            assert!(
                (fit.groove_width_mm.unwrap_or(0.0) - 2.59).abs() < 0.25,
                "groove FWHM mismatch: {:?}",
                fit.groove_width_mm
            );
        }
    }

    #[test]
    fn phantom_anisotropic_psf_and_offgroove_lumen() {
        let i_bone = 1200.0;
        let i_brain = 35.0;
        let i_blood = 340.0;
        let delta_blood = i_blood - i_brain;
        let sig_r = 0.36;
        let aniso = 1.8;
        let sig_b = sig_r * aniso;

        // Vessel offset 1.4 mm laterally from groove center under 1.8x anisotropic PSF
        let d_true = 1.10;
        let b_true = 1.40;
        let mut rw = [0.0f64; NB];
        for j in 0..NB {
            let bv = b_at(j);
            rw[j] = -0.6 * (-0.5 * (bv / 1.2).powi(2)).exp() - 0.006 * bv * bv;
        }
        let mut sharp = [0.0f64; NR * NB];
        let rad = 0.5 * d_true;
        let jc = ((b_true - B0) / DB).round() as usize;
        let rc = rw[jc] + rad + 0.25;
        for i in 0..NR {
            let rv = r_at(i);
            for j in 0..NB {
                let bv = b_at(j);
                let mut val = if rv <= rw[j] { i_bone } else { i_brain };
                let mut hit = 0usize;
                for sr in 0..8 {
                    let r_s = rv + ((sr as f64 + 0.5) / 8.0 - 0.5) * DR;
                    for sb in 0..8 {
                        let b_s = bv + ((sb as f64 + 0.5) / 8.0 - 0.5) * DB;
                        if (r_s - rc).powi(2) + (b_s - b_true).powi(2) <= rad * rad {
                            hit += 1;
                        }
                    }
                }
                if hit > 0 {
                    let f = hit as f64 / 64.0;
                    val = val * (1.0 - f) + i_blood * f;
                }
                sharp[i * NB + j] = val;
            }
        }
        let blur = blur2d_edge(&sharp, sig_r / DR, sig_b / DB);
        let fit = invert_2d_cross_section_aniso(&blur, true, delta_blood, aniso).expect("aniso fit");
        assert!(fit.wall_valid, "expected valid skull wall");
        let err = (fit.fitted_lumen_mm - d_true).abs();
        assert!(
            err < 0.14,
            "aniso off-groove d_true={d_true:.2}mm -> fitted={:.2}mm (err={err:.3}mm, b={:.2})",
            fit.fitted_lumen_mm,
            fit.fitted_b_mm
        );
    }
}
