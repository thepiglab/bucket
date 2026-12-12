//! Core Rooted Anisotropic Geodesic Arterial Tree algorithm (Stages 1-4 + 3D MCF trunk),
//! generic over `VolumeGrid` so both native CLI (C-order f32) and browser WASM (zero-copy
//! Fortran-order i16) run the exact same code.

use crate::img::{
    binary_closing_3d, binary_dilation_2d, binary_erosion_2d, binary_fill_holes_2d,
    binary_opening_2d, compute_hessian_tangent, disk_offsets, edt_2d, edt_3d_aniso,
    gaussian_filter_1d_nearest, gaussian_filter_2d, gaussian_filter_3d, grey_closing_2d,
    grey_opening_2d, label_2d, label_3d, map_range, maximum_filter_2d, trilinear_sample_c,
    uniform_filter_2d,
};
use crate::math::{
    cross3, interp1d_clamped, mat4_inv_affine, mat4_mul_pt, median_f32, norm3, normalize3,
    percentile_f32, sub3, Mat4, Vec3,
};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

pub const N_GRID: usize = 440;
pub const MAX_ANG_DEG: f64 = 96.0;

/// Abstract read-only canonical RAS+ CT volume.
pub trait VolumeGrid: Sync {
    fn dims(&self) -> [usize; 3];
    fn spacing(&self) -> [f64; 3];
    fn affine(&self) -> Mat4;
    fn get_f32(&self, x: usize, y: usize, z: usize) -> f32;

    /// Trilinear interpolation at continuous canonical voxel index `(x, y, z)`.
    fn sample_trilinear(&self, x: f64, y: f64, z: f64, cval: f32) -> f32 {
        let [nx, ny, nz] = self.dims();
        if x < 0.0 || y < 0.0 || z < 0.0 {
            return cval;
        }
        if x > (nx - 1) as f64 || y > (ny - 1) as f64 || z > (nz - 1) as f64 {
            return cval;
        }
        let x0 = x as usize;
        let y0 = y as usize;
        let z0 = z as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let fx = (x - x0 as f64) as f32;
        let fy = (y - y0 as f64) as f32;
        let fz = (z - z0 as f64) as f32;
        let mx = 1.0 - fx;
        let my = 1.0 - fy;
        let mz = 1.0 - fz;

        let c00 = self.get_f32(x0, y0, z0) * mz + self.get_f32(x0, y0, z1) * fz;
        let c01 = self.get_f32(x0, y1, z0) * mz + self.get_f32(x0, y1, z1) * fz;
        let c10 = self.get_f32(x1, y0, z0) * mz + self.get_f32(x1, y0, z1) * fz;
        let c11 = self.get_f32(x1, y1, z0) * mz + self.get_f32(x1, y1, z1) * fz;
        let c0 = c00 * my + c01 * fy;
        let c1 = c10 * my + c11 * fy;
        c0 * mx + c1 * fx
    }
}

/// Pre-smoothed C-order f32 volume wrapper used by the native CLI.
pub struct PresmoothedCVolume {
    pub data: Vec<f32>,
    pub dims: [usize; 3],
    pub spacing: [f64; 3],
    pub affine: Mat4,
}

impl VolumeGrid for PresmoothedCVolume {
    #[inline]
    fn dims(&self) -> [usize; 3] {
        self.dims
    }
    #[inline]
    fn spacing(&self) -> [f64; 3] {
        self.spacing
    }
    #[inline]
    fn affine(&self) -> Mat4 {
        self.affine
    }
    #[inline]
    fn get_f32(&self, x: usize, y: usize, z: usize) -> f32 {
        self.data[(x * self.dims[1] + y) * self.dims[2] + z]
    }
    #[inline]
    fn sample_trilinear(&self, x: f64, y: f64, z: f64, cval: f32) -> f32 {
        trilinear_sample_c(&self.data, self.dims, x, y, z, cval)
    }
}

/// Zero-copy wrapper over Fortran-order `i16` volumes (`(z * ny + y) * nx + x`), as used by `ctview` WASM.
pub struct FortranI16Grid<'a> {
    pub data: &'a [i16],
    pub dims: [usize; 3],
    pub spacing: [f64; 3],
    pub affine: Mat4,
}

impl<'a> VolumeGrid for FortranI16Grid<'a> {
    #[inline]
    fn dims(&self) -> [usize; 3] {
        self.dims
    }
    #[inline]
    fn spacing(&self) -> [f64; 3] {
        self.spacing
    }
    #[inline]
    fn affine(&self) -> Mat4 {
        self.affine
    }
    #[inline]
    fn get_f32(&self, x: usize, y: usize, z: usize) -> f32 {
        self.data[(z * self.dims[1] + y) * self.dims[0] + x] as f32
    }
    #[inline]
    fn sample_trilinear(&self, x: f64, y: f64, z: f64, cval: f32) -> f32 {
        let [nx, ny, nz] = self.dims;
        if x < 0.0 || y < 0.0 || z < 0.0 {
            return cval;
        }
        if x > (nx - 1) as f64 || y > (ny - 1) as f64 || z > (nz - 1) as f64 {
            return cval;
        }
        let x0 = x as usize;
        let y0 = y as usize;
        let z0 = z as usize;
        let x1 = (x0 + 1).min(nx - 1);
        let y1 = (y0 + 1).min(ny - 1);
        let z1 = (z0 + 1).min(nz - 1);
        let fx = (x - x0 as f64) as f32;
        let fy = (y - y0 as f64) as f32;
        let fz = (z - z0 as f64) as f32;
        let mx = 1.0 - fx;
        let my = 1.0 - fy;
        let mz = 1.0 - fz;

        let xy = nx * ny;
        let s00 = z0 * xy + y0 * nx;
        let s01 = z0 * xy + y1 * nx;
        let s10 = z1 * xy + y0 * nx;
        let s11 = z1 * xy + y1 * nx;

        let d = self.data;
        let c00 = d[s00 + x0] as f32 * mx + d[s00 + x1] as f32 * fx;
        let c01 = d[s01 + x0] as f32 * mx + d[s01 + x1] as f32 * fx;
        let c10 = d[s10 + x0] as f32 * mx + d[s10 + x1] as f32 * fx;
        let c11 = d[s11 + x0] as f32 * mx + d[s11 + x1] as f32 * fx;
        let c0 = c00 * my + c01 * fy;
        let c1 = c10 * my + c11 * fy;
        c0 * mz + c1 * fz
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub fn as_str(self) -> &'static str {
        match self {
            Side::Left => "left",
            Side::Right => "right",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProximalMode {
    Auto,
    Always,
    Never,
}

pub struct HemisphereSample {
    pub n_grid: usize,
    pub max_rad: f64,
    pub ux: Vec<f32>,
    pub uy: Vec<f32>,
    pub uz: Vec<f32>,
    pub valid: Vec<bool>,
    pub r_in: Vec<f32>,
    pub r_out: Vec<f32>,
    pub bmax: Vec<f32>,
    pub canal_score: Vec<f32>,
    pub cta_flush: Vec<f32>,
    pub center_mm: Vec3,
    pub affine_inv: Mat4,
}

pub struct VascularField {
    pub v: Vec<f32>,
    pub ty: Vec<f32>,
    pub tx: Vec<f32>,
    pub sut_soft: Vec<f32>,
    pub is_suture: Vec<bool>,
    pub sut_ty: Vec<f32>,
    pub sut_tx: Vec<f32>,
    pub roi: Vec<bool>,
    pub el_deg: Vec<f32>,
    pub abs_az: Vec<f32>,
    pub g_comb: Vec<f32>,
    pub px_mm: f64,
}

#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SegmentJson {
    #[cfg_attr(feature = "serde", serde(default))]
    pub name: String,
    #[cfg_attr(feature = "serde", serde(default))]
    pub division: String,
    #[cfg_attr(feature = "serde", serde(default))]
    pub strahler_order: u32,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub downstream_mm: Option<f64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub length_mm: f64,
    #[cfg_attr(feature = "serde", serde(default))]
    pub basis: String,
    pub points: Vec<[f64; 3]>,
}

pub struct Segment3d {
    pub json: SegmentJson,
    pub strahler_order: u32,
    pub path_2d: Vec<(usize, usize)>,
}

pub struct HemisphereQc {
    pub n_grid: usize,
    pub valid: Vec<bool>,
    pub r_in: Vec<f32>,
    pub v_field: Vec<f32>,
    pub root_yx: (usize, usize),
    pub vault_segments: Vec<Segment3d>,
    pub components_3d: usize,
    pub edges: usize,
    pub total_mm: f64,
    pub max_strahler: u32,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SideStats {
    pub components_3d: usize,
    pub edges: usize,
    pub total_mm: f64,
    pub vault_mm: f64,
    pub mcf_trunk_mm: f64,
    pub max_strahler: u32,
}

#[inline]
pub fn round_dec(v: f64, factor: f64) -> f64 {
    let r = (v * factor).round() / factor;
    if r == 0.0 { 0.0 } else { r }
}

/// Find intracranial centroid (world mm), sagittal midline X, and cranial Z bounds.
pub fn find_ic_center_world(vol: &dyn VolumeGrid) -> Result<(Vec3, f64, (f64, f64)), String> {
    let sp = vol.spacing();
    let [nx, ny, nz] = vol.dims();
    let affine = vol.affine();
    let ds_xy = ((1.2 / sp[0].min(sp[1])).round() as usize).max(1);
    let ds_z = ((1.2 / sp[2]).round() as usize).max(1);

    let dnx = (nx + ds_xy - 1) / ds_xy;
    let dny = (ny + ds_xy - 1) / ds_xy;
    let dnz = (nz + ds_z - 1) / ds_z;
    let ddims = [dnx, dny, dnz];
    let n_ds = dnx * dny * dnz;

    let mut vd = vec![0.0f32; n_ds];
    let mut bone = vec![false; n_ds];
    let mut bone_cnt = 0usize;
    for x in 0..dnx {
        let sx = x * ds_xy;
        for y in 0..dny {
            let sy = y * ds_xy;
            for z in 0..dnz {
                let sz = z * ds_z;
                let v = vol.get_f32(sx, sy, sz);
                let di = (x * dny + y) * dnz + z;
                vd[di] = v;
                if v > 450.0 {
                    bone[di] = true;
                    bone_cnt += 1;
                }
            }
        }
    }
    if bone_cnt < 500 {
        return Err(format!("Insufficient skull bone voxels (>450 HU): {bone_cnt}"));
    }

    let bone_cl = binary_closing_3d(&bone, ddims, 2);

    let mut filled = vec![false; n_ds];
    let mut slice_in = vec![false; dnx * dny];
    for z in 0..dnz {
        for x in 0..dnx {
            for y in 0..dny {
                slice_in[x * dny + y] = bone_cl[(x * dny + y) * dnz + z];
            }
        }
        let slice_out = binary_fill_holes_2d(&slice_in, dnx, dny);
        for x in 0..dnx {
            for y in 0..dny {
                filled[(x * dny + y) * dnz + z] = slice_out[x * dny + y];
            }
        }
    }

    let mut ic = vec![false; n_ds];
    for i in 0..n_ds {
        ic[i] = filled[i] && !bone_cl[i] && vd[i] > -120.0 && vd[i] < 280.0;
    }

    let (lab, sizes) = label_3d(&ic, ddims);
    if sizes.len() <= 1 {
        return Err("No intracranial cavity component found".into());
    }
    let mut best_id = 1u32;
    let mut best_sz = sizes[1];
    for (id, &sz) in sizes.iter().enumerate().skip(2) {
        if sz > best_sz {
            best_sz = sz;
            best_id = id as u32;
        }
    }
    if best_sz < 200 {
        return Err(format!("Intracranial cavity too small: {best_sz} downsampled voxels"));
    }

    let mut sum_w = [0.0f64; 3];
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    let mut pts_w = Vec::with_capacity(best_sz);

    for x in 0..dnx {
        for y in 0..dny {
            for z in 0..dnz {
                if lab[(x * dny + y) * dnz + z] == best_id {
                    let ijk = [(x * ds_xy) as f64, (y * ds_xy) as f64, (z * ds_z) as f64];
                    let w = mat4_mul_pt(&affine, ijk);
                    sum_w[0] += w[0];
                    sum_w[1] += w[1];
                    sum_w[2] += w[2];
                    if w[2] < zmin {
                        zmin = w[2];
                    }
                    if w[2] > zmax {
                        zmax = w[2];
                    }
                    pts_w.push(w);
                }
            }
        }
    }
    let m = pts_w.len() as f64;
    let mut center = [sum_w[0] / m, sum_w[1] / m, zmin + 0.40 * (zmax - zmin)];
    let z_cut = zmin + 0.45 * (zmax - zmin);
    let mut upper_x: Vec<f32> = pts_w
        .iter()
        .filter(|p| p[2] > z_cut)
        .map(|p| p[0] as f32)
        .collect();
    let x_mid = if upper_x.len() > 50 {
        median_f32(&mut upper_x)
    } else {
        center[0]
    };
    center[0] = x_mid;
    Ok((center, x_mid, (zmin, zmax)))
}

/// Pre-smooth a C-order f32 volume once before sampling both hemispheres (native CLI).
pub fn presmooth_c_volume(
    data: &[f32],
    dims: [usize; 3],
    spacing: [f64; 3],
    affine: Mat4,
) -> PresmoothedCVolume {
    let sig_z = if spacing[2] >= 1.5 { 0.0 } else { 0.45 };
    let sm = gaussian_filter_3d(data, dims, [0.45, 0.45, sig_z]);
    PresmoothedCVolume {
        data: sm,
        dims,
        spacing,
        affine,
    }
}

/// Precomputed geometry for incremental or parallel hemisphere raymarching.
pub struct HemisphereChartSetup {
    pub n_grid: usize,
    pub max_rad: f64,
    pub coords: Vec<f64>,
    pub rs: Vec<f32>,
    pub pole: Vec3,
    pub e_u: Vec3,
    pub e_v: Vec3,
    pub center_mm: Vec3,
    pub ainv: Mat4,
    pub c_vox: Vec3,
}

impl HemisphereChartSetup {
    pub fn new(affine: Mat4, center_mm: Vec3, side: Side) -> Result<Self, String> {
        let n = N_GRID;
        let sign_x = match side {
            Side::Left => -1.0,
            Side::Right => 1.0,
        };
        let pole = normalize3([sign_x, 0.0, 0.30]);
        let e_u = [0.0, if side == Side::Left { -1.0 } else { 1.0 }, 0.0];
        let mut e_v = cross3(pole, e_u);
        if e_v[2] < 0.0 {
            e_v = [-e_v[0], -e_v[1], -e_v[2]];
        }
        e_v = normalize3(e_v);

        let max_rad = MAX_ANG_DEG.to_radians();
        let mut coords = Vec::with_capacity(n);
        for i in 0..n {
            coords.push(-max_rad + (2.0 * max_rad) * (i as f64) / ((n - 1) as f64));
        }

        let mut rs = Vec::with_capacity(270);
        let mut r_cur = 38.0f64;
        while r_cur < 118.0 - 1e-6 {
            rs.push(r_cur as f32);
            r_cur += 0.30;
        }

        let ainv = mat4_inv_affine(&affine)?;
        let c_vox = mat4_mul_pt(&ainv, center_mm);

        Ok(Self {
            n_grid: n,
            max_rad,
            coords,
            rs,
            pole,
            e_u,
            e_v,
            center_mm,
            ainv,
            c_vox,
        })
    }

    pub fn alloc_sample(&self) -> HemisphereSample {
        let tot = self.n_grid * self.n_grid;
        HemisphereSample {
            n_grid: self.n_grid,
            max_rad: self.max_rad,
            ux: vec![0.0; tot],
            uy: vec![0.0; tot],
            uz: vec![0.0; tot],
            valid: vec![false; tot],
            r_in: vec![f32::NAN; tot],
            r_out: vec![f32::NAN; tot],
            bmax: vec![0.0; tot],
            canal_score: vec![0.0; tot],
            cta_flush: vec![0.0; tot],
            center_mm: self.center_mm,
            affine_inv: self.ainv,
        }
    }

    /// Sample one grid row `iy` using exact 2x even-index skipping (100% mathematically exact
    /// for finding consecutive bone pairs >= 450 HU while cutting trilinear lookups in half).
    pub fn sample_row_into<V: VolumeGrid + ?Sized>(
        &self,
        vol: &V,
        iy: usize,
        ux_row: &mut [f32],
        uy_row: &mut [f32],
        uz_row: &mut [f32],
        valid_row: &mut [bool],
        r_in_row: &mut [f32],
        r_out_row: &mut [f32],
        bmax_row: &mut [f32],
        canal_row: &mut [f32],
        cta_row: &mut [f32],
        vals: &mut [f32],
    ) {
        const BONE_TH: f32 = 450.0;
        const STEP_R: f32 = 0.30;
        let n = self.n_grid;
        let n_r = self.rs.len();
        let v_ang = self.coords[iy];
        let ainv = &self.ainv;
        let c_vox = self.c_vox;

        for ix in 0..n {
            let u_ang = self.coords[ix];
            let r_ang = u_ang.hypot(v_ang);
            let sinc = if r_ang > 1e-8 { r_ang.sin() / r_ang } else { 1.0 };
            let cos_r = r_ang.cos();
            let u_x = cos_r * self.pole[0] + sinc * (u_ang * self.e_u[0] + v_ang * self.e_v[0]);
            let u_y = cos_r * self.pole[1] + sinc * (u_ang * self.e_u[1] + v_ang * self.e_v[1]);
            let u_z = cos_r * self.pole[2] + sinc * (u_ang * self.e_u[2] + v_ang * self.e_v[2]);

            ux_row[ix] = u_x as f32;
            uy_row[ix] = u_y as f32;
            uz_row[ix] = u_z as f32;

            if r_ang > self.max_rad {
                continue;
            }

            let dvx = ainv[0][0] * u_x + ainv[0][1] * u_y + ainv[0][2] * u_z;
            let dvy = ainv[1][0] * u_x + ainv[1][1] * u_y + ainv[1][2] * u_z;
            let dvz = ainv[2][0] * u_x + ainv[2][1] * u_y + ainv[2][2] * u_z;

            vals.fill(f32::NAN);

            let eval = |k: usize, buf: &mut [f32]| -> f32 {
                let cached = buf[k];
                if !cached.is_nan() {
                    return cached;
                }
                let rr = self.rs[k] as f64;
                let v = vol.sample_trilinear(
                    c_vox[0] + dvx * rr,
                    c_vox[1] + dvy * rr,
                    c_vox[2] + dvz * rr,
                    -1000.0,
                );
                buf[k] = v;
                v
            };

            let mut max_v = f32::NEG_INFINITY;
            let mut first_bc: Option<usize> = None;
            let mut last_bc: Option<usize> = None;

            // Every consecutive pair (k, k+1) with both >= BONE_TH contains an even index.
            let mut k = 0usize;
            while k < n_r {
                let vk = eval(k, vals);
                if vk > max_v {
                    max_v = vk;
                }
                if vk >= BONE_TH {
                    if k > 0 {
                        let vp = eval(k - 1, vals);
                        if vp > max_v {
                            max_v = vp;
                        }
                        if vp >= BONE_TH {
                            if first_bc.is_none() {
                                first_bc = Some(k - 1);
                            }
                            last_bc = Some(k - 1);
                        }
                    }
                    if k + 1 < n_r {
                        let vn = eval(k + 1, vals);
                        if vn > max_v {
                            max_v = vn;
                        }
                        if vn >= BONE_TH {
                            if first_bc.is_none() {
                                first_bc = Some(k);
                            }
                            last_bc = Some(k);
                        }
                    }
                }
                k += 2;
            }

            let (Some(fi), Some(li)) = (first_bc, last_bc) else {
                continue;
            };

            let fi_prev = fi.saturating_sub(1);
            let v0 = eval(fi_prev, vals);
            let v1 = eval(fi, vals);
            let frac_in = if fi > 0 && v1 > v0 + 1e-3 {
                ((BONE_TH - v0) / (v1 - v0 + 1e-6)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ri_sub = self.rs[fi_prev] + frac_in * STEP_R;

            let li_next = (li + 1).min(n_r - 1);
            let vo0 = eval(li, vals);
            let vo1 = eval(li_next, vals);
            let frac_out = if li < n_r - 1 && vo0 > vo1 + 1e-3 {
                ((vo0 - BONE_TH) / (vo0 - vo1 + 1e-6)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ro_sub = self.rs[li] + frac_out * STEP_R;

            // Ensure odd samples inside bone span [fi..=li+1] are checked for exact max_v
            for kb in fi..=li_next {
                let vb = eval(kb, vals);
                if vb > max_v {
                    max_v = vb;
                }
            }

            valid_row[ix] = true;
            r_in_row[ix] = ri_sub;
            r_out_row[ix] = ro_sub;
            bmax_row[ix] = max_v;

            let mut flush_max = -1000.0f32;
            if fi > 0 {
                let k0 = fi.saturating_sub(6);
                for kf in k0..fi {
                    let vf = eval(kf, vals);
                    if vf > flush_max {
                        flush_max = vf;
                    }
                }
            }
            cta_row[ix] = flush_max;

            if li >= fi + 7 && max_v >= 750.0 && li >= 2 {
                let k_lo = fi + 1;
                let k_hi = (li - 2).min(fi + 10);
                if k_lo <= k_hi {
                    let mut can_min = 2000.0f32;
                    for kc in k_lo..=k_hi {
                        let vc = eval(kc, vals);
                        if vc < can_min {
                            can_min = vc;
                        }
                    }
                    if can_min < 340.0 {
                        canal_row[ix] = ((400.0 - can_min) / 400.0).clamp(0.0, 1.0);
                    }
                }
            }
        }
    }
}

/// Sample an entire hemisphere (parallel across rows when `parallel` feature is enabled).
pub fn sample_hemisphere_subvox<V: VolumeGrid + ?Sized>(
    vol: &V,
    center_mm: Vec3,
    side: Side,
) -> Result<HemisphereSample, String> {
    let setup = HemisphereChartSetup::new(vol.affine(), center_mm, side)?;
    let n = setup.n_grid;
    let n_r = setup.rs.len();

    struct RowOut {
        ux: Vec<f32>,
        uy: Vec<f32>,
        uz: Vec<f32>,
        valid: Vec<bool>,
        r_in: Vec<f32>,
        r_out: Vec<f32>,
        bmax: Vec<f32>,
        canal_score: Vec<f32>,
        cta_flush: Vec<f32>,
    }

    let rows = map_range(n, |iy| {
        let mut r = RowOut {
            ux: vec![0.0; n],
            uy: vec![0.0; n],
            uz: vec![0.0; n],
            valid: vec![false; n],
            r_in: vec![f32::NAN; n],
            r_out: vec![f32::NAN; n],
            bmax: vec![0.0; n],
            canal_score: vec![0.0; n],
            cta_flush: vec![0.0; n],
        };
        let mut vals = vec![f32::NAN; n_r];
        setup.sample_row_into(
            vol,
            iy,
            &mut r.ux,
            &mut r.uy,
            &mut r.uz,
            &mut r.valid,
            &mut r.r_in,
            &mut r.r_out,
            &mut r.bmax,
            &mut r.canal_score,
            &mut r.cta_flush,
            &mut vals,
        );
        r
    });

    let tot = n * n;
    let mut sample = HemisphereSample {
        n_grid: n,
        max_rad: setup.max_rad,
        ux: Vec::with_capacity(tot),
        uy: Vec::with_capacity(tot),
        uz: Vec::with_capacity(tot),
        valid: Vec::with_capacity(tot),
        r_in: Vec::with_capacity(tot),
        r_out: Vec::with_capacity(tot),
        bmax: Vec::with_capacity(tot),
        canal_score: Vec::with_capacity(tot),
        cta_flush: Vec::with_capacity(tot),
        center_mm,
        affine_inv: setup.ainv,
    };
    for r in rows {
        sample.ux.extend_from_slice(&r.ux);
        sample.uy.extend_from_slice(&r.uy);
        sample.uz.extend_from_slice(&r.uz);
        sample.valid.extend_from_slice(&r.valid);
        sample.r_in.extend_from_slice(&r.r_in);
        sample.r_out.extend_from_slice(&r.r_out);
        sample.bmax.extend_from_slice(&r.bmax);
        sample.canal_score.extend_from_slice(&r.canal_score);
        sample.cta_flush.extend_from_slice(&r.cta_flush);
    }
    Ok(sample)
}

/// Stage 1: Continuous vascular likelihood V(x), vessel tangents, anisotropic suture tensor, ROI.
pub fn build_vascular_field(h: &HemisphereSample, side: Side) -> Result<VascularField, String> {
    let n = h.n_grid;
    let tot = n * n;
    let valid_cnt = h.valid.iter().filter(|&&b| b).count();
    if valid_cnt < 2000 {
        return Err(format!(
            "Hemisphere {} has too few valid skull rays: {valid_cnt}",
            side.as_str()
        ));
    }

    let mut rin_vals: Vec<f32> = h
        .r_in
        .iter()
        .zip(h.valid.iter())
        .filter_map(|(&r, &ok)| if ok && r.is_finite() { Some(r) } else { None })
        .collect();
    let mut rout_vals: Vec<f32> = h
        .r_out
        .iter()
        .zip(h.valid.iter())
        .filter_map(|(&r, &ok)| if ok && r.is_finite() { Some(r) } else { None })
        .collect();
    let med_in = median_f32(&mut rin_vals) as f32;
    let med_out = median_f32(&mut rout_vals) as f32;

    let mut r_in_f = vec![med_in; tot];
    let mut r_out_f = vec![med_out; tot];
    let mut bmax_f = vec![1100.0f32; tot];
    for i in 0..tot {
        if h.valid[i] {
            r_in_f[i] = h.r_in[i];
            r_out_f[i] = h.r_out[i];
            bmax_f[i] = h.bmax[i];
        }
    }

    let base_med = gaussian_filter_2d(&grey_opening_2d(&r_in_f, n, n, 6), n, n, 2.2);
    let base_fine = gaussian_filter_2d(&grey_opening_2d(&r_in_f, n, n, 3), n, n, 1.2);
    let mut g_med = vec![0.0f32; tot];
    let mut g_comb = vec![0.0f32; tot];
    for i in 0..tot {
        if h.valid[i] {
            let gm = (h.r_in[i] - base_med[i]).clamp(0.0, 3.5);
            let gf = (h.r_in[i] - base_fine[i]).clamp(0.0, 2.5);
            g_med[i] = gm;
            g_comb[i] = 0.55 * gm + 0.45 * gf;
        }
    }

    let base_out = gaussian_filter_2d(&grey_closing_2d(&r_out_f, n, n, 5), n, n, 2.0);
    let bmax_loc = gaussian_filter_2d(&bmax_f, n, n, 7.0);
    let mut cleft_out = vec![0.0f32; tot];
    let mut bmax_dip = vec![0.0f32; tot];
    for i in 0..tot {
        if h.valid[i] {
            cleft_out[i] = (base_out[i] - h.r_out[i]).clamp(0.0, 3.5);
            bmax_dip[i] = (bmax_loc[i] - h.bmax[i]).clamp(0.0, 1000.0);
        }
    }
    let (sut_r, _, _) = compute_hessian_tangent(&bmax_dip, n, n, 1.8);
    let mut is_suture = vec![false; tot];
    for i in 0..tot {
        is_suture[i] = (bmax_dip[i] > 190.0 && h.bmax[i] < 1120.0)
            || (sut_r[i] > 18.0 && bmax_dip[i] > 110.0)
            || (cleft_out[i] > 0.70 && bmax_dip[i] > 100.0)
            || (h.bmax[i] < 720.0);
    }

    let r_sm5 = gaussian_filter_2d(&r_in_f, n, n, 5.0);
    let r_hp: Vec<f32> = (0..tot).map(|i| (r_in_f[i] - r_sm5[i]).abs()).collect();
    let rugged = uniform_filter_2d(&r_hp, n, n, 9);
    let dist_valid = edt_2d(&h.valid, n, n);

    const AZ_XP: [f64; 10] = [0.0, 18.0, 34.0, 48.0, 58.0, 95.0, 115.0, 140.0, 162.0, 180.0];
    const EL_FP: [f64; 10] = [32.0, 22.0, 8.0, -16.0, -28.0, -27.0, -14.0, -6.0, 8.0, 22.0];

    let mut el_deg = vec![0.0f32; tot];
    let mut abs_az = vec![0.0f32; tot];
    let mut dist_mid = vec![0.0f32; tot];
    let mut roi = vec![false; tot];

    for i in 0..tot {
        let el = (h.uz[i] as f64).clamp(-1.0, 1.0).asin().to_degrees();
        let az = (h.ux[i] as f64).atan2(h.uy[i] as f64).to_degrees().abs();
        el_deg[i] = el as f32;
        abs_az[i] = az as f32;
        if h.valid[i] {
            let px_w = h.center_mm[0] + (h.ux[i] as f64) * (h.r_in[i] as f64);
            let dm = match side {
                Side::Left => h.center_mm[0] - px_w,
                Side::Right => px_w - h.center_mm[0],
            };
            dist_mid[i] = dm as f32;
            let el_floor = interp1d_clamped(az, &AZ_XP, &EL_FP);
            roi[i] = dm >= 9.5
                && el >= el_floor
                && h.r_in[i] >= 42.0
                && rugged[i] <= 1.45
                && dist_valid[i] >= 5.0;
        }
    }

    roi = binary_opening_2d(&roi, n, n, 2);
    let (lab_r, n_r) = label_2d(&roi, n, n);
    if n_r > 0 {
        let mut counts = vec![0usize; n_r as usize + 1];
        for &l in &lab_r {
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut best_l = 1u32;
        let mut best_c = counts[1];
        for l in 2..=n_r {
            if counts[l as usize] > best_c {
                best_c = counts[l as usize];
                best_l = l;
            }
        }
        for i in 0..tot {
            roi[i] = lab_r[i] == best_l;
        }
    }
    let filled_roi = binary_fill_holes_2d(&roi, n, n);
    for i in 0..tot {
        roi[i] = filled_roi[i] && h.valid[i];
    }
    let eroded = binary_erosion_2d(&roi, n, n, 2);
    let mut roi_inner = vec![false; tot];
    let mut roi_inner_cnt = 0usize;
    for i in 0..tot {
        let ok = eroded[i] && h.valid[i];
        roi_inner[i] = ok;
        if ok {
            roi_inner_cnt += 1;
        }
    }
    if roi_inner_cnt < 1000 {
        return Err(format!("Vault ROI too small on {}: {roi_inner_cnt} px", side.as_str()));
    }

    let p1: Vec<bool> = (0..tot).map(|i| g_med[i] > 1.05).collect();
    let p2: Vec<bool> = (0..tot)
        .map(|i| g_med[i] > 0.85 && el_deg[i] > 52.0 && dist_mid[i] < 42.0)
        .collect();
    let op1 = binary_opening_2d(&p1, n, n, 3);
    let op2 = binary_opening_2d(&p2, n, n, 2);
    let wide_pits: Vec<bool> = (0..tot).map(|i| op1[i] || op2[i]).collect();
    let crater = binary_dilation_2d(&wide_pits, n, n, 3);

    let g_damp: Vec<f32> = (0..tot)
        .map(|i| {
            let g = if roi[i] && !crater[i] { g_comb[i] } else { 0.0 };
            if is_suture[i] { g * 0.20 } else { g }
        })
        .collect();

    let mut best_r = vec![0.0f32; tot];
    let mut best_ty = vec![0.0f32; tot];
    let mut best_tx = vec![1.0f32; tot];
    for &(sig, w) in &[(1.0f64, 1.0f64), (1.6, 1.15), (2.4, 1.30)] {
        let (r_s, ty_s, tx_s) = compute_hessian_tangent(&g_damp, n, n, sig);
        let scale = (sig * sig * w) as f32;
        for i in 0..tot {
            let rn = r_s[i] * scale;
            if rn > best_r[i] {
                best_r[i] = rn;
                best_ty[i] = ty_s[i];
                best_tx[i] = tx_s[i];
            }
        }
    }

    let sut_bin: Vec<f32> = (0..tot)
        .map(|i| if is_suture[i] && roi[i] { 1.0 } else { 0.0 })
        .collect();
    let sut_soft = gaussian_filter_2d(&sut_bin, n, n, 1.5);
    let (_, sut_ty, sut_tx) = compute_hessian_tangent(&sut_soft, n, n, 1.8);

    let mut pos_r: Vec<f32> = (0..tot)
        .filter_map(|i| if roi_inner[i] && best_r[i] > 0.0 { Some(best_r[i]) } else { None })
        .collect();
    let p97 = if pos_r.len() > 20 {
        (percentile_f32(&mut pos_r, 97.0) + 1e-6) as f32
    } else {
        1.0f32
    };

    let mut pos_g: Vec<f32> = (0..tot)
        .filter_map(|i| {
            if roi_inner[i] && !crater[i] && g_comb[i] > 0.0 {
                Some(g_comb[i])
            } else {
                None
            }
        })
        .collect();
    let g_p97 = if pos_g.len() > 20 {
        (percentile_f32(&mut pos_g, 97.0) + 1e-6) as f32
    } else {
        1.0f32
    };

    let mut v_field = vec![0.0f32; tot];
    let mut roi_r_in = Vec::with_capacity(roi_inner_cnt);
    for i in 0..tot {
        if !roi_inner[i] {
            continue;
        }
        roi_r_in.push(h.r_in[i]);
        if crater[i] {
            continue;
        }
        let v_ridge = (best_r[i] / p97).clamp(0.0, 1.0);
        let v_depth = if !is_suture[i] {
            (g_comb[i] / g_p97).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pterion_zone =
            abs_az[i] >= 42.0 && abs_az[i] <= 92.0 && el_deg[i] >= -28.0 && el_deg[i] <= 10.0;
        let v_canal = if pterion_zone && !is_suture[i] {
            h.canal_score[i] * 0.45
        } else {
            0.0
        };
        let cta_f = ((h.cta_flush[i] - 120.0) / 180.0).clamp(0.0, 1.0);
        let v_cta = if !is_suture[i] && g_comb[i] > 0.045 {
            cta_f * 0.22
        } else {
            0.0
        };
        v_field[i] = (v_ridge.max(0.62 * v_depth).max(v_canal) + v_cta).clamp(0.0, 1.0);
    }

    let d_ang = (2.0 * h.max_rad) / ((n - 1) as f64);
    let px_mm = d_ang * median_f32(&mut roi_r_in);

    Ok(VascularField {
        v: v_field,
        ty: best_ty,
        tx: best_tx,
        sut_soft,
        is_suture,
        sut_ty,
        sut_tx,
        roi: roi_inner,
        el_deg,
        abs_az,
        g_comb,
        px_mm,
    })
}

fn find_pterion_root(f: &VascularField, n: usize) -> (usize, usize) {
    let tot = n * n;
    let mut pwin = vec![false; tot];
    let mut any = false;
    for i in 0..tot {
        if f.roi[i]
            && f.abs_az[i] >= 46.0
            && f.abs_az[i] <= 88.0
            && f.el_deg[i] >= -28.0
            && f.el_deg[i] <= -8.0
        {
            pwin[i] = true;
            any = true;
        }
    }
    if !any {
        for i in 0..tot {
            if f.roi[i] && f.abs_az[i] >= 40.0 && f.abs_az[i] <= 98.0 && f.el_deg[i] <= 2.0 {
                pwin[i] = true;
                any = true;
            }
        }
    }
    if !any {
        pwin.copy_from_slice(&f.roi);
    }
    let score: Vec<f32> = (0..tot)
        .map(|i| {
            if pwin[i] {
                f.v[i] * (1.0 + 0.04 * (-f.el_deg[i]))
            } else {
                0.0
            }
        })
        .collect();
    let score_sm = gaussian_filter_2d(&score, n, n, 1.2);
    let mut best_i: Option<usize> = None;
    let mut best_v = f32::NEG_INFINITY;
    for i in 0..tot {
        if !pwin[i] {
            continue;
        }
        let val = score_sm[i];
        if val.is_finite() && val > best_v {
            best_v = val;
            best_i = Some(i);
        }
    }
    let chosen = best_i
        .or_else(|| (0..tot).find(|&i| pwin[i]))
        .or_else(|| (0..tot).find(|&i| f.roi[i]))
        .unwrap_or(0);
    (chosen / n, chosen % n)
}

#[derive(Copy, Clone)]
struct HeapItem {
    dist: f64,
    node: u32,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn solve_anisotropic_dijkstra(
    f: &VascularField,
    n: usize,
    root_yx: (usize, usize),
    tree_bonus_mask: Option<&[bool]>,
) -> (Vec<f64>, Vec<i32>, Vec<i32>, Vec<u16>, Vec<u16>) {
    let tot = n * n;
    let mut idx_map = vec![-1i32; tot];
    let mut ys = Vec::with_capacity(tot / 2);
    let mut xs = Vec::with_capacity(tot / 2);

    for y in 0..n {
        for x in 0..n {
            if f.roi[y * n + x] {
                let id = ys.len() as i32;
                idx_map[y * n + x] = id;
                ys.push(y as u16);
                xs.push(x as u16);
            }
        }
    }
    let num_nodes = ys.len();
    let root_raw = idx_map[root_yx.0 * n + root_yx.1];
    if root_raw < 0 || num_nodes == 0 {
        return (
            vec![f64::INFINITY; num_nodes],
            vec![-1i32; num_nodes],
            idx_map,
            ys,
            xs,
        );
    }
    let root_id = root_raw as usize;

    let mut pixel_cost = vec![0.0f64; tot];
    for i in 0..tot {
        if f.roi[i] {
            let mut c = 0.45 + 85.0 * (-5.8 * (f.v[i] as f64)).exp();
            if let Some(bm) = tree_bonus_mask {
                if bm[i] {
                    c *= 0.35;
                }
            }
            pixel_cost[i] = c;
        }
    }

    const OFFSETS: [(isize, isize, f64); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, -1, 1.4142),
        (1, 1, 1.4142),
    ];

    let ry0 = root_yx.0 as f64;
    let rx0 = root_yx.1 as f64;
    let px_mm = f.px_mm;

    let adj: Vec<[(u32, f32); 8]> = map_range(num_nodes, |u| {
        let y0 = ys[u] as isize;
        let x0 = xs[u] as isize;
        let i0 = (y0 as usize) * n + (x0 as usize);
        let dy_r = (y0 as f64) - ry0;
        let dx_r = (x0 as f64) - rx0;
        let r_r = dy_r.hypot(dx_r) + 1e-6;
        let far = r_r > 18.0;

        let pc0 = pixel_cost[i0];
        let v0 = f.v[i0] as f64;
        let s0 = f.sut_soft[i0] as f64;

        let mut nbrs = [(u32::MAX, 0.0f32); 8];
        for (k, &(dy, dx, step_len)) in OFFSETS.iter().enumerate() {
            let y1 = y0 + dy;
            let x1 = x0 + dx;
            if y1 < 0 || y1 >= n as isize || x1 < 0 || x1 >= n as isize {
                continue;
            }
            let i1 = (y1 as usize) * n + (x1 as usize);
            let vid = idx_map[i1];
            if vid < 0 {
                continue;
            }
            let uy_s = (dy as f64) / step_len;
            let ux_s = (dx as f64) / step_len;

            let base = 0.5 * (pc0 + pixel_cost[i1]) * (step_len * px_mm);
            let v_str = 0.5 * (v0 + f.v[i1] as f64);
            let cos_t = (uy_s * f.ty[i1] as f64 + ux_s * f.tx[i1] as f64).abs();
            let p_orient = 1.0 + 0.85 * v_str * (1.0 - cos_t * cos_t);

            let s_str = 0.5 * (s0 + f.sut_soft[i1] as f64);
            let cos_s = (uy_s * f.sut_ty[i1] as f64 + ux_s * f.sut_tx[i1] as f64).abs();
            let p_suture = 1.0 + s_str * (0.20 + 12.0 * cos_s * cos_s);

            let rad_dot = (uy_s * dy_r + ux_s * dx_r) / r_r;
            let p_flow = if far && rad_dot < -0.25 {
                1.0 + 0.9 * (-0.25 - rad_dot)
            } else {
                1.0
            };
            let w = (base * p_orient * p_suture * p_flow) as f32;
            nbrs[k] = (vid as u32, w);
        }
        nbrs
    });

    let mut dist = vec![f64::INFINITY; num_nodes];
    let mut pred = vec![-1i32; num_nodes];
    let mut heap = BinaryHeap::with_capacity(num_nodes / 2);

    dist[root_id] = 0.0;
    heap.push(HeapItem {
        dist: 0.0,
        node: root_id as u32,
    });

    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        let uu = u as usize;
        if d > dist[uu] {
            continue;
        }
        for &(v, w) in &adj[uu] {
            if v == u32::MAX {
                continue;
            }
            let vv = v as usize;
            let nd = d + (w as f64);
            if nd < dist[vv] {
                dist[vv] = nd;
                pred[vv] = u as i32;
                heap.push(HeapItem { dist: nd, node: v });
            }
        }
    }

    (dist, pred, idx_map, ys, xs)
}

/// Stages 2-4: Rooted anisotropic Dijkstra -> two-pass backtracking -> 1-component 3D tree.
pub fn extract_hemisphere_tree(
    h: &HemisphereSample,
    side: Side,
) -> Result<(Vec<Segment3d>, (usize, usize), Vec3, VascularField), String> {
    let n = h.n_grid;
    let tot = n * n;
    let f = build_vascular_field(h, side)?;
    let root_yx = find_pterion_root(&f, n);
    let px_mm = f.px_mm;

    let mut v_roi: Vec<f32> = (0..tot)
        .filter_map(|i| if f.roi[i] && f.v[i] > 0.05 { Some(f.v[i]) } else { None })
        .collect();
    if v_roi.len() < 50 {
        return Err(format!("Insufficient vascular ridge signal on {}", side.as_str()));
    }
    let th_tip = (percentile_f32(&mut v_roi, 81.0) as f32).max(0.28);
    let th_sup = (percentile_f32(&mut v_roi, 52.0) as f32).max(0.13);

    let v_loc_max = maximum_filter_2d(&f.v, n, n, 3);
    let mut cand_mask = vec![false; tot];
    for i in 0..tot {
        cand_mask[i] = f.roi[i]
            && !f.is_suture[i]
            && f.v[i] >= th_tip
            && f.v[i] >= 0.82 * v_loc_max[i]
            && f.g_comb[i] >= 0.105;
    }

    let root_flat = root_yx.0 * n + root_yx.1;
    let mut tree_mask = vec![false; tot];
    tree_mask[root_flat] = true;
    let mut parent_map = vec![-1i32; tot];
    parent_map[root_flat] = -2;

    let cov_r = ((3.8 / px_mm).round() as isize).max(4);
    let cov_offs = disk_offsets(cov_r);

    for pass_idx in 0..2 {
        let bonus_opt = if pass_idx == 1 {
            Some(binary_dilation_2d(&tree_mask, n, n, 1))
        } else {
            None
        };
        let (dist_arr, pred_arr, idx_map, ys, xs) =
            solve_anisotropic_dijkstra(&f, n, root_yx, bonus_opt.as_deref());

        let cand_use: Vec<bool> = if pass_idx == 1 {
            let cu: Vec<bool> = (0..tot)
                .map(|i| cand_mask[i] || (tree_mask[i] && f.v[i] >= th_sup))
                .collect();
            tree_mask.fill(false);
            tree_mask[root_flat] = true;
            parent_map.fill(-1);
            parent_map[root_flat] = -2;
            cu
        } else {
            cand_mask.clone()
        };

        let mut cands: Vec<(usize, usize, u32, f64)> = Vec::new();
        for y in 0..n {
            for x in 0..n {
                let flat = y * n + x;
                if cand_use[flat] {
                    let cid = idx_map[flat];
                    if cid >= 0 {
                        let d = dist_arr[cid as usize];
                        if d.is_finite() {
                            cands.push((y, x, cid as u32, d));
                        }
                    }
                }
            }
        }
        cands.sort_unstable_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.2.cmp(&b.2)));

        let mut covered = vec![false; tot];
        let mark_covered = |pts: &[(usize, usize)], cov: &mut [bool]| {
            for &(py, px) in pts {
                let pyi = py as isize;
                let pxi = px as isize;
                for &(dy, dx) in &cov_offs {
                    let yy = pyi + dy;
                    let xx = pxi + dx;
                    if yy >= 0 && yy < n as isize && xx >= 0 && xx < n as isize {
                        cov[yy as usize * n + xx as usize] = true;
                    }
                }
            }
        };
        mark_covered(&[root_yx], &mut covered);

        let mut path_yx: Vec<(usize, usize)> = Vec::with_capacity(256);
        for &(ty0, tx0, nid, _) in &cands {
            if covered[ty0 * n + tx0] {
                continue;
            }
            path_yx.clear();
            let mut curr = nid as i32;
            let mut hit_tree = false;
            let mut steps = 0usize;
            while curr >= 0 && steps < 2500 {
                let cu = curr as usize;
                let py = ys[cu] as usize;
                let px = xs[cu] as usize;
                path_yx.push((py, px));
                if tree_mask[py * n + px] {
                    hit_tree = true;
                    break;
                }
                let nxt = pred_arr[cu];
                if nxt < 0 {
                    break;
                }
                curr = nxt;
                steps += 1;
            }
            if !hit_tree || path_yx.len() < 8 {
                continue;
            }

            let new_len = path_yx.len() - 1;
            let mut branch_len_mm = 0.0f64;
            let mut on_cnt = 0usize;
            let mut sut_cnt = 0usize;
            let mut max_gap_mm = 0.0f64;
            let mut cur_gap = 0.0f64;

            for k in 0..new_len {
                let (y0, x0) = path_yx[k];
                let (y1, x1) = path_yx[k + 1];
                let ds = ((y1 as f64 - y0 as f64).hypot(x1 as f64 - x0 as f64)) * px_mm;
                branch_len_mm += ds;
                let flat = y0 * n + x0;
                let is_on = f.v[flat] >= th_sup || f.g_comb[flat] >= 0.065;
                if is_on {
                    on_cnt += 1;
                    cur_gap = 0.0;
                } else {
                    cur_gap += ds;
                    if cur_gap > max_gap_mm {
                        max_gap_mm = cur_gap;
                    }
                }
                if f.is_suture[flat] {
                    sut_cnt += 1;
                }
            }

            if branch_len_mm < 7.0 {
                continue;
            }
            let support_frac = (on_cnt as f64) / (new_len as f64);
            let sut_frac = (sut_cnt as f64) / (new_len as f64);
            let max_allowed_gap = if branch_len_mm >= 35.0 { 12.5 } else { 9.0 };
            let min_allowed_sup = if branch_len_mm >= 35.0 { 0.55 } else { 0.62 };
            if support_frac < min_allowed_sup || max_gap_mm > max_allowed_gap || sut_frac > 0.30 {
                continue;
            }

            for k in 0..new_len {
                let u_flat = path_yx[k].0 * n + path_yx[k].1;
                let p_flat = path_yx[k + 1].0 * n + path_yx[k + 1].1;
                tree_mask[u_flat] = true;
                parent_map[u_flat] = p_flat as i32;
            }
            mark_covered(&path_yx[..new_len], &mut covered);
        }
    }

    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
    for flat in 0..tot {
        if parent_map[flat] != -1 {
            children.entry(flat).or_default();
        }
    }
    for flat in 0..tot {
        let p = parent_map[flat];
        if p >= 0 {
            if let Some(v) = children.get_mut(&(p as usize)) {
                v.push(flat);
            }
        }
    }

    let compute_stats = |children: &HashMap<usize, Vec<usize>>| {
        let mut order_dfs = Vec::with_capacity(children.len());
        let mut stack = vec![root_flat];
        while let Some(cur) = stack.pop() {
            order_dfs.push(cur);
            if let Some(chs) = children.get(&cur) {
                for &ch in chs {
                    stack.push(ch);
                }
            }
        }
        let mut max_len: HashMap<usize, f64> = HashMap::with_capacity(order_dfs.len());
        let mut tot_len: HashMap<usize, f64> = HashMap::with_capacity(order_dfs.len());
        let mut strahler: HashMap<usize, u32> = HashMap::with_capacity(order_dfs.len());

        for &cur in order_dfs.iter().rev() {
            let chs = children.get(&cur).map(|v| v.as_slice()).unwrap_or(&[]);
            if chs.is_empty() {
                max_len.insert(cur, 0.0);
                tot_len.insert(cur, 0.0);
                strahler.insert(cur, 1);
            } else {
                let cy = (cur / n) as f64;
                let cx = (cur % n) as f64;
                let mut ml = 0.0f64;
                let mut tl = 0.0f64;
                let mut mx = 0u32;
                let mut mx_cnt = 0u32;
                for &ch in chs {
                    let de = ((ch / n) as f64 - cy).hypot((ch % n) as f64 - cx) * px_mm;
                    ml = ml.max(de + max_len[&ch]);
                    tl += de + tot_len[&ch];
                    let st = strahler[&ch];
                    if st > mx {
                        mx = st;
                        mx_cnt = 1;
                    } else if st == mx {
                        mx_cnt += 1;
                    }
                }
                max_len.insert(cur, ml);
                tot_len.insert(cur, tl);
                strahler.insert(cur, if mx_cnt >= 2 { mx + 1 } else { mx });
            }
        }
        (max_len, tot_len, strahler)
    };

    for _ in 0..3 {
        let (max_l, _, _) = compute_stats(&children);
        let mut to_rem: HashSet<usize> = HashSet::new();
        for (&node, chs) in &children {
            if chs.len() >= 2 {
                let ny0 = (node / n) as f64;
                let nx0 = (node % n) as f64;
                for &ch in chs {
                    let de = ((ch / n) as f64 - ny0).hypot((ch % n) as f64 - nx0) * px_mm;
                    if de + max_l.get(&ch).copied().unwrap_or(0.0) < 9.0 {
                        let mut st = vec![ch];
                        while let Some(x) = st.pop() {
                            if to_rem.insert(x) {
                                if let Some(sub) = children.get(&x) {
                                    st.extend_from_slice(sub);
                                }
                            }
                        }
                    }
                }
            }
        }
        if to_rem.is_empty() {
            break;
        }
        for &x in &to_rem {
            children.remove(&x);
        }
        for chs in children.values_mut() {
            chs.retain(|c| !to_rem.contains(c));
        }
    }

    let (_, tot_l, strahler) = compute_stats(&children);
    let mut key_nodes: Vec<usize> = children
        .iter()
        .filter_map(|(&u, chs)| {
            if u == root_flat || chs.len() != 1 {
                Some(u)
            } else {
                None
            }
        })
        .collect();
    key_nodes.sort_unstable();
    let key_set: HashSet<usize> = key_nodes.iter().copied().collect();

    let mut edges_2d: Vec<(Vec<(usize, usize)>, u32, f64)> = Vec::new();
    for u in key_nodes {
        let mut chs = children.get(&u).cloned().unwrap_or_default();
        chs.sort_unstable();
        for ch in chs {
            let mut path = vec![(u / n, u % n), (ch / n, ch % n)];
            let mut cur = ch;
            while !key_set.contains(&cur) {
                let nexts = children.get(&cur).map(|v| v.as_slice()).unwrap_or(&[]);
                if nexts.is_empty() {
                    break;
                }
                cur = nexts[0];
                path.push((cur / n, cur % n));
            }
            edges_2d.push((
                path,
                strahler.get(&ch).copied().unwrap_or(1),
                tot_l.get(&ch).copied().unwrap_or(0.0),
            ));
        }
    }

    let yx_to_world = |y: usize, x: usize| -> Vec3 {
        let i = y * n + x;
        let rm = (h.r_in[i] as f64) - 0.35;
        [
            h.center_mm[0] + (h.ux[i] as f64) * rm,
            h.center_mm[1] + (h.uy[i] as f64) * rm,
            h.center_mm[2] + (h.uz[i] as f64) * rm,
        ]
    };

    let mut segments_3d: Vec<Segment3d> = Vec::with_capacity(edges_2d.len());
    for (path, st_ord, sub_len) in edges_2d {
        let mut pts_w: Vec<Vec3> = path.iter().map(|&(y, x)| yx_to_world(y, x)).collect();
        if pts_w.len() >= 6 {
            let m = pts_w.len();
            for axis in 0..3 {
                let col: Vec<f64> = pts_w.iter().map(|p| p[axis]).collect();
                let sm = gaussian_filter_1d_nearest(&col, 1.4);
                for k in 1..(m - 1) {
                    pts_w[k][axis] = sm[k];
                }
            }
        }

        let mut d = Vec::with_capacity(pts_w.len());
        d.push(0.0f64);
        for w2 in pts_w.windows(2) {
            d.push(d.last().unwrap() + norm3(sub3(w2[1], w2[0])));
        }
        let length_mm = *d.last().unwrap();
        let n_out = ((length_mm / 1.5).round() as usize + 1).max(2);

        let pts_res_w: Vec<Vec3> = if length_mm < 1e-6 {
            vec![pts_w[0], *pts_w.last().unwrap()]
        } else {
            let xs_col: Vec<f64> = pts_w.iter().map(|p| p[0]).collect();
            let ys_col: Vec<f64> = pts_w.iter().map(|p| p[1]).collect();
            let zs_col: Vec<f64> = pts_w.iter().map(|p| p[2]).collect();
            let mut out = Vec::with_capacity(n_out);
            for k in 0..n_out {
                if k == 0 {
                    out.push(pts_w[0]);
                } else if k + 1 == n_out {
                    out.push(*pts_w.last().unwrap());
                } else {
                    let t = length_mm * (k as f64) / ((n_out - 1) as f64);
                    out.push([
                        interp1d_clamped(t, &d, &xs_col),
                        interp1d_clamped(t, &d, &ys_col),
                        interp1d_clamped(t, &d, &zs_col),
                    ]);
                }
            }
            out
        };

        let pts_vox: Vec<[f64; 3]> = pts_res_w
            .iter()
            .map(|&pw| {
                let pv = mat4_mul_pt(&h.affine_inv, pw);
                [
                    round_dec(pv[0], 100.0),
                    round_dec(pv[1], 100.0),
                    round_dec(pv[2], 100.0),
                ]
            })
            .collect();

        let mut az_vals: Vec<f32> = path.iter().map(|&(y, x)| f.abs_az[y * n + x]).collect();
        let med_az = median_f32(&mut az_vals);
        let div = if med_az < 80.0 { "frontal" } else { "parietal" };
        let basis = if st_ord >= 3 {
            "endocranial groove + connected tree (main trunk)"
        } else {
            "groove on inner table (connected tree)"
        };

        segments_3d.push(Segment3d {
            json: SegmentJson {
                name: String::new(),
                division: div.to_string(),
                strahler_order: st_ord,
                downstream_mm: Some(round_dec(sub_len, 10.0)),
                length_mm: round_dec(length_mm, 10.0),
                basis: basis.to_string(),
                points: pts_vox,
            },
            strahler_order: st_ord,
            path_2d: path,
        });
    }

    segments_3d.sort_by(|a, b| {
        b.json
            .strahler_order
            .cmp(&a.json.strahler_order)
            .then_with(|| {
                b.json
                    .downstream_mm
                    .unwrap_or(0.0)
                    .total_cmp(&a.json.downstream_mm.unwrap_or(0.0))
            })
            .then_with(|| b.json.length_mm.total_cmp(&a.json.length_mm))
    });

    let (mut fi, mut pi) = (1usize, 1usize);
    for s in &mut segments_3d {
        if s.json.division == "frontal" {
            s.json.name = format!("frontal division, order-{} branch {}", s.json.strahler_order, fi);
            fi += 1;
        } else {
            s.json.name = format!("parietal division, order-{} branch {}", s.json.strahler_order, pi);
            pi += 1;
        }
    }

    let root_world = yx_to_world(root_yx.0, root_yx.1);
    Ok((segments_3d, root_yx, root_world, f))
}

/// Automatically estimate the foramen spinosum / MCF arterial entry in world mm on thin-slice scans.
pub fn find_foramen_spinosum_auto(
    vol: &dyn VolumeGrid,
    ainv: &Mat4,
    pterion_world: Vec3,
    center_mm: Vec3,
    side: Side,
) -> Vec3 {
    let sp = vol.spacing();
    let dims = vol.dims();
    let affine = vol.affine();
    let sign_x = match side {
        Side::Left => -1.0,
        Side::Right => 1.0,
    };
    let target_w = [
        center_mm[0] + sign_x * 30.0,
        pterion_world[1] - 32.0,
        pterion_world[2] - 28.0,
    ];
    let t_vox = mat4_mul_pt(ainv, target_w);
    let rad_vox = [
        (10.0 / sp[0]).ceil() as isize,
        (12.0 / sp[1]).ceil() as isize,
        (10.0 / sp[2]).ceil() as isize,
    ];
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        lo[a] = ((t_vox[a].floor() as isize) - rad_vox[a]).max(0) as usize;
        hi[a] = (((t_vox[a].ceil() as isize) + rad_vox[a] + 1).max(0) as usize).min(dims[a]);
        if hi[a] <= lo[a] + 3 {
            return target_w;
        }
    }

    let sdims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let mut crop = vec![0.0f32; sdims[0] * sdims[1] * sdims[2]];
    for x in 0..sdims[0] {
        for y in 0..sdims[1] {
            for z in 0..sdims[2] {
                crop[(x * sdims[1] + y) * sdims[2] + z] = vol.get_f32(lo[0] + x, lo[1] + y, lo[2] + z);
            }
        }
    }
    let sub = gaussian_filter_3d(&crop, sdims, [0.5, 0.5, 0.5]);

    let mut best_pt: Option<Vec3> = None;
    let mut best_score = -1.0f64;
    let mut b2 = vec![false; sdims[0] * sdims[1]];
    let mut nb2 = vec![false; sdims[0] * sdims[1]];

    for z in 1..(sdims[2] - 1) {
        let mut b_cnt = 0usize;
        for x in 0..sdims[0] {
            for y in 0..sdims[1] {
                let v = sub[(x * sdims[1] + y) * sdims[2] + z];
                let is_b = v >= 450.0;
                b2[x * sdims[1] + y] = is_b;
                nb2[x * sdims[1] + y] = v < 350.0;
                if is_b {
                    b_cnt += 1;
                }
            }
        }
        if b_cnt < 40 {
            continue;
        }
        let filled = binary_fill_holes_2d(&b2, sdims[0], sdims[1]);
        let mut holes = vec![false; sdims[0] * sdims[1]];
        let mut any_h = false;
        for i in 0..holes.len() {
            if filled[i] && nb2[i] {
                holes[i] = true;
                any_h = true;
            }
        }
        if !any_h {
            continue;
        }
        let (lab, n_lab) = label_2d(&holes, sdims[0], sdims[1]);
        let mut sx = vec![0.0f64; n_lab as usize + 1];
        let mut sy = vec![0.0f64; n_lab as usize + 1];
        let mut cnt = vec![0usize; n_lab as usize + 1];
        for x in 0..sdims[0] {
            for y in 0..sdims[1] {
                let l = lab[x * sdims[1] + y] as usize;
                if l > 0 {
                    sx[l] += x as f64;
                    sy[l] += y as f64;
                    cnt[l] += 1;
                }
            }
        }
        for lid in 1..=(n_lab as usize) {
            let area_mm2 = (cnt[lid] as f64) * sp[0] * sp[1];
            if (1.5..=22.0).contains(&area_mm2) {
                let cx = sx[lid] / (cnt[lid] as f64);
                let cy = sy[lid] / (cnt[lid] as f64);
                let pt_ijk = [lo[0] as f64 + cx, lo[1] as f64 + cy, (lo[2] + z) as f64];
                let pt_w = mat4_mul_pt(&affine, pt_ijk);
                let dist_prior = norm3(sub3(pt_w, target_w));
                let sc = (1.0 / (1.0 + dist_prior / 8.0)) * if area_mm2 <= 10.0 { 1.0 } else { 0.7 };
                if sc > best_score {
                    best_score = sc;
                    best_pt = Some(pt_w);
                }
            }
        }
    }
    best_pt.unwrap_or(target_w)
}

/// 3D 26-connected minimum-cost geodesic path hugging the inner bone surface from foramen spinosum -> pterion.
pub fn trace_proximal_mcf_trunk(
    vol: &dyn VolumeGrid,
    ainv: &Mat4,
    fs_world: Vec3,
    pterion_world: Vec3,
) -> Result<SegmentJson, String> {
    let sp = vol.spacing();
    let dims = vol.dims();
    let affine = vol.affine();
    let fs_vox = mat4_mul_pt(ainv, fs_world);
    let pt_vox = mat4_mul_pt(ainv, pterion_world);

    let pad = [
        (12.0 / sp[0]).ceil() as isize,
        (12.0 / sp[1]).ceil() as isize,
        (12.0 / sp[2]).ceil() as isize,
    ];
    let mut lo = [0usize; 3];
    let mut hi = [0usize; 3];
    for a in 0..3 {
        let mn = fs_vox[a].min(pt_vox[a]).floor() as isize;
        let mx = fs_vox[a].max(pt_vox[a]).ceil() as isize;
        lo[a] = (mn - pad[a]).max(0) as usize;
        hi[a] = ((mx + pad[a] + 1).max(0) as usize).min(dims[a]);
    }
    let sdims = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    let [sx, sy, sz] = sdims;
    let total = sx * sy * sz;

    let mut crop = vec![0.0f32; total];
    for x in 0..sx {
        for y in 0..sy {
            for z in 0..sz {
                crop[(x * sy + y) * sz + z] = vol.get_f32(lo[0] + x, lo[1] + y, lo[2] + z);
            }
        }
    }
    let sig_z = if sp[2] >= 1.5 { 0.0 } else { 0.5 };
    let sub = gaussian_filter_3d(&crop, sdims, [0.5, 0.5, sig_z]);

    let not_bone: Vec<bool> = sub.iter().map(|&v| v < 450.0).collect();
    let d_to_bone = edt_3d_aniso(&not_bone, sdims, sp);

    let cost: Vec<f64> = (0..total)
        .map(|i| {
            if !not_bone[i] {
                30.0
            } else {
                let enh = ((sub[i] as f64 - 60.0) / 200.0).clamp(0.0, 1.0);
                let dd = (d_to_bone[i] as f64 - 0.6).abs();
                (1.0 + 3.0 * dd * dd - 0.4 * enh).max(0.2)
            }
        })
        .collect();

    let s0 = [
        ((fs_vox[0] - lo[0] as f64).round() as isize).clamp(0, sx as isize - 1) as usize,
        ((fs_vox[1] - lo[1] as f64).round() as isize).clamp(0, sy as isize - 1) as usize,
        ((fs_vox[2] - lo[2] as f64).round() as isize).clamp(0, sz as isize - 1) as usize,
    ];
    let s1 = [
        ((pt_vox[0] - lo[0] as f64).round() as isize).clamp(0, sx as isize - 1) as usize,
        ((pt_vox[1] - lo[1] as f64).round() as isize).clamp(0, sy as isize - 1) as usize,
        ((pt_vox[2] - lo[2] as f64).round() as isize).clamp(0, sz as isize - 1) as usize,
    ];

    let idx3 = |x: usize, y: usize, z: usize| (x * sy + y) * sz + z;
    let start_id = idx3(s0[0], s0[1], s0[2]);
    let goal_id = idx3(s1[0], s1[1], s1[2]);

    let mut nbrs26: Vec<(isize, isize, isize, f64)> = Vec::with_capacity(26);
    for dx in -1isize..=1 {
        for dy in -1isize..=1 {
            for dz in -1isize..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let geom = ((dx * dx + dy * dy + dz * dz) as f64).sqrt();
                nbrs26.push((dx, dy, dz, geom));
            }
        }
    }

    let mut dist = vec![f64::INFINITY; total];
    let mut pred = vec![-1i32; total];
    let mut heap = BinaryHeap::with_capacity(total / 8);
    dist[start_id] = 0.0;
    heap.push(HeapItem {
        dist: 0.0,
        node: start_id as u32,
    });

    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        let uu = u as usize;
        if uu == goal_id {
            break;
        }
        if d > dist[uu] {
            continue;
        }
        let ux = (uu / (sy * sz)) as isize;
        let rem = uu % (sy * sz);
        let uy = (rem / sz) as isize;
        let uz = (rem % sz) as isize;
        let cu = cost[uu];

        for &(dx, dy, dz, geom) in &nbrs26 {
            let vx = ux + dx;
            let vy = uy + dy;
            let vz = uz + dz;
            if vx < 0
                || vx >= sx as isize
                || vy < 0
                || vy >= sy as isize
                || vz < 0
                || vz >= sz as isize
            {
                continue;
            }
            let vv = idx3(vx as usize, vy as usize, vz as usize);
            let nd = d + 0.5 * (cu + cost[vv]) * geom;
            if nd < dist[vv] {
                dist[vv] = nd;
                pred[vv] = u as i32;
                heap.push(HeapItem {
                    dist: nd,
                    node: vv as u32,
                });
            }
        }
    }

    if !dist[goal_id].is_finite() {
        return Err("3D MCF geodesic path failed to connect foramen spinosum to pterion".into());
    }

    let mut path_nodes = Vec::new();
    let mut cur = goal_id as i32;
    while cur >= 0 {
        let cu = cur as usize;
        let ux = cu / (sy * sz);
        let rem = cu % (sy * sz);
        let uy = rem / sz;
        let uz = rem % sz;
        path_nodes.push([
            (ux + lo[0]) as f64,
            (uy + lo[1]) as f64,
            (uz + lo[2]) as f64,
        ]);
        if cu == start_id {
            break;
        }
        cur = pred[cu];
    }
    path_nodes.reverse();

    let mut pts_w: Vec<Vec3> = path_nodes
        .iter()
        .map(|&ijk| mat4_mul_pt(&affine, ijk))
        .collect();
    if pts_w.is_empty() {
        pts_w.push(fs_world);
        pts_w.push(pterion_world);
    } else {
        pts_w[0] = fs_world;
        *pts_w.last_mut().unwrap() = pterion_world;
    }
    if pts_w.len() >= 6 {
        let m = pts_w.len();
        for axis in 0..3 {
            let col: Vec<f64> = pts_w.iter().map(|p| p[axis]).collect();
            let sm = gaussian_filter_1d_nearest(&col, 2.0);
            for k in 1..(m - 1) {
                pts_w[k][axis] = sm[k];
            }
        }
    }

    let mut d = Vec::with_capacity(pts_w.len());
    d.push(0.0f64);
    for w2 in pts_w.windows(2) {
        d.push(d.last().unwrap() + norm3(sub3(w2[1], w2[0])));
    }
    let length_mm = *d.last().unwrap();
    let n_out = ((length_mm / 1.5).round() as usize + 1).max(4);
    let xs_col: Vec<f64> = pts_w.iter().map(|p| p[0]).collect();
    let ys_col: Vec<f64> = pts_w.iter().map(|p| p[1]).collect();
    let zs_col: Vec<f64> = pts_w.iter().map(|p| p[2]).collect();

    let mut pts_res_w = Vec::with_capacity(n_out);
    for k in 0..n_out {
        if k == 0 {
            pts_res_w.push(pts_w[0]);
        } else if k + 1 == n_out {
            pts_res_w.push(*pts_w.last().unwrap());
        } else {
            let t = length_mm * (k as f64) / ((n_out - 1) as f64);
            pts_res_w.push([
                interp1d_clamped(t, &d, &xs_col),
                interp1d_clamped(t, &d, &ys_col),
                interp1d_clamped(t, &d, &zs_col),
            ]);
        }
    }

    let pts_vox: Vec<[f64; 3]> = pts_res_w
        .iter()
        .map(|&pw| {
            let pv = mat4_mul_pt(ainv, pw);
            [
                round_dec(pv[0], 100.0),
                round_dec(pv[1], 100.0),
                round_dec(pv[2], 100.0),
            ]
        })
        .collect();

    Ok(SegmentJson {
        name: "proximal trunk (foramen spinosum -> pterion)".to_string(),
        division: "proximal".to_string(),
        strahler_order: 9,
        downstream_mm: None,
        length_mm: round_dec(length_mm, 10.0),
        basis: "endocranial groove + MCF skull-base geodesic trunk".to_string(),
        points: pts_vox,
    })
}

/// Count exact 3D connected components among polyline endpoints (within `tol_vox` voxels).
pub fn verify_3d_connectivity(segments: &[SegmentJson], tol_vox: f64) -> usize {
    let n = segments.len();
    if n == 0 {
        return 0;
    }
    let ends: Vec<(Vec3, Vec3)> = segments
        .iter()
        .map(|s| (s.points[0], *s.points.last().unwrap()))
        .collect();
    let mut parent: Vec<usize> = (0..n).collect();

    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let d00 = norm3(sub3(ends[i].0, ends[j].0));
            let d01 = norm3(sub3(ends[i].0, ends[j].1));
            let d10 = norm3(sub3(ends[i].1, ends[j].0));
            let d11 = norm3(sub3(ends[i].1, ends[j].1));
            if d00.min(d01).min(d10).min(d11) <= tol_vox {
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }

    let mut roots = HashSet::new();
    for i in 0..n {
        roots.insert(find(&mut parent, i));
    }
    roots.len()
}

/// Rasterize connected segments into a 1 mm radius 3D uint8 volume (1=left, 2=right).
/// `fortran_order = false` writes C-order `(x * ny + y) * nz + z`;
/// `fortran_order = true` writes Fortran-order `(z * ny + y) * nx + x` (direct for `ctview` WASM).
pub fn rasterize_tube_mask(
    dims: [usize; 3],
    sp: [f64; 3],
    left_segs: &[SegmentJson],
    right_segs: &[SegmentJson],
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
) -> Vec<u8> {
    let [nx, ny, nz] = dims;
    let mut tube_vol = vec![0u8; nx * ny * nz];
    let sp_min = sp[0].min(sp[1]).min(sp[2]);
    let pad = [
        (3.0 / sp[0]).ceil() as isize,
        (3.0 / sp[1]).ceil() as isize,
        (3.0 / sp[2]).ceil() as isize,
    ];

    for (lid, segs) in [(left_id, left_segs), (right_id, right_segs)] {
        let mut seed_pts: Vec<[usize; 3]> = Vec::new();
        let mut lo = [nx, ny, nz];
        let mut hi = [0usize; 3];
        for s in segs {
            for w2 in s.points.windows(2) {
                let a = w2[0];
                let b = w2[1];
                let max_d = ((b[0] - a[0]).abs() * sp[0])
                    .max((b[1] - a[1]).abs() * sp[1])
                    .max((b[2] - a[2]).abs() * sp[2]);
                let n_steps = (max_d / (0.4 * sp_min)).ceil() as usize + 1;
                for k in 0..n_steps {
                    let t = if n_steps <= 1 {
                        0.0
                    } else {
                        (k as f64) / ((n_steps - 1) as f64)
                    };
                    let ix = (a[0] + t * (b[0] - a[0])).round() as isize;
                    let iy = (a[1] + t * (b[1] - a[1])).round() as isize;
                    let iz = (a[2] + t * (b[2] - a[2])).round() as isize;
                    if ix >= 0
                        && ix < nx as isize
                        && iy >= 0
                        && iy < ny as isize
                        && iz >= 0
                        && iz < nz as isize
                    {
                        let p = [ix as usize, iy as usize, iz as usize];
                        for axis in 0..3 {
                            if p[axis] < lo[axis] {
                                lo[axis] = p[axis];
                            }
                            if p[axis] > hi[axis] {
                                hi[axis] = p[axis];
                            }
                        }
                        seed_pts.push(p);
                    }
                }
            }
        }
        if seed_pts.is_empty() {
            continue;
        }
        let clo = [
            (lo[0] as isize - pad[0]).max(0) as usize,
            (lo[1] as isize - pad[1]).max(0) as usize,
            (lo[2] as isize - pad[2]).max(0) as usize,
        ];
        let chi = [
            ((hi[0] as isize + pad[0] + 1).max(0) as usize).min(nx),
            ((hi[1] as isize + pad[1] + 1).max(0) as usize).min(ny),
            ((hi[2] as isize + pad[2] + 1).max(0) as usize).min(nz),
        ];
        let cdims = [chi[0] - clo[0], chi[1] - clo[1], chi[2] - clo[2]];
        let mut not_seed = vec![true; cdims[0] * cdims[1] * cdims[2]];
        for p in seed_pts {
            let lx = p[0] - clo[0];
            let ly = p[1] - clo[1];
            let lz = p[2] - clo[2];
            not_seed[(lx * cdims[1] + ly) * cdims[2] + lz] = false;
        }
        let dist = edt_3d_aniso(&not_seed, cdims, sp);
        for lx in 0..cdims[0] {
            for ly in 0..cdims[1] {
                for lz in 0..cdims[2] {
                    if dist[(lx * cdims[1] + ly) * cdims[2] + lz] <= 1.0 {
                        let gx = clo[0] + lx;
                        let gy = clo[1] + ly;
                        let gz = clo[2] + lz;
                        let gi = if fortran_order {
                            (gz * ny + gy) * nx + gx
                        } else {
                            (gx * ny + gy) * nz + gz
                        };
                        if tube_vol[gi] == 0 {
                            tube_vol[gi] = lid;
                        }
                    }
                }
            }
        }
    }
    tube_vol
}
