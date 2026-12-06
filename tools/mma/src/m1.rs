//! Pure-Rust / WASM motor cortex (M1, precentral gyrus) segmentation for head CT / CTA.
//!
//! Pipeline (mirrors `tools/m1/prepare_m1_dataset.py` and `tools/m1/train_m1_unet.py`):
//!   1. `find_ic_box`      skull -> intracranial cavity -> canonical world box anchored at the vertex
//!   2. `sample_master`    area-averaged 2-channel 128x160x96 grid over that box (~1.15 mm)
//!   3. `Net`              a small 3D U-Net, stored as a flat op list with BatchNorm-folded FP16
//!                         weights (`M1U3` version 2); outputs class probabilities on the master grid
//!   4. `refine_m1_fullres` probabilities -> native-resolution mask that follows the sulci
//!
//! No ML runtime: the op list is interpreted by `Vm`, one op per `M1Session::step`, so the
//! browser stays responsive.

use crate::img::{binary_closing_3d, binary_fill_holes_2d, for_each_chunk_mut, gaussian_filter_3d, label_3d, trilinear_sample_c};
use crate::math::{mat4_inv_affine, mat4_mul_pt, median_f32, Mat4, Vec3};
use crate::tree::VolumeGrid;

pub const MASTER_DIMS: [usize; 3] = [128, 160, 96]; // (nx = L->R, ny = P->A, nz = I->S)
pub const BOX_PAD_MM: f64 = 6.0;
/// Cavity voxels this close to the vertex define the in-plane extent of the box.
pub const TOP_SLAB_MM: f64 = 80.0;
/// Unfilled slices between two filled parts of the cavity are closed up to this height ...
pub const BRIDGE_MAX_GAP_MM: f64 = 20.0;
/// ... and the closed cavity is used if its top is this much higher, or if the piece ended inside
/// the top slab and the closed one goes on this much lower.
pub const BRIDGE_MIN_RISE_MM: f64 = 6.0;
const TOP_CAP_MM: f64 = 4.0;
/// The box hangs from the highest piece of the cavity that is at least this share of the largest.
const PIECE_MIN_FRAC: f64 = 0.2;
/// The skull ring of each slice is looked for at this threshold ...
const BONE_HU: f32 = 450.0;
/// ... and at these in slices where it leaks (faint bone).
const FAINT_BONE_HU: [f32; 2] = [350.0, 250.0];
/// The k-th highest bone voxel (downsampled grid) marks the top of the skull.
const SKULL_TOP_K: usize = 50;
/// Cavity top further than this under the top of the bone: look for leaks.
const SKULL_GAP_OK_MM: f64 = 15.0;
/// A whole skull: the cavity begins at most this far under the top of the bone ...
pub const SKULL_GAP_MAX_MM: f64 = 30.0;
/// ... and holds at least this much within `TOP_SLAB_MM` of its top.
pub const SLAB_MIN_CM3: f64 = 150.0;
/// Box height as a fraction of its front-back extent.
pub const Z_FRAC: f64 = 0.62;
/// Typical median of a plain CT as measured by `brain_hu_shift`.
pub const BRAIN_REF_HU: f64 = 27.0;
const MAX_SUB: usize = 4;
const N_SLOTS: usize = 12;

/// Activation codes stored in `M1U3` op headers: 0 = linear, 1 = ReLU, 2 = LeakyReLU(0.1).
#[inline(always)]
fn apply_act(v: f32, act: u8) -> f32 {
    match act {
        1 => v.max(0.0),
        2 => v.max(0.1 * v),
        _ => v,
    }
}

/// Decode IEEE-754 half-precision float (f16) bits into `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits as u32) >> 10) & 0x1f;
    let mant = (bits as u32) & 0x03ff;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal f16 -> normal f32
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (((e + 127) as u32) << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

// --------------------------------------------------------------------------------------
// Weights: a flat op list
// --------------------------------------------------------------------------------------
pub enum Op {
    /// 3x3x3 convolution, padding 1 (+ activation: 0=none, 1=ReLU, 2=LeakyReLU(0.1))
    Conv { c_in: usize, c_out: usize, act: u8, w: Vec<f32>, b: Vec<f32> },
    /// 3x3x3 depthwise convolution, dilation 1, padding 1 (+ activation)
    Dw { c: usize, act: u8, w: Vec<f32>, b: Vec<f32> },
    /// 3x3x3 dilated depthwise convolution, dilation 2, padding 2 (+ activation)
    Dw2 { c: usize, act: u8, w: Vec<f32>, b: Vec<f32> },
    /// 5x5x5 depthwise convolution, padding 2 (+ activation)
    Dw5 { c: usize, act: u8, w: Vec<f32>, b: Vec<f32> },
    /// 1x1x1 convolution (+ activation)
    Pw { c_in: usize, c_out: usize, act: u8, w: Vec<f32>, b: Vec<f32> },
    /// 2x max pooling
    Pool,
    /// keep a copy of the current tensor in a slot
    Save(usize),
    /// 2x nearest upsample, then concatenate the slot's tensor behind it
    UpCat(usize),
    /// 2x trilinear upsample (align_corners=False), then concatenate the slot's tensor behind it
    UpCatTri(usize),
    /// add the slot's tensor (residual connection), with optional post-add activation
    Add { slot: usize, act: u8 },
    /// append three coordinate channels (x, y, z in -1..1)
    Coord,
    /// space-to-depth x2 / depth-to-space x2
    S2d,
    D2s,
    /// concatenate `[x, flip_x(x)]` along the channel dimension (bilateral hemisphere fusion)
    MirrorCat,
    /// Squeeze-and-Excitation: global avg pool -> fc1 -> act -> fc2 -> sigmoid -> scale
    Se { c: usize, mid: usize, act: u8, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32> },
    /// 3D Global Multi-Head Self-Attention: 6-feat coord pos -> Pre-LayerNorm -> QKV -> SDPA -> OutProj + Residual
    Mhsa {
        c: usize,
        n_heads: usize,
        pos_w: Vec<f32>,
        ln_w: Vec<f32>,
        ln_b: Vec<f32>,
        qkv_w: Vec<f32>,
        qkv_b: Vec<f32>,
        out_w: Vec<f32>,
        out_b: Vec<f32>,
    },
}

pub struct M1Weights {
    pub dims: [usize; 3],
    pub n_cls: usize,
    pub in_ch: usize,
    /// Bit 0 (`gm_ch`): append on-the-fly `[10, 50] HU` GM/WM/sulcal channel derived from ch0.
    pub gm_ch: bool,
    pub ops: Vec<Op>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> Result<usize, String> {
        let end = self.pos + 4;
        if end > self.bytes.len() {
            return Err("truncated M1 weights".into());
        }
        let v = u32::from_le_bytes(self.bytes[self.pos..end].try_into().unwrap());
        self.pos = end;
        Ok(v as usize)
    }

    fn tensor(&mut self, expected: usize) -> Result<Vec<f32>, String> {
        let len = self.u32()?;
        if len != expected {
            return Err(format!("M1 weight size mismatch: got {len}, expected {expected}"));
        }
        let end = self.pos + len * 2;
        if end > self.bytes.len() {
            return Err("truncated M1 weight payload".into());
        }
        let out = self.bytes[self.pos..end]
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        self.pos = end;
        Ok(out)
    }
}

impl M1Weights {
    /// Parse an `M1U3` version 2, 3, or 4 buffer (`train_m1_unet*.py::export_m1bin`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || &bytes[0..4] != b"M1U3" {
            return Err("invalid M1 weights header (expected M1U3)".into());
        }
        let mut r = Reader { bytes, pos: 4 };
        let ver = r.u32()?;
        if ver != 2 && ver != 3 && ver != 4 {
            return Err(format!("unsupported M1 weights version {ver}"));
        }
        let dims = [r.u32()?, r.u32()?, r.u32()?];
        let n_cls = r.u32()?;
        let n_ops = r.u32()?;
        let in_ch = if ver >= 3 { r.u32()? } else { 2 };
        let flags = if ver >= 4 { r.u32()? } else { 0 };
        let gm_ch = (flags & 1) != 0;
        let raw_ch = if gm_ch { in_ch.saturating_sub(1) } else { in_ch };
        let dims_ok = dims.iter().all(|&d| d >= 16 && d <= 256 && d % 16 == 0);
        if !dims_ok || n_cls < 3 || n_ops > 4096 || raw_ch < 2 || raw_ch > 16 {
            return Err(format!("unsupported M1 net: dims {dims:?}, {n_cls} classes, {in_ch} ch (gm={gm_ch}), {n_ops} ops"));
        }
        let mut ops = Vec::with_capacity(n_ops);
        for _ in 0..n_ops {
            let (code, a, b, act_raw) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
            if act_raw > 2 {
                return Err(format!("unknown M1 activation code {act_raw}"));
            }
            let act = act_raw as u8;
            ops.push(match code {
                1 => Op::Conv { c_in: a, c_out: b, act, w: r.tensor(a * b * 27)?, b: r.tensor(b)? },
                2 => Op::Dw { c: a, act, w: r.tensor(a * 27)?, b: r.tensor(a)? },
                3 => Op::Pw { c_in: a, c_out: b, act, w: r.tensor(a * b)?, b: r.tensor(b)? },
                4 => Op::Pool,
                5 | 6 | 7 | 14 if a >= N_SLOTS => return Err(format!("M1 op uses slot {a}")),
                5 => Op::Save(a),
                6 => Op::UpCat(a),
                7 => Op::Add { slot: a, act },
                8 => Op::Coord,
                9 => Op::S2d,
                10 => Op::D2s,
                11 => Op::Dw2 { c: a, act, w: r.tensor(a * 27)?, b: r.tensor(a)? },
                12 => Op::MirrorCat,
                13 => Op::Se {
                    c: a,
                    mid: b,
                    act,
                    w1: r.tensor(b * a)?,
                    b1: r.tensor(b)?,
                    w2: r.tensor(a * b)?,
                    b2: r.tensor(a)?,
                },
                14 => Op::UpCatTri(a),
                15 => {
                    if b == 0 || a % b != 0 {
                        return Err(format!("invalid MHSA channels={a} heads={b}"));
                    }
                    Op::Mhsa {
                        c: a,
                        n_heads: b,
                        pos_w: r.tensor(a * 6)?,
                        ln_w: r.tensor(a)?,
                        ln_b: r.tensor(a)?,
                        qkv_w: r.tensor(3 * a * a)?,
                        qkv_b: r.tensor(3 * a)?,
                        out_w: r.tensor(a * a)?,
                        out_b: r.tensor(a)?,
                    }
                }
                16 => Op::Dw5 { c: a, act, w: r.tensor(a * 125)?, b: r.tensor(a)? },
                _ => return Err(format!("unknown M1 op code {code}")),
            });
        }
        Ok(Self { dims, n_cls, in_ch, gm_ch, ops })
    }
}

// --------------------------------------------------------------------------------------
// Canonical box + master grid
// --------------------------------------------------------------------------------------
pub struct IcBox {
    pub lo_w: Vec3,
    pub hi_w: Vec3,
    /// HU subtracted before the brain window (contrast-enhanced scans are brighter).
    pub hu_shift: f32,
    /// Largest cross-section of the cavity within its top 4 mm, in cm2. A few cm2 under a
    /// vertex; most of a brain section when the scan stops lower.
    pub top_area_cm2: f64,
    /// The cavity was put together across slices whose skull ring leaked.
    pub bridged: bool,
    /// Some slices were filled at a lower bone threshold (the ring leaked at 450 HU).
    pub faint_bone: bool,
    /// Top of the skull bone minus top of the cavity, mm.
    pub skull_gap_mm: f64,
    /// Volume of the cavity within `TOP_SLAB_MM` of its top, cm3.
    pub slab_cm3: f64,
}

/// Above this `top_area_cm2` the scan does not reach the vertex, so the upper part of the motor
/// strip is not in the image. (The 298 ISLES'24 scans all reach the vertex and stay below 50;
/// a section through the brain further down is well above 100.)
pub const VERTEX_CUT_TOP_AREA_CM2: f64 = 90.0;

impl IcBox {
    pub fn vertex_cut(&self) -> bool {
        self.top_area_cm2 > VERTEX_CUT_TOP_AREA_CM2
    }
}

/// Median HU of the brain in the middle of the box, minus `BRAIN_REF_HU`
/// (same as `prepare_m1_dataset.py::brain_hu_shift`).
pub fn brain_hu_shift(vol: &dyn VolumeGrid, ainv: &Mat4, lo_w: Vec3, hi_w: Vec3) -> f32 {
    const N: [usize; 3] = [32, 40, 24];
    const FRAC: [(f64, f64); 3] = [(0.2, 0.8), (0.2, 0.8), (0.25, 0.85)];
    let wc = |a: usize, i: usize| {
        lo_w[a] + (FRAC[a].0 + (i as f64 + 0.5) / N[a] as f64 * (FRAC[a].1 - FRAC[a].0)) * (hi_w[a] - lo_w[a])
    };
    let mut vals = Vec::with_capacity(N[0] * N[1] * N[2]);
    for ix in 0..N[0] {
        for iy in 0..N[1] {
            for iz in 0..N[2] {
                let v = mat4_mul_pt(ainv, [wc(0, ix), wc(1, iy), wc(2, iz)]);
                let hu = vol.sample_trilinear(v[0], v[1], v[2], -1000.0);
                if hu > 0.0 && hu < 120.0 {
                    vals.push(hu);
                }
            }
        }
    }
    if vals.len() < 500 {
        return 0.0;
    }
    (median_f32(&mut vals) - BRAIN_REF_HU).clamp(-15.0, 70.0) as f32
}

/// Same steps as `prepare_m1_dataset.py::find_ic_box`.
pub fn find_ic_box(vol: &dyn VolumeGrid) -> Result<IcBox, String> {
    let sp = vol.spacing();
    let [nx, ny, nz] = vol.dims();
    let affine = vol.affine();
    // Every count and comparison below is kept off the values a regular slice spacing lands on
    // (0.501 instead of 0.5, 1e-3 slices, a quarter slice `q`): two programs that decode the
    // same header with slightly different rounding must still take the same decisions.
    let ds_xy = ((1.2 / sp[0].min(sp[1]) + 0.501).floor() as usize).max(1);
    let ds_z = ((1.2 / sp[2] + 0.501).floor() as usize).max(1);
    let (dnx, dny, dnz) = (nx.div_ceil(ds_xy), ny.div_ceil(ds_xy), nz.div_ceil(ds_z));
    let ddims = [dnx, dny, dnz];
    let n_ds = dnx * dny * dnz;

    let mut vd = vec![0.0f32; n_ds];
    for_each_chunk_mut(&mut vd, dny * dnz, |x, slab| {
        for y in 0..dny {
            for z in 0..dnz {
                slab[y * dnz + z] = vol.get_f32(x * ds_xy, y * ds_xy, z * ds_z);
            }
        }
    });
    let bone: Vec<bool> = vd.iter().map(|&v| v > BONE_HU).collect();
    let bone_cnt = bone.iter().filter(|&&b| b).count();
    if bone_cnt < 500 {
        return Err(format!("too little skull bone (>450 HU): {bone_cnt} voxels"));
    }
    let in_hu: Vec<bool> = vd.iter().map(|&v| v > -120.0 && v < 280.0).collect();
    let dz_ds = sp[2] * ds_z as f64;
    let q = 0.25 * dz_ds;
    let max_gap = ((BRIDGE_MAX_GAP_MM / dz_ds + 1e-3).floor() as usize).max(1);
    let n_slab = ((TOP_SLAB_MM / dz_ds - 1e-3).ceil() as usize).max(1);

    // soft tissue inside the closed bone ring of every slice -> (cavity, soft tissue)
    let ring_cavity = |bone: &[bool]| -> (Vec<bool>, Vec<bool>) {
        let bone_cl = binary_closing_3d(bone, ddims, 2);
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
        let soft: Vec<bool> = (0..n_ds).map(|i| !bone_cl[i] && in_hu[i]).collect();
        let cav: Vec<bool> = (0..n_ds).map(|i| filled[i] && soft[i]).collect();
        (cav, soft)
    };
    let slice_area = |mask: &[bool]| -> Vec<usize> {
        let mut a = vec![0usize; dnz];
        for col in mask.chunks_exact(dnz) {
            for z in 0..dnz {
                a[z] += col[z] as usize;
            }
        }
        a
    };

    let world = |x: usize, y: usize, z: usize| mat4_mul_pt(&affine, [(x * ds_xy) as f64, (y * ds_xy) as f64, (z * ds_z) as f64]);
    // Of the 6-connected pieces that hold at least PIECE_MIN_FRAC of the largest one's voxels,
    // the one that reaches highest: (labels, its id, its size, world z of its highest and lowest voxel)
    let top_piece = |mask: &[bool]| {
        let (lab, sizes) = label_3d(mask, ddims);
        let max_sz = sizes.iter().skip(1).copied().max()?;
        let big: Vec<bool> = sizes.iter().enumerate().map(|(id, &sz)| id > 0 && sz as f64 >= PIECE_MIN_FRAC * max_sz as f64).collect();
        let mut tops = vec![f64::NEG_INFINITY; sizes.len()];
        let mut bots = vec![f64::INFINITY; sizes.len()];
        for x in 0..dnx {
            for y in 0..dny {
                for z in 0..dnz {
                    let id = lab[(x * dny + y) * dnz + z] as usize;
                    if big[id] {
                        let w = world(x, y, z)[2];
                        tops[id] = tops[id].max(w);
                        bots[id] = bots[id].min(w);
                    }
                }
            }
        }
        let mut best = 0usize; // ties: the larger piece, then the first one
        for id in 1..sizes.len() {
            if big[id] && (best == 0 || tops[id] > tops[best] || (tops[id] == tops[best] && sizes[id] > sizes[best])) {
                best = id;
            }
        }
        Some((lab, best as u32, sizes[best], tops[best], bots[best]))
    };
    // The piece of the cavity the box hangs from: (labels, id, size, top z, bridged).
    // A slice whose skull ring leaks is not filled at all, which cuts the cavity into slabs.
    // Close such gaps along z, and take the result if it reaches clearly higher, or if the
    // piece ended inside the slab the box is measured on and now goes on below.
    let hang = |cav: &[bool], soft: &[bool]| {
        let (mut lab, mut best_id, mut best_sz, mut z_top, z_bot) = top_piece(cav)?;
        let mut bridged = false;
        let mut closed = cav.to_vec();
        let mut any_extra = false;
        let mut above = vec![usize::MAX; dnz];
        for x in 0..dnx {
            for y in 0..dny {
                let col = (x * dny + y) * dnz;
                let mut next = usize::MAX; // next cavity voxel at or above z
                for z in (0..dnz).rev() {
                    if cav[col + z] {
                        next = z;
                    }
                    above[z] = next;
                }
                let mut last: Option<usize> = None; // last cavity voxel at or below z
                for z in 0..dnz {
                    if cav[col + z] {
                        last = Some(z);
                    } else if let (Some(b), true) = (last, above[z] != usize::MAX) {
                        if soft[col + z] && above[z] - b - 1 <= max_gap {
                            closed[col + z] = true;
                            any_extra = true;
                        }
                    }
                }
            }
        }
        if any_extra {
            if let Some((lab2, id2, sz2, z_top2, z_bot2)) = top_piece(&closed) {
                if z_top2 > z_top + BRIDGE_MIN_RISE_MM - q
                    || (z_top2 > z_top - q && z_top - z_bot < TOP_SLAB_MM - q && z_bot2 < z_bot - BRIDGE_MIN_RISE_MM + q)
                {
                    lab = lab2;
                    best_id = id2;
                    best_sz = sz2;
                    z_top = z_top2;
                    bridged = true;
                }
            }
        }
        Some((lab, best_id, best_sz, z_top, bridged))
    };

    // top of the skull: the k-th highest bone voxel
    let mut zb: Vec<f64> = Vec::with_capacity(bone_cnt);
    for x in 0..dnx {
        for y in 0..dny {
            for z in 0..dnz {
                if bone[(x * dny + y) * dnz + z] {
                    zb.push(world(x, y, z)[2]);
                }
            }
        }
    }
    let k = SKULL_TOP_K.min(zb.len());
    let skull_top = *zb.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a)).1;

    // Does the cavity end well under the top of the bone, or does a slice within TOP_SLAB_MM
    // of its top hold less than half of what the slice above it holds?
    let leaky = |cav: &[bool], lab: &[u32], id: u32, z_top: f64| -> bool {
        if skull_top - z_top > SKULL_GAP_OK_MM + q {
            return true;
        }
        let area = slice_area(cav);
        let mut k_top = 0usize;
        for col in lab.chunks_exact(dnz) {
            for z in (k_top + 1..dnz).rev() {
                if col[z] == id {
                    k_top = z;
                    break;
                }
            }
        }
        let k_lo = (k_top + 1).saturating_sub(n_slab);
        (k_lo..k_top).any(|k| 2 * area[k] < area[k + 1])
    };

    let (mut cav, mut soft) = ring_cavity(&bone);
    let mut got = hang(&cav, &soft);
    // Faint bone (old age, thick slices, soft kernels): where the ring leaks at 450 HU it is
    // often closed at a lower threshold. Only looked at when the cavity shows a leak, and a
    // slice is only replaced when the lower threshold fills more than twice as much of it.
    let mut faint_bone = false;
    let look = match &got {
        None => true,
        Some((lab, id, _, z_top, _)) => leaky(&cav, lab, *id, *z_top),
    };
    if look {
        for &thr in FAINT_BONE_HU.iter() {
            let bone_t: Vec<bool> = vd.iter().map(|&v| v > thr).collect();
            let (cav_t, soft_t) = ring_cavity(&bone_t);
            let (a0, a1) = (slice_area(&cav), slice_area(&cav_t));
            for z in 0..dnz {
                if a1[z] > 2 * a0[z] {
                    for i in (z..n_ds).step_by(dnz) {
                        cav[i] = cav_t[i];
                        soft[i] = soft_t[i];
                    }
                    faint_bone = true;
                }
            }
        }
        if faint_bone {
            got = hang(&cav, &soft);
        }
    }
    let (lab, best_id, best_sz, z_top, bridged) = got.ok_or("no intracranial cavity found")?;
    if best_sz < 200 {
        return Err(format!("intracranial cavity too small: {best_sz} voxels"));
    }

    // How wide the cavity still is where it ends: near 0 under a vertex, most of a brain
    // section when the scan stops lower.
    let mut per_slice = vec![0usize; dnz];
    for x in 0..dnx {
        for y in 0..dny {
            let col = (x * dny + y) * dnz;
            for z in 0..dnz {
                if lab[col + z] == best_id {
                    per_slice[z] += 1;
                }
            }
        }
    }
    let k_top = (0..dnz).rev().find(|&z| per_slice[z] > 0).unwrap_or(0);
    let n_cap = ((TOP_CAP_MM / dz_ds - 1e-3).ceil() as usize).max(1);
    let top_cnt = per_slice[(k_top + 1).saturating_sub(n_cap)..=k_top].iter().copied().max().unwrap_or(0);
    let top_area_cm2 = top_cnt as f64 * (sp[0] * ds_xy as f64) * (sp[1] * ds_xy as f64) / 100.0;

    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let mut slab_cnt = 0usize;
    for x in 0..dnx {
        for y in 0..dny {
            for z in 0..dnz {
                if lab[(x * dny + y) * dnz + z] == best_id {
                    let w = world(x, y, z);
                    if w[2] >= z_top - TOP_SLAB_MM - q {
                        slab_cnt += 1;
                        for a in 0..2 {
                            lo[a] = lo[a].min(w[a]);
                            hi[a] = hi[a].max(w[a]);
                        }
                    }
                }
            }
        }
    }

    // Is this the inside of a whole skull? It must begin right under the top of the bone and
    // fill the slab below its top; a large bone defect (craniectomy) breaks one or the other,
    // and the box would then hang from some pocket elsewhere in the head.
    let skull_gap_mm = skull_top - z_top;
    let slab_cm3 = slab_cnt as f64 * (sp[0] * ds_xy as f64) * (sp[1] * ds_xy as f64) * dz_ds / 1000.0;
    if skull_gap_mm > SKULL_GAP_MAX_MM + q || slab_cm3 < SLAB_MIN_CM3 {
        return Err(format!(
            "the inside of the skull was not found: the closed space begins {skull_gap_mm:.0} mm under the top of the bone and holds {slab_cm3:.0} cm3 (large bone defect, or not a head CT?)"
        ));
    }

    let hi_w = [hi[0] + BOX_PAD_MM, hi[1] + BOX_PAD_MM, z_top + BOX_PAD_MM];
    let lo_y = lo[1] - BOX_PAD_MM;
    let lo_w = [lo[0] - BOX_PAD_MM, lo_y, hi_w[2] - Z_FRAC * (hi_w[1] - lo_y)];
    let hu_shift = brain_hu_shift(vol, &mat4_inv_affine(&affine)?, lo_w, hi_w);
    Ok(IcBox { lo_w, hi_w, hu_shift, top_area_cm2, bridged, faint_bone, skull_gap_mm, slab_cm3 })
}

/// Sub-samples per master voxel and axis (same rule as `prepare_m1_dataset.py::sub_counts`).
pub fn master_sub_counts(sp: [f64; 3], ic: &IcBox) -> [usize; 3] {
    let mut k = [1usize; 3];
    for a in 0..3 {
        let mv = (ic.hi_w[a] - ic.lo_w[a]) / MASTER_DIMS[a] as f64;
        k[a] = ((mv / sp[a] - 1e-6).ceil().max(1.0) as usize).min(MAX_SUB);
    }
    k
}

/// Area-averaged master grid matching `w.in_ch` and optional `w.gm_ch` flag.
/// When `w.gm_ch` is set, appends the sharp `[10, 50] HU` GM/WM/sulcal channel derived directly from ch0.
pub fn sample_master_for_weights<V: VolumeGrid + ?Sized>(vol: &V, ic: &IcBox, w: &M1Weights) -> Result<Vec<f32>, String> {
    let raw_ch = if w.gm_ch { w.in_ch - 1 } else { w.in_ch };
    let mut out = sample_master_ch(vol, ic, raw_ch)?;
    if w.gm_ch {
        let n_vox = MASTER_DIMS[0] * MASTER_DIMS[1] * MASTER_DIMS[2];
        out.reserve(n_vox);
        for i in 0..n_vox {
            let gm = ((out[i] * 80.0 - 10.0) * (1.0 / 40.0)).clamp(0.0, 1.0);
            out.push(gm);
        }
    }
    Ok(out)
}

/// Area-averaged master grid `[2, 128, 160, 96]` (C order) for legacy 2-channel callers.
pub fn sample_master<V: VolumeGrid + ?Sized>(vol: &V, ic: &IcBox) -> Result<Vec<f32>, String> {
    sample_master_ch(vol, ic, 2)
}

/// Area-averaged master grid `[in_ch, 128, 160, 96]` (C order):
///   ch0: brain window 0..80 HU (shifted by `ic.hu_shift`)
///   ch1: wide window -50..250 HU
///   ch2 (when `in_ch == 3`): bone/vessel window 100..1200 HU (separates CTA vessels from skull bone)
pub fn sample_master_ch<V: VolumeGrid + ?Sized>(vol: &V, ic: &IcBox, in_ch: usize) -> Result<Vec<f32>, String> {
    if in_ch != 2 && in_ch != 3 {
        return Err(format!("unsupported master channels: {in_ch}"));
    }
    let [nx, ny, nz] = MASTER_DIMS;
    let n_vox = nx * ny * nz;
    let ainv = mat4_inv_affine(&vol.affine())?;
    let k = master_sub_counts(vol.spacing(), ic);
    let span = [ic.hi_w[0] - ic.lo_w[0], ic.hi_w[1] - ic.lo_w[1], ic.hi_w[2] - ic.lo_w[2]];
    let inv_n = 1.0 / (k[0] * k[1] * k[2]) as f32;
    let step_z = span[2] / (MASTER_DIMS[2] * k[2]) as f64;
    let dvz_x = ainv[0][2] * step_z;
    let dvz_y = ainv[1][2] * step_z;
    let dvz_z = ainv[2][2] * step_z;
    let wc = |a: usize, i: usize, j: usize| {
        ic.lo_w[a] + (i as f64 + (j as f64 + 0.5) / k[a] as f64) / MASTER_DIMS[a] as f64 * span[a]
    };

    let yz = ny * nz;
    let slabs = crate::img::map_range(nx, |ix| {
        let mut s0 = vec![0.0f32; yz];
        let mut s1 = vec![0.0f32; yz];
        let mut s2 = if in_ch == 3 { vec![0.0f32; yz] } else { Vec::new() };
        for iy in 0..ny {
            let row = iy * nz;
            for iz in 0..nz {
                let wz0 = wc(2, iz, 0);
                let (mut a0, mut a1, mut a2) = (0.0f32, 0.0f32, 0.0f32);
                for jx in 0..k[0] {
                    let wx = wc(0, ix, jx);
                    let bx = ainv[0][0] * wx + ainv[0][3];
                    let by = ainv[1][0] * wx + ainv[1][3];
                    let bz = ainv[2][0] * wx + ainv[2][3];
                    for jy in 0..k[1] {
                        let wy = wc(1, iy, jy);
                        let mut vx = bx + ainv[0][1] * wy + ainv[0][2] * wz0;
                        let mut vy = by + ainv[1][1] * wy + ainv[1][2] * wz0;
                        let mut vz = bz + ainv[2][1] * wy + ainv[2][2] * wz0;
                        for _ in 0..k[2] {
                            let hu = vol.sample_trilinear(vx, vy, vz, -1000.0);
                            a0 += (hu - ic.hu_shift).clamp(0.0, 80.0) * (1.0 / 80.0);
                            a1 += (hu.clamp(-50.0, 250.0) + 50.0) * (1.0 / 300.0);
                            if in_ch == 3 {
                                a2 += (hu - 100.0).clamp(0.0, 1100.0) * (1.0 / 1100.0);
                            }
                            vx += dvz_x;
                            vy += dvz_y;
                            vz += dvz_z;
                        }
                    }
                }
                s0[row + iz] = a0 * inv_n;
                s1[row + iz] = a1 * inv_n;
                if in_ch == 3 {
                    s2[row + iz] = a2 * inv_n;
                }
            }
        }
        (s0, s1, s2)
    });
    let mut out = vec![0.0f32; n_vox * in_ch];
    for (ix, (s0, s1, s2)) in slabs.into_iter().enumerate() {
        out[ix * yz..(ix + 1) * yz].copy_from_slice(&s0);
        out[n_vox + ix * yz..n_vox + (ix + 1) * yz].copy_from_slice(&s1);
        if in_ch == 3 {
            out[2 * n_vox + ix * yz..2 * n_vox + (ix + 1) * yz].copy_from_slice(&s2);
        }
    }
    Ok(out)
}

// --------------------------------------------------------------------------------------
// Network ops on C-order tensors `[C, X, Y, Z]`
// --------------------------------------------------------------------------------------
pub struct Tensor {
    pub c: usize,
    pub dims: [usize; 3],
    pub data: Vec<f32>,
}

impl Tensor {
    fn vol(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }
}

/// Packed L1-resident 4x16 SGEMM micro-kernel:
/// Computes `out_panel[r][0..16] += A[r, k0..k0+klen] @ B_pack[0..klen, 0..16]` for 4 rows at once.
/// Because `B_pack` is contiguous `[klen, 16]` (<= 32 KB, 100% L1-resident) with fixed stride 16,
/// LLVM eliminates all bounds checks and emits pure packed NEON / AVX2 / AVX-512 / WASM SIMD128 FMA.
#[inline(always)]
fn sgemm_4x16_kchunk(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    b_pack: &[f32], // [klen * 16]
    acc0: &mut [f32; 16],
    acc1: &mut [f32; 16],
    acc2: &mut [f32; 16],
    acc3: &mut [f32; 16],
) {
    let klen = a0.len();
    debug_assert_eq!(a1.len(), klen);
    debug_assert_eq!(a2.len(), klen);
    debug_assert_eq!(a3.len(), klen);
    debug_assert!(b_pack.len() >= klen * 16);
    for (kk, br_sl) in b_pack[..klen * 16].chunks_exact(16).enumerate() {
        let v0 = a0[kk];
        let v1 = a1[kk];
        let v2 = a2[kk];
        let v3 = a3[kk];
        let br: &[f32; 16] = br_sl.try_into().unwrap();
        for j in 0..16 {
            let bv = br[j];
            acc0[j] += v0 * bv;
            acc1[j] += v1 * bv;
            acc2[j] += v2 * bv;
            acc3[j] += v3 * bv;
        }
    }
}


/// Multiply all `c_out` rows of `w [c_out, k_dim]` by a single L1-packed `[k_dim, 16]` panel `b_pack`,
/// writing columns `col_off..col_off+rem` into row-major `dst [c_out, dst_stride]`.
/// `out_p` is a caller-reused scratch buffer of length `>= c_out * 16` (used when `k_dim > 640`),
/// avoiding thousands of inner-loop heap allocations per forward pass.
#[inline]
fn gemm_all_oc_panel16(
    w: &[f32],       // [c_out, k_dim]
    b_pack: &[f32],  // [k_dim, 16]
    bias: &[f32],    // [c_out]
    dst: &mut [f32], // [c_out, dst_stride]
    out_p: &mut [f32],
    c_out: usize,
    k_dim: usize,
    dst_stride: usize,
    col_off: usize,
    rem: usize,
    act: u8,
) {
    const KC: usize = 256;
    if k_dim <= 640 {
        // Entire b_pack <= 40 KB: single L1 pass over k_dim!
        let mut oc = 0usize;
        while oc + 4 <= c_out {
            let mut acc0 = [bias[oc]; 16];
            let mut acc1 = [bias[oc + 1]; 16];
            let mut acc2 = [bias[oc + 2]; 16];
            let mut acc3 = [bias[oc + 3]; 16];
            sgemm_4x16_kchunk(
                &w[oc * k_dim..(oc + 1) * k_dim],
                &w[(oc + 1) * k_dim..(oc + 2) * k_dim],
                &w[(oc + 2) * k_dim..(oc + 3) * k_dim],
                &w[(oc + 3) * k_dim..(oc + 4) * k_dim],
                b_pack,
                &mut acc0,
                &mut acc1,
                &mut acc2,
                &mut acc3,
            );
            let d0 = oc * dst_stride + col_off;
            let d1 = (oc + 1) * dst_stride + col_off;
            let d2 = (oc + 2) * dst_stride + col_off;
            let d3 = (oc + 3) * dst_stride + col_off;
            match act {
                1 => {
                    for j in 0..rem {
                        dst[d0 + j] = acc0[j].max(0.0);
                        dst[d1 + j] = acc1[j].max(0.0);
                        dst[d2 + j] = acc2[j].max(0.0);
                        dst[d3 + j] = acc3[j].max(0.0);
                    }
                }
                2 => {
                    for j in 0..rem {
                        dst[d0 + j] = acc0[j].max(0.1 * acc0[j]);
                        dst[d1 + j] = acc1[j].max(0.1 * acc1[j]);
                        dst[d2 + j] = acc2[j].max(0.1 * acc2[j]);
                        dst[d3 + j] = acc3[j].max(0.1 * acc3[j]);
                    }
                }
                _ => {
                    dst[d0..d0 + rem].copy_from_slice(&acc0[..rem]);
                    dst[d1..d1 + rem].copy_from_slice(&acc1[..rem]);
                    dst[d2..d2 + rem].copy_from_slice(&acc2[..rem]);
                    dst[d3..d3 + rem].copy_from_slice(&acc3[..rem]);
                }
            }
            oc += 4;
        }
        while oc < c_out {
            let mut acc = [bias[oc]; 16];
            let ar = &w[oc * k_dim..(oc + 1) * k_dim];
            for (kk, br_sl) in b_pack[..k_dim * 16].chunks_exact(16).enumerate() {
                let v = ar[kk];
                let br: &[f32; 16] = br_sl.try_into().unwrap();
                for j in 0..16 {
                    acc[j] += v * br[j];
                }
            }
            let d0 = oc * dst_stride + col_off;
            match act {
                1 => for j in 0..rem { dst[d0 + j] = acc[j].max(0.0); },
                2 => for j in 0..rem { dst[d0 + j] = acc[j].max(0.1 * acc[j]); },
                _ => dst[d0..d0 + rem].copy_from_slice(&acc[..rem]),
            }
            oc += 1;
        }
    } else {
        // Large k_dim (e.g. L1..L4 1512..6912): K-block by KC=256 so each b_chunk is 16 KB (L1-hot)
        // and caller-reused out_p [c_out, 16] (<= 16 KB) stays L1-hot across all k-blocks!
        for oc in 0..c_out {
            out_p[oc * 16..(oc + 1) * 16].fill(bias[oc]);
        }
        let mut k0 = 0usize;
        while k0 < k_dim {
            let k1 = (k0 + KC).min(k_dim);
            let b_sub = &b_pack[k0 * 16..k1 * 16];
            let mut oc = 0usize;
            while oc + 4 <= c_out {
                let mut acc0: [f32; 16] = out_p[oc * 16..(oc + 1) * 16].try_into().unwrap();
                let mut acc1: [f32; 16] = out_p[(oc + 1) * 16..(oc + 2) * 16].try_into().unwrap();
                let mut acc2: [f32; 16] = out_p[(oc + 2) * 16..(oc + 3) * 16].try_into().unwrap();
                let mut acc3: [f32; 16] = out_p[(oc + 3) * 16..(oc + 4) * 16].try_into().unwrap();
                sgemm_4x16_kchunk(
                    &w[oc * k_dim + k0..oc * k_dim + k1],
                    &w[(oc + 1) * k_dim + k0..(oc + 1) * k_dim + k1],
                    &w[(oc + 2) * k_dim + k0..(oc + 2) * k_dim + k1],
                    &w[(oc + 3) * k_dim + k0..(oc + 3) * k_dim + k1],
                    b_sub,
                    &mut acc0,
                    &mut acc1,
                    &mut acc2,
                    &mut acc3,
                );
                out_p[oc * 16..(oc + 1) * 16].copy_from_slice(&acc0);
                out_p[(oc + 1) * 16..(oc + 2) * 16].copy_from_slice(&acc1);
                out_p[(oc + 2) * 16..(oc + 3) * 16].copy_from_slice(&acc2);
                out_p[(oc + 3) * 16..(oc + 4) * 16].copy_from_slice(&acc3);
                oc += 4;
            }
            while oc < c_out {
                let mut acc: [f32; 16] = out_p[oc * 16..(oc + 1) * 16].try_into().unwrap();
                let ar = &w[oc * k_dim + k0..oc * k_dim + k1];
                for (kk, br_sl) in b_sub.chunks_exact(16).enumerate() {
                    let v = ar[kk];
                    let br: &[f32; 16] = br_sl.try_into().unwrap();
                    for j in 0..16 {
                        acc[j] += v * br[j];
                    }
                }
                out_p[oc * 16..(oc + 1) * 16].copy_from_slice(&acc);
                oc += 1;
            }
            k0 = k1;
        }
        for oc in 0..c_out {
            let d0 = oc * dst_stride + col_off;
            let s0 = &out_p[oc * 16..oc * 16 + rem];
            match act {
                1 => for j in 0..rem { dst[d0 + j] = s0[j].max(0.0); },
                2 => for j in 0..rem { dst[d0 + j] = s0[j].max(0.1 * s0[j]); },
                _ => dst[d0..d0 + rem].copy_from_slice(s0),
            }
        }
    }
}


/// Fast 3x3x3 L1-resident panel-packed SGEMM full convolution.
/// Packs 16 contiguous spatial voxels at a time into a <=32 KB L1 buffer and multiplies all
/// `c_out` channels via 4x16 register-blocked FMA — zero DRAM thrashing, zero `unsafe`.
fn conv3_full(src: &Tensor, c_out: usize, w: &[f32], b: &[f32], act: u8) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let yz = ny * nz;
    let vol = nx * yz;
    let c_in = src.c;
    let k_dim = c_in * 27;

    // Small spatial volumes (e.g. bottleneck 8x10x6 = 480 = 30 panels of 16):
    // parallelize directly over 16-voxel panels with K-blocked L1-resident SGEMM!
    if vol <= 2048 {
        let n_panels = (vol + 15) / 16;
        let panel_outs = crate::img::map_range(n_panels, |p| {
            let col0 = p * 16;
            let rem = (vol - col0).min(16);
            let mut b_pack = vec![0.0f32; k_dim * 16];
            for j in 0..rem {
                let idx = col0 + j;
                let x = idx / yz;
                let rem_yz = idx - x * yz;
                let y = rem_yz / nz;
                let z = rem_yz - y * nz;
                for ic in 0..c_in {
                    let inp = &src.data[ic * vol..(ic + 1) * vol];
                    let k_ic = ic * 27;
                    for dx in 0..3usize {
                        if (dx == 0 && x == 0) || (dx == 2 && x + 1 == nx) { continue; }
                        let sx = (x + dx - 1) * yz;
                        for dy in 0..3usize {
                            if (dy == 0 && y == 0) || (dy == 2 && y + 1 == ny) { continue; }
                            let sxy = sx + (y + dy - 1) * nz;
                            let k_base = k_ic + (dx * 3 + dy) * 3;
                            if z > 0 {
                                b_pack[k_base * 16 + j] = inp[sxy + z - 1];
                            }
                            b_pack[(k_base + 1) * 16 + j] = inp[sxy + z];
                            if z + 1 < nz {
                                b_pack[(k_base + 2) * 16 + j] = inp[sxy + z + 1];
                            }
                        }
                    }
                }
            }
            let mut out_p = vec![0.0f32; c_out * rem];
            let mut scratch = if k_dim > 640 { vec![0.0f32; c_out * 16] } else { Vec::new() };
            gemm_all_oc_panel16(w, &b_pack, b, &mut out_p, &mut scratch, c_out, k_dim, rem, 0, rem, act);
            out_p
        });
        let mut data = vec![0.0f32; c_out * vol];
        for (p, out_p) in panel_outs.into_iter().enumerate() {
            let col0 = p * 16;
            let rem = (vol - col0).min(16);
            for oc in 0..c_out {
                data[oc * vol + col0..oc * vol + col0 + rem]
                    .copy_from_slice(&out_p[oc * rem..(oc + 1) * rem]);
            }
        }
        return Tensor { c: c_out, dims: src.dims, data };
    }

    // Large spatial volumes (e.g. stem 64x80x48, nz=48=3x16):
    // Parallelize across X-slabs; inside each slab reuse ONE 32 KB L1-resident b_pack[k_dim, 16]!
    let slab_outs = crate::img::map_range(nx, |x| {
        let mut b_pack = vec![0.0f32; k_dim * 16];
        let mut scratch = if k_dim > 640 { vec![0.0f32; c_out * 16] } else { Vec::new() };
        let mut out_x = vec![0.0f32; c_out * yz];
        for y in 0..ny {
            let mut z0 = 0usize;
            while z0 < nz {
                let rem = (nz - z0).min(16);
                let col_off = y * nz + z0;
                for ic in 0..c_in {
                    let inp = &src.data[ic * vol..(ic + 1) * vol];
                    let k_ic = ic * 27;
                    for dx in 0..3usize {
                        let valid_x = !((dx == 0 && x == 0) || (dx == 2 && x + 1 == nx));
                        let sx = if valid_x { (x + dx - 1) * yz } else { 0 };
                        for dy in 0..3usize {
                            let valid_xy = valid_x && !((dy == 0 && y == 0) || (dy == 2 && y + 1 == ny));
                            let k_base = k_ic + (dx * 3 + dy) * 3;
                            if !valid_xy {
                                b_pack[k_base * 16..(k_base + 3) * 16].fill(0.0);
                                continue;
                            }
                            let sxy = sx + (y + dy - 1) * nz;
                            // dz = 0 (z - 1)
                            {
                                let dst = &mut b_pack[k_base * 16..(k_base + 1) * 16];
                                if z0 == 0 {
                                    dst[0] = 0.0;
                                    if rem > 1 {
                                        dst[1..rem].copy_from_slice(&inp[sxy..sxy + rem - 1]);
                                    }
                                } else {
                                    dst[..rem].copy_from_slice(&inp[sxy + z0 - 1..sxy + z0 - 1 + rem]);
                                }
                                if rem < 16 { dst[rem..16].fill(0.0); }
                            }
                            // dz = 1 (z)
                            {
                                let dst = &mut b_pack[(k_base + 1) * 16..(k_base + 2) * 16];
                                dst[..rem].copy_from_slice(&inp[sxy + z0..sxy + z0 + rem]);
                                if rem < 16 { dst[rem..16].fill(0.0); }
                            }
                            // dz = 2 (z + 1)
                            {
                                let dst = &mut b_pack[(k_base + 2) * 16..(k_base + 3) * 16];
                                if z0 + rem == nz {
                                    if rem > 1 {
                                        dst[..rem - 1].copy_from_slice(&inp[sxy + z0 + 1..sxy + nz]);
                                    }
                                    dst[rem - 1] = 0.0;
                                } else {
                                    dst[..rem].copy_from_slice(&inp[sxy + z0 + 1..sxy + z0 + 1 + rem]);
                                }
                                if rem < 16 { dst[rem..16].fill(0.0); }
                            }
                        }
                    }
                }
                gemm_all_oc_panel16(w, &b_pack, b, &mut out_x, &mut scratch, c_out, k_dim, yz, col_off, rem, act);
                z0 += 16;
            }
        }
        out_x
    });

    let mut data = vec![0.0f32; c_out * vol];
    for (x, out_x) in slab_outs.into_iter().enumerate() {
        for oc in 0..c_out {
            let dst = oc * vol + x * yz;
            data[dst..dst + yz].copy_from_slice(&out_x[oc * yz..(oc + 1) * yz]);
        }
    }
    Tensor { c: c_out, dims: src.dims, data }
}

/// Single-write-pass 3x3x3 depthwise convolution with L1-hot Z-row accumulation + fused activation.
/// Supports `dil = 1` (pad 1) and `dil = 2` (pad 2, 5x5x5 RF at identical 27 MACs/voxel!).
fn conv3_dw(src: &Tensor, w: &[f32], b: &[f32], act: u8, dil: usize) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let yz = ny * nz;
    let vol = nx * yz;
    let mut data = vec![0.0f32; src.c * vol];
    for_each_chunk_mut(&mut data, vol, |ch, dst| {
        let inp = &src.data[ch * vol..(ch + 1) * vol];
        let kw = &w[ch * 27..(ch + 1) * 27];
        let bias = b[ch];
        let mut row_acc = vec![0.0f32; nz];
        for x in 0..nx {
            let xbase = x * yz;
            for y in 0..ny {
                row_acc.fill(bias);
                for dx in 0..3usize {
                    let ix = x as isize + (dx as isize - 1) * dil as isize;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let sx = ix as usize * yz;
                    for dy in 0..3usize {
                        let iy = y as isize + (dy as isize - 1) * dil as isize;
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        let kbase = (dx * 3 + dy) * 3;
                        let (k0, k1, k2) = (kw[kbase], kw[kbase + 1], kw[kbase + 2]);
                        let s_row = &inp[sx + iy as usize * nz..sx + (iy as usize + 1) * nz];
                        if dil == 1 {
                            if nz >= 2 {
                                row_acc[0] += k1 * s_row[0] + k2 * s_row[1];
                                let n_mid = nz - 2;
                                let acc = &mut row_acc[1..1 + n_mid];
                                let s0 = &s_row[0..n_mid];
                                let s1 = &s_row[1..1 + n_mid];
                                let s2 = &s_row[2..2 + n_mid];
                                for z in 0..n_mid {
                                    acc[z] += k0 * s0[z] + k1 * s1[z] + k2 * s2[z];
                                }
                                row_acc[nz - 1] += k0 * s_row[nz - 2] + k1 * s_row[nz - 1];
                            } else if nz == 1 {
                                row_acc[0] += k1 * s_row[0];
                            }
                        } else if nz >= 2 * dil {
                            for z in 0..dil {
                                row_acc[z] += k1 * s_row[z] + k2 * s_row[z + dil];
                            }
                            let n_mid = nz - 2 * dil;
                            let acc = &mut row_acc[dil..dil + n_mid];
                            let s0 = &s_row[0..n_mid];
                            let s1 = &s_row[dil..dil + n_mid];
                            let s2 = &s_row[2 * dil..2 * dil + n_mid];
                            for z in 0..n_mid {
                                acc[z] += k0 * s0[z] + k1 * s1[z] + k2 * s2[z];
                            }
                            for z in (nz - dil)..nz {
                                row_acc[z] += k0 * s_row[z - dil] + k1 * s_row[z];
                            }
                        } else {
                            for z in 0..nz {
                                let mut acc = k1 * s_row[z];
                                if z >= dil {
                                    acc += k0 * s_row[z - dil];
                                }
                                if z + dil < nz {
                                    acc += k2 * s_row[z + dil];
                                }
                                row_acc[z] += acc;
                            }
                        }
                    }
                }
                let d_row = &mut dst[xbase + y * nz..xbase + (y + 1) * nz];
                match act {
                    1 => for z in 0..nz { d_row[z] = row_acc[z].max(0.0); },
                    2 => for z in 0..nz { d_row[z] = row_acc[z].max(0.1 * row_acc[z]); },
                    _ => d_row.copy_from_slice(&row_acc),
                }
            }
        }
    });
    Tensor { c: src.c, dims: src.dims, data }
}

/// Single-write-pass 5x5x5 depthwise convolution (padding 2) with L1-hot Z-row accumulation.
fn conv3_dw5(src: &Tensor, w: &[f32], b: &[f32], act: u8) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let yz = ny * nz;
    let vol = nx * yz;
    let mut data = vec![0.0f32; src.c * vol];
    for_each_chunk_mut(&mut data, vol, |ch, dst| {
        let inp = &src.data[ch * vol..(ch + 1) * vol];
        let kw = &w[ch * 125..(ch + 1) * 125];
        let bias = b[ch];
        let mut row_acc = vec![0.0f32; nz];
        for x in 0..nx {
            let xbase = x * yz;
            for y in 0..ny {
                row_acc.fill(bias);
                for dx in 0..5usize {
                    let ix = x as isize + dx as isize - 2;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let sx = ix as usize * yz;
                    for dy in 0..5usize {
                        let iy = y as isize + dy as isize - 2;
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        let kbase = (dx * 5 + dy) * 5;
                        let (k0, k1, k2, k3, k4) = (kw[kbase], kw[kbase + 1], kw[kbase + 2], kw[kbase + 3], kw[kbase + 4]);
                        let s_row = &inp[sx + iy as usize * nz..sx + (iy as usize + 1) * nz];
                        if nz >= 4 {
                            row_acc[0] += k2 * s_row[0] + k3 * s_row[1] + k4 * s_row[2];
                            row_acc[1] += k1 * s_row[0] + k2 * s_row[1] + k3 * s_row[2] + k4 * s_row[3];
                            let n_mid = nz - 4;
                            let acc = &mut row_acc[2..2 + n_mid];
                            let s0 = &s_row[0..n_mid];
                            let s1 = &s_row[1..1 + n_mid];
                            let s2 = &s_row[2..2 + n_mid];
                            let s3 = &s_row[3..3 + n_mid];
                            let s4 = &s_row[4..4 + n_mid];
                            for z in 0..n_mid {
                                acc[z] += k0 * s0[z] + k1 * s1[z] + k2 * s2[z] + k3 * s3[z] + k4 * s4[z];
                            }
                            row_acc[nz - 2] += k0 * s_row[nz - 4] + k1 * s_row[nz - 3] + k2 * s_row[nz - 2] + k3 * s_row[nz - 1];
                            row_acc[nz - 1] += k0 * s_row[nz - 3] + k1 * s_row[nz - 2] + k2 * s_row[nz - 1];
                        } else {
                            for z in 0..nz {
                                let mut a = 0.0f32;
                                for dz in 0..5usize {
                                    let iz = z as isize + dz as isize - 2;
                                    if iz >= 0 && iz < nz as isize {
                                        a += kw[kbase + dz] * s_row[iz as usize];
                                    }
                                }
                                row_acc[z] += a;
                            }
                        }
                    }
                }
                let d_row = &mut dst[xbase + y * nz..xbase + (y + 1) * nz];
                match act {
                    1 => for z in 0..nz { d_row[z] = row_acc[z].max(0.0); },
                    2 => for z in 0..nz { d_row[z] = row_acc[z].max(0.1 * row_acc[z]); },
                    _ => d_row.copy_from_slice(&row_acc),
                }
            }
        }
    });
    Tensor { c: src.c, dims: src.dims, data }
}

/// L1-packed 4x16 1x1x1 pointwise convolution (`C = bias + W @ X`).
/// Packs 16 spatial columns into a 2-16 KB L1 buffer once and multiplies all `c_out` rows,
/// completely eliminating stride-`vol` (up to 1 MB) TLB and cache misses!
fn conv1(src: &Tensor, c_out: usize, w: &[f32], b: &[f32], act: u8) -> Tensor {
    let vol = src.vol();
    let c_in = src.c;
    // Choose tile width (multiple of 16) giving ~32-64 parallel tasks across vol
    let raw_tile = ((vol + 63) / 64).max(32);
    let tile_n = ((raw_tile + 15) / 16) * 16;
    let n_tiles = (vol + tile_n - 1) / tile_n;

    let tile_outs = crate::img::map_range(n_tiles, |ti| {
        let col_start = ti * tile_n;
        let tn = (vol - col_start).min(tile_n);
        let mut b_pack = vec![0.0f32; c_in * 16];
        let mut scratch = if c_in > 640 { vec![0.0f32; c_out * 16] } else { Vec::new() };
        let mut out_t = vec![0.0f32; c_out * tn];
        let mut p_off = 0usize;
        while p_off < tn {
            let rem = (tn - p_off).min(16);
            let g_col = col_start + p_off;
            for kk in 0..c_in {
                let s0 = kk * vol + g_col;
                let dst = &mut b_pack[kk * 16..(kk + 1) * 16];
                dst[..rem].copy_from_slice(&src.data[s0..s0 + rem]);
                if rem < 16 {
                    dst[rem..16].fill(0.0);
                }
            }
            gemm_all_oc_panel16(w, &b_pack, b, &mut out_t, &mut scratch, c_out, c_in, tn, p_off, rem, act);
            p_off += 16;
        }
        out_t
    });

    let mut data = vec![0.0f32; c_out * vol];
    for (ti, out_t) in tile_outs.into_iter().enumerate() {
        let col_start = ti * tile_n;
        let tn = (vol - col_start).min(tile_n);
        for oc in 0..c_out {
            data[oc * vol + col_start..oc * vol + col_start + tn]
                .copy_from_slice(&out_t[oc * tn..(oc + 1) * tn]);
        }
    }
    Tensor { c: c_out, dims: src.dims, data }
}

fn max_pool2(src: &Tensor) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let (ox, oy, oz) = (nx / 2, ny / 2, nz / 2);
    let (in_vol, out_vol) = (nx * ny * nz, ox * oy * oz);
    let mut data = vec![0.0f32; src.c * out_vol];
    for_each_chunk_mut(&mut data, out_vol, |ch, dst| {
        let inp = &src.data[ch * in_vol..(ch + 1) * in_vol];
        for x in 0..ox {
            for y in 0..oy {
                for z in 0..oz {
                    let mut m = f32::NEG_INFINITY;
                    for dx in 0..2 {
                        for dy in 0..2 {
                            let base = ((2 * x + dx) * ny + (2 * y + dy)) * nz + 2 * z;
                            m = m.max(inp[base]).max(inp[base + 1]);
                        }
                    }
                    dst[(x * oy + y) * oz + z] = m;
                }
            }
        }
    });
    Tensor { c: src.c, dims: [ox, oy, oz], data }
}

fn upsample2_concat(low: &Tensor, skip: Tensor) -> Result<Tensor, String> {
    let [lx, ly, lz] = low.dims;
    let dims = [lx * 2, ly * 2, lz * 2];
    if skip.dims != dims {
        return Err("M1 net: skip connection size mismatch".into());
    }
    let (low_vol, hi_vol) = (lx * ly * lz, dims[0] * dims[1] * dims[2]);
    let mut data = vec![0.0f32; (low.c + skip.c) * hi_vol];
    for_each_chunk_mut(&mut data[..low.c * hi_vol], hi_vol, |ch, dst| {
        let inp = &low.data[ch * low_vol..(ch + 1) * low_vol];
        for x in 0..lx {
            for y in 0..ly {
                for z in 0..lz {
                    let v = inp[(x * ly + y) * lz + z];
                    for dx in 0..2 {
                        for dy in 0..2 {
                            let base = ((2 * x + dx) * dims[1] + (2 * y + dy)) * dims[2] + 2 * z;
                            dst[base] = v;
                            dst[base + 1] = v;
                        }
                    }
                }
            }
        }
    });
    data[low.c * hi_vol..].copy_from_slice(&skip.data);
    Ok(Tensor { c: low.c + skip.c, dims, data })
}

/// 2x trilinear upsample (`align_corners=False`, exact PyTorch parity) + concat with `skip`.
/// Separable 1D linear passes (Z -> Y -> X) per channel: for output idx `i in 0..2L`,
/// continuous coordinate `u = 0.5 * i - 0.25` clamped to `[0, L - 1]`.
fn upsample2_trilinear_concat(low: &Tensor, skip: Tensor) -> Result<Tensor, String> {
    let [lx, ly, lz] = low.dims;
    let dims = [lx * 2, ly * 2, lz * 2];
    if skip.dims != dims {
        return Err("M1 net: skip connection size mismatch".into());
    }
    let (ox, oy, oz) = (dims[0], dims[1], dims[2]);
    let (low_vol, hi_vol) = (lx * ly * lz, ox * oy * oz);
    let mut data = vec![0.0f32; (low.c + skip.c) * hi_vol];

    // Precompute (idx0, idx1, w0, w1) tables for 1D 2x linear upsampling
    let mk_tbl = |n: usize| -> Vec<(usize, usize, f32, f32)> {
        (0..2 * n)
            .map(|i| {
                let u = (0.5 * i as f32 - 0.25).clamp(0.0, (n - 1) as f32);
                let i0 = u.floor() as usize;
                let i1 = (i0 + 1).min(n - 1);
                let w1 = u - i0 as f32;
                (i0, i1, 1.0 - w1, w1)
            })
            .collect()
    };
    let tx = mk_tbl(lx);
    let ty = mk_tbl(ly);
    let tz = mk_tbl(lz);

    for_each_chunk_mut(&mut data[..low.c * hi_vol], hi_vol, |ch, dst| {
        let inp = &low.data[ch * low_vol..(ch + 1) * low_vol];
        // Streaming 2-plane separable upsampling (Z -> Y per input x-slice, then X blend):
        // keeps scratch tiny (2 * oy * oz floats <= 30 KB, 100% L1/L2 cache-hot!)
        let yz_o = oy * oz;
        let mut tmp_z = vec![0.0f32; ly * oz];
        let mut plane0 = vec![0.0f32; yz_o];
        let mut plane1 = vec![0.0f32; yz_o];
        let fill_yz = |x_in: usize, tmp_z: &mut [f32], plane: &mut [f32]| {
            for y in 0..ly {
                let s = &inp[(x_in * ly + y) * lz..(x_in * ly + y + 1) * lz];
                let d = &mut tmp_z[y * oz..(y + 1) * oz];
                for (z, &(z0, z1, w0, w1)) in tz.iter().enumerate() {
                    d[z] = w0 * s[z0] + w1 * s[z1];
                }
            }
            for (y, &(y0, y1, w0, w1)) in ty.iter().enumerate() {
                let r0 = &tmp_z[y0 * oz..(y0 + 1) * oz];
                let r1 = &tmp_z[y1 * oz..(y1 + 1) * oz];
                let dr = &mut plane[y * oz..(y + 1) * oz];
                for z in 0..oz {
                    dr[z] = w0 * r0[z] + w1 * r1[z];
                }
            }
        };
        let mut cached0 = usize::MAX;
        let mut cached1 = usize::MAX;
        for (x, &(x0, x1, w0, w1)) in tx.iter().enumerate() {
            if x0 != cached0 {
                if x0 == cached1 {
                    std::mem::swap(&mut plane0, &mut plane1);
                    std::mem::swap(&mut cached0, &mut cached1);
                } else {
                    fill_yz(x0, &mut tmp_z, &mut plane0);
                    cached0 = x0;
                }
            }
            let dp = &mut dst[x * yz_o..(x + 1) * yz_o];
            if x1 == x0 {
                dp.copy_from_slice(&plane0);
            } else {
                if x1 != cached1 {
                    fill_yz(x1, &mut tmp_z, &mut plane1);
                    cached1 = x1;
                }
                for i in 0..yz_o {
                    dp[i] = w0 * plane0[i] + w1 * plane1[i];
                }
            }
        }
    });
    data[low.c * hi_vol..].copy_from_slice(&skip.data);
    Ok(Tensor { c: low.c + skip.c, dims, data })
}

/// Squeeze-and-Excitation in place: global avg pool -> Linear(c->mid) -> act -> Linear(mid->c) -> sigmoid * x.
fn se_apply(t: &mut Tensor, mid: usize, act: u8, w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32]) {
    let c = t.c;
    let vol = t.vol();
    let inv_vol = 1.0 / vol as f64;
    let mut g = vec![0.0f32; c];
    for ch in 0..c {
        let sum: f64 = t.data[ch * vol..(ch + 1) * vol].iter().map(|&v| v as f64).sum();
        g[ch] = (sum * inv_vol) as f32;
    }
    let mut h = vec![0.0f32; mid];
    for m in 0..mid {
        let mut s = b1[m];
        let row = &w1[m * c..(m + 1) * c];
        for ch in 0..c {
            s += row[ch] * g[ch];
        }
        h[m] = apply_act(s, act);
    }
    let mut scale = vec![0.0f32; c];
    for ch in 0..c {
        let mut s = b2[ch];
        let row = &w2[ch * mid..(ch + 1) * mid];
        for m in 0..mid {
            s += row[m] * h[m];
        }
        scale[ch] = 1.0 / (1.0 + (-s).exp());
    }
    for_each_chunk_mut(&mut t.data, vol, |ch, dst| {
        let sc = scale[ch];
        for v in dst.iter_mut() {
            *v *= sc;
        }
    });
}

/// 3D Global Multi-Head Self-Attention in place (exact parity with `train_m1_unet_v8.py::MHSA3d`):
///   pos = pos_w @ [x, y, z, x^2, y^2, z^2]
///   h   = LayerNorm(t + pos, eps=1e-5)
///   qkv = conv1(h, 3*c) -> multi-head scaled dot-product attention -> conv1(out, c) -> residual add.
fn mhsa_apply(
    t: &mut Tensor,
    n_heads: usize,
    pos_w: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    qkv_w: &[f32],
    qkv_b: &[f32],
    out_w: &[f32],
    out_b: &[f32],
) {
    let c = t.c;
    let [nx, ny, nz] = t.dims;
    let n = nx * ny * nz;
    let head_dim = c / n_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // 1. Add 6-feature 3D positional projection & apply per-token LayerNorm into channel-first `[C, N]`
    let mut h_data = vec![0.0f32; c * n];
    let coord = |i: usize, len: usize| ((i as f32 + 0.5) / len as f32) * 2.0 - 1.0;
    let mut tok_buf = vec![0.0f32; c];
    for x in 0..nx {
        let gx = coord(x, nx);
        let gx2 = gx * gx;
        for y in 0..ny {
            let gy = coord(y, ny);
            let gy2 = gy * gy;
            for z in 0..nz {
                let gz = coord(z, nz);
                let f6 = [gx, gy, gz, gx2, gy2, gz * gz];
                let p = (x * ny + y) * nz + z;
                let mut sum = 0.0f64;
                for ch in 0..c {
                    let pw = &pos_w[ch * 6..(ch + 1) * 6];
                    let pos_v = pw[0] * f6[0] + pw[1] * f6[1] + pw[2] * f6[2]
                        + pw[3] * f6[3] + pw[4] * f6[4] + pw[5] * f6[5];
                    let v = t.data[ch * n + p] + pos_v;
                    tok_buf[ch] = v;
                    sum += v as f64;
                }
                let mean = sum / c as f64;
                let mut vsum = 0.0f64;
                for ch in 0..c {
                    let d = tok_buf[ch] as f64 - mean;
                    vsum += d * d;
                }
                let inv_std = (1.0 / (vsum / c as f64 + 1e-5).sqrt()) as f32;
                let mean_f = mean as f32;
                for ch in 0..c {
                    h_data[ch * n + p] = (tok_buf[ch] - mean_f) * inv_std * ln_w[ch] + ln_b[ch];
                }
            }
        }
    }

    // 2. QKV linear projection via L1-packed SGEMM (`conv1` on `[C, 1, 1, N]` -> `[3*C, 1, 1, N]`)
    let h_tens = Tensor { c, dims: [1, 1, n], data: h_data };
    let qkv = conv1(&h_tens, 3 * c, qkv_w, qkv_b, 0);

    // 3. Multi-head scaled dot-product attention, parallelized across heads
    let head_outs = crate::img::map_range(n_heads, |hd| {
        let q_ch0 = hd * head_dim;
        let k_ch0 = c + hd * head_dim;
        let v_ch0 = 2 * c + hd * head_dim;
        // Pack token-major [N, D] for contiguous dot products (L1/L2 hot!)
        let mut qh = vec![0.0f32; n * head_dim];
        let mut kh = vec![0.0f32; n * head_dim];
        let mut vh = vec![0.0f32; n * head_dim];
        for d in 0..head_dim {
            let qs = &qkv.data[(q_ch0 + d) * n..(q_ch0 + d + 1) * n];
            let ks = &qkv.data[(k_ch0 + d) * n..(k_ch0 + d + 1) * n];
            let vs = &qkv.data[(v_ch0 + d) * n..(v_ch0 + d + 1) * n];
            for i in 0..n {
                qh[i * head_dim + d] = qs[i];
                kh[i * head_dim + d] = ks[i];
                vh[i * head_dim + d] = vs[i];
            }
        }
        let mut out_h = vec![0.0f32; head_dim * n]; // channel-first [D, N]
        let mut scores = vec![0.0f32; n];
        let mut acc = vec![0.0f32; head_dim];
        for i in 0..n {
            let qi = &qh[i * head_dim..(i + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..n {
                let kj = &kh[j * head_dim..(j + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qi[d] * kj[d];
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                denom += *s;
            }
            let inv_d = 1.0 / denom;
            acc.fill(0.0);
            for j in 0..n {
                let w = scores[j] * inv_d;
                let vj = &vh[j * head_dim..(j + 1) * head_dim];
                for d in 0..head_dim {
                    acc[d] += w * vj[d];
                }
            }
            for d in 0..head_dim {
                out_h[d * n + i] = acc[d];
            }
        }
        out_h
    });

    // 4. Concatenate heads -> `[C, N]`, apply out_proj via `conv1`, and residual-add into `t`
    let mut attn_data = vec![0.0f32; c * n];
    for (hd, out_h) in head_outs.into_iter().enumerate() {
        let ch0 = hd * head_dim;
        attn_data[ch0 * n..(ch0 + head_dim) * n].copy_from_slice(&out_h);
    }
    let attn_tens = Tensor { c, dims: [1, 1, n], data: attn_data };
    let proj = conv1(&attn_tens, c, out_w, out_b, 0);
    for (dst, &p) in t.data.iter_mut().zip(&proj.data) {
        *dst += p;
    }
}

fn append_coords(mut t: Tensor) -> Tensor {
    let [nx, ny, nz] = t.dims;
    let vol = nx * ny * nz;
    t.data.resize((t.c + 3) * vol, 0.0);
    let coord = |i: usize, n: usize| ((i as f32 + 0.5) / n as f32) * 2.0 - 1.0;
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let p = (x * ny + y) * nz + z;
                t.data[t.c * vol + p] = coord(x, nx);
                t.data[(t.c + 1) * vol + p] = coord(y, ny);
                t.data[(t.c + 2) * vol + p] = coord(z, nz);
            }
        }
    }
    t.c += 3;
    t
}

/// `[C, X, Y, Z]` -> `[C*8, X/2, Y/2, Z/2]`, output channel `((c*2 + dx)*2 + dy)*2 + dz`.
fn space_to_depth(src: &Tensor) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let (ox, oy, oz) = (nx / 2, ny / 2, nz / 2);
    let (in_vol, out_vol) = (nx * ny * nz, ox * oy * oz);
    let mut data = vec![0.0f32; src.c * 8 * out_vol];
    for_each_chunk_mut(&mut data, out_vol, |oc, dst| {
        let (c, dx, dy, dz) = (oc / 8, (oc >> 2) & 1, (oc >> 1) & 1, oc & 1);
        let inp = &src.data[c * in_vol..(c + 1) * in_vol];
        for x in 0..ox {
            for y in 0..oy {
                let base = ((2 * x + dx) * ny + (2 * y + dy)) * nz + dz;
                let row = &mut dst[(x * oy + y) * oz..(x * oy + y + 1) * oz];
                for (z, v) in row.iter_mut().enumerate() {
                    *v = inp[base + 2 * z];
                }
            }
        }
    });
    Tensor { c: src.c * 8, dims: [ox, oy, oz], data }
}

/// Inverse of `space_to_depth`.
fn depth_to_space(src: &Tensor) -> Tensor {
    let [nx, ny, nz] = src.dims;
    let dims = [nx * 2, ny * 2, nz * 2];
    let (in_vol, out_vol) = (nx * ny * nz, dims[0] * dims[1] * dims[2]);
    let c_out = src.c / 8;
    let mut data = vec![0.0f32; c_out * out_vol];
    for_each_chunk_mut(&mut data, out_vol, |c, dst| {
        for sub in 0..8usize {
            let (dx, dy, dz) = ((sub >> 2) & 1, (sub >> 1) & 1, sub & 1);
            let inp = &src.data[(c * 8 + sub) * in_vol..(c * 8 + sub + 1) * in_vol];
            for x in 0..nx {
                for y in 0..ny {
                    let base = ((2 * x + dx) * dims[1] + (2 * y + dy)) * dims[2] + dz;
                    let row = &inp[(x * ny + y) * nz..(x * ny + y + 1) * nz];
                    for (z, &v) in row.iter().enumerate() {
                        dst[base + 2 * z] = v;
                    }
                }
            }
        }
    });
    Tensor { c: c_out, dims, data }
}

/// Interpreter state for one forward pass.
pub struct Vm {
    cur: Tensor,
    slots: [Option<Tensor>; N_SLOTS],
    pc: usize,
}

impl Vm {
    /// Legacy 2-channel constructor (`master` is `[2, 128, 160, 96]`).
    pub fn new(master: Vec<f32>) -> Self {
        Self::new_with_channels(master, 2)
    }

    /// `master` is `[in_ch, 128, 160, 96]` from `sample_master_ch`.
    pub fn new_with_channels(master: Vec<f32>, in_ch: usize) -> Self {
        Self::new_with_dims(master, in_ch, MASTER_DIMS)
    }

    /// General constructor for any model dims (`[in_ch, nx, ny, nz]`, e.g. `128x160x96` or `96x96x80`).
    pub fn new_with_dims(data: Vec<f32>, in_ch: usize, dims: [usize; 3]) -> Self {
        Self {
            cur: Tensor { c: in_ch, dims, data },
            slots: Default::default(),
            pc: 0,
        }
    }

    /// True if the final two ops are a plain `[Op::Pw(c0 -> n_cls*8, act=0), Op::D2s]` tail that can
    /// stream directly into `argmax` + selected probabilities without allocating `n_cls * vol * 4B`.
    fn can_stream_tail(w: &M1Weights) -> bool {
        if w.n_cls <= 5 || w.ops.len() < 2 {
            return false;
        }
        matches!(
            (&w.ops[w.ops.len() - 2], &w.ops[w.ops.len() - 1]),
            (Op::Pw { c_out, act: 0, .. }, Op::D2s) if *c_out == w.n_cls * 8
        )
    }

    pub fn done(&self, w: &M1Weights) -> bool {
        self.pc >= w.ops.len()
    }

    /// Run one op. Returns the fraction of ops done.
    pub fn step(&mut self, w: &M1Weights) -> Result<f32, String> {
        if Self::can_stream_tail(w) && self.pc + 2 == w.ops.len() {
            // Defer final [Pw, D2s] to streaming softmax in `into_multiclass` (saves ~250 MB RAM for n_cls=33!).
            self.pc = w.ops.len();
            return Ok(1.0);
        }
        let Some(op) = w.ops.get(self.pc) else {
            return Ok(1.0);
        };
        let bad = || format!("M1 net: op {} does not fit its input", self.pc);
        match op {
            Op::Conv { c_in, c_out, act, w, b } => {
                if *c_in != self.cur.c {
                    return Err(bad());
                }
                self.cur = conv3_full(&self.cur, *c_out, w, b, *act);
            }
            Op::Dw { c, act, w, b } => {
                if *c != self.cur.c {
                    return Err(bad());
                }
                self.cur = conv3_dw(&self.cur, w, b, *act, 1);
            }
            Op::Dw2 { c, act, w, b } => {
                if *c != self.cur.c {
                    return Err(bad());
                }
                self.cur = conv3_dw(&self.cur, w, b, *act, 2);
            }
            Op::Dw5 { c, act, w, b } => {
                if *c != self.cur.c {
                    return Err(bad());
                }
                self.cur = conv3_dw5(&self.cur, w, b, *act);
            }
            Op::Pw { c_in, c_out, act, w, b } => {
                if *c_in != self.cur.c {
                    return Err(bad());
                }
                self.cur = conv1(&self.cur, *c_out, w, b, *act);
            }
            Op::Pool => self.cur = max_pool2(&self.cur),
            Op::Save(s) => {
                self.slots[*s] = Some(Tensor { c: self.cur.c, dims: self.cur.dims, data: self.cur.data.clone() });
            }
            Op::UpCat(s) => {
                let skip = self.slots[*s].take().ok_or_else(bad)?;
                self.cur = upsample2_concat(&self.cur, skip)?;
            }
            Op::UpCatTri(s) => {
                let skip = self.slots[*s].take().ok_or_else(bad)?;
                self.cur = upsample2_trilinear_concat(&self.cur, skip)?;
            }
            Op::Add { slot, act } => {
                let other = self.slots[*slot].take().ok_or_else(bad)?;
                if other.c != self.cur.c || other.dims != self.cur.dims {
                    return Err(bad());
                }
                match *act {
                    1 => for (a, b) in self.cur.data.iter_mut().zip(&other.data) { *a = (*a + *b).max(0.0); },
                    2 => for (a, b) in self.cur.data.iter_mut().zip(&other.data) { let s = *a + *b; *a = s.max(0.1 * s); },
                    _ => for (a, b) in self.cur.data.iter_mut().zip(&other.data) { *a += *b; },
                }
            }
            Op::Coord => {
                let t = std::mem::replace(&mut self.cur, Tensor { c: 0, dims: [0; 3], data: Vec::new() });
                self.cur = append_coords(t);
            }
            Op::S2d => self.cur = space_to_depth(&self.cur),
            Op::D2s => {
                if self.cur.c % 8 != 0 {
                    return Err(bad());
                }
                self.cur = depth_to_space(&self.cur);
            }
            Op::MirrorCat => {
                let fl = flip_x(&self.cur.data, self.cur.c, self.cur.dims);
                self.cur.data.extend_from_slice(&fl);
                self.cur.c *= 2;
            }
            Op::Se { c, mid, act, w1, b1, w2, b2 } => {
                if *c != self.cur.c {
                    return Err(bad());
                }
                se_apply(&mut self.cur, *mid, *act, w1, b1, w2, b2);
            }
            Op::Mhsa { c, n_heads, pos_w, ln_w, ln_b, qkv_w, qkv_b, out_w, out_b } => {
                if *c != self.cur.c {
                    return Err(bad());
                }
                mhsa_apply(&mut self.cur, *n_heads, pos_w, ln_w, ln_b, qkv_w, qkv_b, out_w, out_b);
            }
        }
        self.pc += 1;
        Ok(self.pc as f32 / w.ops.len() as f32)
    }

    /// Multi-class streaming output (`argmax` + merged `M1_L/R` and `BA4_L/R` probs) using `< 2 MB` tail RAM.
    pub fn into_multiclass(self, w: &M1Weights) -> Result<MultiClassOutput, String> {
        let t = self.cur;
        let out_dims = w.dims;
        let out_n = out_dims[0] * out_dims[1] * out_dims[2];
        let merge_m1 = w.n_cls == 33 || w.n_cls == 7 || w.n_cls == 101; // v9/PIGMENT-101: M1_full = M1_post(1/2) + M1_ant(3/4)

        let mut argmax = vec![0u8; out_n];
        let mut m1_l = vec![0.0f32; out_n];
        let mut m1_r = vec![0.0f32; out_n];
        let mut ba4_l = vec![0.0f32; out_n];
        let mut ba4_r = vec![0.0f32; out_n];

        if Self::can_stream_tail(w) && t.dims == [out_dims[0] / 2, out_dims[1] / 2, out_dims[2] / 2] {
            let Op::Pw { c_in, c_out, w: pw_w, b: pw_b, .. } = &w.ops[w.ops.len() - 2] else {
                unreachable!();
            };
            if t.c != *c_in || *c_out != w.n_cls * 8 {
                return Err(format!("M1 streaming tail mismatch: cur c={} expected {}", t.c, c_in));
            }
            let [hx, hy, hz] = t.dims;
            let hv = hx * hy * hz;
            let n_cls = w.n_cls;
            let [_, ny, nz] = out_dims;
            let c_in = *c_in;

            // Process 2 full-resolution X slices (one half-res hx) at a time in parallel!
            let yz2 = 2 * ny * nz;
            #[cfg(feature = "parallel")]
            {
                use rayon::prelude::*;
                argmax.par_chunks_mut(yz2)
                    .zip(m1_l.par_chunks_mut(yz2))
                    .zip(m1_r.par_chunks_mut(yz2))
                    .zip(ba4_l.par_chunks_mut(yz2))
                    .zip(ba4_r.par_chunks_mut(yz2))
                    .enumerate()
                    .for_each(|(x, ((((am_s, ml_s), mr_s), bl_s), br_s))| {
                        stream_pw_d2s_slice(
                            &t.data, hv, c_in, hy, hz, ny, nz, n_cls, merge_m1, x, pw_w, pw_b,
                            am_s, ml_s, mr_s, bl_s, br_s,
                        );
                    });
            }
            #[cfg(not(feature = "parallel"))]
            {
                for x in 0..hx {
                    let off = x * yz2;
                    stream_pw_d2s_slice(
                        &t.data, hv, c_in, hy, hz, ny, nz, n_cls, merge_m1, x, pw_w, pw_b,
                        &mut argmax[off..off + yz2],
                        &mut m1_l[off..off + yz2],
                        &mut m1_r[off..off + yz2],
                        &mut ba4_l[off..off + yz2],
                        &mut ba4_r[off..off + yz2],
                    );
                }
            }
            return Ok(MultiClassOutput { dims: out_dims, n_cls, argmax, m1_l, m1_r, ba4_l, ba4_r });
        }

        // Standard materialized path (n_cls <= 5 or non-d2s tail)
        if t.c != w.n_cls || t.dims != out_dims {
            return Err(format!("M1 net: output is {} x {:?}, expected {} x {:?}", t.c, t.dims, w.n_cls, out_dims));
        }
        let n = t.vol();
        for i in 0..n {
            let mut m = f32::NEG_INFINITY;
            let mut best_c = 0usize;
            for c in 0..t.c {
                let v = t.data[c * n + i];
                if v > m {
                    m = v;
                    best_c = c;
                }
            }
            let mut sum = 0.0f32;
            for c in 0..t.c {
                sum += (t.data[c * n + i] - m).exp();
            }
            let inv = 1.0 / sum;
            argmax[i] = best_c as u8;
            let p1 = (t.data[n + i] - m).exp() * inv;
            let p2 = (t.data[2 * n + i] - m).exp() * inv;
            ba4_l[i] = p1;
            ba4_r[i] = p2;
            if merge_m1 {
                let p3 = (t.data[3 * n + i] - m).exp() * inv;
                let p4 = (t.data[4 * n + i] - m).exp() * inv;
                m1_l[i] = p1 + p3;
                m1_r[i] = p2 + p4;
            } else {
                m1_l[i] = p1;
                m1_r[i] = p2;
            }
        }
        Ok(MultiClassOutput { dims: out_dims, n_cls: w.n_cls, argmax, m1_l, m1_r, ba4_l, ba4_r })
    }

    /// Softmax of the final logits -> `(prob_left, prob_right)` on the master grid.
    /// Backwards compatible across v2/v3/v4 (`n_cls=3..5`) AND v9 (`n_cls=33` -> merged `M1_post + M1_ant`).
    pub fn into_lr_probs(self, w: &M1Weights) -> Result<(Vec<f32>, Vec<f32>), String> {
        let out = self.into_multiclass(w)?;
        Ok((out.m1_l, out.m1_r))
    }
}

pub struct MultiClassOutput {
    pub dims: [usize; 3],
    pub n_cls: usize,
    pub argmax: Vec<u8>,
    pub m1_l: Vec<f32>,
    pub m1_r: Vec<f32>,
    pub ba4_l: Vec<f32>,
    pub ba4_r: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn stream_pw_d2s_slice(
    src: &[f32],
    hv: usize,
    c_in: usize,
    hy: usize,
    hz: usize,
    ny: usize,
    nz: usize,
    n_cls: usize,
    merge_m1: bool,
    hx_idx: usize,
    pw_w: &[f32],
    pw_b: &[f32],
    am_s: &mut [u8],
    ml_s: &mut [f32],
    mr_s: &mut [f32],
    bl_s: &mut [f32],
    br_s: &mut [f32],
) {
    let mut feat = vec![0.0f32; c_in];
    let mut logits = vec![0.0f32; n_cls];
    for y in 0..hy {
        for z in 0..hz {
            let h_off = (hx_idx * hy + y) * hz + z;
            for ci in 0..c_in {
                feat[ci] = src[ci * hv + h_off];
            }
            for sub in 0..8usize {
                let (dx, dy, dz) = ((sub >> 2) & 1, (sub >> 1) & 1, sub & 1);
                let mut mx = f32::NEG_INFINITY;
                let mut best_c = 0usize;
                for c in 0..n_cls {
                    let oc = c * 8 + sub;
                    let wrow = &pw_w[oc * c_in..(oc + 1) * c_in];
                    let mut acc = pw_b[oc];
                    for ci in 0..c_in {
                        acc += wrow[ci] * feat[ci];
                    }
                    logits[c] = acc;
                    if acc > mx {
                        mx = acc;
                        best_c = c;
                    }
                }
                let mut sum = 0.0f32;
                for &v in &logits {
                    sum += (v - mx).exp();
                }
                let inv = 1.0 / sum;
                let out_i = (dx * ny + (2 * y + dy)) * nz + (2 * z + dz);
                am_s[out_i] = best_c as u8;
                let p1 = (logits[1] - mx).exp() * inv;
                let p2 = (logits[2] - mx).exp() * inv;
                bl_s[out_i] = p1;
                br_s[out_i] = p2;
                if merge_m1 {
                    let p3 = (logits[3] - mx).exp() * inv;
                    let p4 = (logits[4] - mx).exp() * inv;
                    ml_s[out_i] = p1 + p3;
                    mr_s[out_i] = p2 + p4;
                } else {
                    ml_s[out_i] = p1;
                    mr_s[out_i] = p2;
                }
            }
        }
    }
}

/// Mirror a `[C, X, Y, Z]` buffer left-right.
fn flip_x(data: &[f32], c: usize, dims: [usize; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let mut out = vec![0.0f32; data.len()];
    for ch in 0..c {
        for x in 0..nx {
            let s = (ch * nx + x) * yz;
            let d = (ch * nx + (nx - 1 - x)) * yz;
            out[d..d + yz].copy_from_slice(&data[s..s + yz]);
        }
    }
    out
}

/// Whole forward pass (native CLI). With `tta`, also runs the left-right mirrored input
/// and averages the two answers.
pub fn forward_m1(master: &[f32], w: &M1Weights, tta: bool) -> Result<(Vec<f32>, Vec<f32>), String> {
    let run = |m: Vec<f32>| -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut vm = Vm::new_with_channels(m, w.in_ch);
        while !vm.done(w) {
            vm.step(w)?;
        }
        vm.into_lr_probs(w)
    };
    let (mut pl, mut pr) = run(master.to_vec())?;
    if tta {
        let (ml, mr) = run(flip_x(master, w.in_ch, MASTER_DIMS))?;
        merge_flipped(&mut pl, &mut pr, &ml, &mr);
    }
    Ok((pl, pr))
}

/// Average in the mirrored pass: its "left" output, flipped back, is this side's right.
fn merge_flipped(pl: &mut [f32], pr: &mut [f32], ml: &[f32], mr: &[f32]) {
    let fl = flip_x(mr, 1, MASTER_DIMS);
    let fr = flip_x(ml, 1, MASTER_DIMS);
    for i in 0..pl.len() {
        pl[i] = 0.5 * (pl[i] + fl[i]);
        pr[i] = 0.5 * (pr[i] + fr[i]);
    }
}

// --------------------------------------------------------------------------------------
// Native-resolution refinement
// --------------------------------------------------------------------------------------
pub struct M1Stats {
    pub left_cm3: f64,
    pub right_cm3: f64,
    /// The scan stops below the top of the head: the upper motor strip is not in the image.
    pub vertex_cut: bool,
}

/// Probability threshold of the final mask.
pub const PROB_THR: f32 = 0.5;

/// Lower bound of normal brain tissue at the fringe (shifted HU); high-confidence core voxels
/// (`p >= CORE_PROB_THR`) allow hypodense acute/chronic infarct tissue down to `CORE_LO_HU`.
pub const TISSUE_LO_HU: f32 = 16.0;
pub const TISSUE_HI_HU: f32 = 78.0;
pub const CORE_PROB_THR: f32 = 0.72;
pub const CORE_LO_HU: f32 = 4.0;

/// Turn master-grid probabilities into a native-resolution label volume:
/// upsample, gate to brain tissue (contrast-scaled upper bound preserves enhanced CTA cortex while
/// excluding bone/bright arteries; confidence-coupled lower bound preserves hypodense stroke core
/// inside M1 while trimming sulcal CSF along the boundary fringe), close 1-voxel pinholes and drop specks.
pub fn refine_m1_fullres(
    vol: &dyn VolumeGrid,
    ic: &IcBox,
    prob_l: &[f32],
    prob_r: &[f32],
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
) -> Result<(Vec<u8>, M1Stats), String> {
    let [nx, ny, nz] = vol.dims();
    let sp = vol.spacing();
    let affine = vol.affine();
    let ainv = mat4_inv_affine(&affine)?;
    let [bx, by, bz] = MASTER_DIMS;
    let span = [ic.hi_w[0] - ic.lo_w[0], ic.hi_w[1] - ic.lo_w[1], ic.hi_w[2] - ic.lo_w[2]];
    let empty = |out: Vec<u8>| Ok((out, M1Stats { left_cm3: 0.0, right_cm3: 0.0, vertex_cut: ic.vertex_cut() }));
    let mut out = vec![0u8; nx * ny * nz];

    // 1. world bounding box of everything that could end up in the mask
    let mut w_lo = [f64::INFINITY; 3];
    let mut w_hi = [f64::NEG_INFINITY; 3];
    for ix in 0..bx {
        for iy in 0..by {
            for iz in 0..bz {
                let p = (ix * by + iy) * bz + iz;
                if prob_l[p] >= 0.30 || prob_r[p] >= 0.30 {
                    let pt = [
                        ic.lo_w[0] + (ix as f64 + 0.5) / bx as f64 * span[0],
                        ic.lo_w[1] + (iy as f64 + 0.5) / by as f64 * span[1],
                        ic.lo_w[2] + (iz as f64 + 0.5) / bz as f64 * span[2],
                    ];
                    for a in 0..3 {
                        w_lo[a] = w_lo[a].min(pt[a]);
                        w_hi[a] = w_hi[a].max(pt[a]);
                    }
                }
            }
        }
    }
    if !w_lo[0].is_finite() {
        return empty(out);
    }

    // all 8 corners -> native voxel crop (gantry tilt makes the box oblique in voxel space)
    let mut v_lo = [isize::MAX; 3];
    let mut v_hi = [isize::MIN; 3];
    for &x in &[w_lo[0] - 4.0, w_hi[0] + 4.0] {
        for &y in &[w_lo[1] - 4.0, w_hi[1] + 4.0] {
            for &z in &[w_lo[2] - 4.0, w_hi[2] + 4.0] {
                let v = mat4_mul_pt(&ainv, [x, y, z]);
                for a in 0..3 {
                    v_lo[a] = v_lo[a].min(v[a].floor() as isize);
                    v_hi[a] = v_hi[a].max(v[a].ceil() as isize + 1);
                }
            }
        }
    }
    let n_nat = [nx, ny, nz];
    let mut clo = [0usize; 3];
    let mut cdims = [0usize; 3];
    for a in 0..3 {
        clo[a] = v_lo[a].clamp(0, n_nat[a] as isize) as usize;
        let chi = v_hi[a].clamp(0, n_nat[a] as isize) as usize;
        if chi <= clo[a] {
            return empty(out);
        }
        cdims[a] = chi - clo[a];
    }
    let [cx, cy, cz] = cdims;
    let c_tot = cx * cy * cz;

    // 2. native HU crop; smooth a clipped copy (~0.8 mm) so noise does not punch holes and
    //    neighbouring bone does not push the cortex out of the tissue range
    let mut raw = vec![0.0f32; c_tot];
    for_each_chunk_mut(&mut raw, cy * cz, |lx, slab| {
        for ly in 0..cy {
            for lz in 0..cz {
                slab[ly * cz + lz] = vol.get_f32(clo[0] + lx, clo[1] + ly, clo[2] + lz);
            }
        }
    });
    let clipped: Vec<f32> = raw.iter().map(|&v| (v - ic.hu_shift).clamp(-20.0, 100.0)).collect();
    let sig = |a: usize| if sp[a] < 1.2 { 0.8 / sp[a] } else { 0.0 };
    let smooth = gaussian_filter_3d(&clipped, cdims, [sig(0), sig(1), sig(2)]);

    // Contrast-aware upper bound + confidence-coupled lower bound (benchmarked on all 298 ISLES'24 scans):
    //   - High-contrast CTAs lift cortical gray matter above 78 HU shifted, so upper scales by 1.5 * max(0, hu_shift)
    //     up to 140 HU while `raw < 250` strictly rejects bone and bright large arteries.
    //   - On the low-confidence boundary fringe (`0.50 <= p < 0.72`), `lower = 16 - hu_shift/3` trims sulcal CSF.
    //   - Deep inside the confident gyral core (`p >= 0.72`), `CORE_LO_HU = 4.0` preserves hypodense acute/chronic
    //     ischemic infarct within M1 while still excluding air/surgical cavities.
    let lower_fringe = TISSUE_LO_HU - ic.hu_shift / 3.0;
    let upper_hi = (TISSUE_HI_HU + 1.5 * ic.hu_shift.max(0.0)).min(140.0);
    // 3. upsample the probabilities onto the crop, gated to brain tissue
    let mut lab = vec![0u8; c_tot]; // 1 = left, 2 = right
    let mut tissue = vec![false; c_tot];
    for lx in 0..cx {
        for ly in 0..cy {
            for lz in 0..cz {
                let p = (lx * cy + ly) * cz + lz;
                if !(smooth[p] <= upper_hi && raw[p] < 250.0 && smooth[p] >= CORE_LO_HU) {
                    continue;
                }
                let w = mat4_mul_pt(&affine, [(clo[0] + lx) as f64, (clo[1] + ly) as f64, (clo[2] + lz) as f64]);
                let fx = (w[0] - ic.lo_w[0]) / span[0] * bx as f64 - 0.5;
                let fy = (w[1] - ic.lo_w[1]) / span[1] * by as f64 - 0.5;
                let fz = (w[2] - ic.lo_w[2]) / span[2] * bz as f64 - 0.5;
                let pl = trilinear_sample_c(prob_l, MASTER_DIMS, fx, fy, fz, 0.0);
                let pr = trilinear_sample_c(prob_r, MASTER_DIMS, fx, fy, fz, 0.0);
                let pmax = pl.max(pr);
                let lower = if pmax >= CORE_PROB_THR { CORE_LO_HU } else { lower_fringe };
                if smooth[p] < lower {
                    continue;
                }
                tissue[p] = true;
                if pl >= PROB_THR && pl > pr {
                    lab[p] = 1;
                } else if pr >= PROB_THR {
                    lab[p] = 2;
                }
            }
        }
    }

    // 4. per side: 1-voxel closing inside tissue, keep components >= 10% of the largest
    let clean_side = |id: u8| -> Vec<bool> {
        let m: Vec<bool> = lab.iter().map(|&v| v == id).collect();
        let cl = binary_closing_3d(&m, cdims, 1);
        let gated: Vec<bool> = (0..c_tot).map(|i| cl[i] && tissue[i]).collect();
        let (cc, sizes) = label_3d(&gated, cdims);
        let max_sz = sizes.iter().skip(1).copied().max().unwrap_or(0);
        let min_keep = (max_sz / 10).max(1);
        (0..c_tot).map(|i| cc[i] > 0 && sizes[cc[i] as usize] >= min_keep).collect()
    };
    let clean_l = clean_side(1);
    let clean_r = clean_side(2);

    let (mut cnt_l, mut cnt_r) = (0usize, 0usize);
    for lx in 0..cx {
        for ly in 0..cy {
            for lz in 0..cz {
                let p = (lx * cy + ly) * cz + lz;
                let id = if clean_l[p] {
                    cnt_l += 1;
                    left_id
                } else if clean_r[p] {
                    cnt_r += 1;
                    right_id
                } else {
                    continue;
                };
                let (gx, gy, gz) = (clo[0] + lx, clo[1] + ly, clo[2] + lz);
                let gi = if fortran_order { (gz * ny + gy) * nx + gx } else { (gx * ny + gy) * nz + gz };
                out[gi] = id;
            }
        }
    }
    let vox_cm3 = sp[0] * sp[1] * sp[2] / 1000.0;
    Ok((out, M1Stats { left_cm3: cnt_l as f64 * vox_cm3, right_cm3: cnt_r as f64 * vox_cm3, vertex_cut: ic.vertex_cut() }))
}

/// Label ID offset for non-M1 whole-brain structures (`cls 5..=32` -> IDs `11..=38` for 33-class;
/// `cls 5..=100` -> IDs `11..=106` for 101-class PIGMENT-101), keeping legacy viewer IDs `1..=10`
/// (MMA, M1 network, MMA groove, M1 classical, M1 both) intact.
pub const WHOLEBRAIN_ID_OFFSET: u8 = 6;

/// Project multi-class whole-brain master-grid `argmax` (`cls >= 5` -> label IDs `c + 6`,
/// e.g. `5..=32 -> 11..=38` for 33-class and `5..=100 -> 11..=106` for 101-class PIGMENT-101)
/// onto the native scan grid inside the intracranial box, gated to intracranial non-bone/non-air HU
/// (`-40 < HU < 220`), without ever overwriting already-refined M1 (`out[gi] != 0`) voxels.
pub fn project_wholebrain_fullres(
    vol: &dyn VolumeGrid,
    ic: &IcBox,
    argmax: &[u8],
    out: &mut [u8],
    fortran_order: bool,
) -> Result<(), String> {
    let [nx, ny, nz] = vol.dims();
    let affine = vol.affine();
    let ainv = mat4_inv_affine(&affine)?;
    let [bx, by, bz] = MASTER_DIMS;
    let span = [ic.hi_w[0] - ic.lo_w[0], ic.hi_w[1] - ic.lo_w[1], ic.hi_w[2] - ic.lo_w[2]];
    if argmax.len() != bx * by * bz || out.len() != nx * ny * nz {
        return Err("wholebrain projection size mismatch".into());
    }

    // 1. Native voxel crop covering the intracranial box [ic.lo_w, ic.hi_w]
    let mut v_lo = [isize::MAX; 3];
    let mut v_hi = [isize::MIN; 3];
    for &x in &[ic.lo_w[0], ic.hi_w[0]] {
        for &y in &[ic.lo_w[1], ic.hi_w[1]] {
            for &z in &[ic.lo_w[2], ic.hi_w[2]] {
                let v = mat4_mul_pt(&ainv, [x, y, z]);
                for a in 0..3 {
                    v_lo[a] = v_lo[a].min(v[a].floor() as isize);
                    v_hi[a] = v_hi[a].max(v[a].ceil() as isize + 1);
                }
            }
        }
    }
    let n_nat = [nx, ny, nz];
    let mut clo = [0usize; 3];
    let mut chi = [0usize; 3];
    for a in 0..3 {
        clo[a] = v_lo[a].clamp(0, n_nat[a] as isize) as usize;
        chi[a] = v_hi[a].clamp(0, n_nat[a] as isize) as usize;
        if chi[a] <= clo[a] {
            return Ok(());
        }
    }

    // 2. Precompute linear affine increments from native voxel (gx, gy, gz) -> master grid index
    let scale = [bx as f64 / span[0], by as f64 / span[1], bz as f64 / span[2]];
    let w0 = mat4_mul_pt(&affine, [clo[0] as f64, clo[1] as f64, clo[2] as f64]);
    let f0 = [
        (w0[0] - ic.lo_w[0]) * scale[0],
        (w0[1] - ic.lo_w[1]) * scale[1],
        (w0[2] - ic.lo_w[2]) * scale[2],
    ];
    // Column deltas of affine * scale
    let dx = [affine[0][0] * scale[0], affine[1][0] * scale[1], affine[2][0] * scale[2]];
    let dy = [affine[0][1] * scale[0], affine[1][1] * scale[1], affine[2][1] * scale[2]];
    let dz = [affine[0][2] * scale[0], affine[1][2] * scale[1], affine[2][2] * scale[2]];

    let (bxf, byf, bzf) = (bx as f64, by as f64, bz as f64);
    for gx in clo[0]..chi[0] {
        let lx = (gx - clo[0]) as f64;
        let fx_x = f0[0] + lx * dx[0];
        let fy_x = f0[1] + lx * dx[1];
        let fz_x = f0[2] + lx * dx[2];
        for gy in clo[1]..chi[1] {
            let ly = (gy - clo[1]) as f64;
            let mut fx = fx_x + ly * dy[0];
            let mut fy = fy_x + ly * dy[1];
            let mut fz = fz_x + ly * dy[2];
            for gz in clo[2]..chi[2] {
                if fx >= 0.0 && fx < bxf && fy >= 0.0 && fy < byf && fz >= 0.0 && fz < bzf {
                    let gi = if fortran_order { (gz * ny + gy) * nx + gx } else { (gx * ny + gy) * nz + gz };
                    if out[gi] == 0 {
                        let c = argmax[((fx as usize) * by + (fy as usize)) * bz + (fz as usize)];
                        if (5..=(u8::MAX - WHOLEBRAIN_ID_OFFSET)).contains(&c) {
                            let hu = vol.get_f32(gx, gy, gz);
                            if hu > -40.0 && hu < 220.0 {
                                out[gi] = c + WHOLEBRAIN_ID_OFFSET;
                            }
                        }
                    }
                }
                fx += dz[0];
                fy += dz[1];
                fz += dz[2];
            }
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------------------
// Incremental session (browser)
// --------------------------------------------------------------------------------------
enum Phase {
    FindBox,
    Master { ic: IcBox },
    Net { ic: IcBox, master: Option<Vec<f32>>, vm: Vm, first: Option<(Vec<f32>, Vec<f32>, Option<Vec<u8>>)> },
    Refine { ic: IcBox, pl: Vec<f32>, pr: Vec<f32>, argmax: Option<Vec<u8>> },
    Done,
}

/// Runs the whole pipeline in small steps. Call `step` until it returns 1.0, then `take_result`.
pub struct M1Session {
    phase: Phase,
    left_id: u8,
    right_id: u8,
    fortran_order: bool,
    tta: bool,
    result: Option<(Vec<u8>, M1Stats)>,
}

impl M1Session {
    /// `tta`: also run the mirrored scan and average (twice the network time).
    pub fn new(left_id: u8, right_id: u8, fortran_order: bool, tta: bool) -> Self {
        Self { phase: Phase::FindBox, left_id, right_id, fortran_order, tta, result: None }
    }

    pub fn take_result(&mut self) -> Option<(Vec<u8>, M1Stats)> {
        self.result.take()
    }

    /// One unit of work; returns progress in 0..1.
    pub fn step<V: VolumeGrid>(&mut self, vol: &V, w: &M1Weights) -> Result<f32, String> {
        match std::mem::replace(&mut self.phase, Phase::Done) {
            Phase::FindBox => {
                self.phase = Phase::Master { ic: find_ic_box(vol)? };
                Ok(0.04)
            }
            Phase::Master { ic } => {
                let master = sample_master_for_weights(vol, &ic, w)?;
                let keep = self.tta.then(|| master.clone());
                self.phase = Phase::Net { ic, master: keep, vm: Vm::new_with_channels(master, w.in_ch), first: None };
                Ok(0.12)
            }
            Phase::Net { ic, master, mut vm, first } => {
                let frac = vm.step(w)?;
                let passes = if self.tta { 2.0 } else { 1.0 };
                let done_passes = if first.is_some() { 1.0 } else { 0.0 };
                let progress = 0.12 + 0.80 * (done_passes + frac) / passes;
                if !vm.done(w) {
                    self.phase = Phase::Net { ic, master, vm, first };
                    return Ok(progress);
                }
                let mc = vm.into_multiclass(w)?;
                let (pl, pr) = (mc.m1_l, mc.m1_r);
                let am = (w.n_cls >= 33).then_some(mc.argmax);
                self.phase = match (first, master) {
                    (None, Some(m)) => {
                        let flipped = flip_x(&m, w.in_ch, MASTER_DIMS);
                        Phase::Net { ic, master: None, vm: Vm::new_with_channels(flipped, w.in_ch), first: Some((pl, pr, am)) }
                    }
                    (Some((mut fl, mut fr, fam)), _) => {
                        merge_flipped(&mut fl, &mut fr, &pl, &pr);
                        Phase::Refine { ic, pl: fl, pr: fr, argmax: fam }
                    }
                    (None, None) => Phase::Refine { ic, pl, pr, argmax: am },
                };
                Ok(progress)
            }
            Phase::Refine { ic, pl, pr, argmax } => {
                let (mut mask, stats) = refine_m1_fullres(vol, &ic, &pl, &pr, self.left_id, self.right_id, self.fortran_order)?;
                if let Some(am) = argmax {
                    project_wholebrain_fullres(vol, &ic, &am, &mut mask, self.fortran_order)?;
                }
                self.result = Some((mask, stats));
                Ok(1.0)
            }
            Phase::Done => Ok(1.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_conv3(src: &Tensor, c_out: usize, w: &[f32], b: &[f32], relu: bool) -> Vec<f32> {
        let [nx, ny, nz] = src.dims;
        let yz = ny * nz;
        let vol = nx * yz;
        let mut out = vec![0.0f32; c_out * vol];
        for oc in 0..c_out {
            for x in 0..nx {
                for y in 0..ny {
                    for z in 0..nz {
                        let mut s = b[oc];
                        for ic in 0..src.c {
                            for dx in 0..3isize {
                                let ix = x as isize + dx - 1;
                                if ix < 0 || ix >= nx as isize { continue; }
                                for dy in 0..3isize {
                                    let iy = y as isize + dy - 1;
                                    if iy < 0 || iy >= ny as isize { continue; }
                                    for dz in 0..3isize {
                                        let iz = z as isize + dz - 1;
                                        if iz < 0 || iz >= nz as isize { continue; }
                                        let wi = (oc * src.c + ic) * 27 + (dx as usize * 3 + dy as usize) * 3 + dz as usize;
                                        let si = ic * vol + (ix as usize) * yz + (iy as usize) * nz + (iz as usize);
                                        s += w[wi] * src.data[si];
                                    }
                                }
                            }
                        }
                        if relu && s < 0.0 { s = 0.0; }
                        out[oc * vol + x * yz + y * nz + z] = s;
                    }
                }
            }
        }
        out
    }

    fn naive_conv1(src: &Tensor, c_out: usize, w: &[f32], b: &[f32], relu: bool) -> Vec<f32> {
        let vol = src.vol();
        let mut out = vec![0.0f32; c_out * vol];
        for oc in 0..c_out {
            for i in 0..vol {
                let mut s = b[oc];
                for ic in 0..src.c {
                    s += w[oc * src.c + ic] * src.data[ic * vol + i];
                }
                if relu && s < 0.0 { s = 0.0; }
                out[oc * vol + i] = s;
            }
        }
        out
    }

    #[test]
    fn parity_conv3_small_and_large_and_conv1() {
        let mk = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i.wrapping_mul(2654435761) ^ seed) % 1000) as f32) * 0.002 - 1.0).collect()
        };
        // 1. Small vol (<= 2048) with k_dim > 640 (tests KC-blocked branch!)
        {
            let dims = [4, 5, 6]; // vol = 120 (not multiple of 16!)
            let c_in = 25; // k_dim = 675 > 640
            let c_out = 10; // not multiple of 4!
            let src = Tensor { c: c_in, dims, data: mk(c_in * 120, 1) };
            let w = mk(c_out * c_in * 27, 2);
            let b = mk(c_out, 3);
            let got = conv3_full(&src, c_out, &w, &b, 1).data;
            let exp = naive_conv3(&src, c_out, &w, &b, true);
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "conv3_full small max_d = {max_d}");
        }
        // 2. Large vol (> 2048) with nz = 48 (exact 3x16) and nz = 20 (non-multiple)
        for &nz in &[48usize, 20usize] {
            let dims = [8, 15, nz]; // vol = 2400..5760 > 2048
            let c_in = 5;
            let c_out = 10;
            let vol = dims[0] * dims[1] * dims[2];
            let src = Tensor { c: c_in, dims, data: mk(c_in * vol, 11) };
            let w = mk(c_out * c_in * 27, 12);
            let b = mk(c_out, 13);
            let got = conv3_full(&src, c_out, &w, &b, 0).data;
            let exp = naive_conv3(&src, c_out, &w, &b, false);
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "conv3_full large nz={nz} max_d = {max_d}");
        }
        // 3. conv1 (ReLU & LeakyReLU)
        {
            let dims = [8, 10, 6];
            let c_in = 32;
            let c_out = 18;
            let src = Tensor { c: c_in, dims, data: mk(c_in * 480, 21) };
            let w = mk(c_out * c_in, 22);
            let b = mk(c_out, 23);
            let got = conv1(&src, c_out, &w, &b, 1).data;
            let exp = naive_conv1(&src, c_out, &w, &b, true);
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "conv1 max_d = {max_d}");
            let got_lr = conv1(&src, c_out, &w, &b, 2).data;
            let raw = naive_conv1(&src, c_out, &w, &b, false);
            let exp_lr: Vec<f32> = raw.iter().map(|&v| if v >= 0.0 { v } else { 0.1 * v }).collect();
            let max_lr = got_lr.iter().zip(&exp_lr).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_lr < 1e-4, "conv1 leaky_relu max_d = {max_lr}");
        }
        // 3b. conv3_dw (dil=1 & dil=2)
        for &dil in &[1usize, 2usize] {
            let dims = [6, 7, 8];
            let c = 5;
            let vol = 6 * 7 * 8;
            let src = Tensor { c, dims, data: mk(c * vol, 25 + dil) };
            let w = mk(c * 27, 26 + dil);
            let b = mk(c, 27 + dil);
            let act = if dil == 1 { 1u8 } else { 2u8 };
            let got = conv3_dw(&src, &w, &b, act, dil).data;
            let mut exp = vec![0.0f32; c * vol];
            for ch in 0..c {
                for x in 0..dims[0] {
                    for y in 0..dims[1] {
                        for z in 0..dims[2] {
                            let mut s = b[ch];
                            for dx in 0..3isize {
                                let ix = x as isize + (dx - 1) * dil as isize;
                                if ix < 0 || ix >= dims[0] as isize { continue; }
                                for dy in 0..3isize {
                                    let iy = y as isize + (dy - 1) * dil as isize;
                                    if iy < 0 || iy >= dims[1] as isize { continue; }
                                    for dz in 0..3isize {
                                        let iz = z as isize + (dz - 1) * dil as isize;
                                        if iz < 0 || iz >= dims[2] as isize { continue; }
                                        s += w[ch * 27 + (dx as usize * 3 + dy as usize) * 3 + dz as usize]
                                            * src.data[ch * vol + (ix as usize * dims[1] + iy as usize) * dims[2] + iz as usize];
                                    }
                                }
                            }
                            exp[ch * vol + (x * dims[1] + y) * dims[2] + z] = apply_act(s, act);
                        }
                    }
                }
            }
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "conv3_dw dil={dil} max_d = {max_d}");
        }
        // 3c. upsample2_trilinear_concat exact 3D trilinear reference
        {
            let low_dims = [4, 5, 3];
            let hi_dims = [8, 10, 6];
            let c_lo = 3;
            let c_sk = 2;
            let low = Tensor { c: c_lo, dims: low_dims, data: mk(c_lo * 60, 41) };
            let skip = Tensor { c: c_sk, dims: hi_dims, data: mk(c_sk * 480, 42) };
            let got = upsample2_trilinear_concat(&low, skip).unwrap();
            assert_eq!(got.c, c_lo + c_sk);
            assert_eq!(got.dims, hi_dims);
            let mut max_d = 0.0f32;
            for ch in 0..c_lo {
                let s_ch = &low.data[ch * 60..(ch + 1) * 60];
                for x in 0..hi_dims[0] {
                    let ux = (0.5 * x as f32 - 0.25).clamp(0.0, (low_dims[0] - 1) as f32);
                    let x0 = ux.floor() as usize; let x1 = (x0 + 1).min(low_dims[0] - 1); let wx = ux - x0 as f32;
                    for y in 0..hi_dims[1] {
                        let uy = (0.5 * y as f32 - 0.25).clamp(0.0, (low_dims[1] - 1) as f32);
                        let y0 = uy.floor() as usize; let y1 = (y0 + 1).min(low_dims[1] - 1); let wy = uy - y0 as f32;
                        for z in 0..hi_dims[2] {
                            let uz = (0.5 * z as f32 - 0.25).clamp(0.0, (low_dims[2] - 1) as f32);
                            let z0 = uz.floor() as usize; let z1 = (z0 + 1).min(low_dims[2] - 1); let wz = uz - z0 as f32;
                            let at = |ix: usize, iy: usize, iz: usize| s_ch[(ix * low_dims[1] + iy) * low_dims[2] + iz];
                            let exp = (1.0 - wx) * ((1.0 - wy) * ((1.0 - wz) * at(x0, y0, z0) + wz * at(x0, y0, z1))
                                + wy * ((1.0 - wz) * at(x0, y1, z0) + wz * at(x0, y1, z1)))
                                + wx * ((1.0 - wy) * ((1.0 - wz) * at(x1, y0, z0) + wz * at(x1, y0, z1))
                                + wy * ((1.0 - wz) * at(x1, y1, z0) + wz * at(x1, y1, z1)));
                            let gv = got.data[ch * 480 + (x * hi_dims[1] + y) * hi_dims[2] + z];
                            max_d = max_d.max((gv - exp).abs());
                        }
                    }
                }
            }
            assert!(max_d < 1e-5, "upsample2_trilinear_concat max_d = {max_d}");
        }
        // 3d. SE block exact check
        {
            let dims = [4, 5, 3];
            let c = 8;
            let mid = 4;
            let vol = 60;
            let mut t = Tensor { c, dims, data: mk(c * vol, 51) };
            let orig = t.data.clone();
            let w1 = mk(mid * c, 52);
            let b1 = mk(mid, 53);
            let w2 = mk(c * mid, 54);
            let b2 = mk(c, 55);
            se_apply(&mut t, mid, 2, &w1, &b1, &w2, &b2);
            // Spot-check channel 0 scaling factor is constant across all spatial positions
            let r0 = t.data[0] / orig[0];
            for i in 1..vol {
                if orig[i].abs() > 1e-2 {
                    assert!(((t.data[i] / orig[i]) - r0).abs() < 1e-5);
                }
            }
        }
        // 3e. conv3_dw5 exact 5x5x5 depthwise reference
        {
            let dims = [6, 7, 8];
            let c = 4;
            let vol = 6 * 7 * 8;
            let src = Tensor { c, dims, data: mk(c * vol, 61) };
            let w = mk(c * 125, 62);
            let b = mk(c, 63);
            let got = conv3_dw5(&src, &w, &b, 2).data;
            let mut exp = vec![0.0f32; c * vol];
            for ch in 0..c {
                for x in 0..dims[0] {
                    for y in 0..dims[1] {
                        for z in 0..dims[2] {
                            let mut s = b[ch];
                            for dx in 0..5isize {
                                let ix = x as isize + dx - 2;
                                if ix < 0 || ix >= dims[0] as isize { continue; }
                                for dy in 0..5isize {
                                    let iy = y as isize + dy - 2;
                                    if iy < 0 || iy >= dims[1] as isize { continue; }
                                    for dz in 0..5isize {
                                        let iz = z as isize + dz - 2;
                                        if iz < 0 || iz >= dims[2] as isize { continue; }
                                        s += w[ch * 125 + (dx as usize * 5 + dy as usize) * 5 + dz as usize]
                                            * src.data[ch * vol + (ix as usize * dims[1] + iy as usize) * dims[2] + iz as usize];
                                    }
                                }
                            }
                            exp[ch * vol + (x * dims[1] + y) * dims[2] + z] = apply_act(s, 2);
                        }
                    }
                }
            }
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-4, "conv3_dw5 max_d = {max_d}");
        }
        // 3f. mhsa_apply exact naive 3D attention reference
        {
            let dims = [3, 4, 2];
            let n = 24;
            let c = 8;
            let n_heads = 2;
            let hd_dim = 4;
            let mut t = Tensor { c, dims, data: mk(c * n, 71) };
            let orig = t.data.clone();
            let pos_w = mk(c * 6, 72);
            let ln_w = mk(c, 73);
            let ln_b = mk(c, 74);
            let qkv_w = mk(3 * c * c, 75);
            let qkv_b = mk(3 * c, 76);
            let out_w = mk(c * c, 77);
            let out_b = mk(c, 78);
            mhsa_apply(&mut t, n_heads, &pos_w, &ln_w, &ln_b, &qkv_w, &qkv_b, &out_w, &out_b);

            // Naive reference
            let mut h = vec![0.0f32; n * c];
            for x in 0..dims[0] {
                let gx = (x as f32 + 0.5) / dims[0] as f32 * 2.0 - 1.0;
                for y in 0..dims[1] {
                    let gy = (y as f32 + 0.5) / dims[1] as f32 * 2.0 - 1.0;
                    for z in 0..dims[2] {
                        let gz = (z as f32 + 0.5) / dims[2] as f32 * 2.0 - 1.0;
                        let f6 = [gx, gy, gz, gx * gx, gy * gy, gz * gz];
                        let p = (x * dims[1] + y) * dims[2] + z;
                        let mut v = vec![0.0f32; c];
                        for ch in 0..c {
                            let mut pv = 0.0f32;
                            for k in 0..6 { pv += pos_w[ch * 6 + k] * f6[k]; }
                            v[ch] = orig[ch * n + p] + pv;
                        }
                        let mean = v.iter().copied().sum::<f32>() / c as f32;
                        let var = v.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / c as f32;
                        let istd = 1.0 / (var + 1e-5).sqrt();
                        for ch in 0..c {
                            h[p * c + ch] = (v[ch] - mean) * istd * ln_w[ch] + ln_b[ch];
                        }
                    }
                }
            }
            let mut qkv = vec![0.0f32; n * 3 * c];
            for i in 0..n {
                for oc in 0..3 * c {
                    let mut s = qkv_b[oc];
                    for ic in 0..c { s += qkv_w[oc * c + ic] * h[i * c + ic]; }
                    qkv[i * 3 * c + oc] = s;
                }
            }
            let mut ao = vec![0.0f32; n * c];
            let sc = 1.0 / (hd_dim as f32).sqrt();
            for hd in 0..n_heads {
                for i in 0..n {
                    let mut scs = vec![0.0f32; n];
                    let mut mx = f32::NEG_INFINITY;
                    for j in 0..n {
                        let mut d = 0.0f32;
                        for k in 0..hd_dim {
                            d += qkv[i * 3 * c + hd * hd_dim + k] * qkv[j * 3 * c + c + hd * hd_dim + k];
                        }
                        scs[j] = d * sc;
                        mx = mx.max(scs[j]);
                    }
                    let sm: f32 = scs.iter().map(|&v| (v - mx).exp()).sum();
                    for k in 0..hd_dim {
                        let mut s = 0.0f32;
                        for j in 0..n {
                            s += ((scs[j] - mx).exp() / sm) * qkv[j * 3 * c + 2 * c + hd * hd_dim + k];
                        }
                        ao[i * c + hd * hd_dim + k] = s;
                    }
                }
            }
            let mut max_d = 0.0f32;
            for i in 0..n {
                for oc in 0..c {
                    let mut s = out_b[oc];
                    for ic in 0..c { s += out_w[oc * c + ic] * ao[i * c + ic]; }
                    let exp_v = orig[oc * n + i] + s;
                    max_d = max_d.max((t.data[oc * n + i] - exp_v).abs());
                }
            }
            assert!(max_d < 1e-4, "mhsa_apply max_d = {max_d}");
        }
        // 4. gaussian_filter_3d with sigmas[2] == 0.0 and r = 7!
        {
            let dims = [16, 18, 12];
            let n = 16 * 18 * 12;
            let src = mk(n, 31);
            let got = gaussian_filter_3d(&src, dims, [1.63, 1.63, 0.0]);
            // Naive 3D separable reference
            let apply_axis = |inp: &[f32], axis: usize, sigma: f64| -> Vec<f32> {
                let k: Vec<f32> = crate::img::gaussian_kernel_1d(sigma, 4.0).into_iter().map(|v| v as f32).collect();
                let r = (k.len() / 2) as isize;
                let mut out = vec![0.0f32; n];
                let [nx, ny, nz] = dims;
                for x in 0..nx {
                    for y in 0..ny {
                        for z in 0..nz {
                            let mut s = 0.0f32;
                            for (ki, &wv) in k.iter().enumerate() {
                                let d = ki as isize - r;
                                let (xx, yy, zz) = match axis {
                                    0 => (crate::img::reflect_idx(x as isize + d, nx), y, z),
                                    1 => (x, crate::img::reflect_idx(y as isize + d, ny), z),
                                    _ => (x, y, crate::img::reflect_idx(z as isize + d, nz)),
                                };
                                s += wv * inp[(xx * ny + yy) * nz + zz];
                            }
                            out[(x * ny + y) * nz + z] = s;
                        }
                    }
                }
                out
            };
            let t1 = apply_axis(&src, 1, 1.63);
            let exp = apply_axis(&t1, 0, 1.63);
            let max_d = got.iter().zip(&exp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-5, "gaussian_filter_3d max_d = {max_d}");
        }

        // 5. Streaming [Op::Pw, Op::D2s] + 33-class softmax exact parity vs materialized path
        {
            let dims = [16, 16, 16];
            let hdims = [8, 8, 8];
            let c_in = 12;
            let n_cls = 33;
            let hv = hdims[0] * hdims[1] * hdims[2];
            let ov = dims[0] * dims[1] * dims[2];
            let inp = mk(c_in * hv, 91);
            let pw_w = mk((n_cls * 8) * c_in, 92);
            let pw_b = mk(n_cls * 8, 93);
            let weights = M1Weights {
                dims,
                n_cls,
                in_ch: c_in,
                gm_ch: false,
                ops: vec![
                    Op::Pw { c_in, c_out: n_cls * 8, act: 0, w: pw_w.clone(), b: pw_b.clone() },
                    Op::D2s,
                ],
            };
            let mut vm = Vm::new_with_dims(inp.clone(), c_in, hdims);
            while !vm.done(&weights) {
                vm.step(&weights).unwrap();
            }
            let got = vm.into_multiclass(&weights).unwrap();

            // Reference materialized conv1 -> depth_to_space -> softmax
            let t0 = Tensor { c: c_in, dims: hdims, data: inp };
            let t1 = conv1(&t0, n_cls * 8, &pw_w, &pw_b, 0);
            let t2 = depth_to_space(&t1);
            let mut max_d = 0.0f32;
            let mut max_b = 0.0f32;
            for i in 0..ov {
                let mut mx = f32::NEG_INFINITY;
                let mut best_c = 0usize;
                for c in 0..n_cls {
                    let v = t2.data[c * ov + i];
                    if v > mx { mx = v; best_c = c; }
                }
                let mut sm = 0.0f32;
                for c in 0..n_cls { sm += (t2.data[c * ov + i] - mx).exp(); }
                let p1 = (t2.data[ov + i] - mx).exp() / sm;
                let p2 = (t2.data[2 * ov + i] - mx).exp() / sm;
                let p3 = (t2.data[3 * ov + i] - mx).exp() / sm;
                let p4 = (t2.data[4 * ov + i] - mx).exp() / sm;
                assert_eq!(got.argmax[i] as usize, best_c, "argmax mismatch at voxel {i}");
                max_d = max_d.max((got.m1_l[i] - (p1 + p3)).abs()).max((got.m1_r[i] - (p2 + p4)).abs());
                max_b = max_b.max((got.ba4_l[i] - p1).abs()).max((got.ba4_r[i] - p2).abs());
            }
            assert!(max_d < 1e-6 && max_b < 1e-6, "streaming 33-cls parity max_d={max_d} max_b={max_b}");
        }

        // 6. project_wholebrain_fullres preserves M1 (3/4), gates bone/air, maps cls 5..=32 -> 11..=38
        {
            struct DummyGrid { dims: [usize; 3], data: Vec<f32> }
            impl VolumeGrid for DummyGrid {
                fn dims(&self) -> [usize; 3] { self.dims }
                fn spacing(&self) -> [f64; 3] { [1.0, 1.0, 1.0] }
                fn affine(&self) -> Mat4 {
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                }
                fn get_f32(&self, x: usize, y: usize, z: usize) -> f32 {
                    self.data[(z * self.dims[1] + y) * self.dims[0] + x]
                }
            }
            let dims = [4, 4, 4];
            let mut data = vec![35.0f32; 64]; // normal brain HU
            data[0] = -1000.0; // air -> must remain 0
            data[1] = 600.0;   // bone -> must remain 0
            let grid = DummyGrid { dims, data };
            let ic = IcBox {
                lo_w: [0.0, 0.0, 0.0],
                hi_w: [4.0, 4.0, 4.0],
                hu_shift: 0.0,
                top_area_cm2: 100.0,
                bridged: false,
                faint_bone: false,
                skull_gap_mm: 8.0,
                slab_cm3: 500.0,
            };
            let [bx, by, bz] = MASTER_DIMS;
            let mut argmax = vec![13u8; bx * by * bz]; // Broca_L -> 13 + 6 = 19
            argmax[0] = 5; // S1_L -> 5 + 6 = 11
            let mut out = vec![0u8; 64];
            out[2] = 3; // existing refined M1_L -> must NOT be overwritten
            project_wholebrain_fullres(&grid, &ic, &argmax, &mut out, true).unwrap();
            assert_eq!(out[0], 0, "air must be gated out");
            assert_eq!(out[1], 0, "bone must be gated out");
            assert_eq!(out[2], 3, "existing M1 must not be overwritten");
            assert_eq!(out[3], 19, "brain tissue voxel must get cls + 6");

            // Also verify 101-class PIGMENT-101 class IDs (cls 5..=100 -> label IDs 11..=106)
            let mut argmax101 = vec![100u8; bx * by * bz]; // cls 100 -> 106
            argmax101[0] = 68; // cls 68 -> 74
            let mut out101 = vec![0u8; 64];
            out101[2] = 4; // existing M1_R must stay 4
            project_wholebrain_fullres(&grid, &ic, &argmax101, &mut out101, true).unwrap();
            assert_eq!(out101[0], 0, "101-cls air must be gated out");
            assert_eq!(out101[1], 0, "101-cls bone must be gated out");
            assert_eq!(out101[2], 4, "101-cls existing M1_R must not be overwritten");
            assert_eq!(out101[3], 106, "101-cls cls 100 must map to 106");
        }

        // 7. Streaming [Op::Pw, Op::D2s] + 101-class PIGMENT-101 softmax & merge_m1 exact parity
        {
            let dims = [16, 16, 16];
            let hdims = [8, 8, 8];
            let c_in = 8;
            let n_cls = 101;
            let hv = hdims[0] * hdims[1] * hdims[2];
            let ov = dims[0] * dims[1] * dims[2];
            let inp = mk(c_in * hv, 101);
            let pw_w = mk((n_cls * 8) * c_in, 102);
            let pw_b = mk(n_cls * 8, 103);
            let weights = M1Weights {
                dims,
                n_cls,
                in_ch: c_in,
                gm_ch: false,
                ops: vec![
                    Op::Pw { c_in, c_out: n_cls * 8, act: 0, w: pw_w.clone(), b: pw_b.clone() },
                    Op::D2s,
                ],
            };
            let mut vm = Vm::new_with_dims(inp.clone(), c_in, hdims);
            while !vm.done(&weights) {
                vm.step(&weights).unwrap();
            }
            let got = vm.into_multiclass(&weights).unwrap();
            assert_eq!(got.n_cls, 101);

            let t0 = Tensor { c: c_in, dims: hdims, data: inp };
            let t1 = conv1(&t0, n_cls * 8, &pw_w, &pw_b, 0);
            let t2 = depth_to_space(&t1);
            let mut max_d = 0.0f32;
            let mut max_b = 0.0f32;
            for i in 0..ov {
                let mut mx = f32::NEG_INFINITY;
                let mut best_c = 0usize;
                for c in 0..n_cls {
                    let v = t2.data[c * ov + i];
                    if v > mx { mx = v; best_c = c; }
                }
                let mut sm = 0.0f32;
                for c in 0..n_cls { sm += (t2.data[c * ov + i] - mx).exp(); }
                let p1 = (t2.data[ov + i] - mx).exp() / sm;
                let p2 = (t2.data[2 * ov + i] - mx).exp() / sm;
                let p3 = (t2.data[3 * ov + i] - mx).exp() / sm;
                let p4 = (t2.data[4 * ov + i] - mx).exp() / sm;
                assert_eq!(got.argmax[i] as usize, best_c, "101-cls argmax mismatch at voxel {i}");
                max_d = max_d.max((got.m1_l[i] - (p1 + p3)).abs()).max((got.m1_r[i] - (p2 + p4)).abs());
                max_b = max_b.max((got.ba4_l[i] - p1).abs()).max((got.ba4_r[i] - p2).abs());
            }
            assert!(max_d < 1e-6 && max_b < 1e-6, "streaming 101-cls parity max_d={max_d} max_b={max_b}");
        }
    }
}
