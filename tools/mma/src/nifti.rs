//! Full NIfTI-1 (.nii / .nii.gz) reader & writer with exact nibabel-compatible
//! canonical RAS+ reorientation and 4x4 affine preservation (including gantry tilt/shear).

use crate::img::trilinear_sample_c;
use crate::math::{mat4_mul, Mat4};
use crate::tree::VolumeGrid;
use flate2::read::MultiGzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

pub struct CanonicalVolume {
    /// Flattened f32 voxel array in canonical RAS+ C-order: idx = (x * ny + y) * nz + z.
    pub data: Vec<f32>,
    /// Canonical RAS+ dimensions [nx, ny, nz].
    pub dims: [usize; 3],
    /// Exact 4x4 voxel -> world (RAS+ mm) canonical affine.
    pub affine: Mat4,
    /// Voxel spacing [sx, sy, sz] in mm (Euclidean column norms of canonical affine).
    pub spacing: [f64; 3],
    /// Metadata to write masks back in exact native on-disk orientation & header.
    pub native: NativeHeaderInfo,
}

pub struct NativeHeaderInfo {
    pub raw_header: [u8; 348],
    pub little: bool,
    pub src_dims: [usize; 3],
    /// For each canonical axis a in 0..3, which source axis it came from.
    pub src_of_can: [usize; 3],
    /// Whether canonical axis a is reversed relative to source axis `src_of_can[a]`.
    pub flip_can: [bool; 3],
}

impl CanonicalVolume {
    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (x * self.dims[1] + y) * self.dims[2] + z
    }
}

impl VolumeGrid for CanonicalVolume {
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
        self.data[self.idx(x, y, z)]
    }
    #[inline]
    fn sample_trilinear(&self, x: f64, y: f64, z: f64, cval: f32) -> f32 {
        trilinear_sample_c(&self.data, self.dims, x, y, z, cval)
    }
}

fn read_i16(h: &[u8; 348], off: usize, little: bool) -> i16 {
    let b = [h[off], h[off + 1]];
    if little {
        i16::from_le_bytes(b)
    } else {
        i16::from_be_bytes(b)
    }
}

fn read_f32(h: &[u8; 348], off: usize, little: bool) -> f32 {
    let b = [h[off], h[off + 1], h[off + 2], h[off + 3]];
    if little {
        f32::from_le_bytes(b)
    } else {
        f32::from_be_bytes(b)
    }
}

fn write_i16(h: &mut [u8; 348], off: usize, val: i16, little: bool) {
    let b = if little { val.to_le_bytes() } else { val.to_be_bytes() };
    h[off] = b[0];
    h[off + 1] = b[1];
}

fn write_f32(h: &mut [u8; 348], off: usize, val: f32, little: bool) {
    let b = if little { val.to_le_bytes() } else { val.to_be_bytes() };
    h[off..off + 4].copy_from_slice(&b);
}

fn best_affine_from_header(h: &[u8; 348], little: bool) -> Mat4 {
    let pix = [
        read_f32(h, 80, little) as f64,
        read_f32(h, 84, little) as f64,
        read_f32(h, 88, little) as f64,
    ];
    let qform_code = read_i16(h, 252, little);
    let sform_code = read_i16(h, 254, little);

    let mut aff = [[0.0f64; 4]; 4];
    aff[3][3] = 1.0;

    if sform_code > 0 {
        for j in 0..4 {
            aff[0][j] = read_f32(h, 280 + 4 * j, little) as f64;
            aff[1][j] = read_f32(h, 296 + 4 * j, little) as f64;
            aff[2][j] = read_f32(h, 312 + 4 * j, little) as f64;
        }
    } else if qform_code > 0 {
        let b = read_f32(h, 256, little) as f64;
        let c = read_f32(h, 260, little) as f64;
        let d = read_f32(h, 264, little) as f64;
        let a = (1.0 - b * b - c * c - d * d).max(0.0).sqrt();
        let qfac = if read_f32(h, 76, little) < 0.0 { -1.0 } else { 1.0 };
        let r = [
            [a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c)],
            [2.0 * (b * c + a * d), a * a + c * c - b * b - d * d, 2.0 * (c * d - a * b)],
            [2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a + d * d - c * c - b * b],
        ];
        let s = [pix[0], pix[1], pix[2] * qfac];
        for w in 0..3 {
            for v in 0..3 {
                aff[w][v] = r[w][v] * s[v];
            }
        }
        aff[0][3] = read_f32(h, 268, little) as f64;
        aff[1][3] = read_f32(h, 272, little) as f64;
        aff[2][3] = read_f32(h, 276, little) as f64;
    } else {
        for k in 0..3 {
            aff[k][k] = if pix[k].is_finite() && pix[k].abs() > 1e-6 {
                pix[k].abs()
            } else {
                1.0
            };
        }
        return aff;
    }

    let valid = (0..3).all(|j| {
        let n = (aff[0][j].powi(2) + aff[1][j].powi(2) + aff[2][j].powi(2)).sqrt();
        n.is_finite() && n > 1e-6
    });
    if !valid {
        aff = [[0.0; 4]; 4];
        aff[3][3] = 1.0;
        for k in 0..3 {
            aff[k][k] = if pix[k].is_finite() && pix[k].abs() > 1e-6 {
                pix[k].abs()
            } else {
                1.0
            };
        }
    }
    aff
}

/// Closest canonical RAS+ permutation & sign flips matching `nib.as_closest_canonical`.
/// Evaluates all 6 permutations of 3 axes over unit-normalized linear columns.
fn closest_canonical_orientation(aff: &Mat4) -> ([usize; 3], [bool; 3]) {
    let mut u = [[0.0f64; 3]; 3];
    for j in 0..3 {
        let n = (aff[0][j].powi(2) + aff[1][j].powi(2) + aff[2][j].powi(2)).sqrt().max(1e-12);
        for w in 0..3 {
            u[w][j] = aff[w][j] / n;
        }
    }
    const PERMS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut best_score = -1.0f64;
    let mut best_perm = [0, 1, 2];
    for p in PERMS {
        let score = u[0][p[0]].abs() + u[1][p[1]].abs() + u[2][p[2]].abs();
        if score > best_score {
            best_score = score;
            best_perm = p;
        }
    }
    let flip = [
        u[0][best_perm[0]] < 0.0,
        u[1][best_perm[1]] < 0.0,
        u[2][best_perm[2]] < 0.0,
    ];
    (best_perm, flip)
}

pub fn load_canonical_ras(path: &Path) -> Result<CanonicalVolume, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut br = BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 2];
    br.read_exact(&mut magic)
        .map_err(|e| format!("read magic {}: {e}", path.display()))?;
    let is_gz = magic == [0x1f, 0x8b];

    // Rewind to start
    let f2 = File::open(path).map_err(|e| format!("reopen {}: {e}", path.display()))?;
    let br2 = BufReader::with_capacity(1 << 20, f2);
    let mut src: Box<dyn Read> = if is_gz {
        Box::new(MultiGzDecoder::new(br2))
    } else {
        Box::new(br2)
    };

    let mut h = [0u8; 348];
    src.read_exact(&mut h)
        .map_err(|e| format!("read NIfTI header {}: {e}", path.display()))?;
    let hdr_size = [h[0], h[1], h[2], h[3]];
    let little = if i32::from_le_bytes(hdr_size) == 348 {
        true
    } else if i32::from_be_bytes(hdr_size) == 348 {
        false
    } else {
        return Err(format!("not a NIfTI-1 file: {}", path.display()));
    };
    if &h[344..347] != b"n+1" {
        return Err(format!("unsupported NIfTI variant in {}", path.display()));
    }

    let ndim = read_i16(&h, 40, little);
    let d1 = read_i16(&h, 42, little);
    let d2 = read_i16(&h, 44, little);
    let d3 = read_i16(&h, 46, little);
    if ndim < 3 || d1 < 1 || d2 < 1 || d3 < 1 {
        return Err(format!("invalid NIfTI dims [{d1}, {d2}, {d3}] (ndim={ndim})"));
    }
    let src_dims = [d1 as usize, d2 as usize, d3 as usize];
    let n_vox = src_dims[0] * src_dims[1] * src_dims[2];
    if n_vox > 900_000_000 {
        return Err(format!("volume too large: {n_vox} voxels"));
    }

    let dtype = read_i16(&h, 70, little);
    let bpv: usize = match dtype {
        2 | 256 => 1,
        4 | 512 => 2,
        8 | 768 | 16 => 4,
        64 => 8,
        t => return Err(format!("unsupported NIfTI datatype {t}")),
    };

    let mut slope = read_f32(&h, 112, little);
    let mut inter = read_f32(&h, 116, little);
    if !slope.is_finite() || slope == 0.0 || !inter.is_finite() {
        slope = 1.0;
        inter = 0.0;
    }

    let orig_aff = best_affine_from_header(&h, little);
    let (src_of_can, flip_can) = closest_canonical_orientation(&orig_aff);

    // Canonical dimensions and affine A_can = orig_aff * T
    let out_dims = [
        src_dims[src_of_can[0]],
        src_dims[src_of_can[1]],
        src_dims[src_of_can[2]],
    ];
    let mut t_mat = [[0.0f64; 4]; 4];
    t_mat[3][3] = 1.0;
    for can_a in 0..3 {
        let sa = src_of_can[can_a];
        if flip_can[can_a] {
            t_mat[sa][can_a] = -1.0;
            t_mat[sa][3] = (src_dims[sa] - 1) as f64;
        } else {
            t_mat[sa][can_a] = 1.0;
        }
    }
    let can_aff = mat4_mul(&orig_aff, &t_mat);
    let spacing = [
        (can_aff[0][0].powi(2) + can_aff[1][0].powi(2) + can_aff[2][0].powi(2)).sqrt(),
        (can_aff[0][1].powi(2) + can_aff[1][1].powi(2) + can_aff[2][1].powi(2)).sqrt(),
        (can_aff[0][2].powi(2) + can_aff[1][2].powi(2) + can_aff[2][2].powi(2)).sqrt(),
    ];

    // Map source axes (0=i, 1=j, 2=k in NIfTI Fortran order, i fastest) -> C-order canonical [x][y][z]
    // Canonical flat index = (x * ny + y) * nz + z -> strides: [ny*nz, nz, 1]
    let out_stride = [
        (out_dims[1] * out_dims[2]) as isize,
        out_dims[2] as isize,
        1isize,
    ];
    let mut src_stride = [0isize; 3];
    let mut base = 0isize;
    for can_a in 0..3 {
        let sa = src_of_can[can_a];
        if flip_can[can_a] {
            src_stride[sa] = -out_stride[can_a];
            base += (src_dims[sa] as isize - 1) * out_stride[can_a];
        } else {
            src_stride[sa] = out_stride[can_a];
        }
    }

    let vox_offset = read_f32(&h, 108, little);
    let skip = if vox_offset.is_finite() && vox_offset > 348.0 {
        vox_offset as u64 - 348
    } else {
        4
    };
    io::copy(&mut (&mut src).take(skip), &mut io::sink())
        .map_err(|e| format!("skip vox_offset: {e}"))?;

    let mut data = vec![0.0f32; n_vox];
    let slice_bytes = src_dims[0] * src_dims[1] * bpv;
    let mut slice_buf = vec![0u8; slice_bytes];
    let (snx, sny, snz) = (src_dims[0], src_dims[1], src_dims[2]);
    let (s0, s1, s2) = (src_stride[0], src_stride[1], src_stride[2]);

    for k in 0..snz {
        src.read_exact(&mut slice_buf)
            .map_err(|e| format!("truncated NIfTI slice {k}/{snz}: {e}"))?;
        let base_k = base + (k as isize) * s2;

        macro_rules! decode_slice {
            ($n:expr, $conv:expr) => {{
                let mut chunks = slice_buf.chunks_exact($n);
                for j in 0..sny {
                    let mut dst = base_k + (j as isize) * s1;
                    for _ in 0..snx {
                        let raw: f32 = $conv(chunks.next().unwrap());
                        data[dst as usize] = raw * slope + inter;
                        dst += s0;
                    }
                }
            }};
        }

        match (dtype, little) {
            (2, _) => decode_slice!(1, |b: &[u8]| b[0] as f32),
            (256, _) => decode_slice!(1, |b: &[u8]| b[0] as i8 as f32),
            (4, true) => decode_slice!(2, |b: &[u8]| i16::from_le_bytes([b[0], b[1]]) as f32),
            (4, false) => decode_slice!(2, |b: &[u8]| i16::from_be_bytes([b[0], b[1]]) as f32),
            (512, true) => decode_slice!(2, |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) as f32),
            (512, false) => decode_slice!(2, |b: &[u8]| u16::from_be_bytes([b[0], b[1]]) as f32),
            (8, true) => decode_slice!(4, |b: &[u8]| {
                i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32
            }),
            (8, false) => decode_slice!(4, |b: &[u8]| {
                i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32
            }),
            (768, true) => decode_slice!(4, |b: &[u8]| {
                u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32
            }),
            (768, false) => decode_slice!(4, |b: &[u8]| {
                u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32
            }),
            (16, true) => decode_slice!(4, |b: &[u8]| {
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }),
            (16, false) => decode_slice!(4, |b: &[u8]| {
                f32::from_be_bytes([b[0], b[1], b[2], b[3]])
            }),
            (_, true) => decode_slice!(8, |b: &[u8]| {
                f64::from_le_bytes(b.try_into().unwrap()) as f32
            }),
            (_, false) => decode_slice!(8, |b: &[u8]| {
                f64::from_be_bytes(b.try_into().unwrap()) as f32
            }),
        }
    }

    Ok(CanonicalVolume {
        data,
        dims: out_dims,
        affine: can_aff,
        spacing,
        native: NativeHeaderInfo {
            raw_header: h,
            little,
            src_dims,
            src_of_can,
            flip_can,
        },
    })
}

/// Write a canonical-order `u8` mask back to `.nii.gz` in exact native on-disk order & header.
pub fn save_canonical_mask_u8_gz(
    path: &Path,
    can_mask: &[u8],
    can_dims: [usize; 3],
    native: &NativeHeaderInfo,
) -> Result<(), String> {
    let mut hdr = native.raw_header;
    let little = native.little;
    write_i16(&mut hdr, 40, 3, little); // ndim = 3
    write_i16(&mut hdr, 48, 1, little); // dim[4] = 1
    write_i16(&mut hdr, 70, 2, little); // DT_UINT8
    write_i16(&mut hdr, 72, 8, little); // bitpix = 8
    write_f32(&mut hdr, 108, 352.0, little); // vox_offset = 352
    write_f32(&mut hdr, 112, 1.0, little); // scl_slope = 1
    write_f32(&mut hdr, 116, 0.0, little); // scl_inter = 0

    let (snx, sny, snz) = (native.src_dims[0], native.src_dims[1], native.src_dims[2]);
    let out_stride = [
        (can_dims[1] * can_dims[2]) as isize,
        can_dims[2] as isize,
        1isize,
    ];
    let mut src_stride = [0isize; 3];
    let mut base = 0isize;
    for can_a in 0..3 {
        let sa = native.src_of_can[can_a];
        if native.flip_can[can_a] {
            src_stride[sa] = -out_stride[can_a];
            base += (native.src_dims[sa] as isize - 1) * out_stride[can_a];
        } else {
            src_stride[sa] = out_stride[can_a];
        }
    }

    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut gz = GzEncoder::new(BufWriter::with_capacity(1 << 20, f), Compression::fast());
    gz.write_all(&hdr).map_err(|e| e.to_string())?;
    gz.write_all(&[0u8; 4]).map_err(|e| e.to_string())?; // 4-byte NIfTI extension flag

    let mut slice_out = vec![0u8; snx * sny];
    let (s0, s1, s2) = (src_stride[0], src_stride[1], src_stride[2]);
    for k in 0..snz {
        let base_k = base + (k as isize) * s2;
        let mut p = 0usize;
        for j in 0..sny {
            let mut src_idx = base_k + (j as isize) * s1;
            for _ in 0..snx {
                slice_out[p] = can_mask[src_idx as usize];
                p += 1;
                src_idx += s0;
            }
        }
        gz.write_all(&slice_out).map_err(|e| e.to_string())?;
    }
    gz.finish().map_err(|e| e.to_string())?;
    Ok(())
}
