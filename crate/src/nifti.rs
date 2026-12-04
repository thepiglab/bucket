//! Streaming NIfTI-1 (.nii / .nii.gz) reader.
//!
//! Voxels are decoded one source slice at a time straight into a canonical RAS+
//! volume, so the loader can be driven in small time slices from the UI thread and
//! never holds a second full-size copy of the data.

use crate::volume::Volume;
use flate2::bufread::MultiGzDecoder;
use std::io::{self, Cursor, Read};

pub struct Loader {
    src: Box<dyn Read>,
    nx: usize,
    ny: usize,
    nz: usize,
    dtype: i16,
    little: bool,
    slope: f32,
    inter: f32,
    out_dims: [usize; 3],
    spacing: [f32; 3],
    can_affine: [[f64; 4]; 4],
    stride: [isize; 3],
    base: isize,
    data: Vec<i16>,
    k: usize,
    buf: Vec<u8>,
}

impl Loader {
    pub fn new(bytes: Vec<u8>) -> Result<Loader, String> {
        let gz = bytes.len() > 2 && bytes[0] == 0x1f && bytes[1] == 0x8b;
        let mut src: Box<dyn Read> = if gz {
            Box::new(MultiGzDecoder::new(Cursor::new(bytes)))
        } else {
            Box::new(Cursor::new(bytes))
        };

        let mut h = [0u8; 348];
        src.read_exact(&mut h).map_err(|_| "not a NIfTI file")?;
        let size = [h[0], h[1], h[2], h[3]];
        let little = if i32::from_le_bytes(size) == 348 {
            true
        } else if i32::from_be_bytes(size) == 348 {
            false
        } else {
            return Err("not a NIfTI-1 file".into());
        };
        if &h[344..347] != b"n+1" {
            return Err("unsupported NIfTI variant (expected single-file .nii)".into());
        }
        let i16_at = |o: usize| {
            let b = [h[o], h[o + 1]];
            if little { i16::from_le_bytes(b) } else { i16::from_be_bytes(b) }
        };
        let f32_at = |o: usize| {
            let b = [h[o], h[o + 1], h[o + 2], h[o + 3]];
            if little { f32::from_le_bytes(b) } else { f32::from_be_bytes(b) }
        };

        let (ndim, d1, d2, d3) = (i16_at(40), i16_at(42), i16_at(44), i16_at(46));
        if ndim < 3 || d1 < 1 || d2 < 1 || d3 < 1 {
            return Err("expected a 3D volume".into());
        }
        let (nx, ny, nz) = (d1 as usize, d2 as usize, d3 as usize);
        if nx * ny * nz > 900_000_000 {
            return Err("volume too large".into());
        }

        let dtype = i16_at(70);
        let bpv = match dtype {
            2 | 256 => 1,
            4 | 512 => 2,
            8 | 768 | 16 => 4,
            64 => 8,
            t => return Err(format!("unsupported NIfTI datatype {t}")),
        };

        let mut slope = f32_at(112);
        let mut inter = f32_at(116);
        if !slope.is_finite() || slope == 0.0 || !inter.is_finite() {
            slope = 1.0;
            inter = 0.0;
        }

        // Voxel → world (RAS+ mm) rotation/scale, m[world][voxel], plus translation t[world].
        let pix = [f32_at(80), f32_at(84), f32_at(88)];
        let mut m = [[0f32; 3]; 3];
        let mut t_orig = [0f64; 3];
        if i16_at(254) > 0 {
            for a in 0..3 {
                m[0][a] = f32_at(280 + 4 * a);
                m[1][a] = f32_at(296 + 4 * a);
                m[2][a] = f32_at(312 + 4 * a);
            }
            t_orig = [f32_at(292) as f64, f32_at(308) as f64, f32_at(324) as f64];
        } else if i16_at(252) > 0 {
            let (b, c, d) = (f32_at(256), f32_at(260), f32_at(264));
            let a = (1.0 - b * b - c * c - d * d).max(0.0).sqrt();
            let qfac = if f32_at(76) < 0.0 { -1.0 } else { 1.0 };
            let r = [
                [a * a + b * b - c * c - d * d, 2.0 * (b * c - a * d), 2.0 * (b * d + a * c)],
                [2.0 * (b * c + a * d), a * a + c * c - b * b - d * d, 2.0 * (c * d - a * b)],
                [2.0 * (b * d - a * c), 2.0 * (c * d + a * b), a * a + d * d - c * c - b * b],
            ];
            let s = [pix[0], pix[1], pix[2] * qfac];
            for w in 0..3 {
                for v in 0..3 {
                    m[w][v] = r[w][v] * s[v];
                }
            }
            t_orig = [f32_at(268) as f64, f32_at(272) as f64, f32_at(276) as f64];
        }
        let norm = |m: &[[f32; 3]; 3], a: usize| {
            (m[0][a] * m[0][a] + m[1][a] * m[1][a] + m[2][a] * m[2][a]).sqrt()
        };
        let valid = (0..3).all(|a| {
            let n = norm(&m, a);
            n.is_finite() && n > 1e-6
        });
        if !valid {
            m = [[0.0; 3]; 3];
            t_orig = [0.0; 3];
            for a in 0..3 {
                m[a][a] = if pix[a].is_finite() && pix[a].abs() > 1e-6 { pix[a].abs() } else { 1.0 };
            }
        }

        // Closest canonical orientation: assign each voxel axis to the world axis it
        // is most aligned with (greedy over the largest direction cosines).
        let n = [norm(&m, 0), norm(&m, 1), norm(&m, 2)];
        let (mut used_a, mut used_w) = ([false; 3], [false; 3]);
        let (mut world_of, mut sign) = ([0usize; 3], [1isize; 3]);
        for _ in 0..3 {
            let mut best = (-1.0f32, 0, 0);
            for a in (0..3).filter(|&a| !used_a[a]) {
                for w in (0..3).filter(|&w| !used_w[w]) {
                    let c = (m[w][a] / n[a]).abs();
                    if c > best.0 {
                        best = (c, a, w);
                    }
                }
            }
            let (_, a, w) = best;
            used_a[a] = true;
            used_w[w] = true;
            world_of[a] = w;
            sign[a] = if m[w][a] < 0.0 { -1 } else { 1 };
        }

        let src_dims = [nx, ny, nz];
        let mut out_dims = [0usize; 3];
        let mut spacing = [1f32; 3];
        for a in 0..3 {
            out_dims[world_of[a]] = src_dims[a];
            spacing[world_of[a]] = n[a];
        }
        let out_stride = [1isize, out_dims[0] as isize, (out_dims[0] * out_dims[1]) as isize];
        let mut stride = [0isize; 3];
        let mut base = 0isize;
        for a in 0..3 {
            stride[a] = sign[a] * out_stride[world_of[a]];
            if sign[a] < 0 {
                base += (src_dims[a] as isize - 1) * out_stride[world_of[a]];
            }
        }

        let mut orig_aff = [[0.0f64; 4]; 4];
        orig_aff[3][3] = 1.0;
        for w in 0..3 {
            for a in 0..3 {
                orig_aff[w][a] = m[w][a] as f64;
            }
            orig_aff[w][3] = t_orig[w];
        }
        let mut t_can = [[0.0f64; 4]; 4];
        t_can[3][3] = 1.0;
        for a in 0..3 {
            let w = world_of[a];
            t_can[a][w] = sign[a] as f64;
            if sign[a] < 0 {
                t_can[a][3] = (src_dims[a] - 1) as f64;
            }
        }
        let mut can_affine = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                let mut s = 0.0;
                for k in 0..4 {
                    s += orig_aff[i][k] * t_can[k][j];
                }
                can_affine[i][j] = s;
            }
        }

        let vox_offset = f32_at(108);
        let skip = if vox_offset.is_finite() && vox_offset > 348.0 { vox_offset as u64 - 348 } else { 4 };
        io::copy(&mut (&mut src).take(skip), &mut io::sink()).map_err(|e| e.to_string())?;

        Ok(Loader {
            src,
            nx,
            ny,
            nz,
            dtype,
            little,
            slope,
            inter,
            out_dims,
            spacing,
            can_affine,
            stride,
            base,
            data: vec![0i16; nx * ny * nz],
            k: 0,
            buf: vec![0u8; nx * ny * bpv],
        })
    }

    pub fn progress(&self) -> f32 {
        self.k as f32 / self.nz as f32
    }

    /// Decode one source slice. Returns true once the whole volume is in.
    pub fn step(&mut self) -> Result<bool, String> {
        if self.k >= self.nz {
            return Ok(true);
        }
        self.src
            .read_exact(&mut self.buf)
            .map_err(|e| format!("truncated or corrupt data: {e}"))?;

        let (nx, ny) = (self.nx, self.ny);
        let (s0, s1) = (self.stride[0], self.stride[1]);
        let row0 = self.base + self.k as isize * self.stride[2];
        let (slope, inter) = (self.slope, self.inter);
        let buf = &self.buf;
        let data = &mut self.data;

        macro_rules! decode {
            ($n:expr, $f:expr) => {{
                let mut it = buf.chunks_exact($n);
                for j in 0..ny as isize {
                    let mut d = row0 + j * s1;
                    for _ in 0..nx {
                        let v: f32 = $f(it.next().unwrap());
                        let hu = (v * slope + inter + 0.5).floor().clamp(-1024.0, 3071.0);
                        data[d as usize] = hu as i16;
                        d += s0;
                    }
                }
            }};
        }
        match (self.dtype, self.little) {
            (2, _) => decode!(1, |b: &[u8]| b[0] as f32),
            (256, _) => decode!(1, |b: &[u8]| b[0] as i8 as f32),
            (4, true) => decode!(2, |b: &[u8]| i16::from_le_bytes([b[0], b[1]]) as f32),
            (4, false) => decode!(2, |b: &[u8]| i16::from_be_bytes([b[0], b[1]]) as f32),
            (512, true) => decode!(2, |b: &[u8]| u16::from_le_bytes([b[0], b[1]]) as f32),
            (512, false) => decode!(2, |b: &[u8]| u16::from_be_bytes([b[0], b[1]]) as f32),
            (8, true) => decode!(4, |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32),
            (8, false) => decode!(4, |b: &[u8]| i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32),
            (768, true) => decode!(4, |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32),
            (768, false) => decode!(4, |b: &[u8]| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32),
            (16, true) => decode!(4, |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            (16, false) => decode!(4, |b: &[u8]| f32::from_be_bytes([b[0], b[1], b[2], b[3]])),
            (_, true) => decode!(8, |b: &[u8]| f64::from_le_bytes(b.try_into().unwrap()) as f32),
            (_, false) => decode!(8, |b: &[u8]| f64::from_be_bytes(b.try_into().unwrap()) as f32),
        }

        self.k += 1;
        Ok(self.k >= self.nz)
    }

    /// Decode the whole file in one go: (dims, voxels) in canonical RAS+ order.
    pub fn decode_all(mut self) -> Result<([usize; 3], Vec<i16>), String> {
        while !self.step()? {}
        Ok((self.out_dims, self.data))
    }

    pub fn finish(self) -> Volume {
        Volume::new(self.out_dims, self.spacing, self.can_affine, self.data)
    }
}
