//! Fast 1D/2D/3D image processing primitives matching SciPy/skimage semantics.
//! Automatically parallelizes via Rayon when the `parallel` feature is enabled,
//! and runs cleanly single-threaded for `wasm32-unknown-unknown`.

#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::VecDeque;

const INF: f64 = 1e30;
const INF_HALF: f64 = 0.5e30;

#[inline]
pub fn for_each_chunk_mut<T: Send>(
    slice: &mut [T],
    chunk_size: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    #[cfg(feature = "parallel")]
    slice
        .par_chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(i, c)| f(i, c));
    #[cfg(not(feature = "parallel"))]
    slice
        .chunks_mut(chunk_size)
        .enumerate()
        .for_each(|(i, c)| f(i, c));
}

#[inline]
pub fn map_range<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    #[cfg(feature = "parallel")]
    {
        (0..n).into_par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..n).map(f).collect()
    }
}

/// Reflect boundary index matching `scipy.ndimage` mode="reflect": `d c b a | a b c d | d c b a`.
#[inline]
pub fn reflect_idx(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let ni = n as isize;
    let period = 2 * ni;
    i = i.rem_euclid(period);
    if i >= ni {
        (period - 1 - i) as usize
    } else {
        i as usize
    }
}

#[inline]
pub fn clamp_idx(i: isize, n: usize) -> usize {
    if i < 0 {
        0
    } else if i as usize >= n {
        n - 1
    } else {
        i as usize
    }
}

pub fn gaussian_kernel_1d(sigma: f64, truncate: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return vec![1.0];
    }
    let radius = (truncate * sigma + 0.5).floor() as isize;
    let mut k = Vec::with_capacity((2 * radius + 1) as usize);
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0;
    for i in -radius..=radius {
        let w = (-(i as f64 * i as f64) / denom).exp();
        k.push(w);
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }
    k
}

/// 1D Gaussian filter with `mode="nearest"` (for smoothing 3D polylines).
pub fn gaussian_filter_1d_nearest(src: &[f64], sigma: f64) -> Vec<f64> {
    let n = src.len();
    if n <= 1 || sigma <= 0.0 {
        return src.to_vec();
    }
    let k = gaussian_kernel_1d(sigma, 4.0);
    let r = (k.len() / 2) as isize;
    let mut out = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for (ki, &w) in k.iter().enumerate() {
            let idx = clamp_idx(i as isize + ki as isize - r, n);
            s += w * src[idx];
        }
        out[i] = s;
    }
    out
}

/// Single-write-pass symmetric row combination:
/// `dst[i] = kc * s0[i] + sum_{d=1..=r} k[r+d] * (sm_d[i] + sp_d[i])`.
/// Writes each element of `dst` ONCE (instead of r+1 read-modify-writes), cutting memory
/// bandwidth by 3x-6x and maximizing SIMD FMA throughput across NEON / AVX2 / WASM SIMD128.
#[inline]
fn combine_sym_slice(dst: &mut [f32], s0: &[f32], pairs: &[(&[f32], &[f32])], k: &[f32], r: usize) {
    let n = dst.len();
    let kc = k[r];
    match r {
        0 => {
            dst.copy_from_slice(s0);
        }
        1 => {
            let k1 = k[2];
            let (m1, p1) = pairs[0];
            for i in 0..n {
                dst[i] = kc * s0[i] + k1 * (m1[i] + p1[i]);
            }
        }
        2 => {
            let (k1, k2) = (k[3], k[4]);
            let (m1, p1) = pairs[0];
            let (m2, p2) = pairs[1];
            for i in 0..n {
                dst[i] = kc * s0[i] + k1 * (m1[i] + p1[i]) + k2 * (m2[i] + p2[i]);
            }
        }
        3 => {
            let (k1, k2, k3) = (k[4], k[5], k[6]);
            let (m1, p1) = pairs[0];
            let (m2, p2) = pairs[1];
            let (m3, p3) = pairs[2];
            for i in 0..n {
                dst[i] = kc * s0[i]
                    + k1 * (m1[i] + p1[i])
                    + k2 * (m2[i] + p2[i])
                    + k3 * (m3[i] + p3[i]);
            }
        }
        4 => {
            let (k1, k2, k3, k4) = (k[5], k[6], k[7], k[8]);
            let (m1, p1) = pairs[0];
            let (m2, p2) = pairs[1];
            let (m3, p3) = pairs[2];
            let (m4, p4) = pairs[3];
            for i in 0..n {
                dst[i] = kc * s0[i]
                    + k1 * (m1[i] + p1[i])
                    + k2 * (m2[i] + p2[i])
                    + k3 * (m3[i] + p3[i])
                    + k4 * (m4[i] + p4[i]);
            }
        }
        5 => {
            let (k1, k2, k3, k4, k5) = (k[6], k[7], k[8], k[9], k[10]);
            let (m1, p1) = pairs[0];
            let (m2, p2) = pairs[1];
            let (m3, p3) = pairs[2];
            let (m4, p4) = pairs[3];
            let (m5, p5) = pairs[4];
            for i in 0..n {
                dst[i] = kc * s0[i]
                    + k1 * (m1[i] + p1[i])
                    + k2 * (m2[i] + p2[i])
                    + k3 * (m3[i] + p3[i])
                    + k4 * (m4[i] + p4[i])
                    + k5 * (m5[i] + p5[i]);
            }
        }
        _ => {
            // L1-register-tiled 32-wide accumulation so dst is written once even for large sigma
            let mut off = 0usize;
            while off + 32 <= n {
                let mut acc = [0.0f32; 32];
                let s0c = &s0[off..off + 32];
                for j in 0..32 {
                    acc[j] = kc * s0c[j];
                }
                for d in 0..r {
                    let w = k[r + 1 + d];
                    let mc = &pairs[d].0[off..off + 32];
                    let pc = &pairs[d].1[off..off + 32];
                    for j in 0..32 {
                        acc[j] += w * (mc[j] + pc[j]);
                    }
                }
                dst[off..off + 32].copy_from_slice(&acc);
                off += 32;
            }
            if off < n {
                let rem = n - off;
                for j in 0..rem {
                    dst[off + j] = kc * s0[off + j];
                }
                for d in 0..r {
                    let w = k[r + 1 + d];
                    let mc = &pairs[d].0[off..n];
                    let pc = &pairs[d].1[off..n];
                    for j in 0..rem {
                        dst[off + j] += w * (mc[j] + pc[j]);
                    }
                }
            }
        }
    }
}

#[inline]
fn convolve_1d_reflect_row(line_in: &[f32], line_out: &mut [f32], k: &[f32], r: usize) {
    let n = line_in.len();
    let ri = r as isize;
    let kc = k[r];
    if n > 2 * r {
        for i in 0..r {
            let mut s = 0.0f32;
            for (ki, &w) in k.iter().enumerate() {
                s += w * line_in[reflect_idx(i as isize + ki as isize - ri, n)];
            }
            line_out[i] = s;
        }
        match r {
            0 => line_out.copy_from_slice(line_in),
            1 => {
                let k1 = k[2];
                for i in 1..(n - 1) {
                    line_out[i] = kc * line_in[i] + k1 * (line_in[i - 1] + line_in[i + 1]);
                }
            }
            2 => {
                let (k1, k2) = (k[3], k[4]);
                for i in 2..(n - 2) {
                    line_out[i] = kc * line_in[i]
                        + k1 * (line_in[i - 1] + line_in[i + 1])
                        + k2 * (line_in[i - 2] + line_in[i + 2]);
                }
            }
            3 => {
                let (k1, k2, k3) = (k[4], k[5], k[6]);
                for i in 3..(n - 3) {
                    line_out[i] = kc * line_in[i]
                        + k1 * (line_in[i - 1] + line_in[i + 1])
                        + k2 * (line_in[i - 2] + line_in[i + 2])
                        + k3 * (line_in[i - 3] + line_in[i + 3]);
                }
            }
            4 => {
                let (k1, k2, k3, k4) = (k[5], k[6], k[7], k[8]);
                for i in 4..(n - 4) {
                    line_out[i] = kc * line_in[i]
                        + k1 * (line_in[i - 1] + line_in[i + 1])
                        + k2 * (line_in[i - 2] + line_in[i + 2])
                        + k3 * (line_in[i - 3] + line_in[i + 3])
                        + k4 * (line_in[i - 4] + line_in[i + 4]);
                }
            }
            5 => {
                let (k1, k2, k3, k4, k5) = (k[6], k[7], k[8], k[9], k[10]);
                for i in 5..(n - 5) {
                    line_out[i] = kc * line_in[i]
                        + k1 * (line_in[i - 1] + line_in[i + 1])
                        + k2 * (line_in[i - 2] + line_in[i + 2])
                        + k3 * (line_in[i - 3] + line_in[i + 3])
                        + k4 * (line_in[i - 4] + line_in[i + 4])
                        + k5 * (line_in[i - 5] + line_in[i + 5]);
                }
            }
            _ => {
                for i in r..(n - r) {
                    let mut s = kc * line_in[i];
                    for d in 1..=r {
                        s += k[r + d] * (line_in[i - d] + line_in[i + d]);
                    }
                    line_out[i] = s;
                }
            }
        }
        for i in (n - r)..n {
            let mut s = 0.0f32;
            for (ki, &w) in k.iter().enumerate() {
                s += w * line_in[reflect_idx(i as isize + ki as isize - ri, n)];
            }
            line_out[i] = s;
        }
    } else {
        for i in 0..n {
            let mut s = 0.0f32;
            for (ki, &w) in k.iter().enumerate() {
                s += w * line_in[reflect_idx(i as isize + ki as isize - ri, n)];
            }
            line_out[i] = s;
        }
    }
}

/// Separable 2D Gaussian filter (reflect mode, matching `scipy.ndimage.gaussian_filter`).
/// Uses branchless interior slices and single-write-pass vertical taps for SIMD auto-vectorization.
pub fn gaussian_filter_2d(src: &[f32], ny: usize, nx: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 || ny == 0 || nx == 0 {
        return src.to_vec();
    }
    let k: Vec<f32> = gaussian_kernel_1d(sigma, 4.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let r = k.len() / 2;

    let mut tmp = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut tmp, nx, |y, row_out| {
        convolve_1d_reflect_row(&src[y * nx..(y + 1) * nx], row_out, &k, r);
    });

    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let s0 = &tmp[y * nx..(y + 1) * nx];
        let mut pairs: Vec<(&[f32], &[f32])> = Vec::with_capacity(r);
        for d in 1..=r {
            let ym = if y >= d { y - d } else { reflect_idx(y as isize - d as isize, ny) };
            let yp = if y + d < ny { y + d } else { reflect_idx(y as isize + d as isize, ny) };
            pairs.push((&tmp[ym * nx..(ym + 1) * nx], &tmp[yp * nx..(yp + 1) * nx]));
        }
        combine_sym_slice(row_out, s0, &pairs, &k, r);
    });
    out
}

/// Separable 3D Gaussian filter on C-order [nx, ny, nz] volume (`idx = (x*ny + y)*nz + z`).
/// Uses zero-copy ping-pong buffers and single-write-pass symmetric taps.
pub fn gaussian_filter_3d(src: &[f32], dims: [usize; 3], sigmas: [f64; 3]) -> Vec<f32> {
    gaussian_filter_3d_trunc(src, dims, sigmas, 4.0)
}

/// Separable 3D Gaussian filter with configurable kernel truncation radius (e.g. 3.0 for smooth flow fields).
pub fn gaussian_filter_3d_trunc(src: &[f32], dims: [usize; 3], sigmas: [f64; 3], truncate: f64) -> Vec<f32> {
    let n = dims[0] * dims[1] * dims[2];
    if n == 0 || (sigmas[0] <= 0.0 && sigmas[1] <= 0.0 && sigmas[2] <= 0.0) {
        return src.to_vec();
    }
    let mut out = vec![0.0f32; n];
    let mut scratch = Vec::new();
    gaussian_filter_3d_into(src, dims, sigmas, truncate, &mut out, &mut scratch);
    out
}

/// Zero-allocation separable 3D Gaussian filter into caller-owned `out` + `scratch` buffers.
/// Eliminates initial `src.to_vec()` and reuses `out`/`scratch` in ping-pong order across axes.
pub fn gaussian_filter_3d_into(
    src: &[f32],
    dims: [usize; 3],
    sigmas: [f64; 3],
    truncate: f64,
    out: &mut Vec<f32>,
    scratch: &mut Vec<f32>,
) {
    let [nx, ny, nz] = dims;
    let n = nx * ny * nz;
    out.resize(n, 0.0);
    if n == 0 {
        return;
    }
    let active = (sigmas[2] > 0.0) as usize + (sigmas[1] > 0.0) as usize + (sigmas[0] > 0.0) as usize;
    if active == 0 {
        out.copy_from_slice(src);
        return;
    }
    if active >= 2 {
        scratch.resize(n, 0.0);
    }

    // Track whether the latest result sits in `src` (0), `out` (1), or `scratch` (2).
    // Choose the first destination so the final active pass always lands directly in `out`!
    let mut loc: u8 = 0; // 0 = src, 1 = out, 2 = scratch
    let mut rem = active;
    let yz = ny * nz;

    if sigmas[2] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[2], truncate)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = k.len() / 2;
        let dst_is_out = (rem % 2) == 1;
        let dst_buf: &mut [f32] = if dst_is_out { out.as_mut_slice() } else { scratch.as_mut_slice() };
        for_each_chunk_mut(dst_buf, nz, |xy, line_out| {
            convolve_1d_reflect_row(&src[xy * nz..(xy + 1) * nz], line_out, &k, r);
        });
        loc = if dst_is_out { 1 } else { 2 };
        rem -= 1;
    }

    if sigmas[1] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[1], truncate)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = k.len() / 2;
        let dst_is_out = (rem % 2) == 1;
        let (in_sl, dst_buf): (&[f32], &mut [f32]) = match (loc, dst_is_out) {
            (0, true) => (src, out.as_mut_slice()),
            (0, false) => (src, scratch.as_mut_slice()),
            (1, false) => (out.as_slice(), scratch.as_mut_slice()),
            (2, true) => (scratch.as_slice(), out.as_mut_slice()),
            _ => unreachable!(),
        };
        for_each_chunk_mut(dst_buf, yz, |x, slab_out| {
            let slab_in = &in_sl[x * yz..(x + 1) * yz];
            let mut pairs: Vec<(&[f32], &[f32])> = Vec::with_capacity(r);
            for y in 0..ny {
                let dst = &mut slab_out[y * nz..(y + 1) * nz];
                let s0 = &slab_in[y * nz..(y + 1) * nz];
                pairs.clear();
                for d in 1..=r {
                    let ym = if y >= d { y - d } else { reflect_idx(y as isize - d as isize, ny) };
                    let yp = if y + d < ny { y + d } else { reflect_idx(y as isize + d as isize, ny) };
                    pairs.push((&slab_in[ym * nz..(ym + 1) * nz], &slab_in[yp * nz..(yp + 1) * nz]));
                }
                combine_sym_slice(dst, s0, &pairs, &k, r);
            }
        });
        loc = if dst_is_out { 1 } else { 2 };
        rem -= 1;
    }

    if sigmas[0] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[0], truncate)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = k.len() / 2;
        debug_assert_eq!(rem, 1);
        let in_sl: &[f32] = match loc {
            0 => src,
            2 => scratch.as_slice(),
            _ => unreachable!(),
        };
        for_each_chunk_mut(out.as_mut_slice(), yz, |x, slab_out| {
            let s0 = &in_sl[x * yz..(x + 1) * yz];
            let mut pairs: Vec<(&[f32], &[f32])> = Vec::with_capacity(r);
            for d in 1..=r {
                let xm = if x >= d { x - d } else { reflect_idx(x as isize - d as isize, nx) };
                let xp = if x + d < nx { x + d } else { reflect_idx(x as isize + d as isize, nx) };
                pairs.push((&in_sl[xm * yz..(xm + 1) * yz], &in_sl[xp * yz..(xp + 1) * yz]));
            }
            combine_sym_slice(slab_out, s0, &pairs, &k, r);
        });
    }
}

/// Separable 2D uniform (box) filter with reflect mode (matching `scipy.ndimage.uniform_filter`).
pub fn uniform_filter_2d(src: &[f32], ny: usize, nx: usize, size: usize) -> Vec<f32> {
    let half_lo = (size / 2) as isize;
    let half_hi = (size as isize) - half_lo - 1;
    let inv = 1.0f32 / (size as f32);
    let hl = half_lo as usize;
    let hh = half_hi as usize;

    let mut tmp = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut tmp, nx, |y, row_out| {
        let row_in = &src[y * nx..(y + 1) * nx];
        if nx > hl + hh {
            for x in 0..hl {
                let mut s = 0.0f32;
                for d in -half_lo..=half_hi {
                    s += row_in[reflect_idx(x as isize + d, nx)];
                }
                row_out[x] = s * inv;
            }
            for x in hl..(nx - hh) {
                let mut s = 0.0f32;
                for xx in (x - hl)..=(x + hh) {
                    s += row_in[xx];
                }
                row_out[x] = s * inv;
            }
            for x in (nx - hh)..nx {
                let mut s = 0.0f32;
                for d in -half_lo..=half_hi {
                    s += row_in[reflect_idx(x as isize + d, nx)];
                }
                row_out[x] = s * inv;
            }
        } else {
            for x in 0..nx {
                let mut s = 0.0f32;
                for d in -half_lo..=half_hi {
                    s += row_in[reflect_idx(x as isize + d, nx)];
                }
                row_out[x] = s * inv;
            }
        }
    });

    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        for d in -half_lo..=half_hi {
            let yi = reflect_idx(y as isize + d, ny);
            let s_row = &tmp[yi * nx..(yi + 1) * nx];
            for x in 0..nx {
                row_out[x] += s_row[x];
            }
        }
        for x in 0..nx {
            row_out[x] *= inv;
        }
    });
    out
}

/// Separable 2D maximum filter with reflect mode (`size = 3`).
pub fn maximum_filter_2d(src: &[f32], ny: usize, nx: usize, size: usize) -> Vec<f32> {
    let half_lo = (size / 2) as isize;
    let half_hi = (size as isize) - half_lo - 1;

    let mut tmp = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut tmp, nx, |y, row_out| {
        let row_in = &src[y * nx..(y + 1) * nx];
        for x in 0..nx {
            let mut m = f32::NEG_INFINITY;
            for d in -half_lo..=half_hi {
                let v = row_in[reflect_idx(x as isize + d, nx)];
                if v > m {
                    m = v;
                }
            }
            row_out[x] = m;
        }
    });

    let mut out = vec![f32::NEG_INFINITY; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        for d in -half_lo..=half_hi {
            let yi = reflect_idx(y as isize + d, ny);
            let s_row = &tmp[yi * nx..(yi + 1) * nx];
            for x in 0..nx {
                if s_row[x] > row_out[x] {
                    row_out[x] = s_row[x];
                }
            }
        }
    });
    out
}

/// Disk structuring element offsets matching `skimage.morphology.disk(r)`.
pub fn disk_offsets(r: isize) -> Vec<(isize, isize)> {
    let r2 = r * r;
    let mut pts = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dy * dy + dx * dx <= r2 {
                pts.push((dy, dx));
            }
        }
    }
    pts
}

pub fn grey_erosion_2d(src: &[f32], ny: usize, nx: usize, offsets: &[(isize, isize)]) -> Vec<f32> {
    let mut out = vec![f32::INFINITY; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for &(dy, dx) in offsets {
            let yy = reflect_idx(yi + dy, ny);
            let s_row = &src[yy * nx..(yy + 1) * nx];
            if dx == 0 {
                for x in 0..nx {
                    if s_row[x] < row_out[x] { row_out[x] = s_row[x]; }
                }
            } else if dx > 0 {
                let d = dx as usize;
                let cut = nx.saturating_sub(d);
                for x in 0..cut {
                    let v = s_row[x + d];
                    if v < row_out[x] { row_out[x] = v; }
                }
                for x in cut..nx {
                    let v = s_row[reflect_idx(x as isize + dx, nx)];
                    if v < row_out[x] { row_out[x] = v; }
                }
            } else {
                let d = (-dx) as usize;
                let lo = d.min(nx);
                for x in 0..lo {
                    let v = s_row[reflect_idx(x as isize + dx, nx)];
                    if v < row_out[x] { row_out[x] = v; }
                }
                for x in lo..nx {
                    let v = s_row[x - d];
                    if v < row_out[x] { row_out[x] = v; }
                }
            }
        }
    });
    out
}

pub fn grey_dilation_2d(src: &[f32], ny: usize, nx: usize, offsets: &[(isize, isize)]) -> Vec<f32> {
    let mut out = vec![f32::NEG_INFINITY; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for &(dy, dx) in offsets {
            let yy = reflect_idx(yi + dy, ny);
            let s_row = &src[yy * nx..(yy + 1) * nx];
            if dx == 0 {
                for x in 0..nx {
                    if s_row[x] > row_out[x] { row_out[x] = s_row[x]; }
                }
            } else if dx > 0 {
                let d = dx as usize;
                let cut = nx.saturating_sub(d);
                for x in 0..cut {
                    let v = s_row[x + d];
                    if v > row_out[x] { row_out[x] = v; }
                }
                for x in cut..nx {
                    let v = s_row[reflect_idx(x as isize + dx, nx)];
                    if v > row_out[x] { row_out[x] = v; }
                }
            } else {
                let d = (-dx) as usize;
                let lo = d.min(nx);
                for x in 0..lo {
                    let v = s_row[reflect_idx(x as isize + dx, nx)];
                    if v > row_out[x] { row_out[x] = v; }
                }
                for x in lo..nx {
                    let v = s_row[x - d];
                    if v > row_out[x] { row_out[x] = v; }
                }
            }
        }
    });
    out
}

pub fn grey_opening_2d(src: &[f32], ny: usize, nx: usize, r: isize) -> Vec<f32> {
    let offs = disk_offsets(r);
    let er = grey_erosion_2d(src, ny, nx, &offs);
    grey_dilation_2d(&er, ny, nx, &offs)
}

pub fn grey_closing_2d(src: &[f32], ny: usize, nx: usize, r: isize) -> Vec<f32> {
    let offs = disk_offsets(r);
    let dl = grey_dilation_2d(src, ny, nx, &offs);
    grey_erosion_2d(&dl, ny, nx, &offs)
}

pub fn binary_erosion_2d(src: &[bool], ny: usize, nx: usize, r: isize) -> Vec<bool> {
    let offs = disk_offsets(r);
    let mut out = vec![true; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for &(dy, dx) in &offs {
            let yy = yi + dy;
            if yy < 0 || yy >= ny as isize {
                row_out.fill(false);
                return;
            }
            let s_row = &src[yy as usize * nx..(yy as usize + 1) * nx];
            if dx == 0 {
                for x in 0..nx { row_out[x] &= s_row[x]; }
            } else if dx > 0 {
                let d = dx as usize;
                let cut = nx.saturating_sub(d);
                for x in 0..cut { row_out[x] &= s_row[x + d]; }
                for x in cut..nx { row_out[x] = false; }
            } else {
                let d = (-dx) as usize;
                let lo = d.min(nx);
                for x in 0..lo { row_out[x] = false; }
                for x in lo..nx { row_out[x] &= s_row[x - d]; }
            }
        }
    });
    out
}

pub fn binary_dilation_2d(src: &[bool], ny: usize, nx: usize, r: isize) -> Vec<bool> {
    let offs = disk_offsets(r);
    let mut out = vec![false; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for &(dy, dx) in &offs {
            let yy = yi + dy;
            if yy < 0 || yy >= ny as isize {
                continue;
            }
            let s_row = &src[yy as usize * nx..(yy as usize + 1) * nx];
            if dx == 0 {
                for x in 0..nx { row_out[x] |= s_row[x]; }
            } else if dx > 0 {
                let d = dx as usize;
                let cut = nx.saturating_sub(d);
                for x in 0..cut { row_out[x] |= s_row[x + d]; }
            } else {
                let d = (-dx) as usize;
                let lo = d.min(nx);
                for x in lo..nx { row_out[x] |= s_row[x - d]; }
            }
        }
    });
    out
}

pub fn binary_opening_2d(src: &[bool], ny: usize, nx: usize, r: isize) -> Vec<bool> {
    let er = binary_erosion_2d(src, ny, nx, r);
    binary_dilation_2d(&er, ny, nx, r)
}

/// 2D 4-connected hole fill matching `scipy.ndimage.binary_fill_holes`.
pub fn binary_fill_holes_2d(mask: &[bool], ny: usize, nx: usize) -> Vec<bool> {
    let mut exterior = vec![false; ny * nx];
    let mut q = VecDeque::new();

    let push_bg = |y: usize, x: usize, ext: &mut [bool], q: &mut VecDeque<(usize, usize)>| {
        let idx = y * nx + x;
        if !mask[idx] && !ext[idx] {
            ext[idx] = true;
            q.push_back((y, x));
        }
    };

    for x in 0..nx {
        push_bg(0, x, &mut exterior, &mut q);
        if ny > 1 {
            push_bg(ny - 1, x, &mut exterior, &mut q);
        }
    }
    for y in 0..ny {
        push_bg(y, 0, &mut exterior, &mut q);
        if nx > 1 {
            push_bg(y, nx - 1, &mut exterior, &mut q);
        }
    }

    while let Some((y, x)) = q.pop_front() {
        if y > 0 {
            push_bg(y - 1, x, &mut exterior, &mut q);
        }
        if y + 1 < ny {
            push_bg(y + 1, x, &mut exterior, &mut q);
        }
        if x > 0 {
            push_bg(y, x - 1, &mut exterior, &mut q);
        }
        if x + 1 < nx {
            push_bg(y, x + 1, &mut exterior, &mut q);
        }
    }

    exterior.into_iter().map(|e| !e).collect()
}

/// 2D 4-connected component labeling. Returns `(labels, num_labels)` with labels 1..=num_labels.
pub fn label_2d(mask: &[bool], ny: usize, nx: usize) -> (Vec<u32>, u32) {
    let mut lab = vec![0u32; ny * nx];
    let mut cur_lab = 0u32;
    let mut q = VecDeque::new();
    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            if mask[idx] && lab[idx] == 0 {
                cur_lab += 1;
                lab[idx] = cur_lab;
                q.push_back((y, x));
                while let Some((cy, cx)) = q.pop_front() {
                    if cy > 0 {
                        let ni = (cy - 1) * nx + cx;
                        if mask[ni] && lab[ni] == 0 {
                            lab[ni] = cur_lab;
                            q.push_back((cy - 1, cx));
                        }
                    }
                    if cy + 1 < ny {
                        let ni = (cy + 1) * nx + cx;
                        if mask[ni] && lab[ni] == 0 {
                            lab[ni] = cur_lab;
                            q.push_back((cy + 1, cx));
                        }
                    }
                    if cx > 0 {
                        let ni = cy * nx + (cx - 1);
                        if mask[ni] && lab[ni] == 0 {
                            lab[ni] = cur_lab;
                            q.push_back((cy, cx - 1));
                        }
                    }
                    if cx + 1 < nx {
                        let ni = cy * nx + (cx + 1);
                        if mask[ni] && lab[ni] == 0 {
                            lab[ni] = cur_lab;
                            q.push_back((cy, cx + 1));
                        }
                    }
                }
            }
        }
    }
    (lab, cur_lab)
}

/// 3D 6-connected binary closing (`iterations` dilations then `iterations` erosions, border=false).
pub fn binary_closing_3d(mask: &[bool], dims: [usize; 3], iterations: usize) -> Vec<bool> {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let mut cur = mask.to_vec();
    let mut next = vec![false; nx * yz];

    for _ in 0..iterations {
        for_each_chunk_mut(&mut next, yz, |x, slab_out| {
            let s_cur = &cur[x * yz..(x + 1) * yz];
            let has_xm = x > 0;
            let has_xp = x + 1 < nx;
            let s_xm = if has_xm { &cur[(x - 1) * yz..x * yz] } else { s_cur };
            let s_xp = if has_xp { &cur[(x + 1) * yz..(x + 2) * yz] } else { s_cur };
            for y in 0..ny {
                let row = y * nz;
                let has_ym = y > 0;
                let has_yp = y + 1 < ny;
                for z in 0..nz {
                    let i = row + z;
                    slab_out[i] = s_cur[i]
                        || (has_xm && s_xm[i])
                        || (has_xp && s_xp[i])
                        || (has_ym && s_cur[i - nz])
                        || (has_yp && s_cur[i + nz])
                        || (z > 0 && s_cur[i - 1])
                        || (z + 1 < nz && s_cur[i + 1]);
                }
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }

    for _ in 0..iterations {
        for_each_chunk_mut(&mut next, yz, |x, slab_out| {
            if x == 0 || x + 1 >= nx {
                slab_out.fill(false);
                return;
            }
            let s_cur = &cur[x * yz..(x + 1) * yz];
            let s_xm = &cur[(x - 1) * yz..x * yz];
            let s_xp = &cur[(x + 1) * yz..(x + 2) * yz];
            for y in 0..ny {
                let row = y * nz;
                if y == 0 || y + 1 >= ny {
                    slab_out[row..row + nz].fill(false);
                    continue;
                }
                slab_out[row] = false;
                if nz > 1 {
                    slab_out[row + nz - 1] = false;
                }
                for z in 1..nz.saturating_sub(1) {
                    let i = row + z;
                    slab_out[i] = s_cur[i]
                        && s_xm[i]
                        && s_xp[i]
                        && s_cur[i - nz]
                        && s_cur[i + nz]
                        && s_cur[i - 1]
                        && s_cur[i + 1];
                }
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// 3D 6-connected component labeling. Returns `(labels, sizes_1_based)`.
pub fn label_3d(mask: &[bool], dims: [usize; 3]) -> (Vec<u32>, Vec<usize>) {
    let [nx, ny, nz] = dims;
    let idx = |x: usize, y: usize, z: usize| (x * ny + y) * nz + z;
    let mut lab = vec![0u32; nx * ny * nz];
    let mut sizes = vec![0usize];
    let mut q = VecDeque::new();

    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                let i0 = idx(x, y, z);
                if mask[i0] && lab[i0] == 0 {
                    let id = sizes.len() as u32;
                    let mut cnt = 0usize;
                    lab[i0] = id;
                    q.push_back((x, y, z));
                    while let Some((cx, cy, cz)) = q.pop_front() {
                        cnt += 1;
                        let nbrs = [
                            (cx.wrapping_sub(1), cy, cz, cx > 0),
                            (cx + 1, cy, cz, cx + 1 < nx),
                            (cx, cy.wrapping_sub(1), cz, cy > 0),
                            (cx, cy + 1, cz, cy + 1 < ny),
                            (cx, cy, cz.wrapping_sub(1), cz > 0),
                            (cx, cy, cz + 1, cz + 1 < nz),
                        ];
                        for (ux, uy, uz, ok) in nbrs {
                            if ok {
                                let ni = idx(ux, uy, uz);
                                if mask[ni] && lab[ni] == 0 {
                                    lab[ni] = id;
                                    q.push_back((ux, uy, uz));
                                }
                            }
                        }
                    }
                    sizes.push(cnt);
                }
            }
        }
    }
    (lab, sizes)
}

/// Exact 1D Felzenszwalb-Huttenlocher squared distance transform with grid spacing `s`.
fn edt_1d_weighted(f: &[f64], s: f64, out: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let s2 = s * s;
    let mut k: isize = -1;
    for q in 0..n {
        let fq = f[q];
        if fq >= INF_HALF {
            continue;
        }
        let qf = q as f64;
        loop {
            if k < 0 {
                k = 0;
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            let vk = v[k as usize];
            let vkf = vk as f64;
            let sep = ((fq - f[vk]) / s2 + qf * qf - vkf * vkf) / (2.0 * (qf - vkf));
            if sep <= z[k as usize] {
                k -= 1;
            } else {
                k += 1;
                let ku = k as usize;
                v[ku] = q;
                z[ku] = sep;
                z[ku + 1] = f64::INFINITY;
                break;
            }
        }
    }
    if k < 0 {
        out.fill(INF);
        return;
    }
    let mut cur = 0usize;
    for q in 0..n {
        let qf = q as f64;
        while z[cur + 1] < qf {
            cur += 1;
        }
        let vc = v[cur];
        let d = qf - vc as f64;
        out[q] = f[vc] + s2 * d * d;
    }
}

/// Exact 2D Euclidean distance transform matching `scipy.ndimage.distance_transform_edt(mask)`.
pub fn edt_2d(mask: &[bool], ny: usize, nx: usize) -> Vec<f32> {
    let mut g = vec![0.0f64; ny * nx];
    for_each_chunk_mut(&mut g, nx, |y, row_out| {
        let mut f = vec![0.0f64; nx];
        for x in 0..nx {
            f[x] = if mask[y * nx + x] { INF } else { 0.0 };
        }
        let mut v = vec![0usize; nx];
        let mut z = vec![0.0f64; nx + 1];
        edt_1d_weighted(&f, 1.0, row_out, &mut v, &mut z);
    });

    let mut dist = vec![0.0f32; ny * nx];
    let mut f = vec![0.0f64; ny];
    let mut out = vec![0.0f64; ny];
    let mut v = vec![0usize; ny];
    let mut z = vec![0.0f64; ny + 1];
    for x in 0..nx {
        for y in 0..ny {
            f[y] = g[y * nx + x];
        }
        edt_1d_weighted(&f, 1.0, &mut out, &mut v, &mut z);
        for y in 0..ny {
            dist[y * nx + x] = out[y].sqrt() as f32;
        }
    }
    dist
}

/// Exact 3D anisotropic Euclidean distance transform matching
/// `scipy.ndimage.distance_transform_edt(mask, sampling=sp)`.
pub fn edt_3d_aniso(mask: &[bool], dims: [usize; 3], sp: [f64; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let yz = ny * nz;
    let mut buf = vec![0.0f64; nx * ny * nz];

    for_each_chunk_mut(&mut buf, nz, |xy, line_out| {
        let mut f = vec![0.0f64; nz];
        let base = xy * nz;
        for z in 0..nz {
            f[z] = if mask[base + z] { INF } else { 0.0 };
        }
        let mut v = vec![0usize; nz];
        let mut zbuf = vec![0.0f64; nz + 1];
        edt_1d_weighted(&f, sp[2], line_out, &mut v, &mut zbuf);
    });

    for_each_chunk_mut(&mut buf, yz, |_, slab| {
        let mut f = vec![0.0f64; ny];
        let mut out = vec![0.0f64; ny];
        let mut v = vec![0usize; ny];
        let mut zbuf = vec![0.0f64; ny + 1];
        for z in 0..nz {
            for y in 0..ny {
                f[y] = slab[y * nz + z];
            }
            edt_1d_weighted(&f, sp[1], &mut out, &mut v, &mut zbuf);
            for y in 0..ny {
                slab[y * nz + z] = out[y];
            }
        }
    });

    // Chunked X pass: eliminates tens of thousands of tiny per-column heap allocations!
    let chunk_cols = 256usize.min(yz.max(1));
    let n_chunks = (yz + chunk_cols - 1) / chunk_cols;
    let blocks = map_range(n_chunks, |ci| {
        let k0 = ci * chunk_cols;
        let k1 = (k0 + chunk_cols).min(yz);
        let ck = k1 - k0;
        let mut block = vec![0.0f32; nx * ck];
        let mut f = vec![0.0f64; nx];
        let mut out = vec![0.0f64; nx];
        let mut v = vec![0usize; nx];
        let mut zbuf = vec![0.0f64; nx + 1];
        for j in 0..ck {
            let k = k0 + j;
            for x in 0..nx {
                f[x] = buf[x * yz + k];
            }
            edt_1d_weighted(&f, sp[0], &mut out, &mut v, &mut zbuf);
            for x in 0..nx {
                block[x * ck + j] = out[x].sqrt() as f32;
            }
        }
        (k0, ck, block)
    });
    let mut dist = vec![0.0f32; nx * yz];
    for (k0, ck, block) in blocks {
        for x in 0..nx {
            let src_sl = &block[x * ck..(x + 1) * ck];
            let dst_sl = &mut dist[x * yz + k0..x * yz + k0 + ck];
            dst_sl.copy_from_slice(src_sl);
        }
    }
    dist
}

/// 2D gradient matching `np.gradient(img)`.
pub fn gradient_2d(img: &[f32], ny: usize, nx: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gy = vec![0.0f32; ny * nx];
    let mut gx = vec![0.0f32; ny * nx];
    for y in 0..ny {
        let row = y * nx;
        for x in 0..nx {
            gx[row + x] = if nx <= 1 {
                0.0
            } else if x == 0 {
                img[row + 1] - img[row]
            } else if x + 1 == nx {
                img[row + x] - img[row + x - 1]
            } else {
                0.5 * (img[row + x + 1] - img[row + x - 1])
            };
            gy[row + x] = if ny <= 1 {
                0.0
            } else if y == 0 {
                img[(y + 1) * nx + x] - img[row + x]
            } else if y + 1 == ny {
                img[row + x] - img[(y - 1) * nx + x]
            } else {
                0.5 * (img[(y + 1) * nx + x] - img[(y - 1) * nx + x])
            };
        }
    }
    (gy, gx)
}

/// Exact match to `compute_hessian_tangent` using `skimage.feature.hessian_matrix(..., use_gaussian_derivatives=False)`.
pub fn compute_hessian_tangent(
    img: &[f32],
    ny: usize,
    nx: usize,
    sigma: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let sm = gaussian_filter_2d(img, ny, nx, sigma);
    let (gr, gc) = gradient_2d(&sm, ny, nx);
    let (hrr, hrc) = gradient_2d(&gr, ny, nx);
    let (_, hcc) = gradient_2d(&gc, ny, nx);

    let n = ny * nx;
    let mut ridge = vec![0.0f32; n];
    let mut ty = vec![0.0f32; n];
    let mut tx = vec![1.0f32; n];

    for i in 0..n {
        let rr = hrr[i] as f64;
        let rc = hrc[i] as f64;
        let cc = hcc[i] as f64;
        let tr = rr + cc;
        let diff = rr - cc;
        let rad = diff.hypot(2.0 * rc);
        let l_min = 0.5 * (tr - rad);
        let l_max = 0.5 * (tr + rad);

        let (vy, vx) = if (l_max - rr).abs() >= (l_max - cc).abs() {
            (rc, l_max - rr)
        } else {
            (l_max - cc, rc)
        };
        let nrm = vy.hypot(vx);
        if nrm > 1e-9 {
            ty[i] = (vy / nrm) as f32;
            tx[i] = (vx / nrm) as f32;
        } else {
            ty[i] = 0.0;
            tx[i] = 1.0;
        }

        if l_min < 0.0 {
            let ratio = l_max.min(0.0) / l_min.min(-1e-6);
            ridge[i] = (-l_min * (-0.5 * ratio * ratio).exp()) as f32;
        }
    }
    (ridge, ty, tx)
}

/// Trilinear interpolation on C-order f32 volume matching `scipy.ndimage.map_coordinates`.
#[inline]
pub fn trilinear_sample_c(vol: &[f32], dims: [usize; 3], x: f64, y: f64, z: f64, cval: f32) -> f32 {
    let [nx, ny, nz] = dims;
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
