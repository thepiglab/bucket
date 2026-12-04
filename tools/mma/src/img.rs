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

/// Separable 2D Gaussian filter (reflect mode, matching `scipy.ndimage.gaussian_filter`).
pub fn gaussian_filter_2d(src: &[f32], ny: usize, nx: usize, sigma: f64) -> Vec<f32> {
    if sigma <= 0.0 {
        return src.to_vec();
    }
    let k: Vec<f32> = gaussian_kernel_1d(sigma, 4.0)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let r = (k.len() / 2) as isize;

    let mut tmp = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut tmp, nx, |y, row_out| {
        let row_in = &src[y * nx..(y + 1) * nx];
        for x in 0..nx {
            let mut s = 0.0f32;
            for (ki, &w) in k.iter().enumerate() {
                let xi = reflect_idx(x as isize + ki as isize - r, nx);
                s += w * row_in[xi];
            }
            row_out[x] = s;
        }
    });

    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        for x in 0..nx {
            let mut s = 0.0f32;
            for (ki, &w) in k.iter().enumerate() {
                let yi = reflect_idx(y as isize + ki as isize - r, ny);
                s += w * tmp[yi * nx + x];
            }
            row_out[x] = s;
        }
    });
    out
}

/// Separable 3D Gaussian filter on C-order [nx, ny, nz] volume (`idx = (x*ny + y)*nz + z`).
pub fn gaussian_filter_3d(src: &[f32], dims: [usize; 3], sigmas: [f64; 3]) -> Vec<f32> {
    let [nx, ny, nz] = dims;
    let mut cur = src.to_vec();

    if sigmas[2] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[2], 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = (k.len() / 2) as isize;
        let mut next = vec![0.0f32; nx * ny * nz];
        for_each_chunk_mut(&mut next, nz, |xy, line_out| {
            let line_in = &cur[xy * nz..(xy + 1) * nz];
            for z in 0..nz {
                let mut s = 0.0f32;
                for (ki, &w) in k.iter().enumerate() {
                    let zi = reflect_idx(z as isize + ki as isize - r, nz);
                    s += w * line_in[zi];
                }
                line_out[z] = s;
            }
        });
        cur = next;
    }

    if sigmas[1] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[1], 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = (k.len() / 2) as isize;
        let mut next = vec![0.0f32; nx * ny * nz];
        let yz = ny * nz;
        for_each_chunk_mut(&mut next, yz, |x, slab_out| {
            let slab_in = &cur[x * yz..(x + 1) * yz];
            for y in 0..ny {
                let dst = &mut slab_out[y * nz..(y + 1) * nz];
                for (ki, &w) in k.iter().enumerate() {
                    let yi = reflect_idx(y as isize + ki as isize - r, ny);
                    let src_line = &slab_in[yi * nz..(yi + 1) * nz];
                    for z in 0..nz {
                        dst[z] += w * src_line[z];
                    }
                }
            }
        });
        cur = next;
    }

    if sigmas[0] > 0.0 {
        let k: Vec<f32> = gaussian_kernel_1d(sigmas[0], 4.0)
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let r = (k.len() / 2) as isize;
        let mut next = vec![0.0f32; nx * ny * nz];
        let yz = ny * nz;
        for_each_chunk_mut(&mut next, yz, |x, slab_out| {
            for (ki, &w) in k.iter().enumerate() {
                let xi = reflect_idx(x as isize + ki as isize - r, nx);
                let slab_in = &cur[xi * yz..(xi + 1) * yz];
                for i in 0..yz {
                    slab_out[i] += w * slab_in[i];
                }
            }
        });
        cur = next;
    }

    cur
}

/// Separable 2D uniform (box) filter with reflect mode (matching `scipy.ndimage.uniform_filter`).
pub fn uniform_filter_2d(src: &[f32], ny: usize, nx: usize, size: usize) -> Vec<f32> {
    let half_lo = (size / 2) as isize;
    let half_hi = (size as isize) - half_lo - 1;
    let inv = 1.0f32 / (size as f32);

    let mut tmp = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut tmp, nx, |y, row_out| {
        let row_in = &src[y * nx..(y + 1) * nx];
        for x in 0..nx {
            let mut s = 0.0f32;
            for d in -half_lo..=half_hi {
                s += row_in[reflect_idx(x as isize + d, nx)];
            }
            row_out[x] = s * inv;
        }
    });

    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        for x in 0..nx {
            let mut s = 0.0f32;
            for d in -half_lo..=half_hi {
                s += tmp[reflect_idx(y as isize + d, ny) * nx + x];
            }
            row_out[x] = s * inv;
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

    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        for x in 0..nx {
            let mut m = f32::NEG_INFINITY;
            for d in -half_lo..=half_hi {
                let v = tmp[reflect_idx(y as isize + d, ny) * nx + x];
                if v > m {
                    m = v;
                }
            }
            row_out[x] = m;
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
    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for x in 0..nx {
            let xi = x as isize;
            let mut m = f32::INFINITY;
            for &(dy, dx) in offsets {
                let yy = reflect_idx(yi + dy, ny);
                let xx = reflect_idx(xi + dx, nx);
                let v = src[yy * nx + xx];
                if v < m {
                    m = v;
                }
            }
            row_out[x] = m;
        }
    });
    out
}

pub fn grey_dilation_2d(src: &[f32], ny: usize, nx: usize, offsets: &[(isize, isize)]) -> Vec<f32> {
    let mut out = vec![0.0f32; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for x in 0..nx {
            let xi = x as isize;
            let mut m = f32::NEG_INFINITY;
            for &(dy, dx) in offsets {
                let yy = reflect_idx(yi + dy, ny);
                let xx = reflect_idx(xi + dx, nx);
                let v = src[yy * nx + xx];
                if v > m {
                    m = v;
                }
            }
            row_out[x] = m;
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
    let mut out = vec![false; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for x in 0..nx {
            let xi = x as isize;
            let mut ok = true;
            for &(dy, dx) in &offs {
                let yy = yi + dy;
                let xx = xi + dx;
                if yy < 0
                    || yy >= ny as isize
                    || xx < 0
                    || xx >= nx as isize
                    || !src[yy as usize * nx + xx as usize]
                {
                    ok = false;
                    break;
                }
            }
            row_out[x] = ok;
        }
    });
    out
}

pub fn binary_dilation_2d(src: &[bool], ny: usize, nx: usize, r: isize) -> Vec<bool> {
    let offs = disk_offsets(r);
    let mut out = vec![false; ny * nx];
    for_each_chunk_mut(&mut out, nx, |y, row_out| {
        let yi = y as isize;
        for x in 0..nx {
            let xi = x as isize;
            let mut hit = false;
            for &(dy, dx) in &offs {
                let yy = yi + dy;
                let xx = xi + dx;
                if yy >= 0
                    && yy < ny as isize
                    && xx >= 0
                    && xx < nx as isize
                    && src[yy as usize * nx + xx as usize]
                {
                    hit = true;
                    break;
                }
            }
            row_out[x] = hit;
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
    let idx = |x: usize, y: usize, z: usize| (x * ny + y) * nz + z;
    let mut cur = mask.to_vec();

    for _ in 0..iterations {
        let mut next = vec![false; nx * ny * nz];
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let hit = cur[idx(x, y, z)]
                        || (x > 0 && cur[idx(x - 1, y, z)])
                        || (x + 1 < nx && cur[idx(x + 1, y, z)])
                        || (y > 0 && cur[idx(x, y - 1, z)])
                        || (y + 1 < ny && cur[idx(x, y + 1, z)])
                        || (z > 0 && cur[idx(x, y, z - 1)])
                        || (z + 1 < nz && cur[idx(x, y, z + 1)]);
                    next[idx(x, y, z)] = hit;
                }
            }
        }
        cur = next;
    }

    for _ in 0..iterations {
        let mut next = vec![false; nx * ny * nz];
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let ok = cur[idx(x, y, z)]
                        && (x > 0 && cur[idx(x - 1, y, z)])
                        && (x + 1 < nx && cur[idx(x + 1, y, z)])
                        && (y > 0 && cur[idx(x, y - 1, z)])
                        && (y + 1 < ny && cur[idx(x, y + 1, z)])
                        && (z > 0 && cur[idx(x, y, z - 1)])
                        && (z + 1 < nz && cur[idx(x, y, z + 1)]);
                    next[idx(x, y, z)] = ok;
                }
            }
        }
        cur = next;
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

    let mut dist = vec![0.0f32; nx * ny * nz];
    let cols = map_range(yz, |k| {
        let mut f = vec![0.0f64; nx];
        let mut out = vec![0.0f64; nx];
        let mut v = vec![0usize; nx];
        let mut zbuf = vec![0.0f64; nx + 1];
        for x in 0..nx {
            f[x] = buf[x * yz + k];
        }
        edt_1d_weighted(&f, sp[0], &mut out, &mut v, &mut zbuf);
        out.into_iter().map(|d2| d2.sqrt() as f32).collect::<Vec<f32>>()
    });
    for (k, col) in cols.into_iter().enumerate() {
        for x in 0..nx {
            dist[x * yz + k] = col[x];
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

    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let z0 = z.floor() as usize;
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
