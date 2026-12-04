//! Small 3D/4D linear algebra helpers (f64) matching canonical NIfTI affines.

pub type Vec3 = [f64; 3];
pub type Mat4 = [[f64; 4]; 4];

#[inline]
pub fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn normalize3(a: Vec3) -> Vec3 {
    let n = norm3(a);
    if n > 1e-12 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
pub fn mat4_mul_pt(m: &Mat4, p: Vec3) -> Vec3 {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += a[i][k] * b[k][j];
            }
            out[i][j] = s;
        }
    }
    out
}

/// Invert a 4x4 affine matrix (bottom row [0, 0, 0, 1]) via 3x3 cofactor inverse.
pub fn mat4_inv_affine(m: &Mat4) -> Result<Mat4, String> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;

    let det = a * c00 + b * c01 + c * c02;
    if !det.is_finite() || det.abs() < 1e-15 {
        return Err(format!("Singular 4x4 NIfTI affine (det={det})"));
    }
    let id = 1.0 / det;
    let r = [
        [c00 * id, c10 * id, c20 * id],
        [c01 * id, c11 * id, c21 * id],
        [c02 * id, c12 * id, c22 * id],
    ];
    let t = [m[0][3], m[1][3], m[2][3]];
    let it = [
        -(r[0][0] * t[0] + r[0][1] * t[1] + r[0][2] * t[2]),
        -(r[1][0] * t[0] + r[1][1] * t[1] + r[1][2] * t[2]),
        -(r[2][0] * t[0] + r[2][1] * t[1] + r[2][2] * t[2]),
    ];
    Ok([
        [r[0][0], r[0][1], r[0][2], it[0]],
        [r[1][0], r[1][1], r[1][2], it[1]],
        [r[2][0], r[2][1], r[2][2], it[2]],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

/// Linear interpolation matching `np.interp(x, xp, fp)` with clamping at endpoints.
pub fn interp1d_clamped(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    debug_assert_eq!(xp.len(), fp.len());
    let n = xp.len();
    if n == 0 {
        return 0.0;
    }
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    // Binary search for interval xp[lo] <= x <= xp[lo + 1]
    let mut lo = 0usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) >> 1;
        if xp[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dx = xp[lo + 1] - xp[lo];
    if dx.abs() < 1e-15 {
        return fp[lo];
    }
    let t = (x - xp[lo]) / dx;
    fp[lo] + t * (fp[lo + 1] - fp[lo])
}

/// Linear percentile matching `np.percentile(vals, q)` (0.0 <= q <= 100.0).
pub fn percentile_f32(vals: &mut [f32], q: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 1 {
        return vals[0] as f64;
    }
    let pos = (q.clamp(0.0, 100.0) / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - lo as f64;
    (vals[lo] as f64) * (1.0 - frac) + (vals[hi] as f64) * frac
}

pub fn median_f32(vals: &mut [f32]) -> f64 {
    percentile_f32(vals, 50.0)
}
