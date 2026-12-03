pub type V3 = [f32; 3];
pub type M4 = [f32; 16];

pub const IDENTITY: M4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

#[inline]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
pub fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline]
pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
pub fn normalize(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0.0 {
        scale(a, 1.0 / l)
    } else {
        a
    }
}

pub fn perspective(tan_half: f32, aspect: f32, near: f32, far: f32) -> M4 {
    let f = 1.0 / tan_half;
    let mut m = [0.0; 16];
    m[0] = f / aspect;
    m[5] = f;
    m[10] = (far + near) / (near - far);
    m[11] = -1.0;
    m[14] = 2.0 * far * near / (near - far);
    m
}

pub fn view(eye: V3, right: V3, up: V3, fwd: V3) -> M4 {
    [
        right[0], up[0], -fwd[0], 0.0,
        right[1], up[1], -fwd[1], 0.0,
        right[2], up[2], -fwd[2], 0.0,
        -dot(right, eye), -dot(up, eye), dot(fwd, eye), 1.0,
    ]
}

/// a * b, column-major.
pub fn mat_mul(a: &M4, b: &M4) -> M4 {
    let mut m = [0.0; 16];
    for c in 0..4 {
        for r in 0..4 {
            m[c * 4 + r] = (0..4).map(|k| a[k * 4 + r] * b[c * 4 + k]).sum();
        }
    }
    m
}

/// Orbit camera around a target, +z (superior) up. World units are mm.
pub struct Camera {
    pub target: V3,
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub tan_half: f32,
}

pub struct Basis {
    pub eye: V3,
    pub right: V3,
    pub up: V3,
    pub fwd: V3,
}

impl Camera {
    pub fn basis(&self) -> Basis {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let d = [cp * cy, cp * sy, sp];
        let fwd = scale(d, -1.0);
        let right = normalize(cross(fwd, [0.0, 0.0, 1.0]));
        Basis {
            eye: add(self.target, scale(d, self.dist)),
            right,
            up: cross(right, fwd),
            fwd,
        }
    }
}
