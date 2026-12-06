//! Transfer-function presets: piecewise-linear HU → colour/opacity.
//! Opacity is per millimetre of ray travel.

pub struct Preset {
    pub name: &'static str,
    /// 0 = shaded composite, 1 = maximum intensity projection.
    pub mode: i32,
    pub points: &'static [(f32, [f32; 3], f32)],
}

const SKIN: [f32; 3] = [0.76, 0.74, 0.71];
const BONE: [f32; 3] = [0.91, 0.88, 0.80];
const VESSEL: [f32; 3] = [0.78, 0.24, 0.19];
const VESSEL_HI: [f32; 3] = [0.88, 0.56, 0.42];

pub const PRESETS: &[Preset] = &[
    Preset { name: "mip", mode: 1, points: &[] },
    Preset {
        name: "bone",
        mode: 0,
        points: &[(150.0, BONE, 0.0), (300.0, BONE, 1.0)],
    },
    Preset {
        name: "surface",
        mode: 0,
        points: &[
            (-420.0, SKIN, 0.0),
            (-200.0, SKIN, 1.0),
            (120.0, SKIN, 1.0),
            (300.0, BONE, 1.0),
        ],
    },
    Preset {
        name: "vessels",
        mode: 0,
        points: &[
            (110.0, VESSEL, 0.0),
            (220.0, VESSEL, 0.5),
            (400.0, VESSEL_HI, 0.9),
            (600.0, BONE, 1.0),
        ],
    },
    Preset {
        name: "shell",
        mode: 0,
        points: &[
            (-600.0, SKIN, 0.0),
            (-350.0, SKIN, 0.12),
            (-120.0, SKIN, 0.0),
            (140.0, BONE, 0.0),
            (300.0, BONE, 1.0),
        ],
    },
];

pub const LUT_SIZE: usize = 2048;

/// RGBA8 lookup table over [-1024, 3072) HU, plus the lowest HU with any opacity.
pub fn build(p: &Preset) -> (Vec<u8>, f32) {
    let mut lut = vec![0u8; LUT_SIZE * 4];
    let pts = p.points;
    let mut tf_min = 4000.0f32;
    if pts.is_empty() {
        return (lut, -1024.0);
    }
    for i in 0..LUT_SIZE {
        let hu = -1023.0 + 2.0 * i as f32;
        let (rgb, a) = if hu <= pts[0].0 {
            (pts[0].1, pts[0].2)
        } else if hu >= pts[pts.len() - 1].0 {
            (pts[pts.len() - 1].1, pts[pts.len() - 1].2)
        } else {
            let j = pts.iter().position(|q| q.0 > hu).unwrap();
            let (a, b) = (&pts[j - 1], &pts[j]);
            let t = (hu - a.0) / (b.0 - a.0);
            (
                [0, 1, 2].map(|c| a.1[c] + (b.1[c] - a.1[c]) * t),
                a.2 + (b.2 - a.2) * t,
            )
        };
        let q = (a * 255.0 + 0.5) as u8;
        if q > 0 {
            tf_min = tf_min.min(hu);
        }
        for c in 0..3 {
            lut[i * 4 + c] = (rgb[c] * 255.0 + 0.5) as u8;
        }
        lut[i * 4 + 3] = q;
    }
    (lut, tf_min - 4.0)
}
