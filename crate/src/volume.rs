/// CT volume in canonical RAS+ voxel order (x → right, y → anterior, z → superior),
/// stored as Hounsfield units clamped to [-1024, 3071].
pub struct Volume {
    pub dims: [usize; 3],
    pub spacing: [f32; 3],
    pub affine: [[f64; 4]; 4],
    pub data: Vec<i16>,
    pub min: i16,
    pub max: i16,
    /// Per-block maxima (BLOCK³ voxels, padded by one voxel) for empty-space skipping.
    pub grid_dims: [usize; 3],
    pub grid: Vec<i16>,
    /// Bounding box of everything denser than air, in voxels (lo, hi).
    pub content: [[f32; 3]; 2],
}

pub const BLOCK: usize = 8;
/// HU above which a voxel counts as part of the subject.
const CONTENT_MIN: i16 = -300;

impl Volume {
    pub fn new(dims: [usize; 3], spacing: [f32; 3], affine: [[f64; 4]; 4], data: Vec<i16>) -> Volume {
        let [nx, ny, nz] = dims;
        let g = [nx.div_ceil(BLOCK), ny.div_ceil(BLOCK), nz.div_ceil(BLOCK)];
        let mut grid = vec![i16::MIN; g[0] * g[1] * g[2]];
        let mut row_max = vec![i16::MIN; g[0]];
        let (mut lo, mut hi) = (i16::MAX, i16::MIN);

        for z in 0..nz {
            let gz0 = z.saturating_sub(1) / BLOCK;
            let gz1 = ((z + 1) / BLOCK).min(g[2] - 1);
            for y in 0..ny {
                let row = &data[(z * ny + y) * nx..][..nx];
                for (gx, c) in row.chunks(BLOCK).enumerate() {
                    let mut m = i16::MIN;
                    for &v in c {
                        m = m.max(v);
                        lo = lo.min(v);
                    }
                    let x0 = gx * BLOCK;
                    if x0 > 0 {
                        m = m.max(row[x0 - 1]);
                    }
                    if x0 + BLOCK < nx {
                        m = m.max(row[x0 + BLOCK]);
                    }
                    row_max[gx] = m;
                    hi = hi.max(m);
                }
                let gy0 = y.saturating_sub(1) / BLOCK;
                let gy1 = ((y + 1) / BLOCK).min(g[1] - 1);
                for gz in gz0..=gz1 {
                    for gy in gy0..=gy1 {
                        let dst = &mut grid[(gz * g[1] + gy) * g[0]..][..g[0]];
                        for (d, &m) in dst.iter_mut().zip(&row_max) {
                            *d = (*d).max(m);
                        }
                    }
                }
            }
        }

        let (mut c0, mut c1) = ([usize::MAX; 3], [0usize; 3]);
        for (i, _) in grid.iter().enumerate().filter(|(_, &m)| m > CONTENT_MIN) {
            let cell = [i % g[0], i / g[0] % g[1], i / (g[0] * g[1])];
            for a in 0..3 {
                c0[a] = c0[a].min(cell[a] * BLOCK);
                c1[a] = c1[a].max(((cell[a] + 1) * BLOCK).min(dims[a]));
            }
        }
        let content = if c0[0] == usize::MAX {
            [[0.0; 3], dims.map(|d| d as f32)]
        } else {
            [c0.map(|v| v as f32), c1.map(|v| v as f32)]
        };

        Volume { dims, spacing, affine, data, min: lo, max: hi, grid_dims: g, grid, content }
    }

    #[inline]
    pub fn at(&self, i: usize, j: usize, k: usize) -> i16 {
        self.data[(k * self.dims[1] + j) * self.dims[0] + i]
    }

    /// Physical extent in mm.
    pub fn size(&self) -> [f32; 3] {
        [
            self.dims[0] as f32 * self.spacing[0],
            self.dims[1] as f32 * self.spacing[1],
            self.dims[2] as f32 * self.spacing[2],
        ]
    }
}
