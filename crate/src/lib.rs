mod math;
mod nifti;
mod render;
mod shaders;
mod tf;
mod volume;

use math::{add, dot, mat_mul, normalize, perspective, scale, view, Camera, V3};
use nifti::Loader;
use render::{Frame, Renderer};
use volume::Volume;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

/// Fraction of the slice viewport the image may fill.
const SLICE_FIT: f32 = 0.94;
/// Per-call time budget for incremental loading, ms.
const BUDGET_MS: f64 = 12.0;
const TRIAD_INSET: f32 = 38.0;
const TRIAD_LEN: f32 = 20.0;

/// In-plane (horizontal, vertical) volume axes of the slice view for a slicing axis:
/// sagittal → (y, z), coronal → (x, z), axial → (x, y).
fn plane(axis: usize) -> (usize, usize) {
    [(1, 2), (0, 2), (0, 1)][axis]
}

fn js<E: ToString>(e: E) -> JsValue {
    JsValue::from_str(&e.to_string())
}

#[wasm_bindgen]
pub struct Viewer {
    r: Renderer,
    vol: Option<Volume>,
    loader: Option<Loader>,
    upload_z: usize,
    ready: bool,
    cam: Camera,
    axis: usize,
    slice: usize,
    below: bool,
    cap: bool,
    mode: i32,
    tf_min: f32,
    level: f32,
    width: f32,
    dpr: f32,
    canvas: [f32; 2],
    r3: [f32; 4],
    r2: [f32; 4],
}

#[wasm_bindgen]
impl Viewer {
    #[wasm_bindgen(constructor)]
    pub fn new(canvas: HtmlCanvasElement) -> Result<Viewer, JsValue> {
        let mut v = Viewer {
            r: Renderer::new(&canvas).map_err(js)?,
            vol: None,
            loader: None,
            upload_z: 0,
            ready: false,
            cam: Camera { target: [0.0; 3], yaw: 2.0, pitch: 0.45, dist: 600.0, tan_half: 14f32.to_radians().tan() },
            axis: 2,
            slice: 0,
            below: true,
            cap: true,
            mode: 0,
            tf_min: -1024.0,
            level: 40.0,
            width: 80.0,
            dpr: 1.0,
            canvas: [1.0, 1.0],
            r3: [0.0; 4],
            r2: [0.0; 4],
        };
        v.set_preset(0)?;
        Ok(v)
    }

    /// Names of the 3D rendering presets, in `set_preset` order.
    pub fn presets() -> Vec<String> {
        tf::PRESETS.iter().map(|p| p.name.to_string()).collect()
    }

    /// Canvas size and the two viewport rects, all in CSS pixels relative to the canvas.
    #[allow(clippy::too_many_arguments)]
    pub fn set_layout(&mut self, dpr: f32, cw: f32, ch: f32, x3: f32, y3: f32, w3: f32, h3: f32, x2: f32, y2: f32, w2: f32, h2: f32) {
        self.dpr = dpr;
        self.canvas = [cw, ch];
        self.r3 = [x3, y3, w3, h3];
        self.r2 = [x2, y2, w2, h2];
    }

    // ---- loading -------------------------------------------------------

    /// Start loading a .nii / .nii.gz file. Drive it with `load_step`.
    pub fn begin_load(&mut self, bytes: Vec<u8>) -> Result<(), JsValue> {
        self.vol = None;
        self.ready = false;
        self.r.free_volume();
        self.loader = None;
        self.loader = Some(Loader::new(bytes).map_err(js)?);
        Ok(())
    }

    /// Do a few milliseconds of decoding / GPU upload. Returns progress in [0, 1];
    /// 1 means the volume is ready to render.
    pub fn load_step(&mut self) -> Result<f32, JsValue> {
        let t0 = js_sys::Date::now();
        if let Some(ld) = self.loader.as_mut() {
            while !ld.step().map_err(js)? {
                if js_sys::Date::now() - t0 > BUDGET_MS {
                    return Ok(0.85 * ld.progress());
                }
            }
            let vol = self.loader.take().unwrap().finish();
            self.r.alloc_volume(&vol).map_err(js)?;
            self.vol = Some(vol);
            self.upload_z = 0;
            return Ok(0.85);
        }
        if let (Some(vol), false) = (self.vol.as_ref(), self.ready) {
            let nz = vol.dims[2];
            while self.upload_z < nz {
                let n = (nz - self.upload_z).min(4);
                self.r.upload_slab(vol, self.upload_z, n).map_err(js)?;
                self.upload_z += n;
                if self.upload_z < nz && js_sys::Date::now() - t0 > BUDGET_MS {
                    return Ok(0.85 + 0.15 * self.upload_z as f32 / nz as f32);
                }
            }
            self.r.upload_grid(vol).map_err(js)?;
            self.ready = true;
            self.slice = self.centre_slice();
            self.reset_view();
        }
        Ok(1.0)
    }

    /// [nx, ny, nz, sx, sy, sz (mm), min HU, max HU], or empty when nothing is loaded.
    pub fn info(&self) -> Vec<f32> {
        match &self.vol {
            Some(v) if self.ready => vec![
                v.dims[0] as f32, v.dims[1] as f32, v.dims[2] as f32,
                v.spacing[0], v.spacing[1], v.spacing[2],
                v.min as f32, v.max as f32,
            ],
            _ => vec![],
        }
    }

    // ---- state ---------------------------------------------------------

    pub fn slice(&self) -> u32 {
        self.slice as u32
    }

    pub fn set_slice(&mut self, k: i32) {
        if let Some(v) = &self.vol {
            self.slice = k.clamp(0, v.dims[self.axis] as i32 - 1) as usize;
        }
    }

    /// Slice along x (0, sagittal), y (1, coronal) or z (2, axial). Keeps the side of the
    /// volume whose cut face is turned toward the camera and returns true when that is
    /// the low-index side.
    pub fn set_axis(&mut self, axis: usize) -> bool {
        self.axis = axis.min(2);
        self.slice = self.centre_slice();
        self.below = self.cam.basis().eye[self.axis] > self.subject().0[self.axis];
        self.below
    }

    /// true: render slices from index 0 up to the selected one; false: from it to the end.
    pub fn set_below(&mut self, below: bool) {
        self.below = below;
    }

    /// Show the raw slice on faces where the slab cuts through tissue.
    pub fn set_cap(&mut self, cap: bool) {
        self.cap = cap;
    }

    pub fn set_preset(&mut self, i: usize) -> Result<(), JsValue> {
        let p = tf::PRESETS.get(i).ok_or_else(|| js("unknown preset"))?;
        let (lut, tf_min) = tf::build(p);
        self.r.set_tf(&lut).map_err(js)?;
        self.mode = p.mode;
        self.tf_min = tf_min;
        Ok(())
    }

    pub fn set_window(&mut self, level: f32, width: f32) {
        self.level = level;
        self.width = width.max(1.0);
    }

    // ---- camera --------------------------------------------------------

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.cam.yaw -= dx * 0.006;
        self.cam.pitch = (self.cam.pitch + dy * 0.006).clamp(-1.55, 1.55);
    }

    pub fn pan(&mut self, dx: f32, dy: f32) {
        let b = self.cam.basis();
        let mm_per_px = 2.0 * self.cam.dist * self.cam.tan_half / self.r3[3].max(1.0);
        self.cam.target = add(self.cam.target, add(scale(b.right, -dx * mm_per_px), scale(b.up, dy * mm_per_px)));
    }

    pub fn zoom(&mut self, delta: f32) {
        let r = self.subject().1;
        self.cam.dist = (self.cam.dist * (delta * 0.0015).exp()).clamp(r * 0.25, r * 12.0);
    }

    pub fn reset_view(&mut self) {
        let aspect = (self.r3[2] / self.r3[3].max(1.0)).clamp(0.2, 1.0);
        let half_fov = (self.cam.tan_half * aspect).atan();
        let (centre, r) = self.subject();
        self.cam.target = centre;
        self.cam.yaw = 2.0;
        self.cam.pitch = 0.45;
        self.cam.dist = r / half_fov.sin() * 0.95;
    }

    // ---- picking -------------------------------------------------------

    /// Slice whose cut plane sits under the cursor: the point on the slicing axis (through
    /// the subject's centre) closest to the cursor ray. Coordinates are CSS px inside the 3D viewport.
    pub fn pick_slice(&self, x: f32, y: f32) -> i32 {
        let Some(vol) = &self.vol else { return 0 };
        let a = self.axis;
        let n = vol.dims[a] as f32;
        let [_, _, w, h] = self.r3;
        if w < 1.0 || h < 1.0 {
            return self.slice as i32;
        }
        let b = self.cam.basis();
        let t = self.cam.tan_half;
        let rd = normalize(add(
            b.fwd,
            add(scale(b.right, (2.0 * x / w - 1.0) * t * w / h), scale(b.up, (1.0 - 2.0 * y / h) * t)),
        ));
        let denom = 1.0 - rd[a] * rd[a];
        let k = if denom > 0.03 {
            let c = self.subject().0;
            let w = [b.eye[0] - c[0], b.eye[1] - c[1], b.eye[2] - c[2]];
            let along = c[a] + (w[a] - rd[a] * dot(rd, w)) / denom;
            ((along + 0.5 * vol.size()[a]) / vol.spacing[a]).floor()
        } else {
            // Looking straight down the axis: fall back to cursor height.
            ((1.0 - y / h) * n).floor()
        };
        k.clamp(0.0, n - 1.0) as i32
    }

    /// Voxel under the cursor in the slice viewport: [x, y, z, HU], or empty if outside.
    pub fn probe(&self, x: f32, y: f32) -> Vec<f32> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let [_, _, w, h] = self.r2;
        let s = self.slice_scale(vol);
        let u = 1.0 - ((x / w - 0.5) * s[0] + 0.5);
        let v = (0.5 - y / h) * s[1] + 0.5;
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return vec![];
        }
        let (hx, vx) = plane(self.axis);
        let mut i = [0usize; 3];
        i[self.axis] = self.slice;
        i[hx] = (u * vol.dims[hx] as f32) as usize;
        i[vx] = (v * vol.dims[vx] as f32) as usize;
        vec![i[0] as f32, i[1] as f32, i[2] as f32, vol.at(i[0], i[1], i[2]) as f32]
    }

    /// Tips of the R / A / S orientation axes in CSS px inside the 3D viewport.
    pub fn axis_tips(&self) -> Vec<f32> {
        let b = self.cam.basis();
        let c = [TRIAD_INSET, self.r3[3] - TRIAD_INSET];
        let l = TRIAD_LEN + 9.0;
        let mut out = Vec::with_capacity(6);
        for a in 0..3 {
            let mut e = [0.0; 3];
            e[a] = 1.0;
            out.push(c[0] + l * dot(e, b.right));
            out.push(c[1] - l * dot(e, b.up));
        }
        out
    }

    // ---- drawing -------------------------------------------------------

    /// quality 0: interactive (reduced resolution, coarse steps); 1: full.
    pub fn render(&mut self, quality: u32) {
        let b = self.cam.basis();
        let [cw, ch] = self.canvas;
        let px = |v: f32| (v * self.dpr).round() as i32;
        let rect = |r: [f32; 4]| [px(r[0]), px(ch) - px(r[1] + r[3]), px(r[2]), px(r[3])];
        let (w3, h3) = (self.r3[2].max(1.0), self.r3[3].max(1.0));

        let mut frame = Frame {
            vol: None,
            canvas: [px(cw), px(ch)],
            rect3: rect(self.r3),
            rect2: rect(self.r2),
            tan_half: self.cam.tan_half,
            mvp: math::IDENTITY,
            lo: [0.0; 3],
            hi: [1.0; 3],
            slice_origin: [0.0; 3],
            slice_u: [0.0; 3],
            slice_v: [0.0; 3],
            cap: self.cap,
            mode: self.mode,
            tf_min: self.tf_min,
            win_lo: self.level - 0.5 * self.width,
            win_width: self.width,
            scale: if quality == 0 { (1.0 / self.dpr).clamp(0.5, 1.0) } else { 1.0 },
            step_mm: 1.0,
            slice_scale: [1.0; 2],
            box_back: &[],
            box_front: &[],
            cut: &[],
            triad: &[],
            basis: b,
        };
        let (mut back, mut front, mut cut, mut triad) = (vec![], vec![], vec![], vec![]);

        if let Some(vol) = self.vol.as_ref().filter(|_| self.ready) {
            let b = &frame.basis;
            let size = vol.size();
            let half = scale(size, 0.5);
            let far = self.cam.dist + 4.0 * dot(size, size).sqrt();
            let proj = perspective(self.cam.tan_half, w3 / h3, self.cam.dist * 0.02, far);
            frame.mvp = mat_mul(&proj, &view(b.eye, b.right, b.up, b.fwd));

            let ax = self.axis;
            let (hx, vx) = plane(ax);
            let cut_t = (self.slice as f32 + 0.5) / vol.dims[ax] as f32;
            if self.below {
                frame.hi[ax] = cut_t;
            } else {
                frame.lo[ax] = cut_t;
            }
            // Slice view: horizontal axis mirrored (patient right / anterior on screen
            // left), vertical axis up.
            frame.slice_origin[ax] = cut_t;
            frame.slice_origin[hx] = 1.0;
            frame.slice_u[hx] = -1.0;
            frame.slice_v[vx] = 1.0;
            let voxel = vol.spacing.iter().cloned().fold(f32::MAX, f32::min);
            frame.step_mm = voxel * if quality == 0 { 1.0 } else { 0.5 };
            frame.slice_scale = self.slice_scale(vol);

            // Box edges, split by whether they lie on a camera-facing face.
            let facing = |axis: usize, sign: f32| sign * b.eye[axis] > half[axis];
            for a in 0..3 {
                let (u, v) = ((a + 1) % 3, (a + 2) % 3);
                for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    let mut p = [0.0; 3];
                    p[u] = su * half[u];
                    p[v] = sv * half[v];
                    let (mut p0, mut p1) = (p, p);
                    p0[a] = -half[a];
                    p1[a] = half[a];
                    let dst = if facing(u, su) || facing(v, sv) { &mut front } else { &mut back };
                    dst.extend_from_slice(&p0);
                    dst.extend_from_slice(&p1);
                }
            }

            let corner = |i: usize| [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]][i % 4];
            for i in 0..4 {
                for c in [corner(i), corner(i + 1)] {
                    let mut p = [0.0; 3];
                    p[ax] = cut_t * size[ax] - half[ax];
                    p[hx] = c[0] * half[hx];
                    p[vx] = c[1] * half[vx];
                    cut.extend_from_slice(&p);
                }
            }

            let ndc = |x: f32, y: f32| [2.0 * x / w3 - 1.0, 1.0 - 2.0 * y / h3, 0.0];
            let c = [TRIAD_INSET, h3 - TRIAD_INSET];
            for a in 0..3 {
                let mut e: V3 = [0.0; 3];
                e[a] = 1.0;
                triad.extend_from_slice(&ndc(c[0], c[1]));
                triad.extend_from_slice(&ndc(c[0] + TRIAD_LEN * dot(e, b.right), c[1] - TRIAD_LEN * dot(e, b.up)));
            }
            frame.vol = Some(vol);
        }

        frame.box_back = &back;
        frame.box_front = &front;
        frame.cut = &cut;
        frame.triad = &triad;
        self.r.draw(&frame);
    }
}

impl Viewer {
    /// Centre (world mm) and bounding radius of the non-air content.
    fn subject(&self) -> (V3, f32) {
        self.vol.as_ref().map_or(([0.0; 3], 150.0), |v| {
            let half = scale(v.size(), 0.5);
            let [lo, hi] = v.content;
            let centre = [0, 1, 2].map(|a| 0.5 * (lo[a] + hi[a]) * v.spacing[a] - half[a]);
            let ext = [0, 1, 2].map(|a| (hi[a] - lo[a]) * v.spacing[a]);
            (centre, 0.5 * dot(ext, ext).sqrt())
        })
    }

    /// Maps slice-viewport UV (centred) to image UV, preserving physical aspect.
    fn slice_scale(&self, vol: &Volume) -> [f32; 2] {
        let [_, _, w, h] = self.r2;
        let size = vol.size();
        let (hx, vx) = plane(self.axis);
        let px_per_mm = (w / size[hx]).min(h / size[vx]) * SLICE_FIT;
        [w / (size[hx] * px_per_mm), h / (size[vx] * px_per_mm)]
    }

    /// Slice through the middle of the subject along the current axis.
    fn centre_slice(&self) -> usize {
        self.vol.as_ref().map_or(0, |v| {
            let c = 0.5 * (v.content[0][self.axis] + v.content[1][self.axis]);
            (c as usize).min(v.dims[self.axis] - 1)
        })
    }
}
