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
/// 2x2 layout: share of a pane the subject may fill.
const QUAD_FIT: f32 = 0.9;
/// 2x2 layout: camera distance of the 3D view relative to the one-slice layout.
const QUAD_ZOOM: f32 = 0.8;
/// Per-call time budget for incremental loading, ms.
const BUDGET_MS: f64 = 12.0;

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
    /// Slice last shown along each axis; `slice` is the live one for `axis`.
    cur: [usize; 3],
    /// Rects of the extra slice panes (2x2 layout), one per axis; zero width = not shown.
    aux: [[f32; 4]; 3],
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
    /// Label polylines as a line list (xyz pairs) in canonical voxel indices.
    labels: Vec<f32>,
    /// Shortest-distance measurement caliper lines (xyz pairs) in canonical voxel indices.
    measure: Vec<f32>,
    /// Label id per voxel on the volume's grid; empty when no label map is loaded.
    label_ids: Vec<u8>,
    show_labels: bool,
    /// Incremental in-browser MMA segmentation session, serialized JSON, and parsed segments.
    mma_session: Option<mma_tree::session::MmaSession>,
    mma_json: Option<String>,
    mma_left: Vec<mma_tree::tree::SegmentJson>,
    mma_right: Vec<mma_tree::tree::SegmentJson>,
    /// Motor cortex (M1) network weights, the running session and the last volumes (cm3, left / right).
    m1_weights: Option<mma_tree::m1::M1Weights>,
    m1_session: Option<mma_tree::m1::M1Session>,
    m1_cm3: [f32; 3],
    /// The last result of each network on this scan, run-length coded, with its volumes:
    /// switching networks shows it again without a new run. Keyed by class count (33 / 101).
    m1_kept: Vec<(u32, Vec<(u8, u32)>, [f32; 3])>,
    /// Pure non-ML Classical Diffeomorphic Demons M1 template, running session and last volumes.
    m1_classical_tpl: Option<mma_tree::m1_classical::M1ClassicalTemplate>,
    m1_classical_session: Option<mma_tree::m1_classical::M1ClassicalSession>,
    m1_classical_cm3: [f32; 3],
    /// Slice view magnification (1 = whole slice fitted) and the image point, in
    /// screen-oriented 0–1 slice coordinates, shown at the viewport centre.
    zoom2: f32,
    centre2: [f32; 2],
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
            cur: [0; 3],
            aux: [[0.0; 4]; 3],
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
            labels: Vec::new(),
            measure: Vec::new(),
            label_ids: Vec::new(),
            show_labels: true,
            mma_session: None,
            mma_json: None,
            mma_left: Vec::new(),
            mma_right: Vec::new(),
            m1_weights: None,
            m1_session: None,
            m1_cm3: [0.0; 3],
            m1_kept: Vec::new(),
            m1_classical_tpl: None,
            m1_classical_session: None,
            m1_classical_cm3: [0.0; 3],
            zoom2: 1.0,
            centre2: [0.5; 2],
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
        self.labels.clear();
        self.measure.clear();
        self.label_ids = Vec::new();
        self.mma_session = None;
        self.mma_json = None;
        self.mma_left.clear();
        self.mma_right.clear();
        self.m1_session = None;
        self.m1_cm3 = [0.0; 3];
        self.m1_kept.clear();
        self.m1_classical_session = None;
        self.m1_classical_cm3 = [0.0; 3];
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
            self.cur = [0, 1, 2].map(|a| self.centre_of(a));
            self.slice = self.cur[self.axis];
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
            self.cur[self.axis] = self.slice;
        }
    }

    /// Rects (x, y, w, h in CSS px, like `set_layout`) of the extra slice panes for the
    /// x, y and z planes: 12 numbers, a zero-size rect for a plane that has no pane.
    pub fn set_aux(&mut self, rects: Vec<f32>) {
        let was = self.quad();
        for a in 0..3 {
            self.aux[a] = [0, 1, 2, 3].map(|i| rects.get(4 * a + i).copied().unwrap_or(0.0));
        }
        if was != self.quad() {
            self.reset_slice_view();
        } else {
            self.clamp_slice_view();
        }
    }

    /// Slice shown along an axis, whether or not it is the active one.
    pub fn slice_of(&self, axis: usize) -> u32 {
        let a = axis.min(2);
        (if a == self.axis { self.slice } else { self.cur[a] }) as u32
    }

    pub fn set_slice_of(&mut self, axis: usize, k: i32) {
        let a = axis.min(2);
        if let Some(v) = &self.vol {
            let k = k.clamp(0, v.dims[a] as i32 - 1) as usize;
            self.cur[a] = k;
            if a == self.axis {
                self.slice = k;
            }
        }
    }

    /// A voxel-space point in an extra slice pane: [x, y] in CSS px, or empty.
    pub fn aux_point(&self, axis: usize, x: f32, y: f32, z: f32) -> Vec<f32> {
        let a = axis.min(2);
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let [_, _, w, h] = self.aux[a];
        let s = self.pane_scale(vol, a, 1.0);
        let c = self.pane_home(vol, a).1;
        let (hx, vx) = plane(a);
        let p = [x, y, z];
        let u = (p[hx] + 0.5) / vol.dims[hx] as f32;
        let v = (p[vx] + 0.5) / vol.dims[vx] as f32;
        vec![w * ((1.0 - u - c[0]) / s[0] + 0.5), h * (0.5 - (v - c[1]) / s[1])]
    }

    /// Voxel under the cursor in an extra slice pane: [x, y, z, HU, label id], or empty if outside.
    pub fn aux_probe(&self, axis: usize, x: f32, y: f32) -> Vec<f32> {
        let a = axis.min(2);
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let [_, _, w, h] = self.aux[a];
        if w < 1.0 || h < 1.0 {
            return vec![];
        }
        let s = self.pane_scale(vol, a, 1.0);
        let c = self.pane_home(vol, a).1;
        let u = 1.0 - ((x / w - 0.5) * s[0] + c[0]);
        let v = (0.5 - y / h) * s[1] + c[1];
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return vec![];
        }
        let (hx, vx) = plane(a);
        let mut i = [0usize; 3];
        i[a] = self.slice_of(a) as usize;
        i[hx] = (u * vol.dims[hx] as f32) as usize;
        i[vx] = (v * vol.dims[vx] as f32) as usize;
        let id = self.label_ids.get((i[2] * vol.dims[1] + i[1]) * vol.dims[0] + i[0]).copied().unwrap_or(0);
        vec![i[0] as f32, i[1] as f32, i[2] as f32, vol.at(i[0], i[1], i[2]) as f32, id as f32]
    }

    /// Slice along x (0, sagittal), y (1, coronal) or z (2, axial). Keeps the side of the
    /// volume whose cut face is turned toward the camera and returns true when that is
    /// the low-index side.
    pub fn set_axis(&mut self, axis: usize) -> bool {
        self.cur[self.axis] = self.slice;
        self.axis = axis.min(2);
        self.reset_slice_view();
        self.slice = self.cur[self.axis];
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

    // ---- labels --------------------------------------------------------

    /// Label polylines for the loaded volume: a line list (x, y, z per vertex, two
    /// vertices per segment) in continuous canonical voxel indices, voxel centres at
    /// integers. An empty list clears them.
    pub fn set_labels(&mut self, lines: Vec<f32>) {
        self.labels = lines;
        self.labels.truncate(self.labels.len() / 6 * 6);
    }

    /// Shortest-distance measurement caliper lines (xyz pairs in canonical voxel indices).
    pub fn set_measure_lines(&mut self, lines: Vec<f32>) {
        self.measure = lines;
        self.measure.truncate(self.measure.len() / 6 * 6);
    }

    /// Register a preloaded `.mma.json` document so exact MMA <-> M1 least-distance queries
    /// work immediately without re-running the in-browser MMA tracer. Pass empty string to clear.
    pub fn set_mma_json(&mut self, json: String) -> Result<(), JsValue> {
        if json.trim().is_empty() {
            self.mma_left.clear();
            self.mma_right.clear();
            return Ok(());
        }
        let doc: mma_tree::distance::ParsedMmaDoc = serde_json::from_str(&json).map_err(js)?;
        self.mma_left = doc.left_segments().to_vec();
        self.mma_right = doc.right_segments().to_vec();
        Ok(())
    }

    /// Compute the exact bilateral least 3D Euclidean distance (mm) between the loaded/traced
    /// MMA arterial tree and the segmented Motor Cortex (M1) mask using our 3D BVH solver.
    /// `mode`: `"ai"` (ML network M1), `"cl"` (classical M1), or `"any"` (union of both).
    pub fn mma_m1_distance(&self, mode: &str) -> Result<String, JsValue> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else {
            return Err(js("no volume loaded"));
        };
        if self.label_ids.len() != vol.dims[0] * vol.dims[1] * vol.dims[2] {
            return Ok("null".to_string());
        }
        if self.mma_left.is_empty() && self.mma_right.is_empty() {
            return Ok("null".to_string());
        }
        let (l_ids, r_ids): (&[u8], &[u8]) = match mode {
            "ai" => (&[3, 9], &[4, 10]),
            "cl" => (&[7, 9], &[8, 10]),
            _ => (&[3, 7, 9], &[4, 8, 10]),
        };
        let mut rep = mma_tree::distance::compute_mma_m1_distance(
            &self.mma_left,
            &self.mma_right,
            &self.label_ids,
            vol.dims,
            true,
            &vol.affine,
            l_ids,
            r_ids,
        );
        if rep.left.is_none() && rep.right.is_none() {
            return Ok("null".to_string());
        }
        let grid = mma_tree::tree::FortranI16Grid {
            data: &vol.data,
            dims: vol.dims,
            spacing: [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64],
            affine: vol.affine,
        };
        mma_tree::diameter::attach_closest_diameters(&grid, &self.mma_left, &self.mma_right, &mut rep);
        serde_json::to_string(&rep).map_err(js)
    }

    /// The `top_k` branches of the traced artery that come closest to the motor cortex, per side,
    /// nearest first and at least 4 mm apart: for each the gap, the lumen width there and the way
    /// along the artery from its entry (foramen spinosum, or the pterion) to that spot. Also the
    /// plain closest-approach report (`distance`). Route points are added in canonical voxel
    /// indices (`path_voxel`, flat xyz) so they can be drawn. `mode` as in `mma_m1_distance`.
    pub fn mma_m1_approach(&self, mode: &str, top_k: usize) -> Result<String, JsValue> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else {
            return Err(js("no volume loaded"));
        };
        if self.label_ids.len() != vol.dims[0] * vol.dims[1] * vol.dims[2]
            || (self.mma_left.is_empty() && self.mma_right.is_empty())
        {
            return Ok("null".to_string());
        }
        let (l_ids, r_ids): (&[u8], &[u8]) = match mode {
            "ai" => (&[3, 9], &[4, 10]),
            "cl" => (&[7, 9], &[8, 10]),
            _ => (&[3, 7, 9], &[4, 8, 10]),
        };
        let grid = mma_tree::tree::FortranI16Grid {
            data: &vol.data,
            dims: vol.dims,
            spacing: [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64],
            affine: vol.affine,
        };
        let cfg = mma_tree::routing::RoutingConfig { top_k: top_k.clamp(1, 12), ..Default::default() };
        let (dist, routes) = mma_tree::routing::compute_mma_m1_distance_and_routing(
            Some(&grid),
            &self.mma_left,
            &self.mma_right,
            &self.label_ids,
            vol.dims,
            true,
            &vol.affine,
            l_ids,
            r_ids,
            None,
            cfg,
        );
        if routes.left.is_none() && routes.right.is_none() {
            return Ok("null".to_string());
        }
        let inv = mma_tree::math::mat4_inv_affine(&vol.affine).map_err(js)?;
        let to_vox = |w: &serde_json::Value| -> Option<[f64; 3]> {
            let a = w.as_array()?;
            Some(mma_tree::math::mat4_mul_pt(&inv, [a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?]))
        };
        let mut routing = serde_json::to_value(&routes).map_err(js)?;
        for side in ["left", "right"] {
            let Some(ranked) = routing[side]["ranked"].as_array_mut() else { continue };
            for r in ranked {
                if let Some(o) = r.as_object_mut() {
                    o.remove("canonical_mma");
                    o.remove("canonical_m1");
                }
                let Some(route) = r.get_mut("route").and_then(|x| x.as_object_mut()) else { continue };
                let mut flat = Vec::new();
                if let Some(pts) = route.remove("path_world_mm") {
                    for p in pts.as_array().into_iter().flatten() {
                        if let Some(v) = to_vox(p) {
                            flat.extend(v.iter().map(|c| (c * 100.0).round() / 100.0));
                        }
                    }
                }
                let pt = route.get("pterion_world_mm").and_then(to_vox);
                route.insert("path_voxel".into(), serde_json::json!(flat));
                route.insert("pterion_voxel".into(), serde_json::json!(pt));
            }
        }
        serde_json::to_string(&serde_json::json!({ "distance": dist, "routing": routing })).map_err(js)
    }

    /// Load an integer label map (.nii / .nii.gz, ids 0–255, 0 = background) that lies
    /// on the loaded volume's grid. Returns the ids present. Blocks while decoding.
    pub fn set_labelmap(&mut self, bytes: Vec<u8>) -> Result<Vec<u32>, JsValue> {
        self.clear_labelmap();
        let Some(vol) = self.vol.as_mut().filter(|_| self.ready) else { return Err(js("no volume loaded")) };
        let (dims, raw) = Loader::new(bytes).map_err(js)?.decode_all().map_err(js)?;
        if dims != vol.dims {
            return Err(js(format!("label map is {dims:?}, volume is {:?}", vol.dims)));
        }
        let ids: Vec<u8> = raw.iter().map(|&v| v.clamp(0, 255) as u8).collect();
        drop(raw);

        // Never skip a block that holds a label, whatever its HU.
        let [nx, ny, _] = dims;
        let g = vol.grid_dims;
        let b = volume::BLOCK;
        let mut seen = [false; 256];
        for (i, &id) in ids.iter().enumerate().filter(|(_, &id)| id != 0) {
            seen[id as usize] = true;
            let v = [i % nx, i / nx % ny, i / (nx * ny)];
            let lo = [0, 1, 2].map(|a| v[a].saturating_sub(1) / b);
            let hi = [0, 1, 2].map(|a| ((v[a] + 1) / b).min(g[a] - 1));
            for gz in lo[2]..=hi[2] {
                for gy in lo[1]..=hi[1] {
                    for gx in lo[0]..=hi[0] {
                        vol.grid[(gz * g[1] + gy) * g[0] + gx] = 3071;
                    }
                }
            }
        }
        self.r.upload_grid(vol).map_err(js)?;
        self.r.upload_labels(dims, &ids).map_err(js)?;
        self.label_ids = ids;
        Ok((1..256u32).filter(|&i| seen[i as usize]).collect())
    }

    pub fn clear_labelmap(&mut self) {
        self.label_ids = Vec::new();
        self.r.free_labels();
    }

    /// Colours of the label ids: 256 RGBA bytes quadruples, indexed by id.
    pub fn set_label_colors(&mut self, rgba: Vec<u8>) -> Result<(), JsValue> {
        if rgba.len() != 2048 {
            return Err(js("expected 2 x 256 RGBA colours"));
        }
        self.r.set_label_lut(&rgba).map_err(js)
    }

    pub fn set_labels_visible(&mut self, on: bool) {
        self.show_labels = on;
    }

    // ---- in-browser connected MMA segmentation (Rust/WASM) -------------

    /// Begin incremental connected MMA arterial tree segmentation on the loaded CT volume.
    /// Drive it with `segment_mma_step()` until it returns 1.0, then read `mma_result_json()`.
    pub fn begin_segment_mma(&mut self, scan_name: String) -> Result<(), JsValue> {
        if !self.ready || self.vol.is_none() {
            return Err(js("no volume loaded"));
        }
        self.mma_json = None;
        self.mma_session = Some(mma_tree::session::MmaSession::new(
            scan_name,
            mma_tree::tree::ProximalMode::Auto,
        ));
        Ok(())
    }

    /// Advance in-browser MMA segmentation for up to ~16 ms; returns progress in [0, 1].
    /// When it reaches 1.0, polylines and the 3D 1 mm tube highlight are uploaded to the GPU.
    pub fn segment_mma_step(&mut self) -> Result<f32, JsValue> {
        let t0 = js_sys::Date::now();
        let mut p;
        {
            let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else {
                return Err(js("no volume loaded"));
            };
            let Some(session) = self.mma_session.as_mut() else {
                return Ok(1.0);
            };
            let grid = mma_tree::tree::FortranI16Grid {
                data: &vol.data,
                dims: vol.dims,
                spacing: [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64],
                affine: vol.affine,
            };
            loop {
                p = session.step(&grid, 12).map_err(js)?;
                if p >= 1.0 || js_sys::Date::now() - t0 > BUDGET_MS {
                    break;
                }
            }
        }
        if p >= 1.0 {
            let mut session = self.mma_session.take().unwrap();
            if let Some(res) = session.take_result() {
                let json = serde_json::to_string(&res.doc).map_err(js)?;
                self.mma_json = Some(json);
                self.mma_left = res.left_segments.clone();
                self.mma_right = res.right_segments.clone();

                // Rasterize 1 mm 3D MMA tube mask (ids 1=L, 2=R), preserving non-MMA labels (e.g. M1 ids 3/4)
                let Some(vol) = self.vol.as_mut() else {
                    return Ok(1.0);
                };
                let sp = [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64];
                let tube = mma_tree::tree::rasterize_tube_mask(
                    vol.dims,
                    sp,
                    &res.left_segments,
                    &res.right_segments,
                    1,
                    2,
                    true,
                );
                let mut ids = if self.label_ids.len() == tube.len() {
                    let mut prev = std::mem::take(&mut self.label_ids);
                    for v in &mut prev {
                        if matches!(*v, 1 | 2 | 5 | 6) {
                            *v = 0;
                        }
                    }
                    prev
                } else {
                    vec![0u8; tube.len()]
                };
                for (dst, &t) in ids.iter_mut().zip(&tube) {
                    if t != 0 && (*dst == 0 || *dst >= 11) {
                        *dst = t;
                    }
                }
                self.commit_labels(ids)?;
            }
        }
        Ok(p)
    }

    // ---- in-browser motor cortex (M1) segmentation (Rust/WASM) ----------

    /// Load the M1 network (`M1U3` weight file). Needed once, before `begin_segment_m1`.
    pub fn set_m1_weights(&mut self, bytes: Vec<u8>) -> Result<(), JsValue> {
        self.m1_weights = Some(mma_tree::m1::M1Weights::from_bytes(&bytes).map_err(js)?);
        Ok(())
    }

    pub fn has_m1_weights(&self) -> bool {
        self.m1_weights.is_some()
    }

    /// Number of classes of the loaded network (33 or 101); 0 with none loaded.
    pub fn m1_classes(&self) -> u32 {
        self.m1_weights.as_ref().map_or(0, |w| w.n_cls as u32)
    }

    /// Begin motor cortex segmentation of the loaded scan. `tta` also runs the mirrored scan
    /// and averages (slower, slightly steadier). Drive it with `segment_m1_step()`.
    pub fn begin_segment_m1(&mut self, tta: bool) -> Result<(), JsValue> {
        if !self.ready || self.vol.is_none() {
            return Err(js("no volume loaded"));
        }
        if self.m1_weights.is_none() {
            return Err(js("M1 weights not loaded"));
        }
        self.m1_session = Some(mma_tree::m1::M1Session::new(3, 4, true, tta));
        Ok(())
    }

    /// Advance the M1 segmentation by about one frame of work; returns progress in [0, 1].
    /// At 1.0 the mask (ids 3 = left, 4 = right) is merged into the label map, under any
    /// MMA labels already there, and uploaded.
    pub fn segment_m1_step(&mut self) -> Result<f32, JsValue> {
        let t0 = js_sys::Date::now();
        let mut p;
        {
            let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else {
                return Err(js("no volume loaded"));
            };
            let (Some(session), Some(w)) = (self.m1_session.as_mut(), self.m1_weights.as_ref()) else {
                return Ok(1.0);
            };
            let grid = mma_tree::tree::FortranI16Grid {
                data: &vol.data,
                dims: vol.dims,
                spacing: [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64],
                affine: vol.affine,
            };
            loop {
                p = match session.step(&grid, w) {
                    Ok(p) => p,
                    Err(e) => {
                        self.m1_session = None;
                        return Err(js(e));
                    }
                };
                if p >= 1.0 || js_sys::Date::now() - t0 > BUDGET_MS {
                    break;
                }
            }
        }
        if p >= 1.0 {
            let mut session = self.m1_session.take().unwrap();
            if let Some((mut mask, stats)) = session.take_result() {
                self.keep_network_result();
                self.m1_cm3 = [stats.left_cm3 as f32, stats.right_cm3 as f32, if stats.vertex_cut { 1.0 } else { 0.0 }];
                // the 101-class network's structures get their own ids (39..=134), after the
                // 33-class ones (11..=38), so one label table names both
                if self.m1_weights.as_ref().is_some_and(|w| w.n_cls == 101) {
                    for m in &mut mask {
                        if *m >= 11 {
                            *m += 28;
                        }
                    }
                }
                self.put_network_mask(&mask)?;
            }
        }
        Ok(p)
    }

    /// Keep a stored label map of this scan (NIfTI bytes) as the result of the network that
    /// made it, without drawing it: `show_m1_kept` brings it up. Returns its class count.
    pub fn keep_m1_labelmap(&mut self, bytes: Vec<u8>) -> Result<u32, JsValue> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return Err(js("no volume loaded")) };
        let (dims, raw) = Loader::new(bytes).map_err(js)?.decode_all().map_err(js)?;
        if dims != vol.dims {
            return Err(js(format!("label map is {dims:?}, volume is {:?}", vol.dims)));
        }
        let mut classes = 0;
        let mut runs: Vec<(u8, u32)> = Vec::new();
        for &v in &raw {
            let m = match v {
                3 | 4 | 11..=255 => v as u8,
                9 | 10 => v as u8 - 6,
                _ => 0,
            };
            if m >= 39 {
                classes = 101;
            } else if m >= 11 && classes == 0 {
                classes = 33;
            }
            match runs.last_mut() {
                Some((last, n)) if *last == m => *n += 1,
                _ => runs.push((m, 1)),
            }
        }
        if classes != 0 {
            self.m1_kept.retain(|e| e.0 != classes);
            self.m1_kept.push((classes, runs, [0.0; 3]));
        }
        Ok(classes)
    }

    /// Which network's result is in the label map: 101, 33, or 0 for none.
    pub fn m1_shown(&self) -> u32 {
        let mut n = 0;
        for &v in &self.label_ids {
            if v >= 39 {
                return 101;
            }
            if v >= 11 {
                n = 33;
            }
        }
        n
    }

    /// Show the kept result of the network with `classes` classes, if this scan has one
    /// (from a run, or the label map that came with the scan). False when there is none.
    pub fn show_m1_kept(&mut self, classes: u32) -> Result<bool, JsValue> {
        if self.m1_shown() == classes {
            return Ok(true);
        }
        let Some(k) = self.m1_kept.iter().position(|e| e.0 == classes) else {
            return Ok(false);
        };
        self.keep_network_result();
        let k = self.m1_kept.iter().position(|e| e.0 == classes).unwrap_or(k);
        let mut mask = Vec::with_capacity(self.label_ids.len());
        for &(v, n) in &self.m1_kept[k].1 {
            mask.resize(mask.len() + n as usize, v);
        }
        self.m1_cm3 = self.m1_kept[k].2;
        self.put_network_mask(&mask)?;
        Ok(true)
    }

    /// The last M1 segmentation: [left_cm3, right_cm3, vertex_cut]. `vertex_cut` is 1 when the
    /// scan stops below the top of the head, so the upper strip is not in the image.
    pub fn m1_stats(&self) -> Vec<f32> {
        self.m1_cm3.to_vec()
    }

    // ---- in-browser pure non-ML classical motor cortex (M1) segmentation ----

    /// Load the compact `M1CT` classical brain template (gzipped or raw). Needed once before `begin_segment_m1_classical`.
    pub fn set_m1_classical_template(&mut self, bytes: Vec<u8>) -> Result<(), JsValue> {
        use std::io::Read;
        let raw = if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
            let mut dec = flate2::read::GzDecoder::new(&bytes[..]);
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(js)?;
            out
        } else {
            bytes
        };
        self.m1_classical_tpl = Some(mma_tree::m1_classical::M1ClassicalTemplate::from_bytes(&raw).map_err(js)?);
        Ok(())
    }

    pub fn has_m1_classical_template(&self) -> bool {
        self.m1_classical_tpl.is_some()
    }

    /// Begin pure non-ML Classical Diffeomorphic Demons + 3D Geodesic Snap M1 segmentation.
    /// Drive incrementally with `segment_m1_classical_step()`.
    pub fn begin_segment_m1_classical(&mut self) -> Result<(), JsValue> {
        if !self.ready || self.vol.is_none() {
            return Err(js("no volume loaded"));
        }
        if self.m1_classical_tpl.is_none() {
            return Err(js("classical M1 template not loaded"));
        }
        self.m1_classical_session = Some(mma_tree::m1_classical::M1ClassicalSession::new(
            3,
            4,
            true,
            mma_tree::m1_classical::M1ClassicalConfig::default(),
        ));
        Ok(())
    }

    /// Advance the classical M1 segmentation by ~one frame of work; returns progress in [0, 1].
    /// At 1.0 the mask (ids 3 = left, 4 = right) merges under any MMA labels and uploads to GPU.
    pub fn segment_m1_classical_step(&mut self) -> Result<f32, JsValue> {
        let t0 = js_sys::Date::now();
        let mut p;
        {
            let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else {
                return Err(js("no volume loaded"));
            };
            let (Some(session), Some(tpl)) = (self.m1_classical_session.as_mut(), self.m1_classical_tpl.as_ref()) else {
                return Ok(1.0);
            };
            let grid = mma_tree::tree::FortranI16Grid {
                data: &vol.data,
                dims: vol.dims,
                spacing: [vol.spacing[0] as f64, vol.spacing[1] as f64, vol.spacing[2] as f64],
                affine: vol.affine,
            };
            loop {
                p = match session.step(&grid, tpl) {
                    Ok(p) => p,
                    Err(e) => {
                        self.m1_classical_session = None;
                        return Err(js(e));
                    }
                };
                if p >= 1.0 || js_sys::Date::now() - t0 > BUDGET_MS {
                    break;
                }
            }
        }
        if p >= 1.0 {
            let mut session = self.m1_classical_session.take().unwrap();
            if let Some((mask, stats)) = session.take_result() {
                self.m1_classical_cm3 = [
                    stats.left_cm3 as f32,
                    stats.right_cm3 as f32,
                    if stats.vertex_cut { 1.0 } else { 0.0 },
                ];
                let mut ids = if self.label_ids.len() == mask.len() {
                    let mut prev = std::mem::take(&mut self.label_ids);
                    // drop the previous classical result (7 / 8); where both methods agreed
                    // (9 / 10) the network result (3 / 4) stays
                    for v in &mut prev {
                        match *v {
                            7 | 8 => *v = 0,
                            9 | 10 => *v -= 6,
                            _ => {}
                        }
                    }
                    prev
                } else {
                    vec![0u8; mask.len()]
                };
                for (dst, &m) in ids.iter_mut().zip(&mask) {
                    if m != 0 {
                        match *dst {
                            0 | 11..=255 => *dst = m + 4,
                            3 | 4 => *dst += 6,
                            _ => {}
                        }
                    }
                }
                self.commit_labels(ids)?;
            }
        }
        Ok(p)
    }

    /// Last classical M1 run stats: [left_cm3, right_cm3, vertex_cut].
    pub fn m1_classical_stats(&self) -> Vec<f32> {
        self.m1_classical_cm3.to_vec()
    }

    /// Agreement of the two motor cortex results in the label map: Dice of the network
    /// mask (ids 3, 4, 9, 10) and the classical mask (7, 8, 9, 10); -1 when one is missing.
    pub fn m1_agreement(&self) -> f32 {
        let (mut ai, mut cl, mut both) = (0u64, 0u64, 0u64);
        for &id in &self.label_ids {
            match id {
                3 | 4 => ai += 1,
                7 | 8 => cl += 1,
                9 | 10 => both += 1,
                _ => {}
            }
        }
        if ai + both == 0 || cl + both == 0 {
            return -1.0;
        }
        (2 * both) as f32 / (ai + cl + 2 * both) as f32
    }

    /// Serialized `.mma.json` string produced by the last `segment_mma_step()` run.
    pub fn mma_result_json(&self) -> Option<String> {
        self.mma_json.clone()
    }

    /// Sorted list of non-zero label IDs currently loaded in the 3D label map.
    pub fn labelmap_ids(&self) -> Vec<u32> {
        let mut seen = [false; 256];
        for &id in &self.label_ids {
            if id != 0 {
                seen[id as usize] = true;
            }
        }
        (1..256u32).filter(|&i| seen[i as usize]).collect()
    }

    /// A voxel-space point in the 3D viewport: [x, y (CSS px), in_slab (0 / 1)], or
    /// empty when it is behind the camera or nothing is loaded.
    pub fn project(&self, x: f32, y: f32, z: f32) -> Vec<f32> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let b = self.cam.basis();
        let p = self.world(vol, [x, y, z]);
        let d = [p[0] - b.eye[0], p[1] - b.eye[1], p[2] - b.eye[2]];
        let depth = dot(d, b.fwd);
        if depth <= 1e-3 {
            return vec![];
        }
        let [_, _, w, h] = self.r3;
        let t = self.cam.tan_half * depth;
        let sx = (0.5 + 0.5 * dot(d, b.right) / (t * w / h.max(1.0))) * w;
        let sy = (0.5 - 0.5 * dot(d, b.up) / t) * h;
        vec![sx, sy, if self.in_slab([x, y, z]) { 1.0 } else { 0.0 }]
    }

    /// A voxel-space point in the slice viewport, ignoring its position along the
    /// slicing axis: [x, y] in CSS px, or empty when nothing is loaded.
    pub fn slice_point(&self, x: f32, y: f32, z: f32) -> Vec<f32> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let [_, _, w, h] = self.r2;
        let s = self.slice_scale(vol);
        let (hx, vx) = plane(self.axis);
        let p = [x, y, z];
        let u = (p[hx] + 0.5) / vol.dims[hx] as f32;
        let v = (p[vx] + 0.5) / vol.dims[vx] as f32;
        vec![w * ((1.0 - u - self.centre2[0]) / s[0] + 0.5), h * (0.5 - (v - self.centre2[1]) / s[1])]
    }

    // ---- slice view zoom ------------------------------------------------

    /// Magnify the slice view by `factor`, keeping the image point under the cursor
    /// (CSS px inside the slice viewport) in place. Returns the new magnification.
    pub fn zoom_slice(&mut self, factor: f32, x: f32, y: f32) -> f32 {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return self.zoom2 };
        let [_, _, w, h] = self.r2;
        let off = [x / w.max(1.0) - 0.5, 0.5 - y / h.max(1.0)];
        let s0 = self.slice_scale(vol);
        let under = [0, 1].map(|i| off[i] * s0[i] + self.centre2[i]);
        self.zoom2 = (self.zoom2 * factor).clamp(1.0, 24.0);
        let s1 = self.slice_scale(vol);
        self.centre2 = [0, 1].map(|i| under[i] - off[i] * s1[i]);
        self.clamp_slice_view();
        self.zoom2
    }

    /// Drag the magnified slice by a cursor movement in CSS px.
    pub fn pan_slice(&mut self, dx: f32, dy: f32) {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return };
        let [_, _, w, h] = self.r2;
        let s = self.slice_scale(vol);
        self.centre2[0] -= dx / w.max(1.0) * s[0];
        self.centre2[1] += dy / h.max(1.0) * s[1];
        self.clamp_slice_view();
    }

    pub fn reset_slice_view(&mut self) {
        self.zoom2 = 1.0;
        self.centre2 = self.vol.as_ref().map_or([0.5; 2], |v| self.pane_home(v, self.axis).1);
    }

    pub fn slice_zoom(&self) -> f32 {
        self.zoom2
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
        // the 3D pane of the 2x2 layout is half as tall: sit closer there (the page applies the
        // same factor when the layout is switched)
        self.cam.dist = r / half_fov.sin() * 0.95 * if self.quad() { QUAD_ZOOM } else { 1.0 };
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

    /// Point of the cut plane under the cursor in the 3D viewport, as voxel indices [x, y, z]
    /// (fractional within the plane), or empty when the cursor ray misses the volume there.
    pub fn pick_cut(&self, x: f32, y: f32) -> Vec<f32> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let a = self.axis;
        let [_, _, w, h] = self.r3;
        if w < 1.0 || h < 1.0 {
            return vec![];
        }
        let b = self.cam.basis();
        let t = self.cam.tan_half;
        let rd = normalize(add(
            b.fwd,
            add(scale(b.right, (2.0 * x / w - 1.0) * t * w / h), scale(b.up, (1.0 - 2.0 * y / h) * t)),
        ));
        let size = vol.size();
        let plane = (self.slice as f32 + 0.5) * vol.spacing[a] - 0.5 * size[a];
        let along = (plane - b.eye[a]) / rd[a];
        if !along.is_finite() || along <= 0.0 {
            return vec![];
        }
        let mut v = [0.0f32; 3];
        for i in 0..3 {
            v[i] = (b.eye[i] + along * rd[i] + 0.5 * size[i]) / vol.spacing[i] - 0.5;
            if i != a && !(-0.5..vol.dims[i] as f32 - 0.5).contains(&v[i]) {
                return vec![];
            }
        }
        v[a] = self.slice as f32;
        v.to_vec()
    }

    /// Voxel under the cursor in the slice viewport: [x, y, z, HU, label id], or empty if outside.
    pub fn probe(&self, x: f32, y: f32) -> Vec<f32> {
        let Some(vol) = self.vol.as_ref().filter(|_| self.ready) else { return vec![] };
        let [_, _, w, h] = self.r2;
        let s = self.slice_scale(vol);
        let u = 1.0 - ((x / w - 0.5) * s[0] + self.centre2[0]);
        let v = (0.5 - y / h) * s[1] + self.centre2[1];
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return vec![];
        }
        let (hx, vx) = plane(self.axis);
        let mut i = [0usize; 3];
        i[self.axis] = self.slice;
        i[hx] = (u * vol.dims[hx] as f32) as usize;
        i[vx] = (v * vol.dims[vx] as f32) as usize;
        let id = self.label_ids.get((i[2] * vol.dims[1] + i[1]) * vol.dims[0] + i[0]).copied().unwrap_or(0);
        vec![i[0] as f32, i[1] as f32, i[2] as f32, vol.at(i[0], i[1], i[2]) as f32, id as f32]
    }

    /// Camera orientation for the view cube: [yaw, pitch, right(3), up(3), fwd(3)] in patient RAS axes.
    pub fn view(&self) -> Vec<f32> {
        let b = self.cam.basis();
        let mut out = vec![self.cam.yaw, self.cam.pitch];
        for v in [b.right, b.up, b.fwd] {
            out.extend_from_slice(&v);
        }
        out
    }

    /// Orbit to an absolute direction (radians); pitch is clamped like `orbit`.
    pub fn set_view(&mut self, yaw: f32, pitch: f32) {
        self.cam.yaw = yaw;
        self.cam.pitch = pitch.clamp(-1.55, 1.55);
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
            slice_centre: self.centre2,
            labels_on: self.show_labels && self.r.has_labels(),
            box_back: &[],
            box_front: &[],
            cut: &[],
            label_out: &[],
            label_in: &[],
            measure: &[],
            aux: Vec::new(),
            bg: render::BG,
            basis: b,
        };
        let (mut back, mut front, mut cut) = (vec![], vec![], vec![]);
        let (lab_out, mut lab_in, mut meas): (Vec<f32>, _, _) = (vec![], vec![], vec![]);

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
            for a in 0..3 {
                let [_, _, w, h] = self.aux[a];
                if a == ax || w < 1.0 || h < 1.0 {
                    continue;
                }
                let (hx, vx) = plane(a);
                let mut pane = render::Pane {
                    rect: rect(self.aux[a]),
                    scale: self.pane_scale(vol, a, 1.0),
                    centre: self.pane_home(vol, a).1,
                    origin: [0.0; 3],
                    u: [0.0; 3],
                    v: [0.0; 3],
                };
                pane.origin[a] = (self.cur[a] as f32 + 0.5) / vol.dims[a] as f32;
                pane.origin[hx] = 1.0;
                pane.u[hx] = -1.0;
                pane.v[vx] = 1.0;
                frame.aux.push(pane);
            }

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

            if self.show_labels {
                for seg in self.labels.chunks_exact(6) {
                    let (p0, p1) = ([seg[0], seg[1], seg[2]], [seg[3], seg[4], seg[5]]);
                    let mid = scale(add(p0, p1), 0.5);
                    // like the label map, lines only show in the part of the volume that is drawn
                    if !self.in_slab(mid) {
                        continue;
                    }
                    lab_in.extend_from_slice(&self.world(vol, p0));
                    lab_in.extend_from_slice(&self.world(vol, p1));
                }
                for seg in self.measure.chunks_exact(6) {
                    let (p0, p1) = ([seg[0], seg[1], seg[2]], [seg[3], seg[4], seg[5]]);
                    if !self.in_slab(scale(add(p0, p1), 0.5)) {
                        continue;
                    }
                    meas.extend_from_slice(&self.world(vol, p0));
                    meas.extend_from_slice(&self.world(vol, p1));
                }
            }
            frame.vol = Some(vol);
        }

        frame.box_back = &back;
        frame.box_front = &front;
        frame.cut = &cut;
        frame.label_out = &lab_out;
        frame.label_in = &lab_in;
        frame.measure = &meas;
        self.r.draw(&frame);
    }
}

impl Viewer {
    /// Make `ids` the label map: un-skip the blocks that hold labels, upload and show it.
    /// Keep the network result now in the label map (M1 3 / 4 and the whole-brain ids),
    /// so `show_m1_kept` can bring it back.
    fn keep_network_result(&mut self) {
        let classes = self.m1_shown();
        if classes == 0 {
            return;
        }
        let mut runs: Vec<(u8, u32)> = Vec::new();
        for &v in &self.label_ids {
            let m = match v {
                3 | 4 | 11..=255 => v,
                9 | 10 => v - 6,
                _ => 0,
            };
            match runs.last_mut() {
                Some((last, n)) if *last == m => *n += 1,
                _ => runs.push((m, 1)),
            }
        }
        self.m1_kept.retain(|e| e.0 != classes);
        self.m1_kept.push((classes, runs, self.m1_cm3));
    }

    /// Replace the network result in the label map by `mask` (M1 3 / 4, whole-brain ids
    /// 11..=255), under the artery, groove and classical labels already there.
    fn put_network_mask(&mut self, mask: &[u8]) -> Result<(), JsValue> {
        let mut ids = if self.label_ids.len() == mask.len() {
            let mut prev = std::mem::take(&mut self.label_ids);
            // drop the previous network result; where both methods agreed (9 / 10) the
            // classical result (7 / 8) stays
            for v in &mut prev {
                match *v {
                    3 | 4 | 11..=255 => *v = 0,
                    9 | 10 => *v -= 2,
                    _ => {}
                }
            }
            prev
        } else {
            vec![0u8; mask.len()]
        };
        for (dst, &m) in ids.iter_mut().zip(mask) {
            if m >= 11 {
                if *dst == 0 {
                    *dst = m;
                }
            } else if m != 0 {
                match *dst {
                    0 => *dst = m,
                    7 | 8 => *dst += 2,
                    _ => {}
                }
            }
        }
        self.commit_labels(ids)
    }

    fn commit_labels(&mut self, ids: Vec<u8>) -> Result<(), JsValue> {
        let Some(vol) = self.vol.as_mut() else {
            return Ok(());
        };
        let [nx, ny, _] = vol.dims;
        let g = vol.grid_dims;
        let b = volume::BLOCK;
        for (i, &_id) in ids.iter().enumerate().filter(|(_, &id)| id != 0) {
            let v = [i % nx, i / nx % ny, i / (nx * ny)];
            let lo = [0, 1, 2].map(|a| v[a].saturating_sub(1) / b);
            let hi = [0, 1, 2].map(|a| ((v[a] + 1) / b).min(g[a] - 1));
            for gz in lo[2]..=hi[2] {
                for gy in lo[1]..=hi[1] {
                    for gx in lo[0]..=hi[0] {
                        vol.grid[(gz * g[1] + gy) * g[0] + gx] = 3071;
                    }
                }
            }
        }
        self.r.upload_grid(vol).map_err(js)?;
        self.r.upload_labels(vol.dims, &ids).map_err(js)?;
        self.label_ids = ids;
        self.show_labels = true;
        Ok(())
    }

    /// Voxel index (centres at integers) to world mm, origin at the volume centre.
    fn world(&self, vol: &Volume, p: V3) -> V3 {
        let size = vol.size();
        [0, 1, 2].map(|a| (p[a] + 0.5) * vol.spacing[a] - 0.5 * size[a])
    }

    /// Whether a voxel-space point lies in the half of the volume the 3D view shows.
    fn in_slab(&self, p: V3) -> bool {
        let c = p[self.axis];
        let k = self.slice as f32;
        if self.below { c <= k + 0.5 } else { c >= k - 0.5 }
    }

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
        self.pane_scale(vol, self.axis, self.zoom2)
    }

    /// 2x2 layout on: some plane has an extra pane.
    fn quad(&self) -> bool {
        self.aux.iter().any(|r| r[2] >= 1.0 && r[3] >= 1.0)
    }

    fn pane_rect(&self, axis: usize) -> [f32; 4] {
        if axis == self.axis { self.r2 } else { self.aux[axis] }
    }

    /// How a plane sits in its pane unzoomed: px per mm, and the image point (0-1, screen
    /// oriented) at the pane centre. The subject (not the air around it) is fitted to the
    /// pane and centred. In the 2x2 layout all three planes share one scale, the largest
    /// at which the subject fits every pane.
    fn pane_home(&self, vol: &Volume, axis: usize) -> (f32, [f32; 2]) {
        let size = vol.size();
        let (hx, vx) = plane(axis);
        let [_, _, w, h] = self.pane_rect(axis);
        let whole = ((w / size[hx]).min(h / size[vx]) * SLICE_FIT, [0.5; 2]);
        let [lo, hi] = vol.content;
        let ext = [0, 1, 2].map(|i| ((hi[i] - lo[i]) * vol.spacing[i]).max(1.0));
        let mut ppm = f32::MAX;
        for p in 0..3 {
            let [_, _, pw, ph] = self.pane_rect(p);
            if pw >= 1.0 && ph >= 1.0 {
                let (a, b) = plane(p);
                ppm = ppm.min((pw / ext[a]).min(ph / ext[b]));
            }
        }
        if ppm == f32::MAX {
            return whole;
        }
        let mid = |i: usize| 0.5 * (lo[i] + hi[i]) / vol.dims[i] as f32;
        (ppm * QUAD_FIT, [1.0 - mid(hx), mid(vx)])
    }

    /// Maps a pane's UV (centred) to image UV, preserving physical aspect.
    fn pane_scale(&self, vol: &Volume, axis: usize, zoom: f32) -> [f32; 2] {
        let size = vol.size();
        let (hx, vx) = plane(axis);
        let [_, _, w, h] = self.pane_rect(axis);
        let ppm = (self.pane_home(vol, axis).0 * zoom).max(1e-6);
        [w / (size[hx] * ppm), h / (size[vx] * ppm)]
    }

    /// Keep the magnified slice in view: the middle of the viewport never leaves
    /// the image, so it cannot be dragged out of sight. Looser than pinning the
    /// image edges, which would pull the point under the cursor away mid-zoom.
    fn clamp_slice_view(&mut self) {
        if self.zoom2 <= 1.0 {
            self.centre2 = self.vol.as_ref().map_or([0.5; 2], |v| self.pane_home(v, self.axis).1);
            return;
        }
        for c in &mut self.centre2 {
            *c = c.clamp(0.0, 1.0);
        }
    }

    /// Slice through the middle of the subject along the current axis.
    fn centre_of(&self, axis: usize) -> usize {
        self.vol.as_ref().map_or(0, |v| {
            let c = 0.5 * (v.content[0][axis] + v.content[1][axis]);
            (c as usize).min(v.dims[axis] - 1)
        })
    }
}
