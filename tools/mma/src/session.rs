//! Incremental non-blocking MMA segmentation session for WASM / browser execution.
//! Yields cleanly between row batches and pipeline stages so the browser stays responsive.

use crate::math::{mat4_inv_affine, Mat4, Vec3};
use crate::tree::{
    extract_hemisphere_tree, find_foramen_spinosum_auto, find_ic_center_world, round_dec,
    trace_proximal_mcf_trunk, verify_3d_connectivity, HemisphereChartSetup, HemisphereSample,
    ProximalMode, SegmentJson, Side, SideStats, VolumeGrid, N_GRID,
};
use std::collections::BTreeMap;

#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SideDoc {
    pub segments: Vec<SegmentJson>,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct MmaDoc {
    pub structure: &'static str,
    pub abbrev: &'static str,
    pub scan: String,
    pub space: &'static str,
    pub dims: [usize; 3],
    pub spacing_mm: [f64; 3],
    pub method: &'static str,
    pub disclaimer: &'static str,
    pub sides: BTreeMap<String, SideDoc>,
}

pub struct MmaResult {
    pub doc: MmaDoc,
    pub left_segments: Vec<SegmentJson>,
    pub right_segments: Vec<SegmentJson>,
    pub left_stats: SideStats,
    pub right_stats: SideStats,
}

enum Phase {
    FindCenter,
    SampleLeft {
        setup: HemisphereChartSetup,
        sample: HemisphereSample,
        row: usize,
        vals: Vec<f32>,
    },
    ExtractLeft {
        sample: HemisphereSample,
    },
    SampleRight {
        setup: HemisphereChartSetup,
        sample: HemisphereSample,
        row: usize,
        vals: Vec<f32>,
    },
    ExtractRight {
        sample: HemisphereSample,
    },
    Done,
}

pub struct MmaSession {
    scan_name: String,
    proximal_mode: ProximalMode,
    phase: Phase,
    center_mm: Vec3,
    ainv: Mat4,
    left_res: Option<(Vec<SegmentJson>, SideStats)>,
    right_res: Option<(Vec<SegmentJson>, SideStats)>,
    result: Option<MmaResult>,
}

impl MmaSession {
    pub fn new(scan_name: String, proximal_mode: ProximalMode) -> Self {
        Self {
            scan_name,
            proximal_mode,
            phase: Phase::FindCenter,
            center_mm: [0.0; 3],
            ainv: [[0.0; 4]; 4],
            left_res: None,
            right_res: None,
            result: None,
        }
    }

    pub fn take_result(&mut self) -> Option<MmaResult> {
        self.result.take()
    }

    /// Advance one small slice of work; returns progress in `[0.0, 1.0]`.
    /// When it returns `Ok(1.0)`, call `take_result()`.
    pub fn step<V: VolumeGrid>(&mut self, vol: &V, row_batch: usize) -> Result<f32, String> {
        let do_prox = self.proximal_mode == ProximalMode::Always
            || (self.proximal_mode == ProximalMode::Auto && vol.spacing()[2] <= 1.0);

        match &mut self.phase {
            Phase::FindCenter => {
                let (center_mm, _, _) = find_ic_center_world(vol)?;
                self.center_mm = center_mm;
                self.ainv = mat4_inv_affine(&vol.affine())?;
                let setup = HemisphereChartSetup::new(vol.affine(), center_mm, Side::Left)?;
                let sample = setup.alloc_sample();
                let vals = vec![f32::NAN; setup.rs.len()];
                self.phase = Phase::SampleLeft {
                    setup,
                    sample,
                    row: 0,
                    vals,
                };
                Ok(0.06)
            }
            Phase::SampleLeft {
                setup,
                sample,
                row,
                vals,
            } => {
                let n = setup.n_grid;
                let end = (*row + row_batch).min(n);
                for iy in *row..end {
                    let off = iy * n;
                    setup.sample_row_into(
                        vol,
                        iy,
                        &mut sample.ux[off..off + n],
                        &mut sample.uy[off..off + n],
                        &mut sample.uz[off..off + n],
                        &mut sample.valid[off..off + n],
                        &mut sample.r_in[off..off + n],
                        &mut sample.r_out[off..off + n],
                        &mut sample.bmax[off..off + n],
                        &mut sample.canal_score[off..off + n],
                        &mut sample.cta_flush[off..off + n],
                        vals,
                    );
                }
                *row = end;
                let frac = (*row as f32) / (N_GRID as f32);
                if *row >= n {
                    let old = std::mem::replace(&mut self.phase, Phase::Done);
                    if let Phase::SampleLeft { sample, .. } = old {
                        self.phase = Phase::ExtractLeft { sample };
                    }
                    Ok(0.42)
                } else {
                    Ok(0.06 + 0.36 * frac)
                }
            }
            Phase::ExtractLeft { .. } => {
                let old = std::mem::replace(&mut self.phase, Phase::Done);
                if let Phase::ExtractLeft { sample } = old {
                    let res = finish_side(vol, &self.ainv, self.center_mm, &sample, Side::Left, do_prox)?;
                    self.left_res = Some(res);
                }
                let setup = HemisphereChartSetup::new(vol.affine(), self.center_mm, Side::Right)?;
                let sample = setup.alloc_sample();
                let vals = vec![f32::NAN; setup.rs.len()];
                self.phase = Phase::SampleRight {
                    setup,
                    sample,
                    row: 0,
                    vals,
                };
                Ok(0.52)
            }
            Phase::SampleRight {
                setup,
                sample,
                row,
                vals,
            } => {
                let n = setup.n_grid;
                let end = (*row + row_batch).min(n);
                for iy in *row..end {
                    let off = iy * n;
                    setup.sample_row_into(
                        vol,
                        iy,
                        &mut sample.ux[off..off + n],
                        &mut sample.uy[off..off + n],
                        &mut sample.uz[off..off + n],
                        &mut sample.valid[off..off + n],
                        &mut sample.r_in[off..off + n],
                        &mut sample.r_out[off..off + n],
                        &mut sample.bmax[off..off + n],
                        &mut sample.canal_score[off..off + n],
                        &mut sample.cta_flush[off..off + n],
                        vals,
                    );
                }
                *row = end;
                let frac = (*row as f32) / (N_GRID as f32);
                if *row >= n {
                    let old = std::mem::replace(&mut self.phase, Phase::Done);
                    if let Phase::SampleRight { sample, .. } = old {
                        self.phase = Phase::ExtractRight { sample };
                    }
                    Ok(0.88)
                } else {
                    Ok(0.52 + 0.36 * frac)
                }
            }
            Phase::ExtractRight { .. } => {
                let old = std::mem::replace(&mut self.phase, Phase::Done);
                if let Phase::ExtractRight { sample } = old {
                    let res = finish_side(vol, &self.ainv, self.center_mm, &sample, Side::Right, do_prox)?;
                    self.right_res = Some(res);
                }
                let (segs_l, stats_l) = self.left_res.take().unwrap();
                let (segs_r, stats_r) = self.right_res.take().unwrap();
                let sp = vol.spacing();
                let mut sides = BTreeMap::new();
                sides.insert("left".to_string(), SideDoc { segments: segs_l.clone() });
                sides.insert("right".to_string(), SideDoc { segments: segs_r.clone() });
                let doc = MmaDoc {
                    structure: "middle meningeal artery",
                    abbrev: "MMA",
                    scan: self.scan_name.clone(),
                    space: "continuous voxel indices in canonical RAS+ order (x->R, y->A, z->S); voxel centres sit at integers",
                    dims: vol.dims(),
                    spacing_mm: [
                        round_dec(sp[0], 1e6),
                        round_dec(sp[1], 1e6),
                        round_dec(sp[2], 1e6),
                    ],
                    method: "Rooted Anisotropic Geodesic Arterial Tree (Rust/WASM): sub-voxel 450 HU endocranial surface on distortion-free hemispherical projections, multi-scale Hessian tubularity + bifurcation depth rescue, anisotropic suture-crossing tensor, automatic pterion root, 2-pass rooted Dijkstra with bridge-validated farthest-first tip backtracking, Strahler ordering, and endpoint-pinned 3D lifting (1 connected tree per hemisphere).",
                    disclaimer: "visualisation aid, not a clinical annotation",
                    sides,
                };
                self.result = Some(MmaResult {
                    doc,
                    left_segments: segs_l,
                    right_segments: segs_r,
                    left_stats: stats_l,
                    right_stats: stats_r,
                });
                Ok(1.0)
            }
            Phase::Done => Ok(1.0),
        }
    }
}

fn finish_side(
    vol: &dyn VolumeGrid,
    ainv: &Mat4,
    center_mm: Vec3,
    sample: &HemisphereSample,
    side: Side,
    do_prox: bool,
) -> Result<(Vec<SegmentJson>, SideStats), String> {
    let (vault_segs, _root_yx, root_world, _f) = extract_hemisphere_tree(sample, side)?;
    let mut segs_json: Vec<SegmentJson> = Vec::with_capacity(vault_segs.len() + 1);
    let mut mcf_trunk_mm = 0.0;
    if do_prox {
        let fs_world = find_foramen_spinosum_auto(vol, ainv, root_world, center_mm, side);
        let stem_seg = trace_proximal_mcf_trunk(vol, ainv, fs_world, root_world)?;
        mcf_trunk_mm = stem_seg.length_mm;
        segs_json.push(stem_seg);
    }
    let vault_mm: f64 = vault_segs.iter().map(|s| s.json.length_mm).sum();
    let max_ord = vault_segs.iter().map(|s| s.strahler_order).max().unwrap_or(1);
    for s in &vault_segs {
        segs_json.push(s.json.clone());
    }
    let n_comp = verify_3d_connectivity(&segs_json, 0.10);
    if n_comp != 1 {
        return Err(format!(
            "{} side: expected 1 connected 3D tree, got {n_comp}",
            side.as_str()
        ));
    }
    let total_mm = round_dec(segs_json.iter().map(|s| s.length_mm).sum(), 10.0);
    let stats = SideStats {
        components_3d: n_comp,
        edges: segs_json.len(),
        total_mm,
        vault_mm: round_dec(vault_mm, 10.0),
        mcf_trunk_mm,
        max_strahler: max_ord,
    };
    Ok((segs_json, stats))
}
