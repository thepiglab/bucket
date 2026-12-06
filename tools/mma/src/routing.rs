//! Ranked Top-K Distinct-Branch MMA-to-M1 Targets + Exact Endovascular Shortest-Path Route Planner.
//!
//! Pure safe Rust (zero `unsafe`, shared Native CLI + Browser WASM compatible):
//! 1. **Per-Branch Exact Closest Approach to M1**:
//!    Reuses the exact 3D BVH over `∂M1` (`distance::Bvh3d`) + interior-contact guarantee to find
//!    the exact closest continuous point to M1 on *every* distinct MMA branch segment.
//! 2. **Ranked Top-K Distinct-Branch Selection (`rank = 1..=K`)**:
//!    Filters by `max_dist_mm` and enforces spatial separation (`min_separation_mm`) across distinct
//!    branches so ranks `#1..#K` map genuinely distinct arterial access options (e.g., anterior
//!    frontal vs. posterior frontal vs. parietal branches) rather than clustered points on one twig.
//! 3. **Canonical Side-of-Head Heatmap Coordinates**:
//!    Projects every ranked MMA target and M1 witness point into canonical normalized intracranial
//!    coordinates (`ic_norm ∈ [0,1]^3`, lateral `(AP, SI)` projection, and spherical `(azimuth,
//!    elevation)` around the cranial center) so population heatmaps can be aggregated directly
//!    across arbitrary patient scans.
//! 4. **Exact Endovascular Shortest-Path Planner (Entry Root -> Target `#1..#K`)**:
//!    Builds the physical 3D arterial tree graph from the traced MMA polylines (automatically rooted
//!    at `foramen_spinosum` when a proximal MCF trunk is present, or `pterion` otherwise), snaps
//!    bifurcation junctions in mm, splits the target segment at the exact closest point, and runs
//!    exact Dijkstra shortest-path from entry root to each ranked target — reporting catheter length,
//!    pterion-to-target length, tortuosity, bifurcation count, sharpest turn angle, bottleneck lumen
//!    diameter along the route, and the resampled 3D catheter trajectory.

use crate::diameter::{
    calibrate_hemisphere_trunk, calibrate_scan_contrast, estimate_segment_point_diameter,
    estimate_segment_point_diameter_cached, ScanContrastCal, SegmentDiameterEstimate,
};
use crate::distance::{
    aabb_aabb_dist2, compute_side_distance_with_bvh, extract_bilateral_surfaces, make_lut, mask_at,
    point_to_segment_dist2, Bvh3d, MmaM1DistanceReport, SideDistanceResult, SideSurface,
    SurfacePoint,
};
use crate::math::{mat4_mul_pt, Mat4};
use crate::tree::{round_dec, SegmentJson, VolumeGrid};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Configuration for Top-K distinct-branch ranking and endovascular route planning.
#[derive(Clone, Copy, Debug)]
pub struct RoutingConfig {
    /// Maximum number of ranked distinct-branch targets per hemisphere (e.g., 5 or 10).
    pub top_k: usize,
    /// Ignore branches whose closest approach to M1 exceeds this threshold (mm).
    pub max_dist_mm: f64,
    /// Minimum 3D Euclidean separation (mm) between distinct ranked target points on a hemisphere.
    pub min_separation_mm: f64,
    /// Maximum bifurcation junction snap distance (mm) when building the arterial tree graph.
    pub junction_snap_mm: f64,
    /// Maximum bridge distance (mm) for connecting a slightly fragmented groove component.
    pub max_bridge_mm: f64,
    /// Resampling step (mm) for exported 3D catheter path polylines (`0.0` = raw vertices).
    pub path_resample_mm: f64,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            top_k: 5,
            max_dist_mm: 25.0,
            min_separation_mm: 4.0,
            junction_snap_mm: 2.5,
            max_bridge_mm: 8.0,
            path_resample_mm: 1.5,
        }
    }
}

/// Patient-invariant normalized cranial coordinates for cross-subject lateral-head heatmaps.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CanonicalHeadCoord {
    /// `[x_lr, y_pa, z_is]` normalized in `[0, 1]^3` inside the canonical intracranial box
    /// (`0..1` = Left->Right, Posterior->Anterior, Inferior->Superior).
    pub ic_norm: [f64; 3],
    /// Lateral-view Anterior-Posterior normalized coordinate (`0 = occiput, 1 = forehead`).
    pub lateral_ap_norm: f64,
    /// Lateral-view Inferior-Superior normalized coordinate (`0 = skull base, 1 = vertex`).
    pub lateral_si_norm: f64,
    /// Azimuth around cranial center in degrees (`0° = lateral`, `+90° = anterior`, `-90° = posterior`).
    pub azimuth_deg: f64,
    /// Elevation above intracranial horizontal midplane in degrees (`0° = equator`, `+90° = vertex`).
    pub elevation_deg: f64,
}

/// Shortest endovascular catheter path from the MMA entry root (foramen spinosum / pterion)
/// to a specific ranked MMA target point near M1.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EndovascularRoute {
    /// `"foramen_spinosum"` when proximal MCF trunk is traced, otherwise `"pterion"`.
    pub entry_kind: String,
    /// Physical world RAS+ coordinate (mm) of the arterial entry root.
    pub entry_world_mm: [f64; 3],
    /// Physical world RAS+ coordinate (mm) of the pterion vault root waypoint.
    pub pterion_world_mm: [f64; 3],
    /// Total geodesic arterial catheter length (mm) from entry root to target point.
    pub path_length_mm: f64,
    /// Geodesic arterial distance (mm) from the pterion waypoint to target point.
    pub pterion_to_target_mm: f64,
    /// Straight-line Euclidean chord distance (mm) from entry root to target point.
    pub straight_chord_mm: f64,
    /// Path tortuosity ratio (`path_length_mm / straight_chord_mm >= 1.0`).
    pub tortuosity_index: f64,
    /// Number of distinct arterial branch transitions (bifurcations) traversed.
    pub num_bifurcations: usize,
    /// Sharpest 3D bend angle along the catheter trajectory (degrees, 3 mm chord smoothed).
    pub max_turn_angle_deg: f64,
    /// Mean 3D bend angle along the catheter trajectory (degrees, 3 mm chord smoothed).
    pub mean_turn_angle_deg: f64,
    /// Ordered anatomical segment names traversed from entry root to target.
    pub branches_traversed: Vec<String>,
    /// Estimated minimum bottleneck arterial lumen diameter along the route (mm).
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub min_route_lumen_mm: Option<f64>,
    /// Total bridged gap distance (mm) if any fragmented component required jumping (`0.0` = fully connected).
    pub bridged_gap_mm: f64,
    /// Resampled 3D world (RAS+ mm) catheter trajectory from entry root to target.
    pub path_world_mm: Vec<[f64; 3]>,
}

/// One ranked distinct-branch closest MMA approach to M1, enriched with diameter,
/// canonical heatmap coordinates, and endovascular catheter route.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RankedBranchApproach {
    /// 1-based rank (`1` = closest overall branch, `2..=K` = distinct alternative branches).
    pub rank: usize,
    /// Exact minimum 3D Euclidean distance (mm) from this branch to M1.
    pub min_dist_mm: f64,
    /// True if this branch enters an M1 mask voxel cell.
    pub contact: bool,
    /// Continuous RAS+ voxel index of the closest point on this MMA branch.
    pub mma_voxel: [f64; 3],
    /// Integer RAS+ voxel index (as f64) of the closest M1 voxel.
    pub m1_voxel: [f64; 3],
    /// Physical world RAS+ coordinate (mm) of the closest point on this MMA branch.
    pub mma_world_mm: [f64; 3],
    /// Physical world RAS+ coordinate (mm) of the closest M1 point.
    pub m1_world_mm: [f64; 3],
    /// Anatomical branch segment name.
    pub segment_name: String,
    /// Arterial division (`frontal`, `parietal`, `proximal`, etc.).
    pub division: String,
    /// Strahler order of this branch.
    pub strahler_order: u32,
    /// Normalized canonical head coordinates of the MMA target point (for population heatmaps).
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub canonical_mma: Option<CanonicalHeadCoord>,
    /// Normalized canonical head coordinates of the M1 witness point (for cortical heatmaps).
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub canonical_m1: Option<CanonicalHeadCoord>,
    /// Physics-based sub-voxel lumen diameter & groove morphometry right at this ranked target.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub diameter: Option<SegmentDiameterEstimate>,
    /// Shortest endovascular catheter route from entry root (foramen spinosum / pterion) to this target.
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub route: Option<EndovascularRoute>,
}

/// Complete ranked branches & endovascular route map for one hemisphere.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SideRoutingReport {
    pub side: String,
    pub entry_kind: String,
    pub entry_world_mm: [f64; 3],
    pub pterion_world_mm: [f64; 3],
    pub total_branches_evaluated: usize,
    pub branches_within_threshold: usize,
    pub ranked: Vec<RankedBranchApproach>,
}

/// Bilateral ranked distinct-branch MMA-to-M1 targets & endovascular routing report.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BilateralRoutingReport {
    pub config_top_k: usize,
    pub config_max_dist_mm: f64,
    pub config_min_sep_mm: f64,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub canonical_box_lo_mm: Option<[f64; 3]>,
    #[cfg_attr(feature = "serde", serde(default, skip_serializing_if = "Option::is_none"))]
    pub canonical_box_hi_mm: Option<[f64; 3]>,
    pub left: Option<SideRoutingReport>,
    pub right: Option<SideRoutingReport>,
}

// ============================================================================
// Geometry & Canonical Coordinate Helpers
// ============================================================================

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[inline]
fn dist2_3(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Compute canonical normalized intracranial + spherical lateral-head coordinates for point `p_w`.
pub fn compute_canonical_coord(
    p_w: [f64; 3],
    box_lo: [f64; 3],
    box_hi: [f64; 3],
    is_left: bool,
) -> CanonicalHeadCoord {
    let span = [
        (box_hi[0] - box_lo[0]).max(1.0),
        (box_hi[1] - box_lo[1]).max(1.0),
        (box_hi[2] - box_lo[2]).max(1.0),
    ];
    let nx = ((p_w[0] - box_lo[0]) / span[0]).clamp(0.0, 1.0);
    let ny = ((p_w[1] - box_lo[1]) / span[1]).clamp(0.0, 1.0);
    let nz = ((p_w[2] - box_lo[2]) / span[2]).clamp(0.0, 1.0);

    let ctr = [
        0.5 * (box_lo[0] + box_hi[0]),
        0.5 * (box_lo[1] + box_hi[1]),
        0.5 * (box_lo[2] + box_hi[2]),
    ];
    // Outward lateral axis: -X for Left hemisphere (RAS+), +X for Right hemisphere
    let dx_lat = if is_left { ctr[0] - p_w[0] } else { p_w[0] - ctr[0] };
    let dy_ap = p_w[1] - ctr[1];
    let dz_si = p_w[2] - ctr[2];
    let horiz = (dx_lat * dx_lat + dy_ap * dy_ap).sqrt().max(1e-6);
    let az = dy_ap.atan2(dx_lat.max(1e-6)).to_degrees();
    let el = dz_si.atan2(horiz).to_degrees();

    CanonicalHeadCoord {
        ic_norm: [round_dec(nx, 10000.0), round_dec(ny, 10000.0), round_dec(nz, 10000.0)],
        lateral_ap_norm: round_dec(ny, 10000.0),
        lateral_si_norm: round_dec(nz, 10000.0),
        azimuth_deg: round_dec(az, 100.0),
        elevation_deg: round_dec(el, 100.0),
    }
}

// ============================================================================
// Exact Per-Branch Closest Approach to M1
// ============================================================================

struct BranchCandidate {
    seg_idx: usize,
    edge_local_idx: usize,
    edge_t: f64,
    min_dist_mm: f64,
    contact: bool,
    mma_voxel: [f64; 3],
    m1_voxel: [f64; 3],
    mma_world_mm: [f64; 3],
    m1_world_mm: [f64; 3],
}

#[allow(clippy::too_many_arguments)]
fn closest_approach_for_segment(
    seg: &SegmentJson,
    seg_idx: usize,
    bvh: &Bvh3d,
    root_min: [f64; 3],
    root_max: [f64; 3],
    vox_min: [usize; 3],
    vox_max: [usize; 3],
    mask: &[u8],
    dims: [usize; 3],
    fortran_order: bool,
    affine: &Mat4,
    side_lut: &[bool; 256],
    max_dist_mm: f64,
) -> Option<BranchCandidate> {
    if seg.points.len() < 2 {
        return None;
    }
    let [nx, ny, nz] = dims;
    let pts_w: Vec<[f64; 3]> = seg.points.iter().map(|&p| mat4_mul_pt(affine, p)).collect();

    // Sort edges of this single segment ascending by root AABB lower bound
    let mut edge_ord: Vec<(usize, f64, [f64; 3], [f64; 3])> = Vec::with_capacity(pts_w.len() - 1);
    let max_d2_cap = if max_dist_mm.is_finite() && max_dist_mm > 0.0 {
        max_dist_mm * max_dist_mm
    } else {
        f64::INFINITY
    };
    for i in 0..(pts_w.len() - 1) {
        let aw = pts_w[i];
        let bw = pts_w[i + 1];
        let mn = [aw[0].min(bw[0]), aw[1].min(bw[1]), aw[2].min(bw[2])];
        let mx = [aw[0].max(bw[0]), aw[1].max(bw[1]), aw[2].max(bw[2])];
        let lb2 = aabb_aabb_dist2(mn, mx, root_min, root_max);
        if lb2 <= max_d2_cap {
            edge_ord.push((i, lb2, mn, mx));
        }
    }
    if edge_ord.is_empty() {
        return None;
    }
    edge_ord.sort_by(|u, v| u.1.total_cmp(&v.1));

    let mut best_d2 = max_d2_cap;
    let mut found = false;
    let mut best_ei = 0usize;
    let mut best_t = 0.0f64;
    let mut best_m1 = SurfacePoint { world: [0.0; 3], voxel: [0; 3] };
    let mut contact = false;

    for &(ei, lb2, mn, mx) in &edge_ord {
        if lb2 >= best_d2 && found {
            break;
        }
        let aw = pts_w[ei];
        let bw = pts_w[ei + 1];
        if let Some((d2, t, pt)) = bvh.query_segment(aw, bw, mn, mx, best_d2) {
            best_d2 = d2;
            best_ei = ei;
            best_t = t;
            best_m1 = pt;
            found = true;
        }

        // Exact interior-voxel check if edge overlaps M1 bounding box
        let av = seg.points[ei];
        let bv = seg.points[ei + 1];
        let ev_min = [av[0].min(bv[0]), av[1].min(bv[1]), av[2].min(bv[2])];
        let ev_max = [av[0].max(bv[0]), av[1].max(bv[1]), av[2].max(bv[2])];
        let overlaps = ev_max[0] + 1.5 >= vox_min[0] as f64
            && ev_min[0] - 1.5 <= vox_max[0] as f64
            && ev_max[1] + 1.5 >= vox_min[1] as f64
            && ev_min[1] - 1.5 <= vox_max[1] as f64
            && ev_max[2] + 1.5 >= vox_min[2] as f64
            && ev_min[2] - 1.5 <= vox_max[2] as f64;
        if overlaps {
            let vdx = bv[0] - av[0];
            let vdy = bv[1] - av[1];
            let vdz = bv[2] - av[2];
            let n_steps = ((vdx * vdx + vdy * vdy + vdz * vdz).sqrt() * 2.0).ceil().max(1.0) as usize;
            for s in 0..=n_steps {
                let frac = s as f64 / n_steps as f64;
                let ix = (av[0] + frac * vdx).round() as isize;
                let iy = (av[1] + frac * vdy).round() as isize;
                let iz = (av[2] + frac * vdz).round() as isize;
                if ix >= 0 && ix < nx as isize && iy >= 0 && iy < ny as isize && iz >= 0 && iz < nz as isize {
                    let id = mask_at(mask, dims, fortran_order, ix as usize, iy as usize, iz as usize) as usize;
                    if side_lut[id] {
                        contact = true;
                        for ox in -1isize..=1 {
                            let xx = ix + ox;
                            if xx < 0 || xx >= nx as isize { continue; }
                            for oy in -1isize..=1 {
                                let yy = iy + oy;
                                if yy < 0 || yy >= ny as isize { continue; }
                                for oz in -1isize..=1 {
                                    let zz = iz + oz;
                                    if zz < 0 || zz >= nz as isize { continue; }
                                    let nid = mask_at(mask, dims, fortran_order, xx as usize, yy as usize, zz as usize) as usize;
                                    if side_lut[nid] {
                                        let wpt = mat4_mul_pt(affine, [xx as f64, yy as f64, zz as f64]);
                                        let (d2, t) = point_to_segment_dist2(wpt, aw, bw);
                                        if d2 < best_d2 || !found {
                                            best_d2 = d2;
                                            best_ei = ei;
                                            best_t = t;
                                            best_m1 = SurfacePoint {
                                                world: wpt,
                                                voxel: [xx as u32, yy as u32, zz as u32],
                                            };
                                            found = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if !found || !best_d2.is_finite() {
        return None;
    }
    let min_dist_mm = best_d2.sqrt();
    if min_dist_mm > max_dist_mm {
        return None;
    }
    let av = seg.points[best_ei];
    let bv = seg.points[best_ei + 1];
    let aw = pts_w[best_ei];
    let bw = pts_w[best_ei + 1];
    Some(BranchCandidate {
        seg_idx,
        edge_local_idx: best_ei,
        edge_t: best_t,
        min_dist_mm,
        contact,
        mma_voxel: [
            av[0] + best_t * (bv[0] - av[0]),
            av[1] + best_t * (bv[1] - av[1]),
            av[2] + best_t * (bv[2] - av[2]),
        ],
        m1_voxel: [best_m1.voxel[0] as f64, best_m1.voxel[1] as f64, best_m1.voxel[2] as f64],
        mma_world_mm: [
            aw[0] + best_t * (bw[0] - aw[0]),
            aw[1] + best_t * (bw[1] - aw[1]),
            aw[2] + best_t * (bw[2] - aw[2]),
        ],
        m1_world_mm: best_m1.world,
    })
}

// ============================================================================
// Physical 3D MMA Arterial Tree Graph & Exact Dijkstra Endovascular Router
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeKind {
    IntraSegment,
    JunctionSnap,
    Bridge,
}

#[derive(Clone)]
struct GraphEdge {
    to: usize,
    weight_mm: f64,
    seg_idx: usize,
    kind: EdgeKind,
}

struct MmaTreeGraph {
    nodes_w: Vec<[f64; 3]>,
    adj: Vec<Vec<GraphEdge>>,
    /// Per-segment node index sequence corresponding to `seg.points[0..len]`.
    seg_nodes: Vec<Vec<usize>>,
    entry_node: usize,
    pterion_node: usize,
    entry_kind: String,
    entry_world_mm: [f64; 3],
    pterion_world_mm: [f64; 3],
}

#[derive(Copy, Clone, PartialEq)]
struct DijState {
    cost: f64,
    node: usize,
}
impl Eq for DijState {}
impl Ord for DijState {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| self.node.cmp(&other.node))
    }
}
impl PartialOrd for DijState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl MmaTreeGraph {
    fn build(segments: &[SegmentJson], affine: &Mat4, cfg: RoutingConfig) -> Option<Self> {
        if segments.is_empty() {
            return None;
        }
        let mut nodes_w: Vec<[f64; 3]> = Vec::new();
        let mut adj: Vec<Vec<GraphEdge>> = Vec::new();
        let mut seg_nodes: Vec<Vec<usize>> = Vec::with_capacity(segments.len());

        // 1. Add all polyline vertices & intra-segment edges
        for (si, seg) in segments.iter().enumerate() {
            let mut sn = Vec::with_capacity(seg.points.len());
            for &pv in &seg.points {
                let pw = mat4_mul_pt(affine, pv);
                let ni = nodes_w.len();
                nodes_w.push(pw);
                adj.push(Vec::new());
                sn.push(ni);
            }
            for k in 0..sn.len().saturating_sub(1) {
                let u = sn[k];
                let v = sn[k + 1];
                let w = dist3(nodes_w[u], nodes_w[v]);
                adj[u].push(GraphEdge { to: v, weight_mm: w, seg_idx: si, kind: EdgeKind::IntraSegment });
                adj[v].push(GraphEdge { to: u, weight_mm: w, seg_idx: si, kind: EdgeKind::IntraSegment });
            }
            seg_nodes.push(sn);
        }
        if nodes_w.is_empty() {
            return None;
        }

        // 2. Connect segment endpoints to nearest junction vertex on any OTHER segment within `junction_snap_mm`
        let snap2 = cfg.junction_snap_mm * cfg.junction_snap_mm;
        for (si, sn) in seg_nodes.iter().enumerate() {
            if sn.is_empty() {
                continue;
            }
            let ends = if sn.len() == 1 { vec![sn[0]] } else { vec![sn[0], *sn.last().unwrap()] };
            for u in ends {
                let pu = nodes_w[u];
                let mut best_v = None;
                let mut best_d2 = snap2;
                for (sj, sn2) in seg_nodes.iter().enumerate() {
                    if sj == si {
                        continue;
                    }
                    for &v in sn2 {
                        let d2 = dist2_3(pu, nodes_w[v]);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            best_v = Some((v, sj));
                        }
                    }
                }
                if let Some((v, sj)) = best_v {
                    let w = best_d2.sqrt();
                    adj[u].push(GraphEdge { to: v, weight_mm: w, seg_idx: sj, kind: EdgeKind::JunctionSnap });
                    adj[v].push(GraphEdge { to: u, weight_mm: w, seg_idx: si, kind: EdgeKind::JunctionSnap });
                }
            }
        }

        // 3. Identify arterial entry root (Foramen Spinosum -> Pterion if proximal trunk exists, else Pterion root)
        let prox_idx = segments
            .iter()
            .position(|s| s.division == "proximal" && s.points.len() >= 2);
        let (entry_node, pterion_node, entry_kind) = if let Some(pi) = prox_idx {
            let p_nodes = &seg_nodes[pi];
            // Proximal trunk runs from foramen spinosum (lower Z) -> pterion (higher Z)
            let n0 = p_nodes[0];
            let n1 = *p_nodes.last().unwrap();
            if nodes_w[n0][2] <= nodes_w[n1][2] {
                (n0, n1, "foramen_spinosum".to_string())
            } else {
                (n1, n0, "foramen_spinosum".to_string())
            }
        } else {
            // Thick-slice vault tree: pick lowest-Z endpoint of the trunk with largest downstream length
            let mut best_root = 0usize;
            let mut best_score = f64::NEG_INFINITY;
            for (si, seg) in segments.iter().enumerate() {
                if seg_nodes[si].is_empty() {
                    continue;
                }
                let n0 = seg_nodes[si][0];
                let n1 = *seg_nodes[si].last().unwrap();
                let low_n = if nodes_w[n0][2] <= nodes_w[n1][2] { n0 } else { n1 };
                let ds = seg.downstream_mm.unwrap_or(seg.length_mm);
                let sc = ds + (seg.strahler_order as f64) * 50.0 - nodes_w[low_n][2] * 0.25;
                if sc > best_score {
                    best_score = sc;
                    best_root = low_n;
                }
            }
            (best_root, best_root, "pterion".to_string())
        };

        // 4. Bridge any slightly disconnected sub-components up to `max_bridge_mm` via Prim-like linking
        let max_b2 = cfg.max_bridge_mm * cfg.max_bridge_mm;
        let n_tot = nodes_w.len();
        let mut vis = vec![false; n_tot];
        let mut stack = Vec::with_capacity(n_tot);
        loop {
            vis.fill(false);
            stack.clear();
            stack.push(entry_node);
            vis[entry_node] = true;
            let mut vis_count = 1usize;
            while let Some(u) = stack.pop() {
                for e in &adj[u] {
                    if !vis[e.to] {
                        vis[e.to] = true;
                        vis_count += 1;
                        stack.push(e.to);
                    }
                }
            }
            if vis_count == n_tot {
                break;
            }
            let mut best_pair: Option<(usize, usize, f64)> = None;
            let mut best_d2 = max_b2;
            for (si, sn) in seg_nodes.iter().enumerate() {
                if sn.is_empty() || vis[sn[0]] {
                    continue;
                }
                let ends = [sn[0], *sn.last().unwrap()];
                for &u in &ends {
                    for v in 0..n_tot {
                        if !vis[v] {
                            continue;
                        }
                        let d2 = dist2_3(nodes_w[u], nodes_w[v]);
                        if d2 <= best_d2 {
                            best_d2 = d2;
                            best_pair = Some((u, v, si as f64));
                        }
                    }
                }
            }
            if let Some((u, v, si_f)) = best_pair {
                let w = best_d2.sqrt();
                let si = si_f as usize;
                adj[u].push(GraphEdge { to: v, weight_mm: w, seg_idx: si, kind: EdgeKind::Bridge });
                adj[v].push(GraphEdge { to: u, weight_mm: w, seg_idx: si, kind: EdgeKind::Bridge });
            } else {
                break;
            }
        }

        let entry_world_mm = nodes_w[entry_node];
        let pterion_world_mm = nodes_w[pterion_node];
        Some(Self {
            nodes_w,
            adj,
            seg_nodes,
            entry_node,
            pterion_node,
            entry_kind,
            entry_world_mm,
            pterion_world_mm,
        })
    }

    fn run_dijkstra(&self, start: usize) -> (Vec<f64>, Vec<Option<(usize, usize, EdgeKind)>>) {
        let n = self.nodes_w.len();
        let mut dist = vec![f64::INFINITY; n];
        let mut prev: Vec<Option<(usize, usize, EdgeKind)>> = vec![None; n];
        let mut heap = BinaryHeap::new();
        dist[start] = 0.0;
        heap.push(DijState { cost: 0.0, node: start });
        while let Some(DijState { cost, node: u }) = heap.pop() {
            if cost > dist[u] {
                continue;
            }
            for e in &self.adj[u] {
                let nc = cost + e.weight_mm;
                if nc < dist[e.to] {
                    dist[e.to] = nc;
                    prev[e.to] = Some((u, e.seg_idx, e.kind));
                    heap.push(DijState { cost: nc, node: e.to });
                }
            }
        }
        (dist, prev)
    }

    /// Reconstruct exact shortest catheter path from `entry_node` to continuous target point
    /// lying at `(seg_idx, edge_local_idx, edge_t)`.
    fn plan_route(
        &self,
        segments: &[SegmentJson],
        dist_entry: &[f64],
        prev_entry: &[Option<(usize, usize, EdgeKind)>],
        dist_pterion: &[f64],
        cand: &BranchCandidate,
        target_diam: Option<&SegmentDiameterEstimate>,
        resample_mm: f64,
    ) -> Option<EndovascularRoute> {
        let sn = self.seg_nodes.get(cand.seg_idx)?;
        if cand.edge_local_idx + 1 >= sn.len() {
            return None;
        }
        let u = sn[cand.edge_local_idx];
        let v = sn[cand.edge_local_idx + 1];
        let du_end = dist3(self.nodes_w[u], cand.mma_world_mm);
        let dv_end = dist3(self.nodes_w[v], cand.mma_world_mm);
        let cost_u = dist_entry[u] + du_end;
        let cost_v = dist_entry[v] + dv_end;
        let (end_node, end_rem, total_len) = if cost_u <= cost_v {
            (u, du_end, cost_u)
        } else {
            (v, dv_end, cost_v)
        };
        if !total_len.is_finite() {
            return None;
        }

        let pterion_to_target = (dist_pterion[u] + du_end).min(dist_pterion[v] + dv_end);
        let pterion_to_target = if pterion_to_target.is_finite() {
            pterion_to_target
        } else {
            total_len
        };

        // Reconstruct node sequence from entry_node -> end_node
        let mut rev_nodes = vec![end_node];
        let mut rev_segs: Vec<usize> = Vec::new();
        let mut bridged_gap_mm = 0.0f64;
        let mut cur = end_node;
        while let Some((p, si, kind)) = prev_entry[cur] {
            if kind == EdgeKind::Bridge {
                bridged_gap_mm += dist3(self.nodes_w[p], self.nodes_w[cur]);
            }
            if kind == EdgeKind::IntraSegment {
                rev_segs.push(si);
            }
            rev_nodes.push(p);
            cur = p;
        }
        rev_nodes.reverse();
        rev_segs.reverse();
        rev_segs.push(cand.seg_idx);

        // Ordered distinct branch transitions (bifurcations)
        let mut branches_traversed: Vec<String> = Vec::new();
        for &si in &rev_segs {
            if let Some(s) = segments.get(si) {
                if branches_traversed.last().map(|x| x.as_str()) != Some(s.name.as_str()) {
                    branches_traversed.push(s.name.clone());
                }
            }
        }
        let num_bifurcations = branches_traversed.len().saturating_sub(1);

        // Build raw continuous 3D path from entry_node -> exact target point
        let mut raw_pts: Vec<[f64; 3]> = rev_nodes.iter().map(|&ni| self.nodes_w[ni]).collect();
        if end_rem > 1e-4 {
            raw_pts.push(cand.mma_world_mm);
        }
        let path_world_mm = resample_polyline(&raw_pts, resample_mm);

        // Smooth 3D bend-angle metrics (3.0 mm chord window suppresses voxel staircasing)
        let (max_turn_deg, mean_turn_deg) = compute_turn_angles(&raw_pts, 3.0);

        let straight_chord = dist3(self.entry_world_mm, cand.mma_world_mm).max(1e-3);
        let tortuosity = (total_len / straight_chord).max(1.0);

        // Estimate bottleneck lumen along route: minimum of target lumen and distal Murray estimates
        // along all traversed non-proximal segments
        let mut min_lumen = target_diam.map(|d| d.estimated_lumen_mm);
        if let Some(td) = target_diam {
            if let Some(d_trunk) = td.trunk_diameter_mm {
                let root_ds = segments
                    .iter()
                    .map(|s| s.downstream_mm.unwrap_or(s.length_mm))
                    .fold(0.0f64, f64::max)
                    .max(10.0);
                for &si in &rev_segs {
                    if let Some(s) = segments.get(si) {
                        if s.division == "proximal" {
                            continue;
                        }
                        let s_ds = s.downstream_mm.unwrap_or(s.length_mm).max(5.0);
                        let md = (d_trunk * (s_ds / root_ds).clamp(0.005, 1.0).powf(1.0 / 2.7))
                            .clamp(0.30, d_trunk);
                        min_lumen = Some(min_lumen.map_or(md, |c| c.min(md)));
                    }
                }
            }
        }

        Some(EndovascularRoute {
            entry_kind: self.entry_kind.clone(),
            entry_world_mm: [
                round_dec(self.entry_world_mm[0], 1000.0),
                round_dec(self.entry_world_mm[1], 1000.0),
                round_dec(self.entry_world_mm[2], 1000.0),
            ],
            pterion_world_mm: [
                round_dec(self.pterion_world_mm[0], 1000.0),
                round_dec(self.pterion_world_mm[1], 1000.0),
                round_dec(self.pterion_world_mm[2], 1000.0),
            ],
            path_length_mm: round_dec(total_len, 100.0),
            pterion_to_target_mm: round_dec(pterion_to_target, 100.0),
            straight_chord_mm: round_dec(straight_chord, 100.0),
            tortuosity_index: round_dec(tortuosity, 1000.0),
            num_bifurcations,
            max_turn_angle_deg: round_dec(max_turn_deg, 10.0),
            mean_turn_angle_deg: round_dec(mean_turn_deg, 10.0),
            branches_traversed,
            min_route_lumen_mm: min_lumen.map(|v| round_dec(v, 100.0)),
            bridged_gap_mm: round_dec(bridged_gap_mm, 100.0),
            path_world_mm,
        })
    }
}

fn resample_polyline(pts: &[[f64; 3]], step_mm: f64) -> Vec<[f64; 3]> {
    if pts.len() <= 2 || step_mm <= 0.0 {
        return pts
            .iter()
            .map(|p| [round_dec(p[0], 100.0), round_dec(p[1], 100.0), round_dec(p[2], 100.0)])
            .collect();
    }
    let mut cum = vec![0.0f64; pts.len()];
    for i in 1..pts.len() {
        cum[i] = cum[i - 1] + dist3(pts[i - 1], pts[i]);
    }
    let total = *cum.last().unwrap_or(&0.0);
    if total < step_mm {
        return vec![
            [round_dec(pts[0][0], 100.0), round_dec(pts[0][1], 100.0), round_dec(pts[0][2], 100.0)],
            [
                round_dec(pts[pts.len() - 1][0], 100.0),
                round_dec(pts[pts.len() - 1][1], 100.0),
                round_dec(pts[pts.len() - 1][2], 100.0),
            ],
        ];
    }
    let n_seg = (total / step_mm).ceil().max(1.0) as usize;
    let mut out = Vec::with_capacity(n_seg + 1);
    for k in 0..=n_seg {
        let s = (k as f64 / n_seg as f64) * total;
        let idx = cum.partition_point(|&v| v < s).saturating_sub(1).min(pts.len() - 2);
        let len = (cum[idx + 1] - cum[idx]).max(1e-9);
        let f = ((s - cum[idx]) / len).clamp(0.0, 1.0);
        out.push([
            round_dec(pts[idx][0] + f * (pts[idx + 1][0] - pts[idx][0]), 100.0),
            round_dec(pts[idx][1] + f * (pts[idx + 1][1] - pts[idx][1]), 100.0),
            round_dec(pts[idx][2] + f * (pts[idx + 1][2] - pts[idx][2]), 100.0),
        ]);
    }
    out
}

fn compute_turn_angles(pts: &[[f64; 3]], chord_mm: f64) -> (f64, f64) {
    let sm = resample_polyline(pts, chord_mm.max(1.0));
    if sm.len() < 3 {
        return (0.0, 0.0);
    }
    let mut max_a = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut cnt = 0usize;
    for i in 1..(sm.len() - 1) {
        let u = [sm[i][0] - sm[i - 1][0], sm[i][1] - sm[i - 1][1], sm[i][2] - sm[i - 1][2]];
        let v = [sm[i + 1][0] - sm[i][0], sm[i + 1][1] - sm[i][1], sm[i + 1][2] - sm[i][2]];
        let nu = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        let nv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if nu > 1e-6 && nv > 1e-6 {
            let cos_t = ((u[0] * v[0] + u[1] * v[1] + u[2] * v[2]) / (nu * nv)).clamp(-1.0, 1.0);
            let deg = cos_t.acos().to_degrees();
            if deg > max_a {
                max_a = deg;
            }
            sum_a += deg;
            cnt += 1;
        }
    }
    (max_a, if cnt > 0 { sum_a / cnt as f64 } else { 0.0 })
}

// ============================================================================
// High-Level Public Entry Point
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn compute_side_routing_with_bvh<V: VolumeGrid + Sync>(
    side_name: &str,
    is_left: bool,
    segments: &[SegmentJson],
    bvh: &Bvh3d,
    vox_min: [usize; 3],
    vox_max: [usize; 3],
    mask: &[u8],
    dims: [usize; 3],
    fortran_order: bool,
    affine: &Mat4,
    side_lut: &[bool; 256],
    vol_and_cal: Option<(&V, &ScanContrastCal)>,
    canon_box: Option<([f64; 3], [f64; 3])>,
    cfg: RoutingConfig,
) -> Option<SideRoutingReport> {
    if segments.is_empty() || cfg.top_k == 0 {
        return None;
    }
    let (root_min, root_max) = bvh.root_aabb()?;

    // 1. Exact closest approach for EVERY distinct segment
    let mut cands: Vec<BranchCandidate> = Vec::new();
    for (si, seg) in segments.iter().enumerate() {
        if let Some(c) = closest_approach_for_segment(
            seg,
            si,
            bvh,
            root_min,
            root_max,
            vox_min,
            vox_max,
            mask,
            dims,
            fortran_order,
            affine,
            side_lut,
            cfg.max_dist_mm,
        ) {
            cands.push(c);
        }
    }
    cands.sort_by(|a, b| a.min_dist_mm.total_cmp(&b.min_dist_mm));

    // 1b. Non-divergent junction pruning & proximal skull-base filtering:
    //     Exclude a segment whose closest point to M1 is pinned at its start/end vertex
    //     at a bifurcation junction shared with another branch that moves strictly closer to M1
    //     (e.g., an occipital branch diverging away from M1 at the pterion, or the skull-base
    //     proximal trunk terminating at pterion).
    let has_vault_cand = cands.iter().any(|c| segments[c.seg_idx].division != "proximal");
    let snap2 = cfg.junction_snap_mm * cfg.junction_snap_mm;
    let seg_endpoints_w: Vec<([f64; 3], [f64; 3])> = segments
        .iter()
        .map(|s| {
            if s.points.is_empty() {
                ([0.0; 3], [0.0; 3])
            } else {
                (
                    mat4_mul_pt(affine, s.points[0]),
                    mat4_mul_pt(affine, *s.points.last().unwrap()),
                )
            }
        })
        .collect();

    let mut filtered: Vec<BranchCandidate> = Vec::with_capacity(cands.len());
    for (ci, c) in cands.iter().enumerate() {
        let seg = &segments[c.seg_idx];
        if has_vault_cand && seg.division == "proximal" {
            continue;
        }
        let n_edges = seg.points.len().saturating_sub(1);
        let at_start = c.edge_local_idx == 0 && c.edge_t <= 1e-4;
        let at_end = n_edges > 0 && c.edge_local_idx + 1 == n_edges && c.edge_t >= 1.0 - 1e-4;
        if at_start || at_end {
            // Since `cands` is sorted ascending by `min_dist_mm`, only earlier items can be strictly closer
            let dominated_at_junction = cands[..ci].iter().any(|other| {
                if other.min_dist_mm + 1e-3 >= c.min_dist_mm {
                    return false;
                }
                let (o0, o1) = seg_endpoints_w[other.seg_idx];
                dist2_3(c.mma_world_mm, o0) <= snap2 || dist2_3(c.mma_world_mm, o1) <= snap2
            });
            if dominated_at_junction {
                continue;
            }
        }
        filtered.push(BranchCandidate {
            seg_idx: c.seg_idx,
            edge_local_idx: c.edge_local_idx,
            edge_t: c.edge_t,
            min_dist_mm: c.min_dist_mm,
            contact: c.contact,
            mma_voxel: c.mma_voxel,
            m1_voxel: c.m1_voxel,
            mma_world_mm: c.mma_world_mm,
            m1_world_mm: c.m1_world_mm,
        });
    }
    let branches_within_threshold = filtered.len();

    // 2. Select Top-K spatially distinct branches (min_separation_mm between target points)
    let mut selected: Vec<BranchCandidate> = Vec::with_capacity(cfg.top_k);
    let min_sep2 = cfg.min_separation_mm * cfg.min_separation_mm;
    for c in filtered {
        if selected.len() >= cfg.top_k {
            break;
        }
        let too_close = selected
            .iter()
            .any(|s| dist2_3(s.mma_world_mm, c.mma_world_mm) < min_sep2);
        if !too_close {
            selected.push(c);
        }
    }

    // 3. Build arterial tree graph once and run Dijkstra from entry root AND pterion waypoint
    let graph = MmaTreeGraph::build(segments, affine, cfg)?;
    let (dist_entry, prev_entry) = graph.run_dijkstra(graph.entry_node);
    let (dist_pterion, _) = if graph.pterion_node != graph.entry_node {
        graph.run_dijkstra(graph.pterion_node)
    } else {
        (dist_entry.clone(), Vec::new())
    };

    // 4. Assemble ranked branches with cached-trunk diameter v2 (parallel across Top-K!) + canonical coords + catheter route
    let trunk_cal = vol_and_cal.map(|(vol, cal)| calibrate_hemisphere_trunk(vol, cal, segments));

    let eval_target = |(ri, cand): (usize, &BranchCandidate)| -> RankedBranchApproach {
        let seg = &segments[cand.seg_idx];
        let diameter = vol_and_cal.and_then(|(vol, cal)| {
            let tc = trunk_cal.as_ref()?;
            estimate_segment_point_diameter_cached(
                vol,
                cal,
                tc,
                segments,
                &seg.name,
                cand.mma_world_mm,
                cand.m1_world_mm,
            )
        });
        let route = graph.plan_route(
            segments,
            &dist_entry,
            &prev_entry,
            &dist_pterion,
            cand,
            diameter.as_ref(),
            cfg.path_resample_mm,
        );
        let canonical_mma = canon_box
            .map(|(lo, hi)| compute_canonical_coord(cand.mma_world_mm, lo, hi, is_left));
        let canonical_m1 = canon_box
            .map(|(lo, hi)| compute_canonical_coord(cand.m1_world_mm, lo, hi, is_left));

        RankedBranchApproach {
            rank: ri + 1,
            min_dist_mm: round_dec(cand.min_dist_mm, 1000.0),
            contact: cand.contact,
            mma_voxel: [
                round_dec(cand.mma_voxel[0], 1000.0),
                round_dec(cand.mma_voxel[1], 1000.0),
                round_dec(cand.mma_voxel[2], 1000.0),
            ],
            m1_voxel: cand.m1_voxel,
            mma_world_mm: [
                round_dec(cand.mma_world_mm[0], 1000.0),
                round_dec(cand.mma_world_mm[1], 1000.0),
                round_dec(cand.mma_world_mm[2], 1000.0),
            ],
            m1_world_mm: [
                round_dec(cand.m1_world_mm[0], 1000.0),
                round_dec(cand.m1_world_mm[1], 1000.0),
                round_dec(cand.m1_world_mm[2], 1000.0),
            ],
            segment_name: seg.name.clone(),
            division: seg.division.clone(),
            strahler_order: seg.strahler_order,
            canonical_mma,
            canonical_m1,
            diameter,
            route,
        }
    };

    #[cfg(feature = "parallel")]
    let ranked: Vec<RankedBranchApproach> = {
        use rayon::prelude::*;
        selected
            .par_iter()
            .enumerate()
            .map(eval_target)
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let ranked: Vec<RankedBranchApproach> = selected.iter().enumerate().map(eval_target).collect();

    Some(SideRoutingReport {
        side: side_name.to_string(),
        entry_kind: graph.entry_kind,
        entry_world_mm: [
            round_dec(graph.entry_world_mm[0], 1000.0),
            round_dec(graph.entry_world_mm[1], 1000.0),
            round_dec(graph.entry_world_mm[2], 1000.0),
        ],
        pterion_world_mm: [
            round_dec(graph.pterion_world_mm[0], 1000.0),
            round_dec(graph.pterion_world_mm[1], 1000.0),
            round_dec(graph.pterion_world_mm[2], 1000.0),
        ],
        total_branches_evaluated: segments.len(),
        branches_within_threshold,
        ranked,
    })
}

/// Compute bilateral Top-K distinct-branch MMA-to-M1 closest targets, canonical side-of-head
/// heatmap coordinates, sub-voxel diameters at every ranked target, and exact Dijkstra shortest
/// endovascular catheter paths from the foramen spinosum / pterion entry root.
#[allow(clippy::too_many_arguments)]
pub fn compute_mma_m1_routing<V: VolumeGrid + Sync>(
    vol: Option<&V>,
    left_segments: &[SegmentJson],
    right_segments: &[SegmentJson],
    mask: &[u8],
    dims: [usize; 3],
    fortran_order: bool,
    affine: &Mat4,
    left_m1_ids: &[u8],
    right_m1_ids: &[u8],
    canonical_box: Option<([f64; 3], [f64; 3])>,
    cfg: RoutingConfig,
) -> BilateralRoutingReport {
    let left_lut = make_lut(left_m1_ids);
    let right_lut = make_lut(right_m1_ids);
    let (surf_l, surf_r) =
        extract_bilateral_surfaces(mask, dims, fortran_order, affine, &left_lut, &right_lut);

    // Derive canonical bounding box from intracranial box if supplied, else fallback to MMA+M1 union AABB
    let canon_box = canonical_box.or_else(|| {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in surf_l.pts.iter().chain(surf_r.pts.iter()) {
            for a in 0..3 {
                lo[a] = lo[a].min(p.world[a]);
                hi[a] = hi[a].max(p.world[a]);
            }
        }
        for s in left_segments.iter().chain(right_segments.iter()) {
            for &pv in &s.points {
                let pw = mat4_mul_pt(affine, pv);
                for a in 0..3 {
                    lo[a] = lo[a].min(pw[a]);
                    hi[a] = hi[a].max(pw[a]);
                }
            }
        }
        if lo[0].is_finite() { Some((lo, hi)) } else { None }
    });

    let cal = vol.map(calibrate_scan_contrast);
    let vc = vol.zip(cal.as_ref());

    let run_side = |side_name: &str,
                    is_left: bool,
                    segs: &[SegmentJson],
                    surf: SideSurface,
                    lut: &[bool; 256]|
     -> Option<SideRoutingReport> {
        if segs.is_empty() || surf.pts.is_empty() {
            return None;
        }
        let vox_min = surf.vox_min;
        let vox_max = surf.vox_max;
        let bvh = Bvh3d::build(surf.pts);
        compute_side_routing_with_bvh(
            side_name,
            is_left,
            segs,
            &bvh,
            vox_min,
            vox_max,
            mask,
            dims,
            fortran_order,
            affine,
            lut,
            vc,
            canon_box,
            cfg,
        )
    };

    #[cfg(feature = "parallel")]
    let (left, right) = rayon::join(
        || run_side("left", true, left_segments, surf_l, &left_lut),
        || run_side("right", false, right_segments, surf_r, &right_lut),
    );
    #[cfg(not(feature = "parallel"))]
    let (left, right) = (
        run_side("left", true, left_segments, surf_l, &left_lut),
        run_side("right", false, right_segments, surf_r, &right_lut),
    );

    BilateralRoutingReport {
        config_top_k: cfg.top_k,
        config_max_dist_mm: cfg.max_dist_mm,
        config_min_sep_mm: cfg.min_separation_mm,
        canonical_box_lo_mm: canon_box.map(|(lo, _)| [
            round_dec(lo[0], 100.0),
            round_dec(lo[1], 100.0),
            round_dec(lo[2], 100.0),
        ]),
        canonical_box_hi_mm: canon_box.map(|(_, hi)| [
            round_dec(hi[0], 100.0),
            round_dec(hi[1], 100.0),
            round_dec(hi[2], 100.0),
        ]),
        left,
        right,
    }
}

/// High-throughput single-pass computation of BOTH exact MMA-to-M1 distance (with v2 diameter)
/// AND bilateral Top-K distinct-branch ranking + exact Dijkstra endovascular catheter routes.
///
/// Shares a single parallel 6-connected `∂M1` surface extraction, a single `Bvh3d` per hemisphere,
/// and a single CT/CTA contrast calibration across both analyses — eliminating duplicate scans.
#[allow(clippy::too_many_arguments)]
pub fn compute_mma_m1_distance_and_routing<V: VolumeGrid + Sync>(
    vol: Option<&V>,
    left_segments: &[SegmentJson],
    right_segments: &[SegmentJson],
    mask: &[u8],
    dims: [usize; 3],
    fortran_order: bool,
    affine: &Mat4,
    left_m1_ids: &[u8],
    right_m1_ids: &[u8],
    canonical_box: Option<([f64; 3], [f64; 3])>,
    cfg: RoutingConfig,
) -> (MmaM1DistanceReport, BilateralRoutingReport) {
    let left_lut = make_lut(left_m1_ids);
    let right_lut = make_lut(right_m1_ids);
    let (surf_l, surf_r) =
        extract_bilateral_surfaces(mask, dims, fortran_order, affine, &left_lut, &right_lut);

    let canon_box = canonical_box.or_else(|| {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in surf_l.pts.iter().chain(surf_r.pts.iter()) {
            for a in 0..3 {
                lo[a] = lo[a].min(p.world[a]);
                hi[a] = hi[a].max(p.world[a]);
            }
        }
        for s in left_segments.iter().chain(right_segments.iter()) {
            for &pv in &s.points {
                let pw = mat4_mul_pt(affine, pv);
                for a in 0..3 {
                    lo[a] = lo[a].min(pw[a]);
                    hi[a] = hi[a].max(pw[a]);
                }
            }
        }
        if lo[0].is_finite() { Some((lo, hi)) } else { None }
    });

    let cal = vol.map(calibrate_scan_contrast);
    let vc = vol.zip(cal.as_ref());

    let run_side = |side_name: &str,
                    is_left: bool,
                    segs: &[SegmentJson],
                    surf: SideSurface,
                    lut: &[bool; 256]|
     -> (Option<SideDistanceResult>, Option<SideRoutingReport>) {
        if segs.is_empty() || surf.pts.is_empty() {
            return (None, None);
        }
        let m1_voxels = surf.voxels;
        let m1_surface_voxels = surf.pts.len();
        let vox_min = surf.vox_min;
        let vox_max = surf.vox_max;
        let bvh = Bvh3d::build(surf.pts);

        let mut dist_res = compute_side_distance_with_bvh(
            side_name,
            segs,
            &bvh,
            m1_voxels,
            m1_surface_voxels,
            vox_min,
            vox_max,
            mask,
            dims,
            fortran_order,
            affine,
            lut,
        );
        let route_res = compute_side_routing_with_bvh(
            side_name,
            is_left,
            segs,
            &bvh,
            vox_min,
            vox_max,
            mask,
            dims,
            fortran_order,
            affine,
            lut,
            vc,
            canon_box,
            cfg,
        );
        // Reuse Rank #1 diameter directly when it matches the closest segment, else compute once
        if let Some(dr) = dist_res.as_mut() {
            let reused = route_res
                .as_ref()
                .and_then(|rr| rr.ranked.first())
                .filter(|r1| {
                    r1.segment_name == dr.segment_name
                        && dist3(r1.mma_world_mm, dr.mma_world_mm) < 0.05
                })
                .and_then(|r1| r1.diameter.clone());
            dr.diameter = reused.or_else(|| {
                vc.and_then(|(v, c)| {
                    estimate_segment_point_diameter(
                        v,
                        c,
                        segs,
                        &dr.segment_name,
                        dr.mma_world_mm,
                        dr.m1_world_mm,
                    )
                })
            });
        }
        (dist_res, route_res)
    };

    #[cfg(feature = "parallel")]
    let ((dist_l, route_l), (dist_r, route_r)) = rayon::join(
        || run_side("left", true, left_segments, surf_l, &left_lut),
        || run_side("right", false, right_segments, surf_r, &right_lut),
    );
    #[cfg(not(feature = "parallel"))]
    let ((dist_l, route_l), (dist_r, route_r)) = (
        run_side("left", true, left_segments, surf_l, &left_lut),
        run_side("right", false, right_segments, surf_r, &right_lut),
    );

    let (overall_min_mm, overall_side) = match (&dist_l, &dist_r) {
        (Some(l), Some(r)) => {
            if l.min_dist_mm <= r.min_dist_mm {
                (Some(l.min_dist_mm), Some("left".to_string()))
            } else {
                (Some(r.min_dist_mm), Some("right".to_string()))
            }
        }
        (Some(l), None) => (Some(l.min_dist_mm), Some("left".to_string())),
        (None, Some(r)) => (Some(r.min_dist_mm), Some("right".to_string())),
        (None, None) => (None, None),
    };

    let dist_report = MmaM1DistanceReport {
        left: dist_l,
        right: dist_r,
        overall_min_mm,
        overall_side,
    };
    let routing_report = BilateralRoutingReport {
        config_top_k: cfg.top_k,
        config_max_dist_mm: cfg.max_dist_mm,
        config_min_sep_mm: cfg.min_separation_mm,
        canonical_box_lo_mm: canon_box.map(|(lo, _)| [
            round_dec(lo[0], 100.0),
            round_dec(lo[1], 100.0),
            round_dec(lo[2], 100.0),
        ]),
        canonical_box_hi_mm: canon_box.map(|(_, hi)| [
            round_dec(hi[0], 100.0),
            round_dec(hi[1], 100.0),
            round_dec(hi[2], 100.0),
        ]),
        left: route_l,
        right: route_r,
    };
    (dist_report, routing_report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_seg(name: &str, div: &str, order: u32, pts: Vec<[f64; 3]>) -> SegmentJson {
        let mut len = 0.0;
        for w in pts.windows(2) {
            len += dist3(w[0], w[1]);
        }
        SegmentJson {
            name: name.to_string(),
            division: div.to_string(),
            strahler_order: order,
            downstream_mm: Some(len),
            length_mm: len,
            basis: "test".to_string(),
            points: pts,
        }
    }

    #[test]
    fn ranked_topk_and_dijkstra_route_from_foramen_spinosum() {
        let dims = [40, 40, 40];
        let [nx, ny, nz] = dims;
        let affine: Mat4 = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        // Place Left M1 sphere centered at (15, 20, 26), radius 3.0 mm
        let mut mask = vec![0u8; nx * ny * nz];
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    let d = ((x as f64 - 15.0).powi(2)
                        + (y as f64 - 20.0).powi(2)
                        + (z as f64 - 26.0).powi(2))
                    .sqrt();
                    if d <= 3.0 {
                        mask[(x * ny + y) * nz + z] = 3;
                    }
                }
            }
        }

        // Synthetic MMA tree:
        // Foramen spinosum (8, 12, 4) -> Pterion (6, 16, 14) [len = sqrt(4+16+100) = 10.954 mm]
        //   -> Frontal main (6,16,14) -> (10,20,26) [dist to M1 surface = 2.0 mm! len = sqrt(16+16+144)=13.266 mm]
        //   -> Frontal twin (6,16,14) -> (10.5,20.5,26) [too close to Frontal main (< 4 mm) -> deduplicated!]
        //   -> Parietal branch (6,16,14) -> (8,14,26) [dist to M1 surface = sqrt(49+36)-3 = 6.22 mm, > 6 mm separated!]
        //   -> Far occipital branch (6,16,14) -> (6,2,14) [dist > 20 mm, excluded if max_dist=15!]
        let left_segs = vec![
            mk_seg("proximal trunk", "proximal", 9, vec![[8.0, 12.0, 4.0], [6.0, 16.0, 14.0]]),
            mk_seg("frontal main", "frontal", 3, vec![[6.0, 16.0, 14.0], [10.0, 20.0, 26.0]]),
            mk_seg("frontal twin", "frontal", 2, vec![[6.0, 16.0, 14.0], [10.5, 20.5, 26.0]]),
            mk_seg("parietal branch", "parietal", 2, vec![[6.0, 16.0, 14.0], [8.0, 14.0, 26.0]]),
            mk_seg("far occipital", "parietal", 1, vec![[6.0, 16.0, 14.0], [6.0, 2.0, 14.0]]),
        ];

        let cfg = RoutingConfig {
            top_k: 5,
            max_dist_mm: 15.0,
            min_separation_mm: 4.0,
            junction_snap_mm: 2.0,
            max_bridge_mm: 6.0,
            path_resample_mm: 2.0,
        };
        let rep = compute_mma_m1_routing::<crate::tree::PresmoothedCVolume>(
            None,
            &left_segs,
            &[],
            &mask,
            dims,
            false,
            &affine,
            &[3],
            &[4],
            Some(([0.0, 0.0, 0.0], [40.0, 40.0, 40.0])),
            cfg,
        );

        let side = rep.left.as_ref().expect("left routing report");
        assert_eq!(side.entry_kind, "foramen_spinosum");
        // Expect 2 spatially distinct branches within 15 mm (frontal twin & main deduplicated to 1; far occipital excluded)
        assert_eq!(side.ranked.len(), 2, "expected 2 deduplicated branches, got {:?}", side.ranked.len());
        assert_eq!(side.ranked[0].rank, 1);
        assert_eq!(side.ranked[1].rank, 2);
        assert_eq!(side.ranked[1].segment_name, "parietal branch");
        assert!(side.ranked[0].min_dist_mm < side.ranked[1].min_dist_mm);

        // Verify exact Dijkstra catheter path length for Rank #1 (foramen -> pterion -> frontal target)
        let r1 = side.ranked[0].route.as_ref().expect("rank 1 route");
        assert_eq!(r1.entry_kind, "foramen_spinosum");
        assert_eq!(r1.bridged_gap_mm, 0.0);
        assert_eq!(r1.num_bifurcations, 1); // proximal -> frontal
        let prox_len = dist3([8.0, 12.0, 4.0], [6.0, 16.0, 14.0]);
        let pt_to_tgt = dist3([6.0, 16.0, 14.0], side.ranked[0].mma_world_mm);
        assert!(
            (r1.path_length_mm - (prox_len + pt_to_tgt)).abs() < 0.05,
            "path_length mismatch: got {} expected {}",
            r1.path_length_mm,
            prox_len + pt_to_tgt
        );
        assert!(
            (r1.pterion_to_target_mm - pt_to_tgt).abs() < 0.05,
            "pterion_to_target mismatch: got {} expected {}",
            r1.pterion_to_target_mm,
            pt_to_tgt
        );
        assert!(r1.tortuosity_index >= 1.0);

        // Verify canonical head heatmap coordinates are in [0, 1]
        let c1 = side.ranked[0].canonical_mma.as_ref().expect("canonical coord");
        assert!((0.0..=1.0).contains(&c1.lateral_ap_norm));
        assert!((0.0..=1.0).contains(&c1.lateral_si_norm));
    }
}
