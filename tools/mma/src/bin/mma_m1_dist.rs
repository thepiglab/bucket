//! Exact 3D least-distance CLI between the Middle Meningeal Artery (MMA) and Motor Cortex (M1).
//!
//! Supports both instant offline evaluation (from precomputed `.mma.json` + M1 `.nii.gz`) and
//! end-to-end evaluation directly from a CT/CTA NIfTI scan (running MMA + ML M1 and/or Classical M1).
//!
//! Examples:
//!   mma-m1-dist --mma scan.mma.json --m1 scan_m1.nii.gz
//!   mma-m1-dist --scan scan.nii.gz --m1-weights web/models/m1_unet3d_f16.bin
//!   mma-m1-dist --scan scan.nii.gz --mma web/labels/scan.mma.json \
//!               --m1-weights web/models/m1_unet3d_f16.bin \
//!               --m1-classical web/models/m1_classical_tpl.bin --out dist.json

use flate2::read::GzDecoder;
use mma_tree::diameter::attach_closest_diameters;
use mma_tree::distance::{compute_mma_m1_distance, MmaM1DistanceReport, ParsedMmaDoc, SideDistanceResult};
use mma_tree::m1::{find_ic_box, M1Session, M1Weights};
use mma_tree::m1_classical::{M1ClassicalConfig, M1ClassicalSession, M1ClassicalTemplate};
use mma_tree::math::mat4_inv_affine;
use mma_tree::nifti::load_canonical_ras;
use mma_tree::routing::{
    compute_mma_m1_distance_and_routing, BilateralRoutingReport, RoutingConfig, SideRoutingReport,
};
use mma_tree::tree::{
    extract_hemisphere_tree, find_foramen_spinosum_auto, find_ic_center_world,
    presmooth_c_volume, sample_hemisphere_subvox, trace_proximal_mcf_trunk, ProximalMode,
    SegmentJson, Side,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Default)]
struct Args {
    scan: Option<PathBuf>,
    mma: Option<PathBuf>,
    m1_mask: Option<PathBuf>,
    m1_weights: Option<PathBuf>,
    m1_classical: Option<PathBuf>,
    batch: Option<PathBuf>,
    out: Option<PathBuf>,
    left_id: Option<u8>,
    right_id: Option<u8>,
    tta: bool,
    threads: Option<usize>,
    routes: bool,
    top_k: Option<usize>,
    max_dist_mm: Option<f64>,
    min_sep_mm: Option<f64>,
}

#[derive(Deserialize)]
struct BatchJob {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    scan: Option<PathBuf>,
    #[serde(default)]
    mma: Option<PathBuf>,
    #[serde(default)]
    m1: Option<PathBuf>,
    #[serde(default)]
    save_mma: Option<PathBuf>,
    out: PathBuf,
    #[serde(default)]
    left_id: Option<u8>,
    #[serde(default)]
    right_id: Option<u8>,
}

#[derive(Serialize)]
struct SavedMmaSide<'a> {
    segments: &'a [SegmentJson],
}

#[derive(Serialize)]
struct SavedMmaDoc<'a> {
    dims: [usize; 3],
    spacing_mm: [f64; 3],
    sides: std::collections::BTreeMap<&'static str, SavedMmaSide<'a>>,
}

fn basename_only(p: &Path) -> String {
    p.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string()
}

fn usage(bin: &str) -> String {
    format!(
        "Usage: {bin} [OPTIONS]\n\
         \n\
         Inputs:\n\
         \x20 --scan <ct.nii.gz>           Input CT/CTA scan (required unless both --mma and --m1 are given)\n\
         \x20 --mma <scan.mma.json>        Precomputed MMA polylines (if omitted, traces MMA live from --scan)\n\
         \x20 --m1 <mask.nii.gz>           Precomputed M1 NIfTI label mask\n\
         \x20 --m1-weights <m1_unet.bin>   Run ML 3D U-Net M1 live on --scan\n\
         \x20 --m1-classical <m1_tpl.bin>  Run pure non-ML Classical Demons M1 live on --scan\n\
         \x20 --batch <manifest.jsonl>     High-throughput parallel batch mode over JSONL manifest\n\
         \n\
         Options:\n\
         \x20 --left-id <u8>               Override Left M1 label ID in --m1 mask\n\
         \x20 --right-id <u8>              Override Right M1 label ID in --m1 mask\n\
         \x20 --tta                        Enable mirror-TTA for ML 3D U-Net M1\n\
         \x20 --threads <N>                Rayon thread count\n\
         \x20 --routes                     Enable Top-K distinct-branch ranking + Dijkstra endovascular routes\n\
         \x20 --top-k <N>                  Number of distinct ranked branches per side (default: 5; implies --routes)\n\
         \x20 --max-dist-mm <F>            Max MMA-to-M1 distance threshold in mm for ranked branches (default: 25.0)\n\
         \x20 --min-sep-mm <F>             Min 3D Euclidean separation in mm between ranked branches (default: 4.0)\n\
         \x20 --out <report.json>          Write JSON distance/routing report to file\n"
    )
}

fn parse_args() -> Result<Args, String> {
    let mut it = env::args();
    let bin = it.next().unwrap_or_else(|| "mma-m1-dist".into());
    let mut a = Args::default();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{}", usage(&bin));
                std::process::exit(0);
            }
            "--scan" => a.scan = Some(PathBuf::from(it.next().ok_or("--scan requires a path")?)),
            "--mma" => a.mma = Some(PathBuf::from(it.next().ok_or("--mma requires a path")?)),
            "--m1" => a.m1_mask = Some(PathBuf::from(it.next().ok_or("--m1 requires a path")?)),
            "--m1-weights" => a.m1_weights = Some(PathBuf::from(it.next().ok_or("--m1-weights requires a path")?)),
            "--m1-classical" => a.m1_classical = Some(PathBuf::from(it.next().ok_or("--m1-classical requires a path")?)),
            "--batch" => a.batch = Some(PathBuf::from(it.next().ok_or("--batch requires a jsonl path")?)),
            "--out" => a.out = Some(PathBuf::from(it.next().ok_or("--out requires a path")?)),
            "--left-id" => {
                let s = it.next().ok_or("--left-id requires a u8")?;
                a.left_id = Some(s.parse().map_err(|_| format!("invalid --left-id: {s}"))?);
            }
            "--right-id" => {
                let s = it.next().ok_or("--right-id requires a u8")?;
                a.right_id = Some(s.parse().map_err(|_| format!("invalid --right-id: {s}"))?);
            }
            "--tta" => a.tta = true,
            "--routes" => a.routes = true,
            "--top-k" => {
                let s = it.next().ok_or("--top-k requires an integer")?;
                a.top_k = Some(s.parse().map_err(|_| format!("invalid --top-k: {s}"))?);
                a.routes = true;
            }
            "--max-dist-mm" => {
                let s = it.next().ok_or("--max-dist-mm requires a float")?;
                a.max_dist_mm = Some(s.parse().map_err(|_| format!("invalid --max-dist-mm: {s}"))?);
            }
            "--min-sep-mm" => {
                let s = it.next().ok_or("--min-sep-mm requires a float")?;
                a.min_sep_mm = Some(s.parse().map_err(|_| format!("invalid --min-sep-mm: {s}"))?);
            }
            "--threads" => {
                let s = it.next().ok_or("--threads requires an integer")?;
                a.threads = Some(s.parse().map_err(|_| format!("invalid --threads: {s}"))?);
            }
            other => return Err(format!("unknown option: {other}\n\n{}", usage(&bin))),
        }
    }
    if a.batch.is_none() {
        if a.mma.is_none() && a.scan.is_none() {
            return Err(format!("provide --mma or --scan (or --batch)\n\n{}", usage(&bin)));
        }
        if a.m1_mask.is_none() && a.m1_weights.is_none() && a.m1_classical.is_none() {
            return Err(format!("provide --m1, --m1-weights, and/or --m1-classical\n\n{}", usage(&bin)));
        }
        if (a.m1_weights.is_some() || a.m1_classical.is_some()) && a.scan.is_none() {
            return Err("--m1-weights / --m1-classical require --scan".into());
        }
    }
    Ok(a)
}

fn load_classical_tpl(path: &Path) -> Result<M1ClassicalTemplate, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let bytes = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut dec = GzDecoder::new(&raw[..]);
        let mut out = Vec::new();
        dec.read_to_end(&mut out).map_err(|e| format!("gzip decode: {e}"))?;
        out
    } else {
        raw
    };
    M1ClassicalTemplate::from_bytes(&bytes)
}

fn trace_mma_segments(
    vol: &mma_tree::nifti::CanonicalVolume,
) -> Result<(Vec<SegmentJson>, Vec<SegmentJson>), String> {
    let (center_mm, _, _) = find_ic_center_world(vol)?;
    let ainv = mat4_inv_affine(&vol.affine)?;
    let do_prox = vol.spacing[2] <= 1.0;
    let v_sm = presmooth_c_volume(&vol.data, vol.dims, vol.spacing, vol.affine);
    let run_side = |side: Side| -> Result<Vec<SegmentJson>, String> {
        let h = sample_hemisphere_subvox(&v_sm, center_mm, side)?;
        let (vault_segs, _, root_world, _) = extract_hemisphere_tree(&h, side)?;
        let mut out = Vec::with_capacity(vault_segs.len() + 1);
        if do_prox {
            let fs_w = find_foramen_spinosum_auto(vol, &ainv, root_world, center_mm, side);
            out.push(trace_proximal_mcf_trunk(vol, &ainv, fs_w, root_world)?);
        }
        for s in vault_segs {
            out.push(s.json);
        }
        Ok(out)
    };
    let (l, r) = rayon::join(|| run_side(Side::Left), || run_side(Side::Right));
    Ok((l?, r?))
}

fn detect_m1_ids(mask: &[u8], left_override: Option<u8>, right_override: Option<u8>) -> (Vec<u8>, Vec<u8>) {
    if let (Some(l), Some(r)) = (left_override, right_override) {
        return (vec![l], vec![r]);
    }
    let mut seen = [false; 256];
    for &v in mask {
        seen[v as usize] = true;
    }
    // Raw PIGMENT-101 / pigment33-v12 atlas mask convention:
    //   1=M1_post_L (BA4), 2=M1_post_R (BA4), 3=M1_ant_L, 4=M1_ant_R, 5..=other anatomy
    if (seen[1] || seen[2]) && (seen[3] || seen[4]) && (seen[5] || seen[6]) {
        return (vec![1, 3], vec![2, 4]);
    }
    // Viewer / m1-seg whole-brain convention: 3=ML L, 4=ML R, 11..=other anatomy
    let has_viewer_wb = seen[11..=106].iter().any(|&x| x);
    if has_viewer_wb && (seen[3] || seen[4]) {
        return (vec![3], vec![4]);
    }
    // Viewer / m1-seg M1-only overlay convention: 3=ML L, 4=ML R, 7=Classic L, 8=Classic R, 9=Both L, 10=Both R
    if seen[3] || seen[4] || seen[9] || seen[10] {
        return (vec![3, 9], vec![4, 10]);
    }
    if seen[7] || seen[8] {
        return (vec![7, 9], vec![8, 10]);
    }
    // Standard standalone binary/bilateral mask convention: 1=L, 2=R
    (
        vec![left_override.unwrap_or(1)],
        vec![right_override.unwrap_or(2)],
    )
}

#[derive(Serialize)]
struct MethodOutput {
    method: String,
    distance_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    routing_ms: Option<f64>,
    report: MmaM1DistanceReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    routing: Option<BilateralRoutingReport>,
}

#[derive(Serialize)]
struct CliOutput {
    scan: Option<String>,
    mma_source: String,
    dims: [usize; 3],
    results: Vec<MethodOutput>,
}

fn print_side(tag: &str, s: &SideDistanceResult) {
    let divs = s
        .division_min_mm
        .iter()
        .map(|(k, v)| format!("{k}={v:.2}mm"))
        .collect::<Vec<_>>()
        .join(", ");
    let contact_tag = if s.contact { " [CONTACT]" } else { "" };
    let diam_str = if let Some(d) = &s.diameter {
        let gw = d
            .groove_width_mm
            .map(|w| format!(", groove={w:.2}×{:.2}mm", d.groove_depth_mm.unwrap_or(0.0)))
            .unwrap_or_default();
        let mur = d
            .murray_lumen_mm
            .map(|m| format!(", murray={m:.2}mm"))
            .unwrap_or_default();
        let st_s = d
            .stations_fitted
            .map(|n| format!(", st={n}"))
            .unwrap_or_default();
        format!(
            " | Ø={:.2}±{:.2}mm [{} ({}){gw}{mur}, SNR={:.1}{st_s}]",
            d.estimated_lumen_mm, d.uncertainty_mm, d.method, d.confidence, d.cta_snr
        )
    } else {
        String::new()
    };
    println!(
        "  [{tag} {:5}] min={:6.2} mm{contact_tag}{diam_str} | branch=\"{}\" ({}, order {}) | divs=[{divs}] | <=5/10/15mm: {:.1}/{:.1}/{:.1} mm | mma=({:.1},{:.1},{:.1}) m1=({:.0},{:.0},{:.0}) | ∂M1={} vox",
        s.side,
        s.min_dist_mm,
        s.segment_name,
        s.division,
        s.strahler_order,
        s.mma_within_5mm_mm,
        s.mma_within_10mm_mm,
        s.mma_within_15mm_mm,
        s.mma_voxel[0], s.mma_voxel[1], s.mma_voxel[2],
        s.m1_voxel[0], s.m1_voxel[1], s.m1_voxel[2],
        s.m1_surface_voxels,
    );
}

fn print_routing_side(tag: &str, r: &SideRoutingReport) {
    println!(
        "  [{tag} {:5} routes] entry={} ({:.1},{:.1},{:.1}) | {}/{} branches <= threshold:",
        r.side,
        r.entry_kind,
        r.entry_world_mm[0], r.entry_world_mm[1], r.entry_world_mm[2],
        r.branches_within_threshold,
        r.total_branches_evaluated,
    );
    for t in &r.ranked {
        let diam = t
            .diameter
            .as_ref()
            .map(|d| format!("Ø={:.2}±{:.2}mm({})", d.estimated_lumen_mm, d.uncertainty_mm, d.confidence))
            .unwrap_or_else(|| "Ø=n/a".into());
        let rt = t
            .route
            .as_ref()
            .map(|rt| {
                let ml = rt
                    .min_route_lumen_mm
                    .map(|v| format!(", minØ={v:.2}"))
                    .unwrap_or_default();
                format!(
                    "path={:.1}mm (pt={:.1}mm, τ={:.2}, bifs={}, max∠={:.0}°{ml})",
                    rt.path_length_mm,
                    rt.pterion_to_target_mm,
                    rt.tortuosity_index,
                    rt.num_bifurcations,
                    rt.max_turn_angle_deg
                )
            })
            .unwrap_or_else(|| "path=unreachable".into());
        let lat = t
            .canonical_mma
            .as_ref()
            .map(|c| format!("lat=({:.2},{:.2})", c.lateral_ap_norm, c.lateral_si_norm))
            .unwrap_or_default();
        println!(
            "    #{:<2} d={:5.2}mm | {:<24} | {} | {} | \"{}\" ({})",
            t.rank, t.min_dist_mm, diam, rt, lat, t.segment_name, t.division
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dist_and_route(
    vol: Option<&mma_tree::nifti::CanonicalVolume>,
    left_segs: &[SegmentJson],
    right_segs: &[SegmentJson],
    mask_u8: &[u8],
    dims: [usize; 3],
    affine: &mma_tree::math::Mat4,
    l_ids: &[u8],
    r_ids: &[u8],
    canonical_box: Option<([f64; 3], [f64; 3])>,
    route_cfg: Option<RoutingConfig>,
) -> (MmaM1DistanceReport, Option<BilateralRoutingReport>, f64) {
    let t0 = Instant::now();
    if let Some(rcfg) = route_cfg {
        let (rep, rr) = compute_mma_m1_distance_and_routing(
            vol,
            left_segs,
            right_segs,
            mask_u8,
            dims,
            false,
            affine,
            l_ids,
            r_ids,
            canonical_box,
            rcfg,
        );
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (rep, Some(rr), ms)
    } else {
        let mut rep = compute_mma_m1_distance(
            left_segs,
            right_segs,
            mask_u8,
            dims,
            false,
            affine,
            l_ids,
            r_ids,
        );
        if let Some(v) = vol {
            attach_closest_diameters(v, left_segs, right_segs, &mut rep);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        (rep, None, ms)
    }
}

fn run_batch(
    batch_path: &Path,
    args: &Args,
    route_cfg: Option<RoutingConfig>,
) -> Result<(), String> {
    let raw = fs::read_to_string(batch_path)
        .map_err(|e| format!("read {}: {e}", batch_path.display()))?;
    let mut jobs: Vec<BatchJob> = Vec::new();
    for (li, line) in raw.lines().enumerate() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let job: BatchJob = serde_json::from_str(s)
            .map_err(|e| format!("parse {} line {}: {e}", batch_path.display(), li + 1))?;
        jobs.push(job);
    }
    let weights = match &args.m1_weights {
        Some(wp) => {
            let b = fs::read(wp).map_err(|e| format!("read {}: {e}", wp.display()))?;
            Some(M1Weights::from_bytes(&b)?)
        }
        None => None,
    };
    let classical_tpl = match &args.m1_classical {
        Some(tp) => Some(load_classical_tpl(tp)?),
        None => None,
    };

    let total = jobs.len();
    let done = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let t_start = Instant::now();
    eprintln!(
        "Batch processing {} scans across {} Rayon threads (routes={})...",
        total,
        rayon::current_num_threads(),
        route_cfg.is_some()
    );

    jobs.par_iter().for_each(|job| {
        let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
            let vol = match &job.scan {
                Some(p) => Some(load_canonical_ras(p)?),
                None => None,
            };
            let canonical_box = vol
                .as_ref()
                .and_then(|v| find_ic_box(v).ok().map(|b| (b.lo_w, b.hi_w)));
            let (left_segs, right_segs, mma_source) = if let Some(mp) = &job.mma {
                let txt = fs::read_to_string(mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
                let doc: ParsedMmaDoc =
                    serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", mp.display()))?;
                (doc.left_segments().to_vec(), doc.right_segments().to_vec(), basename_only(mp))
            } else {
                let v = vol.as_ref().ok_or("batch job needs scan or mma")?;
                let (l, r) = trace_mma_segments(v)?;
                if let Some(sp) = &job.save_mma {
                    if let Some(parent) = sp.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = fs::create_dir_all(parent);
                        }
                    }
                    let mut sides = std::collections::BTreeMap::new();
                    sides.insert("left", SavedMmaSide { segments: &l });
                    sides.insert("right", SavedMmaSide { segments: &r });
                    let mma_doc = SavedMmaDoc {
                        dims: v.dims,
                        spacing_mm: v.spacing,
                        sides,
                    };
                    let js = serde_json::to_string(&mma_doc).map_err(|e| format!("mma json: {e}"))?;
                    fs::write(sp, js).map_err(|e| format!("write {}: {e}", sp.display()))?;
                }
                (l, r, "live-mma-tree".to_string())
            };

            let mut results = Vec::new();
            let mut out_dims = vol.as_ref().map(|v| v.dims).unwrap_or([0, 0, 0]);

            if let Some(m1_path) = &job.m1 {
                let m1_vol = load_canonical_ras(m1_path)?;
                out_dims = m1_vol.dims;
                let mask_u8: Vec<u8> = m1_vol.data.iter().map(|&x| x.round().clamp(0.0, 255.0) as u8).collect();
                let (l_ids, r_ids) = detect_m1_ids(
                    &mask_u8,
                    job.left_id.or(args.left_id),
                    job.right_id.or(args.right_id),
                );
                let aff = vol.as_ref().map(|v| v.affine).unwrap_or(m1_vol.affine);
                let (rep, routing, ms) = eval_dist_and_route(
                    vol.as_ref(),
                    &left_segs,
                    &right_segs,
                    &mask_u8,
                    m1_vol.dims,
                    &aff,
                    &l_ids,
                    &r_ids,
                    canonical_box,
                    route_cfg,
                );
                results.push(MethodOutput {
                    method: format!("mask:{}", basename_only(m1_path)),
                    distance_ms: (ms * 100.0).round() / 100.0,
                    routing_ms: routing.as_ref().map(|_| (ms * 100.0).round() / 100.0),
                    report: rep,
                    routing,
                });
            }
            if let (Some(w), Some(v)) = (&weights, &vol) {
                out_dims = v.dims;
                let mut sess = M1Session::new(3, 4, false, args.tta);
                while sess.step(v, w)? < 1.0 {}
                let (mask_u8, _) = sess.take_result().ok_or("no M1 ML result")?;
                let (rep, routing, ms) = eval_dist_and_route(
                    Some(v),
                    &left_segs,
                    &right_segs,
                    &mask_u8,
                    v.dims,
                    &v.affine,
                    &[3],
                    &[4],
                    canonical_box,
                    route_cfg,
                );
                results.push(MethodOutput {
                    method: "m1_network".to_string(),
                    distance_ms: (ms * 100.0).round() / 100.0,
                    routing_ms: routing.as_ref().map(|_| (ms * 100.0).round() / 100.0),
                    report: rep,
                    routing,
                });
            }
            if let (Some(tpl), Some(v)) = (&classical_tpl, &vol) {
                out_dims = v.dims;
                let mut sess = M1ClassicalSession::new(3, 4, false, M1ClassicalConfig::default());
                while sess.step(v, tpl)? < 1.0 {}
                let (mask_u8, _) = sess.take_result().ok_or("no M1 classical result")?;
                let (rep, routing, ms) = eval_dist_and_route(
                    Some(v),
                    &left_segs,
                    &right_segs,
                    &mask_u8,
                    v.dims,
                    &v.affine,
                    &[3],
                    &[4],
                    canonical_box,
                    route_cfg,
                );
                results.push(MethodOutput {
                    method: "m1_classical".to_string(),
                    distance_ms: (ms * 100.0).round() / 100.0,
                    routing_ms: routing.as_ref().map(|_| (ms * 100.0).round() / 100.0),
                    report: rep,
                    routing,
                });
            }

            if let Some(parent) = job.out.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let payload = CliOutput {
                scan: job.id.clone().or_else(|| job.scan.as_deref().map(basename_only)),
                mma_source,
                dims: out_dims,
                results,
            };
            let s = serde_json::to_string(&payload).map_err(|e| format!("json: {e}"))?;
            fs::write(&job.out, s).map_err(|e| format!("write {}: {e}", job.out.display()))?;
            Ok(())
        })) {
            Ok(r) => r,
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(|s| s.as_str()))
                    .unwrap_or("unknown panic");
                Err(format!("panic: {msg}"))
            }
        };

        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
        if let Err(err) = res {
            failed.fetch_add(1, Ordering::Relaxed);
            let label = job.id.as_deref().unwrap_or("scan");
            eprintln!("[{d}/{total}] FAILED {label}: {err}");
        } else if d % 25 == 0 || d == total {
            let elapsed = t_start.elapsed().as_secs_f64().max(1e-3);
            eprintln!(
                "[{d}/{total}] {:.2} scans/s ({:.1}s elapsed, {} failed)",
                d as f64 / elapsed,
                elapsed,
                failed.load(Ordering::Relaxed)
            );
        }
    });

    let n_fail = failed.load(Ordering::Relaxed);
    let elapsed = t_start.elapsed().as_secs_f64();
    eprintln!(
        "Batch complete: {}/{} succeeded in {:.2}s ({:.2} scans/s)",
        total - n_fail,
        total,
        elapsed,
        total as f64 / elapsed.max(1e-3)
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args = parse_args()?;
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .map_err(|e| format!("rayon init: {e}"))?;
    }

    let route_cfg: Option<RoutingConfig> = if args.routes {
        let mut c = RoutingConfig::default();
        if let Some(k) = args.top_k {
            c.top_k = k.max(1);
        }
        if let Some(md) = args.max_dist_mm {
            c.max_dist_mm = md;
        }
        if let Some(ms) = args.min_sep_mm {
            c.min_separation_mm = ms;
        }
        Some(c)
    } else {
        None
    };

    if let Some(bp) = &args.batch {
        return run_batch(bp, &args, route_cfg);
    }

    let vol = match &args.scan {
        Some(p) => Some(load_canonical_ras(p)?),
        None => None,
    };

    let canonical_box: Option<([f64; 3], [f64; 3])> = vol
        .as_ref()
        .and_then(|v| find_ic_box(v).ok().map(|b| (b.lo_w, b.hi_w)));

    // Load or trace MMA segments
    let (left_segs, right_segs, mma_source) = if let Some(mp) = &args.mma {
        let txt = fs::read_to_string(mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
        let doc: ParsedMmaDoc = serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", mp.display()))?;
        (
            doc.left_segments().to_vec(),
            doc.right_segments().to_vec(),
            basename_only(mp),
        )
    } else {
        let v = vol.as_ref().ok_or("no --scan loaded")?;
        let t0 = Instant::now();
        let (l, r) = trace_mma_segments(v)?;
        eprintln!(
            "Traced MMA in {:.2}s (L {} segs, R {} segs)",
            t0.elapsed().as_secs_f64(),
            l.len(),
            r.len()
        );
        (l, r, "live-mma-tree".to_string())
    };

    let mut results: Vec<MethodOutput> = Vec::new();
    let mut out_dims = vol.as_ref().map(|v| v.dims).unwrap_or([0, 0, 0]);

    // 1. Precomputed M1 mask
    if let Some(m1_path) = &args.m1_mask {
        let m1_vol = load_canonical_ras(m1_path)?;
        out_dims = m1_vol.dims;
        let mask_u8: Vec<u8> = m1_vol.data.iter().map(|&x| x.round().clamp(0.0, 255.0) as u8).collect();
        let (l_ids, r_ids) = detect_m1_ids(&mask_u8, args.left_id, args.right_id);
        let aff = vol.as_ref().map(|v| v.affine).unwrap_or(m1_vol.affine);
        let (rep, routing, dt_ms) = eval_dist_and_route(
            vol.as_ref(),
            &left_segs,
            &right_segs,
            &mask_u8,
            m1_vol.dims,
            &aff,
            &l_ids,
            &r_ids,
            canonical_box,
            route_cfg,
        );
        let routing_ms = routing.as_ref().map(|_| (dt_ms * 100.0).round() / 100.0);
        println!(
            "=== MMA <-> M1 (mask: {}) [fused={:.2} ms] ===",
            m1_path.display(),
            dt_ms
        );
        if let Some(l) = &rep.left { print_side("mask", l); }
        if let Some(r) = &rep.right { print_side("mask", r); }
        if let Some(rr) = &routing {
            if let Some(l) = &rr.left { print_routing_side("mask", l); }
            if let Some(r) = &rr.right { print_routing_side("mask", r); }
        }
        results.push(MethodOutput {
            method: format!("mask:{}", basename_only(m1_path)),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            routing_ms,
            report: rep,
            routing,
        });
    }

    // 2. ML 3D U-Net M1
    if let Some(wp) = &args.m1_weights {
        let v = vol.as_ref().ok_or("--m1-weights requires --scan")?;
        out_dims = v.dims;
        let raw = fs::read(wp).map_err(|e| format!("read {}: {e}", wp.display()))?;
        let w = M1Weights::from_bytes(&raw)?;
        let ts = Instant::now();
        let mut sess = M1Session::new(3, 4, false, args.tta);
        while sess.step(v, &w)? < 1.0 {}
        let (mask_u8, stats) = sess.take_result().ok_or("no M1 ML result")?;
        let seg_s = ts.elapsed().as_secs_f64();

        let (rep, routing, dt_ms) = eval_dist_and_route(
            Some(v),
            &left_segs,
            &right_segs,
            &mask_u8,
            v.dims,
            &v.affine,
            &[3],
            &[4],
            canonical_box,
            route_cfg,
        );
        let routing_ms = routing.as_ref().map(|_| (dt_ms * 100.0).round() / 100.0);
        println!(
            "=== MMA <-> M1 (ML 3D U-Net: L={:.1} R={:.1} cm3, seg={:.2}s) [fused={:.2} ms] ===",
            stats.left_cm3, stats.right_cm3, seg_s, dt_ms
        );
        if let Some(l) = &rep.left { print_side("ml", l); }
        if let Some(r) = &rep.right { print_side("ml", r); }
        if let Some(rr) = &routing {
            if let Some(l) = &rr.left { print_routing_side("ml", l); }
            if let Some(r) = &rr.right { print_routing_side("ml", r); }
        }
        results.push(MethodOutput {
            method: "m1_network".to_string(),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            routing_ms,
            report: rep,
            routing,
        });
    }

    // 3. Classical Non-ML Diffeomorphic Demons M1
    if let Some(tp) = &args.m1_classical {
        let v = vol.as_ref().ok_or("--m1-classical requires --scan")?;
        out_dims = v.dims;
        let tpl = load_classical_tpl(tp)?;
        let ts = Instant::now();
        let mut sess = M1ClassicalSession::new(3, 4, false, M1ClassicalConfig::default());
        while sess.step(v, &tpl)? < 1.0 {}
        let (mask_u8, stats) = sess.take_result().ok_or("no M1 classical result")?;
        let seg_s = ts.elapsed().as_secs_f64();

        let (rep, routing, dt_ms) = eval_dist_and_route(
            Some(v),
            &left_segs,
            &right_segs,
            &mask_u8,
            v.dims,
            &v.affine,
            &[3],
            &[4],
            canonical_box,
            route_cfg,
        );
        let routing_ms = routing.as_ref().map(|_| (dt_ms * 100.0).round() / 100.0);
        println!(
            "=== MMA <-> M1 (Classical Demons: L={:.1} R={:.1} cm3, seg={:.2}s) [fused={:.2} ms] ===",
            stats.left_cm3, stats.right_cm3, seg_s, dt_ms
        );
        if let Some(l) = &rep.left { print_side("cl", l); }
        if let Some(r) = &rep.right { print_side("cl", r); }
        if let Some(rr) = &routing {
            if let Some(l) = &rr.left { print_routing_side("cl", l); }
            if let Some(r) = &rr.right { print_routing_side("cl", r); }
        }
        results.push(MethodOutput {
            method: "m1_classical".to_string(),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            routing_ms,
            report: rep,
            routing,
        });
    }

    if let Some(out_p) = &args.out {
        let payload = CliOutput {
            scan: args.scan.as_deref().map(basename_only),
            mma_source,
            dims: out_dims,
            results,
        };
        let s = serde_json::to_string_pretty(&payload).map_err(|e| format!("json: {e}"))?;
        fs::write(out_p, s).map_err(|e| format!("write {}: {e}", out_p.display()))?;
        eprintln!("Wrote {}", out_p.display());
    }

    let _ = ProximalMode::Auto; // keep import clean if unused
    Ok(())
}
