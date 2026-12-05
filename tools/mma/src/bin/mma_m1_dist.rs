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
use mma_tree::m1::{M1Session, M1Weights};
use mma_tree::m1_classical::{M1ClassicalConfig, M1ClassicalSession, M1ClassicalTemplate};
use mma_tree::math::mat4_inv_affine;
use mma_tree::nifti::load_canonical_ras;
use mma_tree::tree::{
    extract_hemisphere_tree, find_foramen_spinosum_auto, find_ic_center_world,
    presmooth_c_volume, sample_hemisphere_subvox, trace_proximal_mcf_trunk, ProximalMode,
    SegmentJson, Side,
};
use serde::Serialize;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Default)]
struct Args {
    scan: Option<PathBuf>,
    mma: Option<PathBuf>,
    m1_mask: Option<PathBuf>,
    m1_weights: Option<PathBuf>,
    m1_classical: Option<PathBuf>,
    out: Option<PathBuf>,
    left_id: Option<u8>,
    right_id: Option<u8>,
    tta: bool,
    threads: Option<usize>,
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
         \n\
         Options:\n\
         \x20 --left-id <u8>               Override Left M1 label ID in --m1 mask\n\
         \x20 --right-id <u8>              Override Right M1 label ID in --m1 mask\n\
         \x20 --tta                        Enable mirror-TTA for ML 3D U-Net M1\n\
         \x20 --threads <N>                Rayon thread count\n\
         \x20 --out <report.json>          Write JSON distance report to file\n"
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
            "--threads" => {
                let s = it.next().ok_or("--threads requires an integer")?;
                a.threads = Some(s.parse().map_err(|_| format!("invalid --threads: {s}"))?);
            }
            other => return Err(format!("unknown option: {other}\n\n{}", usage(&bin))),
        }
    }
    if a.mma.is_none() && a.scan.is_none() {
        return Err(format!("provide --mma or --scan\n\n{}", usage(&bin)));
    }
    if a.m1_mask.is_none() && a.m1_weights.is_none() && a.m1_classical.is_none() {
        return Err(format!("provide --m1, --m1-weights, and/or --m1-classical\n\n{}", usage(&bin)));
    }
    if (a.m1_weights.is_some() || a.m1_classical.is_some()) && a.scan.is_none() {
        return Err("--m1-weights / --m1-classical require --scan".into());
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
    // Viewer / m1-seg convention: 3=ML L, 4=ML R, 7=Classic L, 8=Classic R, 9=Both L, 10=Both R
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
    report: MmaM1DistanceReport,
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
        format!(
            " | Ø={:.2}±{:.2}mm [{} ({}){gw}{mur}, SNR={:.1}]",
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

fn main() -> Result<(), String> {
    let args = parse_args()?;
    if let Some(t) = args.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()
            .map_err(|e| format!("rayon init: {e}"))?;
    }

    let vol = match &args.scan {
        Some(p) => Some(load_canonical_ras(p)?),
        None => None,
    };

    // Load or trace MMA segments
    let (left_segs, right_segs, mma_source) = if let Some(mp) = &args.mma {
        let txt = fs::read_to_string(mp).map_err(|e| format!("read {}: {e}", mp.display()))?;
        let doc: ParsedMmaDoc = serde_json::from_str(&txt).map_err(|e| format!("parse {}: {e}", mp.display()))?;
        (
            doc.left_segments().to_vec(),
            doc.right_segments().to_vec(),
            mp.display().to_string(),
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
        let t0 = Instant::now();
        let mut rep = compute_mma_m1_distance(
            &left_segs,
            &right_segs,
            &mask_u8,
            m1_vol.dims,
            false,
            &aff,
            &l_ids,
            &r_ids,
        );
        if let Some(v) = &vol {
            attach_closest_diameters(v, &left_segs, &right_segs, &mut rep);
        }
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!("=== MMA <-> M1 (mask: {}) [dist={:.2} ms] ===", m1_path.display(), dt_ms);
        if let Some(l) = &rep.left { print_side("mask", l); }
        if let Some(r) = &rep.right { print_side("mask", r); }
        results.push(MethodOutput {
            method: format!("mask:{}", m1_path.display()),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            report: rep,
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

        let t0 = Instant::now();
        let mut rep = compute_mma_m1_distance(
            &left_segs,
            &right_segs,
            &mask_u8,
            v.dims,
            false,
            &v.affine,
            &[3],
            &[4],
        );
        attach_closest_diameters(v, &left_segs, &right_segs, &mut rep);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "=== MMA <-> M1 (ML 3D U-Net: L={:.1} R={:.1} cm3, seg={:.2}s) [dist+diam={:.2} ms] ===",
            stats.left_cm3, stats.right_cm3, seg_s, dt_ms
        );
        if let Some(l) = &rep.left { print_side("ml", l); }
        if let Some(r) = &rep.right { print_side("ml", r); }
        results.push(MethodOutput {
            method: "m1_network".to_string(),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            report: rep,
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

        let t0 = Instant::now();
        let mut rep = compute_mma_m1_distance(
            &left_segs,
            &right_segs,
            &mask_u8,
            v.dims,
            false,
            &v.affine,
            &[3],
            &[4],
        );
        attach_closest_diameters(v, &left_segs, &right_segs, &mut rep);
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "=== MMA <-> M1 (Classical Demons: L={:.1} R={:.1} cm3, seg={:.2}s) [dist+diam={:.2} ms] ===",
            stats.left_cm3, stats.right_cm3, seg_s, dt_ms
        );
        if let Some(l) = &rep.left { print_side("cl", l); }
        if let Some(r) = &rep.right { print_side("cl", r); }
        results.push(MethodOutput {
            method: "m1_classical".to_string(),
            distance_ms: (dt_ms * 100.0).round() / 100.0,
            report: rep,
        });
    }

    if let Some(out_p) = &args.out {
        let payload = CliOutput {
            scan: args.scan.as_ref().map(|p| p.display().to_string()),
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
