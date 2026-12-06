//! `m1-seg` — motor cortex (M1, precentral gyrus) segmentation of head CT / CTA scans.
//!
//!   m1-seg --weights m1_unet3d_f16.bin [--out-dir DIR] [--tta] [--dump] <scan.nii.gz>...
//!
//! Writes `<stem>_m1_seg.nii.gz` (3 = left M1, 4 = right M1) in the scan's own grid.
//! `--whole-brain` also writes the other structures of a whole-brain network (ids 11 to 38,
//! see `web/labels/labels.json`) into the same file, as the viewer does.
//! `--dump` also writes the master grid and the probabilities as raw little-endian f32
//! (`<stem>_m1_master.f32` = [2,128,160,96], `<stem>_m1_prob.f32` = [2,128,160,96]: left, right)
//! and the box as `<stem>_m1_box.json`, for parity checks against the PyTorch pipeline.

use mma_tree::m1::{find_ic_box, forward_m1, refine_m1_fullres, sample_master_for_weights, M1Session, M1Weights};
use mma_tree::nifti::{load_canonical_ras, save_canonical_mask_u8_gz};
use mma_tree::tree::VolumeGrid;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

fn scan_stem(path: &Path) -> String {
    let name = path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    name.strip_suffix(".nii.gz").or_else(|| name.strip_suffix(".nii")).unwrap_or(&name).to_string()
}

fn write_f32(path: &Path, parts: &[&[f32]]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(parts.iter().map(|p| p.len() * 4).sum());
    for p in parts {
        for v in p.iter() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()))
}

fn run(scan: &Path, out_dir: &Path, w: &M1Weights, tta: bool, dump: bool, whole: bool) -> Result<(), String> {
    let stem = scan_stem(scan);
    let t0 = Instant::now();
    let vol = load_canonical_ras(scan)?;
    if whole {
        // the same stepwise session the viewer runs: M1 plus the whole-brain structures
        let mut session = M1Session::new(3, 4, false, tta);
        while session.step(&vol, w)? < 1.0 {}
        let (mask, st) = session.take_result().ok_or("no result")?;
        save_canonical_mask_u8_gz(&out_dir.join(format!("{stem}_m1_seg.nii.gz")), &mask, vol.dims, &vol.native)?;
        println!("{stem}: L={:.2} cm3 R={:.2} cm3, whole brain | {:.2}s", st.left_cm3, st.right_cm3, t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let t_load = t0.elapsed().as_secs_f64();
    let ic = find_ic_box(&vol)?;
    let t_box = t0.elapsed().as_secs_f64();
    let master = sample_master_for_weights(&vol, &ic, w)?;
    let t_master = t0.elapsed().as_secs_f64();
    let (pl, pr) = forward_m1(&master, w, tta)?;
    let t_net = t0.elapsed().as_secs_f64();
    let (mask, st) = refine_m1_fullres(&vol, &ic, &pl, &pr, 3, 4, false)?;
    let t_ref = t0.elapsed().as_secs_f64();
    save_canonical_mask_u8_gz(&out_dir.join(format!("{stem}_m1_seg.nii.gz")), &mask, vol.dims, &vol.native)?;
    if dump {
        write_f32(&out_dir.join(format!("{stem}_m1_master.f32")), &[&master])?;
        write_f32(&out_dir.join(format!("{stem}_m1_prob.f32")), &[&pl, &pr])?;
        // the voxel -> world matrix this run used: the parity check feeds it to the Python side,
        // so a header that two NIfTI readers decode slightly differently does not mask a real difference
        let a = vol.affine();
        let rows: Vec<String> = a.iter().map(|r| format!("[{}, {}, {}, {}]", r[0], r[1], r[2], r[3])).collect();
        let js = format!(
            "{{\"lo_w\": [{}, {}, {}], \"hi_w\": [{}, {}, {}], \"hu_shift\": {}, \"top_area_cm2\": {}, \"bridged\": {}, \"faint_bone\": {}, \"vertex_cut\": {}, \"skull_gap_mm\": {}, \"slab_cm3\": {}, \"affine\": [{}]}}\n",
            ic.lo_w[0], ic.lo_w[1], ic.lo_w[2], ic.hi_w[0], ic.hi_w[1], ic.hi_w[2], ic.hu_shift, ic.top_area_cm2, ic.bridged, ic.faint_bone, ic.vertex_cut(), ic.skull_gap_mm, ic.slab_cm3, rows.join(", ")
        );
        fs::write(out_dir.join(format!("{stem}_m1_box.json")), js).map_err(|e| e.to_string())?;
    }
    println!(
        "{stem}: L={:.2} cm3 R={:.2} cm3{} | load {:.2}s box {:.2}s master {:.2}s net {:.2}s refine {:.2}s",
        st.left_cm3,
        st.right_cm3,
        if st.vertex_cut { " (scan stops below the vertex: strip incomplete)" } else { "" },
        t_load,
        t_box - t_load,
        t_master - t_box,
        t_net - t_master,
        t_ref - t_net
    );
    Ok(())
}

fn main() {
    let mut weights: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from(".");
    let (mut tta, mut dump, mut whole) = (false, false, false);
    let mut scans: Vec<PathBuf> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--weights" => weights = it.next().map(PathBuf::from),
            "--out-dir" => out_dir = it.next().map(PathBuf::from).unwrap_or(out_dir),
            "--tta" => tta = true,
            "--dump" => dump = true,
            "--whole-brain" => whole = true,
            "--threads" => {
                if let Some(n) = it.next().and_then(|s| s.parse::<usize>().ok()) {
                    let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
                }
            }
            "-h" | "--help" => {
                println!("usage: m1-seg --weights FILE [--out-dir DIR] [--tta] [--dump] [--whole-brain] [--threads N] <scan.nii.gz>...");
                return;
            }
            _ => scans.push(PathBuf::from(a)),
        }
    }
    let Some(wpath) = weights else {
        eprintln!("error: --weights FILE is required");
        process::exit(2);
    };
    let w = fs::read(&wpath).map_err(|e| e.to_string()).and_then(|b| M1Weights::from_bytes(&b)).unwrap_or_else(|e| {
        eprintln!("error: {}: {e}", wpath.display());
        process::exit(2);
    });
    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("error: mkdir {}: {e}", out_dir.display());
        process::exit(2);
    }
    let mut failed = 0;
    for scan in &scans {
        if let Err(e) = run(scan, &out_dir, &w, tta, dump, whole) {
            eprintln!("{}: FAILED: {e}", scan.display());
            failed += 1;
        }
    }
    if failed > 0 {
        process::exit(1);
    }
}
