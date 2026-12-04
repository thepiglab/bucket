//! Native CLI for pure non-ML Classical Diffeomorphic Demons + Geodesic Snap M1 segmentation.
//! Usage: m1-classical-seg <template.bin> <input.nii.gz> [output_mask.nii.gz]

use flate2::read::GzDecoder;
use mma_tree::m1_classical::{M1ClassicalConfig, M1ClassicalTemplate};
use mma_tree::nifti::{load_canonical_ras, save_canonical_mask_u8_gz};
use std::env;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

fn load_tpl(path: &Path) -> Result<M1ClassicalTemplate, String> {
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

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        return Err(format!("Usage: {} <m1_classical_tpl.bin> <input.nii.gz> [out.nii.gz]", args[0]));
    }
    let t_load = Instant::now();
    let tpl = load_tpl(Path::new(&args[1]))?;
    let vol = load_canonical_ras(Path::new(&args[2]))?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_run = Instant::now();
    let cfg = M1ClassicalConfig::default();
    let mut sess = mma_tree::m1_classical::M1ClassicalSession::new(3, 4, false, cfg);
    let mut stage_ms = [0.0f64; 7];
    loop {
        let ts = Instant::now();
        let p = sess.step(&vol, &tpl)?;
        let dt = ts.elapsed().as_secs_f64() * 1000.0;
        let bucket = if p <= 0.125 { 0 }
            else if p <= 0.245 { 1 }
            else if p <= 0.325 { 2 }
            else if p <= 0.445 { 3 }
            else if p <= 0.625 { 4 }
            else if p <= 0.865 { 5 }
            else { 6 };
        stage_ms[bucket] += dt;
        if p >= 1.0 { break; }
    }
    let (mask, stats) = sess.take_result().ok_or("no result")?;
    let run_s = t_run.elapsed().as_secs_f64();

    println!(
        "{} | load={:.0}ms run={:.2}s [bf={:.0} ch={:.0} aff={:.0} d4={:.0} d2={:.0} d1={:.0} snap+nat={:.0}ms] | L={:.2}cm3 R={:.2}cm3 | ypr=({:+.1},{:+.1},{:+.1}) | par={:.1} mad={:.1} cta={} cut={}",
        args[2],
        load_ms,
        run_s,
        stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5], stage_ms[6],
        stats.left_cm3,
        stats.right_cm3,
        stats.yaw_deg,
        stats.pitch_deg,
        stats.roll_deg,
        stats.hu_par,
        stats.hu_mad,
        stats.is_cta,
        stats.vertex_cut,
    );

    if let Some(out_path) = args.get(3) {
        save_canonical_mask_u8_gz(Path::new(out_path), &mask, vol.dims, &vol.native)?;
    }
    Ok(())
}
