//! CLI entrypoint for `mma-tree` — Rooted Anisotropic Geodesic Arterial Tree MMA extractor.

use mma_tree::m1::{find_ic_box, forward_m1, refine_m1_fullres, sample_master, M1Weights};
use mma_tree::math::mat4_inv_affine;
use mma_tree::nifti::{load_canonical_ras, save_canonical_mask_u8_gz};
use mma_tree::qc::save_qc_png;
use mma_tree::session::{MmaDoc, SideDoc};
use mma_tree::tree::{
    extract_hemisphere_tree, find_foramen_spinosum_auto, find_ic_center_world, presmooth_c_volume,
    rasterize_tube_mask, round_dec, sample_hemisphere_subvox, trace_proximal_mcf_trunk,
    verify_3d_connectivity, HemisphereQc, ProximalMode, SegmentJson, Side, SideStats, VolumeGrid,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

struct CliArgs {
    scans: Vec<PathBuf>,
    scan_glob: Option<String>,
    demo: bool,
    out_dir: PathBuf,
    shard_id: usize,
    num_shards: usize,
    proximal_mode: ProximalMode,
    write_qc: bool,
    write_nifti: bool,
    m1_weights: Option<PathBuf>,
    threads: Option<usize>,
}

#[derive(Serialize)]
struct ScanSummary {
    scan: String,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    dims: Option<[usize; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    spacing_mm: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sides: Option<BTreeMap<String, SideStats>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_s: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn scan_stem(path: &Path) -> String {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if let Some(s) = name.strip_suffix(".nii.gz") {
        s.to_string()
    } else if let Some(s) = name.strip_suffix(".nii") {
        s.to_string()
    } else {
        name
    }
}

fn print_usage() {
    eprintln!(
        "Usage: mma-tree [OPTIONS] [SCANS...]\n\
         \n\
         Rooted Anisotropic Geodesic Arterial Tree MMA extractor (Rust)\n\
         \n\
         Options:\n\
         \x20 --scan-glob <PATTERN>                 Glob pattern of NIfTI scans\n\
         \x20 --demo                                Process web/data demo CTAs into web/labels/\n\
         \x20 --out-dir <DIR>                       Output directory (default: data/mma_connected)\n\
         \x20 --shard-id <N>                        0-based Slurm array shard index (default: 0)\n\
         \x20 --num-shards <N>                      Total number of shards (default: 1)\n\
         \x20 --proximal-stem <auto|always|never>   Foramen spinosum -> pterion trunk (default: auto)\n\
         \x20 --qc                                  Write hemispherical QC PNG per scan\n\
         \x20 --nifti                               Write 1 mm 3D MMA tube NIfTI per scan\n\
         \x20 --m1-weights <FILE>                   Also segment L/R motor cortex (M1) using FP16 M1U3 weights\n\
         \x20 --threads <N>                         Rayon worker thread count (default: available CPUs)\n\
         \x20 -h, --help                            Show this help"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = CliArgs {
        scans: Vec::new(),
        scan_glob: None,
        demo: false,
        out_dir: PathBuf::from("data/mma_connected"),
        shard_id: 0,
        num_shards: 1,
        proximal_mode: ProximalMode::Auto,
        write_qc: false,
        write_nifti: false,
        m1_weights: None,
        threads: None,
    };

    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--demo" => args.demo = true,
            "--qc" => args.write_qc = true,
            "--nifti" => args.write_nifti = true,
            "--m1-weights" => {
                args.m1_weights = Some(PathBuf::from(it.next().ok_or("--m1-weights requires a path")?));
            }
            "--scan-glob" => {
                args.scan_glob = Some(it.next().ok_or("--scan-glob requires a pattern")?);
            }
            "--out-dir" => {
                args.out_dir = PathBuf::from(it.next().ok_or("--out-dir requires a path")?);
            }
            "--shard-id" => {
                let s = it.next().ok_or("--shard-id requires an integer")?;
                args.shard_id = s.parse().map_err(|_| format!("invalid --shard-id: {s}"))?;
            }
            "--num-shards" => {
                let s = it.next().ok_or("--num-shards requires an integer")?;
                args.num_shards = s.parse().map_err(|_| format!("invalid --num-shards: {s}"))?;
                if args.num_shards == 0 {
                    return Err("--num-shards must be >= 1".into());
                }
            }
            "--proximal-stem" => {
                let s = it.next().ok_or("--proximal-stem requires auto|always|never")?;
                args.proximal_mode = match s.as_str() {
                    "auto" => ProximalMode::Auto,
                    "always" => ProximalMode::Always,
                    "never" => ProximalMode::Never,
                    _ => return Err(format!("invalid --proximal-stem: {s}")),
                };
            }
            "--threads" => {
                let s = it.next().ok_or("--threads requires an integer")?;
                args.threads = Some(s.parse().map_err(|_| format!("invalid --threads: {s}"))?);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            path => args.scans.push(PathBuf::from(path)),
        }
    }
    Ok(args)
}

fn process_scan(
    scan_path: &Path,
    out_dir: &Path,
    proximal_mode: ProximalMode,
    write_qc: bool,
    write_nifti: bool,
    m1_weights: Option<&M1Weights>,
) -> Result<ScanSummary, String> {
    let t0 = Instant::now();
    let stem = scan_stem(scan_path);
    let scan_name = scan_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| stem.clone());

    let vol = load_canonical_ras(scan_path)?;
    let (center_mm, _x_mid, _zrange) = find_ic_center_world(&vol)?;
    let ainv = mat4_inv_affine(&vol.affine)?;
    let do_prox = proximal_mode == ProximalMode::Always
        || (proximal_mode == ProximalMode::Auto && vol.spacing[2] <= 1.0);

    let v_sm = presmooth_c_volume(&vol.data, vol.dims, vol.spacing, vol.affine);

    let run_side = |side: Side| -> Result<(Vec<SegmentJson>, SideStats, Option<HemisphereQc>), String> {
        let h = sample_hemisphere_subvox(&v_sm, center_mm, side)?;
        let (vault_segs, root_yx, root_world, f) = extract_hemisphere_tree(&h, side)?;

        let mut segs_json: Vec<SegmentJson> = Vec::with_capacity(vault_segs.len() + 1);
        let mut mcf_trunk_mm = 0.0;
        if do_prox {
            let fs_world = find_foramen_spinosum_auto(&vol, &ainv, root_world, center_mm, side);
            let stem_seg = trace_proximal_mcf_trunk(&vol, &ainv, fs_world, root_world)?;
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
                "{stem} {}: expected 1 connected 3D tree, got {n_comp}",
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

        let qc = if write_qc {
            Some(HemisphereQc {
                n_grid: h.n_grid,
                valid: h.valid,
                r_in: h.r_in,
                v_field: f.v,
                root_yx,
                vault_segments: vault_segs,
                components_3d: n_comp,
                edges: stats.edges,
                total_mm: stats.total_mm,
                max_strahler: max_ord,
            })
        } else {
            None
        };

        Ok((segs_json, stats, qc))
    };

    let (res_l, res_r) = rayon::join(|| run_side(Side::Left), || run_side(Side::Right));
    let (segs_l, stats_l, qc_l) = res_l?;
    let (segs_r, stats_r, qc_r) = res_r?;

    let mut sides_doc = BTreeMap::new();
    sides_doc.insert("left".to_string(), SideDoc { segments: segs_l.clone() });
    sides_doc.insert("right".to_string(), SideDoc { segments: segs_r.clone() });

    let sp = vol.spacing();
    let doc = MmaDoc {
        structure: "middle meningeal artery",
        abbrev: "MMA",
        scan: scan_name,
        space: "continuous voxel indices in canonical RAS+ order (x->R, y->A, z->S); voxel centres sit at integers",
        dims: vol.dims,
        spacing_mm: [round_dec(sp[0], 1e6), round_dec(sp[1], 1e6), round_dec(sp[2], 1e6)],
        method: "Rooted Anisotropic Geodesic Arterial Tree (Rust): sub-voxel 450 HU endocranial surface on distortion-free hemispherical projections, multi-scale Hessian tubularity + bifurcation depth rescue, anisotropic suture-crossing tensor, automatic pterion root, 2-pass rooted Dijkstra with bridge-validated farthest-first tip backtracking, Strahler ordering, and endpoint-pinned 3D lifting (1 connected tree per hemisphere).",
        disclaimer: "visualisation aid, not a clinical annotation",
        sides: sides_doc,
    };

    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {e}", out_dir.display()))?;
    let json_path = out_dir.join(format!("{stem}.mma.json"));
    let f_json = File::create(&json_path)
        .map_err(|e| format!("create {}: {e}", json_path.display()))?;
    serde_json::to_writer(BufWriter::new(f_json), &doc).map_err(|e| e.to_string())?;

    if write_nifti {
        let tube_vol = rasterize_tube_mask(vol.dims, vol.spacing, &segs_l, &segs_r, 1, 2, false);
        let nii_path = out_dir.join(format!("{stem}_mma_connected.nii.gz"));
        save_canonical_mask_u8_gz(&nii_path, &tube_vol, vol.dims, &vol.native)?;
    }

    if let Some(w_m1) = m1_weights {
        let ic = find_ic_box(&vol)?;
        let master = sample_master(&vol, &ic)?;
        let (pl, pr) = forward_m1(&master, w_m1, false)?;
        let (m1_mask, m1_st) = refine_m1_fullres(&vol, &ic, &pl, &pr, 3, 4, false)?;
        let m1_path = out_dir.join(format!("{stem}_m1_seg.nii.gz"));
        save_canonical_mask_u8_gz(&m1_path, &m1_mask, vol.dims, &vol.native)?;
        println!(
            "    M1 {}: L={:.2} cm3, R={:.2} cm3 -> {}",
            stem,
            m1_st.left_cm3,
            m1_st.right_cm3,
            m1_path.display()
        );
    }

    if write_qc {
        if let (Some(ql), Some(qr)) = (qc_l, qc_r) {
            let qc_path = out_dir.join(format!("{stem}_mma_qc.png"));
            save_qc_png(&qc_path, &stem, &ql, &qr)?;
        }
    }

    let mut side_stats = BTreeMap::new();
    side_stats.insert("left".to_string(), stats_l);
    side_stats.insert("right".to_string(), stats_r);

    let elapsed_s = round_dec(t0.elapsed().as_secs_f64(), 100.0);
    Ok(ScanSummary {
        scan: stem,
        status: "ok",
        dims: Some(vol.dims),
        spacing_mm: Some([round_dec(sp[0], 1e3), round_dec(sp[1], 1e3), round_dec(sp[2], 1e3)]),
        sides: Some(side_stats),
        elapsed_s: Some(elapsed_s),
        error: None,
    })
}

fn find_repo_root() -> PathBuf {
    if let Ok(cwd) = env::current_dir() {
        if cwd.join("web/data").is_dir() {
            return cwd;
        }
        if let Some(p) = cwd.parent().and_then(|p| p.parent()) {
            if p.join("web/data").is_dir() {
                return p.to_path_buf();
            }
        }
    }
    PathBuf::from(".")
}

fn main() {
    let mut args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            print_usage();
            process::exit(2);
        }
    };

    if let Some(t) = args.threads {
        if let Err(e) = rayon::ThreadPoolBuilder::new().num_threads(t).build_global() {
            eprintln!("warning: could not set Rayon threads={t}: {e}");
        }
    }

    let mut scan_list = args.scans;
    if args.demo {
        let root = find_repo_root();
        scan_list = vec![
            root.join("web/data/sub-stroke0188_ses-01_cta.nii.gz"),
            root.join("web/data/sub-stroke0189_ses-01_cta.nii.gz"),
        ];
        args.out_dir = root.join("web/labels");
    } else if let Some(ref pattern) = args.scan_glob {
        match glob::glob(pattern) {
            Ok(paths) => {
                let mut matched: Vec<PathBuf> = paths.filter_map(Result::ok).collect();
                matched.sort();
                scan_list.extend(matched);
            }
            Err(e) => {
                eprintln!("error: invalid --scan-glob pattern '{pattern}': {e}");
                process::exit(2);
            }
        }
    }

    if scan_list.is_empty() {
        eprintln!("error: provide scan path(s), --scan-glob, or --demo");
        process::exit(2);
    }

    let my_scans: Vec<PathBuf> = scan_list
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            if i % args.num_shards == args.shard_id {
                Some(p.clone())
            } else {
                None
            }
        })
        .collect();

    println!(
        "Shard {}/{}: {} of {} scans -> {} (threads={})",
        args.shard_id,
        args.num_shards,
        my_scans.len(),
        scan_list.len(),
        args.out_dir.display(),
        rayon::current_num_threads()
    );

    let m1_w: Option<M1Weights> = match args.m1_weights {
        Some(ref p) => {
            let bytes = fs::read(p).unwrap_or_else(|e| {
                eprintln!("error: read --m1-weights {}: {e}", p.display());
                process::exit(2);
            });
            Some(M1Weights::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("error: parse --m1-weights {}: {e}", p.display());
                process::exit(2);
            }))
        }
        None => None,
    };

    let mut results = Vec::with_capacity(my_scans.len());
    for scan in &my_scans {
        match process_scan(
            scan,
            &args.out_dir,
            args.proximal_mode,
            args.write_qc,
            args.write_nifti,
            m1_w.as_ref(),
        ) {
            Ok(st) => {
                let sides = st.sides.as_ref().unwrap();
                let l = &sides["left"];
                let r = &sides["right"];
                println!(
                    "  OK  {} ({:.2}s, dz={}mm): L={}comp/{}mm(ord{}) R={}comp/{}mm(ord{})",
                    st.scan,
                    st.elapsed_s.unwrap_or(0.0),
                    st.spacing_mm.unwrap()[2],
                    l.components_3d,
                    l.total_mm,
                    l.max_strahler,
                    r.components_3d,
                    r.total_mm,
                    r.max_strahler
                );
                results.push(st);
            }
            Err(err) => {
                let name = scan
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                println!("  ERR {}: {}", name, err);
                results.push(ScanSummary {
                    scan: name,
                    status: "error",
                    dims: None,
                    spacing_mm: None,
                    sides: None,
                    elapsed_s: None,
                    error: Some(err),
                });
            }
        }
    }

    let n_ok = results.iter().filter(|r| r.status == "ok").count();
    if !args.demo {
        if let Err(e) = fs::create_dir_all(&args.out_dir) {
            eprintln!("error: mkdir {}: {e}", args.out_dir.display());
            process::exit(1);
        }
        let summary_path = args
            .out_dir
            .join(format!("summary_shard_{:02}.json", args.shard_id));
        if let Ok(f) = File::create(&summary_path) {
            let _ = serde_json::to_writer_pretty(BufWriter::new(f), &results);
        }
        println!(
            "Shard {} done: {}/{} succeeded -> {}",
            args.shard_id,
            n_ok,
            results.len(),
            summary_path.display()
        );
    } else {
        println!("Demo done: {}/{} succeeded -> {}", n_ok, results.len(), args.out_dir.display());
    }
}
