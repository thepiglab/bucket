# bucket

CT volume viewer in the browser. Rust → WebAssembly core, WebGL2 ray marching, thin JS shell.

![orbit with slice scrubbing](docs/demo.webp)

## Quick start

```sh
./run.sh        # build, serve on http://localhost:8173 and open it
```

| command | does |
|---|---|
| `./run.sh` | build, serve, open the page in your browser |
| `./run.sh --no-build` | serve and open without rebuilding |
| `PORT=9000 ./run.sh` | use another port |
| `./build.sh` | build only: `crate/` + `tools/mma/` → `web/pkg/` |
| `tools/dev_server.py` | serve only (caching off, so a rebuild shows on reload) |

| needs | for |
|---|---|
| `rustup target add wasm32-unknown-unknown` | building the crate |
| `cargo install wasm-bindgen-cli --version 0.2.108` | JS bindings (must match `Cargo.toml`) |
| `wasm-opt` (binaryen) | optional, shrinks the `.wasm` |
| a WebGL2 browser | viewing |

## Render presets

![surface, bone, vessels, shell, mip](docs/presets.webp)

| key | preset | shows |
|---|---|---|
| `1` | surface | skin, then bone |
| `2` | bone | bone only |
| `3` | vessels | contrast-filled vessels (CTA) |
| `4` | shell | faint skin over bone |
| `5` | mip | maximum intensity projection |

## Slice axes

![axial, coronal, sagittal](docs/axes.webp)

| key | axis | cut |
|---|---|---|
| `Z` | axial | top / bottom |
| `Y` | coronal | front / back |
| `X` | sagittal | left / right |

`F` flips which half is kept · `C` toggles the cap (raw slice painted on the cut face).

## Controls

| where | input | does |
|---|---|---|
| 3D view | `space` | scrub mode: slice follows the cursor |
| | click | lock the slice (in scrub mode) |
| | drag | orbit |
| | shift-drag | pan |
| | wheel | zoom |
| | double-click / `R` | reset view |
| view cube | click a face | look from anterior / posterior / left / right / superior / inferior |
| | drag / arrows | orbit / rotate 15° |
| ruler | drag | select slice |
| slice view | wheel / `↑ ↓` | step slice (shift ×10) |
| | drag | window / level |
| | hover | read HU (and label name) |
| | ctrl-wheel / pinch | zoom |
| | shift-drag | pan when zoomed |
| | double-click | reset zoom |
| anywhere | `H` | help overlay |
| | `M` | anatomical labels on / off |
| | `S` | trace the MMA on the loaded scan, in the browser |
| | drop file | open `.nii` / `.nii.gz` |

## How it works

```
 .nii / .nii.gz
       │  fetch or drag-drop
       ▼
┌─────────────── web/main.js ───────────────┐
│  UI, input, layout, rAF loop              │
│  calls load_step() until progress = 1     │
└──────────────────┬────────────────────────┘
                   │ wasm-bindgen
┌──────────────────▼──── crate/ (Rust) ─────┐
│  nifti.rs   stream-decode, one slice per  │
│             step (12 ms budget), → RAS+   │
│  volume.rs  HU i16 + 8³ max-HU skip grid  │
│  tf.rs      preset → 2048-entry RGBA LUT  │
│  render.rs  WebGL2, one canvas:           │
│     ┌──────────────┬──────────────┐       │
│     │ 3D slab      │ 2D slice     │       │
│     │ ray marcher  │ window/level │       │
│     └──────┬───────┴──────┬───────┘       │
│            └── shared ────┘               │
│          half-float 3D texture            │
└───────────────────────────────────────────┘
```

| trick | why |
|---|---|
| incremental decode + upload | page stays responsive while a large volume loads |
| 8³ block max-HU grid | rays jump over air instead of sampling it |
| coarse frame, full frame 160 ms after input stops | smooth orbiting |
| single half-float texture for both views | one GPU copy of the data |

## Data

### Demo dataset

Four head CTs from two stroke subjects ship in `web/data/`, so the viewer works right after cloning.

| scan | modality | file size |
|---|---|---|
| `0188 cta` | CT angiography | 45 MB |
| `0188 ncct` | non-contrast CT | 15 MB |
| `0189 cta` | CT angiography | 60 MB |
| `0189 ncct` | non-contrast CT | 18 MB |

From [ISLES'24](https://zenodo.org/records/17652035), unmodified, CC BY-NC-SA 4.0 (see [`web/data/LICENSE.md`](web/data/LICENSE.md)).

### Labels

The demo scans carry anatomical labels, drawn in both views with a legend; `M` toggles them.

| id | structure | colour | scans | how |
|---|---|---|---|---|
| 1 / 2 | middle meningeal artery, L / R | cyan | all four | one connected tree per side, traced automatically on the CTA by `tools/mma` (grooves on the inner table), drawn as a 1 mm tube; copied to the NCCT by registration |
| 3 / 4 | precentral gyrus (M1), L / R | pink / violet | all four | central + precentral sulcus traced on the NCCT, filled to the cortical ribbon, registered to the CTA |
| 5 / 6 | MMA groove / bony canal, L / R | green | all four | bony canal near the pterion, plus a thin inner-table strip along the traced lines |

| scan | MMA tree, L / R | M1 (NCCT slices) |
|---|---|---|
| 0188 | 63 segments, 1,174 mm / 47 segments, 1,040 mm | 48–66 both sides |
| 0189 | 57 segments, 1,224 mm / 69 segments, 1,302 mm | L 60–69, R 56–69 |

```
web/scans.json        "lines": labels/<scan>.mma.json     MMA polylines (RAS+ voxel indices)
                      "labelmap": data/<scan>_labels.nii.gz  uint8 map, same grid as the scan
web/labels/labels.json  id -> name, side, colour

tools/m1/annotations/*.json --make_m1_labels.py--> <scan>_labels_m1     (ids 3/4)
web/labels/<cta>.mma.json   --mma/transfer_to_ncct.py--> web/labels/<ncct>.mma.json
web/labels/*.mma.json       --mma_groove.py-----> <scan>_labels_groove (ids 5/6)
both + MMA tube             --merge_labels.py---> <scan>_labels.nii.gz
```

The MMA tree is fully automatic and has not been checked by an expert: it follows vascular
grooves on the inner table, so it can pick up venous grooves, and its proximal trunk
(foramen spinosum to pterion) is a best path, not a confirmed vessel. M1 is not labelled below
the listed slices (the lateral face area). The groove strip marks where a line was traced,
not a measured volume. These are a visualisation aid, not a clinical annotation.
The Python scripts need `numpy scipy scikit-image nibabel`.

### Tracing the MMA

<img src="docs/mma.webp" width="420" alt="Inside of the skull, then the traced middle meningeal artery tree drawn on it">

Press `S` and the viewer traces the artery on the loaded scan (about 4 s for this one).
The tracer follows the grooves the artery leaves on the inside of the skull.

```
 CT volume
    │  inner skull surface (450 HU, sub-voxel), unrolled per hemisphere
    ▼
 groove map         multi-scale ridge filter picks out tube-shaped furrows
    │  sutures down-weighted, root found at the pterion
    ▼
 shortest paths     from the root along the grooves, tips traced back
    │
    ▼
 one connected tree per side → 3D polylines + tube labels (ids 1 / 2)
```

| run | command | output |
|---|---|---|
| in the browser | load or drop a scan, press `S` (or `mma trace`) | lines on the scan; `save` downloads `<scan>.mma.json` |
| one scan | `cd tools/mma && cargo run --release -- <scan>.nii.gz --out-dir out` | `out/<scan>.mma.json` |
| many scans on Slurm | `sbatch -A <account> --qos=<qos> --array=0-7 tools/slurm/run_mma_tree.sbatch` | one `.mma.json` per scan |

| CLI flag | does |
|---|---|
| `--scan-glob`, `--demo` | pick scans by pattern, or the two demo CTAs |
| `--shard-id`, `--num-shards` | split a cohort across array tasks |
| `--proximal-stem auto\|always\|never` | add the trunk from foramen spinosum to the pterion (thin-slice scans) |
| `--nifti`, `--qc` | also write a label volume (`_mma_connected.nii.gz`) / a QC picture (`_mma_qc.png`) |
| `--threads` | worker threads |

| measured | value |
|---|---|
| browser trace, 0188 CTA | 4.0 s · left 1,144 mm · right 1,050 mm |
| CLI, 149 CTAs | ~1.2 s per scan (median) · ~1,300 mm of tree per side (median) |

The same Rust code (`tools/mma`) runs in both places: natively as `mma-tree`, and as WASM inside the viewer.
The trees are automatic and have not been checked by an expert.

### More scans

| tool | gets | into |
|---|---|---|
| `tools/fetch_isles.py` | a few subjects, quickly | `web/data/` |
| `tools/isles24_download.py` | the whole training set (2,982 files, 103 GB) | `data/isles24/` |

`fetch_isles.py` reads single files out of the 99 GB archive with HTTP range requests:

```
train.7z (99 GB, 26 solid LZMA2 blocks)
┌──────────┬──────────┬─────┬──────────┐
│ block 0  │ block 1  │ ... │ block 25 │
└──────────┴────┬─────┴─────┴──────────┘
                │ range-read + decode from block start
                ▼
     ░░░░░░░░░░░░░░░░[ wanted .nii.gz ]  ← cost = its offset in the block
```

```sh
python3 tools/fetch_isles.py --list 188 189   # show download cost only
python3 tools/fetch_isles.py 188 189          # → web/data/
```

Then add the files to `web/scans.json`.

### Full dataset

`isles24_download.py` streams each block straight into a BIDS folder; the archive is never stored.

```
           Zenodo  (~3 MB/s per connection, 133 requests/min per IP)
   ┌──────────────┬──────────────┬─────┬──────────────┐
   │ range req 1  │ range req 2  │ ... │ range req 16 │   one block (~4 GB),
   └──────┬───────┴──────┬───────┴─────┴──────┬───────┘   --conns 16
          └──────────────┴─────────┬──────────┘
                                   ▼
                     spool file on local disk
                                   │ walk LZMA2 chunk headers
                                   ▼
   ┌──────────┬──────────┬──────────┬─────┬──────────┐
   │ 64 MiB   │ 64 MiB   │ 64 MiB   │ ... │ 64 MiB   │   7-Zip resets the dictionary
   └────┬─────┴────┬─────┴────┬─────┴─────┴────┬─────┘   every 64 MiB, so each piece
        ▼          ▼          ▼                ▼          decodes on its own core
     decode     decode     decode           decode
        └──────────┴────┬─────┴────────────────┘
                        ▼ pwrite at each file's offset
              CRC32 check against the 7z header ─► rename
                        ▼
          data/isles24/train/{raw_data,derivatives,phenotype}/...
```

| flag | default | what |
|---|---|---|
| `--plan` | | list blocks, sizes, which are done |
| `--blocks` | `0-25` | blocks to fetch, e.g. `3` or `0-5,9` |
| `--conns` | `16` | range requests per block |
| `--workers` | all CPUs | decode / check threads |
| `--tmp` | `$TMPDIR` | spool folder (fast local disk) |
| `--verify` | | re-check finished blocks |
| `--gzip-check` | off | also inflate every `.gz` (slower; CRC32 already covers it) |

Throughput is per connection, so run blocks in parallel. On a Slurm cluster, one array
task per block (finished blocks are skipped, so resubmitting resumes):

```sh
mkdir -p logs
sbatch -A <account> --qos=<qos> --array=0-25%8 tools/slurm/isles24_download.sbatch
python3 tools/isles24_download.py --plan      # progress
```

Measured on a Slurm cluster (8 CPUs per task):

| setup | result |
|---|---|
| 1 connection | ~3 MB/s |
| 64 connections from one node | 176 MB/s |
| one block, 16 connections, 8 decode threads | 3.9 GB in 1.9 min (fetch 86 s, decode 25 s, CRC 1 s) |
| one block, 32 connections | 4.0 GB in 1.8 min (fetch 73 s, decode 34 s) |
| one block, single-threaded decode (before splitting) | ~8 min: LZMA2 decodes at ~14 MB/s per core |

Blocks run side by side, so the whole set takes roughly as long as a few blocks.

```
data/isles24/
├── train/                        BIDS, as distributed
│   ├── raw_data/sub-strokeXXXX/ses-0N/...
│   ├── derivatives/sub-strokeXXXX/ses-0N/...
│   └── phenotype/...
├── MANIFEST.tsv                  path · bytes · block
└── .state/block-NN.json          written once a block is complete and verified
```

Every file is checked against the CRC32 that 7-Zip stored in the archive header
(`tools/sevenzip_header.py` copied those into `tools/isles24_index.json`).

## Remote data

View scans that live on another machine (a cluster, a workstation) without copying them.
`tools/serve_data.py` lists every 3D `.nii` / `.nii.gz` under a folder and serves it;
an SSH tunnel carries it to the viewer on your machine.

```
 your machine                                remote machine
┌──────────────────────────────┐            ┌─────────────────────────────────┐
│ ./build.sh                   │            │ tools/serve_data.py data/isles24│
│ http.server :8173  (viewer)  │            │   /<token>/scans.json           │
│ browser ── ?data= ──► :8174 ─┼── ssh -L ─►│   /<token>/*.nii.gz      :8174  │
└──────────────────────────────┘            └─────────────────────────────────┘
```

| step | where | command |
|---|---|---|
| 1. serve | remote | `python3 tools/serve_data.py data/isles24` |
| 2. tunnel | local | `ssh -N -L 8174:localhost:8174 user@remote` |
| 3. view | local | `./build.sh && python3 -m http.server 8173 --directory web` |
| 4. open | local | `http://localhost:8173/?data=http://localhost:8174/` |

On a cluster, run the server inside a job on a compute node and tunnel through the login node:

| step | where | command |
|---|---|---|
| 1. serve | cluster | `sbatch -A <account> --qos=<qos> tools/slurm/serve_data.sbatch` |
| 2. read the log | cluster | `logs/bucket-serve-data-*.out` prints the node, the tunnel and the URL |
| 3. tunnel | local | `ssh -N -L 8174:<node>:8174 user@login-host` |
| 4. open | local | the printed `http://localhost:8173/?data=http://localhost:8174/<token>/` |

| detail | |
|---|---|
| default bind | `127.0.0.1` (only the tunnel can reach it) |
| `--bind 0.0.0.0` | needed on a compute node; adds a random path token so others on the network can't browse |
| served | only `.nii` / `.nii.gz` under the folder, plus `scans.json`; no directory listing |
| 4D series | perfusion (CTP) is skipped; `--include-4d` lists it |
| loading | each scan is fetched whole, so a 60 MB CTA takes a few seconds over a home connection |

## Layout

| path | what |
|---|---|
| `crate/` | Rust core (`lib.rs` is the JS API) |
| `web/` | page, JS shell, styles, font |
| `web/pkg/` | build output (ignored) |
| `web/data/` | demo dataset (4 scans + label maps) |
| `web/labels/` | label table, MMA polylines |
| `tools/` | ISLES'24 fetch / download, remote data server |
| `tools/m1/` | labelling scripts and annotations |
| `tools/mma/` | MMA tree tracer (Rust library + CLI, also built into the viewer) |
| `tools/slurm/` | Slurm jobs: download array, data server, MMA tracing |
| `data/` | full datasets (ignored) |
| `docs/` | README images (WebP) |

## Credits

| | |
|---|---|
| demo scans and README images | ISLES'24, CC BY-NC-SA 4.0 |
| typeface | Obel Mono, SIL OFL 1.1 (`web/fonts/OFL.txt`) |
