# bucket

CT volume viewer in the browser. Rust → WebAssembly core, WebGL2 ray marching, thin JS shell.

![orbit with slice scrubbing](docs/demo.webp)

## Quick start

```sh
./build.sh                                   # crate/ → web/pkg/
python3 -m http.server 8173 --directory web  # http://localhost:8173
```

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
| 3D view | move | scrub slice |
| | click / `space` | pin slice |
| | drag | orbit |
| | shift-drag | pan |
| | wheel | zoom |
| | double-click / `R` | reset view |
| ruler | drag | select slice |
| slice view | wheel / `↑ ↓` | step slice (shift ×10) |
| | drag | window / level |
| | hover | read HU |
| anywhere | `H` | help overlay |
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

### More scans

`tools/fetch_isles.py` pulls single subjects out of the 99 GB archive with HTTP range requests:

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

## Layout

| path | what |
|---|---|
| `crate/` | Rust core (`lib.rs` is the JS API) |
| `web/` | page, JS shell, styles, font |
| `web/pkg/` | build output (ignored) |
| `web/data/` | demo dataset (4 scans) |
| `tools/` | ISLES'24 fetcher |
| `docs/` | README images (WebP) |

## Credits

| | |
|---|---|
| demo scans and README images | ISLES'24, CC BY-NC-SA 4.0 |
| typeface | Obel Mono, SIL OFL 1.1 (`web/fonts/OFL.txt`) |
