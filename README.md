# bucket

CT volume viewer. Rust → WebAssembly core (NIfTI decoding, reorientation,
empty-space grid, WebGL2 ray marcher), thin JS shell.

```sh
./build.sh                                   # crate/ → web/pkg/
python3 -m http.server 8173 --directory web  # http://localhost:8173
```

## Data

`tools/fetch_isles.py` pulls individual scans out of the 99 GB
[ISLES'24](https://zenodo.org/records/17652035) archive over HTTP range
requests, without downloading the whole thing. Cost depends on where a subject
sits inside its solid block; `--list` shows it first.

```sh
python3 tools/fetch_isles.py --list 188 189
python3 tools/fetch_isles.py 188 189         # → web/data/, then add to web/scans.json
```

Any `.nii` / `.nii.gz` can also be dropped onto the page.

## Controls

| | |
|---|---|
| 3D view | move: scrub slice · click: pin · drag: orbit · shift-drag: pan · wheel: zoom · double-click: reset |
| ruler | drag: select slice |
| slice view | wheel: step · drag: window/level · hover: HU |
| keys | ↑ ↓ step (shift ×10) · space pin · Z Y X slice axis · F flip shown side · C cap · R reset · 1–5 preset · H help |

## Credits

Scans: ISLES'24 (CC BY-NC-SA 4.0), not committed. Typeface: Obel Mono (SIL OFL 1.1, `web/fonts/OFL.txt`).
