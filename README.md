# bucket

Head CT viewer in the browser. It labels the motor cortex and 50 more brain structures with a
neural network, traces the middle meningeal artery, and measures how close the two come, all
on your own machine: Rust → WebAssembly core, WebGL2 ray marching, thin JS shell.

**Try it: <https://thepiglab.github.io/bucket/>**

| | |
|---|---|
| the networks, in every size | [PIGMENT-101](https://huggingface.co/mkieffer/pigment-101) · [PIGMENT-33](https://huggingface.co/mkieffer/pigment-33) |
| how they were trained | [thepiglab/pigment](https://github.com/thepiglab/pigment) |
| the artery measurement on 11,736 public scans | [artery atlas](https://huggingface.co/datasets/mkieffer/pigment-mma-m1-atlas) |
| all of it in one place | [PIGMENT collection](https://huggingface.co/collections/mkieffer/pigment-head-ct-parcellation-and-mma-m1-atlas-6b15cecfb7a2319cda537779) |

![orbit with slice scrubbing, whole-brain labels on](docs/demo.webp)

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

![mip, bone, surface, vessels, shell](docs/presets.webp)

| key | preset | shows |
|---|---|---|
| `1` | mip | maximum intensity projection (the default) |
| `2` | bone | bone only |
| `3` | surface | skin, then bone |
| `4` | vessels | contrast-filled vessels (CTA) |
| `5` | shell | faint skin over bone |

## Slice axes

![axial, coronal, sagittal](docs/axes.webp)

| key | axis | cut |
|---|---|---|
| `Z` | axial | top / bottom |
| `Y` | coronal | front / back |
| `X` | sagittal | left / right |

`F` flips which half is kept · `C` toggles the cap (raw slice painted on the cut face).

## Layouts

![2 × 2 layout: 3D, axial, sagittal and coronal, with the crosshair dragged through the head](docs/layout.webp)

`single` (the default) shows the 3D view and one slice, side by side at the same size, with the slice fitted to the head. `2×2` (key `L`) is the layout of a clinical
workstation: 3D top left, axial top right, sagittal bottom left, coronal bottom right, all on black.
The three planes are drawn at one scale, fitted to the head rather than to the scanned box, so a
structure has the same size in each. Axial sits above coronal and sagittal beside coronal, which
makes the crosshair lines run straight through from one pane to the next.

The planes share one crosshair. Each plane has a colour (axial red, coronal green, sagittal blue),
and a line of that colour in another pane shows where that plane cuts it. One plane is the main one,
marked `cuts 3d` next to its name: it cuts the 3D view, and it is the one that zooms and shows the artery marks.

Drag the crosshair by its middle to move both lines, or by one line to move that plane; a click puts
it under the cursor. Anywhere else a drag is window / level, as in the single layout.

## Phones and tablets

The page also works by touch. Held sideways, a phone shows 3D and slice side by side; held
upright, the two views stack and the slice ruler runs down the right edge. The header is one
line you swipe, and the tools panel and the legend fold behind a tab. The slice pane has an
`axis` button at the bottom right, across from `legend`: a tap steps axial, coronal, sagittal. A phone starts on
the non-contrast scan, which has a fifth of the slices.

| where | gesture | does |
|---|---|---|
| 3D view | drag / pinch / two fingers | orbit / zoom / pan |
| slice | drag up or down | step through the slices |
| | pinch / two fingers | zoom / pan |
| either | long press | measuring dot (a second long press sets the distance) |
| | double-tap | reset the view / the zoom |
| ruler | drag | pick the slice |
| legend | tap a row | keep that label drawn; tap more rows to add them, tap one again to drop it; with none kept, all are drawn |
| axis | tap | next slice axis: axial, coronal, sagittal |
| 2 × 2 | tap / drag the crosshair's middle | put the crosshair there / move it |

Window / level by touch is the `window` list in the header.

## Measuring

![A hand measurement across the head and the closest artery-to-cortex spot, both in gold](docs/measure.webp)

Right-click places a yellow dot; a dashed line then follows the cursor with the distance so far, and a
second right-click sets it. Dots sit on the slice they were placed on, so a measurement can span slices
or planes, and it shows in every view. `esc` clears them. The `routes` page of the tools panel finds
the closest approach of the traced artery to the motor cortex ([below](#measuring-the-artery-to-the-motor-cortex)).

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
| | hover | read HU and the label name; the structure under the cursor stands alone, as when its legend row is hovered |
| | click | keep the structure under the cursor shown; click others to add them, click a kept one to drop it; with none kept (or esc), everything is back |
| | ctrl-wheel / pinch | zoom |
| | shift-drag | pan when zoomed |
| | double-click | reset zoom |
| slice view, cut face in 3D | right-click | place a yellow dot; a dashed line then follows the cursor with the distance so far, and a second right-click sets it. Dots can be on different slices |
| | `esc` / `backspace` | clear the dots |
| anywhere | `L` / `layout` | 2 × 2 layout: axial, sagittal and coronal next to the 3D view |
| 2 × 2 layout | drag in a plane | window / level, as in the single layout |
| | drag the crosshair | its middle moves both lines, one line moves just that plane |
| | click in a plane | put the crosshair there: the other two planes go to that spot |
| | wheel over a plane | step that plane |
| | right-click, hover | measuring dots and the HU readout work in every plane |
| | click a plane's name / double-click it | make it the main plane |
| anywhere | `H` | help overlay |
| | `M` | cycle labels: MMA only / whole brain only / M1 classical only / all / off |
| tools panel | dot | show / hide that tool's result |
| | `trace` / `find` | run that tool; a tick appears on the row, hover it for the result and the time |
| | `show` `all` / `eloquent` under the whole brain row | every structure the network found, or only the ones surgery steers around |
| | `model` `33` / `101` under the whole brain row | which network labels the brain; a click on the other one runs it |
| legend | hover / click | draw only that label / keep it drawn: more clicks add labels, a click on a kept one drops it, esc drops all |
| | `segment` / `routes` at the top | the panel's two pages: run the tools, or see where the artery comes nearest the motor cortex. On `routes` only the artery and the motor cortex are drawn |
| routes page | `measure` | the artery branches nearest the motor cortex: runs what is missing, then goes to the tightest spot |
| | `to` `whole brain` / `classical` | which motor cortex result to measure to |
| | `nearest` `1` `3` `5` `10` | how many branches to list per side |
| | click a row | go to that spot and draw only it, with the way along the artery to it; more clicks add rows, a click on a picked one drops it, none picked shows all |
| | hover a row | preview the way to that spot |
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

The demo scans carry anatomical labels, drawn in both views with a legend; `M` cycles through MMA only, each motor cortex result only, all, and off; the dots in the tools panel show or hide one result. Hovering a legend row draws only that label (a swatch, only that side); a click keeps it drawn, more clicks add labels to the kept set, a click on a kept one drops it, and with none kept (or after esc) all are drawn again. In the 2 × 2 layout the `legend` button in the main plane folds and opens it; it starts open, except on a small screen.

| id | structure | colour | scans | how |
|---|---|---|---|---|
| 1 / 2 | middle meningeal artery, L / R | cyan | all four | one connected tree per side, traced automatically on the CTA by `tools/mma` (grooves on the inner table), drawn as a 1 mm tube; copied to the NCCT by registration |
| 3 / 4 | precentral gyrus (M1), L / R | pink / violet | all four | the whole-brain network (`m1-seg --whole-brain`), stored with the scan |
| 5 / 6 | MMA groove / bony canal, L / R | green | all four | bony canal near the pterion, plus a thin inner-table strip along the traced lines |
| 7 / 8 | M1 by the classical method, L / R | orange / blue | after a run in the viewer | `find` on the `m1 · classical` row |
| 9 / 10 | M1 where network and classical agree, L / R | white | after both runs | set by the viewer |
| 11 to 38 | 15 more brain structures (list below), L / R | one hue per structure | all four | the same network run that finds M1, stored with the scan; `find` on the `whole brain` row runs it again in the browser |
| 39 to 134 | the 50 structures of the finer network (second list below), L / R | one hue per structure | all four | the finer network's run, stored with the scan and shown first; `model` under the `whole brain` row switches between the two stored results without a run |

![The labelled brain turning, then single structures picked out from the legend](docs/brain.webp)

There are two whole-brain networks, the same size (9.5 M weights, 19 MB) and the same speed.
The `model` line under the `whole brain` row lists both, the one in use in white; a click on the other shows its result (stored with the demo scans; on your own scan it runs once):

- `33` (PIGMENT-33, 33 classes): M1 and the 15 structures in the first table.
- `101` (PIGMENT-101, the default, 101 classes): M1 and the 50 structures in the second table. It splits what
  `33` lumps together: every cortical gyrus of the Desikan-Killiany atlas, each deep nucleus,
  the four ventricles, and the brainstem apart from the cerebellum.

Both are the browser-size members of larger families; the other sizes are on the model cards.

| network | file | Dice, motor cortex | Dice, all structures | model card |
|---|---|---|---|---|
| `101` | `web/models/pigment101_v2_wasm_f16.bin` | 0.85 | 0.72 (100 structures) | [PIGMENT-101](https://huggingface.co/mkieffer/pigment-101) |
| `33` | `web/models/pigment33_v2_wasm_f16.bin` | 0.86 | 0.77 (32 structures) | [PIGMENT-33](https://huggingface.co/mkieffer/pigment-33) |

Dice is on 142 held-out scans, against labels made automatically from each patient's MRI.

![The same brain with the 33-class labels](docs/brain33.webp)

The `33` result on the same scan.

Each network labels the whole brain in one run, left and right separately except where noted.
The names in the first column are the ones in the legend.

Structures labelled by `33`:

| legend | ids (L / R) | what it is |
|---|---|---|
| M1 | 3 / 4 | Precentral gyrus, the primary motor cortex. It sends the commands for voluntary movement of the opposite side of the body. |
| S1 | 11 / 12 | Postcentral gyrus, the primary somatosensory cortex, just behind M1. It receives touch, position and pain from the opposite side. |
| SMA | 13 / 14 | Superior frontal gyrus, including the supplementary motor area. Plans and starts movements; injury can leave a temporary weakness or loss of speech. |
| Paracentral | 15 / 16 | Paracentral lobule on the inner face of the hemisphere. The motor and sensory areas for the leg and foot. |
| cMFG | 17 / 18 | Caudal middle frontal gyrus, the premotor cortex in front of M1. Prepares movements and holds the frontal eye field. |
| Broca | 19 / 20 | Inferior frontal gyrus, pars opercularis and triangularis. On the language-dominant side (usually the left) this is Broca's area, which produces speech; the right side is labelled as its homologue. |
| Wernicke | 21 / 22 | Inferior parietal lobule with the superior temporal gyrus. On the dominant side this holds Wernicke's area, which understands language; the right side is its homologue. |
| SPL | 23 / 24 | Superior parietal lobule with the precuneus. Combines vision and touch to know where the body and things around it are. |
| Insula | 25 / 26 | Insular cortex, folded deep inside the lateral sulcus. Involved in taste, inner body sensations and speech planning. |
| Frontal | 27 / 28 | The rest of the frontal cortex, mostly the prefrontal lobe. Planning, judgement and behaviour. |
| Temp/Occ | 29 / 30 | Temporal and occipital cortex, one class. Hearing, memory and object recognition in the temporal lobe; vision in the occipital lobe. |
| Deep GM | 31 / 32 | Deep grey matter: thalamus, basal ganglia and hippocampus. Relays for sensation and movement, and memory. |
| Lat Vent | 33 / 34 | Lateral ventricle, the fluid-filled cavity inside each hemisphere. A landmark, not brain tissue. |
| White Matter | 35 / 36 | Cerebral white matter, the fibre tracts that connect the cortical areas. |
| CSF | 37 | Cerebrospinal fluid around the brain plus the 3rd and 4th ventricles, one label for both sides. |
| Brainstem/Cb | 38 | Brainstem and cerebellum, one label. Breathing, alertness and the cranial nerves; the cerebellum coordinates movement. |

Structures labelled by `101`, in legend order. The third column is the `33` structure that
holds the same tissue. The right-hand id is missing where one label covers both sides.

| legend (`101`) | ids (L / R) | in `33` it is part of | what it is |
|---|---|---|---|
| M1 | 3 / 4 | M1 | Precentral gyrus, the primary motor cortex. |
| S1 | 39 / 40 | S1 | Postcentral gyrus, the primary somatosensory cortex. |
| Paracentral | 101 / 102 | Paracentral | Motor and sensory areas for the leg and foot, on the inner face of the hemisphere. |
| Sup frontal | 119 / 120 | SMA | Superior frontal gyrus, including the supplementary motor area. |
| Caud mid frontal | 75 / 76 | cMFG | Premotor cortex in front of M1, with the frontal eye field. |
| Pars operc | 103 / 104 | Broca | Back part of Broca's area on the dominant side: speech production. |
| Pars triang | 107 / 108 | Broca | Front part of Broca's area on the dominant side. |
| Pars orbit | 105 / 106 | Frontal | Lowest part of the inferior frontal gyrus; language meaning. |
| Rost mid frontal | 117 / 118 | Frontal | Dorsolateral prefrontal cortex: working memory and planning. |
| Lat orbitofrontal | 91 / 92 | Frontal | Underside of the frontal lobe, outer part: weighing reward and punishment. |
| Med orbitofrontal | 95 / 96 | Frontal | Underside of the frontal lobe, inner part: value and decision making. |
| Frontal pole | 127 / 128 | Frontal | Front tip of the frontal lobe: long-range planning. |
| Supramarginal | 125 / 126 | Wernicke | Around the end of the lateral sulcus: speech sounds and touch. |
| Inf parietal | 83 / 84 | Wernicke | Mostly the angular gyrus: reading, numbers and attention. |
| Sup parietal | 121 / 122 | SPL | Combines vision and touch to guide reaching. |
| Precuneus | 113 / 114 | SPL | Inner face of the parietal lobe: spatial imagery and self-awareness. |
| Sup temporal | 123 / 124 | Wernicke | Holds the auditory association cortex and, at the back on the dominant side, Wernicke's area. |
| Heschl | 131 / 132 | Temp/Occ | Transverse temporal gyrus, the primary auditory cortex. |
| Banks STS | 71 / 72 | Temp/Occ | Banks of the superior temporal sulcus: voices, faces and gaze. |
| Mid temporal | 97 / 98 | Temp/Occ | Word meaning and visual motion. |
| Inf temporal | 85 / 86 | Temp/Occ | Recognising objects. |
| Fusiform | 81 / 82 | Temp/Occ | Underside of the temporal lobe: faces and written words. |
| Temporal pole | 129 / 130 | Temp/Occ | Front tip of the temporal lobe: names and social knowledge. |
| Entorhinal | 79 / 80 | Temp/Occ | Gateway between the cortex and the hippocampus; memory. |
| Parahippocampal | 99 / 100 | Temp/Occ | Around the hippocampus: memory for places and scenes. |
| V1 | 109 / 110 | Temp/Occ | Pericalcarine cortex, the primary visual cortex. |
| Cuneus | 77 / 78 | Temp/Occ | Above the calcarine sulcus: the lower half of the visual field. |
| Lingual | 93 / 94 | Temp/Occ | Below the calcarine sulcus: the upper half of the visual field. |
| Lat occipital | 89 / 90 | Temp/Occ | Outer face of the occipital lobe: shapes and objects. |
| Rost ant cingulate | 115 / 116 | Frontal | Front of the cingulate gyrus: emotion and mood. |
| Caud ant cingulate | 73 / 74 | Frontal | Middle of the cingulate gyrus: effort, conflict and pain. |
| Post cingulate | 111 / 112 | Frontal | Back of the cingulate gyrus, a hub of the resting brain. |
| Isthmus cingulate | 87 / 88 | Frontal | Narrow strip joining the cingulate to the parahippocampal gyrus. |
| Insula | 133 / 134 | Insula | Cortex folded inside the lateral sulcus: taste, inner body sensations, speech planning. |
| Thalamus | 48 / 49 | Deep GM | Relay for nearly all sensation and for movement loops. |
| Caudate | 50 / 51 | Deep GM | Basal ganglia: choosing and learning actions. |
| Putamen | 52 / 53 | Deep GM | Basal ganglia: the motor part of the striatum. |
| Pallidum | 54 / 55 | Deep GM | Globus pallidus, the output of the basal ganglia. |
| Hippocampus | 56 / 57 | Deep GM | Forms new memories. |
| Amygdala | 58 / 59 | Deep GM | Fear and emotional memory. |
| Accumbens | 60 / 61 | not labelled | Nucleus accumbens: reward and motivation. |
| Ventral DC | 62 / 63 | not labelled | Ventral diencephalon: hypothalamus, subthalamic nucleus and nearby nuclei. |
| Lat ventricle | 41 / 42 | Lat Vent | Fluid-filled cavity inside each hemisphere. |
| Temporal horn | 43 / 44 | Lat Vent | The lateral ventricle's extension into the temporal lobe. |
| 3rd ventricle | 45 | CSF | Midline cavity between the two thalami. |
| 4th ventricle | 46 | CSF | Cavity between the brainstem and the cerebellum. |
| Brainstem | 64 | Brainstem/Cb | Midbrain, pons and medulla: breathing, alertness, cranial nerves. |
| Cerebellum | 67 / 68 | Brainstem/Cb | Cerebellar cortex: coordination and balance. |
| Cerebellar WM | 65 / 66 | Brainstem/Cb | White matter and deep nuclei of the cerebellum. |
| White matter | 69 / 70 | White Matter | Cerebral white matter, the fibre tracts between cortical areas. |
| CSF | 47 | CSF | Fluid in the subarachnoid space around the brain. |

The `whole brain` row in the tools panel runs the network; its dot shows or hides the result (M1 included).
The `show` line under it picks between two sets, again with the one in use in white:

- `all`: every structure in the table.
- `eloquent`: M1, S1, SMA, paracentral lobule, cMFG, Broca, Wernicke, insula, deep grey matter and
  the lateral ventricles.

"Eloquent cortex" is the neurosurgical term for brain where an injury leaves an obvious deficit:
movement, sensation, language and vision (the Spetzler–Martin grading of brain AVMs uses it, for
example). Our set is close to that, not the same: the lateral ventricles are in it as a landmark,
not because they are eloquent, and the visual cortex and brainstem are left out because the network
lumps them into larger classes (Temp/Occ, Brainstem/Cb) that are mostly not eloquent.
With `101` those are separate, so its `eloquent` set adds the primary visual cortex (V1), the
primary auditory cortex (Heschl) and the brainstem, and keeps each deep nucleus and both parts
of the lateral ventricle.

![Hovering a structure in the slice leaves it alone in every view](docs/hover.webp)

Hovering a structure in a plane shows only it and a click keeps it. Click more structures to see several; click a kept one to drop it, and with none kept all are back.

White matter and the fluid around the brain wrap everything else, so they are drawn on cut
surfaces only (the slices and the cap of the 3D cut), not inside the 3D volume, and they come
last in the legend. Hover or click their legend row to see them in 3D as well. With `101` the
cerebellar white matter is treated the same way, and the legend, some fifty rows, scrolls.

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

Click `trace` in the tools panel and the viewer traces the artery on the loaded scan (about 4 s for this one).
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
| in the browser | load or drop a scan, click `trace` in the tools panel | lines on the scan |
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

### Finding the motor cortex

Click `find` in the tools panel and the viewer marks the precentral gyrus (primary motor cortex, M1) of the loaded
scan on both sides, next to the MMA trace. It works on non-contrast CT and on CT angiography,
and runs in the browser like the tracer (2.5 to 4.5 s).

```
 CT volume
    │  skull → box hung from the top of the head, resampled to 128 × 160 × 96 (~1.15 mm)
    ▼
 3D U-Net           M1 and S1, left and right (S1 only keeps the two gyri apart)
    │  probabilities back on the scan's own grid
    ▼
 tissue gate        sulcal CSF, old infarct cavities, bone and bright vessels drop out
    │
    ▼
 label ids 3 / 4 (M1 left / right) on the scan's grid
```

There is no manual M1 annotation behind it. The network learned from MRI: every ISLES'24
subject has a follow-up MRI registered to the CT, FreeSurfer SynthSeg parcellates that MRI
(DWI and ADC separately), and the two results' precentral and postcentral gyri (cortex plus
the white matter core of the gyrus) become the CT's training target. Nobody with anatomical
training has reviewed the masks, so the numbers below say how well the network reproduces
that teacher, not how well it finds the true gyrus. As a second opinion, SynthSeg was also run
on the CT scans themselves; the network never saw those labels.

| run | command | output |
|---|---|---|
| in the browser | load or drop a scan, click `find` in the tools panel | label ids 3 / 4 on the scan, volumes on its row in the panel |
| scans on disk | `cd tools/mma && cargo run --release --bin m1-seg -- --weights ../../web/models/pigment33_v2_wasm_f16.bin --out-dir out <scan>.nii.gz ...` | `out/<scan>_m1_seg.nii.gz` (3 = left, 4 = right); add `--whole-brain` for the other structures (ids 11 to 38; with `pigment101_v2_wasm_f16.bin`, ids 11 to 106, which the viewer shifts to 39 to 134) |

How well it reproduces the teacher. Every one of the 298 ISLES'24 scans (149 subjects) was scored
by a network trained without that subject (five folds, same recipe as the shipped network),
through the Rust runtime, on the scan's own grid:

| held out | NCCT | CTA |
|---|---|---|
| Dice against the MRI teacher, mean / median / 10th percentile | 0.82 / 0.83 / 0.75 | 0.81 / 0.82 / 0.73 |
| mean distance between the two surfaces | 1.3 mm | 1.3 mm |
| 95th percentile of that distance | 4.3 mm | 4.4 mm |
| distance between the two centres | 1.9 mm | 1.9 mm |
| share of the mask inside the teacher's S1 | 2.7 % | 3.0 % |
| scans below Dice 0.70 | 13 of 298, lowest 0.50 | |
| NCCT mask against CTA mask of the same subject, Dice | 0.90 | |
| Dice against the second opinion (SynthSeg on the NCCT, never used in training; 147 subjects) | 0.82 | 0.80 |
| for scale: the teacher's two MRI inputs against each other, Dice | 0.87 | |
| for scale: the MRI teacher against the second opinion, Dice | 0.80 | |

The network agrees with the second opinion at least as well as its own teacher does: it has
averaged out part of the teacher's noise (the MRI is registered to the CT, not always well)
rather than copied it.

The shipped network was trained on all subjects but the two demo subjects; on their four scans
it reaches Dice 0.87 and a surface distance of 0.8 mm. A scan takes 2.5 to 4.5 s in the browser
and 0.6 to 2 s with `m1-seg` (reading the file included). The network has 2.8 M weights (5.7 MB as 16-bit floats).

The numbers in this section are for that M1-only network. The network the viewer ships now
(`web/models/pigment33_v2_wasm_f16.bin`, 9.5 M weights, 19 MB) is a later one that labels 15 more
structures in the same run (see [Labels](#labels)); its M1 goes through the same full-resolution
refinement, and a scan takes 6 to 11 s in the browser. The 101-class network
(`web/models/pigment101_v2_wasm_f16.bin`) has the same layers with a wider last one. Their
training code is in [thepiglab/pigment](https://github.com/thepiglab/pigment) and their
held-out numbers are in the table under [Labels](#labels) and on the model cards.

| check | result |
|---|---|
| Rust against PyTorch running the same weight file, 16 scans | largest difference in a probability 1e-5, no voxel changes side |
| box, Rust against Python, all 298 scans, each with its own NIfTI reader | at most 0.06 mm apart (0.0 mm when both are given the same matrix) |
| 16-bit weight file against the 32-bit checkpoint | 5 to 12 of the 30,000 to 40,000 mask voxels of a scan differ |

What was tried on the way, each measured on the held-out scans of all 149 subjects:

| change | effect | kept |
|---|---|---|
| lower end of the tissue gate follows the scan's contrast level (16 HU minus a third of the contrast shift, was 16 HU) | CTA: Dice 0.80 → 0.81, the old bound cut unenhanced white matter; NCCT unchanged; NCCT mask against CTA mask 0.89 → 0.90 | yes |
| wider rotations in training (20° pitch and roll, 25° yaw; were 20° / 12° / 15°) and elastic deformation | head rolled 20°: +0.007; head turned 25°: +0.014; upright: +0.002, which is within the noise | yes |
| held-out predictions blended into the target (retrain step 5) | +0.010 against the MRI teacher, +0.006 against the second opinion | yes |
| SynthSeg on the CT scans as third and fourth teacher | against the MRI teacher −0.005, against the CT labels it was trained on +0.012 to +0.019: the network learns that teacher's mistakes, which depend on the same image | no |
| averaging with the mirrored scan at run time | +0.002, for twice the time | no (`m1-seg --tta`) |

The box is hung from the top of the space inside the skull, which is found slice by slice as
the soft tissue inside a closed ring of bone:

| the ring of a slice | what happens |
|---|---|
| closed at 450 HU | used as it is |
| open, but closed at 350 or 250 HU (faint bone, thick slices) | that slice is filled at the lower threshold |
| open at every threshold (the image cuts the skull off, a burr hole) | bridged from the slices above and below, up to 20 mm |
| still open | the box is measured on the closed part above it |
| closed space starts > 30 mm under the top of the bone, or holds < 150 cm³ | refused: `the inside of the skull was not found` (a missing bone flap, or not a head CT) |

A scan that stops below the top of the head gets a box all the same, and the status line says
that the upper strip cannot be on it.

| retrain | command |
|---|---|
| 1. teacher labels (GPU, FreeSurfer) | `sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --array=0-3 tools/slurm/m1_teacher.sbatch` |
| 2. training set (CPU) | `python3 tools/m1/prepare_m1_dataset.py --workers 24` |
| 3. five folds (GPU) | `export TAG=cv ARGS="--save-val-probs data/m1_oof/cv"; sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --array=0-4 --export=ALL tools/slurm/m1_train.sbatch` |
| 4. check a fold (CPU) | `TAG=cv-f0 sbatch -A <account> --qos=<qos> --export=ALL tools/slurm/m1_eval.sbatch` |
| 5. final network (GPU) | `export TAG=final ARGS="--train-all --epochs 600 --soft-dir data/m1_oof/cv"; sbatch -A <account> --qos=<qos> --partition=<gpu partition> --gpus=1 --export=ALL tools/slurm/m1_train.sbatch` |
| 6. ship | copy `data/m1_runs/final/m1_unet3d_f16.bin` to `web/models/`, `./build.sh` |
| second opinion: SynthSeg on the CT (CPU) | `export SOURCE=ct NUM_SHARDS=16 CHUNK=6; sbatch -A <account> --qos=<qos> --mem=48G --array=0-15 --export=ALL tools/slurm/m1_teacher.sbatch`, then step 4 with `EVAL_ARGS="--teacher-dir data/m1_synthseg/isles24_ct --teacher-weight cta=0"` |

Step 3 trains five networks, each on four fifths of the subjects, and saves what each one
predicts for the subjects it never saw. Step 5 trains the shipped network on all subjects
(the two demo subjects stay out) against a blend of the teacher and those held-out
predictions, which averages out part of the teacher's noise: held out, it raises Dice against
the MRI teacher by 0.010 and against the second opinion by 0.006. That check is slightly
generous, because the five networks of step 3 have seen the subjects that a fold of the check
holds out. One fold was therefore repeated with helper networks that had not: +0.004 instead of
that fold's +0.013 against the MRI teacher, +0.006 instead of +0.013 against the second
opinion. The helpers were also trained on a quarter fewer subjects, which explains most of the
gap; the best estimate of what the leak adds to the held-out Dice above is 0.004. A fold takes
about half an hour on one GPU and the final network about an hour.

| script (`tools/m1/`) | does |
|---|---|
| `prepare_m1_dataset.py` | box, input grid and teacher target for every scan |
| `train_m1_unet.py` | training, cross-validation (`--fold`), FP16 export; all augmentation on the GPU |
| `check_parity.py` | Rust runtime against PyTorch running the same exported file |
| `test_box_leaks.py` | the box on a scan with simulated faint bone, a burr hole and missing bone flaps |
| `eval_m1_native.py` | Dice and surface distance against the teacher (the MRI one, or the CT one) on the scan's own grid, picture sheets |
| `qc_montage.py`, `surface_view.py` | pictures: slices through the strip; the brain surface seen from above |

The same Rust code (`tools/mma/src/m1.rs`) runs natively as `m1-seg` and as WASM inside the viewer;
the network is a list of operations stored in the weight file, interpreted the same way by
PyTorch and by Rust.

What it cannot do, and where it fails:

- Nobody with anatomical training has checked the masks or the teachers. The second opinion
  (SynthSeg on the CT itself) settles some of the disagreements: on sub-stroke0143 and 0140 the
  MRI teacher's outline runs into the skull (the MRI is badly registered) and the network sits
  on the second opinion's strip (Dice 0.8). On sub-stroke0052, the worst scan (Dice 0.5), the
  MRI teacher and the second opinion both put the upper strip one gyrus behind the network's,
  on both sides: there the network is probably wrong.
- Other low scans: 0028 (head turned about 30°), 0013 (wide ventricles; no two teachers agree),
  0107 (ragged teacher outlines against a smooth mask).
- The hand-drawn M1 label of sub-stroke0189 in `web/data` lies one gyrus behind the network's
  mask; the MRI teacher and the second opinion both side with the network (Dice 0.86 and 0.83).
- All training scans are admission scans of adult stroke patients (ISLES'24). Children,
  tumours, bleeds that shift the brain and scans after surgery are untested.
- A missing bone flap is refused, not segmented. A defect of 2 to 4 cm, or an image that cuts
  the skull off, is bridged from the slices above and below or leaves the box measured on the
  closed part of the skull above it: on the 57 ISLES'24 scans where a ring had to be bridged
  the result is nearly as good as on the rest (Dice 0.805 against 0.813), and on a simulated
  3 cm defect the mask kept a Dice of 0.90 to 0.96 with the mask of the intact scan.
- The mask is a strip of tissue, not a surface: sulcal CSF is cut out at the scan's own
  resolution, which on 2 to 5 mm slices is coarse.

### Measuring the artery to the motor cortex

With a trace and a motor cortex result on screen, the `routes` page of the tools panel lists, for each
side, the branches of the artery that come nearest the motor cortex, nearest first (`nearest` sets how
many: 1, 3, 5 or 10). Listed spots sit on different branches and at least 4 mm apart, so they are real
alternatives and not neighbours on one twig. Each row gives, in mm, the gap to the cortex, the width of
the artery there (Ø) and the length of the way along the artery from the pterion to that spot. On this
page the other brain structures are put away: only the artery and the motor cortex are drawn.

`measure` runs whatever is missing (the trace, then the network) and goes to the tightest spot. Click a
row to go to that one: the slice moves there and only that spot is drawn, in gold, with the way along
the artery to it from where the artery enters the skull (the foramen spinosum when the trunk was
traced, else the pterion; a small cross marks the pterion). Click more rows to add them, a picked row
again to drop it; with none picked every listed spot shows as a line across its gap, the nearest of each
side inside a reticle. Hover a row for the branch name, the number of branchings on the way, the sharpest
turn and the narrowest width, and for how much of the artery runs within 5 and 10 mm of the cortex.

| | |
|---|---|
| what is measured | shortest straight line, in mm, from the traced artery centreline to any voxel of the motor cortex mask of the same side |
| how | cortex surface voxels in a bounding-volume tree, exact point-to-segment distance per artery piece (`tools/mma/src/distance.rs`); checked against brute force in a unit test |
| the way there | the traced branches joined into a graph, shortest path from the entry to each spot (`tools/mma/src/routing.rs`) |
| time | 0.2 s for the nearest branch of each side, 0.6 s for five and 1 s for ten in the browser (0188 CTA, 512 × 512 × 451); most of it is the width estimate at each spot |
| scans on disk | `cd tools/mma && cargo run --release --bin mma-m1-dist -- --scan <scan>.nii.gz --m1-weights ../../web/models/pigment33_v2_wasm_f16.bin --out dist.json` |

On the four demo scans the distances are 0.2 to 2.2 mm, about the size of a voxel and of the motor cortex
masks' own error (1.3 mm against the MRI reference), and the two methods disagree by up to 1.4 mm on
the same scan. Read them as "the artery runs on the bone right over this part of the cortex", and use the
length within 5 or 10 mm when comparing scans.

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
| `web/models/` | motor-cortex network weights (FP16) |
| `tools/m1/` | motor cortex: training set, training, checks; older labelling scripts and annotations |
| `tools/mma/` | MMA tree tracer and motor-cortex runtime (Rust library + CLIs, also built into the viewer) |
| `tools/slurm/` | Slurm jobs: download array, data server, MMA tracing, motor-cortex teacher / training / check |
| `data/` | full datasets (ignored) |
| `docs/` | README images (WebP) |

## Credits

| | |
|---|---|
| demo scans and README images | ISLES'24, CC BY-NC-SA 4.0 |
| typeface | Obel Mono, SIL OFL 1.1 (`web/fonts/OFL.txt`) |
