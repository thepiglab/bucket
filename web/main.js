import init, { Viewer } from "./pkg/ctview.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), canvas = $("gl"), v3 = $("v3"), v2 = $("v2");
const ruler = $("ruler"), mark = $("mark"), fill = $("fill");

// Touch screens (phone, tablet): fingers instead of wheel, hover and right-click. See the
// "touch" help list in index.html for the gestures. SMALL is a phone-sized window.
const TOUCH = matchMedia("(pointer: coarse)").matches;
const SMALL = () => matchMedia("(max-width: 900px), (max-height: 520px)").matches;
document.body.classList.toggle("touch", TOUCH);
const LONG_PRESS = 550; // ms a finger rests before it places a measuring dot
// distance between two fingers and their midpoint
const twoFingers = (pts) => { const [a, b] = [...pts.values()]; return { d: Math.hypot(a.x - b.x, a.y - b.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }; };

// 2D window presets: [level, width] in HU.
const WINDOWS = {
  brain: [40, 80],
  subdural: [75, 215],
  soft: [40, 400],
  angio: [200, 700],
  bone: [500, 2000],
};

// Slicing axes, indexed like the volume's x / y / z. `sides` names the low- and
// high-index halves; `edge` labels the slice view's borders.
const AXES = [
  { sides: ["left", "right"], edge: { l: "A", r: "P", t: "S", b: "I" } },
  { sides: ["posterior", "anterior"], edge: { l: "R", r: "L", t: "S", b: "I" } },
  { sides: ["inferior", "superior"], edge: { l: "R", r: "L", t: "A", b: "P" } },
];

await init();
// measuring by hand (see "measuring by hand" below); declared here because the panes'
// pointer handlers can fire while the rest of the page is still loading
let dotPending = null;      // first dot of a measurement not closed yet
let dotHover = null;        // where the second dot would land: under the cursor
const dotPairs = [];        // closed measurements: [a, b]
const viewer = new Viewer(canvas);
window.viewer = viewer; // for the console

// ---- 2 x 2 layout: the three planes and the 3D view, as on a clinical workstation ----
// The active plane keeps the full slice view (#v2: window drag, hover, measuring, labels) and
// cuts the 3D view. The other two get a plain pane each. All three share one crosshair:
// a coloured line in a pane marks where that colour's plane cuts it.
const PLANES = [{ name: "sagittal", color: "#5aa9ff" }, { name: "coronal", color: "#6cc24a" }, { name: "axial", color: "#f0604d" }];
const PLANE_AXES = [[1, 2], [0, 2], [0, 1]]; // screen-horizontal and vertical volume axis of each plane
const auxEl = PLANES.map(({ name, color }, a) => {
  const el = document.createElement("section");
  el.className = "aux";
  el.dataset.ax = a;
  el.style.setProperty("--pc", color);
  el.innerHTML = `<svg class="cross" aria-hidden="true"></svg><svg class="dots" aria-hidden="true"></svg>`
    + `<div class="c tl"><button class="pn" title="make this the main plane (or double-click the image)">${name}</button><output class="at"></output></div>`
    + `<output class="c br hu"></output>`
    + Object.entries(AXES[a].edge).map(([k, v]) => `<span class="o ${k}">${v}</span>`).join("");
  stage.insertBefore(el, $("progress"));
  el.querySelector(".pn").addEventListener("click", () => setAxis(a));
  return el;
});

// One set of pointer rules for every slice pane; `ax()` is the plane it shows. The main
// pane (#v2) can also zoom and pan.
//   one slice view:  drag = window / level, shift- or right-drag = pan
//   2 x 2 layout:    the same, plus: drag the crosshair (its middle moves both lines, one
//                    line moves that line), click = put the crosshair there
//   both:            wheel = step, right-click = measuring dot, hover = HU
function bindPane(el, ax, main) {
  const probe = (e) => {
    const r = el.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    return main ? viewer.probe(x, y) : viewer.aux_probe(ax(), x, y);
  };
  const hu = el.querySelector(".hu");
  // Which part of the crosshair is under the cursor: "both" (its middle), the volume axis
  // of the one line there, or null. Only in the 2 x 2 layout.
  const grab = (e) => {
    if (!state.quad || !state.n) return null;
    const at = [0, 1, 2].map((a) => viewer.slice_of(a));
    const q = main ? viewer.slice_point(...at) : viewer.aux_point(ax(), ...at);
    if (!q.length) return null;
    const r = el.getBoundingClientRect(), [hx, vx] = PLANE_AXES[ax()];
    const dx = Math.abs(e.clientX - r.left - q[0]), dy = Math.abs(e.clientY - r.top - q[1]);
    const [mid, line] = e.pointerType === "touch" ? [26, 13] : [14, 5]; // a finger is wider than a cursor
    return dx <= mid && dy <= mid ? "both" : dx <= line ? hx : dy <= line ? vx : null;
  };
  // move the grabbed part to the voxel under the cursor
  const pull = (e, part) => {
    const p = probe(e);
    if (!p.length) return;
    if (part === "both") moveCross(p, ax());
    else setPlaneSlice(part, p[part]);
  };
  let drag = null, turn = 0;
  // touch: one finger steps through the slices, two fingers zoom and pan, a long press
  // places a measuring dot
  const pts = new Map();
  let pinch = null, press = 0;
  const lift = (e) => { clearTimeout(press); pts.delete(e.pointerId); if (pts.size < 2) pinch = null; };
  el.addEventListener("pointerdown", (e) => {
    if (e.target.closest("button, #legend")) return;
    try { el.setPointerCapture(e.pointerId); } catch {}
    hu.textContent = ""; // the hover readout would go stale during a drag
    hoverLabel(null); // and so would the structure the hover left alone
    const touch = e.pointerType === "touch";
    if (touch) {
      clearTimeout(press);
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pts.size > 1) { drag = null; pinch = pts.size === 2 ? twoFingers(pts) : null; return; }
    }
    const other = e.button !== 0 || e.ctrlKey; // ctrl-click is the Mac right-click
    const part = other || e.shiftKey ? null : grab(e);
    const mode = part !== null ? "cross" : other || e.shiftKey ? "pan" : touch ? "slide" : "wl";
    // in the 2 x 2 layout a press that does not travel is a click (it places the crosshair)
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, mode, part, other, acc: 0, moved: !touch && !other && !state.quad };
    if (touch) press = setTimeout(() => {
      if (!drag || drag.moved) return;
      drag.fired = true;
      placeDot(probe(e));
      navigator.vibrate?.(8);
    }, LONG_PRESS);
  });
  el.addEventListener("pointermove", (e) => {
    if (pts.has(e.pointerId)) {
      pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && pts.size === 2) {
        const s = twoFingers(pts), r = el.getBoundingClientRect();
        if (main) {
          viewer.pan_slice(s.x - pinch.x, s.y - pinch.y);
          zoomSlice(s.d / Math.max(1, pinch.d), s.x - r.left, s.y - r.top);
        }
        pinch = s;
        return;
      }
    }
    if (drag && !e.buttons) drag = null; // button already released: let go
    if (drag) {
      // a right press only becomes a drag once it has travelled: a right-click places a dot
      // far: it travelled at some point, so it is no click even if it ends where it began
      drag.far ||= Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > CLICK_PX;
      drag.moved ||= drag.far;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved) return;
      clearTimeout(press);
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.mode === "cross") pull(e, drag.part);
      else if (drag.mode === "slide") {
        // a swipe over most of the pane runs through the whole stack; up = towards the top
        const n = state.dims[ax()], per = Math.max(1.5, Math.min(8, (0.7 * el.clientHeight) / Math.max(1, n)));
        drag.acc -= dy;
        const steps = Math.trunc(drag.acc / per);
        if (steps) { drag.acc -= steps * per; setPlaneSlice(ax(), viewer.slice_of(ax()) + steps); }
      } else if (drag.mode === "wl") {
        const gain = Math.max(1, state.width / 150);
        setWindow(state.level + dy * gain * 0.5, state.width + dx * gain);
      } else if (main) {
        viewer.pan_slice(dx, dy);
        invalidate();
      }
      return;
    }
    if (e.pointerType === "touch") return;
    const p = probe(e);
    const named = p[4] && state.labels && shown(p[4]) ? `${labelName(p[4])}\n` : "";
    hu.textContent = p.length ? `${named}x ${p[0]}  y ${p[1]}  z ${p[2]}\n${p[3]} HU` : "";
    hoverDot(p);
    // the structure under the cursor stands alone, as when its legend row is hovered
    // (not over the legend itself, and not while a click keeps another set)
    if (!e.target.closest("#legend")) hoverLabel(named ? p[4] : null);
    const part = grab(e);
    el.style.cursor = part === null ? "" : part === "both" ? "move" : part === PLANE_AXES[ax()][0] ? "ew-resize" : "ns-resize";
  });
  el.addEventListener("pointerup", (e) => {
    // right-click (no drag): a measuring dot on the voxel under the cursor
    lift(e);
    const still = drag && !drag.fired && !drag.far && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) <= CLICK_PX;
    if (still && drag.other) placeDot(probe(e));
    else if (still) {
      // a click keeps the structure under it shown, as a click on its legend row; more clicks add
      // others, a click on a kept one drops it. In 2 x 2 the click also moves the crosshair there
      const p = probe(e), id = p[4] && state.labels && shown(p[4]) ? p[4] : 0;
      if (id) { pinLegend([id]); revealRow(id); }
      if (state.quad && !e.shiftKey) moveCross(p, ax());
    }
    drag = null;
  });
  el.addEventListener("pointercancel", (e) => { lift(e); drag = null; });
  el.addEventListener("pointerleave", () => { hu.textContent = ""; hoverDot(null); hoverLabel(null); });
  el.addEventListener("contextmenu", (e) => e.preventDefault());
  el.addEventListener("dblclick", (e) => {
    if (e.target.closest("button")) return;
    if (!main) return setAxis(ax());
    viewer.reset_slice_view();
    readout();
    invalidate();
  });
  el.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (e.ctrlKey || e.metaKey) {
      if (!main) return;
      const r = el.getBoundingClientRect();
      zoomSlice(Math.exp(-e.deltaY * (e.deltaMode ? 30 : 1) * 0.01), e.clientX - r.left, e.clientY - r.top);
      return;
    }
    turn -= e.deltaY * (e.deltaMode ? 30 : 1);
    const steps = Math.trunc(turn / 50);
    if (steps) { turn -= steps * 50; setPlaneSlice(ax(), viewer.slice_of(ax()) + steps); }
  }, { passive: false });
}
auxEl.forEach((el, a) => bindPane(el, () => a, false));
bindPane(v2, () => state.axis, true);

function setPlaneSlice(a, k) {
  if (a === state.axis) return setSlice(k, true);
  viewer.set_slice_of(a, Math.round(k));
  invalidate();
}
// Put the crosshair on a voxel: every plane but the one clicked in moves to it.
function moveCross(p, from) {
  if (!p?.length || !state.n) return;
  for (let a = 0; a < 3; a++) if (a !== from) setPlaneSlice(a, p[a]);
}
function placeCross() {
  const at = state.n ? [0, 1, 2].map((a) => viewer.slice_of(a)) : null;
  for (let a = 0; a < 3; a++) {
    const main = a === state.axis, box = main ? v2 : auxEl[a];
    const svg = main ? $("cross") : box.querySelector(".cross");
    const q = state.quad && at ? (main ? viewer.slice_point(...at) : viewer.aux_point(a, ...at)) : [];
    if (!q.length) { if (svg.childNodes.length) svg.replaceChildren(); continue; }
    const [hx, vx] = PLANE_AXES[a], w = box.clientWidth, h = box.clientHeight, gap = 12;
    const line = (x1, y1, x2, y2, of) => svgEl("line", { x1, y1, x2, y2, stroke: PLANES[of].color });
    svg.replaceChildren(
      line(q[0], 0, q[0], q[1] - gap, hx), line(q[0], q[1] + gap, q[0], h, hx),
      line(0, q[1], q[0] - gap, q[1], vx), line(q[0] + gap, q[1], w, q[1], vx),
    );
    if (!main) box.querySelector(".at").textContent = `${at[a] + 1} / ${state.dims[a]}\n${"xyz"[a]} ${((at[a] + 0.5) * state.spacing[a]).toFixed(1)} mm`;
  }
}

const state = {
  dims: [0, 0, 0], spacing: [1, 1, 1], axis: 2, n: 0, k: 0,
  scrub: false, live: false, vis: { mma: true, ai: true, cl: true }, brainMode: "all", model: "101", panel: "segment", gapMode: "ai", topK: 3, scan: null, below: true, cap: true, help: true, labels: true, gap: true, quad: false,
  level: 40, width: 80,
  load: 0,
};

// ---- rendering: coarse frame now, full-quality frame once input settles ----

let raf = 0, settle = 0;

function frame(quality) {
  viewer.render(quality);
  placeCube();
  placeLabels();
}

// ---- view cube ----
// A CAD-style orientation cube with anatomical faces. Each face is a DOM quad given a
// matrix3d from the camera basis; clicking one orbits to look at that side of the patient.
// Face: [name, outward normal, text right, text down (patient RAS), yaw, pitch].

const CUBE_C = 60, CUBE_H = 24, H = Math.PI / 2;
const FACES = [
  ["Anterior", [0, 1, 0], [-1, 0, 0], [0, 0, -1], H, 0],
  ["Posterior", [0, -1, 0], [1, 0, 0], [0, 0, -1], -H, 0],
  ["Right", [1, 0, 0], [0, 1, 0], [0, 0, -1], 0, 0],
  ["Left", [-1, 0, 0], [0, -1, 0], [0, 0, -1], Math.PI, 0],
  ["Superior", [0, 0, 1], [1, 0, 0], [0, -1, 0], -H, 1.55],
  ["Inferior", [0, 0, -1], [-1, 0, 0], [0, -1, 0], H, -1.55],
];
const cube = $("cube");
const cubeLines = [...cube.querySelectorAll("line")], cubeTips = [...cube.querySelectorAll(".ax")];
const faces = FACES.map(([name], i) => {
  const el = document.createElement("div");
  el.className = "face";
  el.textContent = name;
  el.dataset.i = i;
  cube.querySelector("svg").after(el);
  return el;
});

function placeCube() {
  const v = viewer.view();
  const dot = (p, o) => p[0] * v[o] + p[1] * v[o + 1] + p[2] * v[o + 2];
  const cam = (p) => [dot(p, 2), -dot(p, 5), -dot(p, 8)]; // patient -> CSS x right, y down, z toward the eye
  FACES.forEach(([, n, right, down], i) => {
    const a = cam(right), b = cam(down), c = cam(n);
    faces[i].style.transform =
      `matrix3d(${a},0,${b},0,${c},0,${c.map((x) => x * CUBE_H)},1)`;
  });
  // R / A / S axes from the left-posterior-inferior corner, drawn over the cube when that corner is nearest.
  const o = cam([-CUBE_H, -CUBE_H, -CUBE_H]);
  cube.classList.toggle("near", o[2] > 0);
  for (let i = 0; i < 3; i++) {
    const e = [0, 0, 0];
    e[i] = 1;
    const d = cam(e), l = CUBE_H * 2.7;
    const set = (k, val) => cubeLines[i].setAttribute(k, val);
    set("x1", CUBE_C + o[0]); set("y1", CUBE_C + o[1]);
    set("x2", CUBE_C + o[0] + d[0] * l); set("y2", CUBE_C + o[1] + d[1] * l);
    cubeTips[i].style.transform =
      `translate(${CUBE_C + o[0] + d[0] * (l + 7)}px, ${CUBE_C + o[1] + d[1] * (l + 7)}px) translate(-50%, -50%)`;
  }
}

let viewAnim = 0;
function goView(yaw, pitch) {
  const [y0, p0] = viewer.view();
  const dy = ((((yaw - y0 + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
  const dp = Math.max(-1.55, Math.min(1.55, pitch)) - p0, t0 = performance.now();
  cancelAnimationFrame(viewAnim);
  const step = (now) => {
    const t = Math.min(1, (now - t0) / 260), e = 1 - (1 - t) ** 3;
    viewer.set_view(y0 + dy * e, p0 + dp * e);
    invalidate();
    if (t < 1) viewAnim = requestAnimationFrame(step);
  };
  viewAnim = requestAnimationFrame(step);
}

let cubeDrag = null;
cube.addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  if (e.button !== 0) return;
  cube.setPointerCapture(e.pointerId);
  cubeDrag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: false, target: e.target };
});
cube.addEventListener("pointermove", (e) => {
  e.stopPropagation();
  if (cubeDrag && !(e.buttons & 1)) cubeDrag = null; // button already released: let go
  if (!cubeDrag) return;
  const dx = e.clientX - cubeDrag.x, dy = e.clientY - cubeDrag.y;
  cubeDrag.x = e.clientX; cubeDrag.y = e.clientY;
  cubeDrag.moved ||= Math.hypot(e.clientX - cubeDrag.x0, e.clientY - cubeDrag.y0) > CLICK_PX;
  if (cubeDrag.moved) { cancelAnimationFrame(viewAnim); viewer.orbit(dx * 1.5, dy * 1.5); invalidate(); }
});
cube.addEventListener("pointerup", (e) => {
  e.stopPropagation();
  const t = cubeDrag && !cubeDrag.moved ? cubeDrag.target : null;
  cubeDrag = null;
  if (!t) return;
  const [yaw, pitch] = viewer.view(), q = Math.PI / 12;
  if (t.classList.contains("face")) goView(FACES[t.dataset.i][4], FACES[t.dataset.i][5]);
  else if (t.dataset.d) goView(yaw + ({ l: -q, r: q }[t.dataset.d] || 0), pitch + ({ u: q, d: -q }[t.dataset.d] || 0));
});
for (const type of ["pointercancel", "lostpointercapture"]) cube.addEventListener(type, () => { cubeDrag = null; });
for (const type of ["dblclick", "click", "contextmenu"]) cube.addEventListener(type, (e) => e.stopPropagation());

// ---- anatomical labels ----
// Two layers per scan, both optional: an integer label map on the scan's grid (regions,
// tinted by the core in both views) and polylines per side in canonical voxel indices
// (vessel centrelines: the core draws them in 3D, the tags and slice marks are DOM).

// Label table: id -> { name, abbrev, side, color }. Ids missing from it get a fallback hue.
const table = new Map();
const lut = new Uint8Array(1024);
{
  const rows = await fetch("labels/labels.json").then((r) => (r.ok ? r.json() : [])).catch(() => []);
  for (let id = 1; id < 256; id++) {
    const h = (id * 137.5) % 360, f = (n) => { const k = (n + h / 60) % 6; return 255 * (1 - 0.75 * Math.max(0, Math.min(k, 4 - k, 1))); };
    lut.set([f(5), f(3), f(1), 255], 4 * id);
  }
  for (const [ord, row] of (Array.isArray(rows) ? rows : []).entries()) {
    const m = /^#([0-9a-f]{6})$/i.exec(row.color ?? "");
    if (!(row.id > 0 && row.id < 256) || !m) continue;
    table.set(row.id, { ...row, ord }); // the file's order is the legend's order
    lut.set([0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)), 4 * row.id);
    if (typeof row.alpha === "number") lut[4 * row.id + 3] = Math.max(0, Math.min(255, row.alpha));
  }
}
// Where the artery comes closest to the motor cortex: per side the nearest branches, ranked,
// each with the way along the artery to it. Measured to one motor cortex result (gaps.mode).
// gapSel: the picked spots (a kept set, like the legend's), null = all; gapHover: the row under the mouse.
let gaps = null, gapSel = null, gapHover = null; // entries: { side, rank }
const GAP_MODES = [["ai", "whole brain"], ["cl", "classical"]];
const GAP_SIDES = [["left", "L"], ["right", "R"]];
const gapMid = (s) => s.mma_voxel.map((v, i) => 0.5 * (v + s.m1_voxel[i]));
// Hovering a legend row draws only that structure (both sides); a swatch, only that side.
// A click keeps it that way (pinIds) until the row is clicked again or esc.
let soloIds = null, hoverIds = null, pinIds = null;
const soloMma = () => !soloIds || soloIds.some((id) => id <= 2 || id === 5 || id === 6);
// an artery side ("L" / "R") stays drawn when its ids (1 / 5 or 2 / 6) are in the solo set
const sideShown = (tag) => !soloIds || soloIds.some((id) => (id === 1 || id === 5 ? "L" : id === 2 || id === 6 ? "R" : "") === tag.slice(-1));
const gapShown = () => !!gaps && state.labels && state.gap && state.vis.mma && state.vis[gaps.mode];
const gapList = () => (gaps ? GAP_SIDES.flatMap(([side, tag]) => gaps[side].map((s) => ({ side, tag, s }))) : []);
const gapIs = (g, side, s) => !!g && g.side === side && g.rank === s.rank;
const gapPicked = (side, s) => !!gapSel?.some((g) => gapIs(g, side, s));
// drawn in full (reticle and the way to it): the picked spots and the hovered one; with none, the nearest per side
const gapFocus = () => !!(gapSel || gapHover);
const gapOn = (side, s) => gapPicked(side, s) || gapIs(gapHover, side, s);
const gapName = () => GAP_MODES.find(([m]) => m === gaps?.mode)?.[1] ?? "";
// Which results are drawn. Each tool owns label ids: the MMA tracer 1, 2 (and the stored
// groove maps 5, 6), the network motor cortex 3, 4, the classical one 7, 8; 9, 10 are voxels
// both motor cortex methods marked; 11..38 are the whole-brain structures of the 33-class
// network, 39..134 those of the 101-class one.
// `state.labels` is the master switch (key M).
// The whole brain row shows either every structure or only the ones a surgeon steers around.
const MODELS = {
  33: { classes: 33, file: "models/pigment33_v2_wasm_f16.bin", name: "PIGMENT-33 v2", what: "M1 and 15 more brain structures", size: "9.5 M weights, 19 MB" },
  101: { classes: 101, file: "models/pigment101_v2_wasm_f16.bin", name: "PIGMENT-101 v2", what: "M1 and 50 more brain structures", size: "9.5 M weights, 19 MB" },
};
const ELOQUENT_IDS = new Set([11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 31, 32, 33, 34]);
// Structures that wrap the others (CSF around the brain, white matter; "wrap" in labels.json)
// are drawn on cut surfaces only: inside the 3D volume they would hide everything else.
const wraps = (id) => !!table.get(id)?.wrap;
const isBrain = (id) => id >= 11 && id <= 134;
const eloquent = (id) => ELOQUENT_IDS.has(id) || !!table.get(id)?.eloquent;
const owners = (id) => (id <= 2 || id === 5 || id === 6 ? ["mma"] : id <= 4 ? ["ai"] : id <= 8 ? ["cl"] : id <= 10 ? ["ai", "cl"] : id <= 134 ? ["ai"] : null);
// The routes page is about the artery and the motor cortex only: the other structures are put away.
const shown = (id) => (owners(id)?.some((t) => state.vis[t]) ?? true) && (!isBrain(id) || (state.panel !== "routes" && (state.brainMode === "all" || eloquent(id))));
const linesShown = () => state.vis.mma && soloMma();
function applyShow() {
  const masked = lut.slice();
  for (let id = 1; id < 256; id++) if (!shown(id) || (soloIds && !soloIds.includes(id))) masked[4 * id + 3] = 0;
  // a voxel both methods marked takes the colour of the one method that is shown
  for (const id of [9, 10]) {
    const from = state.vis.ai && state.vis.cl ? id : state.vis.ai ? id - 6 : id - 2;
    masked.set(lut.subarray(4 * from, 4 * from + 3), 4 * id);
  }
  // second copy of the table: what a ray meets inside the 3D volume
  const inside = masked.slice();
  for (let id = 1; id < 256; id++) if (wraps(id) && !soloIds?.includes(id)) inside[4 * id + 3] = 0;
  const both = new Uint8Array(2048);
  both.set(masked);
  both.set(inside, 1024);
  viewer.set_label_colors(both);
  viewer.set_labels(arteryLines());
  let rows = 0;
  for (const li of $("legend").children) {
    // a row stands for one structure; each of its swatches for one side
    let any = false;
    for (const sw of li.querySelectorAll("i")) {
      const on = shown(+sw.dataset.id);
      sw.classList.toggle("no", !on);
      any ||= on;
    }
    li.hidden = !any;
    const has = (set) => !!set && [...li.querySelectorAll("i")].some((sw) => set.includes(+sw.dataset.id));
    li.classList.toggle("on", has(soloIds));
    li.classList.toggle("pin", has(pinIds));
    rows += any;
  }
  $("legend").classList.toggle("many", rows > 8);
  $("legend").classList.toggle("solo", !!soloIds);
  for (const row of $("tools").querySelectorAll(".tool")) row.classList.toggle("off", !state.labels || !state.vis[row.dataset.t]);
  // two choices under the whole brain row, each with its options side by side: the one in use is bright
  const elo = mapIds.some((id) => id > 38)
    ? "eloquent cortex (motor, sensory, language, vision, hearing) with the insula, deep grey matter, brainstem and lateral ventricles"
    : "eloquent cortex (motor, sensory, language) with the insula, deep grey matter and lateral ventricles";
  const net = MODELS[state.model];
  for (const b of $("tools").querySelectorAll('[data-a="net"]')) {
    const m = MODELS[b.dataset.v], on = b.dataset.v === state.model;
    b.classList.toggle("on", on);
    b.title = `${m.name}: labels ${m.what} (${m.size})\n${on ? "the network in use" : "click: run it on this scan"}`;
    delete b.dataset.tip;
  }
  for (const b of $("tools").querySelectorAll('[data-a="bmode"]')) {
    const on = b.dataset.v === state.brainMode;
    b.classList.toggle("on", on);
    b.title = `${b.dataset.v === "all" ? "every structure the network found" : `only ${elo}`}${on ? "\nshown now" : ""}`;
    delete b.dataset.tip;
  }
  $("tools").querySelector('[data-t="ai"] [data-a="run"]').title = `label ${net.what} with the neural network ${net.name} (${net.size})`;
  drawGaps();
}
const labelName = (id) => {
  const row = table.get(id);
  return row ? `${row.name} ${row.side ?? ""}`.trim() : `label ${id}`;
};

const shortName = (id) => {
  const row = table.get(id);
  return row?.abbrev ? `${row.abbrev} ${row.side ?? ""}`.trim() : labelName(id);
};

// Transient status line in the 3D view (kept out of the way of the image, unlike #msg).
let statusTimer = 0;
function status(text, { error = false, hold = 0 } = {}) {
  const el = $("status");
  clearTimeout(statusTimer);
  if (text) el.textContent = text;
  el.classList.toggle("on", !!text);
  el.classList.toggle("err", error);
  if (text && hold) statusTimer = setTimeout(() => el.classList.remove("on"), hold);
}

let mapIds = []; // ids present in the loaded label map
function setLabelmap(ids) {
  mapIds = ids;
  soloIds = hoverIds = pinIds = null;
  for (const el of $("tools").querySelectorAll(".mode")) el.hidden = !ids.some(isBrain);
  // the model line follows what is drawn (a scan comes with the 33-class result)
  if (ids.some(isBrain)) state.model = ids.some((id) => id > 38) ? "101" : "33";
  // one legend row per id; the whole-brain structures get one row for both sides
  const rows = new Map();
  for (const id of ids) {
    const key = isBrain(id) ? table.get(id)?.abbrev ?? id : id;
    rows.set(key, [...(rows.get(key) ?? []), id]);
  }
  // in the label table's order, the wrapping structures at the end
  const rank = (g) => 1000 * wraps(g[0]) + (table.get(g[0])?.ord ?? g[0]);
  $("legend").replaceChildren(...[...rows.values()].sort((a, b) => rank(a) - rank(b)).map((group) => {
    const li = document.createElement("li"), box = document.createElement("span");
    for (const id of group) {
      const sw = document.createElement("i");
      sw.style.background = table.get(id)?.color ?? "#888";
      sw.dataset.id = id;
      if (group.length > 1) sw.title = `${labelName(id)}\nclick: keep this side shown · again: drop it`;
      box.append(sw);
    }
    li.title = `${group.map(labelName).join("\n")}\nclick: keep it shown, click others to add them\nclick it again to drop it · none kept: all shown`;
    li.append(box, isBrain(group[0]) ? table.get(group[0])?.abbrev ?? shortName(group[0]) : shortName(group[0]));
    return li;
  }));
  applyShow();
  labelState();
}

// Key M steps through what is drawn: only the artery, only the network motor cortex, only
// the classical one, everything, nothing. A state the dots set by hand counts as "all".
const CYCLE = [["mma", "mma only"], ["ai", "whole brain only"], ["cl", "m1 classical only"], ["all", "all labels"], ["none", "labels off"]];
function cycleLabels() {
  const on = Object.keys(state.vis).filter((t) => state.vis[t]);
  const now = !state.labels ? "none" : on.length === 1 ? on[0] : "all";
  const [next, text] = CYCLE[(CYCLE.findIndex(([k]) => k === now) + 1) % CYCLE.length];
  if (next !== "none") for (const t of Object.keys(state.vis)) state.vis[t] = next === "all" || next === t;
  toggle("labels", next !== "none");
  status(text, { hold: 1500 });
}

const legendIds = (e) => {
  const li = e.target.closest?.("#legend li");
  const sw = e.target.closest?.("#legend i");
  return sw ? [+sw.dataset.id] : li ? [...li.querySelectorAll("i")].map((i) => +i.dataset.id) : null;
};
function setSolo() {
  const ids = hoverIds ?? pinIds;
  if (String(ids) === String(soloIds)) return;
  soloIds = ids;
  applyShow();
  invalidate();
}
function pinLegend(ids) {
  if (ids && pinIds) {
    // each click adds to the kept set, or takes out what is already in it; emptied, all is shown
    const out = ids.every((id) => pinIds.includes(id));
    pinIds = out ? pinIds.filter((id) => !ids.includes(id)) : [...new Set([...pinIds, ...ids])];
    if (!pinIds.length) pinIds = null;
  } else pinIds = ids;
  // after a click the pointer still rests on the row: show the kept set, not the hover
  hoverIds = null;
  setSolo();
  applyShow();
}
function hoverLabel(id) {
  if (pinIds) return;
  const ids = id ? [id] : null;
  if (String(ids) === String(hoverIds)) return;
  hoverIds = ids;
  setSolo();
  if (id) revealRow(id);
}
// a finger has no hover: a touch on a row (or the start of a scroll) must not flash it alone
$("legend").addEventListener("pointerover", (e) => { if (e.pointerType !== "touch") { hoverIds = legendIds(e); setSolo(); } });
// a structure picked on a plane: bring its row into view in a long legend (never after a tap
// in the legend itself, where the list moving under the finger would make the next tap miss)
function revealRow(id) {
  const li = $("legend").querySelector(`i[data-id="${id}"]`)?.closest("li");
  const box = $("legend");
  if (!li || box.scrollHeight <= box.clientHeight) return;
  const r = li.getBoundingClientRect(), b = box.getBoundingClientRect();
  if (r.top < b.top) box.scrollTop -= b.top - r.top + 4;
  else if (r.bottom > b.bottom) box.scrollTop += r.bottom - b.bottom + 4;
}
$("legend").addEventListener("pointerleave", () => { hoverIds = null; setSolo(); });
$("legend").addEventListener("click", (e) => { const ids = legendIds(e); if (ids) pinLegend(ids); });
$("legend").addEventListener("pointerdown", (e) => e.stopPropagation()); // not a window / level drag
// a long legend scrolls under the wheel instead of stepping slices
$("legend").addEventListener("wheel", (e) => { if (e.currentTarget.scrollHeight > e.currentTarget.clientHeight) e.stopPropagation(); });

function labelState() {
  $("legend").hidden = !state.labels;
  $("legtab").hidden = !state.labels || !$("legend").children.length;
}
$("legtab").addEventListener("click", () => stage.classList.toggle("leg"));
$("legtab").addEventListener("pointerdown", (e) => e.stopPropagation());
// phones: the header's axis buttons are scrolled out of sight, so the slice pane has its own,
// across from the legend one; a tap steps axial -> coronal -> sagittal
// phones: a touch anywhere outside the open tools panel folds it again
document.addEventListener("pointerdown", (e) => {
  if (SMALL() && !$("tools").classList.contains("shut") && !e.target.closest("#tools")) $("tools").classList.add("shut");
}, true);
$("axtab").addEventListener("click", () => setAxis([2, 0, 1][state.axis]));
$("axtab").addEventListener("pointerdown", (e) => e.stopPropagation());

let lineData = new Float32Array(0);
const sideLines = new Map(); // side tag -> its line segments
function arteryLines() {
  if (!linesShown()) return new Float32Array(0);
  if (!soloIds) return lineData;
  return Float32Array.from([...sideLines].filter(([tag]) => sideShown(tag)).flatMap(([, l]) => l));
}
let labels = null; // { sides: [{ tag, segments: [{ name, points }], anchor }] }
const pool = { tag: [], xm: [] };
applyShow();

function parseLabels(doc, dims) {
  if (!doc?.sides || doc.dims?.some((d, i) => d !== dims[i])) return null;
  const sides = Object.entries(doc.sides).map(([side, { segments }]) => {
    const segs = segments.filter((s) => s.points?.length > 1);
    const main = segs[0]?.points ?? [];
    return {
      tag: `${doc.abbrev ?? "label"} ${side[0].toUpperCase()}`,
      segments: segs,
      anchor: main[Math.floor(main.length * 0.4)],
    };
  }).filter((s) => s.anchor);
  return sides.length ? { sides } : null;
}

function setLabels(next) {
  labels = next;
  sideLines.clear();
  for (const side of labels?.sides ?? []) {
    const lines = [];
    for (const { points } of side.segments) {
      for (let i = 1; i < points.length; i++) lines.push(...points[i - 1], ...points[i]);
    }
    sideLines.set(side.tag, lines);
  }
  lineData = new Float32Array([...sideLines.values()].flat());
  viewer.set_labels(arteryLines());
  labelState();
}

// Reuse DOM nodes: `kind` is a pool name, `i` the index of the node to show.
function node(kind, parent, i, html) {
  let el = pool[kind][i];
  if (!el) {
    el = pool[kind][i] = document.createElement("span");
    parent.append(el);
  }
  el.className = kind;
  el.innerHTML = html;
  el.hidden = false;
  return el;
}

function placeLabels() {
  let nTag = 0, nMark = 0;
  if (labels && state.labels && linesShown() && state.n) {
    const a = state.axis, k = state.k;
    for (const side of labels.sides.filter((s) => sideShown(s.tag))) {
      const p = viewer.project(...side.anchor);
      if (p.length) {
        const el = node("tag", v3, nTag++, side.tag);
        el.classList.toggle("out", !p[2]);
        el.style.transform = `translate(${p[0]}px, ${p[1]}px) translate(0, -50%)`;
      }
      // Slice view: a ring where a polyline crosses the slice plane, dots where it runs within it.
      let named = false;
      const mark = (pt, cross, title) => {
        const q = viewer.slice_point(...pt);
        if (!q.length) return;
        const text = cross && !named ? `<span>${side.tag}</span>` : "";
        named ||= cross;
        const el = node("xm", v2, nMark++, `<i></i>${text}`);
        el.classList.toggle("dot", !cross);
        el.title = title;
        el.style.transform = `translate(${q[0]}px, ${q[1]}px)`;
      };
      for (const { name, points } of side.segments) {
        for (let i = 0; i < points.length; i++) {
          const p0 = points[i], p1 = points[i + 1];
          if (Math.abs(p0[a] - k) <= 0.5) mark(p0, false, name);
          if (p1 && (p0[a] < k) !== (p1[a] < k)) {
            const t = (k - p0[a]) / (p1[a] - p0[a]);
            mark(p0.map((v, j) => v + t * (p1[j] - v)), true, name);
          }
        }
      }
    }
  }
  for (let i = nTag; i < pool.tag.length; i++) pool.tag[i].hidden = true;
  for (let i = nMark; i < pool.xm.length; i++) pool.xm[i].hidden = true;
  placeGaps2d();
  placeDots();
  placeCross();
}

// ---- where the MMA comes closest to the motor cortex, and the way there ----
// The Rust core returns, per side, the branches of the traced artery that come closest to the
// motor cortex mask (nearest first, spots at least 4 mm apart): the gap in mm, the two points
// it runs between, the artery width there and the way along the artery from its entry.
// Drawn in gold: a line across each gap, a reticle on the nearest (3D), a ring on the slice;
// a picked row adds its way along the artery.
function measureGaps() {
  gaps = null;
  const order = [state.gapMode, ...GAP_MODES.map(([m]) => m).filter((m) => m !== state.gapMode)];
  if (state.n) for (const mode of order) {
    try {
      const raw = viewer.mma_m1_approach(mode, state.topK);
      const rep = raw && raw !== "null" ? JSON.parse(raw) : null;
      if (!rep) continue;
      gaps = { mode, left: rep.routing.left?.ranked ?? [], right: rep.routing.right?.ranked ?? [], within: rep.distance ?? {} };
      break;
    } catch {}
  }
  gapSel = gapSel?.filter((g) => gaps?.[g.side].some((s) => s.rank === g.rank)) ?? null;
  if (!gapSel?.length) gapSel = null;
  gapHover = null;
  const cell = (text, cls = "") => Object.assign(document.createElement("span"), { textContent: text, className: cls });
  const rows = [];
  if (gapList().length) {
    const head = Object.assign(document.createElement("div"), { className: "gh", title: "the branches of the artery nearest the motor cortex, nearest first, all in mm\ngap: artery to motor cortex · Ø: width of the artery there\nroute: length along the artery from the pterion to that spot" });
    head.append(cell("mm"), cell("#"), cell("gap"), cell("Ø"), cell("route"));
    rows.push(head);
    for (const { side, tag, s } of gapList()) {
      const row = Object.assign(document.createElement("div"), { className: "gr", title: `${gapText(side, s)}\nclick: go there and show only this spot and the way to it\nclick more to add them · again: drop it · none picked: all shown` });
      Object.assign(row.dataset, { a: "gap", s: side, r: s.rank });
      row.append(cell(s.rank === 1 ? tag : ""), cell(s.rank), cell(s.contact ? "0.0" : s.min_dist_mm.toFixed(1)), cell(s.diameter ? s.diameter.estimated_lumen_mm.toFixed(1) : "–"), cell(s.route ? s.route.pterion_to_target_mm.toFixed(0) : "–"));
      rows.push(row);
    }
  }
  $("gaps").replaceChildren(...rows);
  drawGaps();
}

const DIAM_LABEL = {
  cta_lumen_2d_psf: "CTA 2D-PSF lumen",
  cta_trunk_murray: "CTA trunk Murray",
  cta_foramen_murray: "foramen Murray",
  cta_murray_prior: "Murray prior",
  cta_bony_canal: "bony canal",
  ncct_bony_canal: "bony canal",
  ncct_foramen_murray: "foramen Murray",
  ncct_groove_murray: "NCCT groove/Murray",
};

function gapText(side, s) {
  const d = s.diameter, r = s.route, w = s.rank === 1 ? gaps.within?.[side] : null;
  const dTxt = d
    ? ` · Ø ${d.estimated_lumen_mm.toFixed(2)}±${d.uncertainty_mm.toFixed(2)} mm (${DIAM_LABEL[d.method] ?? d.method}${d.groove_width_mm ? `, groove ${d.groove_width_mm.toFixed(1)} mm` : ""})`
    : "";
  const rTxt = r
    ? `\nroute: ${r.pterion_to_target_mm.toFixed(0)} mm along the artery from the pterion${r.entry_kind === "foramen_spinosum" ? ` (${r.path_length_mm.toFixed(0)} from the foramen spinosum)` : ""} · ${r.num_bifurcations} branching${r.num_bifurcations === 1 ? "" : "s"} · sharpest turn ${r.max_turn_angle_deg.toFixed(0)}°${r.min_route_lumen_mm ? ` · narrowest ${r.min_route_lumen_mm.toFixed(1)} mm` : ""}`
    : "";
  return `${side} mma, nearest branch ${s.rank} to m1 (${gapName()}): ${s.contact ? "touching" : `${s.min_dist_mm.toFixed(2)} mm`}${dTxt}${s.segment_name ? ` at ${s.segment_name}` : ""}${w ? ` · ${w.mma_within_5mm_mm.toFixed(0)} mm of artery within 5 mm, ${w.mma_within_10mm_mm.toFixed(0)} within 10` : ""}${rTxt}`;
}

function drawGaps() {
  const out = [], focus = gapFocus();
  const cross = (c, r0, r1) => {
    for (let a = 0; a < 3; a++) for (const sign of [-1, 1]) {
      const p0 = c.slice(), p1 = c.slice(), mm = sign / Math.max(state.spacing[a], 0.1);
      p0[a] += r0 * mm; p1[a] += r1 * mm;
      out.push(...p0, ...p1);
    }
  };
  if (gapShown() && !soloIds) for (const { side, s } of gapList()) {
    const on = gapOn(side, s);
    if (focus && !on) continue;
    out.push(...s.mma_voxel, ...s.m1_voxel);
    if (on || s.rank === 1) cross(gapMid(s), 3, 8);
    if (on && s.route) {
      const p = s.route.path_voxel;
      for (let i = 0; i + 5 < p.length; i += 3) out.push(p[i], p[i + 1], p[i + 2], p[i + 3], p[i + 4], p[i + 5]);
      if (s.route.pterion_voxel) cross(s.route.pterion_voxel, 0, 2.5);
    }
  }
  viewer.set_measure_lines(new Float32Array(out));
  const T = $("tools");
  T.dataset.p = state.panel;
  for (const b of T.querySelectorAll('[data-a="panel"]')) b.classList.toggle("on", b.dataset.v === state.panel);
  for (const b of T.querySelectorAll('[data-a="gmode"]')) {
    b.classList.toggle("on", b.dataset.v === gaps?.mode);
    b.disabled = !state.n || !mapIds.some((id) => (b.dataset.v === "ai" ? [3, 4, 9, 10] : [7, 8, 9, 10]).includes(id));
  }
  for (const b of T.querySelectorAll('[data-a="topk"]')) b.classList.toggle("on", +b.dataset.v === state.topK);
  $("gopt").hidden = !gaps;
  $("gap").classList.toggle("off", !(state.labels && state.gap));
  $("gap").classList.toggle("done", gapList().length > 0);
  $("gaps").classList.toggle("off", !gapShown());
  for (const el of $("gaps").querySelectorAll(".gr")) el.classList.toggle("sel", !!gapSel?.some((g) => g.side === el.dataset.s && g.rank === +el.dataset.r));
}

// Show one spot: switch on what it runs between, move the slice onto it and draw the way
// along the artery to it. A second click on the picked row goes back to all of them.
function goGap(side, rank, keep = false) {
  const s = gaps?.[side]?.find((g) => g.rank === rank);
  if (!s) return;
  if (!keep && gapPicked(side, s)) {
    gapSel = gapSel.filter((g) => !gapIs(g, side, s));
    if (!gapSel.length) gapSel = null;
    drawGaps();
    placeGaps2d();
    invalidate();
    return status("");
  }
  gapSel = keep ? [{ side, rank }] : [...(gapSel ?? []), { side, rank }];
  state.gap = state.vis.mma = state.vis[gaps.mode] = true;
  if (!state.labels) toggle("labels", true);
  else applyShow();
  moveCross(gapMid(s), -1); // every plane, so the crosshair lands on the spot
  invalidate();
  // the short of it; the row's tooltip has the rest
  const r = s.route;
  status(`${side} mma, nearest branch ${rank}: ${s.contact ? "touching m1" : `${s.min_dist_mm.toFixed(1)} mm from m1`}${s.diameter ? ` · Ø ${s.diameter.estimated_lumen_mm.toFixed(1)} mm` : ""}${r ? ` · ${r.pterion_to_target_mm.toFixed(0)} mm along the artery from the pterion, ${r.num_bifurcations} branching${r.num_bifurcations === 1 ? "" : "s"}` : ""}`, { hold: 7000 });
}

// The measure button: run whatever is still missing, then go to the tightest spot.
async function measure() {
  if (toolBusy || !state.n) return;
  const token = state.load;
  if (!lineData.length && !(await runTool("mma"))) return;
  if (token !== state.load) return;
  if (!mapIds.some((id) => (id >= 3 && id <= 4) || (id >= 7 && id <= 10)) && !(await runTool("ai"))) return;
  if (token !== state.load) return;
  const all = gapList();
  if (!all.length) return status("nothing to measure: no artery or no motor cortex was found", { error: true, hold: 8000 });
  const best = all.reduce((a, b) => (b.s.min_dist_mm < a.s.min_dist_mm ? b : a));
  goGap(best.side, best.s.rank, true);
}

function placeGaps2d() {
  const svg = $("meas2d"), ns = "http://www.w3.org/2000/svg", a = state.axis;
  const el = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (text) n.textContent = text;
    return n;
  };
  const focus = gapFocus(), mmOff = (p) => Math.abs(p[a] - state.k) * state.spacing[a];
  const list = gapShown() && !soloIds ? gapList() : [];
  const nodes = [];
  // the way to the picked spot, where it runs within 2 mm of this slice
  for (const { side, s } of list) {
    const p = s.route?.path_voxel;
    if (!p || !gapOn(side, s)) continue;
    let d = "", pen = false;
    for (let i = 0; i + 2 < p.length; i += 3) {
      const v = [p[i], p[i + 1], p[i + 2]], q = mmOff(v) <= 2 ? viewer.slice_point(...v) : [];
      if (q.length) d += `${pen ? "L" : "M"}${q[0].toFixed(1)} ${q[1].toFixed(1)}`;
      pen = q.length > 0;
    }
    if (d) nodes.push(el("path", { d, class: "way" }));
  }
  for (const { side, s } of list) {
    if (mmOff(gapMid(s)) > 3) continue;
    const q1 = viewer.slice_point(...s.mma_voxel), q2 = viewer.slice_point(...s.m1_voxel);
    if (!q1.length || !q2.length) continue;
    const [x, y] = [0.5 * (q1[0] + q2[0]), 0.5 * (q1[1] + q2[1])];
    const on = gapOn(side, s), full = on || (!focus && s.rank === 1);
    if (focus && !on) continue;
    const g = el("g", on ? { class: "sel" } : full ? {} : { class: "minor" });
    g.append(
      el("circle", { cx: x, cy: y, r: full ? 12 : 8 }),
      el("line", { x1: q1[0], y1: q1[1], x2: q2[0], y2: q2[1] }),
      el("text", { x, y: y + (full ? 27 : 21), "text-anchor": "middle" }, full ? `${s.min_dist_mm.toFixed(1)} mm${s.diameter ? ` · Ø${s.diameter.estimated_lumen_mm.toFixed(1)}` : ""}` : `${s.rank}`),
    );
    nodes.push(g);
  }
  if (nodes.length || svg.childNodes.length) svg.replaceChildren(...nodes);
}

// ---- measuring by hand: right-click places a dot, the second one closes a measurement ----
// Dots are voxel positions. They sit on the slice that was shown when they were placed, so a
// measurement can span slices: place one, move the slice, place the other.
const dotMm = (a, b) => Math.hypot(...a.map((v, i) => (v - b[i]) * state.spacing[i]));
const svgEl = (tag, attrs, text) => {
  const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text) n.textContent = text;
  return n;
};
// While a measurement is open, the second dot follows the cursor with the distance so far.
function hoverDot(p) {
  const next = dotPending && p?.length ? Array.from(p).slice(0, 3) : null;
  if (!next && !dotHover) return;
  dotHover = next;
  invalidate();
}
function placeDot(p) {
  if (!p?.length) return;
  p = Array.from(p).slice(0, 3);
  dotHover = null;
  if (dotPending) {
    dotPairs.push([dotPending, p]);
    status(`${dotMm(dotPending, p).toFixed(1)} mm`, { hold: 4000 });
    dotPending = null;
  } else {
    dotPending = p;
    status(TOUCH ? "first dot placed: long press again for the second" : "first dot placed: move to see the distance, right-click to set it (esc cancels)", { hold: 6000 });
  }
  invalidate();
}
function clearDots() {
  if (!dotPending && !dotPairs.length) return false;
  dotPending = dotHover = null;
  dotPairs.length = 0;
  invalidate();
  return true;
}
// Draw the dots in one view: `at(p)` gives [x, y, near] in that view's px, or nothing.
function drawDots(svg, at) {
  const nodes = [];
  const dot = (q) => svgEl("circle", { cx: q[0], cy: q[1], r: 4, ...(q[2] ? {} : { class: "far" }) });
  const live = dotPending && dotHover ? [[dotPending, dotHover, true]] : [];
  for (const [a, b, open] of [...dotPairs, ...live]) {
    const qa = at(a), qb = at(b);
    if (!qa?.length || !qb?.length) continue;
    const g = svgEl("g", open ? { class: "open" } : qa[2] || qb[2] ? {} : { class: "far" });
    g.append(
      svgEl("line", { x1: qa[0], y1: qa[1], x2: qb[0], y2: qb[1] }),
      dot(qa), dot(qb),
      svgEl("text", { x: 0.5 * (qa[0] + qb[0]) + 9, y: 0.5 * (qa[1] + qb[1]) - 7 }, `${dotMm(a, b).toFixed(1)} mm`),
    );
    nodes.push(g);
  }
  const q = dotPending && !dotHover && at(dotPending);
  if (q?.length) nodes.push(dot(q));
  if (nodes.length || svg.childNodes.length) svg.replaceChildren(...nodes);
}
function placeDots() {
  if (!state.n) return;
  drawDots($("dots3d"), (p) => viewer.project(...p));
  // on the slice a dot is solid within half a slice of the one shown, hollow elsewhere
  drawDots($("dots2d"), (p) => {
    const q = viewer.slice_point(...p);
    return q.length ? [q[0], q[1], Math.abs(p[state.axis] - state.k) <= 0.5] : q;
  });
  auxEl.forEach((el, a) => drawDots(el.querySelector(".dots"), (p) => {
    const q = state.quad && a !== state.axis ? viewer.aux_point(a, ...p) : [];
    return q.length ? [q[0], q[1], Math.abs(p[a] - viewer.slice_of(a)) <= 0.5] : q;
  }));
}

function invalidate() {
  clearTimeout(settle);
  raf ||= requestAnimationFrame(() => { raf = 0; frame(0); });
  settle = setTimeout(() => frame(1), 160);
}

function layout() {
  const s = stage.getBoundingClientRect();
  const a = v3.getBoundingClientRect(), b = v2.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(s.width * dpr));
  canvas.height = Math.max(1, Math.round(s.height * dpr));
  viewer.set_layout(dpr, s.width, s.height,
    a.left - s.left, a.top - s.top, a.width, a.height,
    b.left - s.left, b.top - s.top, b.width, b.height);
  viewer.set_aux(new Float32Array(auxEl.flatMap((el, ax) => {
    const r = el.getBoundingClientRect();
    return state.quad && ax !== state.axis ? [r.left - s.left, r.top - s.top, r.width, r.height] : [0, 0, 0, 0];
  })));
  readout();
  invalidate();
}
new ResizeObserver(layout).observe(stage);

// the help list in the 3D view gives way to the tools panel: where the two would meet (a small
// pane, mostly 2 x 2), the list is cut at the last whole line above the panel
function fitHelp() {
  const tools = $("tools").getBoundingClientRect();
  for (const h of $("v3").querySelectorAll(".help")) {
    h.style.maxHeight = "";
    const r = h.getBoundingClientRect();
    if (!r.height || !tools.height || r.right < tools.left - 8 || r.bottom < tools.top - 8) continue;
    const line = parseFloat(getComputedStyle(h).lineHeight) || 16;
    h.style.maxHeight = `${Math.max(0, Math.floor((tools.top - 8 - r.top) / line)) * line}px`;
  }
}
const helpFit = new ResizeObserver(fitHelp);
for (const el of [$("tools"), $("v3"), ...$("v3").querySelectorAll(".help")]) helpFit.observe(el);

// ---- slice selection ----

const PAD = 18;
const rulerSpan = () => ruler.clientHeight - 2 * PAD;
const sliceY = (k) => PAD + (1 - (k + 0.5) / state.n) * rulerSpan();

function readout() {
  if (!state.n) return;
  const y = sliceY(state.k), h = ruler.clientHeight;
  mark.style.top = `${y}px`;
  mark.classList.toggle("pinned", !state.scrub);
  mark.lastElementChild.textContent = state.k + 1;
  fill.style.top = `${state.below ? y : PAD}px`;
  fill.style.bottom = `${state.below ? PAD : h - y}px`;
  const per = rulerSpan() / state.n;
  const step = [1, 5, 10, 50, 100, 500].find((s) => s * per >= 7) ?? 500;
  $("track").style.setProperty("--tick", `${step * per}px`);
  v3.classList.toggle("pinned", !state.scrub);
  $("pos").textContent = `${state.quad ? `${PLANES[state.axis].name} · cuts 3d\n` : ""}${state.k + 1} / ${state.n}\n${"xyz"[state.axis]} ${((state.k + 0.5) * state.spacing[state.axis]).toFixed(1)} mm`;
  const zoom = viewer.slice_zoom();
  $("wl").textContent = `${zoom > 1.005 ? `× ${zoom.toFixed(1)}\n` : ""}L ${Math.round(state.level)}  W ${Math.round(state.width)}`;
}

function setSlice(k, pin) {
  if (!state.n) return;
  k = Math.max(0, Math.min(state.n - 1, Math.round(k)));
  if (pin && state.scrub) toggle("scrub", false);
  if (k !== state.k) {
    state.k = k;
    viewer.set_slice(k);
    invalidate();
  }
  readout();
}

function setWindow(level, width, name = "custom") {
  state.level = level;
  state.width = Math.max(1, width);
  viewer.set_window(state.level, state.width);
  $("window").value = name;
  readout();
  invalidate();
}

function setAxis(axis) {
  state.axis = axis;
  const below = viewer.set_axis(axis);
  state.n = state.dims[axis];
  state.k = viewer.slice();
  const { sides, edge } = AXES[axis];
  for (const b of $("axis").querySelectorAll("button")) b.classList.toggle("on", +b.dataset.v === axis);
  $("axtab").textContent = ["sagittal", "coronal", "axial"][axis];
  $("below").querySelectorAll("button").forEach((b, i) => { b.textContent = sides[i]; });
  for (const [k, v] of Object.entries(edge)) v2.querySelector(`.o.${k}`).textContent = v;
  $("end-lo").textContent = sides[0][0].toUpperCase();
  $("end-hi").textContent = sides[1][0].toUpperCase();
  for (let a = 0; a < 3; a++) stage.classList.toggle(`a${a}`, a === axis);
  v2.style.setProperty("--pc", PLANES[axis].color);
  if (state.quad) layout();
  toggle("below", below);
}

// Header on/off switches; each element id doubles as the state key.
const switches = {
  scrub: () => {},
  quad: (v) => {
    if (stage.classList.contains("quad") === v) return;
    stage.classList.toggle("quad", v);
    // the legend starts open in 2 x 2 (folded on a small screen, where a pane is too small for it)
    stage.classList.toggle("leg", v && !SMALL());
    viewer.zoom((v ? 1 : -1) * Math.log(0.8) / 0.0015); // the 3D pane is half as tall: sit closer (QUAD_ZOOM in the core)
    layout();
  },
  below: (v) => viewer.set_below(v),
  cap: (v) => viewer.set_cap(v),
  labels: (v) => { viewer.set_labels_visible(v); $("legend").hidden = !v; },
  help: (v) => {
    stage.classList.toggle("show-help", v);
    try { localStorage.setItem("ct.help", +v); } catch {}
  },
};

function toggle(key, value) {
  state[key] = value;
  if (key === "labels") applyShow();
  else for (const b of $(key).querySelectorAll("button")) b.classList.toggle("on", (b.dataset.v === "1") === value);
  switches[key](value);
  readout();
  invalidate();
}

// ---- 3D view: drag orbits, wheel zooms. The slice only follows the cursor in scrub mode
// (space or the header switch); a click there locks it again. A plain click does nothing. ----

const CLICK_PX = 5; // a press that travels less than this is a click, not a drag

let drag = null;
// touch: one finger orbits, two fingers zoom and pan, a long press on the cut face places a dot
const pts3 = new Map();
let pinch3 = null, press3 = 0;
const dot3 = (e) => {
  const r = v3.getBoundingClientRect();
  const p = viewer.pick_cut(e.clientX - r.left, e.clientY - r.top);
  if (p.length) placeDot(p);
  else status(`${TOUCH ? "press" : "right-click"} on the cut face (or in the slice view) to place a dot`, { hold: 4000 });
};
v3.addEventListener("pointerdown", (e) => {
  if (e.target.closest("#tools, #cube")) return;
  try { v3.setPointerCapture(e.pointerId); } catch {}
  if (e.pointerType === "touch") {
    clearTimeout(press3);
    pts3.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pts3.size > 1) { drag = null; pinch3 = pts3.size === 2 ? twoFingers(pts3) : null; return; }
    press3 = setTimeout(() => { if (drag && !drag.moved) { drag.fired = true; dot3(e); navigator.vibrate?.(8); } }, LONG_PRESS);
  }
  drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: false, pan: e.button !== 0 || e.shiftKey };
});
v3.addEventListener("pointermove", (e) => {
  if (pts3.has(e.pointerId)) {
    pts3.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pinch3 && pts3.size === 2) {
      const s = twoFingers(pts3);
      viewer.zoom(-Math.log(s.d / Math.max(1, pinch3.d)) / 0.0015);
      viewer.pan(s.x - pinch3.x, s.y - pinch3.y);
      pinch3 = s;
      invalidate();
      return;
    }
  }
  if (drag && !e.buttons) endDrag(e); // button already released: let go
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    drag.moved ||= Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > CLICK_PX;
    if (drag.moved) {
      clearTimeout(press3);
      v3.classList.add("drag");
      drag.pan ? viewer.pan(dx, dy) : viewer.orbit(dx, dy);
      invalidate();
    }
  } else if (state.scrub && e.pointerType === "mouse") {
    const r = v3.getBoundingClientRect();
    setSlice(viewer.pick_slice(e.clientX - r.left, e.clientY - r.top));
  } else if (dotPending) {
    const r = v3.getBoundingClientRect();
    hoverDot(viewer.pick_cut(e.clientX - r.left, e.clientY - r.top));
  }
});
const endDrag = (e) => {
  clearTimeout(press3);
  pts3.delete(e.pointerId);
  if (pts3.size < 2) pinch3 = null;
  if (drag && !drag.moved && e.type === "pointerup" && e.button === 0 && state.scrub) toggle("scrub", false);
  // right-click: a measuring dot where the cursor meets the cut plane
  if (drag && !drag.moved && e.type === "pointerup" && e.button === 2) dot3(e);
  drag = null;
  v3.classList.remove("drag");
};
v3.addEventListener("pointerup", endDrag);
v3.addEventListener("pointercancel", endDrag);
v3.addEventListener("lostpointercapture", endDrag);
v3.addEventListener("contextmenu", (e) => e.preventDefault());
v3.addEventListener("dblclick", () => { viewer.reset_view(); invalidate(); });
v3.addEventListener("wheel", (e) => {
  e.preventDefault();
  viewer.zoom(e.deltaY * (e.deltaMode ? 30 : 1));
  invalidate();
}, { passive: false });

// ---- slice ruler ----

const rulerPick = (e) => {
  const r = ruler.getBoundingClientRect();
  setSlice(Math.floor((1 - (e.clientY - r.top - PAD) / rulerSpan()) * state.n), true);
};
ruler.addEventListener("pointerdown", (e) => { ruler.setPointerCapture(e.pointerId); rulerPick(e); });
ruler.addEventListener("pointermove", (e) => { if (ruler.hasPointerCapture(e.pointerId)) rulerPick(e); });

// ---- slice view: hover probes HU, drag sets window/level, wheel steps,
// ctrl-wheel / pinch zooms about the cursor, shift- or right-drag pans ----

function zoomSlice(factor, x, y) {
  const r = v2.getBoundingClientRect();
  viewer.zoom_slice(factor, x ?? r.width / 2, y ?? r.height / 2);
  readout();
  invalidate();
}

v3.addEventListener("pointerleave", () => hoverDot(null));

// ---- toolbar and keys ----

$("preset").append(...Viewer.presets().map((n, i) => new Option(n, i)));
$("preset").addEventListener("change", (e) => { viewer.set_preset(+e.target.value); e.target.blur(); invalidate(); });

$("window").append(...Object.keys(WINDOWS).map((n) => new Option(n, n)), Object.assign(new Option("custom", "custom"), { hidden: true }));
$("window").addEventListener("change", (e) => { setWindow(...WINDOWS[e.target.value], e.target.value); e.target.blur(); });

for (const key of Object.keys(switches)) {
  if (key === "labels") continue;
  $(key).addEventListener("click", (e) => e.target.dataset.v && toggle(key, e.target.dataset.v === "1"));
}
// the help overlay starts open, except on a touch screen, where there is less room
try { toggle("help", (localStorage.getItem("ct.help") ?? String(+!TOUCH)) !== "0"); } catch { toggle("help", !TOUCH); }
$("axis").addEventListener("click", (e) => e.target.dataset.v && setAxis(+e.target.dataset.v));

// Header buttons never keep keyboard focus: a focused button would also be "clicked" by
// the next space / enter, on top of that key's own shortcut (space = scrub).
document.querySelector("header").addEventListener("mousedown", (e) => { if (e.target.tagName === "BUTTON") e.preventDefault(); });
document.querySelector("header").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") e.target.blur(); });
addEventListener("keyup", (e) => { if (e.key === " " && e.target.tagName !== "SELECT") e.preventDefault(); });

addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === "arrowup" || k === "arrowdown") setSlice(state.k + (k === "arrowup" ? 1 : -1) * (e.shiftKey ? 10 : 1), true);
  else if (k === " ") toggle("scrub", !state.scrub);
  else if (k === "f") toggle("below", !state.below);
  else if (k === "c") toggle("cap", !state.cap);
  else if (k === "m") cycleLabels();
  else if (k === "l") toggle("quad", !state.quad);
  else if (k === "escape" || k === "backspace") { clearDots(); if (k === "escape" && pinIds) pinLegend(null); }
  else if (k === "+" || k === "=") zoomSlice(1.5);
  else if (k === "-") zoomSlice(1 / 1.5);
  else if (k === "0") { viewer.reset_slice_view(); readout(); invalidate(); }
  else if (k === "h" || k === "?") toggle("help", !state.help);
  else if ("xyz".includes(k)) setAxis("xyz".indexOf(k));
  else if (k === "r") { viewer.reset_view(); invalidate(); }
  else if (k >= "1" && k <= "9" && +k <= $("preset").length) { $("preset").value = +k - 1; viewer.set_preset(+k - 1); invalidate(); }
  else return;
  e.preventDefault();
});

// ---- loading ----

// Yield to the event loop without the timer clamp, so decoding stays near full speed.
const yieldNow = (() => {
  const ch = new MessageChannel();
  let done;
  ch.port1.onmessage = () => done();
  return () => new Promise((r) => { done = r; ch.port2.postMessage(0); });
})();

function progress(p) {
  const el = $("progress");
  el.classList.toggle("on", p !== null);
  if (p !== null) el.style.width = `${p * 100}%`;
}

// The pig climbs out of the bucket at a steady pace, not in step with the bar: downloading and
// decoding run at very different speeds on different phones and networks, so the bar can crawl
// and then jump. It walks along an estimate of the whole load's time (download time from the
// download rate, decoding from a first guess corrected once decoding starts), never past 97 %;
// when the scan is ready it finishes the last bit (pigDone).
const pig = { t0: 0, shown: 0, raf: 0, f: 0, d: 0, tDl: 0, tDec: 0 };
const DECODE_GUESS = TOUCH ? 2500 : 1500; // ms; replaced by the measured rate once decoding runs
function pigStart() {
  cancelAnimationFrame(pig.raf);
  Object.assign(pig, { t0: performance.now(), shown: 0, f: 0, d: 0, tDl: 0, tDec: 0 });
  const tick = () => {
    const now = performance.now(), t = now - pig.t0;
    let left;
    if (!pig.tDl) {
      // downloading: the rest of it at the rate so far, plus the decoding guess
      const dl = pig.f > 0.02 ? (t / pig.f) * (1 - pig.f) : Math.max(800, 1500 - t);
      left = dl + DECODE_GUESS;
    } else {
      const td = now - pig.tDec;
      const dec = pig.d > 0.1 ? td / pig.d : Math.max(DECODE_GUESS, td + 300);
      left = Math.max(0, dec - td);
    }
    const target = t / (t + left);
    // steady: never back, and never more than a little ahead of the last frame
    pig.shown = Math.min(0.97, Math.max(pig.shown, Math.min(target, pig.shown + 0.02)));
    $("loader").style.setProperty("--p", pig.shown);
    pig.raf = requestAnimationFrame(tick);
  };
  tick();
}
function pigDone() {
  cancelAnimationFrame(pig.raf);
  $("loader").style.setProperty("--p", 1);
}

async function fetchBytes(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const total = +res.headers.get("content-length");
  if (!total || !res.body) return new Uint8Array(await res.arrayBuffer());
  const chunks = [];
  let n = 0;
  for (const reader = res.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.length;
    onProgress(Math.min(1, n / total));
  }
  const out = new Uint8Array(n);
  chunks.reduce((o, c) => (out.set(c, o), o + c.length), 0);
  return out;
}

async function load(getBytes, scan = {}) {
  const token = ++state.load;
  clearDots();
  const live = () => token === state.load;
  $("msg").textContent = "";
  // the loading screen covers the stage from the first byte; a scan that fails to arrive
  // leaves the one on screen as it was
  const had = stage.classList.contains("ready"), oldMeta = $("meta").textContent;
  let begun = false, shown = false;
  // the scan's size line shows with the scan, not while the pig is still on screen
  $("meta").textContent = "";
  stage.classList.remove("ready");
  stage.classList.add("loading");
  pigStart();
  // "preparing sample" then one, two, three dots, over and over (the span keeps its width)
  const dots = $("loader").querySelector(".ell");
  let tick = 0;
  const dotting = setInterval(() => { dots.textContent = ".".repeat(++tick % 4).padEnd(3); }, 350);
  dots.textContent = "   ";
  progress(0.01);
  try {
    const bytes = await getBytes((f) => { if (live()) { pig.f = f; progress(0.85 * f); } });
    if (!live()) return;
    begun = true;
    pig.tDl = pig.tDec = performance.now();
    viewer.begin_load(bytes);
    setLabels(null);
    setLabelmap([]);
    resetTools();
    status("");
    state.n = 0;
    stage.classList.remove("ready");
    frame(0);
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return;
      p = viewer.load_step();
      pig.d = p;
      progress(0.85 + 0.15 * p);
    }
    const i = viewer.info();
    state.dims = [i[0], i[1], i[2]];
    state.spacing = [i[3], i[4], i[5]];
    setAxis(state.axis);
    const meta = `${i[0]} × ${i[1]} × ${i[2]}    ${Array.from(i.slice(3, 6), (v) => v.toFixed(2)).join(" × ")} mm`;
    stage.classList.add("ready");
    // let the pig finish climbing out before the scan shows
    pigDone();
    shown = true;
    setTimeout(() => { if (live()) { stage.classList.remove("loading"); $("meta").textContent = meta; } }, 450);
    readout();
    state.scan = scan;
    for (const b of $("tools").querySelectorAll("button")) b.disabled = false;
    await loadLabels(scan, live);
  } catch (err) {
    if (live()) $("msg").textContent = String(err.message ?? err);
    if (live() && had && !begun) { stage.classList.add("ready"); $("meta").textContent = oldMeta; }
  } finally {
    clearInterval(dotting);
    if (live() && !shown) { cancelAnimationFrame(pig.raf); stage.classList.remove("loading"); }
    if (live()) progress(null);
  }
}

async function loadLabels(scan, live = () => true) {
  const set = scan;
  setLabels(null);
  otherMap = null;
  viewer.clear_labelmap();
  setLabelmap([]);
  invalidate();
  if (set.lines) {
    const doc = await fetch(set.lines, { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (!live()) return;
    if (doc) {
      try { viewer.set_mma_json(JSON.stringify(doc)); } catch {}
    }
    setLabels(parseLabels(doc, state.dims));
    measureGaps();
    invalidate();
  }
  if (set.labelmap) {
    const map = await fetchBytes(set.labelmap, () => {}).catch(() => null);
    if (!live() || !map) return;
    await yieldNow();
    setLabelmap(Array.from(viewer.set_labelmap(map)));
    measureGaps();
    invalidate();
  }
  // the other network's stored result: fetched behind the first one and kept in the core,
  // so the model line switches to it without a run
  otherMap = set.labelmap2 ? fetchBytes(set.labelmap2, () => {}).then((b) => { if (live()) viewer.keep_m1_labelmap(b); }).catch(() => {}) : null;
}
let otherMap = null;

// ---- tools panel: the MMA tracer and the two motor cortex finders (Rust/WASM) ----
// One row per tool: a dot that shows / hides its result, a run button and the last result.

// The two whole-brain networks; the `33` / `101` button on the whole brain row switches.
const M1_CLASSICAL_TPL = new URL("models/m1_classical_tpl.bin", location.href).href;
const scanName = () => state.scan?.name || $("scan").selectedOptions[0]?.textContent || "scan";
const volumes = ([l, r, cut]) => ({
  ok: l + r > 0,
  text: l + r > 0 ? `L ${l.toFixed(1)} · R ${r.toFixed(1)} cm³` : "not found",
  note: cut ? "scan stops below the top of the head, motor strip incomplete" : "",
});
async function fetchInto(url, what, set) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${what}: HTTP ${r.status}`);
  set(new Uint8Array(await r.arrayBuffer()));
}
let mmaJson = null;
const TOOLS = {
  mma: {
    name: "MMA trace",
    what: "traced artery length",
    prep: async () => {},
    begin: () => viewer.begin_segment_mma(scanName()),
    step: () => viewer.segment_mma_step(),
    finish() {
      const raw = viewer.mma_result_json();
      if (!raw) throw new Error("no result");
      mmaJson = raw;
      const doc = JSON.parse(raw);
      setLabels(parseLabels(doc, state.dims));
      const len = (side) => (doc.sides?.[side]?.segments ?? []).reduce((a, s) => a + (s.length_mm || 0), 0);
      const [l, r] = [len("left"), len("right")];
      return { ok: l + r > 0, text: l + r > 0 ? `L ${l.toFixed(0)} · R ${r.toFixed(0)} mm` : "not found", note: "" };
    },
  },
  ai: {
    name: "whole brain",
    what: "motor cortex (M1) volume",
    prep: async () => {
      const net = MODELS[state.model];
      if (viewer.m1_classes() !== net.classes) await fetchInto(new URL(net.file, location.href).href, "model file", (b) => viewer.set_m1_weights(b));
    },
    begin: () => viewer.begin_segment_m1(false),
    step: () => viewer.segment_m1_step(),
    finish: () => volumes(viewer.m1_stats()),
  },
  cl: {
    name: "motor cortex (classical)",
    what: "motor cortex (M1) volume",
    prep: async () => viewer.has_m1_classical_template() || fetchInto(M1_CLASSICAL_TPL, "template file", (b) => viewer.set_m1_classical_template(b)),
    begin: () => viewer.begin_segment_m1_classical(),
    step: () => viewer.segment_m1_classical_step(),
    finish: () => volumes(viewer.m1_classical_stats()),
  },
};
const toolRow = (id) => $("tools").querySelector(`[data-t="${id}"]`);

function resetTools() {
  mmaJson = null;
  for (const row of $("tools").querySelectorAll(".tool")) {
    row.classList.remove("done", "miss");
    const out = row.querySelector("output");
    out.textContent = out.title = "";
    delete out.dataset.tip;
  }
  for (const el of $("tools").querySelectorAll(".mode")) el.hidden = true;
  netOut = {};
  for (const b of $("tools").querySelectorAll('button:not(.tab):not([data-a="panel"])')) b.disabled = true;
  $("cmp").hidden = true;
  gapSel = null;
  measureGaps();
}

// The whole brain row's result text per network, so a switch back shows it again.
let netOut = {};
const rowOut = (row) => { const o = row.querySelector("output"); return { text: o.textContent, title: o.title || o.dataset.tip || "", done: row.classList.contains("done"), miss: row.classList.contains("miss") }; };
// Switch the network. A result this scan already has (from a run, or stored with the scan)
// is shown again as it is; only a network not run yet on this scan runs.
async function pickModel(model) {
  if (toolBusy || model === state.model || !state.n) return;
  const row = toolRow("ai"), out = row.querySelector("output"), token = state.load;
  netOut[state.model] = rowOut(row);
  state.model = model;
  applyShow();
  await otherMap; // the stored result may still be on its way
  if (token !== state.load || state.model !== model || toolBusy) return;
  if (!viewer.show_m1_kept(MODELS[model].classes)) { runTool("ai"); return; }
  const was = netOut[model] ?? { text: "", title: "", done: false, miss: false };
  out.textContent = was.text;
  out.title = was.title;
  delete out.dataset.tip;
  row.classList.toggle("done", was.done);
  row.classList.toggle("miss", was.miss);
  setLabelmap(Array.from(viewer.labelmap_ids()));
  state.vis.ai = true;
  if (!state.labels) toggle("labels", true);
  const d = viewer.m1_agreement();
  $("cmp").hidden = !(d >= 0 && was.done && toolRow("cl").classList.contains("done"));
  $("cmp").textContent = `Dice ${d.toFixed(2)}`;
  measureGaps();
  readout();
  invalidate();
}

let toolBusy = false;
async function runTool(id) {
  if (toolBusy || !state.n) return false;
  const tool = TOOLS[id], row = toolRow(id), btn = row.querySelector('[data-a="run"]'), out = row.querySelector("output");
  const word = btn.textContent;
  const token = state.load;
  const live = () => token === state.load;
  toolBusy = true;
  row.classList.add("busy");
  row.classList.remove("miss");
  btn.textContent = "0%";
  progress(0.02);
  try {
    await tool.prep();
    if (!live()) return false;
    const t0 = performance.now();
    tool.begin();
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return false;
      p = tool.step();
      progress(Math.max(0.02, p));
      btn.textContent = `${Math.round(100 * Math.min(p, 0.99))}%`;
    }
    const res = tool.finish();
    setLabelmap(Array.from(viewer.labelmap_ids()));
    state.vis[id] = true;
    if (!state.labels) toggle("labels", true);
    else { applyShow(); invalidate(); }
    // the row shows a tick; the numbers are in its tooltip, so the panel stays narrow
    out.textContent = res.ok ? "✓" : "none";
    out.title = `${res.ok ? `${tool.what}: ${res.text}` : "not found"}\ntook ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    row.classList.add("done");
    row.classList.toggle("miss", !res.ok);
    const d = viewer.m1_agreement();
    $("cmp").hidden = !(d >= 0 && toolRow("ai").classList.contains("done") && toolRow("cl").classList.contains("done"));
    $("cmp").textContent = `Dice ${d.toFixed(2)}`;
    $("cmp").title = "overlap of the whole-brain M1 and the classical M1 (1 = identical)";
    measureGaps();
    invalidate();
    status(res.note, { hold: 12000 });
    return true;
  } catch (err) {
    if (live()) {
      out.textContent = "failed";
      out.title = String(err.message ?? err);
      row.classList.add("miss");
      status(`${tool.name} failed: ${err.message ?? err}`, { error: true, hold: 8000 });
    }
    return false;
  } finally {
    toolBusy = false;
    row.classList.remove("busy");
    btn.textContent = word;
    if (live()) progress(null);
  }
}

$("tools").addEventListener("click", (e) => {
  const hit = e.target.closest("[data-a]"), act = hit?.dataset.a, id = e.target.closest(".tool")?.dataset.t;
  if (act === "tab") $("tools").classList.toggle("shut");
  else if (act === "run") runTool(id);
  else if (act === "measure") measure();
  else if (act === "gap") goGap(hit.dataset.s, +hit.dataset.r);
  else if (act === "panel") {
    if (state.panel === hit.dataset.v) return;
    state.panel = hit.dataset.v;
    if (state.panel === "routes" && pinIds?.some(isBrain)) pinLegend(null); // a kept brain structure would leave nothing drawn
    applyShow();
    readout();
    invalidate();
  }
  else if (act === "gmode" || act === "topk") {
    if (act === "gmode") { state.gapMode = hit.dataset.v; gapSel = null; }
    else state.topK = +hit.dataset.v;
    state.gap = true;
    measureGaps();
    placeGaps2d();
    invalidate();
  }
  else if (act === "gapvis") {
    if (!state.labels) { state.gap = true; toggle("labels", true); }
    else { state.gap = !state.gap; applyShow(); invalidate(); }
  }
  else if (act === "net") {
    pickModel(e.target.dataset.v);
  }
  else if (act === "bmode") {
    state.brainMode = e.target.dataset.v;
    state.vis.ai = true;
    if (!state.labels) toggle("labels", true);
    else { applyShow(); readout(); invalidate(); }
  }
  else if (act === "vis") {
    // with labels switched off (key M), a dot switches them back on with just this row
    if (!state.labels) { for (const t of Object.keys(state.vis)) state.vis[t] = t === id; toggle("labels", true); }
    else { state.vis[id] = !state.vis[id]; applyShow(); readout(); invalidate(); }
  }
});
// A mouse over a row of the list previews the way to that spot.
const hoverGap = (e) => {
  const row = e.pointerType === "touch" ? null : e.target.closest?.(".gr");
  const next = row ? { side: row.dataset.s, rank: +row.dataset.r } : null;
  if (next?.side === gapHover?.side && next?.rank === gapHover?.rank) return;
  gapHover = next;
  drawGaps();
  placeGaps2d();
  invalidate();
};
$("gaps").addEventListener("pointerover", hoverGap);
$("gaps").addEventListener("pointerleave", hoverGap);
// The panel sits in the 3D view: keep its clicks from orbiting or scrubbing, and its
// buttons from taking keyboard focus (space would press them again).
for (const type of ["pointerdown", "pointermove", "dblclick", "wheel"]) $("tools").addEventListener(type, (e) => e.stopPropagation());
$("tools").addEventListener("mousedown", (e) => e.preventDefault());

// ?data=<url>: list scans from another server's scans.json (tools/serve_data.py, usually
// through an SSH tunnel). Paths in a scans.json resolve against the file they came from.
const DATA = new URLSearchParams(location.search).get("data");
const scansUrl = new URL("scans.json", DATA ? DATA.replace(/\/?$/, "/") : location.href).href;
const scans = await fetch(scansUrl).then((r) => (r.ok ? r.json() : [])).catch(() => []);
for (const s of scans) {
  for (const k of ["file", "lines", "labelmap", "labelmap2"]) if (s[k]) s[k] = new URL(s[k], scansUrl).href;
}
$("scan").append(...scans.map((s) => new Option(s.name, s.file)));
const loadScan = (s) => load((p) => fetchBytes(s.file, p), s);
$("scan").addEventListener("change", (e) => { const s = scans.find((s) => s.file === e.target.value); e.target.blur(); if (s) loadScan(s); });

addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (!file) return;
  const opt = new Option(file.name.replace(/\.nii(\.gz)?$/, ""), "", true, true);
  opt.disabled = true;
  $("scan").append(opt);
  load(async () => new Uint8Array(await file.arrayBuffer()), { name: file.name.replace(/\.nii(\.gz)?$/, "") });
});

// ---- tooltips: every `title` is shown by our own box, sooner than the browser's ----
{
  const tip = document.body.appendChild(Object.assign(document.createElement("div"), { id: "tip" }));
  let timer = 0, cur = null, warm = 0;
  const hide = () => { clearTimeout(timer); cur = null; if (tip.classList.contains("on")) warm = performance.now(); tip.classList.remove("on"); };
  const show = (el) => {
    tip.textContent = el.dataset.tip;
    tip.classList.add("on");
    // a row laid out through its cells (display: contents) has no box of its own: use the cells'
    let r = el.getBoundingClientRect();
    if (!r.width && !r.height && el.children.length) {
      const rs = [...el.children].map((c) => c.getBoundingClientRect()).filter((c) => c.width || c.height);
      if (rs.length) {
        const left = Math.min(...rs.map((c) => c.left)), top = Math.min(...rs.map((c) => c.top));
        r = new DOMRect(left, top, Math.max(...rs.map((c) => c.right)) - left, Math.max(...rs.map((c) => c.bottom)) - top);
      }
    }
    const w = tip.offsetWidth, h = tip.offsetHeight;
    const x = Math.max(6, Math.min(innerWidth - w - 6, r.left + r.width / 2 - w / 2));
    const y = r.bottom + 8 + h > innerHeight ? r.top - h - 8 : r.bottom + 8;
    tip.style.transform = `translate(${Math.round(x)}px, ${Math.round(Math.max(6, y))}px)`;
  };
  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch") return hide(); // no hover on a touch screen
    const el = e.target.closest?.("[title], [data-tip]");
    // take the text out of `title`, so the browser's own tooltip never shows
    if (el?.title) { el.dataset.tip = el.title; el.removeAttribute("title"); if (!el.getAttribute("aria-label") && !el.textContent.trim()) el.setAttribute("aria-label", el.dataset.tip); }
    if (el === cur) return;
    hide();
    if (!el?.dataset.tip || el.tagName === "SELECT") return;
    cur = el;
    // a second tooltip right after the first comes at once
    timer = setTimeout(() => cur === el && el.isConnected && show(el), performance.now() - warm < 600 ? 0 : 280);
  });
  for (const ev of ["pointerdown", "keydown", "wheel", "blur"]) addEventListener(ev, hide, true);
  document.addEventListener("pointerleave", hide);
}

layout();
// a phone starts with the tools panel folded and with a lighter scan (a fifth of the slices)
$("tools").classList.toggle("shut", SMALL());
const first = (TOUCH && SMALL() && scans.find((s) => /ncct/i.test(s.name))) || scans[0];
if (first) $("scan").value = first.file;
if (first) loadScan(first);
else { stage.classList.remove("loading"); $("msg").textContent = "drop a .nii or .nii.gz file"; }
