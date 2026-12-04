import init, { Viewer } from "./pkg/ctview.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), canvas = $("gl"), v3 = $("v3"), v2 = $("v2");
const ruler = $("ruler"), mark = $("mark"), fill = $("fill");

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
const viewer = new Viewer(canvas);
window.viewer = viewer; // for the console

const state = {
  dims: [0, 0, 0], spacing: [1, 1, 1], axis: 2, n: 0, k: 0,
  scrub: false, live: false, show: "all", scan: null, below: true, cap: true, help: true, labels: true,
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
  for (const row of Array.isArray(rows) ? rows : []) {
    const m = /^#([0-9a-f]{6})$/i.exec(row.color ?? "");
    if (!(row.id > 0 && row.id < 256) || !m) continue;
    table.set(row.id, row);
    lut.set([0, 2, 4].map((i) => parseInt(m[1].slice(i, i + 2), 16)), 4 * row.id);
  }
}
// Which labels are drawn: "all", one group, or "off". Groups go by the table's abbrev,
// so the MMA groove maps (ids 5, 6) belong to "mma".
const GROUPS = { mma: (id) => /^MMA/.test(table.get(id)?.abbrev ?? ""), m1: (id) => table.get(id)?.abbrev === "M1" };
const shown = (id) => state.show === "all" || !!GROUPS[state.show]?.(id);
const linesShown = () => state.show === "all" || state.show === "mma";
function applyShow() {
  const masked = lut.slice();
  for (let id = 1; id < 256; id++) if (!shown(id)) masked[4 * id + 3] = 0;
  viewer.set_label_colors(masked);
  viewer.set_labels(linesShown() ? lineData : new Float32Array(0));
  for (const li of $("legend").children) li.hidden = !shown(+li.dataset.id);
  for (const b of $("labels").querySelectorAll("button")) b.classList.toggle("on", b.dataset.v === (state.labels ? state.show : "off"));
}
function setShow(v) {
  if (v !== "off") state.show = v;
  applyShow();
  toggle("labels", v !== "off");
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
  $("legend").replaceChildren(...ids.map((id) => {
    const li = document.createElement("li"), sw = document.createElement("i");
    sw.style.background = table.get(id)?.color ?? "#888";
    li.dataset.id = id;
    li.hidden = !shown(id);
    li.append(sw, shortName(id));
    return li;
  }));
  labelState();
}

function labelState() {
  const any = !!labels || mapIds.length > 0;
  $("labels").classList.toggle("na", !any);
  $("labels").title = any ? "key M cycles · which labels to draw" : "no labels for this scan";
  $("legend").hidden = !state.labels;
}

let lineData = new Float32Array(0);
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
  const lines = [];
  for (const side of labels?.sides ?? []) {
    for (const { points } of side.segments) {
      for (let i = 1; i < points.length; i++) lines.push(...points[i - 1], ...points[i]);
    }
  }
  lineData = new Float32Array(lines);
  viewer.set_labels(linesShown() ? lineData : new Float32Array(0));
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
    for (const side of labels.sides) {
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
  readout();
  invalidate();
}
new ResizeObserver(layout).observe(stage);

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
  $("pos").textContent = `${state.k + 1} / ${state.n}\n${"xyz"[state.axis]} ${((state.k + 0.5) * state.spacing[state.axis]).toFixed(1)} mm`;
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
  $("below").querySelectorAll("button").forEach((b, i) => { b.textContent = sides[i]; });
  for (const [k, v] of Object.entries(edge)) v2.querySelector(`.o.${k}`).textContent = v;
  $("end-lo").textContent = sides[0][0].toUpperCase();
  $("end-hi").textContent = sides[1][0].toUpperCase();
  toggle("below", below);
}

// Header on/off switches; each element id doubles as the state key.
const switches = {
  scrub: () => {},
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
v3.addEventListener("pointerdown", (e) => {
  v3.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: false, pan: e.button !== 0 || e.shiftKey };
});
v3.addEventListener("pointermove", (e) => {
  if (drag && !e.buttons) endDrag(e); // button already released: let go
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    drag.moved ||= Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) > CLICK_PX;
    if (drag.moved) {
      v3.classList.add("drag");
      drag.pan ? viewer.pan(dx, dy) : viewer.orbit(dx, dy);
      invalidate();
    }
  } else if (state.scrub && e.pointerType === "mouse") {
    const r = v3.getBoundingClientRect();
    setSlice(viewer.pick_slice(e.clientX - r.left, e.clientY - r.top));
  }
});
const endDrag = (e) => {
  if (drag && !drag.moved && e.type === "pointerup" && e.button === 0 && state.scrub) toggle("scrub", false);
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

let wl = null, wheel = 0;
v2.addEventListener("pointerdown", (e) => {
  v2.setPointerCapture(e.pointerId);
  wl = { x: e.clientX, y: e.clientY, pan: e.button !== 0 || e.shiftKey };
});
v2.addEventListener("contextmenu", (e) => e.preventDefault());
v2.addEventListener("dblclick", () => { viewer.reset_slice_view(); readout(); invalidate(); });
v2.addEventListener("pointermove", (e) => {
  if (wl && !e.buttons) wl = null; // button already released: let go
  if (wl) {
    const dx = e.clientX - wl.x, dy = e.clientY - wl.y;
    wl.x = e.clientX; wl.y = e.clientY;
    if (wl.pan) {
      viewer.pan_slice(dx, dy);
      invalidate();
    } else {
      const gain = Math.max(1, state.width / 150);
      setWindow(state.level + dy * gain * 0.5, state.width + dx * gain);
    }
    return;
  }
  const r = v2.getBoundingClientRect();
  const p = viewer.probe(e.clientX - r.left, e.clientY - r.top);
  const named = p[4] && state.labels && shown(p[4]) ? `${labelName(p[4])}\n` : "";
  $("hu").textContent = p.length ? `${named}x ${p[0]}  y ${p[1]}  z ${p[2]}\n${p[3]} HU` : "";
});
v2.addEventListener("pointerup", () => { wl = null; });
v2.addEventListener("pointercancel", () => { wl = null; });
v2.addEventListener("pointerleave", () => { $("hu").textContent = ""; });
v2.addEventListener("wheel", (e) => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {
    const r = v2.getBoundingClientRect();
    zoomSlice(Math.exp(-e.deltaY * (e.deltaMode ? 30 : 1) * 0.01), e.clientX - r.left, e.clientY - r.top);
    return;
  }
  wheel -= e.deltaY * (e.deltaMode ? 30 : 1);
  const steps = Math.trunc(wheel / 50);
  if (steps) { wheel -= steps * 50; setSlice(state.k + steps, true); }
}, { passive: false });

// ---- toolbar and keys ----

$("preset").append(...Viewer.presets().map((n, i) => new Option(n, i)));
$("preset").addEventListener("change", (e) => { viewer.set_preset(+e.target.value); e.target.blur(); invalidate(); });

$("window").append(...Object.keys(WINDOWS).map((n) => new Option(n, n)), Object.assign(new Option("custom", "custom"), { hidden: true }));
$("window").addEventListener("change", (e) => { setWindow(...WINDOWS[e.target.value], e.target.value); e.target.blur(); });

for (const key of Object.keys(switches)) {
  if (key === "labels") continue;
  $(key).addEventListener("click", (e) => e.target.dataset.v && toggle(key, e.target.dataset.v === "1"));
}
$("labels").addEventListener("click", (e) => e.target.dataset.v && setShow(e.target.dataset.v));
try { toggle("help", localStorage.getItem("ct.help") !== "0"); } catch { toggle("help", true); }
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
  else if (k === "m") { const o = ["all", "mma", "m1", "off"]; setShow(o[(o.indexOf(state.labels ? state.show : "off") + 1) % 4]); }
  else if (k === "s") segmentMma();
  else if (k === "g") { if (e.shiftKey) segmentM1Classical(); else segmentM1(); }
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
  const live = () => token === state.load;
  $("msg").textContent = "";
  progress(0.01);
  try {
    const bytes = await getBytes((f) => live() && progress(0.4 * f));
    if (!live()) return;
    viewer.begin_load(bytes);
    setLabels(null);
    setLabelmap([]);
    mmaJson = null;
    state.live = false;
    $("mma").querySelector('[data-a="dl"]').hidden = true;
    for (const [b, word] of ACTIONS) { b.disabled = true; b.textContent = word; b.classList.remove("done"); }
    status("");
    state.n = 0;
    stage.classList.remove("ready");
    frame(0);
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return;
      p = viewer.load_step();
      progress(0.4 + 0.6 * p);
    }
    const i = viewer.info();
    state.dims = [i[0], i[1], i[2]];
    state.spacing = [i[3], i[4], i[5]];
    setAxis(state.axis);
    $("meta").textContent = `${i[0]} × ${i[1]} × ${i[2]}    ${Array.from(i.slice(3, 6), (v) => v.toFixed(2)).join(" × ")} mm`;
    stage.classList.add("ready");
    readout();
    state.scan = scan;
    for (const [b] of ACTIONS) b.disabled = false;
    await loadLabels(scan, live);
  } catch (err) {
    if (live()) $("msg").textContent = String(err.message ?? err);
  } finally {
    if (live()) progress(null);
  }
}

async function loadLabels(scan, live = () => true) {
  const set = scan;
  setLabels(null);
  viewer.clear_labelmap();
  setLabelmap([]);
  invalidate();
  if (set.lines) {
    const doc = await fetch(set.lines, { cache: "no-cache" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (!live()) return;
    setLabels(parseLabels(doc, state.dims));
    invalidate();
  }
  if (set.labelmap) {
    const map = await fetchBytes(set.labelmap, () => {}).catch(() => null);
    if (!live() || !map) return;
    await yieldNow();
    setLabelmap(Array.from(viewer.set_labelmap(map)));
    invalidate();
  }
}

// ---- in-browser connected MMA segmentation (Rust/WASM) ----

const ACTIONS = [["mma", "run", "trace"], ["m1", "run", "find"], ["m1", "classic", "classic"]].map(([id, a, word]) => [$(id).querySelector(`[data-a="${a}"]`), word]);
let mmaJson = null;
let mmaBusy = false;

// After a run, make sure its result is drawn: keep the current choice if it includes
// the group, else show everything.
function reveal(group) {
  setShow(state.labels && state.show === group ? group : "all");
}

async function segmentMma() {
  if (mmaBusy || m1Busy || !state.n) return;
  const token = state.load;
  const live = () => token === state.load;
  const runBtn = $("mma").querySelector('[data-a="run"]');
  const dlBtn = $("mma").querySelector('[data-a="dl"]');
  mmaBusy = true;
  runBtn.classList.add("busy");
  runBtn.textContent = "0%";
  dlBtn.hidden = true;
  status("tracing the middle meningeal artery…");
  progress(0.02);
  const t0 = performance.now();
  try {
    const scanLabel = state.scan?.name || $("scan").selectedOptions[0]?.textContent || "scan";
    viewer.begin_segment_mma(scanLabel);
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return;
      p = viewer.segment_mma_step();
      progress(Math.max(0.02, p));
      runBtn.textContent = `${Math.round(100 * Math.min(p, 0.99))}%`;
    }
    if (!live()) return;
    const raw = viewer.mma_result_json();
    if (!raw) throw new Error("no result");
    mmaJson = raw;
    const doc = JSON.parse(raw);
    setLabels(parseLabels(doc, state.dims));
    setLabelmap(Array.from(viewer.labelmap_ids()));
    state.live = true;
    reveal("mma");
    dlBtn.hidden = false;
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const len = (side) => (doc.sides?.[side]?.segments ?? []).reduce((a, s) => a + (s.length_mm || 0), 0).toFixed(0);
    status(`MMA traced in ${dt} s · left ${len("left")} mm · right ${len("right")} mm`, { hold: 8000 });
  } catch (err) {
    if (live()) status(`MMA trace failed: ${err.message ?? err}`, { error: true, hold: 8000 });
  } finally {
    mmaBusy = false;
    runBtn.classList.remove("busy");
    runBtn.textContent = "trace";
    runBtn.classList.toggle("done", state.live && live());
    if (live()) progress(null);
  }
}

$("mma").addEventListener("click", (e) => {
  const act = e.target.dataset.a;
  if (act === "run") segmentMma();
  else if (act === "dl" && mmaJson) {
    const stem = (state.scan?.name || $("scan").selectedOptions[0]?.textContent || "scan").replace(/\s+/g, "_");
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(new Blob([mmaJson], { type: "application/json" })),
      download: `${stem}.mma.json`,
    });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
});

// ---- in-browser motor cortex (M1) segmentation (Rust/WASM) ----

const M1_WEIGHTS = new URL("models/m1_unet3d_f16.bin", location.href).href;
const M1_CLASSICAL_TPL = new URL("models/m1_classical_tpl.bin", location.href).href;
let m1Busy = false;

async function segmentM1() {
  if (m1Busy || mmaBusy || !state.n) return;
  const token = state.load;
  const live = () => token === state.load;
  const runBtn = $("m1").querySelector('[data-a="run"]');
  m1Busy = true;
  let done = false;
  runBtn.classList.add("busy");
  runBtn.textContent = "0%";
  status("finding the motor cortex…");
  progress(0.02);
  try {
    if (!viewer.has_m1_weights()) {
      const r = await fetch(M1_WEIGHTS);
      if (!r.ok) throw new Error(`model file: HTTP ${r.status}`);
      viewer.set_m1_weights(new Uint8Array(await r.arrayBuffer()));
      if (!live()) return;
    }
    const t0 = performance.now();
    viewer.begin_segment_m1(false);
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return;
      p = viewer.segment_m1_step();
      progress(Math.max(0.02, p));
      runBtn.textContent = `${Math.round(100 * Math.min(p, 0.99))}%`;
    }
    if (!live()) return;
    setLabelmap(Array.from(viewer.labelmap_ids()));
    reveal("m1");
    done = true;
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const [l, r, cut] = viewer.m1_stats();
    // a scan that stops below the top of the head cannot show the upper strip
    const partial = cut ? " · scan stops below the top of the head, strip incomplete" : "";
    status(l + r > 0
      ? `motor cortex found in ${dt} s · left ${l.toFixed(1)} cm³ · right ${r.toFixed(1)} cm³${partial}`
      : `no motor cortex found (${dt} s)${partial}`, { hold: cut ? 12000 : 8000, error: l + r <= 0 });
  } catch (err) {
    if (live()) status(`motor cortex search failed: ${err.message ?? err}`, { error: true, hold: 8000 });
  } finally {
    m1Busy = false;
    runBtn.classList.remove("busy");
    if (live()) {
      runBtn.textContent = "find";
      runBtn.classList.toggle("done", done);
      progress(null);
    }
  }
}

async function segmentM1Classical() {
  if (m1Busy || mmaBusy || !state.n) return;
  const token = state.load;
  const live = () => token === state.load;
  const runBtn = $("m1").querySelector('[data-a="classic"]');
  m1Busy = true;
  let done = false;
  runBtn.classList.add("busy");
  runBtn.textContent = "0%";
  status("running classical M1 (Diffeomorphic Demons, non-ML)…");
  progress(0.02);
  try {
    if (!viewer.has_m1_classical_template()) {
      const r = await fetch(M1_CLASSICAL_TPL);
      if (!r.ok) throw new Error(`template file: HTTP ${r.status}`);
      viewer.set_m1_classical_template(new Uint8Array(await r.arrayBuffer()));
      if (!live()) return;
    }
    const t0 = performance.now();
    viewer.begin_segment_m1_classical();
    for (let p = 0; p < 1;) {
      await yieldNow();
      if (!live()) return;
      p = viewer.segment_m1_classical_step();
      progress(Math.max(0.02, p));
      runBtn.textContent = `${Math.round(100 * Math.min(p, 0.99))}%`;
    }
    if (!live()) return;
    setLabelmap(Array.from(viewer.labelmap_ids()));
    reveal("m1");
    done = true;
    const dt = ((performance.now() - t0) / 1000).toFixed(1);
    const [l, r, cut] = viewer.m1_classical_stats();
    const partial = cut ? " · scan stops below the top of the head, strip incomplete" : "";
    status(l + r > 0
      ? `classical M1 (non-ML Demons) in ${dt} s · left ${l.toFixed(1)} cm³ · right ${r.toFixed(1)} cm³${partial}`
      : `no classical M1 found (${dt} s)${partial}`, { hold: cut ? 12000 : 8000, error: l + r <= 0 });
  } catch (err) {
    if (live()) status(`classical M1 failed: ${err.message ?? err}`, { error: true, hold: 8000 });
  } finally {
    m1Busy = false;
    runBtn.classList.remove("busy");
    if (live()) {
      runBtn.textContent = "classic";
      runBtn.classList.toggle("done", done);
      progress(null);
    }
  }
}

$("m1").addEventListener("click", (e) => {
  const act = e.target.dataset.a;
  if (act === "run") segmentM1();
  else if (act === "classic") segmentM1Classical();
});

// ?data=<url>: list scans from another server's scans.json (tools/serve_data.py, usually
// through an SSH tunnel). Paths in a scans.json resolve against the file they came from.
const DATA = new URLSearchParams(location.search).get("data");
const scansUrl = new URL("scans.json", DATA ? DATA.replace(/\/?$/, "/") : location.href).href;
const scans = await fetch(scansUrl).then((r) => (r.ok ? r.json() : [])).catch(() => []);
for (const s of scans) {
  for (const k of ["file", "lines", "labelmap"]) if (s[k]) s[k] = new URL(s[k], scansUrl).href;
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

layout();
if (scans.length) loadScan(scans[0]);
else $("msg").textContent = "drop a .nii or .nii.gz file";
