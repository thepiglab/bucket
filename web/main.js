import init, { Viewer } from "./pkg/ctview.js";

const $ = (id) => document.getElementById(id);
const stage = $("stage"), canvas = $("gl"), v3 = $("v3"), v2 = $("v2");
const ruler = $("ruler"), mark = $("mark"), fill = $("fill");
const axes = [...v3.querySelectorAll(".ax")];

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
  pinned: false, below: true, cap: true, help: true,
  level: 40, width: 80,
  load: 0,
};

// ---- rendering: coarse frame now, full-quality frame once input settles ----

let raf = 0, settle = 0;

function frame(quality) {
  viewer.render(quality);
  const tips = state.n ? viewer.axis_tips() : [];
  axes.forEach((el, i) => {
    el.style.visibility = tips.length ? "visible" : "hidden";
    el.style.transform = `translate(${tips[2 * i]}px, ${tips[2 * i + 1]}px) translate(-50%, -50%)`;
  });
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
  mark.classList.toggle("pinned", state.pinned);
  mark.lastElementChild.textContent = state.k + 1;
  fill.style.top = `${state.below ? y : PAD}px`;
  fill.style.bottom = `${state.below ? PAD : h - y}px`;
  const per = rulerSpan() / state.n;
  const step = [1, 5, 10, 50, 100, 500].find((s) => s * per >= 7) ?? 500;
  $("track").style.setProperty("--tick", `${step * per}px`);
  v3.classList.toggle("pinned", state.pinned);
  $("pos").textContent = `${state.k + 1} / ${state.n}\n${"xyz"[state.axis]} ${((state.k + 0.5) * state.spacing[state.axis]).toFixed(1)} mm`;
  $("wl").textContent = `L ${Math.round(state.level)}  W ${Math.round(state.width)}`;
}

function setSlice(k, pin) {
  if (!state.n) return;
  k = Math.max(0, Math.min(state.n - 1, Math.round(k)));
  if (pin !== undefined) state.pinned = pin;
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
  below: (v) => viewer.set_below(v),
  cap: (v) => viewer.set_cap(v),
  help: (v) => {
    stage.classList.toggle("show-help", v);
    try { localStorage.setItem("ct.help", +v); } catch {}
  },
};

function toggle(key, value) {
  state[key] = value;
  for (const b of $(key).querySelectorAll("button")) b.classList.toggle("on", (b.dataset.v === "1") === value);
  switches[key](value);
  readout();
  invalidate();
}

// ---- 3D view: hover scrubs, click pins, drag orbits, wheel zooms ----

let drag = null;
v3.addEventListener("pointerdown", (e) => {
  v3.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, moved: 0, pan: e.button !== 0 || e.shiftKey };
});
v3.addEventListener("pointermove", (e) => {
  if (drag) {
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    drag.moved += Math.abs(dx) + Math.abs(dy);
    if (drag.moved > 3) {
      v3.classList.add("drag");
      drag.pan ? viewer.pan(dx, dy) : viewer.orbit(dx, dy);
      invalidate();
    }
  } else if (!state.pinned && e.pointerType === "mouse") {
    const r = v3.getBoundingClientRect();
    setSlice(viewer.pick_slice(e.clientX - r.left, e.clientY - r.top));
  }
});
const endDrag = (e) => {
  if (drag && drag.moved <= 3 && e.type === "pointerup" && e.button === 0) setSlice(state.k, !state.pinned);
  drag = null;
  v3.classList.remove("drag");
};
v3.addEventListener("pointerup", endDrag);
v3.addEventListener("pointercancel", endDrag);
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

// ---- slice view: hover probes HU, drag sets window/level, wheel steps ----

let wl = null, wheel = 0;
v2.addEventListener("pointerdown", (e) => { v2.setPointerCapture(e.pointerId); wl = { x: e.clientX, y: e.clientY }; });
v2.addEventListener("pointermove", (e) => {
  if (wl) {
    const gain = Math.max(1, state.width / 150);
    setWindow(state.level + (e.clientY - wl.y) * gain * 0.5, state.width + (e.clientX - wl.x) * gain);
    wl = { x: e.clientX, y: e.clientY };
    return;
  }
  const r = v2.getBoundingClientRect();
  const p = viewer.probe(e.clientX - r.left, e.clientY - r.top);
  $("hu").textContent = p.length ? `x ${p[0]}  y ${p[1]}  z ${p[2]}\n${p[3]} HU` : "";
});
v2.addEventListener("pointerup", () => { wl = null; });
v2.addEventListener("pointercancel", () => { wl = null; });
v2.addEventListener("pointerleave", () => { $("hu").textContent = ""; });
v2.addEventListener("wheel", (e) => {
  e.preventDefault();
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
  $(key).addEventListener("click", (e) => e.target.dataset.v && toggle(key, e.target.dataset.v === "1"));
}
try { toggle("help", localStorage.getItem("ct.help") !== "0"); } catch { toggle("help", true); }
$("axis").addEventListener("click", (e) => e.target.dataset.v && setAxis(+e.target.dataset.v));

addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.tagName === "SELECT") return;
  const k = e.key.toLowerCase();
  if (k === "arrowup" || k === "arrowdown") setSlice(state.k + (k === "arrowup" ? 1 : -1) * (e.shiftKey ? 10 : 1), true);
  else if (k === " ") setSlice(state.k, !state.pinned);
  else if (k === "f") toggle("below", !state.below);
  else if (k === "c") toggle("cap", !state.cap);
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

async function load(getBytes) {
  const token = ++state.load;
  const live = () => token === state.load;
  $("msg").textContent = "";
  progress(0.01);
  try {
    const bytes = await getBytes((f) => live() && progress(0.4 * f));
    if (!live()) return;
    viewer.begin_load(bytes);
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
    state.pinned = false;
    setAxis(state.axis);
    $("meta").textContent = `${i[0]} × ${i[1]} × ${i[2]}    ${Array.from(i.slice(3, 6), (v) => v.toFixed(2)).join(" × ")} mm`;
    stage.classList.add("ready");
    readout();
  } catch (err) {
    if (live()) $("msg").textContent = String(err.message ?? err);
  } finally {
    if (live()) progress(null);
  }
}

// ?data=<url>: list scans from another server's scans.json (tools/serve_data.py, usually
// through an SSH tunnel). Paths in a scans.json resolve against the file they came from.
const DATA = new URLSearchParams(location.search).get("data");
const scansUrl = new URL("scans.json", DATA ? DATA.replace(/\/?$/, "/") : location.href).href;
const scans = await fetch(scansUrl).then((r) => (r.ok ? r.json() : [])).catch(() => []);
for (const s of scans) for (const k of ["file", "lines", "labelmap"]) if (s[k]) s[k] = new URL(s[k], scansUrl).href;
$("scan").append(...scans.map((s) => new Option(s.name, s.file)));
$("scan").addEventListener("change", (e) => { const url = e.target.value; e.target.blur(); load((p) => fetchBytes(url, p)); });

addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (!file) return;
  const opt = new Option(file.name.replace(/\.nii(\.gz)?$/, ""), "", true, true);
  opt.disabled = true;
  $("scan").append(opt);
  load(async () => new Uint8Array(await file.arrayBuffer()));
});

layout();
if (scans.length) load((p) => fetchBytes(scans[0].file, p));
else $("msg").textContent = "drop a .nii or .nii.gz file";
