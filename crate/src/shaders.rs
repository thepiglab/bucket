pub const QUAD_VS: &str = r#"#version 300 es
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUV = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}"#;

pub const BLIT_FS: &str = r#"#version 300 es
precision mediump float;
in vec2 vUV;
out vec4 o;
uniform sampler2D uTex;
void main() { o = texture(uTex, vUV); }"#;

pub const LINE_VS: &str = r#"#version 300 es
layout(location = 0) in vec3 aPos;
uniform mat4 uMVP;
uniform vec2 uOffset;   // NDC shift, used to thicken lines
void main() {
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_Position.xy += uOffset * gl_Position.w;
}"#;

pub const LINE_FS: &str = r#"#version 300 es
precision mediump float;
uniform vec4 uColor;
out vec4 o;
void main() { o = uColor; }"#;

/// One orthogonal slice. uOrigin/uU/uV place the viewport's unit square in texture space.
pub const SLICE_FS: &str = r#"#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUV;
out vec4 o;
uniform sampler3D uVol;
uniform vec2 uScale, uCentre;
uniform vec3 uOrigin, uU, uV;
uniform vec2 uWin;
uniform vec3 uBg;
uniform sampler3D uLab;     // label ids / 255
uniform sampler2D uLabLUT;  // colour per id
uniform float uLabOn;
void main() {
  vec2 q = (vUV - 0.5) * uScale + uCentre;
  if (any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) { o = vec4(uBg, 1.0); return; }
  vec3 p = uOrigin + q.x * uU + q.y * uV;
  float h = texture(uVol, p).r;
  vec3 c = vec3(clamp((h - uWin.x) * uWin.y, 0.0, 1.0));
  if (uLabOn > 0.5) {
    int id = int(texture(uLab, p).r * 255.0 + 0.5);
    if (id > 0) {
      vec4 lc = texelFetch(uLabLUT, ivec2(id, 0), 0);
      c = mix(c, lc.rgb, 0.5 * lc.a);
    }
  }
  o = vec4(c, 1.0);
}"#;

/// Single-pass ray marcher over the slab [uLo, uHi] in texture space.
/// Output is premultiplied RGBA.
pub const VOLUME_FS: &str = r#"#version 300 es
precision highp float;
precision highp sampler3D;
in vec2 vUV;
out vec4 o;

uniform sampler3D uVol;    // HU
uniform sampler3D uGrid;   // per-block max HU
uniform sampler2D uTF;
uniform vec3 uEye, uRight, uUp, uFwd;
uniform vec2 uTan;
uniform vec3 uSize;        // mm
uniform vec3 uDims;        // voxels
uniform vec3 uGridDims;
uniform vec3 uLo, uHi;
uniform float uStep;       // mm
uniform float uTFMin;
uniform vec2 uWin;         // lo, 1/width
uniform int uMode;
uniform float uCap;
uniform sampler3D uLab;     // label ids / 255
uniform sampler2D uLabLUT;  // colour per id
uniform float uLabOn;

const float CAP_MIN = -350.0;
const vec2 MIP_WIN = vec2(100.0, 1.0 / 1800.0);
const float BLOCK = 8.0;
const int MAX_STEPS = 4096;

float hu(vec3 p) { return texture(uVol, p).r; }

// Colour of the label at p; alpha 0 where there is none.
// Row 0 of the table is for cut surfaces, row 1 for what a ray meets inside the volume:
// a structure that wraps the others (CSF, white matter) can be left out of row 1.
vec4 label(vec3 p, int row) {
  if (uLabOn < 0.5) return vec4(0.0);
  int id = int(texture(uLab, p).r * 255.0 + 0.5);
  return id > 0 ? texelFetch(uLabLUT, ivec2(id, row), 0) : vec4(0.0);
}

// Distance (mm) to leave the skip-grid cell containing p.
float cellExit(vec3 p, vec3 cell, vec3 cs, vec3 inv) {
  vec3 e = max((cell * cs - p) * inv, ((cell + 1.0) * cs - p) * inv);
  return max(min(min(e.x, e.y), e.z), 0.0);
}

void main() {
  vec2 ndc = vUV * 2.0 - 1.0;
  vec3 rd = normalize(uFwd + ndc.x * uTan.x * uRight + ndc.y * uTan.y * uUp);
  rd += vec3(equal(rd, vec3(0.0))) * 1e-6;
  vec3 ro = uEye / uSize + 0.5;
  vec3 rt = rd / uSize;
  vec3 inv = 1.0 / rt;

  vec3 a = (uLo - ro) * inv, b = (uHi - ro) * inv;
  vec3 tmn = min(a, b), tmx = max(a, b);
  float tn = max(max(tmn.x, tmn.y), tmn.z);
  float tf = min(min(tmx.x, tmx.y), tmx.z);
  if (tn >= tf || tf <= 0.0) { o = vec4(0.0); return; }

  // Where the ray enters through a face that cuts tissue, show the raw slice.
  if (uCap > 0.5 && uMode == 0 && tn > 0.0) {
    vec3 pc = clamp(ro + rt * tn, uLo, uHi);
    float h = hu(pc);
    if (h > CAP_MIN) {
      vec4 lc = label(pc, 0);
      o = vec4(mix(vec3(clamp((h - uWin.x) * uWin.y, 0.0, 1.0)), lc.rgb, 0.5 * lc.a), 1.0);
      return;
    }
  }
  tn = max(tn, 0.0);

  float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  float t = tn + uStep * jitter;
  vec3 cs = BLOCK / uDims;
  vec3 gmax = uGridDims - 1.0;

  if (uMode == 1) {
    float m = -1024.0;
    vec4 lab = vec4(0.0);
    for (int i = 0; i < MAX_STEPS; i++) {
      if (t >= tf) break;
      vec3 p = ro + rt * t;
      vec3 cell = clamp(floor(p / cs), vec3(0.0), gmax);
      if (texelFetch(uGrid, ivec3(cell), 0).r <= m) {
        t += cellExit(p, cell, cs, inv) + uStep * 0.5;
        continue;
      }
      m = max(m, hu(p));
      if (lab.a == 0.0) lab = label(p, 1);
      t += uStep;
    }
    float v = clamp((m - MIP_WIN.x) * MIP_WIN.y, 0.0, 1.0);
    float a = max(v, 0.7 * lab.a);
    o = vec4(mix(vec3(v), lab.rgb * a, 0.7 * lab.a), a);
    return;
  }

  vec3 key = normalize(-uFwd + 0.55 * uUp - 0.45 * uRight);
  vec3 dv = 1.0 / uDims;
  vec3 vox = uSize / uDims;
  vec4 acc = vec4(0.0);

  for (int i = 0; i < MAX_STEPS; i++) {
    if (t >= tf) break;
    vec3 p = ro + rt * t;
    vec3 cell = clamp(floor(p / cs), vec3(0.0), gmax);
    if (texelFetch(uGrid, ivec3(cell), 0).r < uTFMin) {
      t += cellExit(p, cell, cs, inv) + uStep * 0.5;
      continue;
    }
    vec4 c = texture(uTF, vec2((hu(p) + 1024.0) / 4096.0, 0.5));
    vec4 lc = label(p, 1);
    if (lc.a > 0.0) {
      c.rgb = mix(c.rgb, lc.rgb, 0.8 * lc.a);
      c.a = max(c.a, 0.45 * lc.a);
    }
    if (c.a > 0.002) {
      vec3 g = vec3(
        hu(p + vec3(dv.x, 0.0, 0.0)) - hu(p - vec3(dv.x, 0.0, 0.0)),
        hu(p + vec3(0.0, dv.y, 0.0)) - hu(p - vec3(0.0, dv.y, 0.0)),
        hu(p + vec3(0.0, 0.0, dv.z)) - hu(p - vec3(0.0, 0.0, dv.z))) / (2.0 * vox);
      float gl = length(g);
      // Flat regions have no meaningful normal: fall back to facing the viewer.
      vec3 n = normalize(mix(-rd, -g / max(gl, 1e-4), smoothstep(8.0, 60.0, gl)));
      if (dot(n, rd) > 0.0) n = -n;
      float dif = 0.75 * max(dot(n, key), 0.0) + 0.25 * max(dot(n, -rd), 0.0);
      float spec = pow(max(dot(n, normalize(key - rd)), 0.0), 48.0);
      vec3 col = c.rgb * (0.16 + 0.84 * dif) + 0.10 * spec;
      float al = 1.0 - pow(1.0 - c.a, uStep);
      acc.rgb += (1.0 - acc.a) * al * col;
      acc.a += (1.0 - acc.a) * al;
      if (acc.a > 0.985) break;
    }
    t += uStep;
  }
  o = acc;
}"#;
