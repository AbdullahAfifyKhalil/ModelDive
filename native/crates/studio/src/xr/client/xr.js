// ModelDive headset client: the app's 3-D scene in WebXR (immersive VR, passthrough AR) and as a
// 2-D view in any browser. Hand-written, no libraries: WebGL 2, WebXR Device API, WebSocket.
// Protocol: GET /protocol (scene nodes/edges, deltas, state, pairing).
'use strict';

(() => {
  // ------------------------------------------------------------------------------------------
  // State

  // Auth token stays private to this closure and in sessionStorage (never on window.__modeldive).
  let authToken = null;
  const tokenStore = {
    get() { try { return sessionStorage.getItem('modeldive.token'); } catch (_) { return null; } },
    set(v) { try { sessionStorage.setItem('modeldive.token', v); } catch (_) {} },
    del() { try { sessionStorage.removeItem('modeldive.token'); } catch (_) {} },
  };
  try { localStorage.removeItem('modeldive.token'); } catch (_) {}

  const S = {
    strings: {},
    seq: 0,
    nodes: new Map(),
    edges: new Map(),
    title: '',
    source: '',
    timeline: null,
    state: {},
    peers: [],
    me: 0,
    ws: null,
    connected: false,
    retry: 1000,
    rtt: null,
    link: '',
    dirty: true,
    hover: null,
    selected: null,
    session: null,
    mode: '2d',
    consoleOpen: false,
    refSpace: null,
    baseSpace: null,
    caps: { vr: false, ar: false, hands: false, controllers: false, transient_pointer: false, quicklook: false },
    fps: 0,
    inputs: '',
    pendingCalls: 0,
    family: '',
    // Manageable: what is shown (client side, per viewer), with undo/redo.
    hidden: new Set(),
    isolate: null,          // set of ids kept, or null
    collapsed: new Set(),   // layer numbers whose heads/children are folded
    kinds: {},              // kind → false when filtered out
    detail: 'all',          // all | chosen | layers
    undo: [], redo: [],
    pinned: null,           // compare: a frozen copy of run A {nodes, title}
    results: [],
    lastPrompt: '',
    menuOpen: false,
    multi: new Set(),       // multi-selection (shift-click, box, rule)
    scale: {},              // id → size factor (per-part scale)
    colourBy: 'default',    // round four: what the app colours parts by (options colour=)
    typed: '',              // the in-VR keyboard's text
    shift: false,
  };
  // Round four: colour-by choices (the app recolours the scene), preset prompts.
  const COLOUR_BY = ['default', 'activation', 'dla', 'gradient', 'quant', 'kv'];
  const PRESETS = ['The capital of France is', 'The capital of Italy is', 'The opposite of hot is', 'Translate to French: good morning'];
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (_) {} },
    del(k) { try { localStorage.removeItem(k); } catch (_) {} },
  };
  const T = (s) => S.strings[s] || s;
  // The same with values in its {} slots, in order.
  const TF = (s, ...v) => T(s).replace(/\{\}/g, () => String(v.shift()));
  // Spatial 3-D/VR observatory defaults to deep cosmic dark space so glowing neural streams,
  // attention arcs, and bioluminescent layers stay high-contrast (users can still switch to Light in Menu).
  function lightTheme() {
    const own = (() => { try { return localStorage.getItem('modeldive.theme'); } catch (_) { return null; } })();
    if (own === 'light' || own === 'dark') return own === 'light';
    return false;
  }
  function applyTheme() {
    const l = lightTheme();
    if (S.lightTheme !== l) { S.lightTheme = l; document.documentElement.dataset.theme = l ? 'light' : 'dark'; if (typeof texCache !== 'undefined') { for (const e of texCache.values()) e.key = ''; } S.dirty = true; S.menuDirty = true; }
  }
  // A deliberate palette per theme (not inverted): structure in quiet slate/steel, data in one
  // warm and one cool accent, selection in a single highlight colour.
  const PAL = {
    dark: { layer: [[0.16, 0.22, 0.32], [0.18, 0.42, 0.52], [0.62, 0.48, 0.30]], head: [[0.30, 0.55, 0.85], [1.0, 0.72, 0.36]], token: [0.92, 0.90, 0.86], prompt: [0.55, 0.70, 0.92], stream: null, kv: [0.30, 0.78, 0.66], block: [0.30, 0.34, 0.40], sel: [1.0, 0.80, 0.35] },
    light: { layer: [[0.56, 0.64, 0.76], [0.32, 0.50, 0.70], [0.74, 0.50, 0.30]], head: [[0.16, 0.34, 0.68], [0.86, 0.36, 0.06]], token: [0.20, 0.23, 0.28], prompt: [0.25, 0.42, 0.70], stream: null, kv: [0.10, 0.55, 0.45], block: [0.62, 0.66, 0.72], sel: [0.85, 0.45, 0.0] },
  };
  // The app's own palettes (state.theme from `app.theme`): structure from surface/border, data
  // from series/palette, selection from the app's selection colour. Falls back to PAL.
  const h3 = (x) => { const v = parseInt(String(x).slice(1), 16); return [(v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255]; };
  let palKey = '', palCache = null;
  function pal() {
    const th = S.state && S.state.theme && S.state.theme[S.lightTheme ? 'light' : 'dark'];
    if (!th || !th.palette) return S.lightTheme ? PAL.light : PAL.dark;
    const k = (S.lightTheme ? 'L' : 'D') + th.series + th.page;
    if (k === palKey) return palCache;
    const p = th.palette.map(h3), d = th.diverge.map(h3);
    const surf = h3(th.surface), ser = h3(th.series), strong = h3(th.series_strong);
    palKey = k;
    palCache = {
      layer: [mix3(surf, ser, S.lightTheme ? 0.35 : 0.25), ser, p[1] || strong], head: [strong, h3(th.warning)],
      token: h3(th.ink), prompt: ser, kv: h3(th.good), block: h3(th.border), sel: h3(th.selection),
      bg: h3(th.page), pos: d[0] || [1, 0.55, 0.2], neg: d[1] || [0.25, 0.6, 1],
    };
    return palCache;
  }
  const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  function paletteColor(n, c) {
    const P = pal(), t = n.t || {};
    if (n.k === 'layer' && !hall.on && t.layer != null && t.layer === S.state.layer) return P.sel;
    if (n.k === 'layer') { const L = layerCountCached(); const f = L > 1 ? (t.layer || 0) / (L - 1) : 0; return f < 0.5 ? mix3(P.layer[0], P.layer[1], f * 2) : mix3(P.layer[1], P.layer[2], f * 2 - 1); }
    if (n.k === 'head') { if (S.colourBy === 'dla') return c; const ro = roleOf(n); if (ro >= 0 && S.colourBy === 'default') { const rc = ROLE[ro][1], k = 0.55 + 0.45 * (n.v[0] || 0); return S.lightTheme ? rc.map((x) => x * 0.72 * k) : rc.map((x) => x * k); } const v = n.v && n.v.length ? n.v[0] : 0; return mix3(P.head[0], P.head[1], hall.on ? v * v : Math.sqrt(v)); }
    if (n.k === 'token') return n.c === '#96beff' ? P.prompt : P.token;
    if (n.k === 'kv') return P.kv;
    if (n.k === 'block') return P.block;
    if (S.lightTheme && n.k === 'stream') return c.map((x) => x * 0.75);
    return c;
  }
  let lcCache = 0, lcAt = -1;
  function layerCountCached() { if (lcAt !== S.nodes.size) { lcAt = S.nodes.size; let k = 0; while (S.nodes.get('L' + k)) k++; lcCache = k; } return lcCache; }
  const BG = () => { const p = pal(); return p.bg || (S.lightTheme ? [0.93, 0.945, 0.96] : [0.05, 0.067, 0.09]); };
  const $ = (id) => document.getElementById(id);

  function toast(msg, ms) {
    const t = $('toast');
    t.textContent = msg;
    t.hidden = false;
    clearTimeout(toast.timer);
    toast.timer = setTimeout(() => { t.hidden = true; }, ms || 3500);
  }

  function setStatus(text, kind) {
    $('status-text').textContent = text;
    $('status').className = 'chip ' + (kind || '');
  }

  function showLink() {
    const l = $('link');
    if (!S.connected) { l.hidden = true; return; }
    l.hidden = false;
    l.textContent = (S.link ? T(S.link) : '') + (S.rtt != null ? ' · ' + Math.round(S.rtt) + ' ms' : '');
  }

  // ------------------------------------------------------------------------------------------
  // Math (column-major 4×4)

  const M = {
    ident() { return [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]; },
    mul(a, b) {
      const o = new Array(16);
      for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
        o[c * 4 + r] = s;
      }
      return o;
    },
    persp(fovy, aspect, near, far) {
      const f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
      return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
    },
    trs(t, yaw, s) {
      const c = Math.cos(yaw) * s, n = Math.sin(yaw) * s;
      return [c, 0, -n, 0, 0, s, 0, 0, n, 0, c, 0, t[0], t[1], t[2], 1];
    },
    invert(m) {
      const a = m, o = new Array(16);
      const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4], b02 = a[0] * a[7] - a[3] * a[4];
      const b03 = a[1] * a[6] - a[2] * a[5], b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6];
      const b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12], b08 = a[8] * a[15] - a[11] * a[12];
      const b09 = a[9] * a[14] - a[10] * a[13], b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
      let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
      if (!det) return M.ident();
      det = 1 / det;
      o[0] = (a[5] * b11 - a[6] * b10 + a[7] * b09) * det; o[1] = (a[2] * b10 - a[1] * b11 - a[3] * b09) * det;
      o[2] = (a[13] * b05 - a[14] * b04 + a[15] * b03) * det; o[3] = (a[10] * b04 - a[9] * b05 - a[11] * b03) * det;
      o[4] = (a[6] * b08 - a[4] * b11 - a[7] * b07) * det; o[5] = (a[0] * b11 - a[2] * b08 + a[3] * b07) * det;
      o[6] = (a[14] * b02 - a[12] * b05 - a[15] * b01) * det; o[7] = (a[8] * b05 - a[10] * b02 + a[11] * b01) * det;
      o[8] = (a[4] * b10 - a[5] * b08 + a[7] * b06) * det; o[9] = (a[1] * b08 - a[0] * b10 - a[3] * b06) * det;
      o[10] = (a[12] * b04 - a[13] * b02 + a[15] * b00) * det; o[11] = (a[9] * b02 - a[8] * b04 - a[11] * b00) * det;
      o[12] = (a[5] * b07 - a[4] * b09 - a[6] * b06) * det; o[13] = (a[0] * b09 - a[1] * b07 + a[2] * b06) * det;
      o[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * det; o[15] = (a[8] * b03 - a[9] * b01 + a[10] * b00) * det;
      return o;
    },
    point(m, p) { return [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14]]; },
    dir(m, d) { return [m[0] * d[0] + m[4] * d[1] + m[8] * d[2], m[1] * d[0] + m[5] * d[1] + m[9] * d[2], m[2] * d[0] + m[6] * d[1] + m[10] * d[2]]; },
  };
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const len = (a) => Math.hypot(a[0], a[1], a[2]);
  const norm = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const hex = (h) => { const n = parseInt((h || '#cccccc').slice(1), 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };

  // Where the model sits in the room: position, turn about y, scale. 2-D: an orbit camera.
  const place = { pos: [0, 1.25, -0.9], yaw: 0, scale: 1 };
  const orbit = { yaw: 0.6, pitch: 0.35, dist: 1.8, target: [0, 0, 0], fly: [0, 0, 0] };
  // In 2-D the model sits at the origin and the camera moves; in a headset it is placed in the room.
  const modelMatrix = () => (S.session ? M.trs(place.pos, place.yaw, place.scale) : M.ident());
  const modelScale = () => (S.session ? place.scale : 1);

  // ------------------------------------------------------------------------------------------
  // WebGL

  const canvas = $('gl');
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, xrCompatible: true });
  if (!gl) {
    setStatus(T('This browser has no WebGL 2'), 'bad');
    return;
  }

  function compile(vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type);
      gl.shaderSource(s, '#version 300 es\nprecision highp float;\n' + src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {};
    const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const a = gl.getActiveUniform(p, i); u[a.name] = gl.getUniformLocation(p, a.name); }
    return { p, u };
  }

  const LIGHT = `
     // Shading shared by meshes, tubes and terrain: GGX key light + hemisphere ambient, Schlick
     // fresnel rim, emissive ramp, subtle surface noise, depth fog, ACES tone mapping (when the
     // frame is not post-processed).
     uniform vec3 uEye; uniform vec4 uFog; uniform float uTone; uniform float uTime; uniform vec3 uLight; uniform vec3 uLightCol;
     float hash(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
     vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
     vec3 shade(vec3 base, vec3 N, vec3 P, float rough, float metal, float emit, float dist) {
       vec3 V = normalize(uEye - P);
       vec3 L = normalize(dot(uLight, uLight) > 0.0 ? uLight : vec3(0.45, 1.0, 0.55));
       vec3 H = normalize(L + V);
       float nl = max(dot(N, L), 0.0), nv = max(dot(N, V), 1e-3), nh = max(dot(N, H), 0.0);
       float a = rough * rough, a2 = a * a;
       float d = a2 / (3.14159 * pow(nh * nh * (a2 - 1.0) + 1.0, 2.0));
       vec3 f0 = mix(vec3(0.04), base, metal);
       vec3 F = f0 + (1.0 - f0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
       float k = (rough + 1.0) * (rough + 1.0) / 8.0;
       float g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
       vec3 spec = d * F * g / max(4.0 * nl * nv, 1e-3);
       vec3 diff = (1.0 - F) * (1.0 - metal) * base / 3.14159;
       vec3 sky = vec3(0.55, 0.62, 0.8), ground = vec3(0.12, 0.1, 0.09);
       vec3 amb = mix(ground, sky, N.y * 0.5 + 0.5) * base * 0.55;
       float rim = pow(1.0 - nv, 3.0);
       float grain = 0.94 + 0.12 * hash(floor(P * 900.0));
       vec3 lc = dot(uLightCol, uLightCol) > 0.0 ? uLightCol : vec3(1.0);
       vec3 c = ((diff * 3.2 * nl + spec * 2.2 * nl) * lc + amb) * grain + rim * mix(base, vec3(0.6, 0.8, 1.0), 0.5) * 0.9 + base * emit;
       float f = clamp((dist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85);
       c = mix(c, uFog.rgb, f);
       return uTone > 0.5 ? aces(c) : c;
     }`;
  // Instanced meshes (smooth icospheres, rounded slabs). Instances morph from their previous
  // place and size (uMorph 0 → 1) so changes flow instead of jumping; active parts pulse.
  const meshProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor;
     layout(location=2) in vec3 iOff; layout(location=3) in vec3 iScale; layout(location=4) in vec4 iCol;
     layout(location=5) in vec3 iPrev; layout(location=6) in vec3 iPrevScale; layout(location=7) in float iNode;
     uniform mat4 uProj, uView, uModel; uniform int uHi, uSel; uniform float uMorph, uTime;
     uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     out vec3 vNor; out vec4 vCol; out float vGlow; out float vDist; out vec3 vWorld; out float vEmit; out float vLy;
     void main() {
       float m = uMorph * uMorph * (3.0 - 2.0 * uMorph);
       // Grab offsets and per-part scale live in a small texture (one texel per node), so
       // physics and resizing never rebuild the instance buffers.
       vec4 go = offOf(iNode);
       vec3 off = mix(iPrev, iOff, m) + go.xyz, sc = mix(iPrevScale, iScale, m) * go.w;
       // Emissive parts (alpha > 1 encodes glow) breathe slowly.
       float glow = max(iCol.a - 1.0, 0.0);
       float pulse = 1.0 + glow * 0.06 * sin(uTime * 3.0 + off.x * 20.0 + off.y * 13.0);
       vec4 w = uModel * vec4(off + aPos * sc * pulse, 1.0); vLy = off.y + aPos.y * sc.y;
       vNor = normalize(mat3(uModel) * (aNor / max(sc, vec3(1e-4)))); vCol = vec4(iCol.rgb, min(iCol.a, 1.0)); vEmit = glow;
       vGlow = gl_InstanceID == uHi ? 0.55 : (gl_InstanceID == uSel ? 0.8 : 0.0);
       vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz;
       gl_Position = uProj * v;
     }`,
    `in vec3 vNor; in vec4 vCol; in float vGlow; in float vDist; in vec3 vWorld; in float vEmit; in float vLy; uniform float uWave; out vec4 o;
     ` + LIGHT + `
     void main() {
       vec3 N = normalize(vNor);
       vec3 Nf = gl_FrontFacing ? N : -N;
       float wv = exp(-pow((vLy - uWave) / 0.06, 2.0));
       float scan = pow(max(0.0, sin(vLy * 7.5 - uTime * 1.35)), 16.0) * 0.22;
       vec3 V = normalize(uEye - vWorld);
       float edgeRim = pow(1.0 - max(dot(Nf, V), 0.0), 3.2);
       vec3 holoTint = mix(vec3(0.22, 0.74, 0.98), vec3(0.55, 0.50, 1.0), clamp(vLy * 0.6 + 0.3, 0.0, 1.0));
       vec3 base = mix(vCol.rgb, holoTint, edgeRim * 0.32 + scan * 0.45);
       vec3 c = shade(base, Nf, vWorld, 0.34, 0.24, vEmit * 1.6 + vGlow * 1.5 + wv * 2.2 + scan * 0.45 + edgeRim * 0.22, vDist);
       o = vec4(c, max(vCol.a + wv * 0.4, vGlow));
     }`
  );
  // Tubes and ribbons: every edge is a camera-facing ribbon whose width is its real weight, with
  // light pulses flowing from source to target.
  const tubeProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec3 aB; layout(location=2) in vec4 aCol; layout(location=3) in vec3 aSide; layout(location=4) in vec4 aNodes;
     uniform mat4 uProj, uView, uModel; uniform float uWidth; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); } out vec4 vCol; out float vU; out float vAcross; out float vDist; out vec3 vWorld;
     void main() {
       // Arc offsets are linear in t for a quadratic Bezier whose ends move: mix(oa, ob, t).
       vec3 oa = offOf(aNodes.x).xyz, ob = offOf(aNodes.y).xyz;
       vec4 a = uView * uModel * vec4(aA + mix(oa, ob, aNodes.z), 1.0), b = uView * uModel * vec4(aB + mix(oa, ob, aNodes.w), 1.0);
       vec4 p = aSide.y < 0.5 ? a : b;
       vec2 d = normalize((b.xy / max(-b.z, 1e-3)) - (a.xy / max(-a.z, 1e-3)) + vec2(1e-6));
       vec2 n = vec2(-d.y, d.x);
       p.xy += n * aSide.x * aSide.z * uWidth;
       vCol = aCol; vU = aSide.y; vAcross = aSide.x; vDist = -p.z; vWorld = (inverse(uView) * p).xyz;
       gl_Position = uProj * p;
     }`,
    `in vec4 vCol; in float vU; in float vAcross; in float vDist; in vec3 vWorld; uniform float uTime; uniform vec4 uFog; uniform float uTone; uniform float uInk; uniform float uGain; out vec4 o;
     vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
     void main() {
       float core = 1.0 - vAcross * vAcross;
       float flow = pow(0.5 + 0.5 * sin((vCol.a * 7.0 + vU) * 6.2832 - uTime * 4.0), 6.0);
       vec3 c = (vCol.rgb * (0.35 + 0.9 * core) + vCol.rgb * flow * 1.8 * core) * uGain;
       float f = clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85);
       // On a light page ribbons are ink, not light: darker, more opaque, less fog.
       c = mix(c * (1.0 - 0.5 * uInk), uFog.rgb, f * (1.0 - 0.6 * uInk));
       o = vec4(uTone > 0.5 ? aces(c) : c, min(1.0, (0.25 + 0.75 * core) * (0.35 + 0.65 * vCol.a) * (1.0 + 1.2 * uInk)));
     }`
  );
  // Smooth shaded height fields (weights as terrain).
  const surfProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol;
     uniform mat4 uProj, uView, uModel; out vec3 vNor; out vec4 vCol; out float vDist; out vec3 vWorld;
     void main() { vec4 w = uModel * vec4(aPos, 1.0); vNor = mat3(uModel) * aNor; vCol = aCol; vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vDist; in vec3 vWorld; out vec4 o;
     ` + LIGHT + `
     void main() { vec3 N = normalize(vNor); o = vec4(shade(vCol.rgb, gl_FrontFacing ? N : -N, vWorld, 0.55, 0.05, vCol.a * 0.9, vDist), 1.0); }`
  );
  const lineProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol;
     uniform mat4 uProj, uView, uModel; out vec4 vCol;
     void main() { vCol = aCol; gl_Position = uProj * uView * uModel * vec4(aPos, 1.0); }`,
    `in vec4 vCol; out vec4 o; void main() { o = vCol; }`
  );
  // Dense fields (hidden channels, KV cache): one glowing point per real value, additive.
  const pointProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol; layout(location=2) in float aSize; layout(location=3) in float aNode;
     uniform mat4 uProj, uView, uModel; uniform float uPx, uWave; out vec4 vCol; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     void main() { vec4 v = uView * uModel * vec4(aPos + offOf(aNode).xyz, 1.0); gl_Position = uProj * v; float wv = exp(-pow((aPos.y - uWave) / 0.06, 2.0)); gl_PointSize = clamp(aSize * (1.0 + wv) * uPx / max(0.05, -v.z), 1.0, 48.0); vCol = vec4(aCol.rgb, aCol.a * (1.0 + 3.0 * wv)); }`,
    `in vec4 vCol; uniform float uGain; out vec4 o; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float g = exp(-r * 3.0); o = vec4(vCol.rgb * (0.6 + 0.8 * g), vCol.a * g * uGain); }`
  );
  const labelProg = compile(
    `layout(location=0) in vec2 aCorner; layout(location=1) in vec3 iAt; layout(location=2) in vec2 iSize; layout(location=3) in vec4 iUv; layout(location=4) in float iKind;
     uniform mat4 uProj, uView, uModel; uniform float uScale; out vec2 vUv; out vec2 vP; out vec2 vHalf; out float vKind;
     void main() {
       vec4 v = uView * uModel * vec4(iAt, 1.0);
       // Pull label slightly forward in view space so billboards never Z-clip into adjacent slabs in VR.
       v.z += min(0.06, max(0.0, -v.z) * 0.08);
       v.xy += aCorner * iSize * uScale;
       vUv = iUv.xy + (aCorner * vec2(1.0, -1.0) + 0.5) * iUv.zw;
       vP = aCorner * iSize; vHalf = iSize * 0.5; vKind = iKind;
       gl_Position = uProj * v;
     }`,
    `in vec2 vUv; in vec2 vP; in vec2 vHalf; in float vKind; uniform sampler2D uTex; uniform vec4 uInk, uPlate, uRim, uHot; out vec4 o;
     void main() {
       // The text: the field's 0.5 contour, as sharp as this pixel allows.
       float s = texture(uTex, vUv).r, w = max(fwidth(s) * 0.7, 0.004), ink = smoothstep(0.5 - w, 0.5 + w, s);
       if (vKind > 1.5) { if (ink < 0.02) discard; o = vec4(uInk.rgb, ink * uInk.a); return; }
       // The plate: a rounded box with a rim, in the label's own units.
       float r = vHalf.y * 0.42, m = vHalf.y * 0.07; vec2 q = abs(vP) - (vHalf - vec2(m) - vec2(r));
       float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r, aa = max(fwidth(d), 1e-6);
       float plate = 1.0 - smoothstep(-aa, aa, d), rim = plate * smoothstep(-aa, aa, d + vHalf.y * 0.075);
       vec4 rc = vKind > 0.5 ? uHot : uRim;
       vec4 c = vec4(mix(uPlate.rgb, rc.rgb, rim * rc.a), plate * mix(uPlate.a, 1.0, rim * rc.a));
       c = vec4(mix(c.rgb, uInk.rgb, ink), max(c.a, ink * plate));
       if (c.a < 0.02) discard; o = c;
     }`
  );

  function icosphere() {
    const t = (1 + Math.sqrt(5)) / 2;
    let v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]].map((p) => { const l = len(p); return p.map((x) => x / l); });
    let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    const mid = {};
    const m = (a, b) => {
      const k = a < b ? a + '_' + b : b + '_' + a;
      if (mid[k] !== undefined) return mid[k];
      const p = [(v[a][0] + v[b][0]) / 2, (v[a][1] + v[b][1]) / 2, (v[a][2] + v[b][2]) / 2];
      const l = len(p);
      v.push(p.map((x) => x / l));
      return (mid[k] = v.length - 1);
    };
    for (let level = 0; level < 3; level++) {
      const g = [];
      for (const [a, b, c] of f) { const ab = m(a, b), bc = m(b, c), ca = m(c, a); g.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      f = g;
    }
    const out = [];
    for (const tri of f) for (const i of tri) out.push(...v[i], ...v[i]);
    return new Float32Array(out);
  }
  // A rounded slab: a subdivided cube pushed onto a box with 18 % rounded edges, smooth normals.
  function cube() {
    const out = [], r = 0.18, N = 6;
    const faces0 = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]];
    const vert = (p) => { const inner = p.map((x) => Math.max(-(1 - r), Math.min(1 - r, x))); const d = [p[0] - inner[0], p[1] - inner[1], p[2] - inner[2]]; const l = len(d) || 1; const n = d.map((x) => x / l); return [...inner.map((x, i) => x + n[i] * r), ...n]; };
    for (const [n, u, w] of faces0) {
      const c = (a, b) => [n[0] + u[0] * a + w[0] * b, n[1] + u[1] * a + w[1] * b, n[2] + u[2] * a + w[2] * b];
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const a0 = -1 + 2 * i / N, a1 = -1 + 2 * (i + 1) / N, b0 = -1 + 2 * j / N, b1 = -1 + 2 * (j + 1) / N;
        for (const [a, b] of [[a0, b0], [a1, b0], [a1, b1], [a0, b0], [a1, b1], [a0, b1]]) out.push(...vert(c(a, b)));
      }
    }
    return new Float32Array(out);
  }
  function cubeFlat() {
    const out = [];
    const faces = [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 1, 0], [0, 0, -1]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]], [[0, -1, 0], [0, 0, -1], [1, 0, 0]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [-1, 0, 0], [0, 1, 0]]];
    for (const [n, u, w] of faces) {
      const c = (a, b) => [n[0] + u[0] * a + w[0] * b, n[1] + u[1] * a + w[1] * b, n[2] + u[2] * a + w[2] * b];
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) out.push(...c(a, b), ...n);
    }
    return new Float32Array(out);
  }

  function meshVao(verts) {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    for (const [loc, size, off] of [[2, 3, 0], [3, 3, 12], [4, 4, 24], [5, 3, 40], [6, 3, 52], [7, 1, 64]]) {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 68, off); gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return { vao, ib, count: verts.length / 6, n: 0, ids: [] };
  }
  const points = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, pick: null };
  })();
  const spheres = meshVao(icosphere());
  const boxes = meshVao(cube());

  const tubes = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 3, 40], [4, 4, 52]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 68, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const surf = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 4, 24]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const morph = { prev: new Map(), start: 0 };
  // Per-node grab offset (xyz) and size factor (w) on the GPU: RGBA32F, 1024 texels per row,
  // texel 0 = "no node" (ghosts, timeline). Rebuilt buffers carry node indices; physics,
  // two-hand stretch and wheel resizing only re-upload this texture (a few KB).
  const offs = { tex: gl.createTexture(), idx: new Map(), rows: 0, data: null, dirty: true };
  function uploadOffsets() {
    offs.dirty = false;
    const n = offs.idx.size + 1, rows = Math.max(1, Math.ceil(n / 1024));
    if (!offs.data || offs.data.length !== rows * 4096) offs.data = new Float32Array(rows * 4096);
    const d = offs.data; d.fill(0); for (let i = 3; i < d.length; i += 4) d[i] = 1;
    for (const g of phys.values()) for (const id of g.ids) { const i = offs.idx.get(id); if (i) { d[i * 4] = g.x[0]; d[i * 4 + 1] = g.x[1]; d[i * 4 + 2] = g.x[2]; } }
    for (const id in S.scale) { const i = offs.idx.get(id); if (i) d[i * 4 + 3] = S.scale[id]; }
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, offs.tex);
    if (offs.rows !== rows) {
      offs.rows = rows;
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, rows, 0, gl.RGBA, gl.FLOAT, d);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
    } else gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1024, rows, gl.RGBA, gl.FLOAT, d);
    gl.activeTexture(gl.TEXTURE0);
  }

  // ------------------------------------------------------------------------------------------
  // Post-processing (2-D page): HDR scene in a 4× MSAA float target → bright pass → blur at a
  // quarter size → composite with bloom + ACES tone mapping + vignette. Headsets render straight
  // to their layer (tone mapping in the shaders; emissive parts stand in for bloom).

  const post = { active: false, w: 0, h: 0 };
  const quadVs = `layout(location=0) in vec2 aCorner; out vec2 vUv; void main() { vUv = aCorner + 0.5; gl_Position = vec4(aCorner * 2.0, 0.0, 1.0); }`;
  const copyProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; out vec4 o; void main() { o = vec4(texture(uTex, vUv).rgb, 1.0); }`);
  const brightProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; uniform vec2 uPx; out vec4 o; void main() { vec3 c = vec3(0.0); for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++) c += texture(uTex, vUv + vec2(i, j) * uPx).rgb; c /= 9.0; float l = max(c.r, max(c.g, c.b)); o = vec4(c * smoothstep(0.55, 1.4, l), 1.0); }`);
  const blurProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex; uniform vec2 uDir; out vec4 o; void main() { float w[5] = float[](0.227, 0.194, 0.121, 0.054, 0.016); vec3 c = texture(uTex, vUv).rgb * w[0]; for (int i = 1; i < 5; i++) { c += texture(uTex, vUv + uDir * float(i)).rgb * w[i]; c += texture(uTex, vUv - uDir * float(i)).rgb * w[i]; } o = vec4(c, 1.0); }`);
  // Final pass (2-D page): bloom, then (round six) screen-space ambient occlusion from the depth
  // buffer, depth of field around the focus distance (the chosen part, else the orbit target)
  // from a quarter-size blurred copy, and volumetric fog — a short ray march from the eye to the
  // surface through a height-falling, slowly drifting density lit toward the key light.
  const compProg = compile(quadVs, `in vec2 vUv; uniform sampler2D uTex, uBloom, uBlur; uniform highp sampler2D uDepth; uniform float uBloomK, uLightTheme, uFx, uNear, uFar, uFocus, uAperture, uTime; uniform vec2 uPx; uniform mat4 uInvProj, uInvView; uniform vec3 uFogCol, uLightDir; out vec4 o;
    vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
    float lin(float d) { float z = d * 2.0 - 1.0; return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)); }
    float n3(vec3 p) { vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); float a = fract(sin(dot(i, vec3(7.1, 157.3, 113.7))) * 43758.5);
      float b = fract(sin(dot(i + vec3(1, 0, 0), vec3(7.1, 157.3, 113.7))) * 43758.5), c = fract(sin(dot(i + vec3(0, 1, 0), vec3(7.1, 157.3, 113.7))) * 43758.5), d = fract(sin(dot(i + vec3(1, 1, 0), vec3(7.1, 157.3, 113.7))) * 43758.5);
      float e = fract(sin(dot(i + vec3(0, 0, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), g = fract(sin(dot(i + vec3(1, 0, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), h = fract(sin(dot(i + vec3(0, 1, 1), vec3(7.1, 157.3, 113.7))) * 43758.5), k = fract(sin(dot(i + vec3(1, 1, 1), vec3(7.1, 157.3, 113.7))) * 43758.5);
      return mix(mix(mix(a, b, f.x), mix(c, d, f.x), f.y), mix(mix(e, g, f.x), mix(h, k, f.x), f.y), f.z); }
    void main() {
      vec3 c = texture(uTex, vUv).rgb + texture(uBloom, vUv).rgb * uBloomK; vec2 d = vUv - 0.5;
      if (uFx > 0.5) {
        float raw = texture(uDepth, vUv).r, z = lin(raw); bool sky = raw >= 0.99999;
        // Ambient occlusion: eight taps on a ring that shrinks with distance.
        if (!sky) { float occ = 0.0; float r = clamp(0.035 / z, 0.002, 0.03);
          for (int i = 0; i < 8; i++) { float a = float(i) * 0.785 + 0.39; vec2 off = vec2(cos(a), sin(a)) * r * (0.5 + 0.5 * float(i % 2)); float zs = lin(texture(uDepth, vUv + off * vec2(uPx.y / uPx.x, 1.0)).r); float dz = z - zs; occ += clamp(dz / (0.05 * z), 0.0, 1.0) * (1.0 - smoothstep(0.1 * z, 0.4 * z, dz)); }
          c *= 1.0 - (uLightTheme > 0.5 ? 0.32 : 0.45) * occ / 8.0; }
        // Depth of field: mix toward the blurred copy by the circle of confusion.
        float coc = sky ? 0.6 : clamp(abs(z - uFocus) / max(uFocus, 0.05) * uAperture, 0.0, 1.0);
        c = mix(c, texture(uBlur, vUv).rgb + texture(uBloom, vUv).rgb * uBloomK, coc * 0.85);
        // Volumetric fog: 8 steps from the eye to the surface (or 6 units through empty space).
        vec4 pv = uInvProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0); vec3 dirV = normalize(pv.xyz / pv.w);
        vec3 eye = (uInvView * vec4(0, 0, 0, 1)).xyz, dirW = normalize((uInvView * vec4(dirV, 0.0)).xyz);
        float far = sky ? 6.0 : min(z / max(-dirV.z, 1e-3), 6.0), dt = far / 8.0, tr = 1.0; vec3 fog = vec3(0.0);
        float sun = pow(max(dot(dirW, normalize(uLightDir)), 0.0), 6.0);
        for (int i = 0; i < 8; i++) { vec3 p = eye + dirW * (float(i) + 0.5) * dt; float dens = (uLightTheme > 0.5 ? 0.04 : 0.07) * exp(-max(p.y + 0.4, 0.0) * 0.9) * (0.55 + 0.9 * n3(p * 2.2 + vec3(uTime * 0.05, 0.0, uTime * 0.03)));
          float a = 1.0 - exp(-dens * dt); fog += tr * a * (uFogCol * (0.75 + 1.2 * sun)); tr *= 1.0 - a; }
        c = c * tr + fog;
      }
      // Light theme: ACES would pull the pale background and slabs to grey (the "washed-out
      // tower"); keep paper white and lift contrast instead; no dark vignette.
      if (uLightTheme > 0.5) { c = clamp(c, 0.0, 1.0); c = mix(c, c * c * (3.0 - 2.0 * c), 0.35); } else { c = aces(c * 1.05); c *= 1.0 - dot(d, d) * 0.55; }
      o = vec4(c, 1.0); }`);
  function target(w, h, float) {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, float ? gl.RGBA16F : gl.RGBA8, w, h, 0, gl.RGBA, float ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE, null);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return { t, f, w, h };
  }
  function setupPost(w, h) {
    if (post.w === w && post.h === h && post.ok !== undefined) return post.ok;
    post.w = w; post.h = h;
    const float = !!gl.getExtension('EXT_color_buffer_float');
    try {
      const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
      post.msaa = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, post.msaa);
      const cb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, cb); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, float ? gl.RGBA16F : gl.RGBA8, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, cb);
      const db = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, db); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, gl.DEPTH_COMPONENT24, w, h);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, db);
      post.scene = target(w, h, float);
      // Depth for AO / DOF / fog: a single-sample depth texture the MSAA depth is resolved into.
      post.depth = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, post.depth);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, w, h, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.scene.f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, post.depth, 0);
      const qw = Math.max(1, w >> 2), qh = Math.max(1, h >> 2);
      post.a = target(qw, qh, float); post.b = target(qw, qh, float); post.c = target(qw, qh, float);
      post.ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    } catch (_) { post.ok = false; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return post.ok;
  }
  function fullQuad(prog, tex, extra) {
    gl.useProgram(prog.p); gl.bindVertexArray(labels.vao);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(prog.u.uTex, 0);
    if (extra) extra(prog);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
  function finishPost(w, h) {
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, post.msaa); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, post.scene.f);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    const fx = S.quality !== 'fast' && S.fx !== false;
    if (fx) gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
    const q = post.a;
    if (fx) {
      // The blurred copy for depth of field (quarter size, two blur passes).
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.c.f); gl.viewport(0, 0, q.w, q.h); fullQuad(copyProg, post.scene.t);
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.b.f); fullQuad(blurProg, post.c.t, (p) => gl.uniform2f(p.u.uDir, 2.0 / q.w, 0));
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.c.f); fullQuad(blurProg, post.b.t, (p) => gl.uniform2f(p.u.uDir, 0, 2.0 / q.h));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, q.f); gl.viewport(0, 0, q.w, q.h);
    fullQuad(brightProg, post.scene.t, (p) => gl.uniform2f(p.u.uPx, 1 / w, 1 / h));
    for (let i = 0; i < 2; i++) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.b.f); fullQuad(blurProg, post.a.t, (p) => gl.uniform2f(p.u.uDir, 1.5 / q.w, 0));
      gl.bindFramebuffer(gl.FRAMEBUFFER, post.a.f); fullQuad(blurProg, post.b.t, (p) => gl.uniform2f(p.u.uDir, 0, 1.5 / q.h));
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h);
    const pc = post.cam || {};
    fullQuad(compProg, post.scene.t, (p) => {
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, post.a.t); gl.uniform1i(p.u.uBloom, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, post.c.t); gl.uniform1i(p.u.uBlur, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, post.depth); gl.uniform1i(p.u.uDepth, 3);
      gl.uniform1f(p.u.uBloomK, S.lightTheme ? 0.14 : 0.38); gl.uniform1f(p.u.uLightTheme, S.lightTheme ? 1 : 0);
      gl.uniform1f(p.u.uFx, fx && pc.proj ? 1 : 0); gl.uniform2f(p.u.uPx, 1 / w, 1 / h);
      if (pc.proj) {
        gl.uniform1f(p.u.uNear, pc.near); gl.uniform1f(p.u.uFar, pc.far); gl.uniform1f(p.u.uFocus, pc.focus); gl.uniform1f(p.u.uAperture, inside.on ? 0.25 : 0.55);
        gl.uniform1f(p.u.uTime, performance.now() / 1000);
        gl.uniformMatrix4fv(p.u.uInvProj, false, M.invert(pc.proj)); gl.uniformMatrix4fv(p.u.uInvView, false, M.invert(pc.view));
        gl.uniform3fv(p.u.uFogCol, S.lightTheme ? [0.86, 0.89, 0.94] : [0.16, 0.2, 0.28]); gl.uniform3fv(p.u.uLightDir, S.light ? S.light.dir : [0.45, 1.0, 0.55]);
      }
      gl.activeTexture(gl.TEXTURE0);
    });
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
  }
  const lines = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  const extra = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
    return { vao, b };
  })();

  // Labels: signed-distance-field text, generated here (round nine; it replaces the canvas
  // atlas of drawn bitmaps). Every distinct string is shaped and rasterised once by the browser
  // (whole runs, so Arabic joins and bidirectional text are the shaper's own), turned into a
  // distance field by an exact Euclidean distance transform (two passes of the lower-envelope
  // algorithm, sub-pixel edge offsets from the antialiased coverage) and kept in one slot of a
  // single-channel texture until it has not been wanted for a while. The fragment shader finds
  // the edge with its own screen-space derivative, so a label is sharp at any size (near in a
  // headset, far on the page), and draws the plate and rim behind it itself — colour is no
  // longer baked in, so a theme change costs nothing.
  const SDF = { W: 4096, H: 4096, sw: 512, sh: 64, spread: 7, px: 40, slots: new Map(), tick: 0, made: 0, ms: 0 };
  SDF.free = []; for (let i = SDF.W / SDF.sw * (SDF.H / SDF.sh) - 1; i >= 0; i--) SDF.free.push(i);
  const sdfCv = document.createElement('canvas'); sdfCv.width = SDF.sw; sdfCv.height = SDF.sh;
  const sctx = sdfCv.getContext('2d', { willReadFrequently: true });
  const EDT = { f: new Float64Array(520), d: new Float64Array(520), v: new Int16Array(520), z: new Float64Array(521), out: new Float64Array(SDF.sw * SDF.sh), inn: new Float64Array(SDF.sw * SDF.sh), px: new Uint8Array(SDF.sw * SDF.sh) };
  // One-dimensional squared distance transform (lower envelope of parabolas), in place over a
  // row or column of `grid` (start `o`, stride `st`, length `n`).
  function edt1(grid, o, st, n) {
    const { f, d, v, z } = EDT; let k = 0;
    for (let q = 0; q < n; q++) f[q] = grid[o + q * st];
    v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) {
      let sx;
      do { const r = v[k]; sx = (f[q] - f[r] + q * q - r * r) / (2 * (q - r)); } while (sx <= z[k] && --k > -1);
      k++; v[k] = q; z[k] = sx; z[k + 1] = 1e20;
    }
    k = 0;
    for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const r = v[k]; d[q] = (q - r) * (q - r) + f[r]; }
    for (let q = 0; q < n; q++) grid[o + q * st] = d[q];
  }
  // The distance field of `w × h` coverage values (alpha, 0–255): 0.5 at the edge, more inside.
  function sdfOf(alpha, w, h) {
    const { out, inn, px } = EDT, n = w * h, INF = 1e20;
    for (let i = 0; i < n; i++) {
      const a = alpha[i * 4 + 3] / 255;
      if (a >= 1) { out[i] = 0; inn[i] = INF; } else if (a <= 0) { out[i] = INF; inn[i] = 0; } else { const dd = 0.5 - a; out[i] = dd > 0 ? dd * dd : 0; inn[i] = dd < 0 ? dd * dd : 0; }
    }
    for (let x = 0; x < w; x++) { edt1(out, x, w, h); edt1(inn, x, w, h); }
    for (let y = 0; y < h; y++) { edt1(out, y * w, 1, w); edt1(inn, y * w, 1, w); }
    const k = 255 / (2 * SDF.spread);
    for (let i = 0; i < n; i++) { const dist = Math.sqrt(out[i]) - Math.sqrt(inn[i]); const v = 127.5 - dist * k; px[i] = v < 0 ? 0 : v > 255 ? 255 : v; }
    return px;
  }
  // The slot of a string (made now when it is new; null when this frame's time for making
  // fields is spent — the label comes a frame later).
  function sdfSlot(text, budget) {
    let sl = SDF.slots.get(text);
    if (sl) { sl.tick = SDF.tick; return sl; }
    if (budget && budget.left <= 0) return null;
    const t0 = performance.now();
    if (!SDF.free.length) { let old = null, ok = null; for (const [k2, v2] of SDF.slots) if (v2.tick < SDF.tick - 1 && (!old || v2.tick < old.tick)) { old = v2; ok = k2; } if (!old) return null; SDF.slots.delete(ok); SDF.free.push(old.i); }
    const i = SDF.free.pop(), cols = SDF.W / SDF.sw, x = (i % cols) * SDF.sw, y = Math.floor(i / cols) * SDF.sh;
    sctx.clearRect(0, 0, SDF.sw, SDF.sh);
    sctx.font = '600 ' + SDF.px + 'px system-ui, "Geeza Pro", "Noto Sans Arabic", sans-serif'; sctx.textBaseline = 'middle'; sctx.textAlign = 'left'; sctx.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'; sctx.fillStyle = '#fff';
    const tw = Math.min(SDF.sw - 30, Math.ceil(sctx.measureText(text).width)), w = Math.min(SDF.sw, tw + 30);
    sctx.fillText(text, 15, SDF.sh / 2 + 1, SDF.sw - 30);
    const px = sdfOf(sctx.getImageData(0, 0, w, SDF.sh).data, w, SDF.sh);
    gl.bindTexture(gl.TEXTURE_2D, labelTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, SDF.sh, gl.RED, gl.UNSIGNED_BYTE, px.subarray(0, w * SDF.sh));
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    sl = { i, w, tick: SDF.tick, u: [x / SDF.W, y / SDF.H, w / SDF.W, SDF.sh / SDF.H] };
    SDF.slots.set(text, sl); SDF.made++;
    const dt = performance.now() - t0; SDF.ms += dt; if (budget) budget.left -= dt;
    return sl;
  }
  const labelTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, labelTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, SDF.W, SDF.H, 0, gl.RED, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const labels = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const q = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, q);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);
    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, ib);
    for (const [loc, size, off] of [[1, 3, 0], [2, 2, 12], [3, 4, 20], [4, 1, 36]]) {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 40, off); gl.vertexAttribDivisor(loc, 1);
    }
    gl.bindVertexArray(null);
    return { vao, ib, n: 0, key: '' };
  })();
  const MAX_LABELS = 256;

  function arcPoints(a, b, h) {
    if (!h) return [a, b];
    const pts = [];
    const m = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + h * 2, (a[2] + b[2]) / 2];
    for (let i = 0; i <= 12; i++) {
      const t = i / 12, u = 1 - t;
      pts.push([u * u * a[0] + 2 * u * t * m[0] + t * t * b[0], u * u * a[1] + 2 * u * t * m[1] + t * t * b[1], u * u * a[2] + 2 * u * t * m[2] + t * t * b[2]]);
    }
    return pts;
  }

  function timelineBar() {
    if (!S.timeline || S.timeline.count < 2) return null;
    if (hall.on) return S.session ? { y: hall.Y(0) - 0.3, x0: -0.45, x1: 0.45, z: hall.R + 0.3 } : null;
    let lo = Infinity;
    for (const n of S.nodes.values()) lo = Math.min(lo, n.p[1] - (n.b ? n.b[1] : n.s));
    if (!isFinite(lo)) lo = 0;
    return { y: lo - 0.12, x0: -0.45, x1: 0.45, z: 0.25 };
  }

  // ------------------------------------------------------------------------------------------
  // What is shown: filters, isolate, collapse, level of detail.

  function visible(n) {
    if (n.hid || S.hidden.has(n.id) || (n.s === 0 && n.id.startsWith('HUD.')) || n.id === 'IMG.g' || n.id === 'IMG.b') return false;
    if ((hall.on || (room.kind && room.kind !== 'room')) && !S.session && !hall.wall && n.k === 'panel' && n.id.charCodeAt(0) === 80 && n.id.charCodeAt(1) === 46) return false;
    if (S.kinds[n.k] === false) return false;
    if (S.isolate && !S.isolate.has(n.id) && n.id.charCodeAt(0) !== 126) return false;
    const t = n.t || {};
    const child = n.k === 'head' || n.k === 'expert' || n.k === 'kv';
    if (child && t.layer != null && S.collapsed.has(t.layer)) return false;
    if (child && S.detail === 'layers') return false;
    if (child && S.detail === 'chosen' && t.layer !== S.state.layer) return false;
    if (n.k === 'star' && S.detail !== 'all') return false;
    return true;
  }
  function viewState() { return { hidden: [...S.hidden], isolate: S.isolate ? [...S.isolate] : null, collapsed: [...S.collapsed], kinds: { ...S.kinds }, detail: S.detail, selected: S.selected }; }
  function setViewState(v) {
    S.hidden = new Set(v.hidden || []); S.isolate = v.isolate ? new Set(v.isolate) : null;
    S.collapsed = new Set(v.collapsed || []); S.kinds = { ...(v.kinds || {}) }; S.detail = v.detail || 'all';
    if (v.selected && v.selected !== S.selected && S.nodes.get(v.selected)) choose({ node: S.nodes.get(v.selected) }, true);
    S.dirty = true; labels.key = ''; panelsUi();
  }
  // Every change to what is shown goes through here, so it can be undone.
  function change(fn) {
    S.undo.push(viewState()); if (S.undo.length > 100) S.undo.shift();
    S.redo = [];
    fn();
    S.dirty = true; labels.key = ''; panelsUi();
  }
  function undo() { if (!S.undo.length) return; S.redo.push(viewState()); setViewState(S.undo.pop()); }
  function redo() { if (!S.redo.length) return; S.undo.push(viewState()); setViewState(S.redo.pop()); }
  function related(n) {
    // A node, its layer and that layer's children, its token, the edges' other ends.
    const keep = new Set([n.id]);
    const t = n.t || {};
    for (const m of S.nodes.values()) {
      const u = m.t || {};
      if (t.layer != null && u.layer === t.layer) keep.add(m.id);
      if (t.token != null && u.token === t.token) keep.add(m.id);
      if (m.k === 'panel') keep.add(m.id);
    }
    for (const e of S.edges.values()) { if (keep.has(e.a)) keep.add(e.b); if (e.b === n.id) keep.add(e.a); }
    return keep;
  }
  function isolateSelected() { const n = S.nodes.get(S.selected); if (n) change(() => { S.isolate = related(n); }); }
  function showAll() { change(() => { S.hidden.clear(); S.isolate = null; S.collapsed.clear(); S.kinds = {}; }); }
  function hideSelected() { if (S.selected) change(() => S.hidden.add(S.selected)); }
  function toggleCollapse() {
    const n = S.nodes.get(S.selected); const l = n && n.t ? n.t.layer : null;
    change(() => { if (l == null) { if (S.collapsed.size) S.collapsed.clear(); else for (const m of S.nodes.values()) if (m.k === 'layer' && m.t) S.collapsed.add(m.t.layer); } else if (S.collapsed.has(l)) S.collapsed.delete(l); else S.collapsed.add(l); });
  }
  function cycleDetail() { change(() => { S.detail = { all: 'chosen', chosen: 'layers', layers: 'all' }[S.detail]; }); }

  function rebuild() {
    S.dirty = false; S.rebuilds = (S.rebuilds || 0) + 1;
    hallLayout(); localsClear(); typingLayout(); embLayout(); anatomyLayout(); portalsLayout(); hud.dirty = true; room.dirty = true;
    if (hall.on) hall.env = [hall.Y(0) - 0.2, hall.R, hall.top];
    else if (S.style === 'points' || !S.nodes.size) hall.env = null;
    else { let lo = Infinity, hi = -Infinity, r = 0.3; for (const n of S.nodes.values()) { if (n.k === 'star' || n.k === 'panel') continue; const e = n.b ? n.b[1] : n.s; lo = Math.min(lo, n.p[1] - e); hi = Math.max(hi, n.p[1] + e); r = Math.max(r, Math.hypot(n.p[0], n.p[2])); } hall.env = isFinite(lo) ? [lo - 0.08, Math.min(r, 3), hi] : null; }
    const sp = [], bx = [], rg = [], gm = [];
    spheres.ids = []; boxes.ids = []; rings.ids = []; gems.ids = [];
    const heatRgb = (t) => [Math.min(1, 1.6 * t), Math.max(0, Math.min(1, 2 * t - 0.4)), Math.max(0, 0.6 - t) + Math.max(0, t - 0.85) * 3];
    const ghosts = compareNodes();
    offs.idx = new Map(); { let i = 1; for (const id of S.nodes.keys()) offs.idx.set(id, i++); }
    offs.dirty = true;
    // Morph: every instance starts from where (and how big) it was at the last rebuild.
    const nextPrev = new Map();
    // Dense fields: one point per real value, written straight into typed arrays (a rebuild runs
    // for every token while the model writes, so this loop must stay a few milliseconds).
    let fieldTotal = 0; const fieldNodes = [];
    for (const n of S.nodes.values()) {
      if (n.k === 'field' && n.v && n.g && n.b && visible(n)) { fieldNodes.push(n); fieldTotal += n.g[0] * n.g[1]; }
      else if (n.k === 'dots' && n.pts && visible(n)) { fieldNodes.push(n); fieldTotal += n.pts.length / 3; }
    }
    // Round nine: a room of very many small spheres (the Embedding space room sends ~30,000) is
    // drawn as points in the same buffer as the fields, one vertex each, instead of an
    // instanced sphere each (320 triangles): the room kept ~23 fps as spheres.
    let bulk = null;
    if (S.nodes.size > 4000 && !hall.on) { const list = []; for (const n of S.nodes.values()) if (!n.b && !n.ring && !n.l && !n.local && n.k !== 'panel' && n.k !== 'field' && n.k !== 'terrain' && visible(n)) list.push(n); if (list.length >= 3000) { bulk = { bulk: true, list, id: '' }; fieldNodes.push(bulk); fieldTotal += list.length; } }
    const bulkSet = bulk ? new Set(bulk.list) : null;
    const pv = new Float32Array(fieldTotal * 9), pmeta = new Int32Array(fieldTotal * 2), pval = new Float32Array(fieldTotal);
    let pn = 0;
    {
      const PP = pal(), light = S.lightTheme, base = light ? 0.2 : 0.08;
      for (let fi = 0; fi < fieldNodes.length; fi++) {
        const n = fieldNodes[fi];
        if (n.bulk) {
          for (let i = 0; i < n.list.length; i++) { const m = n.list[i], c = S.multi.has(m.id) ? PP.sel : (S.style === 'points' ? hex(m.c) : paletteColor(m, hex(m.c))), o = pn * 9; pv[o] = m.p[0]; pv[o + 1] = m.p[1]; pv[o + 2] = m.p[2]; pv[o + 3] = c[0]; pv[o + 4] = c[1]; pv[o + 5] = c[2]; pv[o + 6] = light ? 1 : 0.85 * (m.a === undefined ? 1 : Math.min(1.2, m.a)); pv[o + 7] = Math.max(0.004, (m.s || 0.01) * 1.5); pv[o + 8] = offs.idx.get(m.id) || 0; pmeta[pn * 2] = fi; pmeta[pn * 2 + 1] = i; pval[pn] = 0; pn++; }
          continue;
        }
        if (n.k === 'dots') {
          const P3 = n.pts, c = n.fc || [1, 1, 1], m = P3.length / 3, ni0 = offs.idx.get(n.id) || 0, al = n.pa || 0.8, sz = n.ps || 0.004;
          for (let i = 0; i < m; i++) { const o = pn * 9; pv[o] = P3[i * 3]; pv[o + 1] = P3[i * 3 + 1]; pv[o + 2] = P3[i * 3 + 2]; pv[o + 3] = c[0]; pv[o + 4] = c[1]; pv[o + 5] = c[2]; pv[o + 6] = al; pv[o + 7] = sz; pv[o + 8] = ni0; pmeta[pn * 2] = fi; pmeta[pn * 2 + 1] = i; pval[pn] = n.vals ? n.vals[i] : 0; pn++; }
          continue;
        }
        const rows = n.g[0], cols = n.g[1], v = n.v, ni = offs.idx.get(n.id) || 0, nv = v.length;
        let m = 1e-9; for (let i = 0; i < nv; i++) { const x = Math.abs(v[i]); if (x > m) m = x; }
        const p0 = n.p[0], p1 = n.p[1], p2 = n.p[2], b0 = n.b[0], b1 = n.b[1], b2 = n.b[2], polar = n.polar, arc = n.arc, sec = n.sector, fc = n.fc;
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
          const k = r * cols + c; if (k >= nv) continue;
          const x = v[k], a = x / m, aa = Math.abs(a);
          let px, pz;
          if (arc) { const ang = hall.ang.has(c + 1) ? hall.ang.get(c + 1) : hall.ang.get(c); if (ang === undefined) continue; px = arc * Math.cos(ang); pz = arc * Math.sin(ang); }
          else if (polar) { const ang = sec ? sec[0] + (c + 0.5) / cols * (sec[1] - sec[0]) : (c + 0.5 * (r % 2)) / cols * TAU, rr = polar[0] + (r + 0.5) / rows * (polar[1] - polar[0]); px = rr * Math.cos(ang); pz = rr * Math.sin(ang); }
          else { px = p0 - b0 + (c + 0.5) / cols * 2 * b0; pz = p2 - b2 + (r + 0.5) / rows * 2 * b2; }
          let c0, c1, c2;
          if (fc) { c0 = fc[0]; c1 = fc[1]; c2 = fc[2]; }
          else if (PP.pos) { const q = a >= 0 ? PP.pos : PP.neg; c0 = q[0]; c1 = q[1]; c2 = q[2]; }
          else if (light) { if (a >= 0) { c0 = 0.85; c1 = 0.35 + 0.2 * a; c2 = 0.05; } else { c0 = 0.05; c1 = 0.35 - 0.2 * a; c2 = 0.8; } }
          else if (a >= 0) { c0 = 1; c1 = 0.55 + 0.35 * a; c2 = 0.2; } else { c0 = 0.25; c1 = 0.6 - 0.3 * a; c2 = 1; }
          const o = pn * 9;
          pv[o] = px; pv[o + 1] = p1 + a * b1; pv[o + 2] = pz; pv[o + 3] = c0; pv[o + 4] = c1; pv[o + 5] = c2;
          // Quiet where the value is small, bright only where it is large (no white-out).
          if (n.ps) { pv[o + 6] = 0.65 + 0.5 * aa; pv[o + 7] = n.ps * (0.45 + 0.55 * Math.sqrt(aa)); } else { pv[o + 6] = base + 0.7 * aa * aa; pv[o + 7] = 0.0015 + 0.005 * Math.sqrt(aa); } pv[o + 8] = ni;
          pmeta[pn * 2] = fi; pmeta[pn * 2 + 1] = k; pval[pn] = x; pn++;
        }
      }
    }
    // Weights as smooth terrain: a lit height field per matrix (height = mean |w|, colour ramp,
    // outliers stand up as peaks).
    // Each tile's mesh is kept on its node (the app replaces the node when its values change),
    // so a rebuild for a new token does not re-triangulate the weights.
    const tiles = []; let svn = 0;
    for (const n of S.nodes.values()) {
      if (n.k !== 'terrain' || !visible(n) || !n.v || !n.g || !n.b) continue;
      const key = n.p.join(',') + '|' + n.b.join(',');
      if (!n._tile || n._tile.key !== key) {
        const sv = [];
        const [rows, cols] = n.g, v = n.v;
        let m = 1e-9; for (const x of v) m = Math.max(m, Math.abs(x));
        const H = (r, c) => Math.abs(v[Math.min(rows - 1, Math.max(0, r)) * cols + Math.min(cols - 1, Math.max(0, c))] || 0) / m;
        const P = (r, c) => [n.p[0] - n.b[0] + c / (cols - 1 || 1) * 2 * n.b[0], n.p[1] - n.b[1] + H(r, c) * n.b[1] * 2, n.p[2] - n.b[2] + r / (rows - 1 || 1) * 2 * n.b[2]];
        const Nn = (r, c) => { const dx = (H(r, c + 1) - H(r, c - 1)) * n.b[1] * 2 / (4 * n.b[0] / cols), dz = (H(r + 1, c) - H(r - 1, c)) * n.b[1] * 2 / (4 * n.b[2] / rows); const l = Math.hypot(dx, 1, dz); return [-dx / l, 1 / l, -dz / l]; };
        const V = (r, c) => { const h = H(r, c), col = heatRgb(Math.sqrt(h)).map((x) => x * 0.55 + 0.05); return [...P(r, c), ...Nn(r, c), col[0], col[1], col[2], h > 0.8 ? (h - 0.8) * 1.5 : 0]; };
        for (let r = 0; r + 1 < rows; r++) for (let c = 0; c + 1 < cols; c++) for (const [rr, cc] of [[r, c], [r + 1, c], [r + 1, c + 1], [r, c], [r + 1, c + 1], [r, c + 1]]) sv.push(...V(rr, cc));
        n._tile = { key, data: new Float32Array(sv) };
      }
      tiles.push(n._tile.data); svn += n._tile.data.length;
    }
    const sv = new Float32Array(svn); { let o = 0; for (const t of tiles) { sv.set(t, o); o += t.length; } }
    gl.bindBuffer(gl.ARRAY_BUFFER, surf.b);
    gl.bufferData(gl.ARRAY_BUFFER, sv, gl.DYNAMIC_DRAW);
    surf.n = sv.length / 10;
    gl.bindBuffer(gl.ARRAY_BUFFER, points.b);
    gl.bufferData(gl.ARRAY_BUFFER, pv.subarray(0, pn * 9), gl.DYNAMIC_DRAW);
    points.n = pn; points.pos = pv; points.meta = pmeta; points.val = pval; points.nodes = fieldNodes;
    for (let n of [...S.nodes.values(), ...ghosts]) {
      if (!n.ghost && !visible(n)) continue;
      // Panels are drawn as their textured faces only (no slab behind them).
      if (n.k === 'field' || n.k === 'terrain' || n.k === 'panel' || n.k === 'dots' || (bulkSet && bulkSet.has(n))) continue;
      // Dataset rows and legend swatches keep their own colour (a swatch took the block colour
      // and nearly vanished in the dark theme) and glow a little.
      const row = S.style === 'points' && (n.k === 'point' || /^lg\d+$/.test(n.id));
      let c = row ? hex(n.c) : paletteColor(n, hex(n.c));
      if (S.multi.has(n.id) || (row && S.selected === n.id)) c = pal().sel;
      let a = n.ghost ? 0.35 : n.a === undefined ? 1 : n.a;
      // Layers are translucent volumes; heads, tokens and the stream glow with their real value
      // (alpha above 1 = emissive strength).
      // Inside, the halls' walls are glass you see through; outside they are frosted volumes.
      if (n.ring) a = (n.t && n.t.layer === S.state.layer) ? 1.45 : inside.on ? 0.22 : S.lightTheme ? 0.85 : 0.4;
      else if (n.k === 'layer') a = Math.min(a, inside.on ? 0.1 : S.lightTheme ? 0.78 : 0.5);
      else if (n.k === 'head' && n.v && n.v.length) a = hall.on ? (n.v[0] > 0.9 ? 1.12 : 1) : 1 + n.v[0] * 1.5;
      else if (hall.on && n.k === 'token') a = 1.08;
      else if (n.k === 'stream' || n.k === 'token' || n.k === 'expert') a = 1 + 0.6 * a;
      else if (row) a = 1.25;
      // On the light page nothing glows (glow adds toward white and washed the hall's centre out):
      // parts keep their own colour at full strength instead.
      if (S.lightTheme && a > 1 && !n.ring) a = 1;
      const sc = n.b ? [n.b[0], n.b[1], n.b[2]] : [n.s, n.s, n.s];
      { const ro = hall.on ? roleOf(n) : -1; if (ro >= 0) { const q = ROLE[ro][2]; sc[0] *= q[0]; sc[1] *= q[1]; sc[2] *= q[2]; } }
      const pr = morph.prev.get(n.id) || (row ? [n.p[0], n.p[1], n.p[2], sc[0], sc[1], sc[2]] : [n.p[0], n.p[1], n.p[2], sc[0] * 0.01, sc[1] * 0.01, sc[2] * 0.01]);
      nextPrev.set(n.id, [n.p[0], n.p[1], n.p[2], ...sc]);
      const gem = hall.on && n.k === 'head' && !n.ghost;
      (n.ring ? rg : gem ? gm : n.b ? bx : sp).push(...n.p, ...sc, ...c, a, ...pr, n.ghost ? 0 : offs.idx.get(n.id) || 0);
      (n.ring ? rings : gem ? gems : n.b ? boxes : spheres).ids.push(n.id);
    }
    const tl = timelineBar();
    if (tl) {
      const at = S.timeline.position / Math.max(1, S.timeline.count - 1);
      bx.push((tl.x0 + tl.x1) / 2, tl.y, tl.z, (tl.x1 - tl.x0) / 2, 0.008, 0.02, 0.3, 0.33, 0.4, 1, (tl.x0 + tl.x1) / 2, tl.y, tl.z, (tl.x1 - tl.x0) / 2, 0.008, 0.02, 0);
      boxes.ids.push('__timeline');
      bx.push(tl.x0 + (tl.x1 - tl.x0) * at, tl.y, tl.z, 0.012, 0.02, 0.03, 1, 0.69, 0.25, 1.8, tl.x0 + (tl.x1 - tl.x0) * at, tl.y, tl.z, 0.012, 0.02, 0.03, 0);
      boxes.ids.push('__timeline');
    }
    for (const [m, data] of [[spheres, sp], [boxes, bx], [rings, rg], [gems, gm]]) {
      gl.bindBuffer(gl.ARRAY_BUFFER, m.ib);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
      m.n = data.length / 17;
    }
    morph.prev = nextPrev; morph.start = performance.now();
    const lv = [], fv = [], eds = [];
    let segs = 0;
    for (const e of S.edges.values()) {
      const a = S.nodes.get(e.a), b = S.nodes.get(e.b);
      if (!a || !b || !visible(a) || !visible(b)) continue;
      const ed = hallEdge(e, a, b); if (!ed) continue;
      ed.e = e; eds.push(ed); segs += ed.pts.length - 1;
    }
    // Ribbons: width from the real weight; side, end and width per corner (two triangles a segment).
    const tv = new Float32Array(segs * 102); let to = 0;
    const CORNER = [-1, 0, 1, 0, 1, 1, -1, 0, 1, 1, -1, 1];
    for (const ed of eds) {
      const e = ed.e, c = hex(e.c), w = (0.25 + 0.75 * (e.w || 0.5)) * (ed.dim || 1), pts = ed.pts, ia = offs.idx.get(ed.a.id) || 0, ib = offs.idx.get(ed.b.id) || 0, ns = pts.length - 1, width = ed.width;
      if (ed.np) flowAdd(fv, ed, c, e, ia, ib);
      for (let i = 0; i < ns; i++) {
        const p0 = pts[i], p1 = pts[i + 1], t0 = i / ns, t1 = (i + 1) / ns;
        for (let k = 0; k < 6; k++) {
          tv[to] = p0[0]; tv[to + 1] = p0[1]; tv[to + 2] = p0[2]; tv[to + 3] = p1[0]; tv[to + 4] = p1[1]; tv[to + 5] = p1[2];
          tv[to + 6] = c[0]; tv[to + 7] = c[1]; tv[to + 8] = c[2]; tv[to + 9] = w; tv[to + 10] = CORNER[k * 2]; tv[to + 11] = CORNER[k * 2 + 1]; tv[to + 12] = width;
          tv[to + 13] = ia; tv[to + 14] = ib; tv[to + 15] = t0; tv[to + 16] = t1; to += 17;
        }
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, tubes.b);
    gl.bufferData(gl.ARRAY_BUFFER, tv, gl.DYNAMIC_DRAW);
    tubes.n = segs * 6;
    gl.bindBuffer(gl.ARRAY_BUFFER, flow.b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(fv), gl.DYNAMIC_DRAW);
    flow.n = fv.length / 19;
    gl.bindBuffer(gl.ARRAY_BUFFER, lines.b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lv), gl.DYNAMIC_DRAW);
    lines.n = lv.length / 7;
    rebuildLabels();
  }

  // Labels for the chosen and hovered nodes and the first labelled ones (tokens, layers).
  // Round eight: labels you can read. Which parts speak is decided here (by rank: the chosen
  // part, then the room's sections — layers, stages, portals — then items — tokens, words,
  // lens guesses — then everything else, and the many small parts — heads, neurons — only when
  // you are near enough to see them); how large each label is and whether it fits is decided
  // per view in `labelLayout`.
  const lab = { list: [], at: 0, leads: [], dirty: true, pick: [0, 0, 0], pickAt: 0 };
  function rebuildLabels() {
    const want = [], tiers = new Map();
    // Round nine, the Labels setting: all (ranked and culled as before), only the part pointed
    // at / chosen / pinned / in focus (with its value, in full), or none.
    const lm = S.labelMode || 'all';
    const add = (n, tier) => { if (n && (n.l || lm === 'hover') && !tiers.has(n) && want.length < MAX_LABELS) { want.push(n); tiers.set(n, tier); } };
    if (lm !== 'off') { add(S.nodes.get(S.selected), 0); add(S.nodes.get(S.hover), 0); if (S.cloudSel) { want.push(S.cloudSel); tiers.set(S.cloudSel, 0); } }
    if (lm === 'hover') { for (const id of focus.pins) add(S.nodes.get(id), 0); for (const f of focus.stack) add(S.nodes.get(f.id), 0); }
    const eye = S.headModel || [0, 0, 2];
    const vis = lm === 'all' ? [...S.nodes.values()].filter((n) => n.l && visible(n)) : [];
    vis.sort((a, b) => len(sub(a.p, eye)) - len(sub(b.p, eye)));
    for (const k of ['portal', 'layer', 'label', 'map', 'terrain', 'block']) for (const n of vis) if (n.k === k) add(n, 1);
    for (const n of vis) if (n.k === 'panel' && !(hall.on && n.id.startsWith('LT'))) add(n, 1);
    for (const k of ['token', 'logit', 'output', 'nbr', 'estar', 'sample', 'merge', 'text']) for (const n of vis) if (n.k === k) add(n, 2);
    if (hall.on) for (const n of vis) if (n.id.startsWith('LT')) add(n, 2);
    for (const n of vis) if (n.k !== 'head' && n.k !== 'expert' && n.k !== 'neuron' && n.k !== 'vocab' && n.k !== 'unit') add(n, 3);
    // The many small parts, nearest first: they speak when you stand close.
    for (const n of vis) if (n.k === 'head' || n.k === 'expert' || n.k === 'neuron' || n.k === 'unit') { if ((n.s || 0.01) / Math.max(1e-6, len(sub(n.p, eye))) < 0.01) break; add(n, 4); }
    const key = lm + want.map((n) => n.id + n.l).join('|') + (S.hover || '') + (S.selected || '') + (S.lightTheme ? 'L' : 'D');
    lab.pick = eye.slice(); lab.pickAt = performance.now();
    if (key === labels.key) return;
    labels.key = key;
    lab.list = []; SDF.tick++;
    const budget = { left: lab.list.length || SDF.slots.size ? 6 : 40 }; let late = false;
    for (const n of want) {
      const tier = tiers.get(n), raw = lm === 'hover' ? (n.l || partTitle(n) || n.id) + (n.v && n.v.length && n.k !== 'field' && n.k !== 'terrain' ? ' · ' + fmt(n.v[0]) : '') : n.l, cap = lm === 'hover' ? 48 : 26, text = raw.length > cap ? raw.slice(0, cap - 1) + '…' : raw;
      const sl = sdfSlot(text, budget); if (!sl) { late = true; continue; }
      lab.list.push({ n, tier, w: sl.w, u: sl.u });
    }
    // Fields still to be made come with the next frames (a few milliseconds each frame).
    if (late) { labels.key = ''; S.labelsDirty = true; }
    lab.dirty = true;
  }
  // Size and place the labels for this view: every label keeps the same angular height wherever
  // it stands (about 1.3° a line: readable at any distance, never huge up close), a label that
  // would cover one of higher rank is left out, small parts speak only when they are large
  // enough in view, and a thin leader joins a label to its part.
  function labelLayout(proj, view, model) {
    const now = performance.now();
    if (now - lab.at < 100 && !lab.dirty) return;
    lab.at = now; lab.dirty = false;
    const sc = modelScale(), fy = proj[5], fx = proj[0];
    const e = [-(view[0] * view[12] + view[1] * view[13] + view[2] * view[14]), -(view[4] * view[12] + view[5] * view[13] + view[6] * view[14]), -(view[8] * view[12] + view[9] * view[13] + view[10] * view[14])];
    const inst = [], placed = [], leads = [], lc = S.lightTheme ? [0.15, 0.2, 0.25, 0.6] : [0.35, 0.78, 1.0, 0.55];
    const invM = S.session ? M.invert(model) : null;
    const eyeM = invM ? M.point(invM, e) : null;
    const maxLabels = S.session ? 6 : 14;
    for (const L of lab.list) {
      if (placed.length >= maxLabels * 4 && L.tier > 0) continue;
      const n = L.n; if (!n.p) continue;
      const top = n.b ? n.b[1] : (n.s || 0);
      let a = n.lp ? [...n.lp] : [n.p[0], n.p[1] + top, n.p[2]];
      // In VR, push each label cleanly past the front face of its node toward the viewer so
      // text NEVER clips inside 3-D layer slabs or spheres, connected by a crisp leader line.
      if (eyeM && !n.lp) {
        const dx = eyeM[0] - a[0], dz = eyeM[2] - a[2], dl = Math.hypot(dx, dz) || 1;
        const rad = (n.b ? Math.hypot(n.b[0], n.b[2]) : (n.s || 0.02)) + 0.045 / Math.max(0.1, sc);
        a[0] += (dx / dl) * rad;
        a[2] += (dz / dl) * rad;
      }
      const w = M.point(model, a), vz = -(view[2] * w[0] + view[6] * w[1] + view[10] * w[2] + view[14]); if (vz <= 0.02) continue;
      const d = Math.hypot(w[0] - e[0], w[1] - e[1], w[2] - e[2]);
      const size = (n.b ? Math.max(n.b[0], n.b[1], n.b[2]) : (n.s || 0.01)) * sc;
      if (L.tier >= 4 && size / d < 0.012) continue; if (L.tier === 3 && size / d < 0.003) continue;
      const h = Math.max(0.003, d * (L.tier <= 1 ? 0.032 : 0.026)), wd = L.w / 64 * h, lift = n.lp ? 0 : h * 0.95;
      const vx = view[0] * w[0] + view[4] * w[1] + view[8] * w[2] + view[12], vy = view[1] * w[0] + view[5] * w[1] + view[9] * w[2] + view[13] + lift;
      const nx = vx * fx / vz, ny = vy * fy / vz, hx = wd / 2 * fx / vz, hy = h / 2 * fy / vz;
      if (Math.abs(nx) - hx > 1 || Math.abs(ny) - hy > 1) continue;
      const padX = S.session ? 1.65 : 1.18, padY = S.session ? 1.85 : 1.32;
      let hit = false;
      if (L.tier > 0) for (let k = 0; k < placed.length; k += 4) if (Math.abs(nx - placed[k]) < hx + placed[k + 2] && Math.abs(ny - placed[k + 1]) < hy + placed[k + 3]) { hit = true; break; }
      if (hit) continue;
      placed.push(nx, ny, hx * padX, hy * padY);
      inst.push(a[0], a[1] + lift / sc, a[2], wd, h, L.u[0], L.u[1], L.u[2], L.u[3], L.tier === 0 ? 1 : 0);
      // The leader: from under the label to the part, when the label stands off it.
      const pw = M.point(model, n.p), off = Math.hypot(w[0] - pw[0], w[1] + lift - pw[1], w[2] - pw[2]);
      if (off > h * 1.3) leads.push(w[0], w[1] + lift - h * 0.5, w[2], ...lc, pw[0], pw[1], pw[2], ...lc);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, labels.ib);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(inst), gl.DYNAMIC_DRAW);
    labels.n = inst.length / 10; lab.leads = leads;
    // Who speaks is chosen again when you have moved a good way.
    // (In a headset the measure is how far the head has moved through the model.)
    const far = S.session ? 0.35 / Math.max(0.05, sc) : 0.12 * Math.max(0.05, len(sub(S.headModel || [0, 0, 0], orbit.target)) || 1);
    if (now - lab.pickAt > (S.session ? 1500 : 700) && S.headModel && len(sub(S.headModel, lab.pick)) > far) { labels.key = ''; S.labelsDirty = true; }
  }

  // Rays, hands, other viewers, the floor grid: rebuilt every frame (small).
  function drawExtra(proj, view, items) {
    if (!items.length) return;
    gl.useProgram(lineProg.p);
    gl.uniformMatrix4fv(lineProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(lineProg.u.uView, false, view);
    gl.uniformMatrix4fv(lineProg.u.uModel, false, M.ident());
    gl.bindVertexArray(extra.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, extra.b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(items), gl.STREAM_DRAW);
    gl.drawArrays(gl.LINES, 0, items.length / 7);
  }

  function indexOf(m, id) { return id == null ? -1 : m.ids.indexOf(id); }

  function drawLabels(proj, view, model) {
    if (S.session && S.menuOpen) return;
    labelLayout(proj, view, model);
    if (lab.leads.length) drawExtra(proj, view, lab.leads);
    if (labels.n) {
      gl.useProgram(labelProg.p);
      gl.uniformMatrix4fv(labelProg.u.uProj, false, proj);
      gl.uniformMatrix4fv(labelProg.u.uView, false, view);
      gl.uniformMatrix4fv(labelProg.u.uModel, false, model);
      gl.uniform1f(labelProg.u.uScale, 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, labelTex);
      gl.uniform1i(labelProg.u.uTex, 0);
      if (S.lightTheme) { gl.uniform4f(labelProg.u.uInk, 0.07, 0.08, 0.1, 1); gl.uniform4f(labelProg.u.uPlate, 1, 1, 1, 0.95); gl.uniform4f(labelProg.u.uRim, 0.12, 0.14, 0.16, 0.45); gl.uniform4f(labelProg.u.uHot, 0.79, 0.42, 0, 1); }
      else { gl.uniform4f(labelProg.u.uInk, 0.94, 0.97, 1.0, 1); gl.uniform4f(labelProg.u.uPlate, 0.03, 0.06, 0.12, 0.92); gl.uniform4f(labelProg.u.uRim, 0.30, 0.78, 1.0, 0.55); gl.uniform4f(labelProg.u.uHot, 1, 0.69, 0.25, 1); }
      gl.depthMask(false);
      gl.bindVertexArray(labels.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, labels.n);
      gl.depthMask(true);
    }
    gl.bindVertexArray(null);
  }

  function drawScene(proj, view, extraLines) {
    if (S.dirty) rebuild(); else if (S.labelsDirty) rebuildLabels();
    S.labelsDirty = false;
    if (offs.dirty) uploadOffsets();
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, offs.tex); gl.activeTexture(gl.TEXTURE0);
    const model = modelMatrix();
    const time = performance.now() / 1000, tone = post.active ? 0 : 1;
    if (S.session && S.mode !== 'immersive-ar') drawObservatory(proj, view, time);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(meshProg.p);
    gl.uniformMatrix4fv(meshProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(meshProg.u.uView, false, view);
    gl.uniformMatrix4fv(meshProg.u.uModel, false, model);
    const fog = S.mode === 'immersive-ar' ? [0, 0, 0, 1e6] : [...BG(), Math.max(1, S.session ? Math.max(14, place.scale * 4.0) : orbit.dist * (hall.on ? (S.lightTheme ? 3 : 1.9) : 1))];
    const eye = M.invert(view); const eyeP = [eye[12], eye[13], eye[14]];
    gl.uniform3fv(meshProg.u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(meshProg.u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    gl.uniform4fv(meshProg.u.uFog, fog); gl.uniform3fv(meshProg.u.uEye, eyeP); gl.uniform1f(meshProg.u.uTone, tone); gl.uniform1f(meshProg.u.uTime, time);
    gl.uniform1f(meshProg.u.uMorph, Math.min(1, (performance.now() - morph.start) / 350));
    gl.uniform1i(meshProg.u.uOffTex, 3); gl.uniform1f(meshProg.u.uWave, hallWave());
    if (surf.n) {
      gl.useProgram(surfProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(surfProg.u[k], false, v);
      gl.uniform4fv(surfProg.u.uFog, fog); gl.uniform3fv(surfProg.u.uEye, eyeP); gl.uniform1f(surfProg.u.uTone, tone);
      gl.bindVertexArray(surf.vao);
      gl.drawArrays(gl.TRIANGLES, 0, surf.n);
      gl.useProgram(meshProg.p);
    }
    for (const m of [spheres, boxes, rings, gems]) {
      if (!m.n) continue;
      gl.uniform1i(meshProg.u.uHi, indexOf(m, S.hover));
      gl.uniform1i(meshProg.u.uSel, indexOf(m, S.selected));
      gl.bindVertexArray(m.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, m.count, m.n);
    }
    if (tubes.n) {
      gl.useProgram(tubeProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(tubeProg.u[k], false, v);
      gl.uniform1f(tubeProg.u.uWidth, (S.lightTheme ? 0.0017 : 0.0012) * modelScale()); gl.uniform1f(tubeProg.u.uInk, S.lightTheme ? 1 : 0); gl.uniform1f(tubeProg.u.uGain, hall.on && !S.lightTheme ? (inside.on ? 0.58 : 0.28) * (S.session ? 1 : Math.max(0.3, Math.min(1, 2.2 / orbit.dist))) : 1); gl.uniform1i(tubeProg.u.uOffTex, 3); gl.uniform1f(tubeProg.u.uTime, time); gl.uniform4fv(tubeProg.u.uFog, fog); gl.uniform1f(tubeProg.u.uTone, tone);
      gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE); gl.depthMask(false);
      gl.bindVertexArray(tubes.vao);
      gl.drawArrays(gl.TRIANGLES, 0, tubes.n);
      gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }
    if (points.n) {
      gl.useProgram(pointProg.p);
      gl.uniformMatrix4fv(pointProg.u.uProj, false, proj);
      gl.uniformMatrix4fv(pointProg.u.uView, false, view);
      gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
      gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uWave, hallWave()); gl.uniform1f(pointProg.u.uGain, hall.on && !S.lightTheme ? (inside.on ? 0.85 : 0.34) * (S.session ? 1 : Math.max(0.35, Math.min(1, 3 / orbit.dist))) : 1);
      gl.uniform1f(pointProg.u.uPx, (S.session ? 900 : canvas.height) * 0.5 * modelScale());
      gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
      gl.depthMask(false);
      gl.bindVertexArray(points.vao);
      gl.drawArrays(gl.POINTS, 0, points.n);
      gl.depthMask(true);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }
    hallDraw(proj, view, model, time);
    drawExtra(proj, view, extraLines);
    drawPanels(proj, view, model);
    // Round nine: on the 2-D page the labels are drawn after the post effects (bloom, depth of
    // field and fog used to run over the text and blur it); in a headset there are none.
    if (S.deferLabels) S.labelArgs = [proj, view, model]; else drawLabels(proj, view, model);
    gl.bindVertexArray(null);
  }

  function peerLines() {
    // Other viewers: a small cross where their head is (model space → world).
    const out = [];
    const model = modelMatrix();
    for (const p of S.peers) {
      if (!p.head || p.id === S.me) continue;
      const c = M.point(model, p.head);
      const d = 0.04 * modelScale();
      for (const ax of [[d, 0, 0], [0, d, 0], [0, 0, d]]) out.push(c[0] - ax[0], c[1] - ax[1], c[2] - ax[2], 0.47, 0.78, 1, 1, c[0] + ax[0], c[1] + ax[1], c[2] + ax[2], 0.47, 0.78, 1, 1);
    }
    return out;
  }

  function grid() {
    // Grounded holographic pedestal & orbital telemetry rings locking the model to the VR deck.
    const out = [];
    const t = performance.now() / 1000;
    const cx = place.pos[0], cy = Math.max(0.08, place.pos[1]), cz = place.pos[2];
    const rBase = Math.max(0.55, Math.min(1.6, radius() * place.scale * 0.65));
    const rTop = rBase * 0.58;
    const ring = (x, y, z, r, segs, col, rot) => {
      for (let i = 0; i < segs; i++) {
        const a0 = rot + i / segs * TAU, a1 = rot + (i + 1) / segs * TAU;
        out.push(x + Math.cos(a0) * r, y, z + Math.sin(a0) * r, ...col, x + Math.cos(a1) * r, y, z + Math.sin(a1) * r, ...col);
      }
    };
    const cyan = [0.22, 0.78, 1.0, 0.72], indigo = [0.52, 0.54, 1.0, 0.48], dim = [0.22, 0.72, 1.0, 0.25];
    // Locked floor pedestal rings
    ring(cx, 0.012, cz, rBase, 48, cyan, 0);
    ring(cx, 0.014, cz, rBase * 0.78, 32, indigo, t * 0.12);
    ring(cx, 0.016, cz, rBase * 1.28, 64, dim, -t * 0.05);
    // 8 architectural light-struts linking the floor stage up to the model collar
    const collarY = Math.min(cy, 0.42);
    for (let i = 0; i < 8; i++) {
      const a = i / 8 * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      out.push(cx + ca * rBase, 0.012, cz + sa * rBase, 0.22, 0.78, 1.0, 0.42, cx + ca * rTop, collarY, cz + sa * rTop, 0.52, 0.56, 1.0, 0.16);
    }
    // Slowly counter-rotating holographic telemetry rings around the model
    const midY = cy + Math.max(0.4, radius() * place.scale * 0.45);
    ring(cx, collarY, cz, rTop, 32, [0.32, 0.84, 1.0, 0.45], -t * 0.18);
    for (let i = 0; i < 24; i++) {
      const a = t * 0.08 + i / 24 * TAU;
      const ca = Math.cos(a), sa = Math.sin(a);
      const r0 = rBase * 1.04, r1 = rBase * (i % 3 === 0 ? 1.14 : 1.08);
      out.push(cx + ca * r0, 0.015, cz + sa * r0, ...cyan, cx + ca * r1, 0.015, cz + sa * r1, ...indigo);
    }
    // Subtle vertical holo-core axis through the tower
    out.push(cx, 0.012, cz, 0.22, 0.80, 1.0, 0.35, cx, midY + 0.6, cz, 0.52, 0.54, 1.0, 0.08);
    return out;
  }

  // ------------------------------------------------------------------------------------------
  // Picking: a world ray against nodes (spheres inflated for easy aiming) and the timeline.

  function pick(origin, dir) {
    const inv = M.invert(modelMatrix());
    const o = M.point(inv, origin);
    const d = M.dir(inv, dir);
    const dl = len(d);
    const dn = [d[0] / dl, d[1] / dl, d[2] / dl];
    let best = null, bestT = Infinity;
    const minR = 0.02 / modelScale();
    for (const n of S.nodes.values()) {
      if (!visible(n)) continue;
      let t;
      if (n.ring) {
        if (Math.abs(dn[1]) < 1e-6) continue;
        t = (n.p[1] - o[1]) / dn[1]; if (t < 0) continue;
        const rr = Math.hypot(o[0] + dn[0] * t, o[2] + dn[2] * t); if (rr < n.ring[0] || rr > n.ring[1]) continue;
      } else if (n.b) {
        let t0 = -Infinity, t1 = Infinity;
        for (let k = 0; k < 3; k++) {
          const lo = n.p[k] - n.b[k], hi = n.p[k] + n.b[k];
          if (Math.abs(dn[k]) < 1e-9) { if (o[k] < lo || o[k] > hi) { t0 = Infinity; break; } continue; }
          let a = (lo - o[k]) / dn[k], b = (hi - o[k]) / dn[k];
          if (a > b) [a, b] = [b, a];
          t0 = Math.max(t0, a); t1 = Math.min(t1, b);
        }
        if (t0 > t1 || t1 < 0) continue;
        t = Math.max(t0, 0);
      } else {
        if (n.k === 'star' && !n.t) continue;
        const r = Math.max(n.s * 1.6, minR);
        const oc = sub(o, n.p);
        const b = dot(oc, dn), c = dot(oc, oc) - r * r;
        const disc = b * b - c;
        if (disc < 0) continue;
        t = -b - Math.sqrt(disc);
        if (t < 0) continue;
      }
      if (t < bestT) { bestT = t; best = n; }
    }
    const tl = timelineBar();
    if (tl && Math.abs(dn[2]) > 1e-6) {
      const t = (tl.z - o[2]) / dn[2];
      if (t > 0 && t < bestT) {
        const x = o[0] + dn[0] * t, y = o[1] + dn[1] * t;
        if (x >= tl.x0 - 0.02 && x <= tl.x1 + 0.02 && Math.abs(y - tl.y) < 0.04) return { timeline: Math.round(Math.min(1, Math.max(0, (x - tl.x0) / (tl.x1 - tl.x0))) * (S.timeline.count - 1)), t };
      }
    }
    return best ? { node: best, t: bestT } : null;
  }

  function describe(n) {
    if (!n) return;
    if ($('steer')) $('steer').hidden = true;
    const t = n.t || {};
    const bits = [];
    if (t.layer != null) bits.push(T('layer') + ' ' + t.layer);
    if (t.head != null) bits.push(T('head') + ' ' + t.head);
    if (t.token != null) bits.push(T('token') + ' ' + t.token);
    if (t.unit != null) bits.push(T('unit') + ' ' + t.unit);
    $('info').hidden = false;
    $('info-title').textContent = partTitle(n); selActions(S.nodes.get(S.selected) || n); hud.dirty = true;
    $('info-text').textContent = bits.join(' · ') + (n.d ? '\n' + n.d : '');
    const cv = $('info-chart');
    if (n.v && n.v.length && n.k !== 'head') { cv.hidden = false; paintChart(cv.getContext('2d'), n, 0, 0, cv.width, cv.height, false); } else cv.hidden = true;
    const a = S.pinned && S.pinned.nodes.get(n.id);
    $('info-compare').hidden = !a;
    if (a) $('info-compare').textContent = T('Run A') + ': ' + (a.l || '') + (a.d ? ' · ' + a.d : '');
  }

  function choose(hit, quiet, add) {
    if (!hit) return;
    if (hit.menu != null) { menuPress(hit.menu); return; }
    if (add && hit.node) { change(() => { if (S.multi.has(hit.node.id)) S.multi.delete(hit.node.id); else S.multi.add(hit.node.id); }); return; }
    if (hit.timeline != null) { send({ t: 'select', token: hit.timeline }); return; }
    const n = hit.node;
    if (S.linking && finishLink(n.id)) return;
    if (portalOf(n)) { openRoom(portalOf(n)); return; }
    S.selected = n.id;
    // Linked parts of other models light up with it.
    const partners = linkedTo(n.id); if (partners.length) { S.multi = new Set(partners); S.dirty = true; }
    describe(n);
    neuronAsk(n);
    labels.key = '';
    rebuildLabels();
    if (!quiet && S.style === 'points' && n.k === 'point' && n.t && n.t.unit != null) { send({ t: 'select', id: 'sel' + Date.now(), row: n.t.unit }); if (viewAction('focus')) viewCall('focus', { row: n.t.unit }); }
    else if (!quiet && n.t && Object.keys(n.t).length) send({ t: 'select', id: 'sel' + Date.now(), ...n.t });
    panelsUi();
  }

  // ------------------------------------------------------------------------------------------
  // In-place panels: real values (bars, heatmaps) drawn into textures on the nodes that carry
  // them; the chosen node's values in the inspect panel; compare against a pinned run.

  const quadProg = compile(
    `layout(location=0) in vec2 aCorner;
     uniform mat4 uProj, uView, uModel; uniform vec3 uC, uU, uV; uniform int uBill; uniform vec2 uSize; uniform float uScale; out vec2 vUv;
     void main() {
       vUv = vec2(aCorner.x + 0.5, 0.5 - aCorner.y);
       if (uBill == 1) { vec4 v = uView * uModel * vec4(uC, 1.0); v.xy += aCorner * uSize * uScale; gl_Position = uProj * v; }
       else gl_Position = uProj * uView * uModel * vec4(uC + aCorner.x * 2.0 * uU + aCorner.y * 2.0 * uV, 1.0);
     }`,
    `in vec2 vUv; uniform sampler2D uTex; uniform float uAlpha; out vec4 o; void main() { o = texture(uTex, vUv); o.a *= uAlpha; if (o.a < 0.02) discard; }`
  );
  const MAX_PANELS = 48;
  const texCache = new Map(); // id → {tex, key, used}
  const pcanvas = document.createElement('canvas'); pcanvas.width = 512; pcanvas.height = 384;
  const pctx = pcanvas.getContext('2d');

  function heatColor(t) {
    t = Math.max(0, Math.min(1, t));
    const r = Math.round(255 * Math.min(1, 1.6 * t)), g = Math.round(255 * Math.max(0, Math.min(1, 2 * t - 0.4))), b = Math.round(255 * Math.max(0, 0.6 - t) + 255 * Math.max(0, t - 0.85) * 3);
    return 'rgb(' + r + ',' + g + ',' + Math.min(255, b) + ')';
  }
  function fmt(v) { const a = Math.abs(v); return a >= 100 ? v.toFixed(0) : a >= 1 ? v.toFixed(2) : v.toFixed(3); }

  // A chart of a node's values: a heatmap when it has a grid, else bars. `text` adds the title
  // and the detail lines (textures); the 2-D inspect panel has its own DOM text.
  function paintChart(c, n, x, y, w, h, text) {
    c.save();
    c.clearRect(x, y, w, h);
    c.fillStyle = S.lightTheme ? 'rgba(255,255,255,0.95)' : 'rgba(13,17,23,0.92)'; c.fillRect(x, y, w, h);
    let top = y + 6, bottom = y + h - 6;
    if (text) {
      c.fillStyle = S.lightTheme ? '#1f2328' : '#e6edf3'; c.font = '600 26px system-ui, sans-serif'; c.textBaseline = 'top';
      c.fillText((n.l || n.id).slice(0, 34), x + 10, y + 8, n.v && n.v.length > 1 ? w - 200 : w - 20);
      top = y + 42;
      if (n.d) {
        c.font = '18px system-ui, sans-serif'; c.fillStyle = '#8b949e';
        const words = n.d.split(' '); let line = '', lines = [];
        for (const wd of words) { if (c.measureText(line + wd).width > w - 20) { lines.push(line); line = ''; } line += wd + ' '; }
        lines.push(line); lines = lines.slice(0, 4);
        lines.forEach((l, i) => c.fillText(l, x + 10, bottom - 22 * (lines.length - i)));
        bottom -= 22 * lines.length + 6;
      }
    }
    const v = n.v || [];
    if (v.length === 1) {
      // One value: a big number and a gauge against the panel's own scale (a single bar of
      // zero height used to leave the panel empty).
      const x0 = v[0], ch = bottom - top;
      c.fillStyle = S.lightTheme ? '#1f2328' : '#e6edf3'; c.font = '600 ' + Math.round(Math.min(96, ch * 0.55)) + 'px ui-monospace, monospace'; c.textBaseline = 'middle';
      c.fillText(fmt(x0), x + 14, top + ch * 0.38);
      const g = Math.max(0, Math.min(1, Math.abs(x0) > 1 ? 1 : Math.abs(x0)));
      c.fillStyle = S.lightTheme ? '#d0d7de' : '#30363d'; c.fillRect(x + 14, bottom - 26, w - 28, 14);
      c.fillStyle = S.lightTheme ? '#2f6fd0' : 'rgba(120,200,255,0.95)'; c.fillRect(x + 14, bottom - 26, (w - 28) * g, 14);
    } else if (v.length) {
      let lo = Infinity, hi = -Infinity;
      for (const a of v) { lo = Math.min(lo, a); hi = Math.max(hi, a); }
      const span = hi - lo || 1;
      const ch = bottom - top;
      if (n.g) {
        const [rows, cols] = n.g, cw = (w - 20) / cols, rh = ch / rows;
        for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) { c.fillStyle = heatColor((v[r * cols + k] - lo) / span); c.fillRect(x + 10 + k * cw, top + r * rh, Math.ceil(cw), Math.ceil(rh)); }
      } else {
        const bw = (w - 20) / v.length, z = lo < 0 ? top + ch * hi / span : bottom;
        for (let i = 0; i < v.length; i++) {
          const bh = (v[i] / (lo < 0 ? span : hi || 1)) * (lo < 0 ? ch : ch);
          c.fillStyle = i === (S.state.layer | 0) && n.k === 'panel' ? (S.lightTheme ? '#c96a00' : '#ffb040') : (S.lightTheme ? '#2f6fd0' : 'rgba(120,200,255,0.9)');
          c.fillRect(x + 10 + i * bw, bh >= 0 ? z - bh : z, Math.max(1, bw - 1), Math.abs(bh));
        }
      }
      if (text) { c.font = '16px ui-monospace, monospace'; c.fillStyle = '#8b949e'; c.textBaseline = 'top'; c.fillText(fmt(lo) + ' … ' + fmt(hi), x + w - 170, y + 12); }
    }
    c.restore();
  }

  function panelTexture(n) {
    const key = (S.lightTheme ? 'L' : 'D') + (n.l || '') + '|' + (n.d || '') + '|' + (n.v ? n.v.length + ':' + n.v.slice(0, 64).join(',') + n.v[n.v.length - 1] : '') + '|' + S.state.layer;
    let e = texCache.get(n.id);
    if (e && e.key === key) { e.used = performance.now(); return e.tex; }
    if (!e) { e = { tex: gl.createTexture() }; texCache.set(n.id, e); }
    paintChart(pctx, n, 0, 0, 512, 384, true);
    gl.bindTexture(gl.TEXTURE_2D, e.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pcanvas);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    e.key = key; e.used = performance.now();
    if (texCache.size > MAX_PANELS * 2) {
      const old = [...texCache.entries()].sort((a, b) => a[1].used - b[1].used).slice(0, texCache.size - MAX_PANELS * 2);
      for (const [id, o] of old) { gl.deleteTexture(o.tex); texCache.delete(id); }
    }
    return e.tex;
  }

  // Which nodes get a panel this frame: every panel node, maps (heatmap planes) and the chosen
  // node when it carries values; nearest first, at most MAX_PANELS.
  function panelNodes() {
    const eye = S.headModel || [0, 0, 2];
    const out = [];
    for (const n of S.nodes.values()) if (n.v && n.v.length && visible(n) && (n.k === 'panel' || n.k === 'map' || (n.id === S.selected && n.v.length > 1 && n.k !== 'head'))) out.push(n);
    out.sort((a, b) => (b.id === S.selected) - (a.id === S.selected) || len(sub(a.p, eye)) - len(sub(b.p, eye)));
    return out.slice(0, MAX_PANELS);
  }

  function drawPanels(proj, view, model) {
    const list = panelNodes();
    const menu = S.menuOpen && S.session ? [menuQuad()] : [];
    const lectern = S.session && vcon.on && vcon.pose && S.mode !== '2d' ? vcon.pose : null;
    if (!list.length && !menu.length && !lectern && !wbOn()) return;
    gl.useProgram(quadProg.p);
    gl.uniformMatrix4fv(quadProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(quadProg.u.uView, false, view);
    gl.uniform1f(quadProg.u.uScale, modelScale());
    gl.activeTexture(gl.TEXTURE0); gl.uniform1i(quadProg.u.uTex, 0);
    gl.bindVertexArray(labels.vao);
    gl.uniformMatrix4fv(quadProg.u.uModel, false, model);
    for (const n of list) {
      const wall = n.k === 'panel' && n.g ? wallOf(n) : null;
      gl.bindTexture(gl.TEXTURE_2D, wall ? gridTexture(n) : panelTexture(n));
      gl.uniform1f(quadProg.u.uAlpha, 1);
      if (wall) {
        gl.uniform1i(quadProg.u.uBill, 0);
        gl.uniform3fv(quadProg.u.uC, n.p); gl.uniform3fv(quadProg.u.uU, wall.u); gl.uniform3fv(quadProg.u.uV, wall.v);
      } else if (n.k === 'map') {
        // A horizontal plane on top of the map's slab.
        gl.uniform1i(quadProg.u.uBill, 0);
        gl.uniform3fv(quadProg.u.uC, [n.p[0], n.p[1] + (n.b ? n.b[1] : 0) + 0.001, n.p[2]]);
        gl.uniform3fv(quadProg.u.uU, [n.b ? n.b[0] : 0.1, 0, 0]); gl.uniform3fv(quadProg.u.uV, [0, 0, -(n.b ? n.b[2] : 0.1)]);
      } else if (n.k === 'panel') {
        gl.uniform1i(quadProg.u.uBill, 1);
        gl.uniform3fv(quadProg.u.uC, n.p);
        const w = n.b ? n.b[0] * 2 : 0.3; gl.uniform2fv(quadProg.u.uSize, [w, w * 0.75]);
      } else {
        // The chosen node's values, beside it.
        gl.uniform1i(quadProg.u.uBill, 1);
        gl.uniform3fv(quadProg.u.uC, [n.p[0] + 0.18, n.p[1] + 0.12, n.p[2]]);
        gl.uniform2fv(quadProg.u.uSize, [0.28, 0.21]);
      }
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    wbDraw(S.xrFrame);
    if (lectern && !S.menuOpen && !(focus.stack.length && wbOn())) {
      gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
      gl.uniform1i(quadProg.u.uBill, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, vconTexture());
      gl.uniform1f(quadProg.u.uAlpha, 0.96);
      gl.uniform3fv(quadProg.u.uC, lectern.c); gl.uniform3fv(quadProg.u.uU, lectern.u); gl.uniform3fv(quadProg.u.uV, lectern.v);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
    }
    if (menu.length) {
      const q = menu[0];
      const nowM = performance.now();
      const menuAnimating = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected || (S.menuFlash && nowM - S.menuFlash.at < 480));
      if (menuAnimating && nowM - (S.lastMenuPaint || 0) > 55) S.menuDirty = true;
      gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
      gl.uniform1i(quadProg.u.uBill, 0);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, menuTexture());
      gl.uniform1f(quadProg.u.uAlpha, 0.97);
      gl.uniform3fv(quadProg.u.uC, q.c); gl.uniform3fv(quadProg.u.uU, q.u); gl.uniform3fv(quadProg.u.uV, q.v);
      gl.disable(gl.DEPTH_TEST);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.enable(gl.DEPTH_TEST);
    }
  }

  // Compare: run A pinned, drawn as ghosts beside the live run (B).
  // The shelf: frozen copies of earlier runs or other models (each with its own place, size and
  // on/off), shown beside the live model. Run A (compare) is the first item.
  S.shelf = [];
  function compareNodes() {
    const out = [];
    const items = [...(S.pinned ? [{ ...S.pinned, key: 'A', off: [hall.on ? -2.7 : -1.6, 0, 0], scale: 1, on: true }] : []), ...S.shelf];
    for (const it of items) {
      if (!it.on) continue;
      for (const n of it.nodes.values()) if (n.k !== 'star' && n.k !== 'panel' && n.k !== 'field' && n.k !== 'terrain') out.push({ ...n, id: it.key + ':' + n.id, p: [n.p[0] * it.scale + it.off[0], n.p[1] * it.scale + it.off[1], n.p[2] * it.scale + it.off[2]], s: n.s * it.scale, b: n.b ? n.b.map((x) => x * it.scale) : undefined, ghost: true });
    }
    return out;
  }
  // Live models (the app's model sessions, `state.models`): each placed, run, paused and
  // unloaded on its own; they replace frozen shelf copies whenever the app can run the model.
  function liveModels() { return S.state.models || []; }
  function modelCall(action, args) { call('view.models.' + action, args || {}); }
  function addLive() { modelCall('add', { current: true }); toast(T('Adding a live model') + ': ' + (S.state.model || '')); }
  function moveLive(m, dx) { const p = m.place || [0, 0, 0]; modelCall('place', { id: m.id, at: [p[0] + dx, p[1], p[2]] }); }
  function modelLine(m) { const mb = (x) => (x / 1048576).toFixed(0) + ' MB'; return m.name + ' · ' + T(m.status_label || m.status) + ' · ' + mb(m.memory_bytes || 0) + ' / ' + mb(m.need_bytes || 0) + ' · ' + (m.tokens_per_second || 0).toFixed(1) + ' tok/s'; }
  function legendUi() {
    let b = $('legend');
    const items = S.style === 'points' ? [...S.nodes.values()].filter((n) => /^lg\d+$/.test(n.id)).sort((a, b) => parseInt(a.id.slice(2), 10) - parseInt(b.id.slice(2), 10)) : [];
    if (!items.length) { if (b) b.hidden = true; return; }
    if (!b) { b = document.createElement('div'); b.id = 'legend'; b.className = 'legend'; b.style.cssText = 'position:fixed;bottom:56px;inset-inline-start:12px;max-width:260px;padding:8px 10px;border-radius:8px;background:var(--panel,rgba(20,24,30,0.82));color:var(--ink,#e6edf3);font:12px system-ui;pointer-events:none'; document.body.appendChild(b); }
    b.hidden = false; b.innerHTML = '';
    const head = document.createElement('div'); head.textContent = T('Legend'); head.style.cssText = 'opacity:0.7;margin-bottom:4px'; b.appendChild(head);
    for (const n of items.slice(0, 12)) { const r = document.createElement('div'); const sw = document.createElement('span'); sw.style.cssText = 'display:inline-block;width:10px;height:10px;border-radius:5px;margin-inline-end:6px;background:' + n.c; r.appendChild(sw); r.appendChild(document.createTextNode(n.l || '')); b.appendChild(r); }
  }
  function shelve() {
    if (S.state.model && S.family !== 'dataset' && !S.frozenOnly) { addLive(); return; }
    const k = S.shelf.length;
    S.shelf.push({ key: 'M' + (k + 1), title: S.title, nodes: new Map([...S.nodes].map(([a, v]) => [a, { ...v }])), off: [1.6 * (k + 1), 0, 0], scale: 1, on: true });
    toast(T('Added to the shelf') + ': ' + S.title); S.dirty = true; S.menuDirty = true; panelsUi();
  }
  function pinRun() {
    if (S.pinned) { S.pinned = null; toast(T('Compare off')); }
    else { S.pinned = { nodes: new Map([...S.nodes].map(([k, v]) => [k, { ...v }])), title: S.title }; toast(T('Run A pinned: run again to compare')); }
    S.dirty = true; panelsUi(); S.menuDirty = true;
  }

  function summary(r) {
    if (r == null) return '';
    if (typeof r !== 'object') return String(r);
    const parts = [];
    for (const k of ['message', 'view', 'status', 'answer', 'text', 'result']) if (r[k] != null && typeof r[k] !== 'object') parts.push(String(r[k]));
    if (!parts.length) parts.push(JSON.stringify(r).slice(0, 200));
    return parts.join(' · ').slice(0, 300);
  }

  // ------------------------------------------------------------------------------------------
  // Actions (catalog), prompt runs, search, bookmarks, layouts.

  function call(name, args) {
    S.pendingCalls++;
    send({ t: 'call', id: 'c' + Date.now() + Math.random().toString(16).slice(2, 6), name, args: args || {} });
    toast(T('Sent') + ': ' + name.replace(/^view\./, ''));
  }
  function promptAction() {
    const a = (S.state.actions || []).find((x) => /\.run$/.test(x.name) && (x.params || []).some((p) => p.name === 'prompt'));
    return a || null;
  }
  function runPrompt(text) {
    const a = promptAction();
    S.lastPrompt = text;
    if (text) store.set('modeldive.prompt', text);
    if (!a) {
      // Auto-switch to Live Galaxy and run the prompt so Run works from Overview / 3-D World too!
      openRoom('Live');
      S.menuStatus = { text: T('Starting the live run…'), at: performance.now() };
      S.menuDirty = true;
      setTimeout(() => call('view.live.run', text ? { prompt: text } : {}), 180);
      return;
    }
    call(a.name, text ? { prompt: text } : {});
  }
  function search(q) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    const out = [];
    for (const n of S.nodes.values()) {
      if (n.k === 'star') continue;
      const hay = ((n.l || '') + ' ' + n.id + ' ' + (n.d || '')).toLowerCase();
      if (hay.includes(q)) out.push(n);
      if (out.length >= 40) break;
    }
    return out;
  }
  function focusOn(n) {
    choose({ node: n });
    if (!S.session) flyTo(n.p, Math.max(0.12, Math.min(orbit.dist, n.k === 'head' || n.k === 'stream' ? 0.25 : 0.7)));
  }
  const saved = (k) => { try { return JSON.parse(store.get(k) || '[]'); } catch (_) { return []; } };
  function addBookmark() {
    const n = S.nodes.get(S.selected);
    if (!n) { toast(T('Choose something first')); return; }
    const list = saved('modeldive.bookmarks');
    list.unshift({ name: (n.l || n.id) + ' · ' + (S.title || '').slice(0, 30), id: n.id, t: n.t || {}, family: S.family });
    store.set('modeldive.bookmarks', JSON.stringify(list.slice(0, 50)));
    toast(T('Bookmarked')); panelsUi(); S.menuDirty = true;
  }
  function openBookmark(b) {
    const n = S.nodes.get(b.id);
    if (n) focusOn(n); else if (b.t && Object.keys(b.t).length) send({ t: 'select', id: 'bm' + Date.now(), ...b.t });
  }
  function saveLayout() {
    const list = saved('modeldive.layouts');
    list.unshift({ name: T('Layout') + ' ' + new Date().toLocaleTimeString(), view: viewState(), place: { ...place, pos: [...place.pos] }, orbit: { ...orbit, target: [...orbit.target] } });
    store.set('modeldive.layouts', JSON.stringify(list.slice(0, 20)));
    toast(T('Layout saved')); panelsUi(); S.menuDirty = true;
  }
  function openLayout(l) {
    if (!l || typeof l !== 'object') return;
    change(() => setViewState(l.view));
    const vec3 = (a) => Array.isArray(a) && a.length === 3 && a.every((v) => typeof v === 'number' && Number.isFinite(v)) ? [a[0], a[1], a[2]] : null;
    const fin = (v) => typeof v === 'number' && Number.isFinite(v);
    if (l.place && typeof l.place === 'object') {
      const pos = vec3(l.place.pos);
      if (pos) place.pos = pos;
      if (fin(l.place.yaw)) place.yaw = l.place.yaw;
      if (fin(l.place.scale) && l.place.scale > 0) place.scale = l.place.scale;
    }
    if (l.orbit && typeof l.orbit === 'object') {
      if (fin(l.orbit.yaw)) orbit.yaw = l.orbit.yaw;
      if (fin(l.orbit.pitch)) orbit.pitch = l.orbit.pitch;
      if (fin(l.orbit.dist) && l.orbit.dist > 0) orbit.dist = l.orbit.dist;
      const target = vec3(l.orbit.target);
      if (target) orbit.target = target;
      const fly = vec3(l.orbit.fly);
      if (fly) orbit.fly = fly;
    }
  }
  function stepToken(d) {
    if (!S.timeline) return;
    const at = Math.max(0, Math.min(S.timeline.count - 1, (S.timeline.position | 0) - 1 + d));
    send({ t: 'select', id: 'tl' + Date.now(), token: at });
  }

  // The commands every menu shows (2-D side panel, VR wrist/radial menu).
  function commands() {
    return [
      ['Undo', undo, S.undo.length > 0], ['Redo', redo, S.redo.length > 0],
      ['Isolate', isolateSelected, !!S.selected], ['Hide', hideSelected, !!S.selected], ['Show all', showAll, true],
      ['Expand / collapse', toggleCollapse, true], ['Detail: ' + S.detail, cycleDetail, true],
      ['Bookmark', addBookmark, !!S.selected], ['Save layout', saveLayout, true],
      [S.pinned ? 'Compare off' : 'Pin run A', pinRun, true],
      ['◀ token', () => stepToken(-1), !!S.timeline], ['token ▶', () => stepToken(1), !!S.timeline],
      ['Run again', () => runPrompt(S.lastPrompt), !!promptAction()],
      ['Bigger', () => scaleSel(1.5), targets().length > 0], ['Smaller', () => scaleSel(1 / 1.5), targets().length > 0],
      ['Hide selection', hideSel, targets().length > 0], ['Isolate selection', isolateSel, targets().length > 0], ['Clear selection', clearSel, S.multi.size > 0],
      ['Silence (re-run)', silenceSel, targets().some((n) => n.k === 'head' || n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))],
      ['Clear interventions', () => intervene({ clear: true }), true],
      ['Colour: ' + S.colourBy, cycleColour, !!optionsAction()],
      ['Gradient (backward)', () => viewCall('gradient', {}), !!viewAction('gradient')],
      ['Head ×0.5 (re-run)', () => steerSel(0.5), targets().some((n) => n.k === 'head')], ['Head ×2 (re-run)', () => steerSel(2), targets().some((n) => n.k === 'head')],
      ['Neuron +10 (re-run)', () => steerSel(10), targets().some((n) => n.k === 'neuron')], ['Neuron −10 (re-run)', () => steerSel(-10), targets().some((n) => n.k === 'neuron')],
      ['Go inside', () => goInside(S.state.layer != null ? S.state.layer : 0), true], ['Layer up', () => elevator(1), inside.on], ['Layer down', () => elevator(-1), inside.on],
      ['Ride the token', rideToken, true], ['Overview', popOut, true],
      ['Layout: ' + (hall.flat ? 'tower' : 'hall'), () => { hall.flat = !hall.flat; store.set('modeldive.flat', hall.flat ? '1' : '0'); hall.fitKey = ''; S.dirty = true; if (hall.flat) { hallLayout(); fit(); } }, S.source === 'Live'],
      ['Wall panels: ' + (hall.wall ? 'on' : 'off'), () => { hall.wall = !hall.wall; S.dirty = true; }, hall.on && !S.session], ['Flow: ' + (hall.flow ? 'on' : 'off'), () => { hall.flow = !hall.flow; S.dirty = true; }, true],
      ['Place on a surface', startPlacing, !!S.session], ['Size: desk', () => preset('desk'), !!S.session], ['Size: room', () => preset('room'), !!S.session], ['Size: walk-in', () => preset('walk'), !!S.session],
      [S.spin ? 'Stop spin' : 'Auto-spin', () => { S.spin = !S.spin; S.menuDirty = true; }, !!S.session],
      [ar.lockModel ? 'Unlock model' : 'Lock model', toggleLockModel, !!S.session], [ar.lockMe ? 'Unlock me' : 'Lock me', () => { ar.lockMe = !ar.lockMe; S.menuDirty = true; }, !!S.session],
      ['Passthrough: ' + Math.round((1 - ar.dim) * 100) + '%', () => { ar.dim = ar.dim >= 0.9 ? 0 : Math.round((ar.dim + 0.3) * 10) / 10; S.menuDirty = true; }, S.mode === 'immersive-ar'],
      ['Re-align: touch two points', () => startAlign('touch'), S.mode === 'immersive-ar'], ['Re-align: room marker', () => startAlign('marker'), S.mode === 'immersive-ar'],
      ['Forget reference points', () => { ar.align.saved = null; S.menuDirty = true; }, !!ar.align.saved],
      ['Link to another model', startLink, !!S.selected], ['Clear links', () => { S.links = []; saveLinks(); S.dirty = true; }, S.links.length > 0],
      ['Add to shelf', shelve, S.nodes.size > 0], ['Shelf off/on', () => { for (const it of S.shelf) it.on = !it.on; S.dirty = true; }, S.shelf.length > 0], ['Clear shelf', () => { S.shelf = []; S.dirty = true; }, S.shelf.length > 0],
      ['Seated mode', () => { S.seated = !S.seated; place.pos[1] += S.seated ? -0.45 : 0.45; }, !!S.session],
      ['Comfort vignette', () => { comfort.on = !comfort.on; store.set('modeldive.comfort', comfort.on ? 'on' : 'off'); toast(T('Comfort vignette') + ': ' + T(comfort.on ? 'on' : 'off')); }, true],
      ['Theme: ' + (S.lightTheme ? 'light' : 'dark'), () => { try { localStorage.setItem('modeldive.theme', S.lightTheme ? 'dark' : 'light'); } catch (_) {} applyTheme(); }, true],
      ['Quality: ' + (S.quality === 'fast' ? 'fast' : 'high'), () => { S.quality = S.quality === 'fast' ? 'high' : 'fast'; S.menuDirty = true; }, !S.session],
    ];
  }

  // ------------------------------------------------------------------------------------------
  // 2-D side panel (any browser; also the Quest browser's flat page).

  function panelsUi() {
    const box = $('menu-body');
    if (!box || $('menu').hidden) return;
    const tab = S.tab || 'tools';
    for (const b of document.querySelectorAll('#menu .tabs button')) b.classList.toggle('on', b.dataset.tab === tab);
    box.innerHTML = '';
    const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
    const btn = (label, fn, on) => { const b = el('button', 'small', T(label.replace(/: .*/, '')) + (label.includes(': ') ? ': ' + T(label.split(': ')[1]) : '')); b.disabled = on === false; b.onclick = fn; return b; };
    if (tab === 'tools') {
      const row = el('div', 'grid');
      for (const [l, f, on] of commands()) row.appendChild(btn(l, f, on));
      box.appendChild(row);
      box.appendChild(el('div', 'muted', T('Filter')));
      const kinds = [...new Set([...S.nodes.values()].map((n) => n.k))].sort();
      const fr = el('div', 'row');
      for (const k of kinds) {
        const lab = el('label', 'chk'); const c = el('input'); c.type = 'checkbox'; c.checked = S.kinds[k] !== false;
        c.onchange = () => change(() => { S.kinds[k] = c.checked; });
        lab.appendChild(c); lab.appendChild(document.createTextNode(' ' + T(k) + ' (' + [...S.nodes.values()].filter((n) => n.k === k).length + ')'));
        fr.appendChild(lab);
      }
      box.appendChild(fr);
      box.appendChild(el('div', 'muted', T('Scene') + ': ' + (S.family ? T(S.family) : '') + ' · ' + S.nodes.size + ' ' + T('nodes') + ' · ' + S.edges.size + ' ' + T('edges')));
    } else if (tab === 'find') {
      const q = el('input', 'wide'); q.placeholder = T('Search layers, heads, tokens…'); q.setAttribute('aria-label', T('Find')); q.value = S.query || '';
      const res = el('div', 'list');
      const fill = () => { S.query = q.value; res.innerHTML = ''; for (const n of search(q.value)) { const b = btn(n.l || n.id, () => focusOn(n)); b.title = n.d || ''; res.appendChild(b); } };
      q.oninput = fill; box.appendChild(q); box.appendChild(res); fill(); q.focus();
      box.appendChild(el('div', 'muted', T('Select by rule, e.g. kind:head layer:10-20 value<0.2')));
      const rq = el('input', 'wide'); rq.setAttribute('aria-label', T('Select by rule')); rq.value = S.rule || '';
      const rb = el('button', 'small', T('Select')); rb.onclick = () => { S.rule = rq.value; toast(selectRule(rq.value) + ' ' + T('selected')); panelsUi(); };
      box.appendChild(rq); box.appendChild(rb);
    } else if (tab === 'actions') {
      const pa = promptAction();
      if (pa) {
        const q = el('textarea', 'wide'); q.rows = 2; q.placeholder = T('Prompt'); q.setAttribute('aria-label', T('Prompt')); q.value = S.lastPrompt || '';
        const run = el('button', 'primary', T('Run')); run.id = 'run-prompt';
        run.onclick = () => runPrompt(q.value);
        box.appendChild(q); box.appendChild(run);
        const pr = el('div', 'row');
        for (const p of PRESETS) pr.appendChild(btn(p, () => { q.value = p; runPrompt(p); }));
        box.appendChild(pr);
      }
      box.appendChild(el('div', 'muted', T('Actions of this view (the app asks to confirm when needed)')));
      const list = el('div', 'list');
      for (const a of S.state.actions || []) {
        const b = btn(a.label, () => {
          const args = {};
          for (const p of a.params || []) {
            if (p.name === 'prompt' && pa) continue;
            const v = prompt(a.label + ' — ' + p.name + (p.required ? ' *' : ''), '');
            if (v == null) return;
            if (v === '') continue;
            args[p.name] = p.type === 'integer' ? parseInt(v, 10) : p.type === 'number' ? parseFloat(v) : p.type === 'boolean' ? v === 'true' || v === '1' : v;
          }
          call(a.name, args);
        });
        b.dataset.action = a.name;
        list.appendChild(b);
      }
      box.appendChild(list);
      if (S.results.length) {
        box.appendChild(el('div', 'muted', T('Results')));
        for (const r of S.results.slice(0, 8)) box.appendChild(el('div', 'result ' + (r.ok ? 'ok' : 'bad'), r.name.replace(/^view\./, '') + ': ' + r.text));
      }
    } else if (tab === 'control') {
      // Round four: steering sliders for the chosen part, a residual direction from words,
      // patching from another run, colour-by. Each change re-runs the model in the app.
      const n = S.nodes.get(S.selected), t = (n && n.t) || {};
      box.appendChild(el('div', 'muted', n ? (n.l || n.id) + ' · ' + T(n.k) : T('Choose a head, neuron or layer first')));
      const slider = (label, min, max, stepv, val, send) => {
        const row = el('div', 'row'); const lab = el('span', 'muted', T(label) + ': ' + val); const r = el('input'); r.type = 'range'; r.min = min; r.max = max; r.step = stepv; r.value = val; r.setAttribute('aria-label', T(label));
        r.oninput = () => { lab.textContent = T(label) + ': ' + r.value; }; r.onchange = () => send(parseFloat(r.value));
        row.appendChild(lab); row.appendChild(r); box.appendChild(row); return r;
      };
      if (n && n.k === 'head' && t.layer != null && t.head != null) slider('Head scale', 0, 3, 0.1, 1, (v) => intervene({ part: 'head_scale', layer: t.layer, head: t.head, scale: v }));
      if (n && (n.k === 'neuron' || (n.k === 'field' && t.unit != null)) && t.layer != null && t.unit != null) slider('Neuron add', -30, 30, 1, 0, (v) => intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: v }));
      if (n && t.layer != null) {
        slider('Channel add', -20, 20, 1, 0, (v) => intervene({ part: 'channel', layer: t.layer, unit: t.unit || 0, scale: v }));
        box.appendChild(el('div', 'muted', T('Residual direction (words)') + ' · L' + t.layer));
        const tw = el('input', 'wide'); tw.placeholder = T('toward, e.g. Rome'); tw.setAttribute('aria-label', T('toward'));
        const aw = el('input', 'wide'); aw.placeholder = T('away from, e.g. Paris'); aw.setAttribute('aria-label', T('away from'));
        box.appendChild(tw); box.appendChild(aw);
        slider('Direction strength', 0, 40, 1, 8, (v) => intervene({ part: 'direction', layer: t.layer, toward: tw.value, away: aw.value, scale: v }));
        box.appendChild(el('div', 'muted', T('Patch from another run') + ' · L' + t.layer));
        const src = el('input', 'wide'); src.placeholder = T('The other prompt'); src.value = PRESETS[1]; src.setAttribute('aria-label', T('Patch from another run'));
        const pb = el('button', 'small', T('Patch and re-run')); pb.onclick = () => intervene({ part: 'patch', layer: t.layer, source: src.value });
        box.appendChild(src); box.appendChild(pb);
      }
      const cr = el('div', 'row');
      for (const c of COLOUR_BY) { const b = btn('Colour: ' + c, () => { S.colourBy = c; viewCall('options', { colour: c }); panelsUi(); }); b.classList.toggle('on', S.colourBy === c); cr.appendChild(b); }
      box.appendChild(el('div', 'muted', T('Colour by'))); box.appendChild(cr);
      const rr = el('div', 'row'); rr.appendChild(btn('Gradient (backward)', () => viewCall('gradient', {}), !!viewAction('gradient'))); rr.appendChild(btn('Clear interventions', () => intervene({ clear: true }))); box.appendChild(rr);
    } else if (tab === 'models') {
      box.appendChild(el('div', 'muted', T('Live models: each runs on its own; the app checks memory first')));
      const top = el('div', 'row');
      top.appendChild(btn('Add the open model', addLive, !!S.state.model));
      const q = el('input', 'wide'); q.placeholder = T('The same prompt for every model'); q.setAttribute('aria-label', T('Prompt')); q.value = S.lastPrompt || '';
      top.appendChild(btn('Run all', () => { S.lastPrompt = q.value; modelCall('run', q.value ? { prompt: q.value } : {}); }, liveModels().length > 0));
      top.appendChild(btn('Stop all', () => modelCall('stop', {}), liveModels().length > 0));
      box.appendChild(q); box.appendChild(top);
      for (const m of liveModels()) {
        const card = el('div', 'card'); card.dataset.model = m.id;
        card.appendChild(el('div', '', modelLine(m)));
        if (m.reason) card.appendChild(el('div', 'muted', m.reason));
        if (m.text) card.appendChild(el('div', 'muted', m.text.slice(-200)));
        const own = el('input', 'wide'); own.placeholder = T("This model's prompt"); own.setAttribute('aria-label', T("This model's prompt"));
        const r = el('div', 'row');
        r.appendChild(btn('Run', () => modelCall('run', { id: m.id, ...(own.value ? { prompt: own.value } : S.lastPrompt ? { prompt: S.lastPrompt } : {}) }), !/refused|failed/.test(m.status)));
        r.appendChild(btn(m.status === 'paused' ? 'Resume' : 'Pause', () => modelCall('pause', { id: m.id, on: m.status !== 'paused' }), /running|paused/.test(m.status)));
        r.appendChild(btn('◀', () => moveLive(m, -0.5))); r.appendChild(btn('▶', () => moveLive(m, 0.5)));
        r.appendChild(btn('Unload', () => modelCall('unload', { id: m.id })));
        card.appendChild(own); card.appendChild(r); box.appendChild(card);
      }
      if (!liveModels().length) box.appendChild(el('div', 'muted', T('No extra models yet')));
    } else if (tab === 'saved') {
      box.appendChild(el('div', 'muted', T('Rooms') + (S.room ? ' · ' + T('now') + ': ' + S.room : '')));
      const rn = el('input', 'wide'); rn.setAttribute('aria-label', T('Room name')); rn.placeholder = T('Room name'); rn.value = S.room || '';
      const sv = el('button', 'small', T('Save room')); sv.onclick = () => saveRoom(rn.value.trim());
      box.appendChild(rn); box.appendChild(sv);
      // The room's marker to print or show on a screen: lay it flat where the model stands.
      const mk = el('button', 'small', T('Room marker')); mk.onclick = () => { const n = rn.value.trim() || S.room; if (!n) { toast(T('Room name')); return; } window.open('/marker.svg?room=' + encodeURIComponent(n), '_blank'); };
      box.appendChild(mk);
      if (ar.align.saved) box.appendChild(el('div', 'muted', T('Reference points saved with the room')));
      if (S.links.length) box.appendChild(el('div', 'muted', T('Links') + ': ' + S.links.map((l) => l.a + ' ↔ ' + l.b).slice(0, 6).join(', ')));
      for (const r of S.rooms) {
        const row = el('div', 'row');
        row.appendChild(btn('▣ ' + r.name, () => loadRoom(r.name)));
        row.appendChild(btn(T('Undo'), () => send({ t: 'room_undo', name: r.name })));
        row.appendChild(btn(T('Delete'), () => { if (confirm(T('Delete') + ' ' + r.name + '?')) send({ t: 'room_delete', name: r.name }); }));
        box.appendChild(row);
      }
      box.appendChild(el('div', 'muted', T('Bookmarks')));
      for (const b of saved('modeldive.bookmarks')) box.appendChild(btn(b.name, () => openBookmark(b)));
      box.appendChild(el('div', 'muted', T('Layouts')));
      for (const l of saved('modeldive.layouts')) box.appendChild(btn(l.name, () => openLayout(l)));
    }
  }

  // ------------------------------------------------------------------------------------------
  // VR menu: a panel on the left wrist (controllers) or in front of the viewer (hands, gaze),
  // opened with the menu / Y / B button or by pinching while looking at the left palm area.
  // Pointing at a button and pressing select runs it. Tabs: tools, actions, inspect, saved.

  const mcanvas = document.createElement('canvas'); mcanvas.width = 1536; mcanvas.height = 1152;
  const mctx = mcanvas.getContext('2d');
  const menuTex = gl.createTexture();
  let menuButtons = [];
  let menuPose = null; // {c, u, v} in world space
  function runLiveInVR() {
    const prompt = S.lastPrompt || 'Explain step by step how a transformer neural network processes words, routes information through attention heads, and predicts the next token.';
    S.lastPrompt = prompt;
    if (S.state.view !== 'Live') openRoom('Live');
    let tries = 0;
    const fire = () => {
      if (S.state.view === 'Live' || tries >= 12) {
        call('view.live.run', { prompt });
        S.menuStatus = { text: '● ' + T('The live model is writing: look up'), at: performance.now() };
        S.menuDirty = true;
      } else {
        tries++;
        setTimeout(fire, 180);
      }
    };
    setTimeout(fire, S.state.view === 'Live' ? 30 : 220);
  }
  function menuItems() {
    const tab = S.vtab || 'quick';
    const items = [['tab:quick', T('Quick')], ['tab:rooms', T('World map')], ['tab:tools', T('Tools')], ['tab:actions', T('Actions')], ['tab:models', T('Models')], ['tab:keys', T('Keyboard')], ['tab:saved', T('Saved')]];
    const body = [];
    if (tab === 'quick') {
      const liveBusy = !!(S.state && S.state.busy);
      const onOff = (name, on) => T(name) + ': ' + T(on ? 'on' : 'off');
      const scaled = (k) => { place.scale = Math.min(40, Math.max(0.05, place.scale * k)); S.dirty = true; savePlacement(); return T('Scale') + ': ' + place.scale.toFixed(2) + '×'; };
      body.push([() => { if (liveBusy) { call('view.live.stop', {}); return T('Stopping the live run…'); } runLiveInVR(); return T('Starting the live run…'); }, liveBusy ? '⏹ ' + T('Stop live run') : '▶ ' + T('Run live prompt'), true]);
      body.push([() => { openRoom('Live'); return TF('Opening {}', T('Live Galaxy')); }, '★ ' + T('Live Galaxy'), true]);
      body.push([() => { openRoom('3-D world'); return TF('Opening {}', T('3-D world')); }, '◎ ' + T('3-D world'), true]);
      body.push([() => { openRoom('Overview'); return TF('Opening {}', T('Overview')); }, '◈ ' + T('Overview'), true]);
      body.push([() => { if (inside.on) { popOut(); return T('Overview'); } goInside(inside.layer || 0); return T('Inside layer') + ' ' + (inside.layer || 0); }, inside.on ? '⟵ ' + T('Step out') : '⟶ ' + T('Walk in'), true]);
      body.push([() => scaled(1.35), '＋ ' + T('Bigger'), true]);
      body.push([() => scaled(1 / 1.35), '－ ' + T('Smaller'), true]);
      body.push([() => { startPlacing(); setTimeout(() => { S.menuOpen = false; S.menuDirty = true; }, 350); return T('Point at a floor or table and press select'); }, '🎯 ' + T('Place here'), true]);
      body.push([() => { S.spin = !S.spin; return onOff('Auto-spin', S.spin); }, S.spin ? '⏸ ' + T('Stop spin') : '↻ ' + T('Auto-spin'), true]);
      body.push([() => { toggleLockModel(); return ar.lockModel ? T('Model locked in the room') : T('Model unlocked'); }, ar.lockModel ? '🔓 ' + T('Unlock model') : '🔒 ' + T('Lock model'), true]);
      body.push([() => { recenterXR(); return T('Recentered in front of you'); }, '⌖ ' + T('Recenter'), true]);
      body.push([() => { vcon.on = !vcon.on; store.set('modeldive.vcon', vcon.on ? '1' : '0'); if (vcon.on) vcon.pose = null; S.dirty = true; return onOff('Console', vcon.on); }, (vcon.on ? '◉ ' : '○ ') + onOff('Console', vcon.on), true]);
      body.push([() => { labelsSet(S.labelMode === 'off' ? 'all' : 'off'); return onOff('Labels', S.labelMode !== 'off'); }, '✦ ' + onOff('Labels', S.labelMode !== 'off'), true]);
      body.push([() => { store.set('modeldive.theme', S.lightTheme ? 'dark' : 'light'); applyTheme(); return T('Theme') + ': ' + T(S.lightTheme ? 'light' : 'dark'); }, S.lightTheme ? '◐ ' + T('Theme') + ': ' + T('dark') : '☀ ' + T('Theme') + ': ' + T('light'), true]);
      body.push([() => { if (S.session) S.session.end(); return T('Leaving VR / AR'); }, '✕ ' + T('Exit VR / AR'), !!S.session]);
    }
    if (tab === 'rooms') vrRooms(body);
    if (tab === 'tools') for (const [l, f, on] of commands().slice(0, 15)) body.push([f, T(l.replace(/: .*/, '')) + (l.includes(': ') ? ': ' + T(l.split(': ')[1]) : ''), on]);
    if (tab === 'actions') for (const a of (S.state.actions || []).filter((a) => !(a.params || []).some((p) => p.required && p.name !== 'prompt')).slice(0, 15)) body.push([() => call(a.name, a.name === (promptAction() || {}).name && S.lastPrompt ? { prompt: S.lastPrompt } : {}), a.label, true]);
    if (tab === 'models') {
      body.push([addLive, T('Add the open model'), !!S.state.model]);
      body.push([() => modelCall('run', S.lastPrompt ? { prompt: S.lastPrompt } : {}), T('Run all'), liveModels().length > 0]);
      for (const m of liveModels().slice(0, 4)) {
        body.push([() => modelCall('run', { id: m.id, ...(S.lastPrompt ? { prompt: S.lastPrompt } : {}) }), '▶ ' + modelLine(m).slice(0, 44), !/refused|failed/.test(m.status)]);
        body.push([() => modelCall('pause', { id: m.id, on: m.status !== 'paused' }), (m.status === 'paused' ? T('Resume') : T('Pause')) + ' · ' + m.name, /running|paused/.test(m.status)]);
        body.push([() => modelCall('unload', { id: m.id }), T('Unload') + ' · ' + m.name, true]);
      }
    }
    if (tab === 'saved') {
      for (const r of S.rooms.slice(0, 4)) body.push([() => loadRoom(r.name), '▣ ' + r.name, true]);
      body.push([() => saveRoom(S.room || (T('Room') + ' ' + new Date().toLocaleDateString())), T('Save room'), true]);
      for (const b of saved('modeldive.bookmarks').slice(0, 5)) body.push([() => openBookmark(b), '★ ' + b.name, true]);
      for (const l of saved('modeldive.layouts').slice(0, 5)) body.push([() => openLayout(l), '▦ ' + l.name, true]);
    }
    return { items, body, tab };
  }
  function menuTexture() {
    if (!S.menuDirty && menuTexture.done) return menuTex;
    S.menuDirty = false; menuTexture.done = true; S.lastMenuPaint = performance.now();
    const c = mctx, W = 1024, H = 768;
    const rr = (x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
    c.save();
    c.setTransform(mcanvas.width / W, 0, 0, mcanvas.height / H, 0, 0);
    c.clearRect(0, 0, W, H);
    c.fillStyle = S.lightTheme ? 'rgba(246,248,250,0.97)' : 'rgba(10,16,28,0.96)'; rr(0, 0, W, H, 32); c.fill();
    c.strokeStyle = S.lightTheme ? 'rgba(15,23,42,0.14)' : 'rgba(56,189,248,0.42)'; c.lineWidth = 3; rr(2, 2, W - 4, H - 4, 30); c.stroke();
    c.textBaseline = 'middle';
    menuButtons = [];
    const { items, body, tab } = menuItems();
    const tabGap = 8, tabW = Math.floor((W - 40 - (items.length - 1) * tabGap) / items.length);
    items.forEach(([id, l], i) => {
      const x = 20 + i * (tabW + tabGap), r = [x, 20, tabW, 64];
      const active = tab === id.slice(4);
      const hovered = S.menuHover === menuButtons.length;
      c.fillStyle = active ? '#38bdf8' : hovered ? 'rgba(56,189,248,0.28)' : (S.lightTheme ? '#e2e8f0' : 'rgba(255,255,255,0.08)');
      rr(...r, 16); c.fill();
      if (hovered && !active) { c.strokeStyle = '#38bdf8'; c.lineWidth = 3; rr(...r, 16); c.stroke(); }
      c.fillStyle = active ? '#06101c' : (S.lightTheme ? '#0f172a' : '#e6edf3');
      c.font = (active ? '700 ' : '600 ') + '22px system-ui, sans-serif';
      c.fillText(String(l).slice(0, 11), x + 12, 52, tabW - 24);
      menuButtons.push({ r, id });
    });
    if (tab === 'keys') {
      paintKeyboard(c, W, H);
    } else if (tab === 'inspect') {
      const n = S.nodes.get(S.selected);
      if (n) paintChart(c, n, 20, 110, W - 40, H - 170, true);
      else { c.fillStyle = '#8b949e'; c.font = '28px system-ui, sans-serif'; c.fillText(T('Point at a layer, head or token and press select'), 30, 300); }
    } else {
      body.slice(0, 15).forEach(([f, l, on], i) => {
        const col = i % 3, row = Math.floor(i / 3), r = [20 + col * 332, 108 + row * 116, 316, 98];
        const idx = menuButtons.length;
        const primary = tab === 'quick' && i === 0;
        const flashed = S.menuFlash && S.menuFlash.i === idx && (performance.now() - S.menuFlash.at < 450);
        const hovered = on !== false && S.menuHover === idx;
        c.fillStyle = on === false ? 'rgba(255,255,255,0.03)' : flashed ? '#34d399' : primary ? (hovered ? '#7dd3fc' : '#38bdf8') : hovered ? 'rgba(56,189,248,0.28)' : (S.lightTheme ? '#ffffff' : 'rgba(255,255,255,0.08)');
        rr(...r, 18); c.fill();
        if (flashed) { c.strokeStyle = '#a7f3d0'; c.lineWidth = 4; rr(...r, 18); c.stroke(); }
        else if (hovered) { c.strokeStyle = '#7dd3fc'; c.lineWidth = 3.5; rr(...r, 18); c.stroke(); }
        else if (on !== false && !primary) { c.strokeStyle = 'rgba(255,255,255,0.12)'; c.lineWidth = 1.5; rr(...r, 18); c.stroke(); }
        c.fillStyle = on === false ? '#6e7681' : (primary || flashed) ? '#06101c' : (S.lightTheme ? '#0f172a' : '#f0f6fc');
        c.font = (primary || hovered || flashed ? '700 ' : '600 ') + '26px system-ui, sans-serif';
        c.fillText(String(l).slice(0, 28), r[0] + 18, r[1] + 49, r[2] - 32);
        menuButtons.push({ r, f: on === false ? null : f, label: String(l) });
      });
      if (tab === 'actions' && S.results.length) { c.fillStyle = '#8b949e'; c.font = '22px system-ui, sans-serif'; c.fillText(S.results[0].name.replace(/^view\./, '') + ': ' + S.results[0].text.slice(0, 60), 24, H - 56); }
    }
    // Live animated progress / loading bar + status banner right inside the VR menu
    const isBusy = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected);
    const statusLive = S.menuStatus && (performance.now() - S.menuStatus.at < 3500);
    if (isBusy || statusLive) {
      const bx = 20, by = H - 78, bw = W - 40, bh = 44;
      c.fillStyle = isBusy ? 'rgba(56,189,248,0.16)' : 'rgba(52,211,153,0.18)';
      rr(bx, by, bw, bh, 12); c.fill();
      const msg = isBusy
        ? (S.state && S.state.busy ? '● ' + TF('Thinking: {} tokens, {} layers', hall.ang.size, hall.layers) : (statusLive ? '⟳ ' + S.menuStatus.text : '⟳ ' + T('Loading…')))
        : '✓ ' + S.menuStatus.text;
      c.fillStyle = isBusy ? '#7dd3fc' : '#6ee7b7';
      c.font = '700 20px system-ui, sans-serif';
      c.fillText(msg, bx + 16, by + (isBusy ? 16 : 22), bw - 32);
      if (isBusy) {
        // Animated glowing progress bar track + gliding cyan-indigo indicator
        const tx = bx + 16, ty = by + 31, tw = bw - 32, th = 7;
        c.fillStyle = 'rgba(255,255,255,0.10)'; rr(tx, ty, tw, th, 4); c.fill();
        const prog = (performance.now() % 1400) / 1400;
        const barW = Math.max(tw * 0.28, (S.state && S.state.busy && hall.ang.size > 0) ? Math.min(tw, tw * (0.2 + (hall.ang.size % 64) / 64 * 0.8)) : tw * 0.32);
        const barX = tx + (tw - barW) * (0.5 - 0.5 * Math.cos(prog * TAU));
        const grad = c.createLinearGradient(barX, ty, barX + barW, ty);
        grad.addColorStop(0, '#38bdf8'); grad.addColorStop(1, '#818cf8');
        c.fillStyle = grad; rr(barX, ty, barW, th, 4); c.fill();
      }
    }
    // Always-visible Quest controller cheat-sheet along the bottom of the VR menu
    c.fillStyle = S.lightTheme ? '#526074' : '#7dd3fc';
    c.font = '500 19px system-ui, sans-serif';
    c.fillText(T('Right stick: push, pull and spin · Left stick: fly · Grip: move, two hands to scale · Trigger or A: select · B or Y: menu'), 24, H - 20, W - 48);
    // Crisp glowing laser pointer dot right on the menu surface so aiming feels effortless
    if (S.menuCursor) {
      const [cx, cy] = S.menuCursor;
      c.beginPath(); c.arc(cx, cy, 14, 0, TAU); c.fillStyle = 'rgba(56,189,248,0.28)'; c.fill();
      c.beginPath(); c.arc(cx, cy, 6, 0, TAU); c.fillStyle = '#ffffff'; c.fill();
      c.strokeStyle = '#38bdf8'; c.lineWidth = 2.5; c.stroke();
    }
    c.restore();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, menuTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, mcanvas);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return menuTex;
  }
  // Round four: an in-VR keyboard (point and select each key) with preset prompts; Run sends
  // the typed prompt through the view's run action.
  const KEY_ROWS = ['1234567890', 'qwertyuiop', "asdfghjkl'", 'zxcvbnm,.?'];
  function typeKey(k) {
    if (k === 'space') S.typed += ' ';
    else if (k === 'back') S.typed = S.typed.slice(0, -1);
    else if (k === 'shift') S.shift = !S.shift;
    else if (k === 'clear') S.typed = '';
    else if (k === 'run') { if (S.typed.trim()) runPrompt(S.typed.trim()); }
    else { S.typed += S.shift ? k.toUpperCase() : k; S.shift = false; }
    S.menuDirty = true;
  }
  function paintKeyboard(c, W, H) {
    const rr = (x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
    c.fillStyle = S.lightTheme ? '#ffffff' : 'rgba(6,12,22,0.92)'; rr(20, 102, W - 40, 56, 14); c.fill();
    c.strokeStyle = 'rgba(56,189,248,0.45)'; c.lineWidth = 2; rr(20, 102, W - 40, 56, 14); c.stroke();
    c.fillStyle = S.lightTheme ? '#1f2328' : '#f0f6fc'; c.font = '600 28px system-ui, sans-serif';
    c.fillText((S.typed || '').slice(-48) + '▏', 36, 130, W - 72);
    const kw = 88, kh = 54;
    const drawKey = (r, label, accent, fn) => {
      const idx = menuButtons.length;
      const flashed = S.menuFlash && S.menuFlash.i === idx && (performance.now() - S.menuFlash.at < 350);
      const hovered = S.menuHover === idx;
      c.fillStyle = flashed ? '#34d399' : accent ? (hovered ? '#7dd3fc' : '#38bdf8') : hovered ? 'rgba(56,189,248,0.32)' : 'rgba(255,255,255,0.09)';
      rr(...r, 12); c.fill();
      if (hovered || flashed) { c.strokeStyle = flashed ? '#a7f3d0' : '#7dd3fc'; c.lineWidth = 3; rr(...r, 12); c.stroke(); }
      c.fillStyle = (accent || flashed) ? '#06101c' : '#f0f6fc';
      c.font = (accent || hovered ? '700 ' : '600 ') + (label.length > 4 ? '21px' : '27px') + ' system-ui, sans-serif';
      c.fillText(label, r[0] + (label.length === 1 ? 34 : 14), r[1] + r[3] / 2, r[2] - 20);
      menuButtons.push({ r, f: fn, label });
    };
    KEY_ROWS.forEach((row, ri) => {
      [...row].forEach((ch, i) => {
        const r = [20 + ri * 24 + i * (kw + 4), 168 + ri * (kh + 6), kw, kh];
        drawKey(r, S.shift ? ch.toUpperCase() : ch, false, () => typeKey(ch));
      });
    });
    const y = 168 + 4 * (kh + 6);
    [['shift', '⇧', 112], ['space', T('space'), 356], ['back', '⌫', 112], ['clear', T('Clear'), 150], ['run', '▶ ' + T('Run'), 218]].forEach(([k, l, w], i, all) => {
      const x = 20 + all.slice(0, i).reduce((a, b) => a + b[2] + 6, 0), r = [x, y, w, kh];
      drawKey(r, l, k === 'run', () => typeKey(k));
    });
    PRESETS.slice(0, 4).forEach((p, i) => {
      const r = [20 + (i % 2) * 496, y + kh + 10 + Math.floor(i / 2) * 52, 488, 44];
      drawKey(r, '▶ ' + p.slice(0, 34), false, () => { S.typed = p; runPrompt(p); return T('Starting the live run…'); });
    });
  }
  function menuQuad() { return menuPose || { c: [0, 1.05, -1.12], u: [0.46, 0, 0], v: [0, 0.30, -0.17] }; }
  function placeMenu(frame) {
    // Pro VR cockpit dashboard: sits comfortably lower down and tilted 30° up toward your eyes
    // so the 3-D model stays completely unobstructed straight ahead while you point & click.
    if (!menuPose || !S.menuFixed) {
      const head = frame.getViewerPose(S.refSpace); if (!head) return;
      const hm = head.transform.matrix;
      const fw = [-hm[8], 0, -hm[10]], fl = len(fw) || 1;
      const fx = fw[0] / fl, fz = fw[2] / fl;
      const rx = -fz, rz = fx;
      const tilt = 0.52; // ~30° ergonomic upward tilt facing the viewer
      const st = Math.sin(tilt), ct = Math.cos(tilt);
      const c = [hm[12] + fx * 1.12, Math.max(0.76, hm[13] - 0.36), hm[14] + fz * 1.12];
      menuPose = {
        c,
        u: [rx * 0.46, 0, rz * 0.46],
        v: [fx * st * 0.345, ct * 0.345, fz * st * 0.345],
      };
      S.menuFixed = true;
    }
  }
  function pickMenu(o, d) {
    if (!S.menuOpen || !menuPose) return null;
    const q = menuPose;
    const nrm = [q.u[1] * q.v[2] - q.u[2] * q.v[1], q.u[2] * q.v[0] - q.u[0] * q.v[2], q.u[0] * q.v[1] - q.u[1] * q.v[0]];
    const den = dot(nrm, d); if (Math.abs(den) < 1e-9) return null;
    const t = dot(nrm, sub(q.c, o)) / den; if (t < 0) return null;
    const p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const rel = sub(p, q.c);
    const a = dot(rel, q.u) / dot(q.u, q.u), b = dot(rel, q.v) / dot(q.v, q.v);
    if (Math.abs(a) > 1 || Math.abs(b) > 1) return null;
    const px = (a + 1) / 2 * 1024, py = (1 - b) / 2 * 768;
    const i = menuButtons.findIndex((m) => px >= m.r[0] && px <= m.r[0] + m.r[2] && py >= m.r[1] && py <= m.r[1] + m.r[3]);
    return { menu: i, t, p, px, py };
  }
  function menuPress(i, src) {
    const now = performance.now();
    if (now - (S.lastMenuPressAt || 0) < 180) return;
    const m = menuButtons[i];
    if (!m) return;
    S.lastMenuPressAt = now;
    S.menuFlash = { i, at: now };
    if (src) haptic(src, 0.55);
    try {
      if (m.id) {
        S.vtab = m.id.slice(4);
        const tab = menuItems().items.find((x) => x[0] === m.id);
        S.menuStatus = { text: tab ? tab[1] : S.vtab, at: now };
      } else if (m.f) {
        const msg = m.f();
        S.menuStatus = { text: typeof msg === 'string' ? msg : (m.label || T('Done')), at: now };
      }
    } catch (err) {
      S.menuStatus = { text: T('Error') + ': ' + (err && err.message ? err.message : err), at: now };
    }
    S.menuDirty = true;
    setTimeout(() => { S.menuDirty = true; }, 480);
  }
  function toggleMenu() { S.menuOpen = !S.menuOpen; S.menuFixed = false; S.menuDirty = true; }

  // ------------------------------------------------------------------------------------------
  // Connection

  function send(m) {
    if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(m));
  }

  function deviceName() {
    const ua = navigator.userAgent;
    const known = [[/Quest 3S/i, 'Meta Quest 3S'], [/Quest 3/i, 'Meta Quest 3'], [/Quest Pro/i, 'Meta Quest Pro'], [/Quest 2/i, 'Meta Quest 2'], [/OculusBrowser|Quest/i, 'Meta Quest'], [/Pico/i, 'Pico'], [/Vive|Wave/i, 'HTC VIVE'], [/Magic ?Leap/i, 'Magic Leap'], [/visionOS|Apple Vision/i, 'Apple Vision Pro'], [/Android XR|Moohan/i, 'Android XR'], [/iPhone/i, 'iPhone'], [/iPad/i, 'iPad'], [/Android/i, 'Android'], [/Mac OS X/i, 'Mac browser'], [/Windows/i, 'Windows browser'], [/Linux/i, 'Linux browser']];
    for (const [re, name] of known) if (re.test(ua)) return name;
    return 'Browser';
  }

  function showPairing(show) {
    $('pairing').hidden = !show;
    document.body.classList.toggle('pairing-mode', !!show);
    if (show) setTimeout(() => { try { $('code').focus(); } catch (_) {} }, 50);
  }

  let pairBusy = false;
  async function pair(body) {
    if (pairBusy) return;
    const e = $('pair-error');
    e.hidden = true;
    if (body && body.code !== undefined) {
      const clean = String(body.code).replace(/\D/g, '').slice(0, 6);
      $('code').value = clean;
      if (clean.length !== 6) {
        e.textContent = T('Enter all digits of the code shown in ModelDive (Headset view).');
        e.hidden = false;
        showPairing(true);
        return;
      }
      body = { ...body, code: clean };
    }
    pairBusy = true;
    $('pair').disabled = true;
    try {
      const r = await fetch('/pair', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, name: deviceName() }) });
      const j = await r.json();
      if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
      authToken = j.token;
      tokenStore.set(j.token);
      showPairing(false);
      toast(T('Paired') + ': ' + j.device);
      connect();
    } catch (err) {
      e.textContent = T('Pairing failed') + ': ' + err.message;
      e.hidden = false;
      showPairing(true);
      $('code').value = '';
    } finally {
      setTimeout(() => { pairBusy = false; $('pair').disabled = false; }, 1200);
    }
  }

  function connect() {
    if (!authToken) { showPairing(true); setStatus(T('Not paired'), 'bad'); return; }
    setStatus(T('Connecting…'));
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    S.ws = ws;
    ws.onopen = () => send({ t: 'hello', token: authToken, have: S.seq, agent: navigator.userAgent, mode: S.mode, caps: S.caps });
    ws.onmessage = (ev) => { let m; try { m = JSON.parse(ev.data); } catch (_) { return; } handle(m); };
    ws.onclose = () => {
      S.connected = false;
      showLink();
      if (!authToken) return;
      setStatus(T('Reconnecting…'), 'bad');
      setTimeout(connect, S.retry);
      S.retry = Math.min(S.retry * 2, 10000);
    };
  }

  function applyNodes(list, map) { for (const j of list || []) map.set(j.id, j); }

  function handle(m) {
    if (m.seq != null && m.t !== 'full' && m.seq !== S.seq + 1 && S.seq) {
      // A gap: ask for everything again (ordered stream).
      send({ t: 'resync' });
      return;
    }
    switch (m.t) {
      case 'welcome':
        // Reconnect: the room this headset was in comes back by itself.
        setTimeout(() => { if (S.room) loadRoom(S.room); else send({ t: 'rooms' }); }, 300);
        S.connected = true; S.retry = 1000; S.me = m.peer; S.link = linkLabel(m.link);
        setStatus(T('Connected') + ' · ' + m.server, 'ok');
        showLink();
        break;
      case 'full':
        S.nodes.clear(); S.edges.clear();
        loadScene(m.scene); S.state = m.state || {}; S.peers = m.peers || [];
        stateChanged();
        break;
      case 'scene':
        S.nodes.clear(); S.edges.clear(); loadScene(m.scene);
        break;
      case 'delta': {
        const d = m.d || {};
        for (const id of d.del || []) S.nodes.delete(id);
        applyNodes(d.upd, S.nodes); applyNodes(d.add, S.nodes);
        for (const id of d.edel || []) S.edges.delete(id);
        applyNodes(d.eset, S.edges);
        if (d.source !== undefined) { S.source = d.source; S.title = d.title; S.timeline = d.timeline || null; S.family = d.family || ''; S.style = d.style || ''; legendUi(); }
        if (S.selected && S.nodes.get(S.selected) && !$('info').hidden) describe(S.nodes.get(S.selected));
        S.dirty = true;
        break;
      }
      case 'state': {
        const prevView = S.state && S.state.view;
        const prevBusy = !!(S.state && S.state.busy);
        const mk = JSON.stringify((m.state && m.state.models) || []);
        S.state = m.state || {};
        stateChanged();
        if (S.state.view && S.state.view !== prevView) {
          S.menuStatus = { text: TF('Opened {}', roomLabel(S.state.view)), at: performance.now() };
          S.menuDirty = true;
          if (S.session) loadPlacement();
        } else if (!!S.state.busy !== prevBusy) {
          S.menuDirty = true;
        }
        // Live models changed (status, tok/s, text): refresh the Models tab and the VR menu.
        if (mk !== S.modelsKey) { S.modelsKey = mk; S.menuDirty = true; if ((S.tab || 'tools') === 'models' && !(document.activeElement && /INPUT|TEXTAREA/.test(document.activeElement.tagName))) panelsUi(); }
        break;
      }
      case 'peers':
        S.peers = m.peers || [];
        break;
      case 'ping':
        send({ t: 'pong', ts: m.ts });
        break;
      case 'rtt':
        S.rtt = m.ms; showLink();
        break;
      case 'ticket': {
        if (typeof m.url !== 'string' || !m.url.startsWith('/scene.usdz')) break;
        const a = $('quicklook');
        a.href = m.url;
        a.click();
        break;
      }
      case 'result':
        if (askDone(m)) break;
        S.pendingCalls = Math.max(0, S.pendingCalls - 1);
        if (!m.ok && m.error) {
          const em = (m.error.error && m.error.error.message) || m.error.message || m.error.code || 'blocked';
          toast(T('The app said no') + ': ' + em);
          S.menuStatus = { text: T('Error') + ': ' + em, at: performance.now() };
          S.menuDirty = true;
        } else if (m.ok && m.result && S.session) {
          const sm = summary(m.result);
          if (sm) { S.menuStatus = { text: sm.slice(0, 64), at: performance.now() }; S.menuDirty = true; }
        }
        if (m.name && !/^workspace\.set$|^views\.open$/.test(m.name)) {
          S.results.unshift({ name: m.name, ok: m.ok, text: m.ok ? summary(m.result) : (m.error && ((m.error.error && m.error.error.message) || m.error.message || m.error.code)) || '' });
          S.results = S.results.slice(0, 20);
          panelsUi(); S.menuDirty = true;
        }
        break;
      case 'rooms':
        S.rooms = m.rooms || [];
        if (m.room && (m.op === 'room_load' || m.op === 'room_undo')) { applyRoom(m.room); roomKey = JSON.stringify(roomJson()); }
        if (!m.ok && m.error) toast(T('The app said no') + ': ' + m.error);
        panelsUi(); S.menuDirty = true;
        break;
      case 'bye':
        if (m.reason === 'unpaired') { authToken = null; tokenStore.del(); $('pairing').hidden = false; setStatus(T('Not paired'), 'bad'); }
        if (m.message) toast(m.message);
        break;
    }
    if (m.seq != null) S.seq = m.seq;
  }

  function loadScene(sc) {
    sc = sc || {};
    applyNodes(sc.nodes, S.nodes); applyNodes(sc.edges, S.edges);
    S.source = sc.source || ''; S.title = sc.title || ''; S.timeline = sc.timeline || null; S.family = sc.family || ''; S.style = sc.style || '';
    S.dirty = true; legendUi();
    hallLayout();
    const rk = S.source + '|' + S.family + '|' + S.style;
    if (S.mode === '2d' && !hall.on && rk !== room.fitKey) { room.fitKey = rk; inside.on = false; fit(); if (world.arrive) { room.kind = roomKind(); roomWalk(null); } }
    // In a headset: through a portal you arrive standing in the next room.
    if (S.session && rk !== world.key && world.arrive && !hall.on) { room.kind = roomKind(); if (room.kind) roomWalk(null); }
    if (rk !== world.key) { world.key = rk; world.arrive = false; S.selected = null; S.hover = null; $('info').hidden = true; }
  }

  function stateChanged() {
    const st = S.state;
    if (st.labels && st.labels !== S.labelMode) labelsSet(st.labels, true);
    // The app's selection is the selection: light the node that stands for it.
    // The part the user chose here stays chosen while it still agrees with the app's selection;
    // otherwise the most specific part that does (a head before a stream joint before a layer).
    let found = null, best = -1;
    const agrees = (t) => (t.layer == null || t.layer === st.layer) && (t.head == null || t.head === st.head) && (t.token == null || t.token === st.token) && (t.unit == null || t.unit === st.unit);
    const mine = S.nodes.get(S.selected);
    if (mine && mine.t && Object.keys(mine.t).length && agrees(mine.t)) found = mine;
    else for (const n of S.nodes.values()) {
      const t = n.t;
      if (!t || !agrees(t)) continue;
      const score = (t.head != null ? 4 : 0) + (t.unit != null ? 4 : 0) + (t.token != null ? 2 : 0) + (t.layer != null ? 1 : 0);
      if (score >= best) { best = score; found = n; }
    }
    if (found && found.id !== S.selected) { S.selected = found.id; if (!$('info').hidden) describe(found); labels.key = ''; S.labelsDirty = true; }
    const sel = $('views');
    const list = st.views || [];
    if (list.length) {
      const key = list.join('|');
      if (sel.dataset.key !== key) {
        sel.dataset.key = key;
        sel.innerHTML = '';
        list.forEach((v, i) => { const o = document.createElement('option'); o.value = v; o.textContent = (st.view_labels && st.view_labels[i]) || T(v); sel.appendChild(o); });
      }
      sel.value = st.view || '';
      sel.hidden = false;
      // The world map: the rooms of the one 3-D world — every view that builds its own scene
      // from real data (the core chain is the Live room; the others are its wings).
      const world = $('world');
      if (world && world.dataset.key !== key) {
        world.dataset.key = key; world.innerHTML = '';
        const head = document.createElement('option'); head.value = ''; head.textContent = '◎ ' + T('Room'); world.appendChild(head);
        for (const v of ROOMS) { const i = list.indexOf(v); if (i < 0) continue; const o = document.createElement('option'); o.value = v; o.textContent = (st.view_labels && st.view_labels[i]) || T(v); world.appendChild(o); }
        world.hidden = true;   // the World map button and the portals replaced this list
        world.onchange = () => { if (world.value) send({ t: 'open', id: 'room' + Date.now(), view: world.value }); };
      }
      if (world) world.value = ROOMS.includes(st.view) ? st.view : '';
    }
    document.title = (S.title || 'ModelDive') + ' · ModelDive';
    applyTheme();
    if (S.detail === 'chosen') S.dirty = true;
    panelsUi(); S.menuDirty = true;
  }

  function linkLabel(k) {
    return { wifi: 'Wi-Fi', ethernet: 'Ethernet', thunderbolt: 'Thunderbolt Bridge', cable: 'Direct cable', usb: 'USB cable', loopback: 'This computer' }[k] || 'Network';
  }

  // ------------------------------------------------------------------------------------------
  // 2-D view (any browser): orbit, zoom, fly with WASD, click to choose.

  function fit() {
    if (!hall.on && roomKind() && roomKind() !== 'room') { room.kind = roomKind(); roomFit(); return; }
    if (hall.on) { orbit.target = [0, hall.top * 0.3, 0]; orbit.dist = Math.max(hall.top * 1.7, hall.R * 4.8) * Math.max(1, 1.25 * canvas.clientHeight / Math.max(1, canvas.clientWidth)); return; }
    let r = 0;
    for (const n of S.nodes.values()) r = Math.max(r, len(n.p) + (n.b ? len(n.b) : n.s));
    orbit.dist = Math.max(0.6, r * 2.4);
    // A point cloud floats at head height: aim at its centre and frame its own extent.
    if (S.style === 'points') {
      const pts = [...S.nodes.values()].filter((n) => n.k === 'point');
      if (pts.length) {
        const c = [0, 1, 2].map((i) => pts.reduce((s, n) => s + n.p[i], 0) / pts.length);
        let e = 0.1; for (const n of pts) e = Math.max(e, len(sub(n.p, c)));
        orbit.target = c; orbit.dist = Math.max(0.6, e * 2.6);
      }
    }
  }

  function camera2d() {
    const ce = Math.cos(orbit.pitch), eye = [orbit.target[0] + orbit.dist * ce * Math.sin(orbit.yaw), orbit.target[1] + orbit.dist * Math.sin(orbit.pitch), orbit.target[2] + orbit.dist * ce * Math.cos(orbit.yaw)];
    const f = sub(orbit.target, eye), fl = len(f);
    const fw = [f[0] / fl, f[1] / fl, f[2] / fl];
    let rt = [-fw[2], 0, fw[0]];
    const rl = len(rt) || 1; rt = [rt[0] / rl, 0, rt[2] / rl];
    const up = [rt[1] * fw[2] - rt[2] * fw[1], rt[2] * fw[0] - rt[0] * fw[2], rt[0] * fw[1] - rt[1] * fw[0]];
    const view = [rt[0], up[0], -fw[0], 0, rt[1], up[1], -fw[1], 0, rt[2], up[2], -fw[2], 0, -dot(rt, eye), -dot(up, eye), dot(fw, eye), 1];
    return { eye, view, fw, rt, up };
  }

  let drag = null;
  const pointers = new Map();
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: 0, box: e.shiftKey && e.altKey };
    cam.vy = 0; cam.vp = 0;
    if (e.ctrlKey || e.metaKey) { const h = pick2d(e.clientX, e.clientY); if (h && h.node) { const t0 = performance.now(); drag.part = grabPart(h.node, null); drag.part.depth = len(sub(h.node.p, camera2d().eye)); S.grabLatency = performance.now() - t0; } }
  });
  // Radial menu in 2-D: right-click, or a long press (touch) that does not move.
  canvas.addEventListener('contextmenu', (e) => { e.preventDefault(); radial2d(e.clientX, e.clientY); });
  canvas.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'touch') return; const t = setTimeout(() => { if (drag && drag.moved < 8) { drag = null; radial2d(e.clientX, e.clientY); } }, 550); canvas.addEventListener('pointerup', () => clearTimeout(t), { once: true }); });
  canvas.addEventListener('pointermove', (e) => {
    if (S.session) return;
    const prev = pointers.get(e.pointerId);
    if (prev && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const before = Math.hypot(a[0] - b[0], a[1] - b[1]);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      const [c, d] = [...pointers.values()];
      const after = Math.hypot(c[0] - d[0], c[1] - d[1]);
      if (before > 0 && after > 0) orbit.dist = Math.min(50, Math.max(0.05, orbit.dist * before / after));
      return;
    }
    if (prev) pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (drag && prev) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.moved += Math.abs(dx) + Math.abs(dy);
      if (drag.box) { boxRect(drag.x0, drag.y0, e.clientX, e.clientY); drag.x = e.clientX; drag.y = e.clientY; return; }
      if (drag.part) {
        // Move the part in the view plane at its depth.
        const c = camera2d(), r = canvas.getBoundingClientRect(), k = drag.part.depth * Math.tan(0.5) * 2 / r.height;
        const dxp = (e.clientX - drag.x0) * k, dyp = -(e.clientY - drag.y0) * k;
        holdPart(drag.part, [c.rt[0] * dxp + c.up[0] * dyp, c.rt[1] * dxp + c.up[1] * dyp, c.rt[2] * dxp + c.up[2] * dyp]);
        return;
      }
      orbit.yaw -= dx * 0.008; orbit.pitch = Math.min(1.45, Math.max(-1.45, orbit.pitch + dy * 0.008));
      cam.vy = -dx * 0.008; cam.vp = dy * 0.008; // inertia
      drag.x = e.clientX; drag.y = e.clientY;
    } else {
      const h = pick2d(e.clientX, e.clientY) || pickPoint2d(e.clientX, e.clientY);
      if (h && h.point) { showPoint(h.point); return; }
      if (!h) { const c = cloudPick2d(e.clientX, e.clientY); if (c && (!S.cloudSel || S.cloudSel.id !== c.id)) { S.cloudSel = c; describe(c); labels.key = ''; S.labelsDirty = true; } }
      const id = h && h.node ? h.node.id : null;
      if (id !== S.hover) { S.hover = id; labels.key = ''; if (h && h.node) describe(h.node); S.labelsDirty = true; }
    }
  });
  canvas.addEventListener('pointerup', (e) => {
    pointers.delete(e.pointerId);
    if (drag && drag.part) { releasePart(drag.part); drag = null; return; }
    if (drag && drag.box) { boxSelect(drag.x0, drag.y0, e.clientX, e.clientY); boxRect(); }
    else if (drag && drag.moved < 6 && !pick2d(e.clientX, e.clientY) && pickPoint2d(e.clientX, e.clientY)) { const h = pickPoint2d(e.clientX, e.clientY); const m = S.nodes.get(h.point[3]); showPoint(h.point); if (m && m.t) send({ t: 'select', id: 'pt' + Date.now(), layer: m.t.layer, unit: h.point[4] }); }
    else if (drag && drag.moved < 6 && !pick2d(e.clientX, e.clientY) && cloudPick2d(e.clientX, e.clientY)) { const c = cloudPick2d(e.clientX, e.clientY); S.cloudSel = c; describe(c); flyTo(c.p, Math.min(orbit.dist, 0.5)); labels.key = ''; S.labelsDirty = true; S.feedbackFrom = e.timeStamp; }
    else if (drag && drag.moved < 6) { const t0 = performance.now(); choose(pick2d(e.clientX, e.clientY), false, e.shiftKey); S.latency = performance.now() - t0; S.feedbackFrom = e.timeStamp; }
    drag = null;
  });
  // Smooth zoom: the wheel moves a target distance; the camera eases to it (whole model → one neuron).
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); if (drag && drag.part) { for (const id of drag.part.ids) S.scale[id] = Math.max(0.2, Math.min(8, (S.scale[id] || 1) * Math.exp(-e.deltaY * 0.002))); offs.dirty = true; return; } cam.dist = Math.min(50, Math.max(0.01, (cam.dist || orbit.dist) * Math.exp(e.deltaY * 0.0015))); }, { passive: false });
  const cam = { vy: 0, vp: 0, dist: 0, fly: null };
  function flyTo(p, dist) { cam.fly = { from: [...orbit.target], to: [...p], t: 0 }; cam.dist = dist; }
  function easeCamera(dt) {
    if (!drag) { orbit.yaw += cam.vy; orbit.pitch = Math.min(1.45, Math.max(-1.45, orbit.pitch + cam.vp)); cam.vy *= 0.9; cam.vp *= 0.9; }
    if (cam.dist) { orbit.dist += (cam.dist - orbit.dist) * Math.min(1, dt * 10); if (Math.abs(cam.dist - orbit.dist) < 1e-4) cam.dist = 0; }
    if (cam.fly) { cam.fly.t = Math.min(1, cam.fly.t + dt * 2.5); const k = cam.fly.t * cam.fly.t * (3 - 2 * cam.fly.t); for (let i = 0; i < 3; i++) orbit.target[i] = cam.fly.from[i] + (cam.fly.to[i] - cam.fly.from[i]) * k; if (cam.fly.t >= 1) cam.fly = null; }
  }
  // ------------------------------------------------------------------------------------------
  // Physical parts: grab a part (and everything that belongs to it: a layer brings its heads,
  // fields, KV strip), pull it out, turn it, stretch it with two hands, let go — it springs home
  // with a damped wobble. Pulled far enough and released, it is torn off: the part is silenced
  // in the model (intervention, re-run) and floats where you left it; put it back near home to
  // restore it. Haptic pulses on grab, snap and tear. 2-D: Ctrl+drag a part.

  const phys = new Map(); // group id → {ids, x:[3], v:[3], held, home, torn, part}
  const TEAR = 0.35;      // metres in model space
  function groupOf(n) {
    const t = n.t || {};
    if (n.k === 'layer' && t.layer != null) return [...S.nodes.values()].filter((m) => m.t && m.t.layer === t.layer && m.t.token == null).map((m) => m.id);
    return [n.id];
  }
  function haptic(src, k) { try { const h = src && src.gamepad && src.gamepad.hapticActuators; if (h && h[0]) h[0].pulse(k, 30 + 40 * k); } catch (_) {} }
  function grabPart(n, src) {
    const key = 'g:' + n.id;
    const g = phys.get(key) || { ids: groupOf(n), x: [0, 0, 0], v: [0, 0, 0], node: n };
    g.held = true; g.src = src; g.start = null; phys.set(key, g);
    haptic(src, 0.6);
    return g;
  }
  function holdPart(g, handModel) {
    if (!g.start) g.start = { hand: handModel, x: [...g.x] };
    const nx = [0, 1, 2].map((k) => g.start.x[k] + handModel[k] - g.start.hand[k]);
    g.v = nx.map((x, k) => (x - g.x[k]) * 60); g.x = nx;
    offs.dirty = true;
  }
  function releasePart(g) {
    g.held = false;
    if (embRelease(g)) return;
    const d = len(g.x);
    const n = g.node, t = n.t || {};
    if (!g.torn && d > TEAR && (n.k === 'head' || n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))) {
      g.torn = true; haptic(g.src, 1);
      if (n.k === 'head') intervene({ layer: t.layer, head: t.head, part: 'head' });
      else if (n.k === 'layer') intervene({ layer: t.layer, part: 'attention' });
      else intervene({ layer: t.layer, part: 'mlp' });
      toast(T('Torn off: silenced') + ' · ' + (n.l || n.id));
    } else if (g.torn && d < TEAR * 0.5) {
      // Put back: restore (clear, then re-apply the parts still torn off).
      g.torn = false; haptic(g.src, 0.4);
      intervene({ clear: true });
      for (const o of phys.values()) if (o.torn) { const m = o.node, u = m.t || {}; intervene(m.k === 'head' ? { layer: u.layer, head: u.head, part: 'head' } : { layer: u.layer, part: m.k === 'layer' ? 'attention' : 'mlp' }); }
      toast(T('Put back: restored'));
    }
  }
  // Springs: free parts go home (critically damped, a little wobble); torn parts drift to rest.
  function physStep(dt) {
    if (!phys.size) return;
    for (const [k, g] of phys) {
      if (g.held) continue;
      if (g.torn) { g.v = g.v.map((v) => v * Math.pow(0.02, dt)); g.x = g.x.map((x, i) => x + g.v[i] * dt); continue; }
      const ks = 90, c = 9;
      for (let i = 0; i < 3; i++) { const a = -ks * g.x[i] - c * g.v[i]; g.v[i] += a * dt; g.x[i] += g.v[i] * dt; }
      if (len(g.x) < 1e-4 && len(g.v) < 1e-3) { phys.delete(k); haptic(g.src, 0.2); }
    }
    offs.dirty = true;
  }
  function offsetOf(id) {
    for (const g of phys.values()) if (g.ids.includes(id)) return g.x;
    return null;
  }

  // ------------------------------------------------------------------------------------------
  // Augmented reality: place the model on a real surface (hit test + reticle), size presets,
  // lock it in the room (anchor, persistent where the browser allows, else saved placement),
  // lock yourself (no locomotion), passthrough dimming, light estimation, floor shadow.

  const ar = { placing: false, surfaces: null, pointer: null, reticle: null, anchor: null, lockModel: false, lockMe: false, dim: 0, floorY: 0, probe: null, features: [] };
  function placeKey() { return (S.state.model || 'none') + '::' + (S.state.view || S.source || 'default'); }
  function savePlacement() {
    const entry = { pos: [...place.pos], yaw: place.yaw, scale: place.scale, lock: ar.lockModel };
    try {
      const map = JSON.parse(store.get('modeldive.places') || '{}') || {};
      map[placeKey()] = entry;
      store.set('modeldive.places', JSON.stringify(map));
    } catch (_) {}
    store.set('modeldive.place', JSON.stringify(entry));
  }
  function loadPlacement() {
    const ok = (j) => j && Array.isArray(j.pos) && j.pos.length === 3 && j.pos.every(Number.isFinite) && Number.isFinite(j.yaw) && Number.isFinite(j.scale) && j.scale >= 0.05 && j.scale <= 40;
    try {
      const map = JSON.parse(store.get('modeldive.places') || '{}') || {};
      const specific = map[placeKey()];
      if (ok(specific)) {
        place.pos = [...specific.pos]; place.yaw = specific.yaw; place.scale = specific.scale; ar.lockModel = !!specific.lock; return true;
      }
      const j = JSON.parse(store.get('modeldive.place') || 'null');
      if (ok(j)) {
        place.pos = [...j.pos]; place.yaw = j.yaw; place.scale = j.scale; ar.lockModel = !!j.lock; return true;
      }
    } catch (_) {}
    return false;
  }
  function preset(kind) {
    if (ar.lockModel) { toast(T('The model is locked')); return; }
    inside.on = false;
    const r = Math.max(0.3, radius());
    if (kind === 'desk') place.scale = 0.35 / r;
    else if (kind === 'room') place.scale = 2.2 / r;
    else { goInside(0); return; }
    savePlacement(); S.menuDirty = true;
  }
  async function toggleLockModel(frame) {
    ar.lockModel = !ar.lockModel;
    if (ar.lockModel && S.session && ar.lastHit && ar.lastHit.createAnchor) {
      try {
        ar.anchor = await ar.lastHit.createAnchor();
        if (ar.anchor.requestPersistentHandle) { const h = await ar.anchor.requestPersistentHandle(); store.set('modeldive.anchor', h); }
      } catch (_) { ar.anchor = null; }
    }
    if (!ar.lockModel) { if (ar.anchor && ar.anchor.delete) ar.anchor.delete(); ar.anchor = null; }
    savePlacement(); S.menuDirty = true;
    toast(ar.lockModel ? T('Model locked in the room') : T('Model unlocked'));
  }
  // Saved rooms: the whole arrangement (placement, locks, dimming, shelf positions, anchor handle,
  // bookmarks, layouts, model, view) as a named room file in the app; autosaved 2 s after a
  // change; the last room loads by itself when this headset reconnects.
  S.rooms = []; S.room = store.get('modeldive.room') || '';
  function roomJson() {
    alignTrack();
    return { place: { pos: place.pos, yaw: place.yaw, scale: place.scale }, lock_model: ar.lockModel, lock_me: ar.lockMe, dim: ar.dim, anchor: store.get('modeldive.anchor') || null, inside: inside.on ? inside.layer : null,
      shelf: S.shelf.map((it) => ({ key: it.key, title: it.title, off: it.off, scale: it.scale, on: it.on })), model: S.state.model || null, view: S.state.view || null,
      bookmarks: saved('modeldive.bookmarks'), layouts: saved('modeldive.layouts').slice(0, 5), mode: S.mode,
      // Round six: the file to pre-warm, every live model session (where it stands, whether it
      // was running and with which prompt), links between parts of different models, and the two
      // reference points (touched or read off the room marker) the placement is relative to.
      model_path: S.state.model_path || null,
      sessions: liveModels().map((m) => ({ path: m.path, name: m.name, place: m.place, scale: m.scale, status: m.status, prompt: m.prompt })),
      links: S.links.slice(0, 64), align: ar.align.saved || null };
  }
  function applyRoom(r) {
    if (!r) return;
    if (r.place) { place.pos = r.place.pos; place.yaw = r.place.yaw; place.scale = r.place.scale; }
    ar.lockModel = !!r.lock_model; ar.lockMe = !!r.lock_me; ar.dim = r.dim || 0;
    if (r.anchor) store.set('modeldive.anchor', r.anchor);
    if (r.bookmarks) store.set('modeldive.bookmarks', JSON.stringify(r.bookmarks));
    S.links = Array.isArray(r.links) ? r.links.filter((l) => l && l.a && l.b) : []; saveLinks();
    ar.align.saved = r.align || null;
    // No persistent anchor came back: ask to re-align (marker or two touched points).
    if (ar.align.saved && S.mode === 'immersive-ar' && !ar.anchor) setTimeout(() => { if (!ar.anchor) startAlign(ar.camera ? 'marker' : 'touch'); }, 1500);
    if (r.view && r.view !== S.state.view) send({ t: 'open', id: 'room' + Date.now(), view: r.view });
    savePlacement(); S.menuDirty = true; panelsUi();
    toast(T('Room') + ': ' + r.name);
  }
  function saveRoom(name) {
    name = name || S.room; if (!name) return;
    S.room = name; store.set('modeldive.room', name);
    send({ t: 'room_save', name, room: roomJson() });
  }
  function loadRoom(name) { S.room = name; store.set('modeldive.room', name); send({ t: 'room_load', name }); }
  let roomTimer = null, roomKey = '';
  function autosaveRoom() {
    if (!S.room) return;
    const k = JSON.stringify(roomJson()); if (k === roomKey) return;
    clearTimeout(roomTimer); roomTimer = setTimeout(() => { roomKey = JSON.stringify(roomJson()); saveRoom(); }, 2000);
  }

  // ------------------------------------------------------------------------------------------
  // Room recognition without persistent anchors (round six). A room keeps two reference points on
  // a floor or table (touched with the reticle / a controller / a fingertip, or the two top finder
  // squares of the room's printed or displayed marker seen through the camera where WebXR raw
  // camera access exists) and the placement relative to them. Next time, the same two points
  // give the rigid move (turn about y + shift) that puts every model back where it stood.
  ar.align = { mode: null, pts: [], saved: null };
  ar.camera = false;
  const ang = (a, b) => Math.atan2(b[2] - a[2], b[0] - a[0]);
  // The move that takes saved points (a1, a2) onto new ones (b1, b2), applied to a placement.
  function alignMove(a1, a2, b1, b2, pos, yaw) {
    const phi = ang(a1, a2) - ang(b1, b2), c = Math.cos(phi), n = Math.sin(phi);
    const dx = pos[0] - a1[0], dz = pos[2] - a1[2];
    return { pos: [b1[0] + c * dx + n * dz, pos[1] + (b1[1] - a1[1]), b1[2] - n * dx + c * dz], yaw: yaw + phi };
  }
  function startAlign(mode) {
    if (S.mode !== 'immersive-ar') { toast(T('Align in passthrough AR')); return; }
    if (mode === 'marker' && !ar.camera) { toast(T('No camera access here: touch two points instead')); mode = 'touch'; }
    ar.align.mode = mode; ar.align.pts = []; ar.placing = false;
    toast(mode === 'marker' ? T('Look at the room marker') : (ar.align.saved ? T('Touch the same two points as when the room was saved') : T('Touch two points on the floor or a table')));
    S.menuDirty = true;
  }
  function alignPoint(p) {
    ar.align.pts.push(p.slice(0, 3));
    if (ar.align.pts.length < 2) { toast(T('One more point')); return; }
    const [b1, b2] = ar.align.pts; ar.align.mode = null;
    const sv = ar.align.saved;
    if (sv && sv.a && sv.b && Math.hypot(b2[0] - b1[0], b2[2] - b1[2]) > 0.02) {
      const m = alignMove(sv.a, sv.b, b1, b2, sv.pos || place.pos, sv.yaw != null ? sv.yaw : place.yaw);
      place.pos = m.pos; place.yaw = m.yaw; ar.lockModel = true; savePlacement();
      toast(T('Room re-aligned'));
    } else {
      ar.align.saved = { a: b1, b: b2, pos: place.pos.slice(), yaw: place.yaw };
      toast(T('Reference points saved with the room')); saveRoom();
    }
    S.menuDirty = true; panelsUi();
  }
  // Keep the saved placement relative to the points current when the model moves.
  function alignTrack() { const sv = ar.align.saved; if (sv && ar.lockModel) { sv.pos = place.pos.slice(); sv.yaw = place.yaw; } }
  // The touch point: the reticle on a surface when there is hit-test, else the controller tip /
  // index fingertip.
  function touchPoint(src, frame) {
    if (ar.reticle) return ar.reticle;
    if (src && src.hand && frame.getJointPose) { const j = src.hand.get('index-finger-tip'); const p = j && frame.getJointPose(j, S.refSpace); if (p) return [p.transform.position.x, p.transform.position.y, p.transform.position.z]; }
    const p = poseOf(src && (src.gripSpace || src.targetRaySpace), frame); return p ? [p.position.x, p.position.y, p.position.z] : null;
  }

  // QR finder squares in a grey image (w × h, 0..255): rows scanned for the 1:1:3:1:1 run, each
  // candidate checked down its column, nearby ones merged. Returns centres in pixels, strongest
  // first. Enough to place a marker; the code itself is not decoded (the room is chosen by name).
  function findFinders(g, w, h) {
    let sum = 0; for (let i = 0; i < g.length; i++) sum += g[i];
    const thr = sum / g.length * 0.85;
    const dark = (x, y) => g[y * w + x] < thr;
    const ratio = (r) => { const t = r[0] + r[1] + r[2] + r[3] + r[4]; if (t < 7) return false; const m = t / 7, v = m * 0.7; return Math.abs(r[0] - m) < v && Math.abs(r[1] - m) < v && Math.abs(r[2] - 3 * m) < 3 * v && Math.abs(r[3] - m) < v && Math.abs(r[4] - m) < v; };
    const col = (cx, cy, span) => {
      const r = [0, 0, 0, 0, 0]; let y = cy;
      while (y >= 0 && dark(cx, y)) { r[2]++; y--; } while (y >= 0 && !dark(cx, y)) { r[1]++; y--; } while (y >= 0 && dark(cx, y)) { r[0]++; y--; }
      const top = y; y = cy + 1;
      while (y < h && dark(cx, y)) { r[2]++; y++; } while (y < h && !dark(cx, y)) { r[3]++; y++; } while (y < h && dark(cx, y)) { r[4]++; y++; }
      return ratio(r) && Math.abs(r.reduce((a, b) => a + b) - span) < span * 0.6 ? (top + y) / 2 : null;
    };
    const found = [];
    for (let y = 0; y < h; y += 2) {
      const r = [0, 0, 0, 0, 0]; let k = 0;
      for (let x = 0; x < w; x++) {
        const d = dark(x, y);
        if (d === (k % 2 === 0)) r[k]++;
        else if (k === 4) {
          if (ratio(r)) { const span = r.reduce((a, b) => a + b), cx = Math.round(x - r[4] - r[3] - r[2] / 2); const cy = col(cx, y, span); if (cy != null) found.push([cx, cy, span]); }
          r[0] = r[2]; r[1] = r[3]; r[2] = r[4]; r[3] = 1; r[4] = 0; k = 3;
        } else { k++; r[k]++; }
      }
    }
    const groups = [];
    for (const f of found) { const g2 = groups.find((q) => Math.hypot(q.x / q.n - f[0], q.y / q.n - f[1]) < f[2] * 0.5); if (g2) { g2.x += f[0]; g2.y += f[1]; g2.s += f[2]; g2.n++; } else groups.push({ x: f[0], y: f[1], s: f[2], n: 1 }); }
    return groups.filter((q) => q.n >= 2).sort((a, b) => b.n - a.n).slice(0, 3).map((q) => [q.x / q.n, q.y / q.n, q.s / q.n]);
  }
  // Three finder centres → the marker's top-left (the corner with the right angle) and top-right
  // (the next one clockwise in the image).
  function markerCorners(f) {
    if (f.length < 3) return null;
    let best = 0, bd = -1;
    for (let i = 0; i < 3; i++) { const a = f[i], b = f[(i + 1) % 3], c = f[(i + 2) % 3]; const d = Math.abs((b[0] - a[0]) * (c[0] - a[0]) + (b[1] - a[1]) * (c[1] - a[1])) / (Math.hypot(b[0] - a[0], b[1] - a[1]) * Math.hypot(c[0] - a[0], c[1] - a[1]) + 1e-6); if (bd < 0 || d < bd) { bd = d; best = i; } }
    const a = f[best], b = f[(best + 1) % 3], c = f[(best + 2) % 3];
    const turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    return turn > 0 ? [a, b] : [a, c];
  }
  // A camera pixel (u, v in 0..1, v down) → a ray in the reference space → the surface at y.
  function pixelOnSurface(view, u, v, y) {
    const inv = M.invert(view.projectionMatrix);
    const pv = M.point(inv, [u * 2 - 1, 1 - v * 2, 1]);
    const w = view.transform.matrix, o = [w[12], w[13], w[14]];
    const d = [w[0] * pv[0] + w[4] * pv[1] + w[8] * pv[2], w[1] * pv[0] + w[5] * pv[1] + w[9] * pv[2], w[2] * pv[0] + w[6] * pv[1] + w[10] * pv[2]];
    if (Math.abs(d[1]) < 1e-4) return null;
    const t = (y - o[1]) / d[1]; return t > 0 ? [o[0] + d[0] * t, y, o[2] + d[2] * t] : null;
  }
  const camImg = { fb: null, tex: null, w: 256, h: 192, buf: null, grey: null, n: 0 };
  function scanMarker(frame, pose) {
    if (ar.align.mode !== 'marker' || (camImg.n++ % 8)) return;
    const view = pose.views.find((v) => v.camera); if (!view) return;
    try {
      ar.binding = ar.binding || new XRWebGLBinding(frame.session, gl);
      const src = ar.binding.getCameraImage(view.camera); if (!src) return;
      if (!camImg.fb) { const t = target(camImg.w, camImg.h, false); camImg.fb = t.f; camImg.tex = t.t; camImg.buf = new Uint8Array(camImg.w * camImg.h * 4); camImg.grey = new Uint8Array(camImg.w * camImg.h); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, camImg.fb); gl.viewport(0, 0, camImg.w, camImg.h); gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      fullQuad(copyProg, src);
      gl.readPixels(0, 0, camImg.w, camImg.h, gl.RGBA, gl.UNSIGNED_BYTE, camImg.buf);
      gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
      // Rows come bottom-up from readPixels: flip to image order.
      for (let y = 0; y < camImg.h; y++) for (let x = 0; x < camImg.w; x++) { const i = ((camImg.h - 1 - y) * camImg.w + x) * 4; camImg.grey[y * camImg.w + x] = (camImg.buf[i] * 3 + camImg.buf[i + 1] * 6 + camImg.buf[i + 2]) / 10; }
      const c = markerCorners(findFinders(camImg.grey, camImg.w, camImg.h)); if (!c) return;
      const y = ar.reticle ? ar.reticle[1] : ar.floorY;
      const a = pixelOnSurface(view, c[0][0] / camImg.w, c[0][1] / camImg.h, y), b = pixelOnSurface(view, c[1][0] / camImg.w, c[1][1] / camImg.h, y);
      if (a && b) { ar.align.pts = []; alignPoint(a); alignPoint(b); }
    } catch (_) { ar.camera = false; ar.align.mode = 'touch'; toast(T('No camera access here: touch two points instead')); }
  }

  // Links between parts of different models (the open one, each live tower `S<n>.…`, shelf
  // copies): drawn as a thin line, choosing one end lights the other; saved with the room.
  S.links = saved('modeldive.links');
  function saveLinks() { store.set('modeldive.links', JSON.stringify(S.links)); }
  const groupKey = (id) => { const m = /^(S\d+|R\d+)\./.exec(id || ''); return m ? m[1] : 'main'; };
  function startLink() { if (!S.selected) { toast(T('Choose something first')); return; } S.linking = S.selected; toast(T('Now choose the part of another model to link')); }
  function finishLink(id) {
    const a = S.linking; S.linking = null;
    if (!a || !id || a === id) return false;
    if (groupKey(a) === groupKey(id)) { toast(T('Link parts of two different models')); return true; }
    if (!S.links.some((l) => (l.a === a && l.b === id) || (l.a === id && l.b === a))) S.links.push({ a, b: id });
    saveLinks(); toast(T('Linked')); S.dirty = true; return true;
  }
  function linkedTo(id) { return S.links.filter((l) => l.a === id || l.b === id).map((l) => (l.a === id ? l.b : l.a)); }
  function linkLines() {
    const out = [];
    for (const l of S.links) {
      const a = S.nodes.get(l.a), b = S.nodes.get(l.b); if (!a || !b) continue;
      const hot = S.selected === l.a || S.selected === l.b;
      const c = S.lightTheme ? [0.85, 0.35, 0.05, hot ? 1 : 0.6] : [1, 0.75, 0.3, hot ? 1 : 0.55];
      out.push(...a.p, ...c, ...b.p, ...c);
    }
    return out;
  }

  // Radial menu at the pinch point (hands: pinch and hold on empty space; controllers: hold
  // trigger on empty space; 2-D: right-click or long-press): eight commands on a ring facing
  // you; move toward one and let go to run it, let go in the middle to cancel.
  function recenterXR() {
    const r = Math.max(0.3, radius());
    place.scale = hall.on ? 0.65 : Math.min(1.25, 0.95 / r);
    const hp = S.lastHeadPose;
    if (hp) {
      const dist = 2.25;
      place.pos = [hp.p[0] + hp.fw[0] * dist, Math.max(0.35, hp.p[1] - (hall.on ? 0.95 : 0.85)), hp.p[2] + hp.fw[2] * dist];
      place.yaw = hp.yaw;
    } else {
      place.pos = hall.on ? [0, 0.45, -2.4] : [0, 0.55, -2.4];
      place.yaw = 0;
    }
    inside.on = false; inside.ride = null; S.spin = false;
    S.walk = [0, 0, 0]; if (S.baseSpace) S.refSpace = S.baseSpace;
    vcon.pose = null; menuPose = null; S.dirty = true; savePlacement();
    toast(T('Overview'));
  }
  const RADIAL = [
    ['Walk in', () => (inside.on ? popOut() : goInside(inside.layer || 0))],
    ['Auto-spin', () => { S.spin = !S.spin; toast(T('Auto-spin') + ': ' + T(S.spin ? 'on' : 'off')); }],
    ['Bigger', () => { place.scale = Math.min(40, place.scale * 1.35); S.dirty = true; savePlacement(); }],
    ['Smaller', () => { place.scale = Math.max(0.05, place.scale / 1.35); S.dirty = true; savePlacement(); }],
    ['Lock model', () => toggleLockModel()],
    ['Size: desk', () => preset('desk')],
    ['Reset', () => recenterXR()],
    ['Menu', () => toggleMenu()],
  ];
  const radial = { on: false, c: null, u: null, v: null, pick: -1, src: null, at: 0, tex: null, key: '' };
  function radialOpen(c, head, src) {
    const f = norm(sub(head, c)), up = [0, 1, 0];
    let u = cross(up, f); if (len(u) < 1e-3) u = [1, 0, 0]; u = norm(u); const v = cross(f, u);
    Object.assign(radial, { on: true, c, u, v, pick: -1, src, at: performance.now() });
    haptic(src, 0.3);
  }
  function radialAim(p) {
    const d = sub(p, radial.c), x = dot(d, radial.u), y = dot(d, radial.v);
    const r = Math.hypot(x, y), k = r < 0.035 ? -1 : (Math.round(Math.atan2(y, x) / (Math.PI / 4)) + 8) % 8;
    if (k !== radial.pick) { radial.pick = k; radial.key = ''; if (k >= 0) haptic(radial.src, 0.1); }
  }
  function radialClose(run) { const k = radial.pick; radial.on = false; if (run && k >= 0) { toast(T(RADIAL[k][0])); RADIAL[k][1](); } }
  const rcanvas = document.createElement('canvas'); rcanvas.width = rcanvas.height = 512; const rctx = rcanvas.getContext('2d');
  function radialTexture() {
    const key = (S.lightTheme ? 'L' : 'D') + radial.pick;
    if (radial.tex && radial.key === key) return radial.tex;
    const c = rctx; c.clearRect(0, 0, 512, 512);
    for (let i = 0; i < 8; i++) {
      const a0 = (i - 0.5) * Math.PI / 4, a1 = (i + 0.5) * Math.PI / 4;
      c.beginPath(); c.arc(256, 256, 250, -a1, -a0); c.arc(256, 256, 90, -a0, -a1, true); c.closePath();
      c.fillStyle = i === radial.pick ? (S.lightTheme ? '#d9730d' : '#ffb040') : (S.lightTheme ? 'rgba(255,255,255,0.94)' : 'rgba(22,27,34,0.92)'); c.fill();
      c.strokeStyle = S.lightTheme ? '#c8ced6' : '#30363d'; c.lineWidth = 3; c.stroke();
      const a = i * Math.PI / 4; c.fillStyle = i === radial.pick ? '#111' : (S.lightTheme ? '#1f2328' : '#e6edf3');
      c.font = '600 30px system-ui, sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.fillText(T(RADIAL[i][0]).slice(0, 12), 256 + Math.cos(a) * 170, 256 - Math.sin(a) * 170);
    }
    radial.tex = radial.tex || gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, radial.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, rcanvas);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    radial.key = key; return radial.tex;
  }
  function drawRadial(proj, view) {
    if (!radial.on) return;
    gl.useProgram(quadProg.p);
    gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 0.97);
    gl.activeTexture(gl.TEXTURE0); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, radialTexture());
    gl.uniform3fv(quadProg.u.uC, radial.c); gl.uniform3fv(quadProg.u.uU, radial.u.map((x) => x * 0.11)); gl.uniform3fv(quadProg.u.uV, radial.v.map((x) => x * 0.11));
    gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
  // 2-D: the same ring as page buttons around the pointer.
  function radial2d(x, y) {
    let box = $('radial'); if (box) box.remove();
    box = document.createElement('div'); box.id = 'radial'; box.className = 'radial'; box.setAttribute('role', 'menu');
    // Kept whole on screen (the ring is ~230 px across).
    x = Math.max(120, Math.min(innerWidth - 120, x)); y = Math.max(120, Math.min(innerHeight - 120, y));
    box.style.left = x + 'px'; box.style.top = y + 'px';
    RADIAL.forEach(([l, f], i) => { const b = document.createElement('button'); b.textContent = T(l); b.setAttribute('role', 'menuitem'); const a = i * Math.PI / 4; b.style.transform = `translate(calc(${Math.cos(a) * 100}px - 50%), calc(${-Math.sin(a) * 100}px - 50%))`; b.onclick = (e) => { e.stopPropagation(); box.remove(); f(); }; box.appendChild(b); });
    const close = () => { box.remove(); document.removeEventListener('pointerdown', away, true); };
    const away = (e) => { if (!box.contains(e.target)) close(); };
    setTimeout(() => document.addEventListener('pointerdown', away, true), 0);
    document.body.appendChild(box); box.firstChild.focus();
    box.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  }

  // <surface-finder>  (scripts/test_xr.mjs runs this block on a mock WebXR session)
  // Where each pointer meets a real surface: one hit-test source per tracked controller or hand,
  // along its own target ray, so the reticle follows the hand and not the head. The viewer's ray
  // is used only while no pointer is tracked (gaze, phone AR) or none of them can hit-test.
  function surfaceFinder(session) {
    const own = new Map();   // input source → entry
    let viewer = null, closed = false, found = new Map();
    const cancel = (h) => { try { h.cancel(); } catch (_) { /* already gone with the session */ } };
    const drop = (e) => { if (!e) return; e.gone = true; if (e.hits) cancel(e.hits); e.hits = null; };
    // A source that arrives after its pointer (or the session) left is cancelled at once.
    const ask = (space) => {
      const e = { hits: null, failed: false, gone: false };
      Promise.resolve().then(space).then((sp) => session.requestHitTestSource({ space: sp })).then((h) => { if (e.gone) cancel(h); else e.hits = h; }).catch(() => { e.failed = true; });
      return e;
    };
    return {
      // Follow the pointers there are now.
      update(sources) {
        if (closed) return;
        const now = new Set();
        for (const src of sources) if (src.targetRayMode === 'tracked-pointer' && src.targetRaySpace) now.add(src);
        for (const [src, e] of own) if (!now.has(src)) { drop(e); own.delete(src); }
        for (const src of now) if (!own.has(src)) own.set(src, ask(() => src.targetRaySpace));
        const head = [...own.values()].every((e) => e.failed);
        if (head && !viewer) viewer = ask(() => session.requestReferenceSpace('viewer'));
        if (!head && viewer) { drop(viewer); viewer = null; }
      },
      // This frame's surfaces; what was hit in an earlier frame is forgotten.
      read(frame, refSpace) {
        found = new Map();
        for (const [src, e] of [...own, [null, viewer]]) {
          const hit = e && e.hits && frame.getHitTestResults(e.hits)[0], pose = hit && hit.getPose(refSpace);
          if (pose) { const p = pose.transform.position; found.set(src, { pos: [p.x, p.y, p.z], hit }); }
        }
      },
      // The preferred pointer's surface; another pointer's only when none is preferred.
      at(src) { return found.get(src) || (src && own.has(src) ? null : found.values().next().value) || null; },
      close() { closed = true; for (const e of own.values()) drop(e); own.clear(); drop(viewer); viewer = null; found = new Map(); },
      get size() { return own.size + (viewer ? 1 : 0); },
    };
  }
  // </surface-finder>
  function endSurfaces() { if (ar.surfaces) ar.surfaces.close(); ar.surfaces = null; }
  function startPlacing() {
    if (ar.lockModel) { ar.lockModel = false; }
    ar.placing = true;
    S.menuStatus = { text: T('Point at a floor or table and press select'), at: performance.now() };
    S.menuDirty = true;
    toast(T('Point at a floor or table and press select'));
  }
  async function arFrame(frame) {
    const session = frame.session;
    if (ar.placing && session.requestHitTestSource) {
      ar.surfaces = ar.surfaces || surfaceFinder(session);
      ar.surfaces.update(session.inputSources);
      ar.surfaces.read(frame, S.refSpace);
    } else if (ar.surfaces) endSurfaces();
    if (ar.anchor && frame.trackedAnchors && frame.trackedAnchors.has(ar.anchor)) {
      const p = frame.getPose(ar.anchor.anchorSpace, S.refSpace);
      if (p) { place.pos = [p.transform.position.x, p.transform.position.y + 0.02, p.transform.position.z]; }
    }
    if (ar.probe) {
      const est = frame.getLightEstimate && frame.getLightEstimate(ar.probe);
      if (est) { const d = est.primaryLightDirection, i = est.primaryLightIntensity; S.light = { dir: [d.x, d.y, d.z], col: [Math.min(2, i.x), Math.min(2, i.y), Math.min(2, i.z)] }; }
    }
  }
  // Where the pointer in use (the last one that pressed select) meets a surface this frame, else
  // where its ray meets the floor plane (VR, and AR where nothing was hit). Nothing: no reticle.
  function placementSpot(src, frame) {
    const s = ar.surfaces && ar.surfaces.at(src);
    if (s) return s;
    const floorY = S.mode === 'immersive-ar' ? ar.floorY : 0;
    const all = [...frame.session.inputSources], list = src && all.includes(src) ? [src] : all;
    for (const one of list) {
      const ray = rayOf(one, frame);
      if (!ray || ray.d[1] >= -0.04) continue;
      const t = (floorY - ray.o[1]) / ray.d[1];
      if (t > 0.5 && t < 12.0) return { pos: [ray.o[0] + ray.d[0] * t, floorY, ray.o[2] + ray.d[2] * t], hit: null };
    }
    return null;
  }
  function updatePlacementReticle(frame) {
    ar.reticle = null;
    if (!ar.placing) return;
    if (ar.pointer && ![...frame.session.inputSources].includes(ar.pointer)) ar.pointer = null;
    const s = placementSpot(ar.pointer, frame);
    ar.lastHit = s && s.hit;
    if (s) ar.reticle = s.pos;
  }
  // Select while placing: with the pointer that pressed. No surface under it keeps placing on
  // and says so, instead of using an old spot.
  function placeAtReticle(src, frame) {
    ar.pointer = src;
    const s = placementSpot(src, frame);
    if (!s) { haptic(src, 0.15); S.menuDirty = true; toast(T('No surface there: point at a floor or a table')); return; }
    const lift = S.mode === 'immersive-ar' ? 0.04 : (hall.on ? 0.45 : 0.55);
    place.pos = [s.pos[0], s.pos[1] + lift, s.pos[2]];
    ar.floorY = s.pos[1]; ar.lastHit = s.hit;
    ar.placing = false; ar.reticle = null;
    endSurfaces();
    savePlacement();
    S.menuStatus = { text: T('Placed') + ': ' + (S.state.view ? roomLabel(S.state.view) : S.title || ''), at: performance.now() };
    S.menuDirty = true;
    toast(T('Placed'));
  }
  // Reticle ring and floor shadow (world-space lines and a dark disc of lines).
  function arExtras() {
    const out = [];
    const ring = (c, r, col) => { for (let i = 0; i < 48; i++) { const a = i / 48 * 6.2832, b = (i + 1) / 48 * 6.2832; out.push(c[0] + r * Math.cos(a), c[1], c[2] + r * Math.sin(a), ...col, c[0] + r * Math.cos(b), c[1], c[2] + r * Math.sin(b), ...col); } };
    if (ar.reticle) {
      const rc = [ar.reticle[0], ar.reticle[1] + 0.015, ar.reticle[2]];
      ring(rc, 0.24, [0.22, 0.85, 1.0, 0.95]);
      ring(rc, 0.14, [1.0, 0.78, 0.28, 0.95]);
      ring(rc, 0.05, [1.0, 1.0, 1.0, 0.9]);
    }
    // Contact shadow: concentric dark rings on the surface under the model.
    if (S.mode === 'immersive-ar' && !inside.on) { const r = radius() * place.scale * 0.6; for (let k = 1; k <= 10; k++) ring([place.pos[0], ar.floorY + 0.002, place.pos[2]], r * k / 10, [0, 0, 0, 0.35 * (1 - k / 11)]); }
    return out;
  }

  // ------------------------------------------------------------------------------------------
  // Inside the model: human scale. In 2-D the camera stands inside a layer (first person: drag to
  // look, WASD to walk, PageUp/PageDown = elevator to the next/previous layer, R = ride the token
  // on stage up through the layers, O = pop out to the overview). In a headset the model is
  // scaled so a layer is a hall around you (Inside button in the menu), with the same moves.

  const inside = { on: false, layer: 0, ride: null };
  function layerY(l) { const n = S.nodes.get('L' + l); return n ? n.p[1] : null; }
  function layerCount() { let k = 0; while (S.nodes.get('L' + k)) k++; return k; }
  function goInside(l) {
    const y = layerY(l); if (y == null) { toast(T('No layers in this scene')); return; }
    inside.on = true; inside.layer = l; S.dirty = true;
    if (hall.on) {
      // Stand on this floor's walkway side of the core, facing the column being written.
      const sa = hall.stageAng, p = hallP(sa + Math.PI, 0.5, y + 0.055);
      if (S.session) { place.scale = 30; place.yaw = 0; place.pos = [-p[0] * 30, -y * 30 + 0.02, -p[2] * 30]; }
      else { flyTo(p, 0.0002); orbit.yaw = Math.atan2(-Math.cos(sa), -Math.sin(sa)); orbit.pitch = -0.05; }
    } else if (S.session) {
      // A layer becomes a hall: 30× scale, its floor at your feet, the token stream in front of you.
      place.scale = 30; place.yaw = 0;
      place.pos = [0, -y * place.scale + 0.05, -0.45 * place.scale + 1.2];
    } else {
      flyTo([0, y + 0.004, 0.25], 0.0001); orbit.pitch = 0.02; orbit.yaw = 0;
    }
    toast(T('Inside layer') + ' ' + l);
  }
  function elevator(d) { const l = Math.max(0, Math.min(layerCount() - 1, inside.layer + d)); goInside(l); }
  function popOut() { inside.on = false; inside.ride = null; S.dirty = true; if (S.session && hall.on) { place.scale = 0.6; place.yaw = 0; place.pos = [0, 0.55, -1.6]; } else if (S.session) { place.scale = Math.min(1.2, 0.9 / Math.max(0.3, radius())); place.pos = [0, 1.25, -0.9]; } else if (hall.on) { fit(); const d = orbit.dist; flyTo([0, hall.top * 0.5, 0], d); orbit.dist = 0.3; orbit.pitch = 0.2; } else { fit(); flyTo([0, 0.6, 0], orbit.dist); orbit.pitch = 0.35; } }
  // Ride the token: follow the stage token's stream from the embedding to the last layer.
  function rideToken() {
    const st = [...S.nodes.values()].filter((n) => n.k === 'stream'); if (!st.length) { toast(T('Run a prompt first')); return; }
    const tok = Math.max(...st.map((n) => n.t.token));
    const path = st.filter((n) => n.t.token === tok).sort((a, b) => a.p[1] - b.p[1]).map((n) => n.p);
    inside.on = true; inside.ride = { path, t: 0 };
  }
  function rideStep(dt) {
    const r = inside.ride; if (!r) return;
    r.t = Math.min(r.path.length - 1, r.t + dt * 1.6);
    const i = Math.floor(r.t), f = r.t - i, a = r.path[i], b = r.path[Math.min(i + 1, r.path.length - 1)];
    const p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    if (S.session) { place.scale = 30; place.pos = [-p[0] * 30, -p[1] * 30 + 1.4, -p[2] * 30 + 0.3]; }
    else { orbit.target = [p[0], p[1] + 0.002, p[2] + 0.02]; orbit.dist = 0.0001; orbit.pitch = 0.25; }
    inside.layer = Math.max(0, i - 1);
    if (r.t >= r.path.length - 1) inside.ride = null;
  }

  // Box select (Shift+Alt+drag): every visible node whose centre projects inside the box.
  function project(p) {
    const c = camera2d(); const r = canvas.getBoundingClientRect(); const v = sub(p, c.eye); const z = dot(v, c.fw); if (z <= 0) return null;
    const th = Math.tan(0.5), aspect = r.width / r.height;
    return [r.left + (dot(v, c.rt) / z / th / aspect + 1) / 2 * r.width, r.top + (1 - dot(v, c.up) / z / th) / 2 * r.height];
  }
  function boxRect(x0, y0, x1, y1) {
    let b = $('box'); if (!b) { b = document.createElement('div'); b.id = 'box'; b.style.cssText = 'position:fixed;border:1px dashed #ffb040;background:rgba(255,176,64,0.08);pointer-events:none'; document.body.appendChild(b); }
    if (x0 == null) { b.hidden = true; return; }
    b.hidden = false; Object.assign(b.style, { left: Math.min(x0, x1) + 'px', top: Math.min(y0, y1) + 'px', width: Math.abs(x1 - x0) + 'px', height: Math.abs(y1 - y0) + 'px' });
  }
  function boxSelect(x0, y0, x1, y1) {
    const [a, b, c, d] = [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)];
    change(() => { for (const n of S.nodes.values()) { if (!visible(n) || n.k === 'star') continue; const q = project(n.p); if (q && q[0] >= a && q[0] <= b && q[1] >= c && q[1] <= d) S.multi.add(n.id); } });
    toast(S.multi.size + ' ' + T('selected'));
  }
  // Select by rule: "kind:head layer:3-7 value<0.2 text:Paris" (all must hold).
  function selectRule(q) {
    const parts = q.trim().split(/\s+/).filter(Boolean);
    const test = (n) => parts.every((p) => {
      let m;
      if ((m = /^kind:(\w+)$/.exec(p))) return n.k === m[1];
      if ((m = /^(layer|head|token|unit):(\d+)(?:-(\d+))?$/.exec(p))) { const v = (n.t || {})[m[1]]; const lo = +m[2], hi = m[3] ? +m[3] : lo; return v != null && v >= lo && v <= hi; }
      if ((m = /^value([<>]=?)(-?[\d.]+)$/.exec(p))) { if (!n.v || !n.v.length) return false; const v = n.v.length === 1 ? n.v[0] : Math.max(...n.v.map(Math.abs)); const x = +m[2]; return m[1] === '<' ? v < x : m[1] === '>' ? v > x : m[1] === '<=' ? v <= x : v >= x; }
      if ((m = /^text:(.+)$/.exec(p))) return ((n.l || '') + ' ' + (n.d || '')).toLowerCase().includes(m[1].toLowerCase());
      return false;
    });
    change(() => { S.multi = new Set([...S.nodes.values()].filter((n) => n.k !== 'star' && test(n)).map((n) => n.id)); });
    return S.multi.size;
  }
  // Controls on the selection (the multi-selection, else the chosen node).
  function targets() { return S.multi.size ? [...S.multi].map((id) => S.nodes.get(id)).filter(Boolean) : [S.nodes.get(S.selected)].filter(Boolean); }
  function scaleSel(f) { change(() => { for (const n of targets()) S.scale[n.id] = Math.max(0.2, Math.min(8, (S.scale[n.id] || 1) * f)); }); }
  function hideSel() { change(() => { for (const n of targets()) S.hidden.add(n.id); S.multi.clear(); }); }
  function isolateSel() { const t = targets(); if (!t.length) return; change(() => { const keep = new Set(); for (const n of t) for (const id of related(n)) keep.add(id); S.isolate = keep; }); }
  function clearSel() { change(() => S.multi.clear()); }
  // Interventions: silence the chosen heads/blocks, steer a channel — the app runs again.
  function intervene(args) { const a = (S.state.actions || []).find((x) => /\.intervene$/.test(x.name)); if (!a) { toast(T('This view cannot intervene')); return; } call(a.name, args); }
  function viewAction(suffix) { return (S.state.actions || []).find((x) => x.name.endsWith('.' + suffix)) || null; }
  function viewCall(suffix, args) { const a = viewAction(suffix); if (!a) { toast(T('This view cannot do that')); return; } call(a.name, args); }
  function optionsAction() { return viewAction('options'); }
  function cycleColour() { S.colourBy = COLOUR_BY[(COLOUR_BY.indexOf(S.colourBy) + 1) % COLOUR_BY.length]; viewCall('options', { colour: S.colourBy }); S.menuDirty = true; }
  // Per-part steering: head output scale, neuron add (the app re-runs the model).
  function steerSel(k) {
    for (const n of targets()) {
      const t = n.t || {};
      if (n.k === 'head' && t.layer != null && t.head != null) intervene({ part: 'head_scale', layer: t.layer, head: t.head, scale: k });
      else if (n.k === 'neuron' && t.layer != null && t.unit != null) intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: k });
    }
  }
  function silenceSel() {
    for (const n of targets()) {
      const t = n.t || {};
      if (n.k === 'head' && t.layer != null && t.head != null) intervene({ layer: t.layer, head: t.head, part: 'head' });
      else if (n.k === 'field' && /^F/.test(n.id)) intervene({ layer: t.layer, part: 'mlp' });
      else if (n.k === 'layer' && t.layer != null) intervene({ layer: t.layer, part: 'attention' });
    }
  }
  const keys = new Set();
  addEventListener('keydown', (e) => { if (e.target.tagName !== 'INPUT') keys.add(e.key.toLowerCase()); });
  addEventListener('keyup', (e) => keys.delete(e.key.toLowerCase()));

  // The nearest field point to the ray (a hidden channel, a KV entry): its real value.
  function pickPoint(o, d) {
    if (!points.n || !points.pos) return null;
    const inv = M.invert(modelMatrix()); const oo = M.point(inv, o), dd = M.dir(inv, d); const dl = len(dd); const d0 = dd[0] / dl, d1 = dd[1] / dl, d2 = dd[2] / dl;
    const P = points.pos; let best = -1, bd = 0.006;
    for (let i = 0, n = points.n; i < n; i++) {
      const v0 = P[i * 9] - oo[0], v1 = P[i * 9 + 1] - oo[1], v2 = P[i * 9 + 2] - oo[2], t = v0 * d0 + v1 * d1 + v2 * d2; if (t <= 0) continue;
      const q0 = v0 - d0 * t, q1 = v1 - d1 * t, q2 = v2 - d2 * t, dist = Math.sqrt(q0 * q0 + q1 * q1 + q2 * q2) / t;
      if (dist < bd && !points.nodes[points.meta[i * 2]].bulk) { bd = dist; best = i; }
    }
    return best < 0 ? null : { point: [P[best * 9], P[best * 9 + 1], P[best * 9 + 2], points.nodes[points.meta[best * 2]].id, points.meta[best * 2 + 1], points.val[best]] };
  }
  function pickPoint2d(x, y) {
    const cam = camera2d(); const r = canvas.getBoundingClientRect();
    const nx = ((x - r.left) / r.width) * 2 - 1, ny = 1 - ((y - r.top) / r.height) * 2, th = Math.tan(0.5), aspect = r.width / r.height;
    return pickPoint(cam.eye, [cam.fw[0] + (cam.rt[0] * nx * aspect + cam.up[0] * ny) * th, cam.fw[1] + (cam.rt[1] * nx * aspect + cam.up[1] * ny) * th, cam.fw[2] + (cam.rt[2] * nx * aspect + cam.up[2] * ny) * th]);
  }
  function showPoint(p) {
    const n = S.nodes.get(p[3]);
    S.point = p;
    if (!$('steer')) {
      const w = document.createElement('div'); w.id = 'steer'; w.className = 'row';
      w.innerHTML = '<label class="muted" id="steer-l"></label><input id="steer-v" type="range" min="-20" max="20" step="1" value="0"><button id="steer-go" class="small"></button>';
      $('info').appendChild(w);
      $('steer-go').onclick = () => { const q = S.point, m = S.nodes.get(q[3]); if (m && m.t) intervene({ layer: m.t.layer, part: 'channel', unit: q[4], scale: +$('steer-v').value }); };
    }
    $('steer').hidden = !(n && n.k === 'field' && n.t && n.t.layer != null && /^R/.test(n.id));
    $('steer-l').textContent = T('Steer this channel');
    $('steer-v').setAttribute('aria-label', T('Steer this channel'));
    $('steer-go').textContent = T('Run again');
    $('info').hidden = false;
    if (n && n.members) { const u = n.members[p[4]]; $('info-title').textContent = 'L' + n.t.layer + ' · ' + T('neuron') + ' ' + u; $('info-text').textContent = (p[5] >= 1 ? T('among the strongest of this token') + '\n' : '') + n.d + '\n' + T('double click: focus on this neuron'); S.pointNeuron = [n.t.layer, u]; $('info-chart').hidden = true; return; }
    S.pointNeuron = null;
    if (n && n.k === 'dots' && n.names) { $('info-title').textContent = (n.l || '') + ' · “' + (n.names[p[4]] || '') + '”'; $('info-text').textContent = (n.vals ? T('distance between the two models') + ' ' + fmt(p[5]) + '\n' : '') + (n.d || ''); $('info-chart').hidden = true; return; }
    if (n && n.names && n.g) { const rr = Math.floor(p[4] / n.g[1]), cc = p[4] % n.g[1]; $('info-title').textContent = (n.l || '') + ' · “' + n.names[rr] + '” → “' + n.names[cc] + '”'; $('info-text').textContent = T('value') + ' ' + fmt(p[5]) + '\n' + (n.d || ''); $('info-chart').hidden = true; return; }
    $('info-title').textContent = (n && n.l ? n.l : p[3]) + ' · #' + p[4];
    $('info-text').textContent = T('value') + ' ' + fmt(p[5]) + (n && n.d ? '\n' + n.d : '');
    $('info-chart').hidden = true;
  }

  function pick2d(x, y) {
    const cam = camera2d();
    const r = canvas.getBoundingClientRect();
    const nx = ((x - r.left) / r.width) * 2 - 1, ny = 1 - ((y - r.top) / r.height) * 2;
    const th = Math.tan(0.5), aspect = r.width / r.height;
    const d = [cam.fw[0] + (cam.rt[0] * nx * aspect + cam.up[0] * ny) * th, cam.fw[1] + (cam.rt[1] * nx * aspect + cam.up[1] * ny) * th, cam.fw[2] + (cam.rt[2] * nx * aspect + cam.up[2] * ny) * th];
    return pick(cam.eye, d);
  }

  let lastT = performance.now(), frames = 0, fpsAt = performance.now();
  function frame2d(now) {
    if (S.session) return;
    requestAnimationFrame(frame2d);
    const dt = Math.min(0.1, (now - lastT) / 1000); lastT = now;
    countFrame(now);
    hudUpdate(now); roomHud(now); if (emb.open && !hall.on) { emb.open = false; embUi(); }
    easeCamera(dt);
    rideStep(dt);
    physStep(dt);
    // Walk inside: WASD along the view, Q/E down/up.
    if (keys.size) {
      const cam = camera2d();
      const v = inside.on ? (hall.on ? 0.3 : room.kind && room.kind !== 'room' ? 1.4 / room.scale : 0.08) * dt : 0.6 * dt * Math.max(0.3, orbit.dist * 0.5);
      const mv = (d, s) => { for (let k = 0; k < 3; k++) orbit.target[k] += d[k] * s; };
      if (keys.has('w')) mv(cam.fw, v); if (keys.has('s')) mv(cam.fw, -v);
      if (keys.has('d')) mv(cam.rt, v); if (keys.has('a')) mv(cam.rt, -v);
      if (keys.has('e')) orbit.target[1] += v; if (keys.has('q')) orbit.target[1] -= v;
    }
    const dpr = Math.min(2, devicePixelRatio || 1);
    const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    post.active = S.quality !== 'fast' && setupPost(w, h);
    gl.bindFramebuffer(gl.FRAMEBUFFER, post.active ? post.msaa : null);
    gl.viewport(0, 0, w, h);
    gl.clearColor(...BG(), 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const cam = camera2d();
    S.headModel = cam.eye.map((v) => Math.round(v * 100) / 100);
    const near = inside.on ? 0.001 : 0.01;
    const proj2d = M.persp(inside.on ? 1.25 : 1.0, w / Math.max(1, h), near, 200);
    const sel = S.selected && S.nodes.get(S.selected);
    post.cam = { proj: proj2d, view: cam.view, near, far: 200, focus: Math.max(near * 4, sel ? len(sub(sel.p, cam.eye)) : (inside.on ? 0.3 : orbit.dist)) };
    S.deferLabels = !!post.active;
    drawScene(proj2d, cam.view, [...peerLines(), ...linkLines()]);
    S.deferLabels = false;
    if (post.active) {
      finishPost(w, h);
      if (S.labelArgs) { gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, w, h); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST); drawLabels(...S.labelArgs); gl.enable(gl.DEPTH_TEST); S.labelArgs = null; }
    }
    // Click-to-feedback: from the input event to the end of the first frame that shows it.
    if (S.feedbackFrom != null) { const ms = performance.now() - S.feedbackFrom; S.feedbackFrom = null; (S.feedback = S.feedback || []).push(+ms.toFixed(1)); if (S.feedback.length > 50) S.feedback.shift(); }
    const ft = performance.now() - now; (S.frameMs = S.frameMs || []).push(+ft.toFixed(2)); if (S.frameMs.length > 240) S.frameMs.shift();
  }

  function countFrame(now) {
    frames++;
    if (now - fpsAt > 1000) {
      S.fps = frames * 1000 / (now - fpsAt); frames = 0; fpsAt = now;
      // Keep it moving: two seconds under 24 fps with the effects on and they go off (Menu → Quality brings them back).
      if (!S.session && S.quality !== 'fast' && S.nodes.size && !document.hidden) { S.slow = S.fps < 24 ? (S.slow || 0) + 1 : 0; if (S.slow >= 2) { S.quality = 'fast'; S.slow = 0; S.autoFast = true; toast(T('Quality') + ': ' + T('fast')); } }
      autosaveRoom();
      S.perf = { fps: Math.round(S.fps), points: points.n, spheres: spheres.n, boxes: boxes.n, lines: lines.n / 2, panels: panelNodes().length, labels: labels.n, nodes: S.nodes.size, values: [...S.nodes.values()].reduce((a, n) => a + (n.v ? n.v.length : 0), 0) };
      const pc = $('perf'); if (pc) { pc.hidden = false; pc.textContent = S.perf.fps + ' fps · ' + (S.perf.points + S.perf.spheres + S.perf.boxes + S.perf.lines).toLocaleString() + ' ' + T('elements'); }
      send({ t: 'stats', fps: S.fps, mode: S.mode, inputs: S.inputs + (ar.features.length ? ' · ' + ar.features.filter((f) => !/viewer|local|floor/.test(f)).join(',') : ''), head: S.headModel || null });
    }
  }

  // ------------------------------------------------------------------------------------------
  // WebXR: immersive VR / passthrough AR. Inputs: controllers (trigger = select, grip = grab,
  // sticks = walk/fly/turn), hands (pinch = select; pinch on empty space = grab; two hands =
  // scale and turn), gaze + pinch (Vision Pro transient-pointer: the same, large targets).

  const grabs = new Map(); // inputSource → {start pose, place at start}
  const selecting = new Map(); // inputSource → hit at selectstart

  async function enterXR(mode) {
    if (!navigator.xr) return;
    try {
      const opts = { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking'] };
      if (mode === 'immersive-ar') {
        // Keep Quest 3S passthrough AR rock-solid: avoid gpu-optimized TEXTURE_2D_ARRAY depth-sensing
        // occlusion bugs that blank out the scene on Quest Browser.
        opts.optionalFeatures.push('hit-test', 'anchors', 'plane-detection');
        ar.dim = 0;
      }
      const session = await navigator.xr.requestSession(mode, opts);
      ar.features = session.enabledFeatures ? [...session.enabledFeatures] : [];
      ar.camera = ar.features.includes('camera-access'); ar.depth = ar.features.includes('depth-sensing'); ar.binding = null;
      S.caps.features = ar.features;
      if (mode === 'immersive-ar' && session.requestLightProbe) session.requestLightProbe().then((p) => { ar.probe = p; }).catch(() => {});
      await gl.makeXRCompatible();
      post.active = false; S.deferLabels = false; S.labelArgs = null;
      // Keep alpha: true on XRWebGLLayer (matches the WebGL2 context): passing alpha: false on
      // Meta Quest Browser produces an incomplete framebuffer (GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT).
      session.updateRenderState({
        baseLayer: new XRWebGLLayer(session, gl, { alpha: true, antialias: true, depth: true }),
        depthNear: 0.02,
        depthFar: 250,
      });
      S.baseSpace = await session.requestReferenceSpace('local-floor').catch(() => session.requestReferenceSpace('local'));
      S.refSpace = S.baseSpace;
      S.session = session; S.mode = mode;
      S.walk = [0, 0, 0]; S.turn = 0;
      inside.on = false; inside.ride = null; S.spin = false;
      vcon.pose = null; menuPose = null;
      // Seat the whole model cleanly on the glowing floor pedestal 2.4 m in front of you
      // (comfortable stereo focal distance on Quest 3S; Right Stick pushes/pulls it closer or farther).
      const hadSaved = loadPlacement();
      if (!hadSaved) {
        const r = Math.max(0.3, radius());
        place.scale = Math.min(1.25, 0.95 / r);
        place.pos = [0, 0.55, -2.4]; place.yaw = 0;
        if (hall.on) { place.scale = 0.65; place.pos = [0, 0.45, -2.4]; }
      }
      S.dirty = true; S.labelsDirty = true;
      const handle = store.get('modeldive.anchor');
      if (handle && session.restorePersistentAnchor) session.restorePersistentAnchor(handle).then((a) => { ar.anchor = a; ar.lockModel = true; }).catch(() => {});
      if (mode === 'immersive-ar') { ar.placing = !hadSaved && !ar.lockModel; }
      session.addEventListener('end', () => { savePlacement(); endSurfaces(); ar.placing = false; ar.reticle = null; ar.pointer = null; ar.lastHit = null; S.menuOpen = false; S.menuHover = -1; S.menuCursor = null; S.session = null; S.mode = '2d'; grabs.clear(); selecting.clear(); S.dirty = true; gl.bindFramebuffer(gl.FRAMEBUFFER, null); requestAnimationFrame(frame2d); });
      session.addEventListener('selectstart', (e) => onSelectStart(e));
      session.addEventListener('selectend', (e) => onSelectEnd(e));
      session.addEventListener('squeezestart', (e) => { const ray = rayOf(e.inputSource, e.frame); const hit = ray && pick(ray.o, ray.d); if (hit && hit.node) { const g = grabPart(hit.node, e.inputSource); g.d0 = wbGrabStart(e.inputSource, e.frame); partGrabs.set(e.inputSource, g); } else startGrab(e.inputSource, e.frame); });
      session.addEventListener('squeezeend', (e) => { const g = partGrabs.get(e.inputSource); if (g) { if (!wbGrabEnd(g, e.inputSource, e.frame)) releasePart(g); partGrabs.delete(e.inputSource); } if (grabs.delete(e.inputSource)) savePlacement(); });
      session.requestAnimationFrame(frameXR);
    } catch (err) {
      S.session = null; S.mode = '2d';
      toast(T('Could not start') + ': ' + err.message);
    }
  }

  function radius() { if (hall.on) return Math.max(hall.R * 1.2, hall.top * 0.6); let r = 0; for (const n of S.nodes.values()) r = Math.max(r, len(n.p)); return r; }

  function poseOf(space, frame) { const p = space && frame.getPose(space, S.refSpace); return p ? p.transform : null; }

  function rayOf(src, frame) {
    const p = poseOf(src.targetRaySpace, frame);
    if (!p) return null;
    const m = p.matrix;
    return { o: [m[12], m[13], m[14]], d: [-m[8], -m[9], -m[10]] };
  }

  function onSelectStart(e) {
    const ray = rayOf(e.inputSource, e.frame);
    const mh = ray && pickMenu(ray.o, ray.d);
    if (mh || (S.menuOpen && S.menuHover >= 0)) {
      const idx = mh && mh.menu >= 0 ? mh.menu : S.menuHover;
      if (idx >= 0) menuPress(idx, e.inputSource);
      return;
    }
    if (ar.align.mode === 'touch') { const p = touchPoint(e.inputSource, e.frame); if (p) alignPoint(p); return; }
    if (ar.placing) { placeAtReticle(e.inputSource, e.frame); return; }
    const wh = ray && wbPick(ray.o, ray.d);
    if (wh) { if (wbPress(wh)) haptic(e.inputSource, 0.4); return; }
    const hit = ray && pick(ray.o, ray.d);
    if (hit) { selecting.set(e.inputSource, hit); if (hit.timeline != null) choose(hit); if (hit.node) haptic(e.inputSource, 0.25); }
    else {
      // Hands and gaze have no menu button: two quick pinches on empty space open the menu.
      const now = performance.now();
      if (e.inputSource.hand || e.inputSource.targetRayMode === 'transient-pointer') {
        if (now - (S.lastEmpty || 0) < 450) { toggleMenu(); S.lastEmpty = 0; return; }
        S.lastEmpty = now;
        startGrab(e.inputSource, e.frame);
      }
    }
  }

  function onSelectEnd(e) {
    if (S.hold && S.hold.src === e.inputSource) S.hold = null;
    if (radial.on && radial.src === e.inputSource) { radialClose(true); grabs.delete(e.inputSource); selecting.delete(e.inputSource); return; }
    const pg = partGrabs.get(e.inputSource);
    if (pg) { partGrabs.delete(e.inputSource); selecting.delete(e.inputSource); releasePart(pg); return; }
    const hit = selecting.get(e.inputSource);
    selecting.delete(e.inputSource);
    grabs.delete(e.inputSource);
    if (hit && hit.timeline == null) choose(hit);
  }

  // Where a hand pinches (between thumb and index tips), or 30 cm along a controller's ray.
  function pinchPoint(src, frame) {
    if (src.hand && frame.getJointPose) {
      const a = src.hand.get('thumb-tip'), b = src.hand.get('index-finger-tip');
      const pa = a && frame.getJointPose(a, S.refSpace), pb = b && frame.getJointPose(b, S.refSpace);
      if (pa && pb) { const x = pa.transform.position, y = pb.transform.position; return [(x.x + y.x) / 2, (x.y + y.y) / 2, (x.z + y.z) / 2]; }
    }
    const r = rayOf(src, frame); return r ? [r.o[0] + r.d[0] * 0.3, r.o[1] + r.d[1] * 0.3, r.o[2] + r.d[2] * 0.3] : null;
  }
  function holdStep(frame, pose) {
    if (radial.on) { const p = pinchPoint(radial.src, frame); if (p) radialAim(p); return; }
    const h = S.hold; if (!h) return;
    const p = pinchPoint(h.src, frame); if (!p) return;
    if (len(sub(p, h.at)) > 0.02) { S.hold = null; return; }
    if (performance.now() - h.t > 450) {
      S.hold = null; grabs.delete(h.src);
      const hp = pose.transform.position; radialOpen(h.at, [hp.x, hp.y, hp.z], h.src);
    }
  }
  function startGrab(src, frame) {
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame);
    if (!p) return;
    const m = p.matrix;
    const yaw0 = Math.atan2(-m[8], -m[10]);
    grabs.set(src, { at: [p.position.x, p.position.y, p.position.z], yaw0, place: { pos: [...place.pos], yaw: place.yaw, scale: place.scale } });
    // A second hand: remember the two-hand span and angle.
    if (grabs.size === 2) {
      const [a, b] = [...grabs.values()];
      S.two = { span: Math.max(0.01, len(sub(a.at, b.at))), angle: Math.atan2(b.at[2] - a.at[2], b.at[0] - a.at[0]), mid: [(a.at[0] + b.at[0]) / 2, (a.at[1] + b.at[1]) / 2, (a.at[2] + b.at[2]) / 2], place: { pos: [...place.pos], yaw: place.yaw, scale: place.scale } };
    }
  }

  const partGrabs = new Map();
  function updatePartsOnly(frame) { const keep = new Map(grabs); grabs.clear(); updateGrabs(frame); for (const [k, v] of keep) grabs.set(k, v); }
  function updateGrabs(frame) {
    // Parts in hand follow the hand (model space); a pinch held on a part and moved > 3 cm
    // turns into a grab (hands and gaze have no grip button).
    for (const [src, hit] of selecting) {
      if (!hit.node || partGrabs.has(src)) continue;
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      const at = [p.position.x, p.position.y, p.position.z];
      if (!hit.at0) hit.at0 = at; else if (len(sub(at, hit.at0)) > 0.03) partGrabs.set(src, grabPart(hit.node, src));
    }
    const inv = M.invert(modelMatrix());
    for (const [src, g] of partGrabs) {
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      holdPart(g, M.point(inv, [p.position.x, p.position.y, p.position.z]));
    }
    if (partGrabs.size === 2) {
      // Two hands on parts: stretch = scale the (first) part's group.
      const [[sa], [sb]] = [...partGrabs];
      const pa = poseOf(sa.gripSpace || sa.targetRaySpace, frame), pb = poseOf(sb.gripSpace || sb.targetRaySpace, frame);
      if (pa && pb) { const span = len(sub([pa.position.x, pa.position.y, pa.position.z], [pb.position.x, pb.position.y, pb.position.z])); const g = [...partGrabs.values()][0]; if (!g.span0) g.span0 = span; for (const id of g.ids) S.scale[id] = Math.max(0.2, Math.min(8, span / g.span0)); offs.dirty = true; }
    }
    const now = [];
    for (const [src, g] of grabs) {
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame);
      if (p) { const m = p.matrix; now.push([g, [p.position.x, p.position.y, p.position.z], Math.atan2(-m[8], -m[10])]); }
    }
    if (now.length === 2 && S.two) {
      const [[, a], [, b]] = now;
      const span = Math.max(0.01, len(sub(a, b)));
      const angle = Math.atan2(b[2] - a[2], b[0] - a[0]);
      const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
      place.scale = Math.min(40, Math.max(0.05, S.two.place.scale * span / S.two.span));
      place.yaw = S.two.place.yaw - (angle - S.two.angle);
      for (let k = 0; k < 3; k++) place.pos[k] = S.two.place.pos[k] + mid[k] - S.two.mid[k];
    } else if (now.length === 1) {
      const [[g, at]] = now;
      for (let k = 0; k < 3; k++) place.pos[k] = g.place.pos[k] + at[k] - g.at[k];
    }
  }

  const stickState = new WeakMap();
  function sticks(frame, dt) {
    let walk = [0, 0], fly = 0, turn = 0;
    const kinds = new Set();
    for (const src of frame.session.inputSources) {
      kinds.add(src.hand ? 'hands' : src.targetRayMode === 'transient-pointer' ? 'gaze+pinch' : src.targetRayMode === 'gaze' ? 'gaze' : 'controllers');
      const gp = src.gamepad;
      if (!gp || gp.axes.length < 4) continue;
      let st = stickState.get(src);
      if (!st) { st = { menuWas: false, stickWas: false, axWas: false, trigWas: false }; stickState.set(src, st); }
      const x = gp.axes[2], y = gp.axes[3];
      if (src.handedness === 'left') walk = [Math.abs(x) > 0.24 ? x : 0, Math.abs(y) > 0.24 ? y : 0];
      else { if (Math.abs(x) > 0.24) turn = x; if (Math.abs(y) > 0.24) fly = -y; }
      // Trigger rising-edge fallback when hovering a VR menu button (guarantees click even if selectstart is missed).
      const trig = !!(gp.buttons[0] && gp.buttons[0].pressed);
      if (trig && !st.trigWas && S.menuOpen && S.menuHover >= 0) {
        menuPress(S.menuHover, src);
      }
      st.trigWas = trig;
      // Left X: 1-tap Walk In ↔ Overview; Right A: clicks hovered VR menu button when menu is open, else Recenter.
      const ax = !!(gp.buttons[4] && gp.buttons[4].pressed);
      if (ax && !st.axWas) {
        if (S.menuOpen && S.menuHover >= 0) menuPress(S.menuHover, src);
        else if (src.handedness === 'left') { if (inside.on) popOut(); else goInside(inside.layer || 0); }
        else recenterXR();
      }
      st.axWas = ax;
      const mb = !!(gp.buttons[5] && gp.buttons[5].pressed);
      if (mb && !st.menuWas) toggleMenu();
      st.menuWas = mb;
      // Keep thumbstick clicks (L3/R3) unbound so pushing the stick never accidentally locks or spins the scene.
    }
    S.inputs = [...kinds].join(', ');
    S.caps.hands = S.caps.hands || kinds.has('hands');
    S.caps.controllers = S.caps.controllers || kinds.has('controllers');
    S.caps.transient_pointer = S.caps.transient_pointer || kinds.has('gaze+pinch');
    const head = frame.getViewerPose(S.refSpace);
    if (!head) return;
    const hm = head.transform.matrix;
    // 6-DoF "dive through" flight: left stick flies along your full 3-D gaze direction so you
    // can look up/down and glide straight through layers; right stick handles vertical elevator + turn.
    const fw3 = [-hm[8], -hm[9], -hm[10]], fl = len(fw3) || 1;
    const rt = [hm[0], 0, hm[2]], rl = len(rt) || 1;
    const v = 2.0 * dt;
    const dx = (rt[0] / rl) * walk[0] * v - (fw3[0] / fl) * walk[1] * v;
    const dz = (rt[2] / rl) * walk[0] * v - (fw3[2] / fl) * walk[1] * v;
    const pitchLift = Math.abs(walk[1]) > 0.18 ? -(fw3[1] / fl) * walk[1] * v : 0;
    const dy = (inside.on && Math.abs(fly) > 0.24 ? fly * v : 0) + pitchLift;
    // Right stick up/down smoothly pushes the model AWAY from you or pulls it CLOSER to you!
    if (!inside.on && !ar.lockModel && Math.abs(fly) > 0.24) {
      const hfw = [-hm[8], 0, -hm[10]], hl = Math.hypot(hfw[0], hfw[2]) || 1;
      const step = fly * 2.2 * dt;
      place.pos[0] += (hfw[0] / hl) * step;
      place.pos[2] += (hfw[2] / hl) * step;
    }
    // Comfort vignette: the view narrows while the sticks move you (eases in/out).
    const moving = Math.min(1, Math.hypot(walk[0], walk[1]) + Math.abs(inside.on && Math.abs(fly) > 0.24 ? fly : 0));
    comfort.k += ((comfort.on ? moving : 0) - comfort.k) * Math.min(1, dt * 8);
    if (Math.abs(walk[0]) > 0.24 || Math.abs(walk[1]) > 0.24 || dy) {
      // Moving myself = moving the reference space the other way.
      S.walk = [S.walk[0] + dx, S.walk[1] + dy, S.walk[2] + dz];
      S.refSpace = S.baseSpace.getOffsetReferenceSpace(new XRRigidTransform({ x: S.walk[0], y: S.walk[1], z: S.walk[2] }));
    }
    // Right stick left/right smoothly rotates the scene itself around its center (turntable style).
    if (turn && !ar.lockModel) {
      place.yaw -= turn * 1.6 * dt;
    } else if (S.spin && !ar.lockModel && grabs.size === 0) {
      place.yaw += 0.28 * dt;
    }
  }

  const HAND_CHAINS = [
    ['wrist', 'thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip'],
    ['wrist', 'index-finger-metacarpal', 'index-finger-phalanx-proximal', 'index-finger-phalanx-intermediate', 'index-finger-phalanx-distal', 'index-finger-tip'],
    ['wrist', 'middle-finger-metacarpal', 'middle-finger-phalanx-proximal', 'middle-finger-phalanx-intermediate', 'middle-finger-phalanx-distal', 'middle-finger-tip'],
    ['wrist', 'ring-finger-metacarpal', 'ring-finger-phalanx-proximal', 'ring-finger-phalanx-intermediate', 'ring-finger-phalanx-distal', 'ring-finger-tip'],
    ['wrist', 'pinky-finger-metacarpal', 'pinky-finger-phalanx-proximal', 'pinky-finger-phalanx-intermediate', 'pinky-finger-phalanx-distal', 'pinky-finger-tip'],
  ];
  function drawControllerOrHand(src, frame, extraLines) {
    if (src.hand && frame.getJointPose) {
      // Full glowing holographic skeletal hand (all 5 fingers + palm arches + glowing fingertips)
      const col = src.handedness === 'left' ? [0.28, 0.84, 1.0, 0.92] : [0.58, 0.68, 1.0, 0.92];
      const tipCol = [1.0, 0.85, 0.42, 0.98];
      const posOf = (name) => {
        const j = src.hand.get(name);
        const jp = j && frame.getJointPose(j, S.refSpace);
        if (!jp) return null;
        const p = jp.transform.position;
        return [p.x, p.y, p.z, jp.radius || 0.008];
      };
      for (const chain of HAND_CHAINS) {
        let prev = null;
        for (let i = 0; i < chain.length; i++) {
          const cur = posOf(chain[i]);
          if (prev && cur) extraLines.push(prev[0], prev[1], prev[2], ...col, cur[0], cur[1], cur[2], ...col);
          if (cur && i === chain.length - 1) {
            const r = cur[3] * 1.15;
            extraLines.push(cur[0] - r, cur[1], cur[2], ...tipCol, cur[0] + r, cur[1], cur[2], ...tipCol);
            extraLines.push(cur[0], cur[1] - r, cur[2], ...tipCol, cur[0], cur[1] + r, cur[2], ...tipCol);
            extraLines.push(cur[0], cur[1], cur[2] - r, ...tipCol, cur[0], cur[1], cur[2] + r, ...tipCol);
          }
          prev = cur;
        }
      }
      return;
    }
    // Futuristic 3-D Quest Controller wireframe (grip handle + ergonomic faceplate ring + emitter nose)
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame);
    if (!p) return;
    const m = p.matrix;
    const pt = (x, y, z) => M.point(m, [x, y, z]);
    const c1 = src.handedness === 'left' ? [0.22, 0.82, 1.0, 0.95] : [0.52, 0.62, 1.0, 0.95];
    const c2 = [0.95, 0.98, 1.0, 0.75];
    // Handle spine & grip silhouette
    const hTop = pt(0, 0.015, -0.02), hBot = pt(0, -0.095, 0.045);
    const nose = pt(0, 0.02, -0.085);
    extraLines.push(...hTop, ...c1, ...hBot, ...c1);
    extraLines.push(...hTop, ...c2, ...nose, ...c2);
    // 4 tapered grip struts forming the 3-D handle body
    for (const [ox, oz] of [[-0.016, 0], [0.016, 0], [0, 0.018], [0, -0.018]]) {
      const a = pt(ox, 0.005, oz - 0.01), b = pt(ox * 0.8, -0.09, oz * 0.8 + 0.045);
      extraLines.push(...a, ...c1, ...b, ...c1);
    }
    // Luminous Quest faceplate / tracking ring
    const segs = 16;
    for (let i = 0; i < segs; i++) {
      const a0 = i / segs * TAU, a1 = (i + 1) / segs * TAU;
      const p0 = pt(Math.cos(a0) * 0.036, 0.022, -0.035 + Math.sin(a0) * 0.036);
      const p1 = pt(Math.cos(a1) * 0.036, 0.022, -0.035 + Math.sin(a1) * 0.036);
      extraLines.push(...p0, ...c1, ...p1, ...c1);
    }
    // Glowing emitter cross at the nose
    const nL = pt(-0.012, 0.02, -0.085), nR = pt(0.012, 0.02, -0.085);
    const nU = pt(0, 0.032, -0.085), nD = pt(0, 0.008, -0.085);
    extraLines.push(...nL, ...c2, ...nR, ...c2, ...nU, ...c2, ...nD, ...c2);
  }

  let lastXR = 0, xrErrCount = 0;
  function frameXR(now, frame) {
    const session = frame.session;
    session.requestAnimationFrame(frameXR);
    try {
      S.xrFrame = frame;
      post.active = false; S.deferLabels = false;
      const dt = Math.min(0.1, lastXR ? (now - lastXR) / 1000 : 0.016); lastXR = now;
      countFrame(now);
      rideStep(dt);
      physStep(dt);
      if (S.mode === 'immersive-ar') arFrame(frame);
      updatePlacementReticle(frame);
      if (S.session) {
        const pk = placeKey();
        if (S.lastPlaceKey && S.lastPlaceKey !== pk) { loadPlacement(); }
        S.lastPlaceKey = pk;
      }
      if (!ar.lockMe) sticks(frame, dt);
      const pose0 = frame.getViewerPose(S.refSpace);
      if (pose0) { holdStep(frame, pose0); if (S.mode === 'immersive-ar') scanMarker(frame, pose0); }
      if (!ar.lockModel) updateGrabs(frame); else updatePartsOnly(frame);
      const pose = frame.getViewerPose(S.refSpace);
      if (!pose) return;
      const layer = session.renderState.baseLayer;
      if (!layer) return;
      const hp = pose.transform.position;
      const hm0 = pose.transform.matrix;
      const hfx = -hm0[8], hfz = -hm0[10], hfl = Math.hypot(hfx, hfz) || 1;
      S.lastHeadPose = { p: [hp.x, hp.y, hp.z], fw: [hfx / hfl, 0, hfz / hfl], yaw: Math.atan2(hfx / hfl, hfz / hfl) };
      S.headModel = M.point(M.invert(modelMatrix()), [hp.x, hp.y, hp.z]).map((v) => Math.round(v * 100) / 100);
      const extraLines = S.mode === 'immersive-ar' ? [] : grid();
      let hover = null, menuHover = -1, menuCursor = null, menuHoverSrc = null;
      if (S.menuOpen) placeMenu(frame);
      vconPlace(frame);
      for (const src of session.inputSources) {
        const ray = rayOf(src, frame);
        if (ray && src.targetRayMode !== 'transient-pointer') {
          const mh = pickMenu(ray.o, ray.d);
          if (mh) { menuHover = mh.menu; menuCursor = [mh.px, mh.py]; menuHoverSrc = src; }
          const hit = mh || pick(ray.o, ray.d);
          if (hit && hit.node) hover = hit.node.id;
          const l = hit ? (mh ? hit.t : hit.t * place.scale) : 1.5;
          const end = [ray.o[0] + ray.d[0] * l, ray.o[1] + ray.d[1] * l, ray.o[2] + ray.d[2] * l];
          if (mh) extraLines.push(...ray.o, 0.22, 0.78, 1.0, 0.95, ...end, 0.55, 0.92, 1.0, 0.95);
          else extraLines.push(...ray.o, 1, 0.8, 0.5, 0.9, ...end, 1, 0.8, 0.5, 0.25);
          // Subtle glowing hit reticle cross at the end of the laser beam
          if (hit) {
            const rr = 0.012;
            const rc = mh ? [0.45, 0.92, 1.0, 1] : [1.0, 0.84, 0.4, 0.95];
            extraLines.push(end[0] - rr, end[1], end[2], ...rc, end[0] + rr, end[1], end[2], ...rc);
            extraLines.push(end[0], end[1] - rr, end[2], ...rc, end[0], end[1] + rr, end[2], ...rc);
          }
        }
        drawControllerOrHand(src, frame, extraLines);
      }
      if (S.menuOpen) {
        const prevC = S.menuCursor;
        const moved = (!!menuCursor !== !!prevC) || (menuCursor && prevC && Math.hypot(menuCursor[0] - prevC[0], menuCursor[1] - prevC[1]) > 5);
        const animBar = (S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected) && (now - (S.menuPaintAt || 0) > 66);
        if (menuHover !== S.menuHover) {
          if (menuHover >= 0 && menuHoverSrc) haptic(menuHoverSrc, 0.12);
          S.menuHover = menuHover; S.menuCursor = menuCursor; S.menuDirty = true;
        } else if ((moved && now - (S.menuPaintAt || 0) > 33) || animBar) {
          S.menuCursor = menuCursor; S.menuPaintAt = now; S.menuDirty = true;
        }
      } else if (S.menuHover !== -1 || S.menuCursor) {
        S.menuHover = -1; S.menuCursor = null;
      }
      if (hover !== S.hover) { S.hover = hover; labels.key = ''; S.labelsDirty = true; }
      extraLines.push(...peerLines(), ...arExtras());
      const ll = linkLines(); if (ll.length) { const mm = modelMatrix(); for (let i = 0; i < ll.length; i += 7) { const w = M.point(mm, [ll[i], ll[i + 1], ll[i + 2]]); ll[i] = w[0]; ll[i + 1] = w[1]; ll[i + 2] = w[2]; } extraLines.push(...ll); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.viewport(0, 0, layer.framebufferWidth, layer.framebufferHeight);
      // Passthrough dimming (mixed mode): 0 = full passthrough, up to 0.9 = nearly VR.
      if (S.mode === 'immersive-ar') gl.clearColor(0, 0, 0, ar.dim); else gl.clearColor(...BG(), 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const view of pose.views) {
        const vp = layer.getViewport(view);
        if (!vp || vp.width <= 0 || vp.height <= 0) continue;
        gl.viewport(vp.x, vp.y, vp.width, vp.height);
        if (S.mode === 'immersive-ar') occludeWithDepth(frame, view);
        drawScene(view.projectionMatrix, view.transform.inverse.matrix, extraLines);
        drawRadial(view.projectionMatrix, view.transform.inverse.matrix);
        if (comfort.k > 0.02) drawComfort(comfort.k);
      }
    } catch (err) {
      if (xrErrCount++ < 3) { console.error('XR frame error:', err); toast(T('Error') + ': ' + (err && err.message ? err.message : err)); }
    }
  }
  // Depth occlusion in AR (round six, where the browser gives depth sensing): before the scene,
  // a full-screen pass writes the real room's depth into the depth buffer (no colour), so a real
  // hand, chair or wall in front of a part hides it. GPU depth (a texture) or CPU depth (copied
  // into a float texture); luminance-alpha / unsigned-short are 16-bit raw values.
  const depthProg = compile(quadVs, `in vec2 vUv; uniform highp sampler2D uDepth; uniform mat4 uUvXf; uniform mat4 uProj; uniform float uRaw; uniform int uPacked; out vec4 o;
    void main() {
      vec2 uv = (uUvXf * vec4(vUv.x, 1.0 - vUv.y, 0.0, 1.0)).xy;
      vec4 t = texture(uDepth, uv);
      float m = (uPacked == 1 ? (t.r * 255.0 + t.a * 255.0 * 256.0) : t.r) * uRaw;
      if (m <= 0.0) discard;
      vec4 c = uProj * vec4(0.0, 0.0, -m, 1.0);
      gl_FragDepth = clamp(c.z / c.w * 0.5 + 0.5, 0.0, 1.0);
      o = vec4(0.0);
    }`);
  const depthCpu = { tex: null, buf: null };
  function occludeWithDepth(frame, view) {
    if (!ar.depth || S.quality === 'fast') return;
    let tex = null, packed = 0, raw = 1, xf = null;
    try {
      if (frame.session.depthUsage === 'gpu-optimized') {
        ar.binding = ar.binding || new XRWebGLBinding(frame.session, gl);
        const d = ar.binding.getDepthInformation(view); if (!d || d.textureType === 'texture-array') return;
        tex = d.texture; raw = d.rawValueToMeters; xf = d.normDepthBufferFromNormView.matrix; packed = frame.session.depthDataFormat === 'float32' ? 0 : 1;
      } else {
        const d = frame.getDepthInformation(view); if (!d) return;
        const n = d.width * d.height, src = frame.session.depthDataFormat === 'float32' ? new Float32Array(d.data) : new Uint16Array(d.data);
        if (!depthCpu.buf || depthCpu.buf.length !== n) depthCpu.buf = new Float32Array(n);
        for (let i = 0; i < n; i++) depthCpu.buf[i] = src[i];
        depthCpu.tex = depthCpu.tex || gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, depthCpu.tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, d.width, d.height, 0, gl.RED, gl.FLOAT, depthCpu.buf);
        for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
        tex = depthCpu.tex; raw = d.rawValueToMeters; xf = d.normDepthBufferFromNormView.matrix;
      }
    } catch (_) { ar.depth = false; return; }
    gl.useProgram(depthProg.p); gl.colorMask(false, false, false, false); gl.depthFunc(gl.ALWAYS);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(depthProg.u.uDepth, 0);
    gl.uniformMatrix4fv(depthProg.u.uUvXf, false, xf); gl.uniformMatrix4fv(depthProg.u.uProj, false, view.projectionMatrix);
    gl.uniform1f(depthProg.u.uRaw, raw); gl.uniform1i(depthProg.u.uPacked, packed);
    gl.bindVertexArray(labels.vao); gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.colorMask(true, true, true, true); gl.depthFunc(gl.LESS);
    ar.occluded = (ar.occluded || 0) + 1;
  }
  // Comfort vignette (locomotion): a soft dark ring over each eye, strength 0..1.
  const comfort = { on: store.get('modeldive.comfort') !== 'off', k: 0 };
  const comfortProg = compile(quadVs, `in vec2 vUv; uniform float uK; out vec4 o; void main() { vec2 d = vUv - 0.5; float r = length(d) * 2.0; float a = smoothstep(0.85 - 0.45 * uK, 1.1 - 0.4 * uK, r) * uK; o = vec4(0.0, 0.0, 0.0, a); }`);
  function drawComfort(k) {
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(comfortProg.p); gl.uniform1f(comfortProg.u.uK, k);
    gl.bindVertexArray(labels.vao); gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.enable(gl.DEPTH_TEST);
  }

  // ------------------------------------------------------------------------------------------
  // Round seven: the hall. A text model's Live scene is laid out by the page as a place you stand
  // in, not a tower you look at: every token's residual stream is a column on a ring around you,
  // every layer a floor of that ring, the heads a core in the middle with the attention they
  // carried running through them (source column, one floor down → head → the column being
  // written), the residual and MLP channels of the token on stage as spectral discs on each
  // floor, the KV cache behind each column, the weights of the chosen layer as terrain on the
  // ground. The app still sends the same nodes (ids are the contract: `t`, `st`, `L`, `H`, `R`,
  // `F`, `KVs`, `N`, `LT`, `W`, `P.`); only where they stand and how they are drawn is decided
  // here, so selection, grab, isolate, rules and interventions work on them unchanged.
  // At the headset's 30× "inside" scale the ring is 30 m across and a floor is ~3.4 m high.

  const TAU = Math.PI * 2;
  const ROOMS = ['Live', 'Live network', 'Probes', 'Concept search', 'Neuron biographies', 'Model MRI', 'Thought timeline', 'Loss landscape', 'Time machine', 'Train', 'How it learns', 'Datasets 3-D', 'Data prep', 'Edit', 'Convert', 'Compare', 'Calibration', 'Benchmark', 'Fingerprint', 'Memorisation & privacy', 'See', 'Listen', 'Recordings'];
  const hall = { on: false, R: 1, step: 0.11, y0: 0.12, layers: 0, top: 3, ang: new Map(), stage: -1, stageAng: 0, waveAt: -1e9, lastKey: '', wall: false, flat: store.get('modeldive.flat') === '1', fitKey: '', flow: true };
  hall.Y = (s) => hall.y0 + s * hall.step;
  const hallP = (a, r, y) => [r * Math.cos(a), y, r * Math.sin(a)];
  const WALL = ['P.logits', 'P.lens', 'P.attention', 'P.heads', 'P.dla', 'P.headout', 'P.norms', 'P.focus', 'P.neurons', 'P.neuron', 'P.hist', 'P.histf', 'P.topn', 'P.grad', 'P.quant', 'P.compare'];

  function hallLayout() {
    const on = !hall.flat && S.source === 'Live' && (S.family === 'text' || S.family === 'recurrent') && S.nodes.has('L0');
    if (hall.on && !on) for (const n of S.nodes.values()) if (n.p0) { n.p = n.p0.slice(); n.b = n.b0 ? n.b0.slice() : n.b; n.s = n.s0; n.ring = n.polar = n.arc = n.lp = undefined; n.hid = false; }
    hall.on = on;
    if (!on) return;
    let L = 0; while (S.nodes.has('L' + L)) L++;
    hall.layers = L;
    const step = hall.step = Math.max(0.03, Math.min(0.12, 2.2 / Math.max(1, L))), R = hall.R, Y = hall.Y;
    hall.top = Y(L);
    // How much the residual stream grew in each layer (of the token on stage), 0…1 of the largest.
    { const pn = S.nodes.get('P.norms'); hall.grow = null; if (pn && pn.v && pn.v.length > L) { const g = []; let m = 1e-9; for (let l = 0; l < L; l++) { g.push(Math.abs(pn.v[l + 1] - pn.v[l])); m = Math.max(m, g[l]); } hall.grow = g.map((x) => Math.sqrt(x / m)); } }
    const toks = [], hc = new Map(); let nw = 0, streamTok = -1;
    for (const n of S.nodes.values()) {
      let m;
      if (n.k === 'token' && (m = /^t(\d+)$/.exec(n.id))) toks.push(+m[1]);
      else if (n.k === 'head' && (m = /^H(\d+)\.(\d+)$/.exec(n.id))) hc.set(+m[1], Math.max(hc.get(+m[1]) || 0, +m[2] + 1));
      else if (n.k === 'terrain') nw++;
      else if (n.k === 'stream' && (m = /^st(\d+)\.0$/.exec(n.id))) streamTok = Math.max(streamTok, +m[1]);
    }
    toks.sort((a, b) => a - b);
    const gap = 0.95, span = TAU - gap, nt = toks.length;
    hall.ang.clear();
    toks.forEach((i, k) => hall.ang.set(i, Math.PI / 2 + gap / 2 + span * (nt > 1 ? k / (nt - 1) : 0.5)));
    const st = S.state.token;
    hall.stage = st != null && hall.ang.has(st) ? st : streamTok >= 0 ? streamTok : nt ? toks[nt - 1] : -1;
    const sa = hall.stageAng = hall.ang.has(hall.stage) ? hall.ang.get(hall.stage) : Math.PI / 2 - gap / 2;
    // A new token on stage: the wave climbs the hall.
    const key = hall.stage + '/' + nt;
    if (key !== hall.lastKey) { hall.lastKey = key; hall.waveAt = performance.now(); }
    let wi = 0;
    for (const n of S.nodes.values()) {
      const id = n.id; let m;
      if (!n.p0) { n.p0 = n.p.slice(); n.b0 = n.b ? n.b.slice() : null; n.s0 = n.s; }
      n.hid = false;
      if (n.k === 'token' && (m = /^t(\d+)$/.exec(id))) {
        const a = hall.ang.get(+m[1]), k = toks.indexOf(+m[1]);
        n.p = hallP(a, R, Y(0) - 0.07); n.lp = hallP(a, R + 0.07 + 0.05 * (k % 3), Y(0) - 0.12 - 0.035 * (k % 3));
      } else if (n.k === 'stream' && (m = /^st(\d+)\.(\d+)$/.exec(id))) {
        const a = hall.ang.get(+m[1]);
        if (a === undefined) { n.hid = true; continue; }
        n.p = hallP(a, R, Y(+m[2])); n.s = n.s0 * 0.75;
      } else if (n.k === 'layer' && (m = /^L(\d+)$/.exec(id))) {
        const l = +m[1];
        const grow = hall.grow && hall.grow[l] != null ? hall.grow[l] : 0.3, ro = R * (1.02 + 0.09 * grow);
        n.p = [0, Y(l + 1), 0]; n.ring = [R * 0.975, ro]; n.b = [ro, step * 0.03, ro];
        n.lp = hallP(sa - 0.17, R + 0.22, Y(l + 1));
      } else if (id === 'embed') {
        n.p = [0, Y(0), 0]; n.ring = [R * 0.975, R * 1.045]; n.b = [R * 1.045, step * 0.05, R * 1.045]; n.lp = hallP(sa - 0.17, R + 0.22, Y(0));
      } else if (n.k === 'head' && (m = /^H(\d+)\.(\d+)$/.exec(id))) {
        const l = +m[1], h = +m[2], hn = hc.get(l) || 1;
        n.p = hallP(h / hn * TAU + l * 0.21, 0.2, Y(l) + step * 0.5); n.s = Math.min(n.s0 * 0.95, step * 0.16);
      } else if (n.k === 'field' && (m = /^R(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1) + step * 0.06, 0]; n.polar = [0.36, 0.6]; n.ring = n.polar; n.b = [0.6, step * 0.2, 0.6];
      } else if (n.k === 'field' && (m = /^F(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1) - step * 0.3, 0]; n.polar = [0.66, 0.84]; n.ring = n.polar; n.b = [0.84, step * 0.16, 0.84];
      } else if (n.k === 'field' && (m = /^KVs(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1), 0]; n.arc = R * 1.15; n.ring = [R * 1.13, R * 1.17]; n.b = [R * 1.17, step * 0.3, R * 1.17];
      } else if (n.k === 'field' && (m = /^([KV])r(\d+)$/.exec(id))) {
        const r = m[1] === 'K' ? 0.885 : 0.905;
        n.p = [0, Y(+m[2]) + step * 0.5, 0]; n.polar = [r, r + 0.012]; n.ring = n.polar; n.b = [r, step * 0.2, r];
      } else if (n.k === 'kv') {
        n.hid = true;
      } else if (n.k === 'neuron' && (m = /^N(\d+)\.(\d+)$/.exec(id))) {
        n.p = hallP(+m[2] * 2.399963, 0.72 + 0.05 * ((+m[2] * 0.6180339) % 1), Y(+m[1]) + step * 0.7);
      } else if (n.k === 'panel' && (m = /^LT(\d+)$/.exec(id))) {
        n.p = hallP(sa + 0.13, R + 0.2, Y(+m[1])); n.b = [0.026, 0.02, 0.004];
      } else if (n.k === 'terrain') {
        const a = wi++ / Math.max(1, nw) * TAU;
        n.p = hallP(a, 0.56, Y(0) - 0.16); n.b = [0.17, 0.07, 0.17]; n.lp = [n.p[0], n.p[1] + 0.12, n.p[2]];
      } else if (n.k === 'panel' && id.startsWith('P.')) {
        const k = Math.max(0, WALL.indexOf(id)), side = k % 2 ? 1 : -1, row = Math.floor(k / 2);
        n.p = [side * (R + 0.85), 0.34 + row * 0.4, 0.75]; n.b = [0.24, 0.18, 0.004];
      } else if (n.k === 'expert' && (m = /^E(\d+)\.(\d+)$/.exec(id))) {
        n.p = hallP(+m[2] * 2.399963, 0.5, Y(+m[1]) + step * 0.5);
      } else if (n.k === 'panel' && (m = /^M(\d+)$/.exec(id))) {
        n.p = hallP(sa + 0.5, R + 0.5, Y(+m[1] + 1)); n.b = [0.14, 0.05, 0.004];
      } else if ((n.k === 'char' || n.k === 'merge') && n.v && (m = /^(?:ch|mg)(\d+)\./.exec(id))) {
        const a = hall.ang.get(+m[1]); if (a === undefined) { n.hid = true; continue; }
        const lvl = n.v[1], pitch = Math.min(0.14, (TAU - 0.95) / Math.max(8, nt));
        n.p = hallP(a + (n.v[0] - 0.5) * pitch * 0.9, R + 0.13 + 0.46 * Math.exp(-lvl * 0.5), Y(0) - 0.12 + lvl * 0.01); n.s = n.k === 'char' ? 0.0045 : 0.0055;
        n.lp = [n.p[0], n.p[1] + 0.022, n.p[2]];
      } else if ((n.k === 'estar' || n.k === 'nbr' || n.k === 'traj') && n.v && n.v.length === 3) {
        n.p = galP(n.v); n.s = n.k === 'estar' ? 0.014 : n.k === 'nbr' ? 0.011 : 0.008; n.lp = [n.p[0], n.p[1] + 0.035, n.p[2]];
      } else if (n.k === 'cloud') {
        n.hid = true;
      } else if (n.k === 'star') {
        if (S.nodes.has('EMB')) { n.hid = true; continue; }
        const d = n.p0, l = len(d) || 1; n.p = [d[0] / l * (2.4 + l * 1.4), hall.top * 0.45 + d[1] * 1.6, d[2] / l * (2.4 + l * 1.4)];
      } else if (/^S\d+\./.test(id)) {
        n.p = [n.p0[0] + R + 2.2, n.p0[1], n.p0[2]];
      }
    }
    // The guess after every layer of the token on stage comes from the app on its own (worked
    // out after the fact, off its run thread): the page no longer turns `guesses` up, which
    // made every generated token pay for every layer's unembedding.
    const fk = S.source + S.family + L + (S.session ? 'x' : '2');
    if (fk !== hall.fitKey) { hall.fitKey = fk; if (!S.session && !inside.on) { fit(); orbit.yaw = 0.42; orbit.pitch = 0.2; cam.dist = 0; } }
  }

  // An edge as the page draws it: its two ends, the curve between them, how wide, and how many
  // particles travel it. In the hall a head's attention edge is routed through the head.
  function bez(A, C, B, n) { const o = []; for (let i = 0; i <= n; i++) { const t = i / n, u = 1 - t; o.push([u * u * A[0] + 2 * u * t * C[0] + t * t * B[0], u * u * A[1] + 2 * u * t * C[1] + t * t * B[1], u * u * A[2] + 2 * u * t * C[2] + t * t * B[2]]); } return o; }
  function hallEdge(e, a, b) {
    const w = e.w || 0.5; let width = 0.25 + 1.75 * w, np = 0, speed = 0.3, C = null, m, segs = 14, dim = 1;
    if (hall.on) {
      if (/^(la|r)\d/.test(e.id)) return null;
      if ((m = /^ha(\d+)\.(\d+)\./.exec(e.id))) {
        const h = S.nodes.get('H' + m[1] + '.' + m[2]), src = S.nodes.get(b.id.replace(/\.\d+$/, '.' + m[1])) || b;
        if (h && visible(h)) { const dst = a; a = src; b = dst; C = [0, 1, 2].map((k) => 2 * h.p[k] - (a.p[k] + b.p[k]) / 2); np = 1 + Math.round(w * 3); speed = 0.22 + 0.45 * w; width *= 0.7; }
      } else if (/^sl/.test(e.id)) { width *= 2.6; np = 1; speed = 0.55; }
      else if (/^at/.test(e.id)) { np = 3; speed = 0.4; }
      else if (/^et/.test(e.id)) { np = 2; speed = 0.16; width *= 0.5; dim = 0.3; }
      else if (/^(mt|me)/.test(e.id)) { np = 1; speed = 0.5; width *= 0.6; }
      else if (/^tje/.test(e.id)) { np = 1; speed = 0.6; width *= 1.4; }
      else if (/^ta/.test(e.id)) { C = [(a.p[0] + b.p[0]) * 0.27, (a.p[1] + b.p[1]) / 2, (a.p[2] + b.p[2]) * 0.27]; width *= 0.4; np = w > 0.3 ? 1 : 0; speed = 0.3; segs = 8; dim = S.lightTheme ? 0.7 : 0.3; }
    } else if (S.style !== 'points' && S.edges.size < 5000) { np = e.h ? 2 : 1; }
    const A = a.p, B = b.p, curved = C || e.h;
    if (!C) C = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2 + (e.h || 0) * 2, (A[2] + B[2]) / 2];
    return { a, b, A, B, C, pts: curved ? bez(A, C, B, segs) : [A, B], width, np: hall.flow ? np : 0, speed, dim };
  }

  const flowProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec3 aC; layout(location=2) in vec3 aB; layout(location=3) in vec4 aCol; layout(location=4) in vec4 aP; layout(location=5) in vec2 aN;
     uniform mat4 uProj, uView, uModel; uniform float uPx, uTime; out vec4 vCol; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     void main() {
       float t = fract(aP.x + uTime * aP.y);
       vec3 p = mix(mix(aA, aC, t), mix(aC, aB, t), t) + mix(offOf(aN.x).xyz, offOf(aN.y).xyz, t);
       vec4 v = uView * uModel * vec4(p, 1.0); gl_Position = uProj * v;
       gl_PointSize = clamp(aP.z * uPx / max(0.05, -v.z), 1.5, 40.0);
       vCol = vec4(aCol.rgb, aCol.a * smoothstep(0.0, 0.1, t) * smoothstep(1.0, 0.9, t));
     }`,
    `in vec4 vCol; out vec4 o; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float g = exp(-r * 3.5); o = vec4(vCol.rgb * (0.7 + 1.3 * g), vCol.a * g); }`
  );
  const flow = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 4, 36], [4, 4, 52], [5, 2, 68]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 76, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  function flowAdd(fv, ed, c, e, ia, ib) {
    let h = 0; for (let i = 0; i < e.id.length; i++) h = (h * 31 + e.id.charCodeAt(i)) >>> 0;
    const w = e.w || 0.5, light = S.lightTheme ? 0.42 : 1, lift = S.lightTheme ? 0 : 0.15;
    for (let k = 0; k < ed.np; k++) fv.push(...ed.A, ...ed.C, ...ed.B, Math.min(1, c[0] * light + lift), Math.min(1, c[1] * light + lift), Math.min(1, c[2] * light + lift), 0.95, ((h % 997) / 997 + k / ed.np) % 1, ed.speed, 0.007 + 0.009 * w, 0, ia, ib);
  }

  // The ring a layer is (a walkway around the columns), and the faceted body a head is.
  function ringMesh() {
    const out = [], N = 96, ri = 0.933;
    const v = (r, y, a, n) => out.push(r * Math.cos(a), y, r * Math.sin(a), ...n);
    for (let i = 0; i < N; i++) {
      const a0 = i / N * TAU, a1 = (i + 1) / N * TAU, c0 = [Math.cos(a0), 0, Math.sin(a0)], c1 = [Math.cos(a1), 0, Math.sin(a1)];
      for (const [y, ny] of [[1, 1], [-1, -1]]) { const n = [0, ny, 0]; v(ri, y, a0, n); v(1, y, a0, n); v(1, y, a1, n); v(ri, y, a0, n); v(1, y, a1, n); v(ri, y, a1, n); }
      v(1, -1, a0, c0); v(1, 1, a0, c0); v(1, 1, a1, c1); v(1, -1, a0, c0); v(1, 1, a1, c1); v(1, -1, a1, c1);
      const m0 = c0.map((x) => -x), m1 = c1.map((x) => -x);
      v(ri, -1, a0, m0); v(ri, 1, a0, m0); v(ri, 1, a1, m1); v(ri, -1, a0, m0); v(ri, 1, a1, m1); v(ri, -1, a1, m1);
    }
    return new Float32Array(out);
  }
  function gemMesh() {
    const out = [], N = 6, top = [0, 1.7, 0], bot = [0, -1.7, 0];
    const g = (i) => { const a = i / N * TAU; return [Math.cos(a), 0.25 * (i % 2 ? 1 : -1), Math.sin(a)]; };
    const tri = (a, b, c) => { const u = sub(b, a), w = sub(c, a); let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; const l = len(n) || 1; n = n.map((x) => x / l); if (dot(n, a) + dot(n, b) + dot(n, c) < 0) { n = n.map((x) => -x); } out.push(...a, ...n, ...b, ...n, ...c, ...n); };
    for (let i = 0; i < N; i++) { tri(top, g(i), g(i + 1)); tri(bot, g(i + 1), g(i)); }
    return new Float32Array(out);
  }
  const rings = meshVao(ringMesh());
  const gems = meshVao(gemMesh());

  // 360° Procedural Cosmic Observatory Dome + Grounded Holographic Floor Deck + Depth Motes (VR)
  const skyProg = compile(
    `layout(location=0) in vec3 aPos; uniform mat4 uProj, uView; out vec3 vDir;
     void main() {
       vDir = aPos;
       mat4 rot = mat4(mat3(uView));
       vec4 p = uProj * rot * vec4(aPos * 90.0, 1.0);
       gl_Position = p.xyww;
     }`,
    `in vec3 vDir; uniform float uTime, uLight; out vec4 o;
     float h3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
     void main() {
       vec3 d = normalize(vDir);
       float y = d.y;
       vec3 zenith = uLight > 0.5 ? vec3(0.76, 0.83, 0.93) : vec3(0.015, 0.025, 0.065);
       vec3 horiz  = uLight > 0.5 ? vec3(0.92, 0.94, 0.98) : vec3(0.045, 0.115, 0.22);
       vec3 nadir  = uLight > 0.5 ? vec3(0.84, 0.87, 0.92) : vec3(0.012, 0.018, 0.04);
       vec3 col = y >= 0.0 ? mix(horiz, zenith, pow(y, 0.55)) : mix(horiz, nadir, pow(-y, 0.45));
       // Luminous horizon ring + subtle observatory dome meridian ribs
       float band = exp(-abs(y) * 14.0);
       col += (uLight > 0.5 ? vec3(0.05, 0.12, 0.22) : vec3(0.08, 0.34, 0.58)) * band * 0.45;
       float az = atan(d.z, d.x);
       float mer = pow(max(0.0, cos(az * 12.0)), 64.0) * smoothstep(-0.05, 0.15, y) * smoothstep(0.98, 0.3, y);
       float lat = pow(max(0.0, cos(y * 15.70796)), 72.0) * smoothstep(0.02, 0.12, y);
       col += (uLight > 0.5 ? vec3(0.1, 0.2, 0.35) : vec3(0.16, 0.55, 0.95)) * (mer * 0.09 + lat * 0.07);
       // Subtle procedural nebula & crisp starfield in the upper dome
       if (uLight < 0.5 && y > -0.05) {
         vec3 cell = floor(d * 180.0);
         float st = h3(cell);
         float star = smoothstep(0.9965, 0.9998, st) * smoothstep(-0.02, 0.22, y);
         float tw = 0.72 + 0.28 * sin(uTime * 2.4 + st * 90.0);
         col += mix(vec3(0.65, 0.85, 1.0), vec3(1.0, 0.88, 0.65), fract(st * 13.7)) * star * tw * 1.4;
         float neb = sin(d.x * 4.0 + uTime * 0.04) * cos(d.z * 3.5 - uTime * 0.03) * smoothstep(0.0, 0.45, y);
         col += vec3(0.05, 0.14, 0.32) * max(0.0, neb) * 0.35;
       }
       o = vec4(col, 1.0);
     }`
  );
  const skyVao = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const v = new Float32Array([
      -1,-1,-1, 1,-1,-1, 1, 1,-1, -1,-1,-1, 1, 1,-1, -1, 1,-1,
      -1,-1, 1, 1, 1, 1, 1,-1, 1, -1,-1, 1, -1, 1, 1, 1, 1, 1,
      -1,-1,-1, -1, 1, 1, -1,-1, 1, -1,-1,-1, -1, 1,-1, -1, 1, 1,
       1,-1,-1,  1,-1, 1,  1, 1, 1,  1,-1,-1,  1, 1, 1,  1, 1,-1,
      -1, 1,-1,  1, 1, 1, -1, 1, 1, -1, 1,-1,  1, 1,-1,  1, 1, 1,
      -1,-1,-1, -1,-1, 1,  1,-1, 1, -1,-1,-1,  1,-1, 1,  1,-1,-1,
    ]);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindVertexArray(null); return vao;
  })();
  const deckProg = compile(
    `layout(location=0) in vec2 aCorner; uniform mat4 uProj, uView; uniform float uExt; out vec2 vP;
     void main() { vP = aCorner * 2.0 * uExt; gl_Position = uProj * uView * vec4(vP.x, 0.0, vP.y, 1.0); }`,
    `in vec2 vP; uniform vec2 uAnchor; uniform float uTime, uLight; out vec4 o;
     void main() {
       vec2 rel = vP - uAnchor;
       float r = length(rel), a = atan(rel.y, rel.x);
       float fw = fwidth(r) * 1.25 + 1e-4;
       // Crisp metric architectural tiles + polar rings around the locked model pedestal
       vec2 g1 = abs(fract(vP * 1.0 - 0.5) - 0.5) / max(fwidth(vP * 1.0), vec2(1e-4));
       float minor = 1.0 - min(min(g1.x, g1.y), 1.0);
       vec2 g4 = abs(fract(vP * 0.25 - 0.5) - 0.5) / max(fwidth(vP * 0.25), vec2(1e-4));
       float major = 1.0 - min(min(g4.x, g4.y), 1.0);
       float ring = 1.0 - smoothstep(0.0, fw * 1.6, abs(fract(r * 0.5 + 0.5) - 0.5) * 2.0);
       float stage = 1.0 - smoothstep(0.0, fw * 3.0, abs(r - 1.2));
       float pulse = exp(-pow((r - fract(uTime * 0.18) * 9.0) / 0.28, 2.0)) * 0.45;
       float fade = exp(-length(vP) * 0.11) * clamp(1.0 - length(vP) / 18.0, 0.0, 1.0);
       float glow = clamp(minor * 0.14 + major * 0.34 + ring * 0.32 + stage * 0.95 + pulse * 0.5, 0.0, 1.0);
       vec3 deckCol = uLight > 0.5 ? vec3(0.22, 0.34, 0.52) : mix(vec3(0.16, 0.62, 0.96), vec3(0.55, 0.52, 1.0), clamp(r * 0.12, 0.0, 1.0));
       vec3 baseFill = uLight > 0.5 ? vec3(0.88, 0.91, 0.95) : vec3(0.025, 0.045, 0.085);
       vec3 c = mix(baseFill, deckCol, glow);
       o = vec4(c, fade * (0.42 + glow * 0.55));
     }`
  );
  const vrMotes = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    const v = []; let s = 918273; const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
    for (let i = 0; i < 900; i++) {
      const ang = rnd() * TAU, rad = 1.4 + Math.sqrt(rnd()) * 11.0, y = 0.25 + rnd() * 6.5;
      const warm = rnd() > 0.82;
      v.push(Math.cos(ang) * rad, y, Math.sin(ang) * rad, warm ? 1.0 : 0.36, warm ? 0.72 : 0.78, warm ? 0.32 : 1.0, 0.16 + rnd() * 0.32, 0.012 + rnd() * 0.02, 0);
    }
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, n: v.length / 9 };
  })();
  function drawObservatory(proj, view, time) {
    // 1) 360° Cosmic Observatory Sky Dome
    gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.BLEND);
    gl.useProgram(skyProg.p);
    gl.uniformMatrix4fv(skyProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(skyProg.u.uView, false, view);
    gl.uniform1f(skyProg.u.uTime, time);
    gl.uniform1f(skyProg.u.uLight, S.lightTheme ? 1 : 0);
    gl.bindVertexArray(skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 36);
    // 2) Real-floor holographic observatory deck locked to y = 0
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(deckProg.p);
    gl.uniformMatrix4fv(deckProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(deckProg.u.uView, false, view);
    gl.uniform1f(deckProg.u.uExt, 18.0);
    gl.uniform2f(deckProg.u.uAnchor, place.pos[0], place.pos[2]);
    gl.uniform1f(deckProg.u.uTime, time);
    gl.uniform1f(deckProg.u.uLight, S.lightTheme ? 1 : 0);
    gl.bindVertexArray(floorVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    // 3) Stereoscopic 3-D ambient motes for scale & motion parallax
    gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    gl.useProgram(pointProg.p);
    gl.uniformMatrix4fv(pointProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(pointProg.u.uView, false, view);
    gl.uniformMatrix4fv(pointProg.u.uModel, false, M.ident());
    gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, 450); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
    gl.bindVertexArray(vrMotes.vao);
    gl.drawArrays(gl.POINTS, 0, vrMotes.n);
    gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(null);
  }

  // The hall's ground (a polar grid that fades out) and still dust for depth.
  const floorProg = compile(
    `layout(location=0) in vec2 aCorner; uniform mat4 uProj, uView, uModel; uniform float uY, uExt; out vec2 vP; out float vDist;
     void main() { vP = aCorner * 2.0 * uExt; vec4 v = uView * uModel * vec4(vP.x, uY, vP.y, 1.0); vDist = -v.z; gl_Position = uProj * v; }`,
    `in vec2 vP; in float vDist; uniform vec4 uCol; uniform float uR, uTime, uWaveK; out vec4 o;
     void main() {
       float r = length(vP), a = atan(vP.y, vP.x);
       float fw = fwidth(r) * 1.2 + 1e-4;
       float ring = 1.0 - smoothstep(0.0, fw, abs(fract(r / (uR * 0.25) + 0.5) - 0.5) * uR * 0.25);
       float sp = abs(fract(a / 6.2831853 * 48.0 + 0.5) - 0.5) / 48.0 * 6.2831853 * r;
       float spoke = (1.0 - smoothstep(0.0, fw, sp)) * step(uR * 0.25, r);
       float edge = 1.0 - smoothstep(0.0, fw * 2.5, abs(r - uR));
       float pulse = exp(-pow((r - uWaveK * uR * 4.0) / (uR * 0.12), 2.0)) * (1.0 - uWaveK);
       float fade = exp(-r / (uR * 2.2)) * clamp(1.0 - r / (uR * 5.5), 0.0, 1.0);
       float g = max(max(ring, spoke) * 0.5, edge) + pulse * 0.8;
       o = vec4(uCol.rgb, uCol.a * (g * fade + 0.05 * fade));
     }`
  );
  const floorVao = (() => { const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const q = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, q); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0); gl.bindVertexArray(null); return vao; })();
  const dust = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, key: '' };
  })();
  function dustBuild() {
    const R = hall.env[1], top = hall.env[2];
    const key = (S.lightTheme ? 'L' : 'D') + top.toFixed(1) + R.toFixed(1);
    if (dust.key === key) return; dust.key = key;
    const v = []; let s = 12345; const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
    const c = S.lightTheme ? [0.3, 0.38, 0.5] : [0.55, 0.7, 1.0];
    for (let i = 0; i < 1400; i++) { const a = rnd() * TAU, r = R * (0.3 + 4.2 * Math.sqrt(rnd())); v.push(r * Math.cos(a), hall.env[0] + rnd() * (top - hall.env[0] + R), r * Math.sin(a), c[0], c[1], c[2], (S.lightTheme ? 0.25 : 0.1) + 0.25 * rnd(), R * (0.004 + 0.008 * rnd()), 0); }
    gl.bindBuffer(gl.ARRAY_BUFFER, dust.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW); dust.n = v.length / 9;
  }
  // Where the generation wave is (model-space height): continuously sweeps up from L0 → Ln
  // while the model is actively generating tokens, and fires a bright burst on each new token.
  function hallWave() {
    if (!hall.on) return -99;
    const k = (performance.now() - hall.waveAt) / 950;
    if (k <= 1.15) return hall.Y(0) + (hall.top - hall.Y(0)) * k;
    if (S.state && S.state.busy) {
      const cyc = ((performance.now() / 850) % 1.0);
      return hall.Y(0) + (hall.top - hall.Y(0)) * cyc;
    }
    return -99;
  }
  function hallDraw(proj, view, model, time) {
    const px = (S.session ? 900 : canvas.height) * 0.5 * modelScale();
    gl.depthMask(false);
    gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    if (hall.env && S.mode !== 'immersive-ar') {
      gl.useProgram(floorProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(floorProg.u[k], false, v);
      const p = pal(), c = S.lightTheme ? [0.25, 0.33, 0.45, 0.5] : [...(p.prompt || [0.35, 0.6, 1.0]), 0.6];
      gl.uniform4fv(floorProg.u.uCol, c); gl.uniform1f(floorProg.u.uY, hall.env[0]); gl.uniform1f(floorProg.u.uExt, hall.env[1] * 5.5); gl.uniform1f(floorProg.u.uR, hall.env[1]);
      gl.uniform1f(floorProg.u.uWaveK, Math.min(1, (performance.now() - hall.waveAt) / 1600));
      gl.bindVertexArray(floorVao);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      dustBuild();
      gl.useProgram(pointProg.p);
      gl.uniformMatrix4fv(pointProg.u.uProj, false, proj); gl.uniformMatrix4fv(pointProg.u.uView, false, view); gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
      gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, px); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
      gl.bindVertexArray(dust.vao); gl.drawArrays(gl.POINTS, 0, dust.n);
    }
    cloudBuild(); cloudDraw(proj, view, model);
    if (flow.n) {
      gl.useProgram(flowProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(flowProg.u[k], false, v);
      const liveBoost = S.state && S.state.busy ? 1.45 : 1.0;
      gl.uniform1i(flowProg.u.uOffTex, 3); gl.uniform1f(flowProg.u.uPx, px * (S.state && S.state.busy ? 1.28 : 1.0)); gl.uniform1f(flowProg.u.uTime, time * liveBoost);
      gl.bindVertexArray(flow.vao); gl.drawArrays(gl.POINTS, 0, flow.n);
    }
    gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  // ------------------------------------------------------------------------------------------
  // Round seven: the console (2-D page). What the run says, always on screen and tied to the
  // scene: the text with each token's confidence (click = put that token on stage), the next
  // token's top-k, the guess after every layer (logit lens; click = that floor), the heads map
  // (strongest weight or direct logit attribution; hover reads a head, click chooses it), and
  // what the interventions in effect did to the answer. In a headset the same values are the
  // wall panels (`P.…` nodes).

  const hud = { dirty: false, at: 0, cells: null, rows: 0, cols: 0, src: null };
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  function updateConsoleFab() {
    const fab = $('console-fab'); if (!fab) return;
    const hasDock = !S.session && S.connected && ((hall.on && S.nodes.has('t' + hall.stage)) || (!!roomKind() && roomKind() !== 'hall'));
    fab.hidden = !hasDock || S.consoleOpen;
  }
  function setConsoleOpen(open) {
    S.consoleOpen = !!open;
    hud.dirty = true; room.dirty = true;
    const dk = $('dock'), rd = $('rdock');
    if (!S.consoleOpen) {
      if (dk) dk.hidden = true;
      if (rd) rd.hidden = true;
      document.documentElement.classList.remove('docked');
    }
    updateConsoleFab();
  }
  function hudUpdate(now) {
    const dock = $('dock'); if (!dock) return;
    const available = hall.on && !S.session && S.nodes.has('t' + hall.stage);
    const show = available && S.consoleOpen;
    if (dock.hidden === show) { dock.hidden = !show; document.documentElement.classList.toggle('docked', show); }
    updateConsoleFab();
    if (!show || !hud.dirty || now - hud.at < 160) return;
    hud.dirty = false; hud.at = now;
    const run = S.nodes.get('HUD.run');
    // The text: prompt tokens quiet, written tokens shaded by how unsure the model was.
    const box = $('dk-text'); box.textContent = '';
    let gen = 0, stageEl = null;
    for (const i of hall.ang.keys()) {
      const n = S.nodes.get('t' + i); if (!n) continue;
      const prompt = n.c === '#96beff';
      const p = run && run.v && run.t && i >= run.t.token ? run.v[i - run.t.token] : (n.v && n.v.length ? n.v[0] : null);
      const sp = el('span', 'tk' + (prompt ? ' pr' : ''), n.l || '·');
      if (!prompt) { gen++; if (p != null) { const u = Math.max(0, Math.min(1, 1 - p)); sp.style.background = 'rgba(' + (S.lightTheme ? '214,72,40,' : '255,110,70,') + (0.08 + 0.62 * u).toFixed(2) + ')'; sp.dataset.p = Math.round(p * 100) + '%'; } }
      if (i === hall.stage) { sp.classList.add('on'); stageEl = sp; }
      sp.title = n.d || ''; sp.onclick = () => { S.feedbackFrom = performance.now(); send({ t: 'select', id: 'tk' + Date.now(), token: i }); S.selected = n.id; describe(n); S.labelsDirty = true; };
      box.appendChild(sp);
    }
    if (stageEl && stageEl.offsetTop + stageEl.offsetHeight > box.scrollTop + box.clientHeight) box.scrollTop = stageEl.offsetTop;
    $('dk-meta').textContent = gen + ' / ' + hall.ang.size + ' ' + T('tokens') + ' · ' + hall.layers + ' ' + T('layers') + (S.state.busy ? ' · ' + T('Running') : '');
    const sc = $('dk-scrub');
    if (S.timeline && S.timeline.count > 1) { sc.hidden = false; sc.max = S.timeline.count - 1; if (document.activeElement !== sc) sc.value = Math.max(0, (S.timeline.position | 0) - 1); } else sc.hidden = true;
    // Interventions in effect and the answer before / after.
    const cmp = S.nodes.get('P.compare'), df = $('dk-diff');
    df.hidden = !cmp; df.textContent = '';
    if (cmp) {
      for (const line of (cmp.d || '').split(' · ')) df.appendChild(el('div', /^(before:|after:)/.test(line) || line.startsWith(T('before:')) || line.startsWith(T('after:')) ? 'ba' : 'iv', line));
      const b = el('button', 'small', T('Clear interventions')); b.onclick = () => intervene({ clear: true }); df.appendChild(b);
    }
    // Next token: top-k with names.
    const lg = S.nodes.get('P.logits'), tk = $('dk-topk'); tk.textContent = '';
    if (lg && lg.v) {
      const names = (lg.d || '').split(' · ');
      lg.v.slice(0, 7).forEach((p, k) => {
        const row = el('div', 'kb'); const nm = (names[k] || '').replace(/\s+\S+%$/, '');
        row.appendChild(el('span', 'nm', nm)); const tr = el('span', 'trk'); const fill = el('i'); fill.style.width = Math.max(1, p * 100).toFixed(1) + '%'; tr.appendChild(fill); row.appendChild(tr);
        row.appendChild(el('span', 'pc', (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%')); tk.appendChild(row);
      });
    }
    // The guess after every layer.
    const lr = $('dk-lensrow'); lr.textContent = '';
    const final = lg && lg.d ? (lg.d.split(' · ')[0] || '').replace(/\s+\S+%$/, '') : '';
    for (let i = 0; i <= hall.layers; i++) {
      const n = S.nodes.get('LT' + i); if (!n) continue;
      const parts = (n.l || '').split(' · '), word = (parts.slice(1).join(' · ') || '').replace(/\s+\S+%$/, ''), p = n.v && n.v.length ? n.v[0] : 0;
      const c = el('span', 'ln' + (final && '“' + word + '”' === final ? ' hit' : '') + (S.state.layer === i - 1 ? ' on' : ''));
      c.style.background = 'rgba(' + (S.lightTheme ? '30,110,200,' : '80,160,255,') + (0.06 + 0.6 * p).toFixed(2) + ')';
      c.appendChild(el('b', null, parts[0] || '')); c.appendChild(document.createTextNode(' ' + word + ' ')); c.appendChild(el('small', null, Math.round(p * 100) + '%'));
      c.title = n.d || ''; c.onclick = () => { S.feedbackFrom = performance.now(); const L = S.nodes.get(i ? 'L' + (i - 1) : 'embed'); if (L) choose({ node: L }); };
      lr.appendChild(c);
    }
    // Heads map: layers (bottom = first) × heads.
    const METRIC = ['P.heads', 'P.dla', 'P.headout']; let mi = hud.metric == null ? (S.colourBy === 'dla' ? 1 : 0) : hud.metric; if (!S.nodes.get(METRIC[mi])) mi = 0;
    const hm = S.nodes.get(METRIC[mi]), dla = mi === 1 && hm, cv = $('dk-map'), g = cv.getContext('2d');
    g.clearRect(0, 0, cv.width, cv.height); hud.src = null;
    if (hm && hm.v && hm.g) {
      const [rows, cols] = hm.g; hud.rows = rows; hud.cols = cols; hud.src = hm; hud.dla = !!dla;
      let m = 1e-9; for (const x of hm.v) m = Math.max(m, Math.abs(x));
      const cw = cv.width / cols, ch = cv.height / rows;
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const x = hm.v[r * cols + c] || 0, t = x / m;
        g.fillStyle = dla ? (t >= 0 ? 'rgba(255,150,60,' + Math.abs(t).toFixed(2) + ')' : 'rgba(70,150,255,' + Math.abs(t).toFixed(2) + ')') : heatColor(Math.max(0, t) * 0.92);
        g.fillRect(c * cw, cv.height - (r + 1) * ch, Math.ceil(cw) - 0.5, Math.ceil(ch) - 0.5);
      }
      const sel = S.nodes.get(S.selected);
      if (sel && sel.k === 'head' && sel.t) { g.strokeStyle = S.lightTheme ? '#000' : '#fff'; g.lineWidth = 2; g.strokeRect(sel.t.head * cw, cv.height - (sel.t.layer + 1) * ch, cw, ch); }
      $('dk-htitle').textContent = (hm.l || T('Heads')).split(':')[0].split('(')[0].trim() + ' ▾';
    }
  }
  function hudHead(e) {
    if (!hud.src) return null;
    const cv = $('dk-map'), r = cv.getBoundingClientRect(), c = Math.floor((e.clientX - r.left) / r.width * hud.cols), l = hud.rows - 1 - Math.floor((e.clientY - r.top) / r.height * hud.rows);
    if (c < 0 || c >= hud.cols || l < 0 || l >= hud.rows) return null;
    return { l, h: c, v: hud.src.v[l * hud.cols + c] || 0 };
  }
  function hudInit() {
    const cv = $('dk-map'); if (!cv) return;
    cv.addEventListener('pointermove', (e) => { const h = hudHead(e); $('dk-hinfo').textContent = h ? 'L' + h.l + ' H' + h.h + ' · ' + (hud.dla ? (h.v >= 0 ? '+' : '') + h.v.toFixed(3) : h.v <= 1 ? Math.round(h.v * 100) + '%' : h.v.toFixed(2)) : ''; const n = h && S.nodes.get('H' + h.l + '.' + h.h); if (n && S.hover !== n.id) { S.hover = n.id; S.labelsDirty = true; } });
    cv.addEventListener('pointerleave', () => { $('dk-hinfo').textContent = ''; });
    cv.addEventListener('click', (e) => { const h = hudHead(e), n = h && S.nodes.get('H' + h.l + '.' + h.h); if (n) { S.feedbackFrom = performance.now(); choose({ node: n }); hud.dirty = true; } });
    $('dk-scrub').addEventListener('input', (e) => { S.feedbackFrom = performance.now(); send({ t: 'select', id: 'sc' + Date.now(), token: +e.target.value }); });
    $('dk-htitle').style.cursor = 'pointer'; $('dk-htitle').onclick = () => { hud.metric = ((hud.metric || 0) + 1) % 3; hud.dirty = true; };
    for (const b of document.querySelectorAll('#dk-path button')) b.onclick = () => { S.feedbackFrom = performance.now(); const w = b.dataset.go; if (w === 'first') goInside(0); else if (w === 'last') goInside(hall.layers - 1); else visit(w); };
    $('dk-find').addEventListener('keydown', (e) => { if (e.key !== 'Enter') return; const c = cloudFind(e.target.value); if (c) { S.cloudSel = c; describe(c); flyTo(c.p, 0.45); orbit.pitch = 0.2; labels.key = ''; S.labelsDirty = true; } else toast('—'); });
    $('dk-prompt').addEventListener('input', (e) => tkType(e.target.value));
    const f = $('dk-form');
    f.addEventListener('submit', (e) => { e.preventDefault(); const v = $('dk-prompt').value.trim(); if (v) runPrompt(v); });
  }
  // What can be done to the chosen part, right where its values are shown.
  function selActions(n) {
    const box = $('info-actions'); if (!box) return; box.textContent = '';
    if (S.selected && S.selected === n.id) box.appendChild(el('span', 'muted', T('selected') + ': ' + partTitle(n)));
    const add = (label, fn, cls) => { const b = el('button', 'small' + (cls ? ' ' + cls : ''), T(label)); b.onclick = () => { S.feedbackFrom = performance.now(); fn(); }; box.appendChild(b); };
    const t = n.t || {};
    if (n.k === 'head') { add('Silence (re-run)', silenceSel, 'primary'); add('Head ×0.5 (re-run)', () => steerSel(0.5)); add('Head ×2 (re-run)', () => steerSel(2)); }
    else if (n.k === 'layer') { add('Silence (re-run)', silenceSel, 'primary'); add('Go inside', () => goInside(t.layer)); }
    else if (n.k === 'neuron') { add('Neuron +10 (re-run)', () => steerSel(10), 'primary'); add('Neuron −10 (re-run)', () => steerSel(-10)); }
    else if (n.k === 'field' && /^F/.test(n.id)) add('Silence (re-run)', silenceSel, 'primary');
    else if (n.k === 'stream' || n.k === 'token') add('Ride the token', rideToken);
    add('Isolate', isolateSelected); add('Hide', hideSelected);
    if (S.undo.length) add('Undo', undo);
    if (S.nodes.has('P.compare')) add('Clear interventions', () => intervene({ clear: true }));
  }
  function partTitle(n) {
    let m;
    if ((m = /^st(\d+)\.(\d+)$/.exec(n.id))) { const t = S.nodes.get('t' + m[1]); return T('token') + ' ' + m[1] + (t && t.l ? ' “' + t.l + '”' : '') + ' · ' + (+m[2] ? 'L' + (+m[2] - 1) : T('embedding')); }
    return n.l || (n.d ? n.d.split(' · ')[0] : n.id);
  }

  // ------------------------------------------------------------------------------------------
  // Round seven: the tokenization and embedding spaces, in the same world as the hall. On the
  // ground outside the ring every token's characters stand at the rim and merge inward (BPE
  // order, real ranks) until they are the token at the foot of its column. Below the floor is
  // the embedding space: the whole vocabulary on the embedding table's main directions (node
  // `EMB`, one point per token id), each prompt token's own place with a line up to its column,
  // the nearest neighbours of the token on stage, and that token's residual stream after every
  // layer drawn as a path through the same space. `visit` flies along the pipeline
  // (text → tokens → embedding → a layer → the output).

  const GAL = { y: -3.0, s: 0.6 };
  const galP = (g) => [g[0] * GAL.s, GAL.y + g[2] * GAL.s, g[1] * GAL.s];
  const cloud = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, pos: null, ids: null, texts: [], src: null, key: '' };
  })();
  // The cloud is rebuilt only when the app sends a new vocabulary (or the theme changes). Points
  // are stored in a shuffled order, so drawing a prefix is an even sample (level of detail).
  function cloudBuild() {
    const n = hall.on ? S.nodes.get('EMB') : null;
    if (!n || !n.v) { cloud.n = 0; cloud.src = null; return; }
    const U = emb.proj === 'umap' && emb.umap ? emb.umap : null, sel = emb.sel;
    const key = (S.lightTheme ? 'L' : 'D') + emb.ver + emb.proj;
    if (cloud.src === n.v && cloud.key === key) return;
    cloud.src = n.v; cloud.key = key;
    const N = U ? U.ids.length : Math.floor(n.v.length / 3), v = U ? U.xyz : n.v, out = new Float32Array(N * 9), pos = new Float32Array(N * 3), ids = new Uint32Array(N);
    cloud.texts = (n.d || '').split('\u0001');
    const step = 2654435761 % N || 1; let g = 1; { let a = step, b = N; while (b) { [a, b] = [b, a % b]; } g = a; }
    const stride = g === 1 ? step : 1;
    for (let k = 0, i = 0; k < N; k++, i = (i + stride) % N) {
      const x = v[i * 3], y = v[i * 3 + 1], z = v[i * 3 + 2], o = k * 9;
      const p0 = x * GAL.s, p1 = GAL.y + z * GAL.s, p2 = y * GAL.s;
      // Hue from the direction off the centre (the nebulae), brightness from how far out.
      const h = (Math.atan2(y, x) / TAU + 1) % 1, r = Math.min(1, Math.hypot(x, y, z) / 3.5), l = S.lightTheme ? 0.42 - 0.12 * r : 0.55 + 0.25 * r;
      const f = (t) => { t = (t + 1) % 1; return t < 1 / 6 ? t * 6 : t < 0.5 ? 1 : t < 2 / 3 ? (2 / 3 - t) * 6 : 0; };
      const sat = 0.75, q = l < 0.5 ? l * (1 + sat) : l + sat - l * sat, pp = 2 * l - q;
      out[o] = p0; out[o + 1] = p1; out[o + 2] = p2;
      out[o + 3] = pp + (q - pp) * f(h + 1 / 3); out[o + 4] = pp + (q - pp) * f(h); out[o + 5] = pp + (q - pp) * f(h - 1 / 3);
      out[o + 6] = S.lightTheme ? 0.8 : 0.75; out[o + 7] = (0.0085 + 0.006 * ((i * 2654435761 >>> 0) % 97) / 97) * (U ? 2.2 : 1); out[o + 8] = 0;
      const tid = U ? U.ids[i] : i;
      if (sel && sel.has(tid)) { out[o + 3] = 1; out[o + 4] = 0.93; out[o + 5] = 0.55; out[o + 6] = 1; out[o + 7] *= 1.9; } else if (sel) out[o + 6] *= 0.45;
      pos[k * 3] = p0; pos[k * 3 + 1] = p1; pos[k * 3 + 2] = p2; ids[k] = tid;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, cloud.b); gl.bufferData(gl.ARRAY_BUFFER, out, gl.STATIC_DRAW);
    cloud.n = N; cloud.pos = pos; cloud.ids = ids;
  }
  function cloudDraw(proj, view, model) {
    if (!cloud.n || cloud.hide) return;
    gl.useProgram(pointProg.p);
    gl.uniformMatrix4fv(pointProg.u.uProj, false, proj); gl.uniformMatrix4fv(pointProg.u.uView, false, view); gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
    gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, (S.session ? 900 : canvas.height) * 0.5 * modelScale()); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
    gl.bindVertexArray(cloud.vao);
    // A headset far from the galaxy draws a third of it; close up (or on the page) all of it.
    gl.drawArrays(gl.POINTS, 0, S.session && place.scale < 3 ? Math.floor(cloud.n / 3) : cloud.n);
  }
  // The vocabulary point nearest a ray (model space), or null.
  function cloudPick(o, d) {
    if (!cloud.n) return null;
    const inv = M.invert(modelMatrix()); const oo = M.point(inv, o), dd = M.dir(inv, d); const dl = len(dd), d0 = dd[0] / dl, d1 = dd[1] / dl, d2 = dd[2] / dl;
    const P = cloud.pos; let best = -1, bd = 0.004;
    for (let i = 0, n = cloud.n; i < n; i++) {
      const v0 = P[i * 3] - oo[0], v1 = P[i * 3 + 1] - oo[1], v2 = P[i * 3 + 2] - oo[2], t = v0 * d0 + v1 * d1 + v2 * d2; if (t <= 0.02) continue;
      const q0 = v0 - d0 * t, q1 = v1 - d1 * t, q2 = v2 - d2 * t, dist = Math.sqrt(q0 * q0 + q1 * q1 + q2 * q2) / t;
      if (dist < bd) { bd = dist; best = i; }
    }
    return best < 0 ? null : cloudNode(best);
  }
  function cloudNode(k) { const id = cloud.ids[k]; return { id: 'EMB#' + id, k: 'cloud', vocab: id, p: [cloud.pos[k * 3], cloud.pos[k * 3 + 1], cloud.pos[k * 3 + 2]], s: 0.006, l: '“' + (cloud.texts[id] || '') + '”', d: T('token id') + ' #' + id + ' · ' + T('Embedding space') }; }
  function cloudPick2d(x, y) {
    const cam = camera2d(), r = canvas.getBoundingClientRect();
    const nx = ((x - r.left) / r.width) * 2 - 1, ny = 1 - ((y - r.top) / r.height) * 2, th = Math.tan(0.5), aspect = r.width / r.height;
    return cloudPick(cam.eye, [cam.fw[0] + (cam.rt[0] * nx * aspect + cam.up[0] * ny) * th, cam.fw[1] + (cam.rt[1] * nx * aspect + cam.up[1] * ny) * th, cam.fw[2] + (cam.rt[2] * nx * aspect + cam.up[2] * ny) * th]);
  }
  // Any token of the vocabulary by its text: exact first, then starts-with, then contains.
  function cloudFind(q) {
    q = q.trim(); if (!q || !cloud.n) return null;
    const t = cloud.texts, alt = '␣' + q; let hit = -1, rank = 9;
    for (let i = 0; i < t.length && rank > 0; i++) { const s = t[i]; const r = s === q || s === alt ? 0 : s.startsWith(q) || s.startsWith(alt) ? 1 : s.includes(q) ? 2 : 9; if (r < rank) { rank = r; hit = i; } }
    if (hit < 0) return null;
    for (let k = 0; k < cloud.n; k++) if (cloud.ids[k] === hit) return cloudNode(k);
    return null;
  }
  // Fly along the pipeline. In a headset the place comes to you (scale 8, at arm's length).
  function visit(where) {
    if (!hall.on) return;
    const sa = hall.stageAng, R = hall.R; let p, dist, pitch, yaw = Math.atan2(Math.cos(sa), Math.sin(sa));
    if (where === 'tokens') { p = hallP(sa - 0.25, R + 0.3, hall.Y(0) - 0.11); dist = 0.6; pitch = 1.0; }
    else if (where === 'embedding') { const e = S.nodes.get('es' + hall.stage); p = e ? e.p.slice() : [0, GAL.y, 0]; dist = e ? 1.1 : 3.4; pitch = 0.25; }
    else if (where === 'space') { p = [0, GAL.y, 0]; dist = 4.2; pitch = 0.3; }
    else if (where === 'output') { p = hallP(sa, R, hall.top); dist = 0.8; pitch = 0.2; }
    else { popOut(); return; }
    inside.on = false; inside.ride = null; S.dirty = true;
    if (S.session) { place.scale = 8; place.yaw = 0; place.pos = [-p[0] * 8, -p[1] * 8 + 1.2, -p[2] * 8 - 0.9]; }
    else { flyTo(p, dist); orbit.pitch = pitch; orbit.yaw = yaw; cam.vy = 0; cam.vp = 0; }
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: rooms. Every scene that is not the text hall is a room you can stand in: the
  // family halls the app lays out (`xr/halls.rs`: nave = image transformers and convolutional
  // networks, river = speech, descent = diffusion, lift = graph networks), the 3-D world, the
  // tokenization and embedding spaces, and every other view that builds a scene. The page adds
  // what is the same for all of them: where to stand (walk in at human scale, 2-D and headset),
  // a console with the room's readouts (`P.…` nodes), its stages (click = walk there), the
  // picture a vision model was shown (click a patch = ask that patch) and the view's own
  // actions as live controls (typing re-tokenizes, sliders reshape the sampler landscape).

  const room = { kind: '', dirty: true, at: 0, sig: '', csig: '', ssig: '', vals: {}, timers: {}, scale: 4, fitKey: '' };
  const NAVES = { nave: 1, river: 1, descent: 1, lift: 1, building: 1, formulas: 1, agents: 1 };
  function roomKind() {
    if (hall.on) return 'hall';
    if (!S.nodes.size || S.style === 'points') return '';
    if (NAVES[S.style]) return S.style;
    if (S.source === '3-D world') return 'world';
    if (S.source === 'Tokenization space') return 'tok';
    if (S.source === 'Embedding space') return 'emb';
    return 'room';
  }
  function roomBox() {
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (const n of S.nodes.values()) {
      if ((n.k === 'panel' && n.id.charCodeAt(1) === 46) || n.id.charCodeAt(0) === 126 || /^S\d+\.[LTP]/.test(n.id)) continue;
      for (let k = 0; k < 3; k++) { const e = n.b ? n.b[k] : (n.s || 0); if (n.p[k] - e < lo[k]) lo[k] = n.p[k] - e; if (n.p[k] + e > hi[k]) hi[k] = n.p[k] + e; }
    }
    if (lo[0] > hi[0]) return { lo: [-1, 0, -1], hi: [1, 1, 1] };
    return { lo, hi };
  }
  // The stops along a room: bays of a nave, landings of the descent, terraces, floors, regions.
  function roomStages() {
    const k = room.kind, out = [];
    const re = k === 'nave' || k === 'descent' || k === 'formulas' || k === 'agents' ? /^S(\d+)$/ : k === 'world' ? /^sign:/ : /^L(\d+)$/;
    for (const n of S.nodes.values()) if (re.test(n.id) && !n.hid) out.push(n);
    if (k === 'world') out.sort((a, b) => b.p[2] - a.p[2]); else out.sort((a, b) => (+a.id.slice(1)) - (+b.id.slice(1)));
    return out;
  }
  // Where a person stands to be at `n` (or at the entrance): feet in model space, eye height and
  // the scale that makes the room human-sized in a headset.
  function roomStand(n) {
    const k = room.kind, b = roomBox();
    const span = Math.max(0.3, b.hi[0] - b.lo[0], b.hi[2] - b.lo[2]);
    const sc = room.scale = k === 'lift' || k === 'building' ? 3 : NAVES[k] || k === 'world' ? 4 : Math.max(1.5, Math.min(30, 9 / span));
    const eye = 1.6 / sc; let p, floor = b.lo[1], yaw = 0;
    const s0 = S.nodes.get('S0'), s1 = S.nodes.get('S1'), dz = s0 && s1 ? Math.abs(s0.p[2] - s1.p[2]) : 0.3;
    if (k === 'nave' || k === 'descent') {
      p = n ? [0, 0, n.p[2] + dz * 0.55] : [0, 0, 0.14];
      if (k === 'descent') floor = (n || s0 || { p: [0, b.lo[1], 0] }).p[1] - 0.02;
    } else if (k === 'river') {
      p = [0, 0, n ? orbit.target[2] : 0.2];
    } else if (k === 'lift' || k === 'building') {
      p = [0, 0, b.hi[2] + 0.3]; if (n) floor = n.p[1] - eye * 0.6;
    } else if (k === 'world') {
      // The walk runs down −z along x = 0; a region's sign stands beside it.
      p = [0, 0, n ? n.p[2] + 0.85 : b.hi[2] + 0.5];
    } else if (n) {
      p = [n.p[0], 0, n.p[2] + 2.2 / sc];
    } else p = [(b.lo[0] + b.hi[0]) / 2, 0, b.hi[2] + 1.5 / sc];
    return { p: [p[0], floor, p[2]], eye, sc, yaw };
  }
  function roomWalk(n) {
    const s = roomStand(n); inside.on = true; inside.ride = null; S.dirty = true;
    if (S.session) { place.scale = s.sc; place.yaw = 0; place.pos = [-s.p[0] * s.sc, -s.p[1] * s.sc, -s.p[2] * s.sc]; }
    else { flyTo([s.p[0], s.p[1] + s.eye, s.p[2]], 0.0002); orbit.yaw = s.yaw; orbit.pitch = -0.1; cam.vy = 0; cam.vp = 0; }
  }
  function roomOverview() { popOut(); if (!S.session) { roomFit(); } }
  function roomFit() {
    const b = roomBox(), c = [0, 1, 2].map((k) => (b.lo[k] + b.hi[k]) / 2), e = Math.max(b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], (b.hi[2] - b.lo[2]) * 0.8, 0.4);
    orbit.target = c; cam.fly = null; cam.dist = 0;
    orbit.dist = e * 1.25 * Math.max(1, 0.9 * canvas.clientHeight / Math.max(1, canvas.clientWidth) * 1.6);
    if (NAVES[room.kind] || room.kind === 'world') { const up = room.kind === 'lift' || room.kind === 'building'; orbit.yaw = up ? 0.5 : 0.95; orbit.pitch = up ? 0.3 : 0.42; }
  }
  // Windows and pictures stand in the room (they do not turn to face you): which way a panel
  // of a hall is fixed, as the quad's half extents along its width and height.
  function wallOf(n) {
    if (!NAVES[S.style] || !n.b) return null;
    const id = n.id, c = id.charCodeAt(0), d = id.charCodeAt(1);
    if (id === 'IMG.r') return { u: [n.b[0], 0, 0], v: [0, n.b[1], 0] };
    if (!(d >= 48 && d <= 57) || !(c === 65 || c === 67 || c === 88)) return null;   // A C X + a digit
    if (S.style === 'descent' && c === 67) return { u: [n.b[0], 0, 0], v: [0, n.b[1], 0] };
    return { u: [0, 0, n.p[0] < 0 ? -n.b[0] : n.b[0]], v: [0, n.b[1], 0] };
  }
  const gcv = document.createElement('canvas'), gctx = gcv.getContext('2d');
  // A value grid as a texture of its own cells (no title, no frame): heat for maps, colour for
  // the picture (`IMG.r` with `IMG.g`, `IMG.b`).
  function gridImage(n) {
    const rows = n.g[0], cols = n.g[1], v = n.v; gcv.width = cols; gcv.height = rows;
    const im = gctx.createImageData(cols, rows), d = im.data, N = rows * cols;
    if (n.id === 'IMG.r') {
      const g = (S.nodes.get('IMG.g') || n).v, b = (S.nodes.get('IMG.b') || n).v;
      for (let i = 0; i < N; i++) { d[i * 4] = v[i] * 255; d[i * 4 + 1] = (g[i] || 0) * 255; d[i * 4 + 2] = (b[i] || 0) * 255; d[i * 4 + 3] = 255; }
    } else {
      let lo = Infinity, hi = -Infinity; for (let i = 0; i < N; i++) { const x = v[i]; if (x < lo) lo = x; if (x > hi) hi = x; }
      const span = hi - lo || 1, light = S.lightTheme;
      for (let i = 0; i < N; i++) {
        const t = (v[i] - lo) / span;
        if (light) { d[i * 4] = 255 - 60 * t * t; d[i * 4 + 1] = 252 - 190 * t; d[i * 4 + 2] = 245 - 230 * Math.min(1, t * 1.6); }
        else { d[i * 4] = 255 * Math.min(1, 1.6 * t) + 14; d[i * 4 + 1] = 255 * Math.max(0, Math.min(1, 2 * t - 0.4)) + 18; d[i * 4 + 2] = Math.min(255, 255 * Math.max(0, 0.6 - t) * 0.7 + 255 * Math.max(0, t - 0.85) * 3 + 26); }
        d[i * 4 + 3] = 255;
      }
    }
    gctx.putImageData(im, 0, 0);
    return gcv;
  }
  function gridTexture(n) {
    const v = n.v, key = 'G' + (S.lightTheme ? 'L' : 'D') + v.length + ':' + v[0] + ',' + v[v.length >> 1] + ',' + v[v.length - 1] + (n.id === 'IMG.r' ? ((S.nodes.get('IMG.g') || n).v[v.length >> 1]) : '');
    let e = texCache.get(n.id);
    if (e && e.key === key) { e.used = performance.now(); return e.tex; }
    if (!e) { e = { tex: gl.createTexture() }; texCache.set(n.id, e); }
    gl.bindTexture(gl.TEXTURE_2D, e.tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, gridImage(n));
    const f = n.id === 'IMG.r' ? gl.LINEAR : gl.NEAREST;
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    e.key = key; e.used = performance.now();
    return e.tex;
  }

  // The console. Built from what the scene and the state carry, so a new room needs no new code.
  const LIVE = /\.(tokenize|sample|slide|look|options|frame|find)$/;
  function roomCall(name, args, quiet) {
    S.pendingCalls++; S.feedbackFrom = performance.now();
    send({ t: 'call', id: 'r' + Date.now() + Math.random().toString(16).slice(2, 6), name, args: args || {} });
    if (!quiet) toast(T('Sent') + ': ' + name.replace(/^view\./, ''));
  }
  function stripPct(s) { return (s || '').replace(/\s+[\d.]+%$/, ''); }
  function namedBars(box, n, max) {
    const names = (n.d || '').split(' · '); let top = 1e-9; for (const x of n.v) top = Math.max(top, Math.abs(x));
    const share = top <= 1.0001;
    n.v.slice(0, max).forEach((p, k) => {
      const row = el('div', 'kb'); row.appendChild(el('span', 'nm', stripPct(names[k]).replace(/\s+\d+$/, '') || String(k)));
      const tr = el('span', 'trk'), fill = el('i'); fill.style.width = Math.max(1, Math.abs(p) / (share ? 1 : top) * 100).toFixed(1) + '%'; tr.appendChild(fill); row.appendChild(tr);
      row.appendChild(el('span', 'pc', share ? (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%' : fmt(p))); box.appendChild(row);
    });
  }
  function roomControls(box) {
    box.textContent = '';
    const acts = (S.state.actions || []).filter((a) => !/\.(scene|read|status|stats)$/.test(a.name) && !a.read_only && (a.params || []).length <= 7);
    // What you are most likely to turn first: the live ones, then the ones that take a prompt.
    acts.sort((a, b) => (LIVE.test(b.name) - LIVE.test(a.name)) || ((b.params || []).some((p) => p.name === 'prompt' || p.name === 'text') - (a.params || []).some((p) => p.name === 'prompt' || p.name === 'text')));
    for (const a of acts.slice(0, 8)) {
      const live = LIVE.test(a.name), row = el('form', 'act'), fields = [];
      const args = () => {
        const o = {};
        for (const [p, inp] of fields) {
          const key = a.name + '.' + p.name;
          if (inp.type === 'checkbox') { room.vals[key] = inp.checked; if (inp.dataset.touched || inp.checked) o[p.name] = inp.checked; continue; }
          let v = inp.value; room.vals[key] = v;
          if (v === '' || v == null) continue;
          if (p.type === 'number' || p.type === 'integer') { v = +v; if (!isFinite(v)) continue; }
          else if (p.type === 'array') v = String(v).split(/[|\n,]/).map((s) => s.trim()).filter(Boolean);
          o[p.name] = v;
        }
        return o;
      };
      const fire = (quiet) => { const o = args(); for (const p of a.params || []) if (p.required && o[p.name] == null) return; roomCall(a.name, o, quiet); };
      const later = () => { clearTimeout(room.timers[a.name]); room.timers[a.name] = setTimeout(() => fire(true), 130); };
      const b = el('button', 'small' + (live ? '' : ' primary'), a.label); b.type = 'submit'; row.appendChild(b);
      for (const p of a.params || []) {
        const key = a.name + '.' + p.name, saved = room.vals[key]; let inp;
        let lo = p.minimum, hi = p.maximum; const m = /(-?\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)/.exec(p.hint || '');
        if (lo == null && hi == null && m && (p.type === 'number' || p.type === 'integer')) { lo = +m[1]; hi = +m[2]; if (/0\s*=\s*off/.test(p.hint)) lo = 0; }
        if (p.enum) { inp = el('select'); for (const c of p.enum) { const o = el('option', null, T(c)); o.value = c; inp.appendChild(o); } if (saved != null) inp.value = saved; }
        else if (p.type === 'boolean') { inp = el('input'); inp.type = 'checkbox'; inp.checked = !!saved; inp.addEventListener('change', () => { inp.dataset.touched = '1'; }); }
        else if ((p.type === 'number' || p.type === 'integer') && lo != null && hi != null) {
          inp = el('input'); inp.type = 'range'; inp.min = lo; inp.max = hi; inp.step = p.type === 'integer' ? 1 : (hi - lo) / 200;
          inp.value = saved != null ? saved : p.name === 'temperature' ? 1 : p.name === 'top_p' ? 1 : p.name === 'top_k' ? 0 : (lo + hi) / 2;
        } else { inp = el('input'); inp.type = p.type === 'number' || p.type === 'integer' ? 'number' : 'text'; inp.value = saved != null ? saved : ((p.name === 'prompt' || p.name === 'text') && S.lastPrompt) || ''; inp.placeholder = T(p.name); if (p.type !== 'number' && p.type !== 'integer') inp.className = 'wide'; }
        inp.setAttribute('aria-label', T(p.name)); inp.title = p.hint || p.name;
        const lab = el('label', inp.type === 'range' || inp.type === 'checkbox' || p.enum ? 'lab' : 'lab grow'); lab.appendChild(el('span', null, T(p.name)));
        lab.appendChild(inp);
        if (inp.type === 'range') { const out = el('output', null, (+inp.value).toFixed(p.type === 'integer' ? 0 : 2)); inp.addEventListener('input', () => { out.textContent = (+inp.value).toFixed(p.type === 'integer' ? 0 : 2); }); lab.appendChild(out); }
        if (p.name === 'prompt' || p.name === 'text') inp.addEventListener('input', () => tkType(inp.value));
        if (live) inp.addEventListener(inp.type === 'checkbox' || p.enum ? 'change' : 'input', later);
        if (/\.sample$/.test(a.name)) inp.addEventListener('input', () => samplerLocal(args()));
        row.appendChild(lab); fields.push([p, inp]);
      }
      row.addEventListener('submit', (e) => { e.preventDefault(); const pr = fields.find(([p]) => p.name === 'prompt'); if (pr && pr[1].value) { S.lastPrompt = pr[1].value; store.set('modeldive.prompt', S.lastPrompt); } fire(false); });
      box.appendChild(row);
    }
    if (!acts.length) box.appendChild(el('div', 'muted', T('This view has no prompt to run')));
  }
  function roomHud(now) {
    const dock = $('rdock'); if (!dock) return;
    const kind = roomKind();
    if (kind !== room.kind) { room.kind = kind; room.dirty = true; room.ssig = ''; }
    const available = !!kind && kind !== 'hall' && !S.session && S.connected;
    const show = available && S.consoleOpen;
    if (dock.hidden === show) { dock.hidden = !show; document.documentElement.classList.toggle('docked', show || !$('dock').hidden); room.dirty = true; }
    updateConsoleFab();
    if (!show || !room.dirty || now - room.at < 180) return;
    room.dirty = false; room.at = now;
    $('rd-title').textContent = S.title || T(S.source);
    $('rd-meta').textContent = S.nodes.size.toLocaleString() + ' ' + T('parts') + (S.state.busy ? ' · ' + T('Running') : '');
    $('rd-walk').textContent = T(inside.on ? 'Overview' : 'Walk in');
    // Stops.
    const stages = roomStages(), strip = $('rd-stages'), ssig = stages.map((n) => n.id + (n.l || '')).join('|') + '/' + S.state.layer + '/' + (S.timeline ? S.timeline.position : '');
    if (ssig !== room.ssig) {
      room.ssig = ssig; strip.textContent = '';
      const thin = Math.ceil(stages.length / 40);
      stages.forEach((n, i) => {
        if (i % thin) return;
        const lit = n.t && ((n.t.layer != null && n.t.layer === S.state.layer) || (room.kind === 'descent' && S.timeline && n.t.token === S.timeline.position));
        const b = el('button', lit ? 'on' : '', room.kind === 'world' ? (n.l || n.id.slice(5)) : (n.l || n.id).split(' · ')[0].slice(0, 16));
        b.title = (n.l || '') + (n.d ? '\n' + n.d : ''); b.onclick = () => { choose({ node: n }); roomWalk(n); room.dirty = true; };
        strip.appendChild(b);
      });
    }
    // The picture and the answer.
    const pic = S.nodes.get('IMG.r'), pc = $('rd-pic');
    pc.hidden = !(pic && pic.v && pic.g);
    if (!pc.hidden) { const im = gridImage(pic); pc.width = im.width * 4; pc.height = im.height * 4; const g = pc.getContext('2d'); g.imageSmoothingEnabled = true; g.drawImage(im, 0, 0, pc.width, pc.height); }
    const ans = S.nodes.get('P.classes') || S.nodes.get('P.labels'), ab = $('rd-answer'); ab.textContent = '';
    const txt = S.nodes.get('P.text') || S.nodes.get('out');
    if (txt && (txt.d || txt.l)) { const t = el('div', 'heard', txt.id === 'out' ? txt.l : txt.d); ab.appendChild(t); }
    if (ans && ans.v) { ab.appendChild(el('h2', null, ans.l || '')); namedBars(ab, ans, 6); }
    $('rd-now').hidden = pc.hidden && !ab.childNodes.length;
    // Readouts: every panel the room has, drawn from its real values.
    const cards = $('rd-cards'), ps = [...S.nodes.values()].filter((n) => n.k === 'panel' && n.id.charCodeAt(0) === 80 && n.id.charCodeAt(1) === 46 && n.v && n.v.length && n !== ans && n.id !== 'P.text').slice(0, 10);
    const csig = ps.map((n) => n.id).join('|');
    if (csig !== room.csig) { room.csig = csig; cards.textContent = ''; for (const n of ps) { const c = el('canvas'); c.width = 420; c.height = 300; c.dataset.id = n.id; c.onclick = () => { const m = S.nodes.get(c.dataset.id); if (m) { choose({ node: m }); if (!inside.on) flyTo(m.p, Math.max(0.5, orbit.dist * 0.5)); } }; cards.appendChild(c); } }
    for (const c of cards.children) { const n = S.nodes.get(c.dataset.id); if (n) paintChart(c.getContext('2d'), n, 0, 0, 420, 300, true); }
    cards.hidden = !ps.length;
    // Whatever is there shares the whole width.
    { const nw = $('rd-now'), ct = $('rd-ctl'); nw.style.gridColumn = '1'; cards.style.gridColumn = nw.hidden ? '1 / 3' : '2'; ct.style.gridColumn = nw.hidden && cards.hidden ? '1 / -1' : cards.hidden ? '2 / -1' : '3'; }
    // Controls: rebuilt only when the view's actions change (typing must not lose the caret).
    const sig = (S.state.view || '') + '|' + (S.state.actions || []).map((a) => a.name + (a.params || []).length).join(',');
    if (sig !== room.sig) { room.sig = sig; roomControls($('rd-ctl')); }
    const sc = $('rd-scrub');
    if (S.timeline && S.timeline.count > 1) { sc.hidden = false; sc.max = S.timeline.count - 1; if (document.activeElement !== sc) sc.value = S.timeline.position | 0; } else sc.hidden = true;
  }
  function roomInit() {
    const dock = $('rdock'); if (!dock) return;
    $('rd-walk').onclick = () => { if (inside.on) roomOverview(); else roomWalk(null); room.dirty = true; };
    $('rd-scrub').addEventListener('input', (e) => { S.feedbackFrom = performance.now(); send({ t: 'select', id: 'sc' + Date.now(), token: +e.target.value }); });
    // A click on the picture asks that patch (image transformers: the `look` action).
    $('rd-pic').addEventListener('click', (e) => {
      const a = viewAction('look'), s0 = S.nodes.get('S0'); if (!a || !s0 || !s0.g) return;
      const r = e.target.getBoundingClientRect(), col = Math.floor((e.clientX - r.left) / r.width * s0.g[1]), row = Math.floor((e.clientY - r.top) / r.height * s0.g[0]);
      roomCall(a.name, e.shiftKey ? { class: true } : { row, col });
    });
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: one connected world. Every view that builds a scene is a room; rooms are joined
  // by portals you can walk up to and choose (2-D click, controller trigger, pinch) and by the
  // world map (the M key, the Map button, the headset menu's Rooms tab). The spine is the path
  // of a prompt — the 3-D world (text → … → sampler → output in one walk), the tokenization
  // space, the embedding space, the model itself (Live), the logit space over the layers
  // (Thought timeline) — and the wings hang off it. Portals of the 3-D world come from the app
  // (`portal:<view>` nodes); in every other room the page stands them at the entrance
  // (`~portal:<view>`, local nodes the app never sees).

  const SPINE = ['3-D world', 'Tokenization space', 'Embedding space', 'Live', 'Thought timeline'];
  const WINGS = [
    ['Path of a prompt', SPINE],
    ['Inside the model', ['Model MRI', 'Neuron biographies', 'Concept search', 'Probes', 'Live network', 'See', 'Listen', 'Math', 'Agent lab']],
    ['Weights and the file', ['Tensors', 'Convert', 'Edit', 'Compare', 'Calibration', 'Fingerprint']],
    ['Training', ['Train', 'How it learns', 'Loss landscape', 'Time machine']],
    ['Data', ['Datasets 3-D', 'Data prep', 'Memorisation & privacy']],
    ['Runs', ['Recordings', 'Benchmark', 'Models']],
  ];
  const world = { open: false, key: '', arrive: false };
  const roomsHere = () => { const have = new Set(S.state.views || []); return WINGS.map(([w, list]) => [w, list.filter((v) => have.has(v))]).filter((x) => x[1].length); };
  const roomLabel = (v) => { const st = S.state, i = (st.views || []).indexOf(v); return (i >= 0 && st.view_labels && st.view_labels[i]) || T(v); };
  function openRoom(view) {
    if (!view || view === S.state.view) return;
    world.arrive = inside.on; S.feedbackFrom = performance.now();
    send({ t: 'open', id: 'room' + Date.now(), view });
    toast('→ ' + roomLabel(view), 1500);
  }
  // The rooms next door: the spine's neighbours, then the rest of this room's wing, then the
  // heads of the other wings (so every room is at most two portals from any other).
  function portalTargets() {
    const here = S.state.view || S.source, wings = roomsHere(), out = [];
    const add = (v) => { if (v && v !== here && !out.includes(v) && (S.state.views || []).includes(v)) out.push(v); };
    const si = SPINE.indexOf(here);
    if (si >= 0) { add(SPINE[si + 1]); add(SPINE[si - 1]); } else { add('Live'); add('3-D world'); }
    for (const [, list] of wings) if (list.includes(here)) for (const v of list) add(v);
    for (const [, list] of wings) add(list[0]);
    return out.slice(0, 8);
  }
  function portalsLayout() {
    const kind = roomKind();
    if (!kind || kind === 'world' || !S.connected || S.portalsOff) return;
    const targets = portalTargets(); if (!targets.length) return;
    const P = pal(), hx = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
    const col = hx(P.kv || [0.3, 0.78, 0.66]), spine = hx(P.sel || [1, 0.8, 0.35]);
    targets.forEach((v, j) => {
      let p, b;
      if (kind === 'hall') {
        // On the ground outside the ring, either side of the gap you look in through.
        const a = Math.PI / 2 + (j % 2 ? 1 : -1) * (0.62 + 0.2 * Math.floor(j / 2));
        p = hallP(a, hall.R + 0.75, hall.Y(0) - 0.2 + 0.1); b = [0.055, 0.1, 0.006];
      } else {
        const s = roomStand(null), sc = s.sc, side = j % 2 ? 1 : -1, k = Math.floor(j / 2);
        // Behind where you come in, fanned out to both sides (turn round to leave).
        b = [0.3 / sc, 0.8 / sc, 0.012 / sc];
        p = [s.p[0] + side * (1.3 + 0.85 * k) / sc, s.p[1] + b[1], s.p[2] + (2.2 + 0.4 * k) / sc];
      }
      S.nodes.set('~portal:' + v, { id: '~portal:' + v, k: 'portal', p, b, s: b[1], c: SPINE.includes(v) ? spine : col, a: 0.22, l: '⇨ ' + roomLabel(v), d: T('Portal') + ' → ' + roomLabel(v), portal: v, local: true });
    });
  }
  function portalOf(n) { return n.portal || (n.k === 'portal' && /^portal:/.test(n.id) ? n.id.replace(/^portal:(wing:)?/, '') : null); }
  // The map: every room there is, by wing; where you are; one click (or key) to go.
  function worldMap(show) {
    const m = $('wmap'); if (!m) return;
    world.open = show == null ? !world.open : show;
    m.hidden = !world.open; if (!world.open) return;
    m.textContent = '';
    const head = el('div', 'row'); head.appendChild(el('b', null, '◎ ' + T('World map'))); head.appendChild(el('span', 'grow'));
    const x = el('button', 'small', '✕'); x.setAttribute('aria-label', T('Close')); x.onclick = () => worldMap(false); head.appendChild(x); m.appendChild(head);
    const here = S.state.view;
    for (const [wing, list] of roomsHere()) {
      m.appendChild(el('h2', null, T(wing)));
      const row = el('div', 'wing');
      list.forEach((v, i) => {
        if (wing === WINGS[0][0] && i) row.appendChild(el('i', null, '→'));
        const b = el('button', v === here ? 'on' : '', roomLabel(v)); b.onclick = () => { openRoom(v); worldMap(false); };
        row.appendChild(b);
      });
      m.appendChild(row);
    }
    const first = m.querySelector('button.on') || m.querySelector('.wing button'); if (first) first.focus();
  }
  function worldInit() {
    for (const id of ['rd-mapb', 'dk-mapb', 'world-btn']) { const b = $(id); if (b) b.onclick = () => worldMap(); }
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === 'm') worldMap(); else if (e.key === 'Escape' && world.open) worldMap(false); });
  }

  // Sampler landscape, live: the 3-D world's `g{r}` nodes carry the top logits and `s{r}` the
  // probabilities after the sampling rules. While a slider moves the page reshapes the
  // landscape itself on every input event (the same rule as the app: softmax(l / T), top-k,
  // top-p, renormalise) and tells the app a moment later, which then sends its own.
  function samplerLocal(o) {
    const L = []; for (let r = 0; ; r++) { const g = S.nodes.get('g' + r), s = S.nodes.get('s' + r); if (!g || !s) break; const m = (g.d || '').match(/-?\d+(?:\.\d+)?/g); if (!m || m.length < 2) return; L.push([+m[m.length - 2], s]); }
    if (!L.length) return;
    const t = Math.max(1e-3, o.temperature == null ? 1 : o.temperature), k = Math.round(o.top_k || 0), p = o.top_p == null ? 1 : o.top_p;
    let mx = -Infinity; for (const x of L) mx = Math.max(mx, x[0]);
    const q = L.map((x) => Math.exp((x[0] - mx) / t)); let sum = 0; for (const x of q) sum += x; for (let i = 0; i < q.length; i++) q[i] /= sum || 1;
    const order = q.map((_, i) => i).sort((a, b) => q[b] - q[a]), keep = new Uint8Array(q.length); let acc = 0, kept = 0;
    for (let r = 0; r < order.length; r++) { if ((k > 0 && r >= k) || (r > 0 && acc >= p)) break; keep[order[r]] = 1; acc += q[order[r]]; kept++; }
    const P = pal(), hx = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
    L.forEach(([, s], i) => {
      const v = keep[i] ? q[i] / (acc || 1) : 0, h = keep[i] ? (0.02 + 0.9 * Math.sqrt(v)) / 2 : 0.004;
      s.p = [s.p[0], h, s.p[2]]; s.b = [s.b[0], h, s.b[2]];
      s.c = keep[i] ? hx(mix3(P.prompt || [0.4, 0.6, 1], P.sel, Math.sqrt(v))) : hx(P.block || [0.4, 0.4, 0.45]);
      s.live = v;
    });
    S.dirty = true; S.samplerKept = kept;
    const m = $('rd-meta'); if (m) m.textContent = kept + ' / ' + L.length + ' ' + T('tokens') + ' · T ' + t.toFixed(2);
  }

  // A picture of the page as it is (the 3-D canvas and what lies over it), for the developer's
  // records: posted to `/dev/shot`, which exists only when the app was started with a folder
  // for them.
  async function shot(name, plain) {
    await new Promise((r) => requestAnimationFrame(r));
    const dpr = canvas.width / Math.max(1, canvas.clientWidth), w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr), out = document.createElement('canvas'); out.width = w; out.height = h;
    const g = out.getContext('2d'); g.fillStyle = getComputedStyle(document.body).backgroundColor; g.fillRect(0, 0, w, h); g.drawImage(canvas, 0, 0);
    let dom = false;
    if (!plain) try {
      const W = innerWidth, H = innerHeight, body = document.body.cloneNode(true);
      for (const x of body.querySelectorAll('script, #gl, #pairing')) x.remove();
      const live = [...document.body.querySelectorAll('canvas')].filter((c) => c.id !== 'gl'), copy = [...body.querySelectorAll('canvas')];
      copy.forEach((c, i) => { const im = document.createElement('img'), src = live[i]; im.setAttribute('src', src.width && src.height ? src.toDataURL() : ''); im.id = c.id; im.className = c.className; if (c.hidden) im.hidden = true; const r = src.getBoundingClientRect(); im.setAttribute('style', 'width:' + r.width + 'px;height:' + r.height + 'px'); c.replaceWith(im); });
      const li = [...document.body.querySelectorAll('input, select, textarea')], ci = [...body.querySelectorAll('input, select, textarea')];
      ci.forEach((c, i) => { const s = li[i]; if (c.tagName === 'INPUT') { c.setAttribute('value', s.value); if (s.checked) c.setAttribute('checked', ''); } else if (c.tagName === 'SELECT') { const sp = document.createElement('span'); sp.className = 'chip'; sp.textContent = s.selectedOptions[0] ? s.selectedOptions[0].textContent : ''; if (s.hidden) sp.hidden = true; c.replaceWith(sp); } });
      const css = [...document.querySelectorAll('style')].map((s) => s.textContent).join('\n').replace(/html, body \{/, '.shotroot {');
      const root = document.documentElement, xml = new XMLSerializer().serializeToString(body).replace(/^<body/, '<div').replace(/<\/body>$/, '</div>');
      const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + w + '" height="' + h + '" viewBox="0 0 ' + W + ' ' + H + '" class="' + root.className + '" data-theme="' + (root.dataset.theme || '') + '"><foreignObject width="' + W + '" height="' + H + '"><div xmlns="http://www.w3.org/1999/xhtml" class="shotroot" dir="' + (root.dir || 'ltr') + '" style="background:transparent;width:' + W + 'px;height:' + H + 'px;position:relative"><style>' + css.replace(/</g, '&lt;').replace(/&(?!lt;)/g, '&amp;') + '</style>' + xml + '</div></foreignObject></svg>';
      const im = new Image(); await new Promise((ok, no) => { im.onload = ok; im.onerror = no; im.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg); });
      g.drawImage(im, 0, 0, w, h); dom = true;
    } catch (e) { dom = String(e); }
    let blob;
    try { blob = await new Promise((r) => out.toBlob(r, 'image/jpeg', 0.93)); } catch (e) { const o2 = document.createElement('canvas'); o2.width = w; o2.height = h; o2.getContext('2d').drawImage(canvas, 0, 0); blob = await new Promise((r) => o2.toBlob(r, 'image/jpeg', 0.93)); dom = 'tainted'; }
    const r = await fetch('/dev/shot?name=' + encodeURIComponent(name), { method: 'POST', body: blob });
    return { status: r.status, size: [w, h], bytes: blob.size, dom };
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: the tokenization space, live. Whatever is being typed (the hall's prompt box,
  // a room's prompt or text field) is tokenized by the app as you type — no run — and explained
  // (`spaces.tokenize`): the bar above the console shows the tokens with their ids and, for the
  // word you point at, the merges across that word in the order the tokenizer applied them and
  // the pairs it could not join. In the hall the same thing stands on the ground in front of
  // the entrance: characters on the floor, every merge an arch over the two parts it joined (as
  // high as its place in the order), the tokens on top, a red post where no merge was learned,
  // faint arcs for every other vocabulary piece that matches a stretch of the word (the lattice
  // a SentencePiece or WordPiece tokenizer chooses its path through), the comparison model's
  // tokenization as a second row, and behind it the vocabulary forest (`spaces.vocabulary`:
  // a trunk per sampled token, as tall as its merge tree, standing where its last merge was
  // learned — early on the left).

  const asks = new Map();
  function ask(name, args, cb) { const id = 'q' + Date.now() + Math.random().toString(16).slice(2, 6); asks.set(id, cb); send({ t: 'call', id, name, args: args || {} }); }
  function askDone(m) {
    const cb = asks.get(m.id); if (!cb) return false;
    asks.delete(m.id);
    const err = m.ok ? null : (m.error && ((m.error.error && m.error.error.message) || m.error.message || m.error.code)) || 'error';
    try { cb(m.ok ? (m.result && m.result.data && !m.result.tokens && !m.result.op ? m.result.data : m.result) : null, err); } catch (e) { console.error(e); }
    return true;
  }
  const tk = { text: '', data: null, err: null, timer: 0, seq: 0, forest: null, forestFor: '', forestOn: false, word: -1, ms: 0 };
  function tkType(text) {
    if (text === tk.text) return; tk.text = text; clearTimeout(tk.timer);
    tk.timer = setTimeout(() => {
      const my = ++tk.seq, t0 = performance.now();
      if (!text) { tk.data = null; tkShow(); return; }
      ask('spaces.tokenize', { text, compare: true }, (r, err) => { if (my !== tk.seq) return; tk.ms = performance.now() - t0; tk.data = r && r.tokens ? r : null; tk.err = err; tkShow(); });
    }, 60);
  }
  function tkWord(row, i) { return (row.words || []).findIndex((w) => i >= w.first && i < w.first + w.count); }
  function tkShow() {
    const bar = $('tk-live'); if (!bar) return;
    const d = tk.data; S.dirty = true;
    bar.hidden = !d && !tk.err; if (bar.hidden) return;
    bar.textContent = '';
    if (!d) { bar.appendChild(el('span', 'muted', tk.err || '')); return; }
    const head = el('div', 'row');
    head.appendChild(el('b', null, d.tokens.length + ' ' + T('tokens')));
    head.appendChild(el('span', 'muted', d.bytes + ' ' + T('bytes') + ' · ' + (d.merges ? 'BPE · ' + d.merges.toLocaleString() + ' ' + T('merges') : T('vocabulary')) + ' · ' + Math.round(tk.ms) + ' ms' + (d.other ? ' · ' + d.other.model + ': ' + d.other.tokens.length + ' ' + T('tokens') : '')));
    head.appendChild(el('span', 'grow'));
    const fb = el('button', 'small' + (tk.forestOn ? ' on' : ''), T('Vocabulary forest')); fb.onclick = () => { tk.forestOn = !tk.forestOn; if (tk.forestOn) tkForest(); tkShow(); if (tk.forestOn && hall.on) visitTyping(); }; head.appendChild(fb);
    if (hall.on) { const gb = el('button', 'small', T('Go there')); gb.onclick = visitTyping; head.appendChild(gb); }
    bar.appendChild(head);
    const rows = [d].concat(d.other ? [d.other] : []);
    rows.forEach((row, ri) => {
      const line = el('div', 'toks');
      row.tokens.slice(0, 400).forEach((t, i) => {
        const w = tkWord(row, i), sp = el('span', 'tk' + (w % 2 ? ' alt' : '') + (ri ? ' other' : ''), t.text);
        sp.appendChild(el('sub', null, String(t.id))); sp.title = '#' + t.id + ' · ' + t.bytes + ' ' + T('bytes');
        sp.onmouseenter = () => { tk.word = ri ? -1 : w; tkSteps(row, w); };
        line.appendChild(sp);
      });
      bar.appendChild(line);
    });
    const st = el('div', 'muted'); st.id = 'tk-steps'; bar.appendChild(st);
    if (d.words && d.words.length) tkSteps(d, Math.max(0, Math.min(d.words.length - 1, tk.word < 0 ? d.words.length - 1 : tk.word)));
  }
  function tkSteps(row, wi) {
    const st = $('tk-steps'), w = row.words && row.words[wi]; if (!st || !w) return;
    const parts = [];
    if (w.steps.length) parts.push('“' + w.text + '”: ' + w.steps.map((s) => s.text + ' #' + s.rank).join(' → '));
    else parts.push('“' + w.text + '”: ' + T('no merges (one piece of the vocabulary each)'));
    if (w.blocked.length) parts.push(T('no merge learned for') + ' ' + w.blocked.map((b) => { const a = row.tokens[w.first + b], c = row.tokens[w.first + b + 1]; return a && c ? a.text + ' + ' + c.text : ''; }).join(', '));
    const others = w.lattice.filter((l) => l[1] - l[0] > 1).length - w.count;
    if (others > 0) parts.push(others + ' ' + T('other vocabulary pieces match'));
    if (row.merges && !w.agrees) parts.push(T('(the replay differs from the tokenizer here)'));
    st.textContent = parts.join(' · ');
  }
  function tkForest() {
    const key = S.state.model || '';
    if (tk.forestFor === key) return; tk.forestFor = key; tk.forest = null;
    ask('spaces.vocabulary', { count: 1500 }, (r) => { if (r && r.rows) { tk.forest = r; S.dirty = true; } });
  }
  function visitTyping() {
    if (!hall.on) return;
    inside.on = false; inside.ride = null;
    if (S.session) { place.scale = 6; place.yaw = 0; place.pos = [0, -(hall.Y(0) - 0.2) * 6, -(hall.R + 1.25) * 6 - 1.2]; }
    else { flyTo([0, hall.Y(0) - 0.05, hall.R + 1.3 + (tk.forestOn ? 0.5 : 0)], tk.forestOn ? 2.6 : 1.5); orbit.yaw = 0; orbit.pitch = 0.5; cam.vy = 0; cam.vp = 0; }
  }
  const HEX = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
  function localsClear() {
    for (const [id, n] of [...S.nodes]) if (id.charCodeAt(0) === 126 && !(n.keep && focus.stack.some((f) => f.id === id))) S.nodes.delete(id);
    for (const id of [...S.edges.keys()]) if (id.charCodeAt(0) === 126) S.edges.delete(id);
  }
  function typingLayout() {
    if (!hall.on) return;
    const d = tk.data, y0 = hall.Y(0) - 0.2 + 0.012, z0 = hall.R + 1.25;
    const node = (n) => { n.local = true; S.nodes.set(n.id, n); return n; };
    const edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    if (d) [d].concat(d.other ? [d.other] : []).forEach((row, ri) => {
      const words = (row.words || []).slice(0, 40); let total = 0; for (const w of words) total += w.chars.length + 1;
      const cw = Math.min(0.03, 2.8 / Math.max(8, total)), z = z0 + ri * 0.42; let x = -total * cw / 2;
      const lv = 0.9 * cw + 0.012;
      node({ id: '~tkn' + ri, k: 'label', p: [x - 0.08, y0 + 0.03, z], s: 0.006, c: '#8b949e', l: ri ? row.model : (S.state.model || ''), d: row.tokens.length + ' ' + T('tokens') });
      words.forEach((w, wi) => {
        const n = w.chars.length, base = '~tk' + ri + '.' + wi + '.', sym = [], X = (u) => x + (w.rtl ? n - u : u) * cw;
        for (let c = 0; c < n; c++) { const id = base + 'c' + c; node({ id, k: 'char', p: [X(c + 0.5), y0, z], b: [cw * 0.42, 0.004, cw * 0.42], c: '#aab4c8', l: w.chars[c], d: T('character') + ' ' + c + ' · “' + w.text + '”' }); sym.push({ id, a: c, b: c + 1, lvl: 0 }); }
        w.steps.forEach((s, si) => {
          const L = sym[s.at], R = sym[s.at + 1]; if (!L || !R) return;
          const lvl = Math.max(L.lvl, R.lvl) + 1, id = base + 'm' + si;
          node({ id, k: 'merge', p: [X((L.a + R.b) / 2), y0 + lvl * lv, z], s: Math.min(0.008, cw * 0.3), c: '#78c8aa', l: s.text, v: [si + 1], d: T('merge') + ' #' + s.rank + ' · ' + (si + 1) + ' / ' + w.steps.length + ' · “' + w.text + '”' });
          edge(base + 'e' + si + 'a', L.id, id, 0.5, '#78c8aa'); edge(base + 'e' + si + 'b', R.id, id, 0.5, '#78c8aa');
          sym.splice(s.at, 2, { id, a: L.a, b: R.b, lvl });
        });
        let hi = 0; for (const s of sym) hi = Math.max(hi, s.lvl);
        const top = y0 + (hi + 1.5) * lv; let a = 0;
        const on = new Set();
        w.path.forEach((b, pi) => {
          const t = row.tokens[w.first + pi], id = base + 't' + pi; on.add(a + ':' + b);
          node({ id, k: 'token', p: [X((a + b) / 2), top, z], s: Math.min(0.012, cw * 0.55), c: ri ? '#96beff' : '#ffbe5a', l: t ? t.text + ' ' + t.id : '', d: t ? T('token id') + ' #' + t.id + ' · ' + t.bytes + ' ' + T('bytes') : '' });
          for (const s of sym) if (s.a >= a && s.b <= b) edge(base + 'p' + pi + '.' + s.a, s.id, id, 0.6, ri ? '#96beff' : '#ffbe5a');
          if (pi && w.blocked.includes(pi - 1)) node({ id: base + 'x' + pi, k: 'marker', p: [X(a), y0 + (top - y0) / 2, z], b: [0.0015, (top - y0) / 2, 0.006], c: '#ff5a5a', a: 0.8, d: T('no merge learned for') + ' ' + ((row.tokens[w.first + pi - 1] || {}).text || '') + ' + ' + (t ? t.text : '') });
          a = b;
        });
        let k = 0;
        for (const l of w.lattice) { if (l[1] - l[0] < 2 || on.has(l[0] + ':' + l[1]) || k >= 32) continue; edge(base + 'l' + k++, base + 'c' + l[0], base + 'c' + (l[1] - 1), 0.12, '#8892a6', -(0.008 + 0.004 * (l[1] - l[0]))); }
        x += (n + 1) * cw;
      });
    });
    if (tk.forestOn && tk.forest) {
      const f = tk.forest, lm = Math.log(f.merges + 2), P = pal();
      f.rows.forEach((r, i) => {
        const [id, text, depth, rank, bytes] = r, base = rank < 0;
        const fx = base ? -1.95 - 0.05 * (i % 7) : -1.8 + 3.6 * Math.log(rank + 2) / lm, fz = z0 + 1.0 + Math.min(24, bytes) * 0.045 + ((id * 7) % 11) * 0.004, h = 0.008 + depth * 0.014;
        node({ id: '~vf' + id, k: 'vocab', p: [fx, y0 + h, fz], b: [0.006, h, 0.006], c: HEX(mix3(P.layer[1], P.head[1], Math.min(1, depth / 8))), a: 0.9, d: T('token id') + ' #' + id + ' · “' + text + '” · ' + T('merge depth') + ' ' + depth + (base ? '' : ' · ' + T('merge') + ' #' + rank) + ' · ' + bytes + ' ' + T('bytes'), vocab: id });
      });
    }
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: the embedding space, complete. Tools over the vocabulary cloud under the hall
  // (`EMB`: every token id on the embedding table's main directions), each a question the app
  // answers on a worker (`spaces.embedding`): nearest neighbours through its HNSW index, the
  // analogy a − b + c drawn as two arrows, a direction between two words with the tokens
  // furthest along and against it, a lasso over the cloud (what the chosen tokens share), a
  // UMAP of a sample as a second projection, the comparison model's agreement on each token's
  // neighbours — and steering: a direction drawn as an arrow whose head you can grab (Ctrl+drag,
  // a controller's grip, a pinch); pulling it out or pushing it back sets the strength of a
  // residual-stream intervention along that direction (`intervene part=direction`), which
  // re-runs the prompt.

  const emb = { open: false, marks: new Map(), arrows: [], sel: null, ver: 0, proj: 'pca', umap: null, steer: { from: '', to: '', layer: 0, scale: 0 }, lasso: false, poly: null, busy: '' };
  function embP(id) {
    if (emb.proj === 'umap' && emb.umap) { const k = emb.umap.index.get(id); return k == null ? null : galP([emb.umap.xyz[k * 3], emb.umap.xyz[k * 3 + 1], emb.umap.xyz[k * 3 + 2]]); }
    const n = S.nodes.get('EMB'); if (!n || !n.v || id * 3 + 2 >= n.v.length) return null;
    return galP([n.v[id * 3], n.v[id * 3 + 1], n.v[id * 3 + 2]]);
  }
  function embOut(lines) { const o = $('emb-out'); if (!o) return; o.textContent = ''; for (const l of lines) { if (typeof l === 'string') o.appendChild(el('div', null, l)); else o.appendChild(l); } }
  function embHits(list) { return (list || []).map((h) => '“' + h.text + '” ' + h.cosine.toFixed(3)).join(' · '); }
  function embMark(h, kind, label) { emb.marks.set(h.id, { id: h.id, text: h.text, kind, label: label || '“' + h.text + '”' }); }
  function embAsk(args, done) {
    emb.busy = args.op; embOut([T('Asking the app…')]);
    ask('spaces.embedding', args, (r, err) => { emb.busy = ''; if (!r) { embOut([err || 'error']); return; } done(r); S.dirty = true; labels.key = ''; });
  }
  function embNeighbours(word) {
    if (!word) return;
    embAsk({ op: 'neighbours', word, k: 12 }, (r) => {
      emb.marks.clear(); emb.arrows = [];
      embMark(r, 'q'); for (const h of r.near) { embMark(h, 'near', '“' + h.text + '” ' + h.cosine.toFixed(2)); emb.arrows.push({ a: r.id, b: h.id, c: '#78dcaa', w: Math.max(0.15, h.cosine) }); }
      embOut(['“' + r.text + '” #' + r.id + ' — ' + T('nearest by cosine') + ':', embHits(r.near), T(r.how)]);
      embFly(r.id);
    });
  }
  function embAnalogy(a, b, c) {
    if (!a || !b || !c) return;
    embAsk({ op: 'analogy', a, b, c, k: 6 }, (r) => {
      emb.marks.clear(); emb.arrows = [];
      embMark(r.a, 'q'); embMark(r.b, 'q'); embMark(r.c, 'q');
      const best = r.near[0];
      r.near.forEach((h, i) => embMark(h, i ? 'near' : 'res', '“' + h.text + '” ' + h.cosine.toFixed(2)));
      // b → a is the relation; c → answer should run beside it.
      emb.arrows.push({ a: r.b.id, b: r.a.id, c: '#ffbe5a', w: 1, head: true });
      if (best) emb.arrows.push({ a: r.c.id, b: best.id, c: '#ff78c8', w: 1, head: true });
      embOut(['“' + r.a.text + '” − “' + r.b.text + '” + “' + r.c.text + '” ≈ ' + (best ? '“' + best.text + '”' : '—'), embHits(r.near), T(r.how)]);
      if (best) embFly(best.id);
    });
  }
  function embDirection(from, to) {
    if (!from || !to) return;
    embAsk({ op: 'direction', from, to, k: 6 }, (r) => {
      emb.marks.clear(); emb.arrows = [];
      embMark(r.from, 'q'); embMark(r.to, 'q');
      for (const h of r.along) embMark(h, 'near', '+ “' + h.text + '”'); for (const h of r.against) embMark(h, 'far', '− “' + h.text + '”');
      emb.steer.from = from; emb.steer.to = to; emb.steer.a = r.from.id; emb.steer.b = r.to.id;
      emb.arrows.push({ a: r.from.id, b: r.to.id, c: '#ffbe5a', w: 1, head: true, steer: true });
      embOut(['“' + r.from.text + '” → “' + r.to.text + '” · ' + T('cosine') + ' ' + r.cosine.toFixed(3) + ' · ' + T('length') + ' ' + r.length.toFixed(2), '+ ' + embHits(r.along), '− ' + embHits(r.against), T('Grab the arrow head (Ctrl+drag) or use the strength slider, then the model re-runs steered along this direction.')]);
      embFly(r.to.id);
    });
  }
  function embSteer(scale) {
    const s = emb.steer; if (!s.from || !s.to) { toast(T('Draw a direction first')); return; }
    s.scale = scale; const sl = $('emb-scale'); if (sl) { sl.value = scale; $('emb-scale-v').textContent = scale.toFixed(1); }
    if (!scale) { intervene({ clear: true }); return; }
    intervene({ part: 'direction', layer: +($('emb-layer').value || 0), toward: ' ' + s.to.trim(), away: ' ' + s.from.trim(), scale });
  }
  function embFly(id) { const p = embP(id); if (p && !S.session) { inside.on = false; flyTo(p, 0.9); orbit.pitch = 0.25; } }
  function embSelect(ids) {
    emb.sel = ids.length ? new Set(ids) : null; emb.ver++; S.dirty = true;
    if (!ids.length) { embOut([]); return; }
    const texts = ids.slice(0, 24).map((i) => '“' + (cloud.texts[i] || '') + '”').join(' ');
    const thin = ids.length > 2048 ? ids.filter((_, i) => i % Math.ceil(ids.length / 2048) === 0) : ids;
    embAsk({ op: 'select', ids: thin.map(String), k: 8 }, (r) => { embOut([ids.length.toLocaleString() + ' ' + T('tokens') + ' · ' + T('tightness') + ' ' + r.tightness.toFixed(3), texts + (ids.length > 24 ? ' …' : ''), T('centre') + ': ' + embHits(r.centre)]); });
  }
  function embCompare() {
    const ids = emb.sel ? [...emb.sel].slice(0, 24) : [...emb.marks.keys()].slice(0, 24);
    if (!ids.length) { toast(T('Choose tokens first (find a word or lasso some)')); return; }
    embAsk({ op: 'compare', ids: ids.map(String) }, (r) => {
      const out = [r.model + ' — ' + T('neighbours both models share (of 10)')];
      for (const t of r.tokens) out.push(t.missing ? '“' + t.text + '”: ' + T('not in its vocabulary') : '“' + t.text + '”: ' + t.shared + '/10 · ' + (t.mine || []).map((h) => h.text).join(' ') + ' ⇄ ' + (t.theirs || []).map((h) => h.text).join(' '));
      for (const t of r.tokens) if (!t.missing) { const m = emb.marks.get(t.id) || { id: t.id, text: t.text, kind: 'near' }; m.label = '“' + t.text + '” ' + t.shared + '/10'; m.kind = t.shared >= 5 ? 'near' : 'far'; emb.marks.set(t.id, m); }
      embOut(out);
    });
  }
  // Two models, two clouds: the tokens both vocabularies hold, this model's where its own main
  // directions put them (warm) and the comparison model's turned onto the same directions by
  // the best rotation (cool); the tokens the two models place furthest apart are named and
  // joined. Press again to pull the second cloud aside (side by side) or put it back.
  function embAlign() {
    if (emb.align && emb.align.model) { emb.align.apart = !emb.align.apart; if (!emb.align.apart && emb.align.seen) { emb.align = null; cloud.hide = false; embOut([]); } else emb.align.seen = true; emb.ver++; S.dirty = true; return; }
    const ids = [...emb.marks.keys()].slice(0, 64);
    embAsk({ op: 'align', count: 4000, ids: ids.map(String) }, (r) => {
      emb.align = r; cloud.hide = true; emb.ver++; S.dirty = true;
      embOut([(S.state.model || '') + ' ⇄ ' + r.model + ' — ' + r.count.toLocaleString() + ' ' + T('shared tokens') + ' · ' + T('mean cosine after the turn') + ' ' + r.mean_cosine.toFixed(3), T('closest') + ': ' + r.closest.map((x) => '“' + x.text + '”').join(' '), T('furthest apart') + ': ' + r.furthest.map((x) => '“' + x.text + '” ' + x.gap.toFixed(2)).join(' ')]);
    });
  }
  function embAlignLayout() {
    const r = emb.align; if (!r || !r.mine) return;
    const n = r.count, dx = r.apart ? 2.6 : 0, A = new Float32Array(n * 3), B = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { const a = galP([r.mine[i * 3], r.mine[i * 3 + 1], r.mine[i * 3 + 2]]), b = galP([r.theirs[i * 3], r.theirs[i * 3 + 1], r.theirs[i * 3 + 2]]); A.set(a, i * 3); B[i * 3] = b[0] + dx; B[i * 3 + 1] = b[1]; B[i * 3 + 2] = b[2]; }
    const names = r.names || (r.names = r.ids.map((id) => (cloud.texts && cloud.texts[id] != null ? cloud.texts[id] : '#' + id)));
    const at = [0, GAL.y, 0];
    S.nodes.set('~alA', { id: '~alA', k: 'dots', p: at, pts: A, fc: [1, 0.72, 0.3], pa: 1.1, ps: 0.024, vals: r.gap, names, l: S.state.model || '', lp: galP([-3, 0, 2.6]), d: T('This model: the shared tokens on its own three main directions'), local: true });
    S.nodes.set('~alB', { id: '~alB', k: 'dots', p: at, pts: B, fc: [0.4, 0.75, 1], pa: 1.1, ps: 0.024, vals: r.gap, names, l: r.model, lp: [galP([3, 0, 2.6])[0] + dx, galP([3, 0, 2.6])[1], galP([3, 0, 2.6])[2]], d: T('The comparison model: the same tokens, turned onto this model’s directions by the best rotation'), local: true });
    const index = new Map(); r.ids.forEach((id, k) => index.set(id, k));
    const mark = (x, i, far) => { const k = index.get(x.id); if (k == null) return; const pa = [A[k * 3], A[k * 3 + 1], A[k * 3 + 2]], pb = [B[k * 3], B[k * 3 + 1], B[k * 3 + 2]], ida = '~al' + (far ? 'f' : 'c') + i + 'a', idb = '~al' + (far ? 'f' : 'c') + i + 'b';
      S.nodes.set(ida, { id: ida, k: 'nbr', p: pa, s: 0.012, c: '#ffb84d', l: '“' + x.text + '”', lp: [pa[0], pa[1] + 0.04, pa[2]], d: T('token id') + ' #' + x.id, local: true });
      S.nodes.set(idb, { id: idb, k: 'nbr', p: pb, s: 0.012, c: '#66bfff', l: far ? x.gap.toFixed(2) : '', d: r.model + ' · “' + x.text + '” · ' + T('distance between the two models') + ' ' + x.gap.toFixed(3), local: true });
      S.edges.set('~ale' + (far ? 'f' : 'c') + i, { id: '~ale' + (far ? 'f' : 'c') + i, a: ida, b: idb, w: far ? 0.7 : 0.3, c: far ? '#ff6a6a' : '#78dcaa' }); };
    r.furthest.slice(0, 6).forEach((x, i) => mark(x, i, true)); r.closest.slice(0, 4).forEach((x, i) => mark(x, i, false));
  }
  function embProjection(which) {
    if (which === 'umap' && !emb.umap) {
      const ids = [...emb.marks.keys()].concat(emb.sel ? [...emb.sel].slice(0, 500) : []);
      embAsk({ op: 'umap', count: 6000, ids: ids.map(String) }, (r) => {
        const index = new Map(); r.ids.forEach((id, k) => index.set(id, k));
        emb.umap = { ids: r.ids, xyz: r.xyz, index, model: S.state.model }; emb.proj = 'umap'; emb.ver++; cloud.key = '';
        embOut([T('UMAP') + ': ' + r.ids.length.toLocaleString() + ' ' + T('tokens') + ' · ' + r.seconds.toFixed(1) + ' s · ' + T('neighbours kept') + ' ' + Math.round(r.neighbours_kept * 100) + '%']); embUi();
      });
      return;
    }
    emb.proj = which; emb.ver++; cloud.key = ''; S.dirty = true; embUi();
  }
  function embClear() { emb.marks.clear(); emb.arrows = []; emb.sel = null; emb.ver++; S.dirty = true; embOut([]); }
  function embLayout() {
    if (!hall.on || !S.nodes.has('EMB')) return;
    if (emb.align && emb.align.model && emb.alignFor !== S.state.model) { if (emb.alignFor) { emb.align = null; cloud.hide = false; } emb.alignFor = S.state.model; }
    embAlignLayout();
    if (emb.umap && emb.umap.model !== S.state.model) { emb.umap = null; emb.proj = 'pca'; }
    if (emb.proj === 'umap') for (const n of S.nodes.values()) if (n.k === 'estar' || n.k === 'nbr' || n.k === 'traj') n.hid = true;
    const COL = { q: '#ffbe5a', near: '#78dcaa', res: '#ff78c8', far: '#7aa8ff' };
    for (const m of emb.marks.values()) { const p = embP(m.id); if (!p) continue; S.nodes.set('~em' + m.id, { id: '~em' + m.id, k: 'nbr', p, s: m.kind === 'q' || m.kind === 'res' ? 0.016 : 0.011, c: COL[m.kind] || COL.near, l: m.label, d: T('token id') + ' #' + m.id + ' · ' + T('Embedding space'), lp: [p[0], p[1] + 0.04, p[2]], local: true, vocab: m.id }); }
    emb.arrows.forEach((a, i) => {
      const A = a.from ? S.nodes.get(a.from) : S.nodes.get('~em' + a.a), B = S.nodes.get('~em' + a.b); if (!A || !B) return;
      S.edges.set('~ea' + i, { id: '~ea' + i, a: A.id, b: B.id, w: a.w, c: a.c });
      if (a.head) {
        const d = sub(B.p, A.p), l = len(d) || 1, u = d.map((x) => x / l), hp = [B.p[0] - u[0] * 0.03, B.p[1] - u[1] * 0.03, B.p[2] - u[2] * 0.03];
        S.nodes.set('~eh' + i, { id: '~eh' + i, k: 'marker', p: hp, s: 0.02, c: a.c, a: 1.4, l: a.steer ? '⇢ ' + T('steer') + (emb.steer.scale ? ' ' + emb.steer.scale.toFixed(1) : '') : '', d: a.steer ? T('Grab and pull along the arrow to steer; push back to steer against it.') : '', local: true, steer: a.steer ? { u, l } : null });
      }
    });
  }
  // Letting go of the steering arrow's head: how far along the arrow it was pulled is the strength.
  function embRelease(g) {
    const n = g.node; if (!n || !n.steer) return false;
    const k = dot(g.x, n.steer.u) / Math.max(0.05, n.steer.l);
    if (Math.abs(k) > 0.05) embSteer(Math.max(-24, Math.min(24, Math.round(k * 16) / 2)));
    return true;
  }
  // Lasso: draw a loop over the cloud; the tokens inside are the selection.
  function lassoDraw() {
    const cv = $('lasso'); if (!cv) return; const r = canvas.getBoundingClientRect(); if (cv.width !== r.width) { cv.width = r.width; cv.height = r.height; }
    const g = cv.getContext('2d'); g.clearRect(0, 0, cv.width, cv.height); const p = emb.poly; if (!p || p.length < 2) return;
    g.beginPath(); g.moveTo(p[0][0], p[0][1]); for (const q of p) g.lineTo(q[0], q[1]); g.closePath();
    g.fillStyle = 'rgba(255,176,64,0.12)'; g.fill(); g.strokeStyle = '#ffb040'; g.lineWidth = 2; g.setLineDash([6, 4]); g.stroke();
  }
  function lassoPick(poly) {
    if (!cloud.n || poly.length < 3) return [];
    const cm = camera2d(), r = canvas.getBoundingClientRect(), th = Math.tan(0.5), asp = r.width / r.height, P = cloud.pos, out = [];
    const e = cm.eye, f = cm.fw, rt = cm.rt, up = cm.up, np = poly.length;
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9; for (const q of poly) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); y0 = Math.min(y0, q[1]); y1 = Math.max(y1, q[1]); }
    for (let i = 0; i < cloud.n; i++) {
      const a = P[i * 3] - e[0], b = P[i * 3 + 1] - e[1], c = P[i * 3 + 2] - e[2], z = a * f[0] + b * f[1] + c * f[2]; if (z <= 0.01) continue;
      const sx = ((a * rt[0] + b * rt[1] + c * rt[2]) / z / th / asp + 1) / 2 * r.width, sy = (1 - (a * up[0] + b * up[1] + c * up[2]) / z / th) / 2 * r.height;
      if (sx < x0 || sx > x1 || sy < y0 || sy > y1) continue;
      let inside2 = false; for (let k = 0, j = np - 1; k < np; j = k++) { const xi = poly[k][0], yi = poly[k][1], xj = poly[j][0], yj = poly[j][1]; if ((yi > sy) !== (yj > sy) && sx < (xj - xi) * (sy - yi) / (yj - yi) + xi) inside2 = !inside2; }
      if (inside2) out.push(cloud.ids[i]);
    }
    return out;
  }
  function embUi() {
    const p = $('emb'); if (!p) return;
    p.hidden = !(emb.open && hall.on && !S.session); if (p.hidden) return;
    for (const b of p.querySelectorAll('[data-proj]')) b.classList.toggle('on', b.dataset.proj === emb.proj);
    $('emb-lasso').classList.toggle('on', emb.lasso);
    if (!$('emb-layer').value) $('emb-layer').value = Math.max(0, Math.floor(hall.layers * 0.6));
    $('emb-layer').max = Math.max(0, hall.layers - 1);
  }
  function embInit() {
    const p = $('emb'); if (!p) return;
    const v = (id) => $(id).value.trim();
    $('emb-toggle').onclick = () => { emb.open = !emb.open; embUi(); if (emb.open) { visit('space'); ask('spaces.embedding', { op: 'status' }, () => {}); } };
    $('emb-find').onsubmit = (e) => { e.preventDefault(); embNeighbours(v('emb-word')); };
    $('emb-ana').onsubmit = (e) => { e.preventDefault(); embAnalogy(v('emb-a'), v('emb-b'), v('emb-c')); };
    $('emb-dir').onsubmit = (e) => { e.preventDefault(); embDirection(v('emb-from'), v('emb-to')); };
    $('emb-scale').oninput = (e) => { $('emb-scale-v').textContent = (+e.target.value).toFixed(1); };
    $('emb-apply').onclick = () => embSteer(+$('emb-scale').value);
    $('emb-lasso').onclick = () => { emb.lasso = !emb.lasso; embUi(); toast(T(emb.lasso ? 'Draw a loop around tokens of the cloud' : 'Lasso off')); };
    $('emb-cmp').onclick = embCompare; $('emb-clear').onclick = () => { emb.align = null; cloud.hide = false; embClear(); }; if ($('emb-align')) $('emb-align').onclick = embAlign;
    for (const b of p.querySelectorAll('[data-proj]')) b.onclick = () => embProjection(b.dataset.proj);
    // The lasso takes the pointer before the orbit camera does.
    canvas.parentNode.addEventListener('pointerdown', (e) => { if (!emb.lasso || e.target !== canvas || S.session) return; e.stopPropagation(); e.preventDefault(); const r = canvas.getBoundingClientRect(); emb.poly = [[e.clientX - r.left, e.clientY - r.top]]; emb.drawing = true; }, true);
    addEventListener('pointermove', (e) => { if (!emb.drawing) return; const r = canvas.getBoundingClientRect(), q = [e.clientX - r.left, e.clientY - r.top], l = emb.poly[emb.poly.length - 1]; if (Math.hypot(q[0] - l[0], q[1] - l[1]) > 6) { emb.poly.push(q); lassoDraw(); } }, true);
    addEventListener('pointerup', () => { if (!emb.drawing) return; emb.drawing = false; const poly = emb.poly; emb.poly = null; lassoDraw(); emb.lasso = false; embUi(); const t0 = performance.now(), ids = lassoPick(poly.length > 96 ? poly.filter((_, i) => i % Math.ceil(poly.length / 96) === 0) : poly); emb.lassoMs = performance.now() - t0; embSelect(ids); }, true);
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: the console inside the headset. The 2-D page's console is DOM; in a headset
  // the same readings are painted on a lectern that stands in front of you, below eye level and
  // tilted back (it follows when you walk or turn away from it): the room's title, the text
  // with each token's confidence, the next token's top five, the guess after every layer, what
  // the interventions did — or, in the other rooms, the answer and what was heard. The headset
  // menu's World map tab lists the rooms next door, Walk in / Overview and this console's switch.

  const vcon = { on: store.get('modeldive.vcon') !== '0', pose: null, tex: null, key: '', at: 0, cv: document.createElement('canvas') };
  vcon.cv.width = 1024; vcon.cv.height = 512; vcon.ctx = vcon.cv.getContext('2d');
  function vconPlace(frame) {
    if (!vcon.on) return;
    // Lock the console cleanly in place once anchored (no jittery face-chasing when you look
    // around; press A/X to re-anchor it right in front of you at any time).
    if (vcon.pose) return;
    const head = frame.getViewerPose(S.refSpace); if (!head) return;
    const hm = head.transform.matrix, hp = [hm[12], hm[13], hm[14]];
    let fw = [-hm[8], 0, -hm[10]]; const fl = len(fw) || 1; fw = [fw[0] / fl, 0, fw[2] / fl];
    const rt = [-fw[2], 0, fw[0]];
    const s = Math.sin(0.45), c = Math.cos(0.45);
    // Positioned cleanly to the front-left at ergonomic chest/waist height so it never blocks the model.
    vcon.pose = {
      c: [hp[0] + fw[0] * 1.05 - rt[0] * 0.62, Math.max(0.82, hp[1] - 0.38), hp[2] + fw[2] * 1.05 - rt[2] * 0.62],
      u: [(rt[0] * 0.92 + fw[0] * 0.39) * 0.36, 0, (rt[2] * 0.92 + fw[2] * 0.39) * 0.36],
      v: [fw[0] * s * 0.18, c * 0.18, fw[2] * s * 0.18],
      eye: hp[1],
    };
  }
  function vconTexture() {
    const now = performance.now(), lg = S.nodes.get('P.logits'), cmp = S.nodes.get('P.compare'), ans = S.nodes.get('P.classes') || S.nodes.get('P.labels'), txt = S.nodes.get('P.text');
    const key = (S.lightTheme ? 'L' : 'D') + S.title + '|' + hall.stage + '|' + hall.ang.size + '|' + (lg ? lg.d : '') + '|' + (cmp ? cmp.d : '') + '|' + (ans ? ans.d : '') + '|' + (txt ? txt.d : '') + '|' + S.state.busy + '|' + S.state.layer + '|' + (S.nodes.has('LT1') ? S.nodes.get('LT1').l : '');
    if (vcon.tex && (key === vcon.key || now - vcon.at < (S.state && S.state.busy ? 100 : 250))) return vcon.tex;
    vcon.key = key; vcon.at = now;
    const c = vcon.ctx, W = 1024, H = 512, light = S.lightTheme, ink = light ? '#1f2328' : '#e6edf3', mut = light ? '#59636e' : '#8b949e', acc = light ? '#c96a00' : '#38bdf8', rtl = document.documentElement.dir === 'rtl';
    c.clearRect(0, 0, W, H); c.fillStyle = light ? 'rgba(246,248,250,0.96)' : 'rgba(10,16,28,0.94)'; c.beginPath(); c.roundRect ? c.roundRect(0, 0, W, H, 28) : c.rect(0, 0, W, H); c.fill();
    c.strokeStyle = S.state && S.state.busy ? 'rgba(56,189,248,0.65)' : (light ? 'rgba(15,23,42,0.14)' : 'rgba(56,189,248,0.34)'); c.lineWidth = 3; c.beginPath(); c.roundRect ? c.roundRect(2, 2, W - 4, H - 4, 26) : c.rect(2, 2, W - 4, H - 4); c.stroke();
    c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'start'; c.textBaseline = 'middle';
    const X = (x) => (rtl ? W - x : x);
    c.font = '600 30px system-ui, sans-serif'; c.fillStyle = ink; c.fillText((S.title || '').slice(0, 54), X(24), 34, W - 48);
    c.font = '20px system-ui, sans-serif'; c.fillStyle = mut;
    c.fillText(hall.on ? hall.ang.size + ' ' + T('tokens') + ' · ' + hall.layers + ' ' + T('layers') + (S.state.busy ? ' · ' + T('Running') : '') : S.nodes.size.toLocaleString() + ' ' + T('parts') + (S.state.busy ? ' · ' + T('Running') : ''), X(24), 68, W - 48);
    const bars = (n, x0, y0, w, max) => {
      const names = (n.d || '').split(' · '); let top = 1e-9; for (const x of n.v) top = Math.max(top, Math.abs(x)); const share = top <= 1.0001;
      n.v.slice(0, max).forEach((p, k) => {
        const y = y0 + k * 34; c.font = '22px ui-monospace, monospace'; c.fillStyle = ink; c.textAlign = 'start'; c.fillText(stripPct(names[k]).slice(0, 20), X(x0), y, w * 0.5);
        const bx = x0 + w * 0.52, bw = w * 0.3, f = Math.abs(p) / (share ? 1 : top); c.fillStyle = light ? '#d0d7de' : '#30363d'; c.fillRect(rtl ? W - bx - bw : bx, y - 7, bw, 14); c.fillStyle = acc; c.fillRect(rtl ? W - bx - bw * f : bx, y - 7, bw * f, 14);
        c.fillStyle = mut; c.textAlign = 'end'; c.fillText(share ? (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%' : fmt(p), X(x0 + w), y); c.textAlign = 'start';
      });
    };
    if (hall.on) {
      // The text, newest last, wrapped; written tokens tinted by how unsure the model was.
      const run = S.nodes.get('HUD.run'); let x = 24, y = 112; c.font = '24px ui-monospace, monospace';
      const toks = [...hall.ang.keys()].slice(-64);
      for (const i of toks) {
        const n = S.nodes.get('t' + i); if (!n) continue; const t = n.l || '·', w = c.measureText(t).width + 10;
        if (x + w > 600) { x = 24; y += 32; if (y > 250) break; }
        const prompt = n.c === '#96beff', p = run && run.v && run.t && i >= run.t.token ? run.v[i - run.t.token] : null;
        if (!prompt && p != null) { c.fillStyle = 'rgba(' + (light ? '214,72,40,' : '255,110,70,') + (0.08 + 0.62 * Math.max(0, 1 - p)).toFixed(2) + ')'; c.fillRect(rtl ? W - x - w : x, y - 14, w - 2, 28); }
        if (i === hall.stage) { c.strokeStyle = acc; c.lineWidth = 3; c.strokeRect(rtl ? W - x - w : x, y - 14, w - 2, 28); }
        c.fillStyle = prompt ? mut : ink; c.fillText(t, X(x + 4), y); x += w;
      }
      if (lg && lg.v) bars(lg, 630, 112, 370, 5);
      if (cmp && cmp.d) { c.font = '20px system-ui, sans-serif'; c.fillStyle = acc; cmp.d.split(' · ').slice(-2).forEach((l, k) => c.fillText(l.slice(0, 60), X(24), 290 + k * 26, 590)); }
      // The guess after every layer.
      c.font = '18px ui-monospace, monospace'; let lx = 24, ly = 360;
      for (let i = 0; i <= hall.layers; i++) {
        const n = S.nodes.get('LT' + i); if (!n) continue; const parts = (n.l || '').split(' · '), word = stripPct(parts.slice(1).join(' · ')), p = n.v && n.v.length ? n.v[0] : 0;
        const t = (parts[0] || '') + ' ' + word, w = Math.min(190, c.measureText(t).width + 14);
        if (lx + w > W - 20) { lx = 24; ly += 30; if (ly > 490) break; }
        c.fillStyle = 'rgba(' + (light ? '30,110,200,' : '80,160,255,') + (0.08 + 0.6 * p).toFixed(2) + ')'; c.fillRect(rtl ? W - lx - w : lx, ly - 13, w - 4, 26);
        c.fillStyle = ink; c.fillText(t, X(lx + 5), ly, w - 10); lx += w;
      }
    } else {
      if (txt && txt.d) { c.font = '24px ui-monospace, monospace'; c.fillStyle = ink; const words = txt.d.split(' '); let line = '', y = 116; for (const w of words) { if (c.measureText(line + w).width > W - 60) { c.fillText(line, X(24), y, W - 48); y += 32; line = ''; if (y > 190) break; } line += w + ' '; } c.fillText(line, X(24), y, W - 48); }
      if (ans && ans.v) { c.font = '600 20px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(ans.l || '', X(24), 232, W - 48); bars(ans, 24, 268, 620, 6); }
      const st = roomStages(); c.font = '20px system-ui, sans-serif'; c.fillStyle = mut;
      c.fillText(st.length ? st.length + ' × ' + ((st[0].l || st[0].id).split(' · ')[0].slice(0, 20)) + ' … ' : '', X(680), 268, 320);
    }
    // Always-visible Quest controller legend on the floating console
    c.fillStyle = light ? '#0284c7' : '#7dd3fc';
    c.font = '500 18px system-ui, sans-serif';
    c.fillText(T('Left stick: fly · Right stick: spin and height · X: walk in · A: reset · B or Y: menu · L3: lock · R3: spin'), X(24), H - 18, W - 48);
    if (!vcon.tex) vcon.tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, vcon.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vcon.cv);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return vcon.tex;
  }
  function vconToggle() { vcon.on = !vcon.on; vcon.pose = null; store.set('modeldive.vcon', vcon.on ? '1' : '0'); S.menuDirty = true; }
  function vrRooms(body) {
    body.push([() => { if (inside.on) (hall.on ? popOut() : roomOverview()); else if (hall.on) goInside(inside.layer || 0); else roomWalk(null); S.menuDirty = true; }, T(inside.on ? 'Overview' : 'Walk in'), true]);
    body.push([vconToggle, T('Console') + ': ' + T(vcon.on ? 'on' : 'off'), true]);
    body.push([() => labelsSet(), T('Labels') + ': ' + T(LABEL_NAMES[S.labelMode || 'all']), true]);
    body.push([() => legendUi2(), T('What am I looking at?'), true]);
    body.push([() => focusOnPart(S.nodes.get(S.selected), true), T('Focus on the chosen part'), !!(S.selected && S.nodes.get(S.selected))]);
    body.push([() => focusOut(), '⟵ ' + T('Step out'), focus.stack.length > 0]);
    body.push([() => { wb.treeOpen = !wb.treeOpen; wb.pose = null; S.menuDirty = true; }, T('Structure') + ': ' + T(wb.treeOpen || focus.stack.length ? 'on' : 'off'), true]);
    const list = []; for (const v of SPINE.concat(portalTargets())) if (!list.includes(v) && (S.state.views || []).includes(v)) list.push(v);
    for (const v of list.slice(0, 12)) body.push([() => openRoom(v), (v === S.state.view ? '● ' : '⇨ ') + roomLabel(v), v !== S.state.view]);
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: nothing generic. What a part looks like comes from what it did or is:
  // - a head's colour and proportions are its role over this run (the app classifies every head
  //   from where its strongest attention went on every token: back one token, to the first
  //   token, to itself, induction, an earlier copy, one other token, or nowhere in particular),
  //   its size the strength of its strongest look;
  // - a floor is as wide as the residual stream grew in that layer;
  // - choosing an MLP neuron asks the app what it writes and reads (`spaces.embedding
  //   op=neuron`): filaments run from the neuron to the tokens its output weights promote
  //   (warm) and suppress (cool) and to the tokens whose embeddings its input weights read
  //   (green), each at its own place in the vocabulary cloud.
  // The legend (the ? button, or L) says what every shape, colour and size in the room means,
  // with this run's own counts; the header chip says where you are (model, room, layer, token).

  const ROLE = [
    ['previous token', [0.35, 0.72, 1.0], [1.5, 0.55, 0.8]],
    ['first token (sink)', [0.55, 0.55, 0.62], [0.75, 0.5, 0.75]],
    ['itself', [0.72, 0.56, 1.0], [0.8, 0.8, 0.8]],
    ['induction', [1.0, 0.42, 0.62], [0.7, 1.9, 0.7]],
    ['same token earlier', [1.0, 0.72, 0.3], [0.9, 1.35, 0.9]],
    ['one other token', [0.42, 0.86, 0.6], [1.15, 1.0, 1.15]],
    ['diffuse', [0.5, 0.58, 0.68], [1.3, 0.4, 1.3]],
  ];
  const roleOf = (n) => (n.k === 'head' && n.v && n.v.length >= 2 && n.v[1] > 0 ? Math.max(0, Math.min(6, Math.round(n.v[1] * 8) - 1)) : -1);
  function legendRows() {
    const rows = [], kind = roomKind(), add = (sw, text) => rows.push([sw, text]);
    if (kind === 'hall') {
      const count = new Array(7).fill(0); let heads = 0;
      for (const n of S.nodes.values()) { const r = roleOf(n); if (r >= 0) { count[r]++; heads++; } }
      add(null, T('Columns on the ring: one per token; a bead per layer, as large as the residual stream there, coloured by its direction.'));
      add(null, T('Ring floors: one per layer, as wide as the stream grew in it. Ribbons: attention, from the token read (one floor down) through the head to the token being written; width = weight.'));
      if (heads) { add(null, T('Heads (the core): colour and proportions = what the head did on this text; size = its strongest weight.')); ROLE.forEach((r, i) => { if (count[i]) add(r[1], T(r[0]) + ' · ' + count[i]); }); }
      if (circ.anat) { add(null, (circ.anat.facts || []).join(' · ')); if (circ.anat.grouped) add(hex('#5ac8a0'), T('Trunks in the core: the keys and values a pod of heads shares (grouped-query attention).')); if (circ.anat.positions === 'rotary') add(hex('#b48cff'), T('Rings on the ground: rotary position bands, a tick every wavelength of tokens back from the token on stage; brightness = the chosen head’s QK energy in that band.')); add(hex('#5fd4c4'), T('Thin rings in the core: norms — under a block when they come before it, over it when after.')); }
      if (circ.heads) { add(hex('#ffd24a'), T('Satellite above a head: its OV circuit copies the token it attends to (gold) or suppresses it (blue) — from the weights.')); add(hex('#b48cff'), T('Plate under a head: its QK circuit matches by position (violet) or the same token (green) — from the weights.')); }
      add(null, T('Discs on each floor: every channel of the residual stream (inner) and of the MLP output (outer) for the token on stage; warm = positive, cool = negative, brightness = size.'));
      add(null, T('Lens words beside the stage column: what the model would say if it stopped after that layer.'));
      add(null, T('Below the floor: the vocabulary, every token where the embedding table puts it. In front of the entrance: what you are typing, split and merged into tokens.'));
    } else if (kind === 'nave') {
      add(null, T('You walk from the input to the answer; each bay is one layer (or operator).'));
      add(null, T('Floor relief: where the query looked over the picture (or the feature map itself); higher and brighter = more.'));
      add(null, T('Windows: one per head (or strongest channel) with its own map. Lanterns: one per head or channel, size = its strongest value. Beams: from a head to the patch it looked at most.'));
      add(null, T('Pillars at the far end: the answer; height = probability.'));
    } else if (kind === 'river') {
      add(null, T('Time runs along the walk. The floor is the sound; each line on the left wall is one layer, its bumps the size of every frame; arcs join a frame to the frame it attended to most.'));
      add(null, T('Letters stand where they were heard (size = confidence); words span their letters. The landscape on the right is layers × time.'));
    } else if (kind === 'lift') {
      add(null, T('The graph on the ground; each floor above is a layer, every node standing where that layer’s features put it. Colour = predicted class, red = wrong, size = confidence.'));
    } else if (kind === 'descent') {
      add(null, T('Each landing is a denoising step, as high as its noise level; its relief is the latent. Lanterns are the prompt’s words, as large as the picture attended to them at that step.'));
    } else if (kind === 'building') {
      add(null, T('A storey per layer, a room per tensor; floor area = bytes, colour = how it is stored.'));
    } else if (kind === 'formulas') {
      add(null, T('A bay per block of the model’s equations; every plate on the walls is one equation (its formula is its label, the tensors it names are in its details); the lit plate is the one the Math view shows. Pedestals in the aisle: a block walked on a real input — the first values of every stage, green when they match the engine’s own, red when they do not.'));
    } else if (kind === 'agents') {
      add(null, T('Time runs along the walk; a lane per kind of step; a block per step from its start to its end, as tall as the tokens it used, red when it failed, amber while it runs. Pillars at the far end: the models, as tall as their share of the tokens. The gate is the playhead.'));
    } else if (kind === 'world') {
      add(null, T('One prompt, start to end: its text, tokens, embedding rows, the layers, the top logits, the distribution after the sampling rules (pillar height = probability), the output. Glass panes are portals.'));
    } else add(null, T('Sizes, heights and colours are the values the app measured for this view; point at a part to read them.'));
    return rows;
  }
  function legendUi2(show) {
    const p = $('legend'); if (!p) return;
    if (show != null) p.hidden = !show; else p.hidden = !p.hidden;
    if (p.hidden) return;
    p.textContent = ''; const h = el('div', 'row'); h.appendChild(el('b', null, T('What am I looking at?'))); h.appendChild(el('span', 'grow')); const x = el('button', 'small', '✕'); x.onclick = () => legendUi2(false); h.appendChild(x); p.appendChild(h);
    const keys = el('div', 'muted'); keys.textContent = T('Controls: drag = look around · wheel = zoom · W A S D Q E = move · click = choose · double click or F = focus · Esc = step out · / = find a part · N = walk in · O = overview · M = world map · Ctrl+drag = grab a part · right click = quick menu · Ctrl+Z = undo');
    for (const [sw, text] of legendRows()) { const r = el('div', 'lg'); if (sw) { const s = el('i'); s.style.background = HEX(sw); r.appendChild(s); } r.appendChild(el('span', null, text)); p.appendChild(r); }
    p.appendChild(keys);
  }
  // Where you are: model · room · layer · token.
  function hereUpdate() {
    const c = $('here'); if (!c) return;
    const st = S.state, bits = [];
    if (st.model) bits.push(st.model);
    if (st.view) bits.push(roomLabel(st.view));
    if (st.layer != null) bits.push(T('layer') + ' ' + st.layer);
    if (st.head != null) bits.push(T('head') + ' ' + st.head);
    const t = hall.on ? S.nodes.get('t' + hall.stage) : null;
    if (t) bits.push(T('token') + ' ' + hall.stage + ' “' + (t.l || '') + '”'); else if (st.token != null) bits.push(T('token') + ' ' + st.token);
    const text = bits.join(' · ');
    if (c.textContent !== text) c.textContent = text;
    c.hidden = !S.connected || !bits.length;
  }
  // A neuron up close.
  const neuron = { key: '' };
  function neuronAsk(n) {
    if (!n || n.k !== 'neuron' || !n.t || n.t.layer == null || n.t.unit == null || !hall.on) return;
    const key = n.t.layer + '.' + n.t.unit; if (key === neuron.key) return; neuron.key = key;
    ask('spaces.embedding', { op: 'neuron', layer: n.t.layer, unit: n.t.unit, k: 6 }, (r, err) => {
      if (!r || neuron.key !== key) { if (err) toast(err); return; }
      emb.marks.clear(); emb.arrows = [];
      for (const h of r.promotes) { emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'q', label: '↑ “' + h.text + '” ' + (h.cosine >= 0 ? '+' : '') + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#ffbe5a', w: 0.6 }); }
      for (const h of r.suppresses) { emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'far', label: '↓ “' + h.text + '” ' + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#7aa8ff', w: 0.4 }); }
      for (const h of r.reads) { if (emb.marks.has(h.id)) continue; emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'near', label: '⇠ “' + h.text + '” ' + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#78dcaa', w: 0.4 }); }
      const line = (l, a) => l + ' ' + a.map((h) => '“' + h.text + '”').join(' ');
      neuron.text = line(T('writes up') + ':', r.promotes) + '\n' + line(T('writes down') + ':', r.suppresses) + '\n' + line(T('reads') + ':', r.reads); if (focus.stack.length) focusUi();
      $('info-text').textContent = 'L' + r.layer + ' · ' + T('neuron') + ' ' + r.unit + ' / ' + r.neurons + '\n' + line(T('writes up') + ':', r.promotes) + '\n' + line(T('writes down') + ':', r.suppresses) + '\n' + line(T('reads') + ':', r.reads) + (n.d ? '\n' + n.d : '');
      S.dirty = true; labels.key = '';
    });
  }
  function detailInit() {
    const b = $('legend-btn'); if (b) b.onclick = () => legendUi2();
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === '?') legendUi2(); });
    setInterval(hereUpdate, 400);
  }

  // ------------------------------------------------------------------------------------------
  // Round eight: get a part and focus on it. The command bar (/ or K) finds any part by what it
  // is — "layer 14 head 3", "L14 H3", "neuron 4480", "L20 N4480", "MLP 20", "token 5", a
  // token's text, a tensor's or part's name — and focuses on it. Focus (also a double click, F,
  // or the headset menu) keeps what belongs to the part and hides the rest, flies to it at a
  // comfortable distance and opens its workbench: where it sits (breadcrumbs: model › layer ›
  // head …, each a step out), its real values, what it attended to or writes and reads, its
  // parts to step into (a layer's heads and MLP, a head's neurons of that layer), and every
  // control it has (silence, scale, steer, isolate, pin). Esc or Backspace steps out one level
  // and puts the camera and the view back exactly as they were. Pinned parts stay on a board
  // for comparison; pointing at one lights it in the model.

  const focus = { stack: [], pins: [] };
  function partFind(q) {
    q = (q || '').trim(); if (!q) return null; let m;
    const L = /(?:^|\s)(?:layer|l)\s*(\d+)/i.exec(q), H = /(?:head|h)\s*(\d+)/i.exec(q), N = /(?:neuron|n|unit)\s*(\d+)/i.exec(q);
    const get = (id) => S.nodes.get(id) || null;
    if (L && H) return get('H' + L[1] + '.' + H[1]) || get('A' + L[1] + '.' + H[1]) || get('S' + L[1] + '.h' + H[1]);
    if (N) {
      const want = +N[1]; let best = null;
      for (const n of S.nodes.values()) if (n.k === 'neuron' && n.t && n.t.unit === want && (!L || n.t.layer === +L[1])) { best = n; break; }
      // Not among the strongest of this token: a stand-in for that neuron at its layer, so its weights can still be asked for.
      if (!best && L && hall.on) { const ly = get('L' + L[1]); if (ly) best = { id: '~n' + L[1] + '.' + want, k: 'neuron', p: hallP(want * 2.399963, 0.72, ly.p[1] - hall.step * 0.3), s: 0.012, c: '#ffbe5a', l: 'L' + L[1] + ' N' + want, d: T('not among the strongest neurons of this token'), t: { layer: +L[1], unit: want }, local: true, keep: true }; if (best) S.nodes.set(best.id, best); }
      if (best) return best;
    }
    if ((m = /^mlp\s*(\d+)$/i.exec(q))) return get('F' + m[1]) || get('L' + m[1]);
    if ((m = /^(?:token|t)\s*(\d+)$/i.exec(q))) return get('t' + m[1]) || get('w' + m[1]);
    if (L && !H && !N) return get('L' + L[1]) || get('S' + L[1]);
    if (S.nodes.has(q)) return get(q);
    const low = q.toLowerCase(); let hit = null, rank = 9;
    for (const n of S.nodes.values()) { if (n.id.charCodeAt(0) === 126) continue; const l = (n.l || '').toLowerCase(), d = (n.d || '').toLowerCase(); const r = l === low ? 0 : l.startsWith(low) ? 1 : l.includes(low) ? 2 : d.includes(low) ? 3 : 9; if (r < rank) { rank = r; hit = n; if (!r) break; } }
    return hit;
  }
  const camSave = () => ({ target: orbit.target.slice(), dist: orbit.dist, yaw: orbit.yaw, pitch: orbit.pitch, inside: inside.on, place: { pos: place.pos.slice(), yaw: place.yaw, scale: place.scale } });
  function camLoad(c) { inside.on = c.inside; cam.fly = null; cam.dist = 0; orbit.target = c.target.slice(); orbit.dist = c.dist; orbit.yaw = c.yaw; orbit.pitch = c.pitch; cam.vy = 0; cam.vp = 0; if (S.session) { place.pos = c.place.pos.slice(); place.yaw = c.place.yaw; place.scale = c.place.scale; } S.dirty = true; }
  function partExtent(n) { return n.ring ? 0.45 : n.b ? Math.max(n.b[0], n.b[1], n.b[2]) : (n.s || 0.02); }
  function focusOnPart(n, keepStack) {
    if (!n) return;
    if (!keepStack || !focus.stack.length) focus.stack.push({ id: n.id, cam: camSave(), view: viewState() }); else focus.stack.push({ id: n.id, cam: camSave(), view: viewState() });
    choose({ node: n });
    S.isolate = related(n); for (const id of S.nodes.keys()) if (id.charCodeAt(0) === 126) S.isolate.add(id);
    if (n.k === 'neuron' || n.k === 'head') { const ly = S.nodes.get('L' + (n.t || {}).layer); if (ly) S.isolate.add(ly.id); }
    S.dirty = true; labels.key = '';
    const e = partExtent(n);
    if (S.session) { const sc = Math.min(40, Math.max(1, 0.25 / e)); place.scale = sc; place.yaw = 0; place.pos = [-n.p[0] * sc, -n.p[1] * sc + 1.25, -n.p[2] * sc - 0.6]; }
    else { inside.on = false; flyTo(n.p, Math.max(0.16, e * 12)); orbit.pitch = 0.22; }
    circFocus(n); focusUi(); $('info').hidden = true;
  }
  function focusOut(all) {
    if (!focus.stack.length) return false;
    let f = focus.stack.pop(); if (all) while (focus.stack.length) f = focus.stack.pop();
    setViewState(f.view); camLoad(f.cam);
    const up = focus.stack[focus.stack.length - 1], un = up && S.nodes.get(up.id);
    if (un) { S.selected = un.id; describe(un); }
    focusUi(); return true;
  }
  function focusCrumbs(n) {
    const out = [[S.state.model || T('Overview'), () => focusOut(true)]], t = n.t || {};
    if (t.layer != null && n.k !== 'layer') { const ly = S.nodes.get('L' + t.layer) || S.nodes.get('S' + t.layer); if (ly) out.push([T('layer') + ' ' + t.layer, () => focusOnPart(ly)]); }
    if (t.token != null && n.k !== 'token') { const tk0 = S.nodes.get('t' + t.token); if (tk0) out.push([T('token') + ' ' + t.token, () => focusOnPart(tk0)]); }
    out.push([partTitle(n), null]);
    return out;
  }
  function focusUi() {
    const p = $('focus'); if (!p) return;
    const top = focus.stack[focus.stack.length - 1], n = top && S.nodes.get(top.id);
    p.hidden = !n && !focus.pins.length; if (p.hidden) return;
    p.textContent = '';
    const head = el('div', 'row crumbs');
    if (n) focusCrumbs(n).forEach(([label, fn], i) => { if (i) head.appendChild(el('i', null, '›')); const b = el(fn ? 'button' : 'b', fn ? 'small' : null, label); if (fn) b.onclick = fn; head.appendChild(b); });
    head.appendChild(el('span', 'grow'));
    if (n) { const o = el('button', 'small', '⟵ ' + T('Step out')); o.onclick = () => focusOut(); head.appendChild(o); }
    p.appendChild(head);
    if (n) {
      const t = n.t || {};
      p.appendChild(el('div', 'muted', n.d || ''));
      if (n.v && n.v.length > 1 && n.k !== 'head') { const c = el('canvas'); c.width = 520; c.height = 150; p.appendChild(c); paintChart(c.getContext('2d'), n, 0, 0, 520, 150, false); }
      // What it did: a head's looks (the tokens it read, with weights), a token's guesses.
      if (n.k === 'head') {
        const looks = []; for (const e of S.edges.values()) { const m = /^ha(\d+)\.(\d+)\./.exec(e.id); if (m && +m[1] === t.layer && +m[2] === t.head) { const src = S.nodes.get(e.b), tok = src && src.t ? S.nodes.get('t' + src.t.token) : null; looks.push('“' + ((tok && tok.l) || '?') + '” ' + Math.round((e.w || 0) * 100) + '%'); } }
        if (looks.length) p.appendChild(el('div', null, T('reads') + ': ' + looks.join(' · ')));
        const dla = S.nodes.get('P.dla'); if (dla && dla.v && dla.g) p.appendChild(el('div', null, T('direct logit attribution') + ': ' + (dla.v[t.layer * dla.g[1] + t.head] || 0).toFixed(3)));
        const w = [...S.nodes.values()].filter((x) => x.k === 'terrain' && x.t && x.t.layer === t.layer); if (w.length) p.appendChild(el('div', 'muted', T('weights of this layer as terrain') + ': ' + w.map((x) => x.l).join(' · ')));
      }
      if (n.k === 'neuron' && neuron.text && neuron.key === t.layer + '.' + t.unit) for (const l of neuron.text.split('\n')) p.appendChild(el('div', null, l));
      for (const l of circLines(n)) p.appendChild(el('div', /^  /.test(l) ? 'mono' : null, l));
      const into = el('div', 'row wrap'); let kids = [];
      if (n.k === 'layer' || (n.k === 'terrain' && /^S\d+$/.test(n.id))) kids = [...S.nodes.values()].filter((x) => x.t && x.t.layer === t.layer && (x.k === 'head' || (x.k === 'field' && /^F/.test(x.id)) || (x.k === 'panel' && /^[AC]\d/.test(x.id)))).slice(0, 40);
      else if (n.k === 'head' || (n.k === 'field' && /^F/.test(n.id))) kids = [...S.nodes.values()].filter((x) => x.k === 'neuron' && x.t && x.t.layer === t.layer).slice(0, 24);
      else if (n.k === 'token') kids = [...S.nodes.values()].filter((x) => x.k === 'stream' && x.t && x.t.token === t.token).slice(0, 40);
      if (kids.length) { into.appendChild(el('span', 'muted', T('Step in') + ':')); for (const k of kids) { const b = el('button', 'small', (k.l || k.id).replace(/^L\d+ /, '').slice(0, 22)); b.title = k.d || ''; b.onclick = () => focusOnPart(k, true); b.onmouseenter = () => { S.hover = k.id; S.labelsDirty = true; }; into.appendChild(b); } p.appendChild(into); }
      const acts = el('div', 'row wrap'); acts.id = 'focus-acts'; p.appendChild(acts);
      const add = (label, fn, cls) => { const b = el('button', 'small' + (cls ? ' ' + cls : ''), T(label)); b.onclick = () => { S.feedbackFrom = performance.now(); fn(); }; acts.appendChild(b); };
      if (n.k === 'head') { add('Silence (re-run)', silenceSel, 'primary'); add('Head ×0.5 (re-run)', () => steerSel(0.5)); add('Head ×2 (re-run)', () => steerSel(2)); }
      else if (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id))) add('Silence (re-run)', silenceSel, 'primary');
      else if (n.k === 'neuron') { add('Neuron +10 (re-run)', () => (n.local ? intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: 10 }) : steerSel(10)), 'primary'); add('Neuron −10 (re-run)', () => (n.local ? intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: -10 }) : steerSel(-10))); }
      if (S.nodes.has('P.compare')) add('Clear interventions', () => intervene({ clear: true }));
      add('Pin', () => { if (!focus.pins.includes(n.id)) focus.pins.push(n.id); focusUi(); });
      const cmp = S.nodes.get('P.compare'); if (cmp && cmp.d) { const d = el('div', 'diff'); for (const line of cmp.d.split(' · ').slice(-3)) d.appendChild(el('div', null, line)); p.appendChild(d); }
    }
    if (focus.pins.length) {
      const board = el('div', 'row wrap pins'); board.appendChild(el('span', 'muted', T('Pinned') + ':'));
      for (const id of focus.pins) { const m = S.nodes.get(id); const b = el('button', 'small', m ? partTitle(m).slice(0, 24) + (m.v && m.v.length ? ' · ' + fmt(m.v[0]) : '') : id); b.disabled = !m; b.onclick = () => m && focusOnPart(m); b.onmouseenter = () => { if (m) { S.multi = new Set(focus.pins); S.hover = id; S.dirty = true; } }; b.onmouseleave = () => { S.multi = new Set(); S.dirty = true; }; b.oncontextmenu = (e) => { e.preventDefault(); focus.pins = focus.pins.filter((x) => x !== id); focusUi(); }; board.appendChild(b); }
      p.appendChild(board);
    }
  }
  function commandBar(show) {
    const c = $('cmd'); if (!c) return; c.hidden = show === false ? true : show === true ? false : !c.hidden;
    if (!c.hidden) { const i = $('cmd-in'); i.value = ''; i.focus(); }
  }
  function focusInit() {
    const i = $('cmd-in'); if (!i) return;
    $('cmd').addEventListener('submit', (e) => { e.preventDefault(); const n = partFind(i.value); if (n) { commandBar(false); focusOnPart(n); } else toast(T('No part matches') + ': ' + i.value); });
    i.addEventListener('keydown', (e) => { if (e.key === 'Escape') commandBar(false); });
    $('cmd-btn').onclick = () => commandBar();
    canvas.addEventListener('dblclick', (e) => { if (S.pointNeuron && S.point) { const n = partFind('L' + S.pointNeuron[0] + ' N' + S.pointNeuron[1]); if (n) { focusOnPart(n, true); return; } } const h = pick2d(e.clientX, e.clientY); if (h && h.node && !portalOf(h.node)) focusOnPart(h.node, true); });
    addEventListener('keydown', (e) => {
      if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
      if (e.key === 'k' || e.key === '/') { e.preventDefault(); e.stopImmediatePropagation(); commandBar(true); }
      else if ((e.key === 'Escape' || e.key === 'Backspace') && focus.stack.length) { e.preventDefault(); e.stopImmediatePropagation(); focusOut(); }
      else if (e.key === 'f' && S.selected && S.nodes.get(S.selected)) { e.stopImmediatePropagation(); focusOnPart(S.nodes.get(S.selected), true); }
      else if (e.key === 'Home') { focusOut(true); if (hall.on) popOut(); else roomOverview(); }
    }, true);
    setInterval(() => { if (focus.stack.length && hud.dirty) focusUi(); }, 500);
  }

  // ------------------------------------------------------------------------------------------
  // Round nine: what a part *is*, from the model's own weights and architecture (the app's
  // `spaces.circuits`), beside what it was seen doing.
  // - Anatomy (asked once per model): heads that share keys and values stand in pods around the
  //   key/value trunk they read (grouped-query attention; a model whose heads each have their
  //   own keeps the even ring and has no trunks); rotary positions are rings on the ground, one
  //   per frequency band, with a tick every wavelength of tokens back from the token on stage,
  //   as bright as the chosen head's (or layer's) QK energy in that band; learned positions are
  //   posts under the tokens instead; norm rings sit under a block (before it) or over it
  //   (after it); expert layers get a chamber per expert and the router's traffic to the ones
  //   chosen; recurrent layers get the state's lanes from token to token; the first token gets
  //   a drain when heads rest on it.
  // - Heads: a satellite above a head that copies what it attends to (gold) or suppresses it
  //   (blue), a plate under a head whose QK matches by position (violet) or the same token
  //   (green) — all from QK/OV statistics on the direct path, not from this run.
  // - A head in focus: its QK matrix (who it looks for) and its OV matrix (what attending
  //   writes) over this prompt's tokens stand beside it, its positional kernel under it, and
  //   ribbons run to the earlier heads it reads through Q, K and V and to the later heads that
  //   read it.
  // - Inside a layer (or an MLP in focus): the layer's neurons as districts, clustered by what
  //   they write and named by the tokens the district promotes; the neurons that fired on this
  //   token stand in their own district.
  // - A neuron in focus: its strongest activations over a small built-in corpus, in context.

  const circ = { model: '', anat: null, heads: null, at: 0, head: null, headKey: '', mlp: new Map(), mlpWait: new Set(), ex: null, exKey: '', exTimer: 0 };
  const QKC = ['#b48cff', '#78dc8c', '#ff7a7a', '#8aa0b8', '#59636e'], COMPC = { q: '#ffa24a', k: '#4ad2ff', v: '#7be08a' };
  function circTick() {
    const model = S.state.model || '';
    if (!S.connected || !hall.on) return;
    if (model !== circ.model) { circ.model = model; circ.anat = circ.heads = circ.head = circ.ex = null; circ.headKey = circ.exKey = ''; circ.mlp.clear(); circ.mlpWait.clear(); circ.at = 0; if (tk.data) { tk.data = null; const again = tk.text; tk.text = ''; if (again) tkType(again); } ask('spaces.circuits', { op: 'anatomy' }, (r) => { if (r && r.layers && circ.model === model) { circ.anat = r; S.dirty = true; } }); }
    const now = performance.now();
    if (circ.anat && !circ.heads && now - circ.at > 1500 && circ.anat.layers.some((l) => l.mixer === 'attention')) { circ.at = now; ask('spaces.circuits', { op: 'heads' }, (r) => { if (r && r.status === 'ready' && circ.model === model) { circ.heads = r; S.dirty = true; labels.key = ''; } }); }
    // The layer you stand in (or have in focus) gets its districts.
    const l = circLayer();
    if (l != null && circ.anat && (circ.anat.layers[l] || {}).ff === 'dense' && !circ.mlp.has(l) && !circ.mlpWait.has(l)) { circ.mlpWait.add(l); ask('spaces.circuits', { op: 'mlp', layer: l, k: 12 }, (r) => { circ.mlpWait.delete(l); if (r && r.clusters && circ.model === model) { circ.mlp.set(l, r); S.dirty = true; labels.key = ''; if (focus.stack.length) focusUi(); } }); }
  }
  // The layer whose inside is on show: the focused part's, else the one you stand in.
  function circLayer() {
    const top = focus.stack[focus.stack.length - 1], n = top && S.nodes.get(top.id);
    if (n && n.t && n.t.layer != null && (n.k === 'layer' || n.k === 'neuron' || (n.k === 'field' && /^F/.test(n.id)))) return n.t.layer;
    return inside.on && hall.on ? inside.layer : null;
  }
  const circE = (n) => Math.max(0.014, Math.min(0.03, (n.s || 0.01) * 3.2));
  function circStat(l, h) { const H = circ.heads; return H && H.layers[l] ? H.layers[l][h] : null; }
  function circLine(st) { return st ? 'QK: ' + st.qk_name + (st.qk === 0 ? ' (Δ ' + (st.offset ? '−' + st.offset : '0') + ')' : '') + ' · OV: ' + st.ov_name + ' · ' + T('copies') + ' ' + Math.round(st.copy * 100) + '% · ' + T('suppresses') + ' ' + Math.round(st.suppress * 100) + '% · ' + T('same token') + ' ' + st.same.toFixed(1) + 'σ' : ''; }
  function circFocus(n) {
    if (!n || !hall.on) return;
    if (n.k === 'head' && n.t && n.t.layer != null && n.t.head != null) {
      const key = n.t.layer + '.' + n.t.head; if (key === circ.headKey) return; circ.headKey = key; circ.head = null;
      const ids = tk.data && tk.data.tokens ? tk.data.tokens.map((t) => String(t.id)).slice(0, 24) : [];
      ask('spaces.circuits', { op: 'head', layer: n.t.layer, head: n.t.head, ids, text: tk.text || S.state.prompt || S.lastPrompt || '' }, (r, err) => {
        if (circ.headKey !== key) return; if (!r || !r.qk) { if (err) toast(err); return; }
        circ.head = r;
        // The heads it composes with stay in view.
        if (S.isolate) for (const way of ['reads', 'read_by']) for (const w of ['q', 'k', 'v']) for (const x of r[way][w].slice(0, 3)) S.isolate.add('H' + x.layer + '.' + x.head);
        // Its own matrices take the place of the layer's weight terrain and channel discs.
        if (S.isolate) for (const m of S.nodes.values()) if (!m.local && (m.k === 'terrain' || m.k === 'field')) S.isolate.delete(m.id);
        S.dirty = true; labels.key = ''; focusUi();
        if (!S.session && focus.stack.length && focus.stack[focus.stack.length - 1].id === n.id) { flyTo(n.p, Math.max(0.14, circE(n) * 7.5)); orbit.pitch = 0.95; }
      });
    } else if (n.k === 'neuron' && n.t && n.t.layer != null && n.t.unit != null) circExamples(n.t.layer, n.t.unit);
    // An MLP (or a layer): look down on its districts.
    else if (!S.session && n.t && n.t.layer != null && (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))) {
      // Only this layer stays (the floors above would hide it), without the weight tiles and channel discs.
      const l = n.t.layer, keep = new Set(); for (const m of S.nodes.values()) if (!m.local && ((m.t && m.t.layer === l && m.k !== 'terrain' && m.k !== 'field' && m.k !== 'stream') || m.k === 'token')) keep.add(m.id);
      keep.add(n.id); S.isolate = keep; S.dirty = true;
      flyTo([0, hall.Y(l) + hall.step * 0.7, 0], 2.0); orbit.pitch = 1.15;
    }
  }
  function circExamples(layer, unit) {
    const key = layer + '.' + unit; if (key === circ.exKey && circ.ex && circ.ex.status === 'ready') return; circ.exKey = key; circ.ex = null; clearTimeout(circ.exTimer);
    const go = () => ask('spaces.circuits', { op: 'examples', layer, unit }, (r) => {
      if (circ.exKey !== key || !r) return; circ.ex = r; if (focus.stack.length) focusUi();
      if (r.status === 'building') circ.exTimer = setTimeout(go, 1500);
    });
    go();
  }
  // The workbench's own lines for the part in focus (2-D and, as text, the headset's panels).
  function circLines(n) {
    const out = [], t = n.t || {};
    if (n.k === 'head') {
      const st = circStat(t.layer, t.head); if (st) out.push(T('From the weights') + ' — ' + circLine(st));
      const r = circ.head && circ.headKey === t.layer + '.' + t.head ? circ.head : null;
      if (r) {
        if (r.groups < r.heads) out.push(T('Shares its keys and values with heads') + ' ' + r.shares_with.join(', ') + ' (' + T('group') + ' ' + r.group + ')');
        const names = (a) => a.map((x) => '“' + x.text + '” ' + (x.z >= 0 ? '+' : '') + x.z.toFixed(1) + 'σ').join(' ');
        out.push(T('Attending to a token raises it most for') + ': ' + names(r.copied.slice(0, 5)));
        out.push(T('and lowers it most for') + ': ' + names(r.suppressed.slice(0, 5)));
        if (r.kernel && r.kernel.length) { const k = r.kernel, lo = Math.min(...k), hi = Math.max(...k); out.push(T('Position kernel') + ': ' + T('peak') + ' Δ −' + k.indexOf(hi) + ' · ' + T('range') + ' ' + (hi - lo).toFixed(2)); }
        const comp = (way, label) => { const bits = []; for (const w of ['q', 'k', 'v']) { const x = r[way][w][0]; if (x) bits.push(w.toUpperCase() + ' L' + x.layer + ' H' + x.head + ' ' + x.score.toFixed(3) + ' (×' + x.times_typical.toFixed(1) + ')'); } if (bits.length) out.push(label + ': ' + bits.join(' · ')); };
        comp('reads', T('Reads earlier heads (composition)')); comp('read_by', T('Read by later heads'));
        out.push(r.note);
      } else if (circ.headKey === t.layer + '.' + t.head) out.push(T('Working out its QK and OV matrices…'));
    } else if (n.k === 'neuron') {
      const x = circ.ex && circ.exKey === t.layer + '.' + t.unit ? circ.ex : null;
      const m = circ.mlp.get(t.layer); if (m && t.unit < m.assign.length) { const c = parseInt(m.assign[t.unit], 36), cl = m.clusters[c]; if (cl) out.push(T('District') + ' ' + (c + 1) + ' / ' + m.k + ' (' + cl.size + ' ' + T('neurons') + '): ' + cl.promotes.slice(0, 5).map((p) => '“' + p.text + '”').join(' ')); }
      if (x && x.status === 'building') out.push(T('Reading the corpus…') + ' ' + Math.round((x.progress || 0) * 100) + '%');
      else if (x && x.examples) { out.push(T('Fires most on') + ' (' + x.corpus_tokens + ' ' + T('tokens') + '):'); for (const e of x.examples.slice(0, 6)) out.push('  ' + e.act.toFixed(2) + '  …' + e.before.slice(-36) + '⟦' + e.token + '⟧' + e.after.slice(0, 18) + '…'); if (!x.examples.length) out.push('  ' + T('nothing in the corpus fired it')); }
    } else if (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id))) {
      const m = circ.mlp.get(t.layer);
      if (m) { out.push(T('MLP districts (neurons clustered by what they write)') + ':'); m.order.forEach((c) => { const cl = m.clusters[c]; out.push('  ' + (c + 1) + ' · ' + cl.size + ' · ' + cl.promotes.slice(0, 5).map((p) => '“' + p.text + '”').join(' ')); }); }
      const a = circ.anat && circ.anat.layers[t.layer]; if (a) out.push(anatLayerLine(a));
    }
    return out;
  }
  function anatLayerLine(a) {
    const b = [];
    if (a.mixer === 'attention') { b.push(a.heads + ' ' + T('heads') + (a.kv_heads && a.kv_heads < a.heads ? ' / ' + a.kv_heads + ' ' + T('key/value groups') : '')); if (a.rope) b.push(T('rotary') + ' λ ' + a.rope_shortest.toFixed(1) + '–' + Math.round(a.rope_longest)); if (a.window) b.push(T('window') + ' ' + a.window); if (a.sinks) b.push(T('sinks')); if (a.qk_norm) b.push('QK norm'); }
    else b.push(T(a.mixer));
    b.push(T('norm') + ': ' + [a.norm_before_mixer || a.norm_before_ff ? T('before') : '', a.norm_after_mixer || a.norm_after_ff ? T('after') : ''].filter(Boolean).join(' + '));
    b.push(a.ff === 'experts' ? a.experts + ' ' + T('experts') + ', ' + a.experts_per_token + ' ' + T('per token') : a.ff === 'dense' ? a.neurons + ' ' + T('neurons') : T(a.ff));
    return b.join(' · ');
  }
  function anatomyLayout() {
    if (!hall.on || !circ.anat) return;
    const A = circ.anat, L = Math.min(hall.layers, A.layers.length), step = hall.step, Y = hall.Y, R = hall.R, sa = hall.stageAng;
    const node = (n) => { n.local = true; S.nodes.set(n.id, n); return n; };
    const edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    const lit = S.state.layer, fl = circLayer();
    const top = focus.stack[focus.stack.length - 1], fn = top && S.nodes.get(top.id);
    let sinkHeads = 0;
    // A head's matrices are out: the overview's rings step back.
    const mat = !!(circ.head && fn && fn.k === 'head' && fn.t && circ.headKey === fn.t.layer + '.' + fn.t.head);
    for (let l = 0; l < L; l++) {
      const a = A.layers[l], y = Y(l);
      // A layer on its own (its districts are out): the other layers' anatomy steps back.
      if (fl != null && l !== fl && !(fn && fn.k === 'head')) continue;
      // Norms: under the block when they come before it, over it when after.
      const nr = (id, yy, text) => node({ id, k: 'norm', p: [0, yy, 0], ring: [0.3, 0.312], b: [0.312, step * 0.012, 0.312], c: '#5fd4c4', a: 0.45, d: text, t: { layer: l } });
      if (mat) { /* hidden */ } else if (a.norm_before_mixer || a.norm_before_ff) nr('~nb' + l, y + step * 0.2, 'L' + l + ' · ' + T('norm before the block'));
      if (!mat && (a.norm_after_mixer || a.norm_after_ff)) nr('~na' + l, y + step * 0.86, 'L' + l + ' · ' + T('norm after the block'));
      if (a.mixer === 'attention') {
        const H = a.heads, G = a.kv_heads && a.kv_heads < H ? a.kv_heads : 0;
        for (let h = 0; h < H; h++) {
          const n = S.nodes.get('H' + l + '.' + h); if (!n) continue;
          if (roleOf(n) === 1) sinkHeads++;
          if (G) {
            // Pods: the heads of a group stand together, a gap between groups.
            const g = Math.floor(h * G / H), per = H / G, j = h - Math.ceil(g * per);
            const ca = (g + 0.5) / G * TAU + l * 0.21, ang = ca + ((j + 0.5) / per - 0.5) * (TAU / G) * 0.6;
            n.p = hallP(ang, 0.2, y + step * 0.5);
          }
          const st = circStat(l, h);
          if (st) {
            if (!n._cd) { n._cd = 1; n.d = (n.d || '') + '\n' + circLine(st); }
            if (st.ov < 2) node({ id: '~ho' + l + '.' + h, k: 'mark', p: [n.p[0], n.p[1] + step * 0.2, n.p[2]], s: step * 0.035, c: st.ov ? '#6aa8ff' : '#ffd24a', a: 1.3, d: 'L' + l + ' H' + h + ' · OV: ' + st.ov_name, t: { layer: l, head: h } });
            if (st.qk < 2) node({ id: '~hq' + l + '.' + h, k: 'mark', p: [n.p[0], n.p[1] - step * 0.19, n.p[2]], b: [step * 0.07, step * 0.012, step * 0.07], c: QKC[st.qk], a: 1.1, d: 'L' + l + ' H' + h + ' · QK: ' + st.qk_name + (st.qk === 0 ? ' Δ −' + st.offset : ''), t: { layer: l, head: h } });
          }
        }
        if (G) for (let g = 0; g < G; g++) {
          const ca = (g + 0.5) / G * TAU + l * 0.21, id = '~kv' + l + '.' + g;
          node({ id, k: 'kvtrunk', p: hallP(ca, 0.085, y + step * 0.5), b: [step * 0.1, step * 0.3, step * 0.1], c: '#5ac8a0', a: l === lit || l === fl ? 1.3 : 0.85, l: l === lit || l === fl ? 'K/V ' + g : '', d: 'L' + l + ' · ' + T('keys and values of group') + ' ' + g + ' · ' + T('shared by heads') + ' ' + Math.ceil(g * H / G) + '–' + (Math.ceil((g + 1) * H / G) - 1), t: { layer: l } });
          // The trunk's branches, for the layer in hand (every layer would be 300 more ribbons).
          if (l === lit || l === fl || (fn && fn.t && fn.t.layer === l)) for (let h = Math.ceil(g * H / G); h < Math.ceil((g + 1) * H / G); h++) if (S.nodes.has('H' + l + '.' + h)) edge('~kve' + l + '.' + h, id, 'H' + l + '.' + h, 0.35, '#5ac8a0');
        }
      }
      // Experts: a chamber each, the router in the middle, traffic to the chosen ones.
      if (a.experts) {
        const E = Math.min(64, a.experts);
        for (let e = 0; e < E; e++) node({ id: '~xc' + l + '.' + e, k: 'chamber', p: hallP(e / E * TAU + l * 0.1, 0.5, y + step * 0.5), b: [Math.min(0.07, 0.5 * TAU / E * 0.3), step * 0.22, Math.min(0.07, 0.5 * TAU / E * 0.3)], c: '#6a5a8a', a: 0.35, d: 'L' + l + ' · ' + T('expert') + ' ' + e + ' · ' + T('not chosen for this token'), t: { layer: l, unit: e } });
        let used = 0;
        for (let e = 0; e < E; e++) { const n = S.nodes.get('E' + l + '.' + e); if (!n) continue; n.p = hallP(e / E * TAU + l * 0.1, 0.5, y + step * 0.5); const w = Math.max(0.05, Math.min(1, ((n.s0 || 0.01) - 0.006) / 0.01)); if (!used++) node({ id: '~rt' + l, k: 'router', p: [0, y + step * 0.5, 0], s: step * 0.12, c: '#e6a0ff', a: 1.2, l: l === lit || l === fl ? T('router') : '', d: 'L' + l + ' · ' + T('router') + ': ' + a.experts_per_token + ' / ' + a.experts + ' ' + T('experts per token'), t: { layer: l } }); edge('~rte' + l + '.' + e, '~rt' + l, n.id, w, '#e6a0ff'); const ch = S.nodes.get('~xc' + l + '.' + e); if (ch) { ch.a = 0.9; ch.c = '#b48cff'; ch.d = n.d; } }
      }
      // Recurrent layers: the state runs from token to token (no attention to draw).
      if (a.mixer !== 'attention') {
        const m = S.nodes.get('M' + l); let prev = null, k = 0;
        for (const [i] of hall.ang) { const s = S.nodes.get('st' + i + '.' + (l + 1)); if (s && !s.hid) { if (prev && k < 400) edge('~se' + l + '.' + k++, prev.id, s.id, 0.3, '#5ad2c8'); prev = s; } }
        if (m && m.v && m.v.length) node({ id: '~sc' + l, k: 'field', p: [0, y + step * 0.5, 0], v: m.v, g: [1, m.v.length], polar: [0.16, 0.24], ring: [0.16, 0.24], b: [0.24, step * 0.25, 0.24], l: l === lit ? T('state') : '', d: 'L' + l + ' · ' + T('state channels') + ' · ' + (m.d || ''), t: { layer: l }, fc: [0.35, 0.85, 0.8] });
      }
    }
    // Rotary positions: a ring per frequency band on the ground.
    const first = A.layers.find((x) => x.mixer === 'attention');
    if (mat || fl != null) { /* the rings would lie under the matrices or the districts */ } else if (A.positions === 'rotary' && A.band_wavelengths.length && first && first.rope) {
      const B = A.band_wavelengths.length, yg = Y(0) - 0.193; let en = null, who = '';
      const sel = S.nodes.get(S.selected), ht = (fn && fn.k === 'head' ? fn : sel && sel.k === 'head' ? sel : null);
      if (circ.heads) {
        const acc = new Array(B).fill(0); let cnt = 0;
        const addHead = (l, h) => { const st = circStat(l, h); if (st && st.bands.length === B) { st.bands.forEach((x, i) => { acc[i] += x; }); cnt++; } };
        if (ht && ht.t) { addHead(ht.t.layer, ht.t.head); who = 'L' + ht.t.layer + ' H' + ht.t.head; }
        else { const ls = lit != null ? [lit] : [...Array(L).keys()]; for (const l of ls) for (let h = 0; h < ((A.layers[l] || {}).heads || 0); h++) addHead(l, h); who = lit != null ? 'L' + lit : T('all heads'); }
        if (cnt) { const m = Math.max(1e-9, ...acc); en = acc.map((x) => x / m); }
      }
      const nt = hall.ang.size, pitch = nt > 1 ? (TAU - 0.95) / (nt - 1) : 0.2;
      for (let b = 0; b < B; b++) {
        const r = 0.3 + 0.62 * (b + 0.5) / B, wl = A.band_wavelengths[b], e = en ? en[b] : 0.35;
        node({ id: '~rp' + b, k: 'rope', p: [0, yg, 0], ring: [r - 0.003 - 0.009 * e, r + 0.003 + 0.009 * e], b: [r + 0.02, 0.002, r + 0.02], c: '#b48cff', a: 0.25 + 0.75 * e, l: b === 0 || b === B - 1 || e > 0.8 ? 'λ ' + (wl < 10 ? wl.toFixed(1) : Math.round(wl)) : '', lp: hallP(sa + 0.1, r, yg + 0.02), d: T('Rotary band') + ' ' + (b + 1) + ' / ' + B + ' · ' + T('one turn every') + ' ' + (wl < 10 ? wl.toFixed(1) : Math.round(wl)) + ' ' + T('tokens') + (en ? ' · ' + T('QK energy') + ' ' + Math.round(e * 100) + '% (' + who + ')' : '') });
        // A tick every wavelength, back from the token on stage.
        if (wl * pitch < TAU - 1 && wl >= 1.5) for (let k = 1; k <= 10 && k * wl * pitch < TAU - 1; k++) node({ id: '~rt' + b + '_' + k, k: 'rope', p: hallP(sa - k * wl * pitch, r, yg + 0.002), b: [0.004, 0.004, 0.004], c: '#d8c4ff', a: 0.6 + 0.6 * e, d: T('Rotary band') + ' ' + (b + 1) + ': ' + k + ' × ' + wl.toFixed(1) + ' ' + T('tokens') + ' ' + T('back') });
      }
    } else if (A.positions === 'learned') {
      let k = 0; for (const [i, ang] of hall.ang) if (k++ < 128) node({ id: '~pp' + i, k: 'rope', p: hallP(ang, R - 0.06, Y(0) - 0.07), b: [0.004, 0.012, 0.004], c: '#b48cff', a: 1, d: T('learned position row') + ' ' + i });
    }
    // The first token as a drain, when heads rest on it.
    if (sinkHeads && hall.ang.size) { const a0 = hall.ang.values().next().value; node({ id: '~sink', k: 'sink', p: hallP(a0, R, Y(0) - 0.15), b: [0.035, 0.004, 0.035], c: '#8a8f9c', a: 0.95, l: T('sink') + ' · ' + sinkHeads, d: sinkHeads + ' ' + T('heads rest on the first token when they have nothing to read (attention sink)') }); }
    if (first && first.sinks) for (let l = 0; l < L; l++) if (A.layers[l].sinks) node({ id: '~sk' + l, k: 'sink', p: hallP(sa + 0.3, 0.27, Y(l) + step * 0.5), s: step * 0.05, c: '#8a8f9c', d: 'L' + l + ' · ' + T('learned attention sink (an extra logit per head)') });
    // MLP districts of the layer in hand.
    const m = fl != null ? circ.mlp.get(fl) : null;
    if (m) {
      const y = Y(fl) + step * 0.72, gapA = 0.035, total = m.neurons, r0 = 0.63, r1 = 0.9;
      const act = new Map(); for (const n of S.nodes.values()) if (n.k === 'neuron' && n.t && n.t.layer === fl && !n.local) act.set(n.t.unit, n);
      const members = m.clusters.map(() => []); for (let u = 0; u < m.assign.length; u++) members[parseInt(m.assign[u], 36)].push(u);
      let a0 = sa + 0.5; const P = pal();
      m.order.forEach((c, oi) => {
        const cl = m.clusters[c], mem = members[c], span = (TAU - gapA * m.k) * cl.size / total, a1 = a0 + span;
        // The most typical neurons of the district at its rim.
        mem.sort((x, y2) => parseInt(m.typical[y2], 36) - parseInt(m.typical[x], 36));
        const rows = Math.max(4, Math.min(28, Math.round(Math.sqrt(mem.length * (r1 - r0) / Math.max(0.02, span * 0.76))))), cols = Math.ceil(mem.length / rows);
        const v = new Float32Array(mem.length), col = hueRgb(oi / m.k, S.lightTheme ? 0.38 : 0.62);
        for (let i = 0; i < mem.length; i++) { const an = act.get(mem[i]); v[i] = an ? 1 : 0.28 + 0.05 * parseInt(m.typical[mem[i]], 36); }
        node({ id: '~md' + c, k: 'field', ps: 0.018, p: [0, y, 0], v, g: [rows, cols], polar: [r1, r0], sector: [a0, a1], ring: [r0, r1], b: [r1, step * 0.02, r1], fc: col, members: mem, t: { layer: fl }, l: '', d: T('District') + ' ' + (c + 1) + ' · ' + cl.size + ' ' + T('neurons') + ' · ' + T('promotes') + ': ' + cl.promotes.map((p) => '“' + p.text + '”').join(' ') + ' · ' + T('suppresses') + ': ' + cl.suppresses.slice(0, 5).map((p) => '“' + p.text + '”').join(' ') });
        node({ id: '~ml' + c, k: 'label', p: hallP((a0 + a1) / 2, r1 + 0.03, y), b: [0.008, 0.008, 0.008], c: HEX(col), a: 1.2, l: cl.promotes.slice(0, 3).map((p) => p.text).join(' · '), lp: hallP((a0 + a1) / 2, r1 + 0.07, y + 0.01), d: T('District') + ' ' + (c + 1) + ' / ' + m.k + ' · ' + cl.size + ' ' + T('neurons') + ' · ' + cl.promotes.map((p) => '“' + p.text + '”').join(' '), t: { layer: fl } });
        // This token's strongest neurons stand in their own district.
        mem.forEach((u, i) => { const an = act.get(u); if (!an) return; const rr = r1 + (Math.floor(i / cols) + 0.5) / rows * (r0 - r1), ang = a0 + ((i % cols) + 0.5) / cols * span; an.p = [rr * Math.cos(ang), y + step * 0.06, rr * Math.sin(ang)]; });
        a0 = a1 + gapA;
      });
    }
    // The head in focus: its two matrices, its kernel, who it composes with.
    const r = circ.head;
    if (r && fn && fn.k === 'head' && fn.t && circ.headKey === fn.t.layer + '.' + fn.t.head) {
      const n = fn, e = circE(n), ang = Math.atan2(n.p[2], n.p[0]), out = [Math.cos(ang), 0, Math.sin(ang)], side = [-out[2], 0, out[0]];
      const tn = r.tokens.length, at = (k, up) => [n.p[0] + side[0] * k, n.p[1] + up, n.p[2] + side[2] * k];
      const mat = (id, k, v, title, info, fc) => {
        const c = at(k, 0);
        node({ id, k: 'field', p: c, v, g: [tn, tn], b: [e, e * 0.35, e], l: title, lp: [c[0], c[1] + e * 0.75, c[2]], d: info, fc: null, ps: e * 2 / tn * 0.62, t: { layer: n.t.layer, head: n.t.head }, names: r.tokens.map((x) => x.text) });
        node({ id: id + 'b', k: 'plate', p: [c[0], c[1] - e * 0.4, c[2]], b: [e * 1.06, e * 0.008, e * 1.06], c: fc, a: 0.16 });
        // Token names along the near edge (columns) — as many as fit.
        const stepL = Math.max(1, Math.ceil(tn / 8));
        for (let i = 0; i < tn; i += stepL) node({ id: id + 't' + i, k: 'label', p: [c[0] - e + (i + 0.5) / tn * 2 * e, c[1] - e * 0.3, c[2] + e * 1.12], s: e * 0.02, c: '#aab4c8', l: r.tokens[i].text });
      };
      mat('~qk', -e * 1.7, r.qk, 'QK · ' + T('who it looks for'), T('QK matrix: rows = the token looking, columns = the token looked at; warm = attracts, cool = repels') + ' · ' + r.note, '#b48cff');
      mat('~ov', e * 1.7, r.ov, 'OV · ' + T('what attending writes'), T('OV matrix through the unembedding: rows = the token attended to, columns = the token whose logit moves; a warm diagonal = copying') + ' · ' + r.note, '#ffd24a');
      if (r.kernel && r.kernel.length) {
        const k = r.kernel, lo = Math.min(...k), hi = Math.max(...k), w = e * 2.4 / k.length;
        k.forEach((x, i) => { const h = e * 0.06 + e * 0.6 * (hi > lo ? (x - lo) / (hi - lo) : 0); node({ id: '~kn' + i, k: 'kernel', p: [n.p[0] + side[0] * (i - k.length / 2) * w + out[0] * e * 1.4, n.p[1] - e * 0.9 + h, n.p[2] + side[2] * (i - k.length / 2) * w + out[2] * e * 1.4], b: [w * 0.38, h, w * 0.38], c: x === hi ? '#ffffff' : '#b48cff', a: x === hi ? 1.4 : 0.9, l: x === hi ? 'Δ −' + i : '', d: T('Position kernel') + ': ' + i + ' ' + T('tokens') + ' ' + T('back') + ' → ' + x.toFixed(3) }); });
      }
      for (const way of ['reads', 'read_by']) for (const w of ['q', 'k', 'v']) r[way][w].slice(0, 3).forEach((x, i) => { const id = 'H' + x.layer + '.' + x.head; if (S.nodes.has(id)) edge('~cp' + way + w + i, way === 'reads' ? id : n.id, way === 'reads' ? n.id : id, Math.min(1, 0.25 + x.times_typical * 0.12), COMPC[w]); });
    }
  }
  // A hue around the wheel at a fixed lightness (districts side by side read apart).
  function hueRgb(h, l) { const f = (n) => { const k = (n + h * 12) % 12; return l - 0.5 * Math.min(l, 1 - l) * 2 * Math.max(-1, Math.min(k - 3, 9 - k, 1)) * 0.9; }; return [f(0), f(8), f(4)]; }
  // The Labels setting (all / hover / off): kept by the app, so the desktop and every page agree.
  const LABEL_MODES = ['all', 'hover', 'off'], LABEL_NAMES = { all: 'all', hover: 'on hover and selection', off: 'off' };
  function labelsSet(mode, local) {
    if (!LABEL_MODES.includes(mode)) mode = LABEL_MODES[(LABEL_MODES.indexOf(S.labelMode || 'all') + 1) % 3];
    if (mode === S.labelMode) { labelsUi(); return; }
    S.labelMode = mode; store.set('modeldive.labels', mode); labels.key = ''; S.labelsDirty = true; S.menuDirty = true; labelsUi();
    if (!local) { send({ t: 'labels', mode }); toast(T('Labels') + ': ' + T(LABEL_NAMES[mode])); }
  }
  function labelsUi() { const b = $('labels-btn'); if (b) { b.textContent = T('Labels') + ': ' + T(LABEL_NAMES[S.labelMode || 'all']); b.classList.toggle('on', (S.labelMode || 'all') !== 'all'); } }
  function labelsInit() {
    S.labelMode = LABEL_MODES.includes(store.get('modeldive.labels')) ? store.get('modeldive.labels') : 'all';
    const b = $('labels-btn'); if (b) b.onclick = () => labelsSet();
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.ctrlKey || e.metaKey) return; if (e.key === 'l') labelsSet(); });
    labelsUi();
  }
  function circInit() { setInterval(circTick, 700); }

  // ------------------------------------------------------------------------------------------
  // Round nine: the workbench as things in the room. Focus used to open a DOM panel (2-D page
  // only; a headset had the lectern). Now the workbench is a set of panels standing in the
  // space around the part — where you are (breadcrumbs, step out), the structure of the model
  // as a tree you can open and walk (layers › heads, MLP, neurons; any row = focus on it), the
  // part's readings (its values and what the weights say), its parts to step into, its controls
  // and the pin board — each painted on its own surface and pressed with the ray (headset) or
  // the mouse (2-D page, key B or the menu: the same panels, to try them without a headset).
  // In a headset they stand on an arc around you and stay put until you turn or walk away;
  // squeezing a part and pulling it toward your face focuses on it (grab to focus).

  const wb = { show: store.get('modeldive.wb3d') === '1', pose: null, panels: new Map(), tree: { open: new Set(), top: 0 }, hot: null, at: 0, rows: [] };
  const WB = [
    // id, yaw (rad, + = right), up (m from eye), half width, half height, canvas w, h, tilt back
    ['crumbs', -0.62, 0.2, 0.3, 0.045, 1024, 154, 0],
    ['tree', -0.62, -0.17, 0.3, 0.3, 1024, 1024, 0],
    ['read', 0.62, 0.02, 0.33, 0.22, 1024, 682, 0],
    ['into', 0.62, -0.36, 0.33, 0.13, 1024, 404, 0.25],
    ['ctrl', 0, -0.47, 0.34, 0.085, 1024, 256, 0.75],
    ['pins', 0, -0.36, 0.34, 0.035, 1024, 106, 0.4],
  ];
  function wbOn() { return wb.show || (S.session && S.mode !== '2d' && focus.stack.length > 0) || (S.session && wb.treeOpen); }
  function wbAnchor(frame) {
    if (S.session && frame) {
      const head = frame.getViewerPose(S.refSpace); if (!head) return;
      const hm = head.transform.matrix, hp = [hm[12], hm[13], hm[14]]; let fw = [-hm[8], 0, -hm[10]]; const fl = len(fw) || 1; fw = [fw[0] / fl, 0, fw[2] / fl];
      const top = focus.stack.length ? focus.stack[focus.stack.length - 1].id : '';
      if (wb.pose && wb.pose.top === top) { const to = sub(wb.pose.eye, hp); if (Math.hypot(to[0], to[2]) < 0.5 && wb.pose.fw[0] * fw[0] + wb.pose.fw[2] * fw[2] > 0.3 && Math.abs(to[1]) < 0.3) return; }
      wb.pose = { eye: hp, fw, rt: [-fw[2], 0, fw[0]], up: [0, 1, 0], k: 1, top };
    } else if (!S.session) {
      // The 2-D page: the same panels, carried with the camera.
      const c = camera2d(); wb.pose = { eye: c.eye, fw: c.fw, rt: c.rt, up: c.up, k: 0.42, top: '', narrow: Math.min(1, 0.4 * canvas.width / Math.max(1, canvas.height)) };
    }
  }
  function wbQuad(spec) {
    const [, yaw0, dy, hw, hh, , , tilt] = spec, a = wb.pose, yaw = yaw0 * (a.narrow || 1), k = a.k, D = 0.95, cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
    const dir = [a.fw[0] * cy + a.rt[0] * sy, a.fw[1] * cy + a.rt[1] * sy, a.fw[2] * cy + a.rt[2] * sy], side = [a.rt[0] * cy - a.fw[0] * sy, a.rt[1] * cy - a.fw[1] * sy, a.rt[2] * cy - a.fw[2] * sy];
    const dist = tilt > 0.5 ? 0.7 : D;
    return { c: [a.eye[0] + k * (dir[0] * dist + a.up[0] * dy), a.eye[1] + k * (dir[1] * dist + a.up[1] * dy), a.eye[2] + k * (dir[2] * dist + a.up[2] * dy)], u: side.map((x) => x * hw * k), v: [0, 1, 2].map((i) => (a.up[i] * ct + dir[i] * st) * hh * k) };
  }
  // What the tree lists: the model, its layers (or the room's stages), and under an open layer
  // its heads, its MLP and this token's strongest neurons.
  function wbTreeRows() {
    const rows = [], top = focus.stack.length ? focus.stack[focus.stack.length - 1].id : S.selected;
    const add = (depth, label, node, open, key) => rows.push({ depth, label, node, open, key, on: node && node.id === top });
    add(0, S.state.model || S.title || T('Overview'), null, null, null);
    if (hall.on) {
      const toks = [...hall.ang.keys()];
      add(1, T('tokens') + ' · ' + toks.length, null, wb.tree.open.has('tok'), 'tok');
      if (wb.tree.open.has('tok')) for (const i of toks.slice(-48)) { const n = S.nodes.get('t' + i); if (n) add(2, i + ' · ' + (n.l || '·'), n); }
      const byLayer = new Map();
      for (const n of S.nodes.values()) { if (n.local || !n.t || n.t.layer == null) continue; if (n.k === 'head' || n.k === 'neuron' || n.k === 'expert' || (n.k === 'field' && /^F\d/.test(n.id))) { let a = byLayer.get(n.t.layer); if (!a) byLayer.set(n.t.layer, a = []); a.push(n); } }
      for (let l = 0; l < hall.layers; l++) {
        const ly = S.nodes.get('L' + l); if (!ly) continue; const key = 'L' + l, open = wb.tree.open.has(key);
        add(1, ly.l || key, ly, open, key);
        if (!open) continue;
        const kids = byLayer.get(l) || [];
        for (const n of kids) if (n.k === 'head') add(2, (n.l || n.id).replace(/^L\d+ /, ''), n);
        for (const n of kids) if (n.k === 'field') add(2, 'MLP' + (circ.mlp.has(l) ? ' · ' + circ.mlp.get(l).k + ' ' + T('districts') : ''), n);
        for (const n of kids) if (n.k === 'expert') add(2, n.l || n.id, n);
        for (const n of kids.filter((x) => x.k === 'neuron').slice(0, 12)) add(3, (n.l || n.id).replace(/^L\d+ /, ''), n);
      }
    } else {
      for (const n of roomStages().slice(0, 200)) add(1, n.l || n.id, n);
      let k = 0; for (const n of S.nodes.values()) if (n.k === 'panel' && n.l && k++ < 24) add(1, n.l, n);
    }
    return rows;
  }
  function wbPaint(id, c, W, H, btns) {
    const light = S.lightTheme, ink = light ? '#1f2328' : '#c9d1d9', mut = light ? '#59636e' : '#7d8590', acc = light ? '#c96a00' : '#e09a30', line = light ? '#d0d7de' : '#30363d', rtl = document.documentElement.dir === 'rtl';
    const top = focus.stack[focus.stack.length - 1], n = top && S.nodes.get(top.id), t = (n && n.t) || {};
    c.clearRect(0, 0, W, H); c.fillStyle = light ? 'rgba(246,248,250,0.97)' : 'rgba(16,20,27,0.95)'; c.beginPath(); c.roundRect ? c.roundRect(2, 2, W - 4, H - 4, 26) : c.rect(0, 0, W, H); c.fill(); c.strokeStyle = line; c.lineWidth = 3; c.stroke();
    c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'start'; c.textBaseline = 'middle';
    const X = (x) => (rtl ? W - x : x);
    const button = (x, y, w, h, label, fn, kind, left) => {
      const hot = wb.hot === id + ':' + btns.length, bx = rtl ? W - x - w : x;
      c.fillStyle = kind === 'primary' ? acc : hot ? (light ? '#dfe6ee' : '#2b3440') : (light ? '#eef1f4' : '#1d242d'); c.beginPath(); c.roundRect ? c.roundRect(bx, y, w, h, 14) : c.rect(bx, y, w, h); c.fill();
      c.strokeStyle = kind === 'on' ? acc : line; c.lineWidth = kind === 'on' ? 4 : 2; c.stroke();
      c.fillStyle = kind === 'primary' ? '#1a1206' : fn ? ink : mut; if (left) { c.textAlign = 'start'; c.fillText(label, rtl ? bx + w - 14 : bx + 14, y + h / 2 + 1, w - 24); } else { c.textAlign = 'center'; c.fillText(label, bx + w / 2, y + h / 2 + 1, w - 14); } c.textAlign = 'start';
      btns.push({ r: [bx, y, w, h], fn });
    };
    const title = (s) => { c.font = '600 26px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(s, X(26), 34, W - 52); };
    if (id === 'crumbs') {
      c.font = '600 30px system-ui, sans-serif'; let x = 22;
      const crumbs = n ? focusCrumbs(n) : [[S.state.model || T('Overview'), null]];
      crumbs.forEach(([label, fn], i) => { const s = (i ? '› ' : '') + String(label).slice(0, 22), w = Math.min(330, c.measureText(s).width + 30); if (x + w > W - 250) return; button(x, 30, w, 92, s, fn, fn ? null : 'on'); x += w + 8; });
      button(W - 236, 30, 214, 92, '⟵ ' + T('Step out'), n ? () => focusOut() : null);
    } else if (id === 'tree') {
      title(T('Structure'));
      const rows = wb.rows = wbTreeRows(), rh = 46, vis = Math.floor((H - 70 - 20) / rh);
      // Keep the part in focus in sight.
      const at = rows.findIndex((r) => r.on); if (at >= 0 && wb.tree.follow !== (top ? top.id : '')) { wb.tree.follow = top ? top.id : ''; wb.tree.top = Math.max(0, Math.min(rows.length - vis, at - (vis >> 1))); }
      wb.tree.top = Math.max(0, Math.min(Math.max(0, rows.length - vis), wb.tree.top));
      c.font = '26px system-ui, sans-serif';
      for (let i = 0; i < vis && wb.tree.top + i < rows.length; i++) {
        const r = rows[wb.tree.top + i], y = 62 + i * rh, x = 22 + r.depth * 38, w = W - 110 - x;
        const label = (r.open == null ? (r.node ? '· ' : '') : r.open ? '▾ ' : '▸ ') + r.label;
        button(x, y, w, rh - 6, label.slice(0, 44), r.node ? () => focusOnPart(r.node, true) : r.key ? () => wbToggle(r.key) : null, r.on ? 'on' : null, true);
        if (r.node && r.key) button(x + w + 4, y, 0, 0, '', null);
        if (r.key && r.node) { btns.pop(); const bx = rtl ? 22 : W - 104; c.fillStyle = mut; c.textAlign = 'center'; c.fillText(r.open ? '▾' : '▸', bx + 14, y + rh / 2 - 2); c.textAlign = 'start'; btns.push({ r: [bx - 14, y, 56, rh - 6], fn: () => wbToggle(r.key) }); }
      }
      button(W - 70, 60, 50, 80, '▲', wb.tree.top > 0 ? () => { wb.tree.top -= vis - 2; } : null);
      button(W - 70, H - 100, 50, 80, '▼', wb.tree.top + vis < rows.length ? () => { wb.tree.top += vis - 2; } : null);
      c.fillStyle = mut; c.font = '20px system-ui, sans-serif'; c.textAlign = 'end'; c.fillText(rows.length + ' ' + T('parts'), X(W - 90), 34); c.textAlign = 'start';
    } else if (id === 'read') {
      if (!n) { title(T('Choose a part, then focus on it')); c.font = '24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T('Squeeze a part and pull it toward you, or pick it in the tree.'), X(26), 84, W - 52); return; }
      c.font = '600 32px system-ui, sans-serif'; c.fillStyle = ink; c.fillText(partTitle(n).slice(0, 52), X(26), 40, W - 52);
      const lines = []; for (const part of (n.d || '').split('\n')) lines.push([part, mut]);
      if (n.k === 'neuron' && neuron.text && neuron.key === t.layer + '.' + t.unit) for (const l of neuron.text.split('\n')) lines.push([l, ink]);
      for (const l of circLines(n)) lines.push([l, ink]);
      let y = 86; const chart = n.v && n.v.length > 1 && n.k !== 'head';
      if (chart) { paintChart(c, n, 26, 66, W - 52, 150, false); y = 240; }
      c.font = '22px system-ui, sans-serif';
      for (const [text, col] of lines) {
        // Wrapped to the panel.
        const words = String(text).split(' '); let row = '';
        for (const w of words) { if (c.measureText(row + w).width > W - 60 && row) { if (y > H - 24) break; c.fillStyle = col; c.fillText(row, X(26), y, W - 52); y += 28; row = ''; } row += w + ' '; }
        if (y > H - 24) break; if (row.trim()) { c.fillStyle = col; c.fillText(row, X(26), y, W - 52); y += 31; }
      }
    } else if (id === 'into') {
      title(T('Step in'));
      let kids = [];
      if (n) {
        if (n.k === 'layer' || (n.k === 'terrain' && /^S\d+$/.test(n.id))) kids = [...S.nodes.values()].filter((x) => x.t && x.t.layer === t.layer && (x.k === 'head' || (x.k === 'field' && /^F/.test(x.id)) || (x.k === 'panel' && /^[AC]\d/.test(x.id)))).slice(0, 24);
        else if (n.k === 'head' || (n.k === 'field' && /^F/.test(n.id))) kids = [...S.nodes.values()].filter((x) => x.k === 'neuron' && !x.local && x.t && x.t.layer === t.layer).slice(0, 24);
        else if (n.k === 'token') kids = [...S.nodes.values()].filter((x) => x.k === 'stream' && x.t && x.t.token === t.token).slice(0, 24);
      }
      c.font = '24px system-ui, sans-serif'; const bw = (W - 44 - 5 * 8) / 6;
      kids.forEach((k, i) => button(22 + (i % 6) * (bw + 8), 64 + Math.floor(i / 6) * 82, bw, 72, (k.l || k.id).replace(/^L\d+ /, '').split(' · ')[0].slice(0, 12), () => focusOnPart(k, true)));
      if (!kids.length) { c.fillStyle = mut; c.fillText(n ? T('nothing smaller to step into') : '', X(26), 96, W - 52); }
    } else if (id === 'ctrl') {
      c.font = '600 28px system-ui, sans-serif';
      const list = [];
      if (n) {
        if (n.k === 'head') list.push(['Silence (re-run)', silenceSel, 'primary'], ['Head ×0.5 (re-run)', () => steerSel(0.5)], ['Head ×2 (re-run)', () => steerSel(2)]);
        else if (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id))) list.push(['Silence (re-run)', silenceSel, 'primary']);
        else if (n.k === 'neuron') list.push(['Neuron +10 (re-run)', () => (n.local ? intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: 10 }) : steerSel(10)), 'primary'], ['Neuron −10 (re-run)', () => (n.local ? intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: -10 }) : steerSel(-10))]);
        if (S.nodes.has('P.compare')) list.push(['Clear interventions', () => intervene({ clear: true })]);
        list.push(['Pin', () => { if (!focus.pins.includes(n.id)) focus.pins.push(n.id); }]);
        if (t.layer != null && hall.on) list.push(['Walk in', () => goInside(t.layer)]);
      } else { const s = S.nodes.get(S.selected); list.push(['Focus on the chosen part', s ? () => focusOnPart(s, true) : null]); }
      const bw = (W - 44 - (list.length - 1) * 10) / Math.max(1, list.length);
      list.forEach(([label, fn, kind], i) => button(22 + i * (bw + 10), 24, bw, 110, T(label), fn ? () => { S.feedbackFrom = performance.now(); fn(); } : null, kind));
      const cmp = S.nodes.get('P.compare'); c.font = '24px system-ui, sans-serif'; c.fillStyle = acc; if (cmp && cmp.d) cmp.d.split(' · ').slice(-2).forEach((l, i) => c.fillText(l.slice(0, 80), X(26), 168 + i * 32, W - 52));
    } else if (id === 'pins') {
      c.font = '24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T('Pinned') + ':', X(22), H / 2, 120);
      let x = 150; for (const pid of focus.pins.slice(-6)) { const m = S.nodes.get(pid), s = m ? partTitle(m).slice(0, 18) + (m.v && m.v.length ? ' · ' + fmt(m.v[0]) : '') : pid, w = Math.min(260, c.measureText(s).width + 28); button(x, 16, w, H - 32, s, m ? () => focusOnPart(m) : null); x += w + 8; }
      if (!focus.pins.length) { c.fillText('—', X(150), H / 2); }
    }
  }
  function wbToggle(key) { if (wb.tree.open.has(key)) wb.tree.open.delete(key); else wb.tree.open.add(key); }
  function wbPanel(spec) {
    const id = spec[0]; let p = wb.panels.get(id);
    if (!p) { p = { id, cv: document.createElement('canvas'), tex: gl.createTexture(), key: null, btns: [], at: 0 }; p.cv.width = spec[5]; p.cv.height = spec[6]; p.ctx = p.cv.getContext('2d'); wb.panels.set(id, p); }
    p.spec = spec; p.q = wbQuad(spec);
    const top = focus.stack[focus.stack.length - 1], n = top && S.nodes.get(top.id), now = performance.now();
    const key = [S.lightTheme, top && top.id, n && n.d, n && n.l, focus.stack.length, focus.pins.join(), wb.hot && wb.hot.startsWith(id) ? wb.hot : '', id === 'tree' ? wb.tree.top + [...wb.tree.open].join() + hall.layers + S.nodes.size : '', id === 'read' ? (circ.head ? 1 : 0) + (circ.ex ? circ.ex.status + (circ.ex.progress || '') : '') + neuron.text + circ.mlp.size : '', S.nodes.has('P.compare') ? S.nodes.get('P.compare').d : ''].join('|');
    if (key !== p.key && now - p.at > 120) {
      p.key = key; p.at = now; p.btns = [];
      wbPaint(id, p.ctx, p.cv.width, p.cv.height, p.btns);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, p.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, p.cv); gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    return p;
  }
  // Drawn with the scene's other quads (the caller has the quad program bound, world space).
  function wbDraw(frame) {
    if (!wbOn()) return false;
    wbAnchor(frame); if (!wb.pose) return false;
    gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 0.97);
    gl.uniform1f(quadProg.u.uScale, 1);
    if (!S.session) gl.disable(gl.DEPTH_TEST);
    for (const spec of WB) { const p = wbPanel(spec); gl.bindTexture(gl.TEXTURE_2D, p.tex); gl.uniform3fv(quadProg.u.uC, p.q.c); gl.uniform3fv(quadProg.u.uU, p.q.u); gl.uniform3fv(quadProg.u.uV, p.q.v); gl.drawArrays(gl.TRIANGLES, 0, 6); }
    if (!S.session) gl.enable(gl.DEPTH_TEST);
    gl.uniform1f(quadProg.u.uScale, modelScale());
    return true;
  }
  function wbPick(o, d) {
    if (!wbOn() || !wb.pose) return null; let best = null;
    for (const p of wb.panels.values()) {
      const q = p.q; if (!q) continue;
      const nrm = [q.u[1] * q.v[2] - q.u[2] * q.v[1], q.u[2] * q.v[0] - q.u[0] * q.v[2], q.u[0] * q.v[1] - q.u[1] * q.v[0]], den = dot(nrm, d); if (Math.abs(den) < 1e-12) continue;
      const tt = dot(nrm, sub(q.c, o)) / den; if (tt < 0 || (best && tt > best.t)) continue;
      const rel = sub([o[0] + d[0] * tt, o[1] + d[1] * tt, o[2] + d[2] * tt], q.c), a = dot(rel, q.u) / dot(q.u, q.u), b = dot(rel, q.v) / dot(q.v, q.v);
      if (Math.abs(a) > 1 || Math.abs(b) > 1) continue;
      const px = (a + 1) / 2 * p.cv.width, py = (1 - b) / 2 * p.cv.height;
      best = { panel: p, t: tt, btn: p.btns.findIndex((m) => m.fn && px >= m.r[0] && px <= m.r[0] + m.r[2] && py >= m.r[1] && py <= m.r[1] + m.r[3]) };
    }
    return best;
  }
  function wbPress(h) { if (!h || h.btn < 0) return false; const b = h.panel.btns[h.btn]; try { b.fn(); } catch (e) { console.error(e); } for (const p of wb.panels.values()) p.key = null; S.menuDirty = true; return true; }
  function wbHover(h) { const k = h && h.btn >= 0 ? h.panel.id + ':' + h.btn : null; if (k !== wb.hot) wb.hot = k; }
  function wbRay2d(x, y) {
    const c = camera2d(), r = canvas.getBoundingClientRect(), nx = ((x - r.left) / r.width) * 2 - 1, ny = 1 - ((y - r.top) / r.height) * 2, th = Math.tan(0.5), as = r.width / r.height;
    return { o: c.eye, d: [c.fw[0] + (c.rt[0] * nx * as + c.up[0] * ny) * th, c.fw[1] + (c.rt[1] * nx * as + c.up[1] * ny) * th, c.fw[2] + (c.rt[2] * nx * as + c.up[2] * ny) * th] };
  }
  function wbShow(on) { wb.show = on == null ? !wb.show : on; store.set('modeldive.wb3d', wb.show ? '1' : '0'); const f = $('focus'); if (f) f.classList.toggle('wb3d', wb.show); }
  // Grab to focus: a squeezed part let go nearer your face than it was picked up (and within
  // half a metre of it) is what you want to look at.
  function wbGrabStart(src, frame) { const head = frame.getViewerPose(S.refSpace), p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (head && p) return len(sub([p.position.x, p.position.y, p.position.z], [head.transform.position.x, head.transform.position.y, head.transform.position.z])); return null; }
  function wbGrabEnd(g, src, frame) {
    if (!g || g.d0 == null || !g.node) return false;
    const d1 = wbGrabStart(src, frame); if (d1 == null || !wbPulled(g.d0, d1)) return false;
    g.x = [0, 0, 0]; g.v = [0, 0, 0]; g.held = false; offs.dirty = true; haptic(src, 0.8);
    focusOnPart(g.node, true); toast(T('Focus') + ': ' + partTitle(g.node)); return true;
  }
  const wbPulled = (d0, d1) => d1 < 0.5 && d0 - d1 > 0.12;
  function wbInit() {
    // The 2-D page: the mouse presses the panels when they are shown.
    canvas.addEventListener('pointerdown', (e) => { if (!wb.show || S.session) return; const r = wbRay2d(e.clientX, e.clientY), h = wbPick(r.o, r.d); if (h) { e.stopImmediatePropagation(); e.preventDefault(); wbPress(h); wb.ate = true; } else wb.ate = false; }, true);
    for (const ev of ['click', 'dblclick', 'pointerup']) canvas.addEventListener(ev, (e) => { if (wb.ate) { e.stopImmediatePropagation(); if (ev === 'click') wb.ate = false; } }, true);
    canvas.addEventListener('pointermove', (e) => { if (!wb.show || S.session) return; const r = wbRay2d(e.clientX, e.clientY); wbHover(wbPick(r.o, r.d)); }, true);
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === 'B') wbShow(); });
    wbShow(wb.show);
  }

  // ------------------------------------------------------------------------------------------
  // Start

  async function detect() {
    if (navigator.xr) {
      S.caps.vr = await navigator.xr.isSessionSupported('immersive-vr').catch(() => false);
      S.caps.ar = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
    }
    const a = document.createElement('a');
    S.caps.quicklook = !!(a.relList && a.relList.supports && a.relList.supports('ar'));
    $('enter-vr').hidden = !S.caps.vr;
    $('enter-ar').hidden = !S.caps.ar;
    // No live passthrough (Vision Pro Safari today, iPhone, iPad): the scene in the room as a still copy.
    $('quicklook').hidden = !(S.caps.quicklook && !S.caps.ar);
    if (!window.isSecureContext) toast(T('This page is not a secure context: headsets need HTTPS (or the USB cable link) for VR.'), 8000);
  }

  async function boot() {
    try {
      const r = await fetch('/strings.json');
      if (r.ok) { const j = await r.json(); S.strings = j.strings || {}; if (j.dir) document.documentElement.dir = j.dir; if (j.lang) document.documentElement.lang = j.lang; }
    } catch (_) {}
    for (const el of document.querySelectorAll('[data-t]')) el.textContent = T(el.dataset.t);
    for (const e2 of document.querySelectorAll('[data-ph]')) e2.placeholder = T(e2.dataset.ph);
    for (const e3 of document.querySelectorAll('[aria-label]')) e3.setAttribute('aria-label', T(e3.getAttribute('aria-label')));
    applyTheme();
    if (window.matchMedia) matchMedia('(prefers-color-scheme: light)').addEventListener('change', applyTheme);
    if ('serviceWorker' in navigator && window.isSecureContext) navigator.serviceWorker.register('/sw.js').catch(() => {});
    $('enter-vr').onclick = () => enterXR('immersive-vr');
    $('enter-ar').onclick = () => enterXR('immersive-ar');
    $('quicklook').addEventListener('click', (e) => { if (!$('quicklook').href.includes('ticket=')) { e.preventDefault(); send({ t: 'ticket' }); } else setTimeout(() => { $('quicklook').href = '#'; }, 1000); });
    $('pair').onclick = () => pair({ code: $('code').value.trim() });
    $('code').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('pair').click(); });
    $('code').addEventListener('input', () => {
      const clean = $('code').value.replace(/\D/g, '').slice(0, 6);
      if ($('code').value !== clean) $('code').value = clean;
      if (clean.length === 6) pair({ code: clean });
    });
    for (const b of document.querySelectorAll('#pair-pad button')) {
      b.onclick = () => {
        const d = b.dataset.d;
        const cur = $('code').value.replace(/\D/g, '');
        if (d === 'clear') $('code').value = '';
        else if (d === 'back') $('code').value = cur.slice(0, -1);
        else if (cur.length < 6) {
          const next = cur + d;
          $('code').value = next;
          if (next.length === 6) pair({ code: next });
        }
      };
    }
    S.lastPrompt = store.get('modeldive.prompt') || '';
    $('menu-toggle').onclick = () => { $('menu').hidden = !$('menu').hidden; const t = $('tools-tray'); if (t && !$('menu').hidden) t.hidden = true; panelsUi(); };
    if ($('tools-toggle')) $('tools-toggle').onclick = () => {
      const t = $('tools-tray'); if (!t) return;
      t.hidden = !t.hidden;
      $('tools-toggle').setAttribute('aria-expanded', String(!t.hidden));
      $('tools-toggle').classList.toggle('on', !t.hidden);
      if (!t.hidden) $('menu').hidden = true;
    };
    if ($('info-close')) $('info-close').onclick = () => { $('info').hidden = true; S.selected = null; S.labelsDirty = true; };
    if ($('console-fab')) $('console-fab').onclick = () => setConsoleOpen(true);
    // Add a clean collapse button to both docks so users can tuck the console away in 1 tap.
    for (const barId of ['dk-path', 'rd-bar']) {
      const bar = $(barId);
      if (bar && !bar.querySelector('.dk-close')) {
        const b = el('button', 'dk-close', '✕');
        b.type = 'button'; b.title = T('Hide console'); b.setAttribute('aria-label', T('Hide console')); b.style.marginInlineStart = '4px';
        b.onclick = () => setConsoleOpen(false);
        bar.appendChild(b);
      }
    }
    for (const b of document.querySelectorAll('#menu .tabs button')) b.onclick = () => { S.tab = b.dataset.tab; panelsUi(); };
    addEventListener('keydown', (e) => {
      if (/INPUT|TEXTAREA/.test(e.target.tagName)) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); (e.shiftKey ? redo : undo)(); }
      else if (e.key === 'i') isolateSelected(); else if (e.key === 'h') hideSelected(); else if (e.key === 'Escape') showAll();
      else if (e.key === 'c') toggleCollapse(); else if (e.key === 'b') addBookmark(); else if (e.key === '/') { e.preventDefault(); $('menu').hidden = false; S.tab = 'find'; panelsUi(); }
      else if (e.key === '[') stepToken(-1); else if (e.key === ']') stepToken(1);
      else if (e.key === 'PageUp') { e.preventDefault(); elevator(1); } else if (e.key === 'PageDown') { e.preventDefault(); elevator(-1); }
      else if (e.key === 'r') rideToken(); else if (e.key === 'o') popOut(); else if (e.key === 'n') { if (hall.on || !roomKind()) goInside(inside.layer); else roomWalk(null); }
      else if (e.key === '1') visit('tokens'); else if (e.key === '2') visit('embedding'); else if (e.key === '3') visit('space'); else if (e.key === '4') visit('model'); else if (e.key === '5') visit('output');
      else if (e.key === 'x') silenceSel(); else if (e.key === '-') steerSel(0.5); else if (e.key === '=') steerSel(2); else if (e.key === '0') intervene({ clear: true });
      else if (e.key === 'f') { const n = S.nodes.get(S.selected); if (n) flyTo(n.p, Math.max(0.25, orbit.dist * 0.35)); }
    });
    $('views').onchange = (e) => send({ t: 'open', id: 'open' + Date.now(), view: e.target.value });
    await detect();
    const m = /pair=([0-9a-f]+)/.exec(location.hash);
    authToken = tokenStore.get();
    if (m) {
      history.replaceState(null, '', location.pathname);
      await pair({ secret: m[1] });
    } else connect();
    requestAnimationFrame(frame2d);
  }

  // For tests and debugging in a desktop browser (read-only view of the client state).
  // Frame cost without the browser's frame pacing (a hidden pane throttles requestAnimationFrame).
  function bench(n) {
    const t0 = performance.now(); S.dirty = true; rebuild(); gl.finish(); const t1 = performance.now();
    const cam = camera2d();
    for (let i = 0; i < n; i++) drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []);
    gl.finish();
    const frame_ms = +((performance.now() - t1) / n).toFixed(2);
    // Dragging a part (physics every frame): offsets only, no rebuild.
    let drag_ms = null, dragRebuilds = null;
    const layer = [...S.nodes.values()].find((x) => x.k === 'layer');
    if (layer) {
      const g = grabPart(layer, null), t2 = performance.now(), r0 = S.rebuilds;
      for (let i = 0; i < n; i++) { holdPart(g, [0.001 * i, 0, 0]); drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []); }
      gl.finish(); drag_ms = +((performance.now() - t2) / n).toFixed(2); dragRebuilds = S.rebuilds - r0;
      phys.clear(); offs.dirty = true;
    }
    // Hover change (labels only, no rebuild).
    const t3 = performance.now();
    const ids = [...S.nodes.keys()];
    for (let i = 0; i < n; i++) { S.hover = ids[i % ids.length]; labels.key = ''; S.labelsDirty = true; drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []); }
    gl.finish(); const hover_ms = +((performance.now() - t3) / n).toFixed(2); S.hover = null;
    return { rebuild_ms: +(t1 - t0).toFixed(1), frame_ms, drag_frame_ms: drag_ms, hover_frame_ms: hover_ms, rebuilds_during_drag: dragRebuilds, canvas: [canvas.width, canvas.height] };
  }
  // Whole 2-D frames (scene + post: bloom, AO, DOF, fog) to the GPU's end, effects on and off.
  function fxBench(n) {
    const run = (fx) => {
      S.fx = fx; const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      const out = [];
      for (let i = 0; i < n; i++) {
        const t0 = performance.now();
        post.active = setupPost(w, h); gl.bindFramebuffer(gl.FRAMEBUFFER, post.msaa); gl.viewport(0, 0, w, h); gl.clearColor(...BG(), 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        const c = camera2d(), pr = M.persp(1.0, w / Math.max(1, h), 0.01, 200);
        post.cam = { proj: pr, view: c.view, near: 0.01, far: 200, focus: orbit.dist };
        drawScene(pr, c.view, []); finishPost(w, h); gl.finish();
        out.push(performance.now() - t0);
      }
      out.sort((a, b) => a - b); return { median_ms: +out[n >> 1].toFixed(2), p90_ms: +out[Math.floor(n * 0.9)].toFixed(2) };
    };
    const on = run(true), off = run(false); S.fx = true;
    return { fx_on: on, fx_off: off, canvas: [canvas.width, canvas.height] };
  }
  window.__modeldive = { labelsSet, state: S, applyTheme, flyTo, orbit, wb, wbShow, wbPick, wbPress, wbRay2d, wbTreeRows, wbPulled, WB, SDF, sdfSlot, circ, circLines, circFocus, focus, focusOnPart, focusOut, partFind, commandBar, lab, legendUi2, legendRows, neuronAsk, ROLE, vcon, vconTexture, vrRooms, emb, embNeighbours, embAnalogy, embDirection, embSteer, embSelect, embCompare, embAlign, embProjection, lassoPick, tk, tkType, ask, visitTyping, shot, samplerLocal, world, worldMap, openRoom, portalTargets, room, roomWalk, roomOverview, roomStages, roomKind, roomBox, visit, cloud, cloudFind, hall, hud, pick2d, choose, fit, camera2d, fxBench, alignMove, findFinders, markerCorners, radial2d, linkLines, saveRoom, loadRoom, roomJson, ar, shelve, phys, grabPart, holdPart, releasePart, goInside, elevator, rideToken, popOut, inside, orbit, selectRule, targets, scaleSel, silenceSel, intervene, flyTo, bench, S, visible, search, commands, panelNodes, undo, redo, isolateSelected, showAll, pinRun, runPrompt };
  hudInit(); roomInit(); worldInit(); embInit(); detailInit(); focusInit(); circInit(); wbInit(); labelsInit();
  boot();
})();
