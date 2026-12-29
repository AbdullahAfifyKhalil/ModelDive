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
    speed: 1,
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
  S.lefty = store.get('modeldive.lefty') === '1';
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
  // The world comes in the app's own colours. When the app is light and this page is dark, its
  // pale boards and paths would glare: they take the dark page's shade. Colours stay as they are.
  const glares = (n) => S.family === 'way' && !S.lightTheme && S.state.dark === false && n.id !== 'in';
  const shaded = (c) => { const hi = Math.max(...c), lo = Math.min(...c); return lo > 0.6 && hi - lo < 0.14 ? c.map((x) => 0.98 - 0.88 * x) : c; };
  function paletteColor(n, c) {
    const P = pal(), t = n.t || {};
    if ((S.style === 'table' || S.family === 'way') && n.k === 'layer') return calm(c);   // Mindbreaker: a piece's colour says which one it is, or how much it matters; in the world, how strong it is
    if (n.k === 'layer' && !hall.on && t.layer != null && t.layer === S.state.layer) return P.sel;
    if (n.k === 'layer') { const L = layerCountCached(); const f = L > 1 ? (t.layer || 0) / (L - 1) : 0; return f < 0.5 ? mix3(P.layer[0], P.layer[1], f * 2) : mix3(P.layer[1], P.layer[2], f * 2 - 1); }
    if (n.k === 'head') { if (S.colourBy === 'dla') return c; const ro = roleOf(n); if (ro >= 0 && S.colourBy === 'default') { const rc = ROLE[ro][1], k = 0.55 + 0.45 * (n.v[0] || 0); return S.lightTheme ? rc.map((x) => x * 0.72 * k) : rc.map((x) => x * k); } const v = n.v && n.v.length ? n.v[0] : 0; return mix3(P.head[0], P.head[1], hall.on ? v * v : Math.sqrt(v)); }
    if (n.k === 'token') return n.c === '#96beff' ? P.prompt : P.token;
    if (n.k === 'kv') return P.kv;
    if (n.k === 'equation' && n.x) return S.lightTheme ? [0.9, 0.92, 0.95] : [0.07, 0.1, 0.16];   // a board; its frame has the colour
    if (n.k === 'block') return n.x ? c : P.block;   // built of its own weights: a dark wall behind them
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
    if (S.session) { note.text = String(msg); note.until = performance.now() + (ms || 3500); }
  }
  // The same words in a headset, where the page is not seen: a line below your eyes that follows
  // your head slowly.
  const note = { text: '', until: 0, drawn: null, tex: null, c: null, fw: null };
  function drawNote(proj, view) {
    const h = S.lastHeadPose, left = note.until - performance.now(); if (!h || left <= 0 || !note.text) { note.c = null; return; }
    if (note.drawn !== note.text) {
      note.cv = note.cv || document.createElement('canvas'); note.cv.width = 1024; note.cv.height = 160;
      const c = note.cv.getContext('2d'), rtl = document.documentElement.dir === 'rtl'; c.clearRect(0, 0, 1024, 160); c.font = '600 38px system-ui, sans-serif'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'center'; c.textBaseline = 'middle';
      const rows = ['']; for (const w of note.text.split(/\s+/)) { const r = rows[rows.length - 1]; if (r && c.measureText(r + ' ' + w).width > 940) { if (rows.length > 1) { rows[1] += '…'; break; } rows.push(w); } else rows[rows.length - 1] = r ? r + ' ' + w : w; }
      const wide = Math.min(1016, Math.max(...rows.map((r) => c.measureText(r).width)) + 72), tall = rows.length > 1 ? 144 : 84;
      c.fillStyle = 'rgba(10,16,28,0.92)'; c.strokeStyle = 'rgba(56,189,248,0.6)'; c.lineWidth = 3; c.beginPath(); c.roundRect(512 - wide / 2, 80 - tall / 2, wide, tall, 36); c.fill(); c.stroke();
      c.fillStyle = '#f0f6fc'; rows.forEach((r, i) => c.fillText(r, 512, 80 + (i - (rows.length - 1) / 2) * 50, 960));
      note.tex = note.tex || gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, note.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, note.cv); gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      note.drawn = note.text;
    }
    note.fw = note.c ? norm(note.fw.map((x, i) => x + (h.fw[i] - x) * 0.05)) : [...h.fw];
    const f = note.fw; note.c = [h.p[0] + f[0] * 0.9, h.p[1] + (S.menuOpen ? 0.14 : -0.33), h.p[2] + f[2] * 0.9];
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, Math.min(1, left / 300)); gl.activeTexture(gl.TEXTURE0); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, note.tex);
    gl.uniform3fv(quadProg.u.uC, note.c); gl.uniform3fv(quadProg.u.uU, [-f[2] * 0.3, 0, f[0] * 0.3]); gl.uniform3fv(quadProg.u.uV, [0, 0.047, 0]);
    gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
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
       float grain = 0.985 + 0.03 * hash(floor(P * 900.0));
       vec3 lc = dot(uLightCol, uLightCol) > 0.0 ? uLightCol : vec3(1.0);
       vec3 c = ((diff * 3.2 * nl + spec * 2.2 * nl) * lc + amb) * grain + rim * mix(base, vec3(0.6, 0.8, 1.0), 0.2) * 0.6 + base * emit;
       float f = clamp((dist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85);
       c = mix(c, uFog.rgb, f);
       if (uTone < 0.5) return c;
       // Tone mapping pales strong colours: give them their strength back, greys stay grey.
       c = aces(c); return clamp(mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))), c, 1.45), 0.0, 1.0);
     }`;
  // Instanced meshes (smooth icospheres, rounded slabs). Instances morph from their previous
  // place and size (uMorph 0 → 1) so changes flow instead of jumping; active parts pulse.
  const meshProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor;
     layout(location=2) in vec3 iOff; layout(location=3) in vec3 iScale; layout(location=4) in vec4 iCol;
     layout(location=5) in vec3 iPrev; layout(location=6) in vec3 iPrevScale; layout(location=7) in float iNode;
     uniform mat4 uProj, uView, uModel; uniform int uHi, uSel; uniform float uMorph, uTime;
     uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     vec3 midOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024 + textureSize(uOffTex, 0).y / 2), 0).xyz; }
     out vec3 vNor; out vec4 vCol; out float vGlow; out float vDist; out vec3 vWorld; out float vEmit; out float vLy;
     void main() {
       float m = uMorph * uMorph * (3.0 - 2.0 * uMorph);
       // Grab offsets and per-part scale live in a small texture (one texel per node), so
       // physics and resizing never rebuild the instance buffers.
       vec4 go = offOf(iNode);
       vec3 at = mix(iPrev, iOff, m), sc = mix(iPrevScale, iScale, m) * go.w;
       // What a part is built of grows with it, about the part's middle.
       if (go.w != 1.0 && iNode > 0.5) { vec3 c = midOf(iNode); at = c + (at - c) * go.w; }
       vec3 off = at + go.xyz;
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
       p.xy += n * aSide.x * max(aSide.z * uWidth, -p.z * 0.0009);
       vCol = aCol; vU = aSide.y; vAcross = aSide.x; vDist = -p.z; vWorld = (inverse(uView) * p).xyz;
       gl_Position = uProj * p;
     }`,
    `in vec4 vCol; in float vU; in float vAcross; in float vDist; in vec3 vWorld; uniform float uTime; uniform vec4 uFog; uniform float uTone; uniform float uInk; uniform float uGain; uniform float uMax, uFlow; out vec4 o;
     vec3 aces(vec3 x) { return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0); }
     void main() {
       float core = 1.0 - vAcross * vAcross;
       if (uMax > 0.5) {
         // In a headset: a round cable with an edge, not a haze; it does not dissolve when you come near.
         if (vDist < 0.05) discard; float r = sqrt(max(0.0, core)), run = uFlow * smoothstep(0.90, 1.0, sin((vCol.a * 7.0 + vU) * 6.2832 - uTime * 4.0));
         vec3 k = vCol.rgb * uGain * (0.35 + 0.9 * vCol.a) * (0.25 + 1.15 * r) + vec3(0.16) * pow(r, 18.0) * vCol.a + vCol.rgb * run * 0.7 * r;
         k = mix(k, uFog.rgb, clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.85)); o = vec4(uTone > 0.5 ? aces(k) : k, 1.0); return; }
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
     uniform mat4 uProj, uView, uModel; uniform float uSwell, uTime; out vec3 vNor; out vec4 vCol; out float vDist; out vec3 vWorld;
     void main() {
       // The swell runs outwards from the core while the model works, larger where the weights are.
       float ph = length(aPos.xz) * 34.0 - uTime * 3.6 + aPos.y * 9.0, big = clamp(dot(aCol.rgb, vec3(0.7)), 0.15, 1.0), sw = uSwell * big;
       vec3 pw = aPos + vec3(0.0, sw * 0.016 * (0.5 + 0.5 * sin(ph)), 0.0); vec2 rd = aPos.xz / max(1e-4, length(aPos.xz));
       vec3 nw = normalize(aNor + vec3(-rd.x, 0.0, -rd.y) * sw * 0.27 * cos(ph));
       vec4 w = uModel * vec4(pw, 1.0); vNor = mat3(uModel) * nw; vCol = vec4(aCol.rgb * (1.0 + sw * 0.5 * max(0.0, sin(ph))), aCol.a); vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vDist; in vec3 vWorld; out vec4 o;
     ` + LIGHT + `
     void main() { vec3 N = normalize(vNor);
       // A glow below nothing asks for a dull, dark body (stands, the cockpit): no bright rim.
       if (vCol.a < 0.0) { vec3 M = gl_FrontFacing ? N : -N; o = vec4(vCol.rgb * (0.45 + 0.9 * max(0.0, dot(M, normalize(vec3(0.35, 1.0, 0.5))))), 1.0); return; }
       o = vec4(shade(vCol.rgb, gl_FrontFacing ? N : -N, vWorld, 0.55, 0.05, vCol.a * 0.9, vDist), 1.0); }`
  );
  const lineProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol;
     uniform mat4 uProj, uView, uModel; out vec4 vCol;
     void main() { vCol = aCol; gl_Position = uProj * uView * uModel * vec4(aPos, 1.0); }`,
    `in vec4 vCol; out vec4 o; void main() { o = vCol; }`
  );
  // The same line list in a headset: one pixel is a hair there and shimmers, so each line is a
  // ribbon that faces the eye, about a tenth of a degree wide and never thinner than uMin metres.
  const beamProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec4 aCa; layout(location=2) in vec3 aB; layout(location=3) in vec4 aCb;
     uniform mat4 uProj, uView; uniform float uMin; out vec4 vCol; out float vAcross;
     void main() {
       vec3 a = (uView * vec4(aA, 1.0)).xyz, b = (uView * vec4(aB, 1.0)).xyz;
       if (a.z > -0.03 && b.z < -0.03) a = mix(a, b, (a.z + 0.03) / (a.z - b.z)); else if (b.z > -0.03 && a.z < -0.03) b = mix(b, a, (b.z + 0.03) / (b.z - a.z));
       int k = gl_VertexID; float end = (k == 1 || k == 2 || k == 4) ? 1.0 : 0.0, side = (k == 0 || k == 1 || k == 3) ? -1.0 : 1.0;
       vec3 p = mix(a, b, end), n = cross(b - a, p); n = length(n) > 1e-7 ? normalize(n) : vec3(1.0, 0.0, 0.0);
       p += n * side * max(uMin, -p.z * 0.0011);
       vCol = mix(aCa, aCb, end); vAcross = side; gl_Position = uProj * vec4(p, 1.0);
     }`,
    `in vec4 vCol; in float vAcross; out vec4 o; void main() { o = vec4(vCol.rgb, vCol.a * (1.0 - smoothstep(0.35, 1.0, abs(vAcross)))); }`
  );
  // Dense fields (hidden channels, KV cache): one glowing point per real value, additive.
  const pointProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aCol; layout(location=2) in float aSize; layout(location=3) in float aNode;
     uniform mat4 uProj, uView, uModel; uniform float uPx, uWave, uSwell, uTime; out vec4 vCol; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     void main() { float ph = length(aPos.xz) * 26.0 - uTime * 3.6 + atan(aPos.z, aPos.x) * 5.0; vec4 v = uView * uModel * vec4(aPos + offOf(aNode).xyz + vec3(0.0, uSwell * 0.012 * aCol.a * sin(ph), 0.0), 1.0); gl_Position = uProj * v; float wv = exp(-pow((aPos.y - uWave) / 0.06, 2.0)) + uSwell * 0.25 * max(0.0, sin(ph)); gl_PointSize = clamp(aSize * (1.0 + wv) * uPx / max(0.05, -v.z), 1.0, 48.0); vCol = vec4(aCol.rgb, aCol.a * (1.0 + 3.0 * wv)); }`,
    `in vec4 vCol; uniform float uGain, uPre; out vec4 o; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float g = exp(-r * 3.0); o = vec4(vCol.rgb * (0.6 + 0.8 * g), vCol.a * g * uGain); if (uPre > 0.5) { o.a = min(o.a, 0.8); o.rgb = min(o.rgb, 1.0) * o.a; } }`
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

  function icosphere(levels = 3) {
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
    for (let level = 0; level < levels; level++) {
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
    return { vao, vb, ib, count: verts.length / 6, n: 0, ids: [] };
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
  // A headset draws thousands of small spheres twice per frame: near ones with 320 triangles, the
  // rest with 80 (1,280 each took most of the GPU's frame).
  const nearSpheres = meshVao(icosphere(2)), farSpheres = meshVao(icosphere(1));
  const MESHES = () => [spheres, nearSpheres, farSpheres, boxes, farBoxes, rings, gems, pillars];
  // Boxes too small to show their rounded edges (a model's stream is thousands) are plain ones.
  const boxes = meshVao(cube()), farBoxes = meshVao(cubeFlat());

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
  // texel 0 = "no node" (ghosts, timeline). The second half holds the middles of resized parts. Rebuilt buffers carry node indices; physics,
  // two-hand stretch and wheel resizing only re-upload this texture (a few KB).
  const offs = { tex: gl.createTexture(), idx: new Map(), rows: 0, data: null, dirty: true };
  function uploadOffsets() {
    offs.dirty = false;
    const n = offs.idx.size + 1, half = Math.max(1, Math.ceil(n / 1024)), rows = half * 2;
    if (!offs.data || offs.data.length !== rows * 4096) offs.data = new Float32Array(rows * 4096);
    const d = offs.data; d.fill(0); for (let i = 3; i < d.length; i += 4) d[i] = 1;
    for (const g of phys.values()) for (const id of g.ids) { const i = offs.idx.get(id); if (i) { d[i * 4] = g.x[0]; d[i * 4 + 1] = g.x[1]; d[i * 4 + 2] = g.x[2]; } }
    for (const id in S.scale) { const i = offs.idx.get(id); if (i) { d[i * 4 + 3] = S.scale[id]; const m = S.nodes.get(id), at = half * 4096 + i * 4; if (m) { d[at] = m.p[0]; d[at + 1] = m.p[1]; d[at + 2] = m.p[2]; } } }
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
  const beam = (() => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, extra.b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 4, 12], [2, 3, 28], [3, 4, 40]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 56, off); gl.vertexAttribDivisor(loc, 1); }
    gl.bindVertexArray(null);
    return { vao };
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
    if (!S.timeline || S.timeline.count < 2 || S.nodes.has('ca0') || S.nodes.has('r0') || (S.session && netOn())) return null;   // a chain is its own timeline
    if (hall.on) return S.session ? { y: hall.Y(0) - 0.3, x0: -0.45, x1: 0.45, z: hall.R + 0.3 } : null;
    let lo = Infinity;
    for (const n of S.nodes.values()) lo = Math.min(lo, n.p[1] - (n.b ? n.b[1] : n.s));
    if (!isFinite(lo)) lo = 0;
    return { y: lo - 0.12, x0: -0.45, x1: 0.45, z: 0.25 };
  }

  // ------------------------------------------------------------------------------------------
  // What is shown: filters, isolate, collapse, level of detail.

  function visible(n) {
    if (tok.on) return false;   // four steps one can read stand in its place
    if (n.hid || S.hidden.has(n.id) || (n.s === 0 && n.id.startsWith('HUD.')) || n.id === 'IMG.g' || n.id === 'IMG.b') return false;
    if (S.session && n.id === 'legend' && n.k === 'panel') return false;   // four counts: the swatches and names say them
    if ((hall.on || (room.kind && room.kind !== 'room')) && !(S.session && inside.on) && !hall.wall && n.k === 'panel' && n.id.charCodeAt(0) === 80 && n.id.charCodeAt(1) === 46) return false;
    if (S.kinds[n.k] === false) return false;
    if (S.isolate && !S.isolate.has(n.id) && n.id.charCodeAt(0) !== 126) return false;
    if (S.isolate && S.session && hall.on && focus.stack.length && n.id.charCodeAt(0) === 126 && (n.k === 'kvtrunk' || n.k === 'sink' || n.k === 'mark' && n.id.slice(3) !== focus.stack[focus.stack.length - 1].id.slice(1))) return false;   // what belongs to the other parts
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

  // The scene's buffers, made in steps: everything is worked out beside what is on screen and
  // handed over at once at the end, so a headset can spread the work over several frames.
  function* rebuildSteps() {
    S.dirty = false; const commit = []; S.rebuilds = (S.rebuilds || 0) + 1;
    hallLayout(); localsClear(); typingLayout(); embLayout(); anatomyLayout(); portalsLayout(); richLayout(); hud.dirty = true; room.dirty = true;
    if (hall.on) hall.env = [hall.Y(0) - 0.2, hall.R, hall.top];
    else if (S.style === 'points' || !S.nodes.size) hall.env = null;
    else { let lo = Infinity, hi = -Infinity, r = 0.3; for (const n of S.nodes.values()) { if (n.k === 'star' || n.k === 'panel') continue; const e = n.b ? n.b[1] : n.s; lo = Math.min(lo, n.p[1] - e); hi = Math.max(hi, n.p[1] + e); r = Math.max(r, Math.hypot(n.p[0], n.p[2])); } hall.env = isFinite(lo) ? [lo - 0.08, Math.min(r, 3), hi] : null; }
    const sp = [], sn = [], sf = [], bx = [], bf = [], rg = [], gm = [], pl = [], eyeAt = S.session ? S.headModel || [0, 0, 2] : null;
    yield; const ids = new Map(MESHES().map((m) => [m, []])), idx = new Map(); let count = 0;
    const heatRgb = (t) => spectrum(t);
    const ghosts = compareNodes();
    { let i = 1; for (const id of S.nodes.keys()) idx.set(id, i++); }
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
        const n = fieldNodes[fi]; yield;
        if (n.bulk) {
          for (let i = 0; i < n.list.length; i++) { const m = n.list[i], c = S.multi.has(m.id) ? PP.sel : (S.style === 'points' ? hex(m.c) : paletteColor(m, hex(m.c))), o = pn * 9; pv[o] = m.p[0]; pv[o + 1] = m.p[1]; pv[o + 2] = m.p[2]; pv[o + 3] = c[0]; pv[o + 4] = c[1]; pv[o + 5] = c[2]; pv[o + 6] = light ? 1 : 0.85 * (m.a === undefined ? 1 : Math.min(1.2, m.a)); pv[o + 7] = Math.max(0.004, (m.s || 0.01) * 1.5); pv[o + 8] = idx.get(m.id) || 0; pmeta[pn * 2] = fi; pmeta[pn * 2 + 1] = i; pval[pn] = 0; pn++; }
          continue;
        }
        if (n.k === 'dots') {
          const P3 = n.pts, c = n.fc || [1, 1, 1], m = P3.length / 3, ni0 = idx.get(n.id) || 0, al = n.pa || 0.8, sz = n.ps || 0.004;
          for (let i = 0; i < m; i++) { const o = pn * 9; pv[o] = P3[i * 3]; pv[o + 1] = P3[i * 3 + 1]; pv[o + 2] = P3[i * 3 + 2]; pv[o + 3] = c[0]; pv[o + 4] = c[1]; pv[o + 5] = c[2]; pv[o + 6] = al; pv[o + 7] = sz; pv[o + 8] = ni0; pmeta[pn * 2] = fi; pmeta[pn * 2 + 1] = i; pval[pn] = n.vals ? n.vals[i] : 0; pn++; }
          continue;
        }
        const rows = n.g[0], cols = n.g[1], v = n.v, ni = idx.get(n.id) || 0, nv = v.length;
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
    const tiles = []; let svn = 0; yield;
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
        const V = (r, c) => { const h = H(r, c), col = heatRgb(Math.pow(h, 0.95)).map((x) => x * 0.6 + 0.04); return [...P(r, c), ...Nn(r, c), col[0], col[1], col[2], h > 0.8 ? (h - 0.8) * 1.5 : 0]; };
        for (let r = 0; r + 1 < rows; r++) for (let c = 0; c + 1 < cols; c++) for (const [rr, cc] of [[r, c], [r + 1, c], [r + 1, c + 1], [r, c], [r + 1, c + 1], [r, c + 1]]) sv.push(...V(rr, cc));
        n._tile = { key, data: new Float32Array(sv) }; yield;
      }
      tiles.push(n._tile.data); svn += n._tile.data.length;
    }
    for (const t of yield* richTiles()) { tiles.push(t); svn += t.length; }
    // The weights' terrain rarely changes from one word to the next: sent again only when it did.
    if (!surf.tiles || surf.tiles.length !== tiles.length || tiles.some((t, i) => t !== surf.tiles[i])) {
      const sv = new Float32Array(svn); { let o = 0; for (const t of tiles) { sv.set(t, o); o += t.length; } }
      commit.push(() => { gl.bindBuffer(gl.ARRAY_BUFFER, surf.b); gl.bufferData(gl.ARRAY_BUFFER, sv, gl.DYNAMIC_DRAW); surf.n = sv.length / 10; surf.tiles = tiles; });
    }
    commit.push(() => {
      gl.bindBuffer(gl.ARRAY_BUFFER, points.b);
      gl.bufferData(gl.ARRAY_BUFFER, pv.subarray(0, pn * 9), gl.DYNAMIC_DRAW);
      points.n = pn; points.pos = pv; points.meta = pmeta; points.val = pval; points.nodes = fieldNodes;
    });
    for (let n of [...S.nodes.values(), ...ghosts]) {
      if (++count % 150 === 0) yield;
      if (!n.ghost && !visible(n)) continue;
      // Panels are drawn as their textured faces only (no slab behind them).
      if (n.k === 'field' || n.k === 'terrain' || n.k === 'panel' || n.k === 'dots' || (bulkSet && bulkSet.has(n))) continue;
      // Dataset rows and legend swatches keep their own colour (a swatch took the block colour
      // and nearly vanished in the dark theme) and glow a little.
      const row = S.style === 'points' && (n.k === 'point' || /^(lg\d+|bin\d)$/.test(n.id));
      if (rich.kind && richHides(n)) continue;
      const pale = glares(n); let c = row ? calm(hex(n.c)) : rich.kind === 'algorithm' && n.k === 'unit' ? richColour(n) : rich.kind === 'molecule' ? calm(hex(n.c)) : paletteColor(n, hex(n.c));
      if (pale || (n.id === 'in' && glares({}))) c = shaded(c);
      if (S.multi.has(n.id) || (row && S.selected === n.id)) c = pal().sel;
      let a = n.ghost ? 0.35 : n.a === undefined ? 1 : n.a;
      // Layers are translucent volumes; heads, tokens and the stream glow with their real value
      // (alpha above 1 = emissive strength).
      // Inside, the halls' walls are glass you see through; outside they are frosted volumes.
      if (n.ring) a = (n.t && n.t.layer === S.state.layer) ? 1.45 : inside.on ? 0.22 : S.lightTheme ? 0.85 : 0.4;
      else if (n.k === 'layer' && (n.x || S.style === 'table' || S.family === 'way')) a = Math.min(a, 0.97);
      else if (n.k === 'layer') a = Math.min(a, inside.on ? 0.1 : S.lightTheme ? 0.78 : 0.5);
      else if (n.k === 'head' && n.v && n.v.length) a = hall.on ? (n.v[0] > 0.9 ? 1.12 : 1) : 1 + n.v[0] * 1.5;
      else if (hall.on && n.k === 'token') a = 1.08;
      else if (n.k === 'stream' || n.k === 'token' || n.k === 'expert') a = 1 + 0.6 * a;
      else if (row) a = rich.kind === 'data' ? 1 : 1.25;
      else if (rich.kind === 'algorithm' && n.k === 'unit') a = n.c !== rich.base ? 1.9 : 1.28;
      // On the light page nothing glows (glow adds toward white and washed the hall's centre out):
      // parts keep their own colour at full strength instead.
      if (S.lightTheme && a > 1 && !n.ring) a = 1;
      const few = row && S.session && n.k === 'point' && S.nodes.size < 400 ? 1.7 : 1, sc = n.b ? [n.b[0], n.b[1], n.b[2]] : [n.s * few, n.s * few, n.s * few];
      { const ro = hall.on ? roleOf(n) : -1; if (ro >= 0) { const q = ROLE[ro][2]; sc[0] *= q[0]; sc[1] *= q[1]; sc[2] *= q[2]; } }
      const pr = morph.prev.get(n.id) || (row ? [n.p[0], n.p[1], n.p[2], sc[0], sc[1], sc[2]] : [n.p[0], n.p[1], n.p[2], sc[0] * 0.01, sc[1] * 0.01, sc[2] * 0.01]);
      nextPrev.set(n.id, [n.p[0], n.p[1], n.p[2], ...sc]);
      const gem = hall.on && n.k === 'head' && !n.ghost;
      const far = eyeAt && !n.b ? (Math.max(...sc) < 0.03 * Math.hypot(n.p[0] - eyeAt[0], n.p[1] - eyeAt[1], n.p[2] - eyeAt[2]) ? 2 : 1) : 0;
      const pillar = rich.kind === 'algorithm' && n.k === 'unit' && n.b && !n.ghost; if (pillar) { const w = Math.min(sc[0], sc[2]) * 1.12; sc[0] = w; sc[2] = w; }
      const flat = eyeAt && n.b && !n.ring && Math.max(...sc) < 0.05 * Math.hypot(n.p[0] - eyeAt[0], n.p[1] - eyeAt[1], n.p[2] - eyeAt[2]);
      (n.ring ? rg : pillar ? pl : gem ? gm : flat ? bf : n.b ? bx : far === 2 ? sf : far ? sn : sp).push(...n.p, ...sc, ...c, a, ...pr, n.ghost ? 0 : idx.get(n.id) || 0);
      ids.get(n.ring ? rings : pillar ? pillars : gem ? gems : flat ? farBoxes : n.b ? boxes : far === 2 ? farSpheres : far ? nearSpheres : spheres).push(n.id);
      // What a part is built of (seven numbers a cell, see Node.cells): boxes under its own id, so they move, hide and are picked with it.
      if (n.x) {
        const o = n.ghost ? 0 : idx.get(n.id) || 0, was = morph.prev.get(n.id) || n.p, list = ids.get(farBoxes), q = n.x;
        for (let i = 0; i + 6 < q.length; i += 7) {
          if (i % 2100 === 2093) yield;
          const dx = q[i] / 1e4, dy = q[i + 1] / 1e4, dz = q[i + 2] / 1e4, hx = q[i + 3] / 1e4, hy = q[i + 4] / 1e4, hz = q[i + 5] / 1e4, k = q[i + 6];
          const kc = [(k >> 16 & 255) / 255, (k >> 8 & 255) / 255, (k & 255) / 255];
          bf.push(n.p[0] + dx, n.p[1] + dy, n.p[2] + dz, hx, hy, hz, ...(pale ? shaded(kc) : kc), n.ghost ? 0.3 : a < 0.5 && n.k !== 'portal' ? a : 1, was[0] + dx, was[1] + dy, was[2] + dz, hx, hy, hz, o);
          list.push(n.id);
        }
      }
    }
    const tl = timelineBar();
    if (tl) {
      const at = S.timeline.position / Math.max(1, S.timeline.count - 1);
      bx.push((tl.x0 + tl.x1) / 2, tl.y, tl.z, (tl.x1 - tl.x0) / 2, 0.008, 0.02, 0.3, 0.33, 0.4, 1, (tl.x0 + tl.x1) / 2, tl.y, tl.z, (tl.x1 - tl.x0) / 2, 0.008, 0.02, 0);
      ids.get(boxes).push('__timeline');
      bx.push(tl.x0 + (tl.x1 - tl.x0) * at, tl.y, tl.z, 0.012, 0.02, 0.03, 1, 0.69, 0.25, 1.8, tl.x0 + (tl.x1 - tl.x0) * at, tl.y, tl.z, 0.012, 0.02, 0.03, 0);
      ids.get(boxes).push('__timeline');
    }
    for (const [m, data] of [[spheres, sp], [nearSpheres, sn], [farSpheres, sf], [boxes, bx], [farBoxes, bf], [rings, rg], [gems, gm], [pillars, pl]]) {
      const d = new Float32Array(data);
      commit.push(() => { gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, d, gl.DYNAMIC_DRAW); m.n = d.length / 17; });
    }
    commit.push(() => { for (const [m, list] of ids) m.ids = list; offs.idx = idx; offs.dirty = true; morph.prev = nextPrev; morph.start = performance.now(); });
    yield;
    const lv = [], fv = [], eds = [];
    let segs = 0;
    for (const e of S.edges.values()) {
      if (++count % 60 === 0) yield;
      const a = S.nodes.get(e.a), b = S.nodes.get(e.b);
      if (!a || !b || !visible(a) || !visible(b) || (rich.kind === 'molecule' && (/^(bd|rb|bb)/.test(e.id) || (rich.pick && /^ct/.test(e.id) && e.a !== rich.pick && e.b !== rich.pick))) || (rich.kind === 'algorithm' && e.id[0] !== '~') || rich.kind === 'life' || rich.kind === 'network' || rich.kind === 'graph') continue;
      const ed = hallEdge(e, a, b); if (!ed) continue;
      ed.e = e; eds.push(ed); segs += ed.pts.length - 1;
    }
    // Ribbons: width from the real weight; side, end and width per corner (two triangles a segment).
    const tv = new Float32Array(segs * 102); let to = 0;
    const CORNER = [-1, 0, 1, 0, 1, 1, -1, 0, 1, 1, -1, 1];
    for (const ed of eds) {
      if (++count % 60 === 0) yield;
      const e = ed.e, c = hex(e.c), w = (0.25 + 0.75 * (e.w || 0.5)) * (ed.dim || 1), pts = ed.pts, ia = idx.get(ed.a.id) || 0, ib = idx.get(ed.b.id) || 0, ns = pts.length - 1, width = ed.width;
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
    const fd = new Float32Array(fv), ld = new Float32Array(lv); yield;
    commit.push(() => {
      gl.bindBuffer(gl.ARRAY_BUFFER, tubes.b); gl.bufferData(gl.ARRAY_BUFFER, tv, gl.DYNAMIC_DRAW); tubes.n = segs * 6;
      gl.bindBuffer(gl.ARRAY_BUFFER, flow.b); gl.bufferData(gl.ARRAY_BUFFER, fd, gl.DYNAMIC_DRAW); flow.n = fd.length / 19;
      gl.bindBuffer(gl.ARRAY_BUFFER, lines.b); gl.bufferData(gl.ARRAY_BUFFER, ld, gl.DYNAMIC_DRAW); lines.n = ld.length / 7;
    });
    for (const c of commit) c();
  }
  // All at once: the page, and anything that needs the result now.
  function rebuild() {
    const began = performance.now(); building.job = null; for (const _ of rebuildSteps()) { /* no pauses */ }
    rebuildLabels(); S.rebuiltAt = performance.now(); S.rebuildCost = S.rebuiltAt - began;
  }
  // In a headset: a few milliseconds of it a frame (once a frame, not once an eye).
  const building = { job: null, frame: null, cost: 0 };
  function rebuildSlice() {
    if (building.frame === S.frameNo) return; building.frame = S.frameNo;
    if (!building.job) { building.job = rebuildSteps(); building.cost = 0; }
    const t0 = performance.now(); let done = false;
    while (!done && performance.now() - t0 < 3) done = building.job.next().done;
    building.cost += performance.now() - t0;
    if (done) { building.job = null; S.labelsDirty = true; S.rebuiltAt = performance.now(); S.rebuildCost = building.cost; }
  }
  // While a model writes, changes come many times a second. In a headset the scene is built again
  // at most often enough to leave most of the time to frames.
  function rebuildDue() { return !S.session || performance.now() - (S.rebuiltAt || 0) > Math.min(300, Math.max(60, 3 * (S.rebuildCost || 0))); }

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
    // The doors at the end of the way say where they lead once you are near them.
    const way = S.family === 'way', vis = lm === 'all' ? [...S.nodes.values()].filter((n) => n.l && visible(n) && !(rich.kind === 'data' && written(n)) && !(way && n.k === 'portal' && len(sub(n.p, eye)) > 1.9)) : [];
    vis.sort((a, b) => len(sub(a.p, eye)) - len(sub(b.p, eye)));
    if (S.style === 'world' && lm === 'all') for (const n of S.nodes.values()) if ((n.k === 'text' || n.k === 'token') && n.l && len(sub(n.p, eye)) < 1.3) add(n, 1);   // the words beside you, before the doors far off
    if (way && lm === 'all') add(S.nodes.get('out0'), 1);   // what the model said, before all else
    for (const k of ['portal', 'layer', 'label', 'map', 'terrain', 'block']) for (const n of vis) if (n.k === k) add(n, 1);
    for (const n of vis) if (n.k === 'panel' && !(hall.on && n.id.startsWith('LT'))) add(n, 1);
    if (S.nodes.has('r0') && !S.nodes.has('r150')) for (const n of vis) if (n.k === 'point') add(n, 2);   // few enough rows to be read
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
    const budget = { left: S.session ? 2 : SDF.slots.size ? 6 : 40 }; let late = false;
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
    const maxLabels = S.session ? (S.style === 'world' ? 9 : 6) : 14;
    for (const L of lab.list) {
      if (placed.length >= maxLabels * 4 && L.tier > 0) continue;
      const n = L.n; if (!n.p) continue;
      const top = n.b ? n.b[1] : (n.s || 0);
      let a = n.lp ? [...n.lp] : n.k === 'logit' && netOn() ? [n.p[0] - n.b[0] + 0.19, n.p[1], n.p[2]] : [n.p[0], n.p[1] + top, n.p[2]];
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
      const h = Math.max(0.003, d * (L.tier <= 1 ? 0.032 : 0.026)), wd = L.w / 64 * h, lift = n.lp || n.k === 'logit' && netOn() ? 0 : h * 0.95;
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
    if (S.session) {
      gl.useProgram(beamProg.p);
      gl.uniformMatrix4fv(beamProg.u.uProj, false, proj); gl.uniformMatrix4fv(beamProg.u.uView, false, view); gl.uniform1f(beamProg.u.uMin, 0.0008);
      gl.bindVertexArray(beam.vao); gl.bindBuffer(gl.ARRAY_BUFFER, extra.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(items), gl.STREAM_DRAW);
      gl.depthMask(false); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, items.length / 14); gl.depthMask(true);
      return;
    }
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
    { const now = performance.now(), on = hall.on && ((S.state && S.state.busy) || (S.session && S.play && !S.menuOpen) || now - hall.waveAt < 1500) ? 1 : 0; S.swell = (S.swell || 0) + (on - (S.swell || 0)) * Math.min(1, (now - (S.swellAt || now)) / 500); S.swellAt = now; }
    if (S.session && (building.job || (S.dirty && rebuildDue()))) rebuildSlice();
    else if (S.dirty && !S.session) { S.labelsDirty = false; rebuild(); } else if (S.labelsDirty) { S.labelsDirty = false; rebuildLabels(); }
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
    if (inLobby()) { drawPanels(proj, view, model); drawBodies(proj, view); drawExtra(proj, view, extraLines); gl.bindVertexArray(null); return; }
    if (surf.n) {
      gl.useProgram(surfProg.p); gl.uniform1f(surfProg.u.uSwell, S.swell || 0); gl.uniform1f(surfProg.u.uTime, time);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(surfProg.u[k], false, v);
      gl.uniform4fv(surfProg.u.uFog, fog); gl.uniform3fv(surfProg.u.uEye, eyeP); gl.uniform1f(surfProg.u.uTone, tone);
      gl.bindVertexArray(surf.vao);
      gl.drawArrays(gl.TRIANGLES, 0, surf.n);
      gl.useProgram(meshProg.p);
    }
    drawNet(proj, view, model, fog, eyeP, tone, time);
    for (const m of MESHES()) {
      if (!m.n) continue;
      gl.uniform1i(meshProg.u.uHi, indexOf(m, S.hover));
      gl.uniform1i(meshProg.u.uSel, indexOf(m, S.selected));
      gl.bindVertexArray(m.vao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, m.count, m.n);
    }
    if (tubes.n) {
      gl.useProgram(tubeProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(tubeProg.u[k], false, v);
      gl.uniform1f(tubeProg.u.uWidth, (S.lightTheme ? 0.0017 : 0.0012) * modelScale()); gl.uniform1f(tubeProg.u.uInk, S.lightTheme ? 1 : 0); gl.uniform1f(tubeProg.u.uGain, hall.on && !S.lightTheme ? (S.session ? (inside.on ? 0.42 : 0.55) : inside.on ? 0.4 : 0.28) * (S.session ? 1 : Math.max(0.3, Math.min(1, 2.2 / orbit.dist))) : S.session ? 0.6 : 1); gl.uniform1f(tubeProg.u.uMax, S.session && !S.lightTheme ? 1 : 0); gl.uniform1i(tubeProg.u.uOffTex, 3); gl.uniform1f(tubeProg.u.uTime, time); gl.uniform4fv(tubeProg.u.uFog, fog); gl.uniform1f(tubeProg.u.uTone, tone);
      const firm = S.session && !S.lightTheme; gl.uniform1f(tubeProg.u.uFlow, S.swell || 0);
      if (firm) gl.disable(gl.BLEND); else { gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE); gl.depthMask(false); }
      gl.bindVertexArray(tubes.vao);
      gl.drawArrays(gl.TRIANGLES, 0, tubes.n); gl.enable(gl.BLEND);
      gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }
    if (points.n) {
      gl.useProgram(pointProg.p);
      gl.uniformMatrix4fv(pointProg.u.uProj, false, proj);
      gl.uniformMatrix4fv(pointProg.u.uView, false, view);
      gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
      gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uWave, hallWave()); gl.uniform1f(pointProg.u.uGain, hall.on && !S.lightTheme ? (S.session ? 0.4 : inside.on ? 0.85 : 0.34) * (S.session ? 1 : Math.max(0.35, Math.min(1, 3 / orbit.dist))) : 1);
      gl.uniform1f(pointProg.u.uPx, (S.session ? 900 : canvas.height) * 0.5 * modelScale()); gl.uniform1f(pointProg.u.uSwell, S.swell || 0); gl.uniform1f(pointProg.u.uTime, time);
      // Thousands of them seen edge on must not add up to a white band in a headset.
      const soft = S.session && !S.lightTheme; gl.uniform1f(pointProg.u.uPre, soft ? 1 : 0);
      if (soft) gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_COLOR); else gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
      gl.depthMask(false);
      gl.bindVertexArray(points.vao);
      gl.drawArrays(gl.POINTS, 0, points.n); gl.uniform1f(pointProg.u.uSwell, 0); gl.uniform1f(pointProg.u.uPre, 0);
      gl.depthMask(true);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    }
    drawThreads(proj, view, model, fog, eyeP, time);
    hallDraw(proj, view, model, time);
    if (!S.session) drawExtra(proj, view, extraLines);
    drawPanels(proj, view, model); if (rich.kind === 'data') drawRows(proj, view, model);
    // In a headset hands and beams come after the panels, so the dot of a beam sits on the menu.
    if (S.session) { drawBodies(proj, view); drawExtra(proj, view, extraLines); }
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
      // Someone else in a headset; not a page that is only open on a screen.
      if (!p.head || p.id === S.me || !/^immersive/.test(p.mode || '')) continue;
      const c = M.point(model, p.head);
      const d = S.session ? 0.02 : 0.04; if (S.session && S.lastHeadPose && len(sub(c, S.lastHeadPose.p)) < 0.8) continue;   // never in your face
      for (const ax of [[d, 0, 0], [0, d, 0], [0, 0, d]]) out.push(c[0] - ax[0], c[1] - ax[1], c[2] - ax[2], 0.47, 0.78, 1, 1, c[0] + ax[0], c[1] + ax[1], c[2] + ax[2], 0.47, 0.78, 1, 1);
    }
    return out;
  }

  // ------------------------------------------------------------------------------------------
  // Picking: a world ray against nodes (spheres inflated for easy aiming) and the timeline.

  // The parts that can be pointed at, each with a ball round it, and the room they fill: worked
  // out when the scene is drawn anew, not in every frame for each hand. (In a world of sixteen
  // thousand parts that took most of the frame.)
  const near = { key: '', n: [], ball: new Float32Array(0), box: null };
  function shownParts() {
    const key = S.rebuilds + '|' + S.nodes.size + '|' + (S.scenes || 0) + '|' + inside.on + '|' + room.kind + '|' + hall.on + '|' + !!hall.wall + '|' + !!S.session;
    if (key === near.key) return near;
    near.key = key; near.box = null; near.n = [];
    for (const n of S.nodes.values()) if (n.p && visible(n)) near.n.push(n);
    if (near.ball.length < near.n.length * 4) near.ball = new Float32Array(near.n.length * 4 + 1024);
    let i = 0; for (const n of near.n) { near.ball[i++] = n.p[0]; near.ball[i++] = n.p[1]; near.ball[i++] = n.p[2]; near.ball[i++] = n.ring ? n.ring[1] : n.b ? Math.hypot(n.b[0], n.b[1], n.b[2]) : (n.s || 0) * 1.6; }
    return near;
  }
  // A beam in a hand shakes by a degree or so: with nothing right on it, the part nearest to it
  // within this angle is meant.
  const AIM = 0.026;
  const aimable = (n) => !n.ring && (n.k !== 'star' || !!n.t) && !/^(cloud|dots|label|rope|merge)$/.test(n.k);
  function pick(origin, dir) {
    if (inLobby()) return null;
    const inv = M.invert(modelMatrix());
    const from = M.point(inv, origin);
    const d = M.dir(inv, dir);
    const dl = len(d);
    const dn = [d[0] / dl, d[1] / dl, d[2] / dl];
    let best = null, bestT = Infinity, solidOne = null, solidT = Infinity, close = null, closeBy = AIM, closeT = 0;
    const minR = 0.02 / modelScale();
    const all = shownParts(), ball = all.ball, [dx, dy, dz] = dn, moved = new Map();
    for (const g of phys.values()) if (len(g.x) > 1e-4) for (const id of g.ids) moved.set(id, sub(from, g.x));
    for (let i = 0, j = 0; i < all.n.length; i++, j += 4) {
      const o = moved.size && moved.get(all.n[i].id) || from, [ox, oy, oz] = o;
      const ex = ball[j] - ox, ey = ball[j + 1] - oy, ez = ball[j + 2] - oz, r0 = Math.max(ball[j + 3], minR) * 1.001 + 1e-4, on = ex * dx + ey * dy + ez * dz;
      off = ex * ex + ey * ey + ez * ez - on * on;
      if (on < -r0) continue;
      if (off > r0 * r0) {
        if (on > 0 && !best) { const lean = (Math.sqrt(off) - r0) / on; if (lean < closeBy && aimable(all.n[i])) { closeBy = lean; close = all.n[i].id; closeT = on; } }
        continue;
      }
      const n = S.nodes.get(all.n[i].id); if (!n) continue;   // as it is now; it may have changed since
      let t;
      if (n.ring) {
        // A ring is thin: from the side its face is a line. Its edge, inside and out, has a height.
        t = Infinity; const f = (n.p[1] - o[1]) / dn[1], rr = Math.hypot(o[0] + dn[0] * f, o[2] + dn[2] * f); if (f > 0 && rr >= n.ring[0] && rr <= n.ring[1]) t = f;
        const A = dn[0] * dn[0] + dn[2] * dn[2], B = o[0] * dn[0] + o[2] * dn[2], D = B * B - A * (o[0] * o[0] + o[2] * o[2] - n.ring[1] * n.ring[1]);
        if (A > 1e-9 && D > 0) for (const w of [(-B - Math.sqrt(D)) / A, (-B + Math.sqrt(D)) / A]) if (w > 0 && w < t && Math.abs(o[1] + dn[1] * w - n.p[1]) < Math.max(hall.on ? hall.step * 0.3 : 0.01, AIM * 0.5 * w)) t = w;
        if (t === Infinity) continue;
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
      if (t < solidT && !(n.a < 0.5)) { solidT = t; solidOne = n; }
    }
    // Through glass, what stands behind it is meant.
    if (best && best.a < 0.5 && solidOne) { best = solidOne; bestT = solidT; }
    if (!best && close) { best = S.nodes.get(close) || null; bestT = closeT; }
    // An atom, or the ball round it, is asked about as the amino acid it belongs to.
    if (best && /^(atom|attention|surface|mutation)$/.test(best.k) && S.nodes.has('ca0')) best = residueOf(best);
    const tl = timelineBar();
    if (tl && Math.abs(dn[2]) > 1e-6) {
      const t = (tl.z - from[2]) / dn[2];
      if (t > 0 && t < bestT) {
        const x = from[0] + dn[0] * t, y = from[1] + dn[1] * t;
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
    if (!quiet && mbPiece(n) && viewAction('select')) mbDo('select', { piece: mbPiece(n) });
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
    for (const n of S.nodes.values()) if (n.v && n.v.length && visible(n) && !(rich.kind === 'network') && !(rich.kind === 'data' && written(n)) && (n.k === 'panel' || n.k === 'map' || (n.id === S.selected && n.v.length > 1 && n.k !== 'head'))) out.push(n);
    out.sort((a, b) => (b.id === S.selected) - (a.id === S.selected) || len(sub(a.p, eye)) - len(sub(b.p, eye)));
    return out.slice(0, MAX_PANELS);
  }

  function drawPanels(proj, view, model) {
    // In a headset the lens is read from its labels; its small cards, and the wall panels meant for
    // standing inside, only cover the model.
    const list = inLobby() ? [] : S.session ? panelNodes().filter((n) => !/^LT/.test(n.id) && ((inside.on && !dive.on) || !/^P\./.test(n.id))) : panelNodes();
    const menu = S.menuOpen && S.session ? [menuQuad()] : [];
    const lectern = S.session && vcon.on && vcon.pose && S.mode !== '2d' && hall.on && !lobby.on ? vcon.pose : null;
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
      const menuAnimating = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected || (S.menuFlash && nowM - S.menuFlash.at < 480) || shelfOn() || cardsOn() || S.vtab === 'ask'); boardTick();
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
    if (!S.session) toast(T('Sent') + ': ' + name.replace(/^view\./, ''));
  }
  function promptAction() {
    const a = (S.state.actions || []).find((x) => /\.run$/.test(x.name) && (x.params || []).some((p) => p.name === 'prompt'));
    return a || null;
  }
  function runPrompt(text) {
    if (rich.kind === 'life') { S.menuOpen = false; S.vtab = 'quick'; lifeRun(lifeNow(), { sequence: String(text || '').toUpperCase().replace(/[^ACGTU]/g, '').slice(0, 600) || undefined }); return; }
    if (S.session && S.source === 'Tokenization space') { S.menuOpen = false; S.vtab = 'quick'; S.play = true; tokSay(text); return; }
    const a = promptAction();
    S.lastPrompt = text; S.play = true;
    if (S.session && S.menuOpen) { S.menuOpen = false; S.vtab = 'quick'; }   // to see it happen
    if (!a && S.state.view === 'Live network' && viewAction('run')) { call(viewAction('run').name, { text }); return; }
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

  // The commands every menu shows (2-D side panel, VR wrist/radial menu).
  const COMFORT = ['Seated mode', 'Comfort vignette', 'Left-handed', 'Lock', 'Unlock', 'Passthrough', 'Re-align', 'Forget reference', 'Size:', 'Quality', 'Layout', 'Flow', 'Stop spin', 'Auto-spin'];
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
      ['Re-align: touch two points', () => startAlign('touch'), S.mode === 'immersive-ar'], ['Re-align: room marker', () => startAlign('marker'), S.mode === 'immersive-ar' && ar.camera],
      ['Forget reference points', () => { ar.align.saved = null; S.menuDirty = true; }, !!ar.align.saved],
      ['Link to another model', startLink, !!S.selected], ['Clear links', () => { S.links = []; saveLinks(); S.dirty = true; }, S.links.length > 0],
      ['Add to shelf', shelve, S.nodes.size > 0], ['Shelf off/on', () => { for (const it of S.shelf) it.on = !it.on; S.dirty = true; }, S.shelf.length > 0], ['Clear shelf', () => { S.shelf = []; S.dirty = true; }, S.shelf.length > 0],
      ['Seated mode', () => { S.seated = !S.seated; place.pos[1] += S.seated ? -0.45 : 0.45; }, !!S.session],
      ['Comfort vignette', () => { comfort.on = !comfort.on; store.set('modeldive.comfort', comfort.on ? 'on' : 'off'); toast(T('Comfort vignette') + ': ' + T(comfort.on ? 'on' : 'off')); }, true],
      ['Left-handed: ' + (S.lefty ? 'on' : 'off'), () => { S.lefty = !S.lefty; store.set('modeldive.lefty', S.lefty ? '1' : '0'); S.menuDirty = true; }, true],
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

  const mcanvas = document.createElement('canvas'); mcanvas.width = 1024; mcanvas.height = 768;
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
  // How the open model takes its input, and the page to change it on.
  function inputKind() {
    if (S.source === 'Tokenization space' || rich.kind === 'life') return 'keys';
    if (S.state.view === 'Live' && promptAction()) return S.family === 'vlm' ? 'draw' : 'keys';
    if (!netView() || !viewAction('run')) return null; const n = S.nodes.get('I0'); if (S.nodes.has('I1') || n && !n.v) return 'keys'; if (!n || !n.g) return 'draw';
    return n.g[0] >= 8 && n.g[1] >= 8 ? 'draw' : n.g[0] === 1 && n.v.length <= 64 ? 'nums' : null;
  }
  function openInput() {
    const k = inputKind(); if (!k) { runHere(); return; }
    if (k === 'keys') { const said = [...S.nodes.values()].filter((n) => n.k === 'token' && n.c === '#96beff').map((n) => n.l || '').join(''); S.typed = netView() ? net.words : S.lastPrompt || asked(said) || ''; }
    if (k === 'nums') S.nums = [...S.nodes.get('I0').v];
    S.vtab = k; S.toolPage = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true;
  }
  const ink = { v: new Float32Array(28 * 28), src: null, at: 0, last: null, used: false };
  function inkAt(px, py) {
    const x = (px - 24) / 560 * 28, y = (py - 110) / 560 * 28; if (x < 0 || y < 0 || x > 28 || y > 28) return false;
    const from = ink.last || [x, y], n = Math.max(1, Math.ceil(Math.hypot(x - from[0], y - from[1]) * 2)); ink.last = [x, y]; ink.used = true;
    for (let i = 0; i <= n; i++) { const a = from[0] + (x - from[0]) * i / n, b = from[1] + (y - from[1]) * i / n; for (let r = Math.max(0, Math.floor(b - 3)); r < Math.min(28, b + 3); r++) for (let c = Math.max(0, Math.floor(a - 3)); c < Math.min(28, a + 3); c++) ink.v[r * 28 + c] = Math.max(ink.v[r * 28 + c], Math.max(0, Math.min(1, 2.1 - Math.hypot(c + 0.5 - a, r + 0.5 - b)))); }
    S.menuDirty = true; return true;
  }
  function askInput(args) { const a = viewAction('run'); if (!a) return; S.play = true; ask(a.name, args, (r, err) => { if (err) toast(err, 5000); S.menuDirty = true; }); }
  const answers = () => { const L = []; for (let i = 0; i < 5; i++) { const n = S.nodes.get('K' + i); if (n) L.push([String(n.l || '').replace(/\s*\d+%$/, ''), (n.v || [0])[0]]); } return L; };
  function paintInput(c, W, H, tab) {
    const L = answers(), dim = S.lightTheme ? '#475569' : '#a9bbd2', fg = S.lightTheme ? '#0f172a' : '#f4f8ff';
    const press = (r, text, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.5)' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; c.beginPath(); c.roundRect(...r, 14); c.fill(); c.fillStyle = fg; c.font = '700 28px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 12); c.textAlign = 'left'; menuButtons.push({ r, f, label: text }); };
    if (tab === 'draw') {
      c.fillStyle = '#05080f'; c.fillRect(20, 106, 568, 568); const u = 20; const g = !ink.used && S.nodes.get('I0'), G = g && g.g && g.v && g.g[0] === g.g[1] ? g.g[0] : 0, top = G ? g.v.reduce((a, b) => Math.max(a, b), 1e-9) : 1;
      if (G) { const q = 560 / G; for (let i = 0; i < G * G; i++) { const v = Math.max(0, g.v[i] / top); if (v > 0.04) { c.fillStyle = 'rgba(255,240,205,' + v + ')'; c.fillRect(24 + (i % G) * q, 110 + Math.floor(i / G) * q, q + 0.5, q + 0.5); } } }
      else for (let i = 0; i < 784; i++) if (ink.v[i] > 0.03) { c.fillStyle = 'rgba(255,240,205,' + ink.v[i] + ')'; c.fillRect(24 + (i % 28) * u, 110 + Math.floor(i / 28) * u, u + 0.5, u + 0.5); }
      c.strokeStyle = '#7de3ff'; c.lineWidth = 3; c.strokeRect(20, 106, 568, 568); c.fillStyle = dim; c.font = '500 23px system-ui, sans-serif'; c.fillText(T('Draw with the beam; let go and it runs'), 24, 698, 560);
      for (let k = 0; k < 10; k++) press([612 + (k % 5) * 78, 106 + Math.floor(k / 5) * 74, 70, 66], String(k), () => { ink.v.fill(0); ink.used = false; askInput({ digit: k }); return String(k); });
      press([612, 258, 184, 62], '⌫ ' + T('Clear'), () => { ink.v.fill(0); ink.used = true; return T('Clear'); }); press([806, 258, 184, 62], '✕ ' + T('Close'), () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; });
    } else {
      const v = S.nums || [], per = 7, pages = Math.max(1, Math.ceil(v.length / per)); S.toolPage = (S.toolPage || 0) % pages; const m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1) / 5;
      const go = (i, d) => () => { S.nums[i] = +(S.nums[i] + d).toFixed(4); askInput({ input: S.nums.join(',') }); return ' '; };
      v.slice(S.toolPage * per, (S.toolPage + 1) * per).forEach((q, j) => { const i = S.toolPage * per + j, y = 108 + j * 72; press([24, y, 80, 62], '−', go(i, -m)); c.fillStyle = fg; c.font = '600 30px system-ui, sans-serif'; c.fillText('#' + (i + 1) + '   ' + q.toFixed(3), 124, y + 32, 340); press([500, y, 80, 62], '+', go(i, m)); });
      if (pages > 1) press([24, 624, 556, 60], T('Next') + ' ⟶ ' + (S.toolPage + 1) + ' / ' + pages, () => { S.toolPage++; return ' '; }); press([806, 106, 184, 62], '✕ ' + T('Close'), () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; });
    }
    const y0 = 372; c.fillStyle = '#ffd479'; c.font = '800 34px system-ui, sans-serif'; c.fillText(T('Answer'), 612, y0); if (S.state.busy) { c.fillStyle = '#7de3a0'; c.fillText('●', 960, y0); }
    if (S.family === 'vlm') { c.fillStyle = fg; c.font = '600 28px system-ui, sans-serif'; const said = String((S.nodes.get('P.text') || {}).d || S.nodes.get('P.text') && S.nodes.get('P.text').l || ''); c.fillText(said.slice(0, 90), 612, y0 + 50, 380); }
    L.forEach(([name, p], i) => { const y = y0 + 34 + i * 54; c.fillStyle = S.lightTheme ? '#e2e8f0' : 'rgba(120,150,200,0.18)'; c.beginPath(); c.roundRect(612, y, 378, 46, 10); c.fill(); c.fillStyle = i ? 'rgba(110,150,215,0.75)' : '#e0a21c'; c.beginPath(); c.roundRect(612, y, Math.max(12, 378 * p), 46, 10); c.fill(); c.fillStyle = i ? fg : '#fff'; c.font = (i ? '600 26px' : '800 32px') + ' system-ui, sans-serif'; c.fillText(name, 626, y + 24, 250); c.textAlign = 'right'; c.fillText(Math.round(p * 100) + '%', 980, y + 24); c.textAlign = 'left'; });
  }
  function openLang() { S.vtab = 'lang'; S.toolPage = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // The page's words. The language changes while you are in it: here, or in the app's window.
  async function loadWords(code) {
    if (code && code === S.lang) return; if (code) S.lang = code;
    try {
      const r = await fetch('/strings.json', { cache: 'no-store' });
      if (r.ok) { const j = await r.json(); S.strings = j.strings || {}; S.langs = j.languages || []; S.lang = j.lang || 'en'; document.documentElement.dir = j.dir || 'ltr'; document.documentElement.lang = S.lang; }
    } catch (_) {}
    for (const el of document.querySelectorAll('[data-t]')) el.textContent = T(el.dataset.t);
    for (const e of document.querySelectorAll('[data-ph]')) e.placeholder = T(e.dataset.ph);
    for (const e of document.querySelectorAll('[aria-label]')) { e.dataset.al = e.dataset.al || e.getAttribute('aria-label'); e.setAttribute('aria-label', T(e.dataset.al)); }
    if (!code) return;
    picks.list = {}; learn.key = ''; dock.key = ''; labels.key = ''; S.labelsDirty = true; S.menuDirty = true; S.dirty = true; panelsUi();
  }
  const menuTabs = () => [...(S.session && !inLobby() ? [['tab:home', '⌂ ' + T('Home')]] : []), ['tab:quick', '☰ ' + T('Menu')], ['tab:rooms', '◎ ' + T('World map')], ['tab:ask', '✦ ' + T('Ask')], ['tab:keys', '⌨ ' + T('Keyboard')], ['tab:tools', '⚒ ' + T('Tools')]];
  function menuItems() {
    const tab = S.vtab || 'quick';
    const items = tab === 'part' ? [] : menuTabs();
    const body = [];
    if (tab === 'quick') {
      const liveBusy = !!(S.state && S.state.busy);
      const onOff = (name, on) => T(name) + ': ' + T(on ? 'on' : 'off');
      if (S.session && worldOf(S.state.view) !== 'Live') body.push([() => { S.menuOpen = false; runHere(); return T('Run'); }, '↻ ' + T('Run'), true]); else body.push([() => { if (liveBusy) { call('view.live.stop', {}); return T('Stopping the live run…'); } runLiveInVR(); return T('Starting the live run…'); }, liveBusy ? '⏹ ' + T('Stop live run') : '▶ ' + T('Run live prompt'), true]);
      body.push([() => { if (inside.on) { S.menuOpen = false; popOut(); return T('Overview'); } S.menuOpen = false; goDive(); return T('Go in'); }, inside.on ? '⟵ ' + T('Step out') : '≋ ' + T('Go in'), !inLobby()]);
      body.push([() => { S.menuOpen = false; goFly(); return T('Dive'); }, flying() ? '■ ' + T('Stop') : '➤ ' + T('Dive'), !inLobby()]);
      body.push([() => { S.play = !S.play; S.playAt = performance.now(); if (!S.play && liveBusy) stepToken(-1); return T(S.play ? 'Resume' : 'Pause'); }, S.play ? '⏸ ' + T('Pause') : '▶ ' + T('Resume'), hall.on || !!stepper()]);
      body.push([() => { S.play = false; stepToken(-1); return '⏮ ' + T('token'); }, '⏮ ' + T(stepper() ? 'step' : 'token'), hall.on || !!stepper()]);
      body.push([() => { S.play = false; stepToken(1); return '⏭ ' + T('token'); }, '⏭ ' + T(stepper() ? 'step' : 'token'), hall.on || !!stepper()]);
      if (S.family === 'dataset' && viewAction('edit')) {
        const table = !S.nodes.has('isl0'), turn = table ? T('Show as a map') : T('Show as a table');
        body.splice(2, 3, [() => { editRows('undo', []); return T('Undo'); }, '↶ ' + T('Undo'), true], ...(viewAction('arrange') ? [[() => { viewCall('arrange', { how: table ? 'map' : 'table' }); return turn; }, (table ? '◎ ' : '▤ ') + turn, true]] : []),
          ...[['label', 'Labels'], ['cluster', 'Clusters']].map(([by, name]) => [() => { viewCall('color', { by }); return T(name); }, '◐ ' + T(name), true]));
      }
      body.push([() => { recenterXR(); return T('Recentered in front of you'); }, '⌖ ' + T('Recenter'), true]);
      if (viewAction('equations')) body.push([() => { openMaths(); return ' '; }, '∑ ' + T('Equations'), true]);
      body.push([() => { openLearn(); return ' '; }, '✦ ' + T('Why?'), true]);
      body.push([() => { S.vtab = 'keys'; return T('Keyboard'); }, '⌨ ' + T('Prompt'), true]);
      body.push([() => { openLang(); return ' '; }, '🌐 ' + T('Language'), true]);
      body.push([() => { toggleLockModel(); return ar.lockModel ? T('Model locked in the room') : T('Model unlocked'); }, ar.lockModel ? '🔓 ' + T('Unlock model') : '🔒 ' + T('Lock model'), true]);
      body.push([() => { vcon.on = !vcon.on; store.set('modeldive.vcon', vcon.on ? '1' : '0'); if (vcon.on) vcon.pose = null; S.dirty = true; return onOff('Console', vcon.on); }, (vcon.on ? '◉ ' : '○ ') + onOff('Console', vcon.on), true]);
      body.push([() => { labelsSet(S.labelMode === 'off' ? 'all' : 'off'); return onOff('Labels', S.labelMode !== 'off'); }, '✦ ' + onOff('Labels', S.labelMode !== 'off'), true]);
      body.push([() => { if (S.session) S.session.end(); return T('Leaving VR / AR'); }, '✕ ' + T('Exit VR / AR'), !!S.session]);
    }
    if (tab === 'part') {
      const n = S.nodes.get(S.cardOf), t = (n && n.t) || {}, l = t.layer, can = !!viewAction('intervene'), close = () => { S.menuOpen = false; S.vtab = 'quick'; };
      const mine = n && S.edits.some((e) => isPart(e, n)), F = n && /^F/.test(n.id), g = n && phys.get('g:' + n.id), moved = (g && g.torn) || (n && S.scale[n.id]), off = T('Switch it off and see how the answer changes');
      if (n && n.k === 'head') {
        body.push([() => { intervene({ layer: l, head: t.head, part: 'head' }); return T('Take out'); }, '⊘ ' + T('Take out'), can, off]);
        body.push([() => { intervene({ part: 'head_scale', layer: l, head: t.head, scale: 0.5 }); return '×0.5'; }, '×0.5', can, T('Half as strong')]);
        body.push([() => { intervene({ part: 'head_scale', layer: l, head: t.head, scale: 2 }); return '×2'; }, '×2', can, T('Twice as strong')]);
      } else if (mbPiece(n)) {
        const piece = mbPiece(n), out = n.a != null && n.a < 0.29;
        body.push([() => { close(); mbDo('piece', { piece, out: !out }); return T(out ? 'Put it back' : 'Take out'); }, (out ? '↺ ' : '⊘ ') + T(out ? 'Put it back' : 'Take out'), true, T('The original file never changes')]);
        body.push([() => { mbDo('piece', { piece, times: 0.5 }); return '×0.5'; }, '×0.5', !out, T('Half as strong')]);
        body.push([() => { mbDo('piece', { piece, times: 2 }); return '×2'; }, '×2', !out, T('Twice as strong')]);
        if (l != null) body.push([() => { mbDo('double', { piece }); return T('Double it'); }, '⧉ ' + T('Double it'), !out]);
        body.push([() => { close(); mbDo('try', {}); return T('Ask both'); }, '▶ ' + T('Ask both'), true, T('The model as it was and as it is now answer the same question')]);
        body.push([() => { mbDo('undo', {}); return T('Undo'); }, '↶ ' + T('Undo'), true, T('Bring back the last change')]);
        body.push([() => { mbDo('redo', {}); return T('Redo'); }, '↷ ' + T('Redo'), true]);
      } else if (dataPoint(n)) {
        body.push([() => { close(); editRows('drop', [t.unit]); return T('Take out'); }, '⊘ ' + T('Take out'), true, T('Leave this row out; the file is not touched')]);
        body.push([() => { editRows('undo', []); return T('Undo'); }, '↶ ' + T('Undo'), true, T('Bring back the last change')]);
      } else if (n && n.k === 'neuron' && t.unit != null) for (const k of [-10, 10]) body.push([() => { intervene({ part: 'neuron', layer: l, unit: t.unit, scale: k }); return (k > 0 ? '+' : '−') + '10'; }, (k > 0 ? '+' : '−') + '10', can, T('MLP neuron')]);
      else if (l != null && can) {
        body.push([() => { intervene({ layer: l, part: 'mlp' }); return T('Take out'); }, '⊘ ' + T('Take out') + ': ' + T('MLP neuron').replace(/ .*/, ''), can, off]);
        if (!F) body.push([() => { intervene({ layer: l, part: 'attention' }); return T('Take out'); }, '⊘ ' + T('Take out') + ': ' + T('Heads'), can, off]);
      }
      if (mine || moved) body.push([() => { if (g) g.torn = false; if (n) { delete S.scale[n.id]; offs.dirty = true; if (mine) putBack((e) => isPart(e, n)); } }, '↺ ' + T('Put it back'), true, T('Undo what you did to this part')]);
      if (n && netView() && l != null && !/^[IK]\d/.test(n.id)) {
        const u = t.unit != null ? { unit: t.unit } : {};
        for (const [k, name, hint] of [[0, '⊘ ' + T('Take out'), off], [0.5, '×0.5', T('Half as strong')], [2, '×2', T('Twice as strong')]]) body.push([() => { intervene({ layer: l, ...u, scale: k }); return name; }, name, can, hint]);
        if (t.unit != null) body.push([() => { intervene({ layer: l, scale: 0 }); return T('Take out'); }, '⊘ ' + T('layer'), can, off]);
      }
      if (n && netView() && /^I\d/.test(n.id)) body.push([() => { openInput(); return ' '; }, '✎ ' + T('Change what goes in'), !!inputKind(), T('Write your own words for the model')]);
      if (S.edits.length || S.nodes.has('P.compare')) body.push([() => { intervene({ clear: true }); for (const q of phys.values()) q.torn = false; }, '⟲ ' + T('Clear interventions'), true, T('Undo every change')]);
      if (inside.on) body.push([() => { close(); popOut(); }, '⟵ ' + T('Step out'), true]); else if (hall.on && l != null) body.push([() => { close(); goInside(l); }, '⟶ ' + T('Walk in'), true, T('Stand inside this layer')]);
      body.push([close, '✕ ' + T('Close'), true]); if (S.session && !inLobby()) body.push([() => goHome(), '⟵ ' + T('Home'), true]);
    }
    if (tab === 'pick') pickItems(body);
    if (tab === 'rooms') vrRooms(body);
    if (tab === 'tools') {
      for (const [k, l] of [['settings', 'Settings'], ['actions', 'Actions'], ['models', 'Models'], ['saved', 'Saved'], ['lang', 'Language']]) body.push([() => { S.vtab = k; S.toolPage = 0; return T(l); }, '▸ ' + T(l), true]);
      body.push([() => { startPlacing(); setTimeout(() => { S.menuOpen = false; S.menuDirty = true; }, 350); return T('Point at a floor or table and press select'); }, T('Place here'), true]);
      body.push([() => { store.set('modeldive.theme', S.lightTheme ? 'dark' : 'light'); applyTheme(); return T('Theme') + ': ' + T(S.lightTheme ? 'light' : 'dark'); }, S.lightTheme ? '◐ ' + T('Theme') + ': ' + T('dark') : '☀ ' + T('Theme') + ': ' + T('light'), true]);
    }
    // Every command is within reach: what can be done now, a page at a time; how it feels, on its own page.
    if (tab === 'tools' || tab === 'settings') {
      const own = (l) => COMFORT.some((s) => l.startsWith(s)), all = commands().filter(([l, , on]) => on && own(l) === (tab === 'settings')), per = tab === 'settings' ? 14 : 8, pages = Math.max(1, Math.ceil(all.length / per)); S.toolPage = (S.toolPage || 0) % pages;
      for (const [l, f, on] of all.slice(S.toolPage * per, (S.toolPage + 1) * per)) body.push([f, T(l.replace(/: .*/, '')) + (l.includes(': ') ? ': ' + T(l.split(': ')[1]) : ''), on]);
      if (pages > 1) body.push([() => { S.toolPage++; return ' '; }, T('Next') + ' ⟶  ' + (S.toolPage + 1) + ' / ' + pages, true]);
    }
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
    if (tab === 'only') {
      body.push([() => { onlyPart(null); return T('all'); }, (S.isolate ? '○ ' : '◉ ') + T('Show all'), true]);
      for (const [k, g] of partKinds()) body.push([() => { onlyPart(k); return g.name; }, (S.only === k && S.isolate ? '◉ ' : '○ ') + g.name + ' · ' + g.ids.length, true]);
    }
    if (tab === 'lang') {
      const all = S.langs || [], pages = Math.max(1, Math.ceil(all.length / 14)); S.toolPage = (S.toolPage || 0) % pages;
      for (const [code, name] of all.slice(S.toolPage * 14, S.toolPage * 14 + 14)) body.push([() => { ask('settings.set', { key: 'language', value: code }, (r, err) => { if (err) toast(err); else loadWords(code); }); return name; }, (code === S.lang ? '◉ ' : '○ ') + name, true]);
      if (pages > 1) body.push([() => { S.toolPage++; return ' '; }, T('Next') + ' ⟶  ' + (S.toolPage + 1) + ' / ' + pages, true]);
    }
    if (tab === 'saved') {
      for (const r of S.rooms.slice(0, 8)) body.push([() => { loadRoom(r.name); return TF('Opening {}', r.name); }, (r.name === S.room ? '◉ ' : '▣ ') + r.name, true]);
      body.push([() => { saveRoom(newRoomName()); return T('Saved') + ': ' + S.room; }, '＋ ' + T('Save room'), true]);
      for (const b of saved('modeldive.bookmarks').slice(0, 5)) body.push([() => openBookmark(b), '★ ' + b.name, true]);
      for (const l of saved('modeldive.layouts').slice(0, 5)) body.push([() => openLayout(l), '▦ ' + l.name, true]);
    }
    return { items, body, tab };
  }
  // The question answered again after a change: what it said before, and what it says now.
  function outcome() {
    const cmp = S.nodes.get('P.compare'); if (!cmp || !cmp.d) return null; const said = cmp.d.split(' · ');
    const find = (k) => { const l = said.find((x) => x.startsWith(T(k)) || x.startsWith(k)); return l ? l.replace(/^[^:：]*[:：]\s*/, '').trim() : ''; };
    return { was: find('before:'), is: find('after:') };
  }
  function paintChange(c, W, wrap, ink) {
    const y = 474, o = S.state.busy ? null : outcome(), x = 28, w = W - 56, mut = S.lightTheme ? '#475569' : '#a9bbd2';
    c.fillStyle = S.lightTheme ? 'rgba(201,106,0,0.10)' : 'rgba(255,176,64,0.12)'; c.beginPath(); c.roundRect(14, y, W - 28, 206, 18); c.fill();
    wrap(T('What changed'), '700 28px system-ui, sans-serif', S.lightTheme ? '#b35c00' : '#ffb040', x, y + 26, w, 30, 1);
    if (!o) { wrap(T('Running') + '…', '500 28px system-ui, sans-serif', ink, x, y + 76, w, 34, 1); return y - 6; }
    wrap(T('before:') + ' ' + o.was, '500 25px system-ui, sans-serif', mut, x, y + 64, w, 30, 2);
    if (o.was === o.is) wrap(T('Nothing changed'), '700 30px system-ui, sans-serif', ink, x, y + 140, w, 34, 1); else wrap(T('after:') + ' ' + o.is, '600 27px system-ui, sans-serif', S.lightTheme ? '#c2410c' : '#ff9d5c', x, y + 130, w, 32, 2);
    return y - 6;
  }
  // The card may be closed by the time the answer is there: it is said in a line as well.
  function tellChange() {
    if (!S.tell) return; if (S.state.busy) { S.tell.busy = true; return; } const o = outcome(); if (performance.now() - S.tell.at > 60000) { S.tell = null; return; }
    if (!o || !o.is || !S.tell.busy && performance.now() - S.tell.at < 2500) return; S.tell = null; S.menuDirty = true;
    if (!(S.menuOpen && S.vtab === 'part')) toast(T('What changed') + ': ' + (o.was === o.is ? T('Nothing changed') : '“' + o.is.slice(0, 90) + '”'), 7000);
  }
  function menuTexture() {
    if (!S.menuDirty && menuTexture.done) return menuTex;
    S.menuDirty = false; menuTexture.done = true; S.lastMenuPaint = performance.now();
    const c = mctx, W = 1024, H = 768;
    const rr = (x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
    c.save();
    c.setTransform(mcanvas.width / W, 0, 0, mcanvas.height / H, 0, 0);
    c.clearRect(0, 0, W, H);
    c.fillStyle = S.lightTheme ? 'rgba(246,248,250,0.98)' : 'rgba(20,32,54,0.985)'; rr(0, 0, W, H, 32); c.fill();
    c.strokeStyle = S.lightTheme ? 'rgba(15,23,42,0.14)' : 'rgba(86,204,255,0.95)'; c.lineWidth = 6; rr(2, 2, W - 4, H - 4, 30); c.stroke();
    // Words that mix Arabic with numbers and Latin names keep their order.
    c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'; c.textAlign = 'left'; c.textBaseline = 'middle';
    menuButtons = [];
    const own = S.vtab === 'ask' ? paintAsk : S.vtab === 'page' ? paintPage : cardsOn() ? paintCards : null, board = S.vtab === 'learn' || S.vtab === 'maths', shelf = !!own || board || shelfOn(), { items, body, tab } = shelf ? { items: [], body: [], tab: 'pick' } : menuItems(); if (own) own(c, W, H, rr); else if (board) paintBoard(c, W, H, rr); else if (shelf) paintShelf(c, W, H, rr);
    const tabGap = 8, tabW = Math.floor((W - 40 - (items.length - 1) * tabGap) / items.length);
    items.forEach(([id, l], i) => {
      const x = 20 + i * (tabW + tabGap), r = [x, 20, tabW, 64];
      const active = tab === id.slice(4) || (id === 'tab:tools' && /actions|models|saved|settings|lang/.test(tab));
      const hovered = S.menuHover === menuButtons.length;
      c.fillStyle = active ? '#38bdf8' : hovered ? 'rgba(56,189,248,0.28)' : (S.lightTheme ? '#e2e8f0' : 'rgba(255,255,255,0.08)');
      rr(...r, 16); c.fill();
      if (hovered && !active) { c.strokeStyle = '#38bdf8'; c.lineWidth = 3; rr(...r, 16); c.stroke(); }
      c.fillStyle = active ? '#06101c' : (S.lightTheme ? '#0f172a' : '#e6edf3');
      c.font = (active ? '700 ' : '600 ') + '28px system-ui, sans-serif';
      c.fillText(String(l).slice(0, 18), x + 16, 52, tabW - 32);
      menuButtons.push({ r, id });
    });
    let cardTop = 112, cardFoot = 690;
    if (tab === 'part') {
      // What it is, what it is for, and everything known about it, in lines you can read.
      const n = S.nodes.get(S.cardOf), t = (n && n.t) || {}, wrap = (text, font, col, x, y, w, lh, most) => { c.font = font; c.fillStyle = col; let row = '', k = 0; for (const q of String(text).split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > w) { if (k + 1 >= most) { row += ' …'; break; } c.fillText(row, x, y + k++ * lh); row = q; } else row = row ? row + ' ' + q : q; } if (row) c.fillText(row, x, y + k++ * lh); return y + k * lh; };
      const what = n ? plainly(n) : '';
      const where = [t.layer != null ? T('layer') + ' ' + t.layer : '', t.head != null ? T('head') + ' ' + t.head : ''].filter(Boolean).join(' · '), facts = n ? String(n.d || '').split(/\n| · /).map((x) => x.trim()).filter((x) => x && x !== n.l && !/^(min|max|mean|σ|near zero|outlier|QK|OV|same token|hidden size|residual norm|KV cache)\b/.test(x) && x !== where && !partTitle(n).includes(x)) : [], ink = S.lightTheme ? '#0f172a' : '#f0f6fc', told = S.edits.length > 0 || S.nodes.has('P.compare'), chart = !told && n && n.v && n.v.length > 8 && n.k !== 'head' && rich.kind !== 'data';
      const tw = chart ? 620 : W - 56; let y = wrap(n ? (n.k === 'point' && n.d ? rowText(n.d) : partTitle(n)) : '', '700 38px system-ui, sans-serif', ink, 28, 44, tw, 44, 2); if (where && !partTitle(n).includes(where)) y = wrap(where, '600 24px system-ui, sans-serif', '#8ea3bd', 28, y - 4, tw, 30, 1);
      if (what) y = wrap(what, '500 27px system-ui, sans-serif', S.lightTheme ? '#1d4ed8' : '#8fd0ff', 28, y + 4, tw, 33, 2) + 4;
      if (n && n.k !== 'point' && !told) for (const f of facts.slice(0, 6)) { if (y > 262) break; c.fillStyle = '#5fd6a8'; c.beginPath(); c.arc(36, y + 1, 4.5, 0, TAU); c.fill(); y = wrap(f, '500 24px system-ui, sans-serif', S.lightTheme ? '#334155' : '#cdd8e6', 52, y, tw - 24, 29, 1); }
      if (chart) paintChart(c, n, 670, 26, 326, 230, false); cardTop = Math.max(chart ? 268 : 120, Math.min(300, y + 8)); if (told) cardFoot = paintChange(c, W, wrap, ink); c.textBaseline = 'middle'; c.textAlign = 'left';
    }
    if (tab === 'draw' || tab === 'nums') {
      paintInput(c, W, H, tab);
    } else if (tab === 'keys') {
      paintKeyboard(c, W, H);
    } else if (tab === 'inspect') {
      const n = S.nodes.get(S.selected);
      if (n) paintChart(c, n, 20, 110, W - 40, H - 170, true);
      else { c.fillStyle = '#8b949e'; c.font = '28px system-ui, sans-serif'; c.fillText(T('Point at a layer, head or token and press select'), 30, 300); }
    } else {
      body.slice(0, 15).forEach(([f, l, on, hint0], i) => {
        const hint = cardFoot < 690 ? '' : hint0;
        const col = i % 3, row = Math.floor(i / 3), big = tab === 'quick' || tab === 'part', rows = Math.ceil(Math.min(15, body.length) / 3), rh = Math.min(184, 566 / rows), r = tab === 'part' || (tab === 'pick' && body.some((x) => x[3])) ? (() => { const rn = Math.ceil(body.length / 2), ph = Math.min(118, (cardFoot - cardTop) / rn); return [20 + (i % 2) * 498, cardTop + Math.floor(i / 2) * ph, 486, ph - 12]; })() : big ? [20 + col * 332, 112 + row * rh, 316, rh - 16] : [20 + col * 332, 108 + row * 116, 316, 98];
        const idx = menuButtons.length;
        const primary = tab === 'quick' && i === 0;
        const flashed = S.menuFlash && S.menuFlash.i === idx && (performance.now() - S.menuFlash.at < 450);
        const hovered = on !== false && S.menuHover === idx;
        c.fillStyle = on === false ? 'rgba(255,255,255,0.03)' : flashed ? '#34d399' : primary ? (hovered ? '#7dd3fc' : '#38bdf8') : hovered ? 'rgba(56,189,248,0.42)' : (S.lightTheme ? '#ffffff' : 'rgba(120,170,235,0.20)');
        rr(...r, 18); c.fill();
        if (flashed) { c.strokeStyle = '#a7f3d0'; c.lineWidth = 4; rr(...r, 18); c.stroke(); }
        else if (hovered) { c.strokeStyle = '#7dd3fc'; c.lineWidth = 3.5; rr(...r, 18); c.stroke(); }
        else if (on !== false && !primary) { c.strokeStyle = 'rgba(150,195,245,0.55)'; c.lineWidth = 2.5; rr(...r, 18); c.stroke(); }
        c.fillStyle = on === false ? '#6e7681' : (primary || flashed) ? '#06101c' : (S.lightTheme ? '#0f172a' : '#f0f6fc');
        c.font = (primary || hovered || flashed ? '700 ' : '600 ') + (big ? '34px' : '26px') + ' system-ui, sans-serif';
        // A hint too long for one line takes two; squeezed into one it could not be read.
        const lines = []; if (hint) { c.font = '500 21px system-ui, sans-serif'; let row = ''; for (const q of String(hint).split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > r[2] - 32) { lines.push(row); row = q; } else row = row ? row + ' ' + q : q; } lines.push(row); if (lines.length > 2) { lines.length = 2; lines[1] += ' …'; } c.font = (hovered || flashed ? '700 ' : '600 ') + '27px system-ui, sans-serif'; }
        let name = String(l); if (hint) { while (name.length > 8 && c.measureText(name).width > r[2] - 32) name = name.slice(0, -2).trimEnd() + '…'; } else name = name.slice(0, 34);
        c.fillText(name, r[0] + 18, r[1] + r[3] * (lines.length > 1 ? 0.24 : hint ? 0.34 : 0.5), r[2] - 32);
        if (hint) { c.font = '500 21px system-ui, sans-serif'; c.fillStyle = flashed ? '#06101c' : S.lightTheme ? '#475569' : '#a9bbd2'; lines.forEach((q, k) => c.fillText(q, r[0] + 18, r[1] + r[3] * (lines.length > 1 ? 0.54 + k * 0.25 : 0.72), r[2] - 32)); }
        menuButtons.push({ r, f: on === false ? null : f, label: String(l) });
      });
      if (tab === 'actions' && S.results.length) { c.fillStyle = '#8b949e'; c.font = '22px system-ui, sans-serif'; c.fillText(S.results[0].name.replace(/^view\./, '') + ': ' + S.results[0].text.slice(0, 60), 24, H - 56); }
    }
    if (!shelf) { c.fillStyle = S.lightTheme ? 'rgba(15,23,42,0.35)' : 'rgba(150,195,245,0.6)'; rr(W / 2 - 90, H - 17, 180, 7, 4); c.fill(); }
    // Live animated progress / loading bar + status banner right inside the VR menu
    const isBusy = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected);
    const statusLive = S.menuStatus && (performance.now() - S.menuStatus.at < 3500);
    if (!shelf && (isBusy || statusLive)) {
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
    else if (k === 'run') { if (S.vtab === 'ask') askNow(S.typed); else if (S.typed.trim()) runPrompt(S.typed.trim()); }
    else { S.typed += S.shift ? k.toUpperCase() : k; S.shift = false; }
    if (S.vtab === 'ask' && k !== 'run') asking.typed = S.typed; S.menuDirty = true;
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
    if (S.vtab !== 'ask') (rich.kind === 'life' ? ['ATGGCTAGCAAGGGCGAGGAACTGTTCACC', 'ATGGTGCACCTGACTCCTGAGGAGAAGTCT', 'GCGCTATAAAAGGCGCCATGGCTAGCTAA', 'ATGCGTAGCGAATTCTTGCAACGGATCCTT'] : netView() ? ['what a wonderful day', 'the cat sat on the mat', 'good morning', 'I do not like this'] : S.source === 'Tokenization space' ? ['unbelievable tokenization', 'مرحبا بالعالم', 'x = 3.14159', 'The cat sat on the mat'] : PRESETS).slice(0, 4).forEach((p, i) => {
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
      const near = /hands/.test(S.inputs || ''), big = boardOn(), D = near ? 0.52 : big ? 1.05 : 0.95, W2 = near ? (big ? 0.3 : 0.25) : big ? 0.56 : 0.37;
      if (!big && menuAt.menu && S.lastHeadPose) { putMenu(menuAt.menu, W2); S.menuFixed = true; return; }
      const tilt = big ? 0.2 : 0.6;
      const st = Math.sin(tilt), ct = Math.cos(tilt);
      const c = [hm[12] + fx * D, Math.max(0.6, hm[13] - (near ? (big ? 0.2 : 0.26) : big ? 0.16 : 0.48)), hm[14] + fz * D];
      menuPose = {
        c,
        u: [rx * W2, 0, rz * W2],
        v: [fx * st * W2 * 0.75, ct * W2 * 0.75, fz * st * W2 * 0.75],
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
    if (now - (S.lastMenuPressAt || 0) < 60) return;
    const m = menuButtons[i];
    if (!m) return;
    S.lastMenuPressAt = now;
    S.menuFlash = { i, at: now };
    if (src) haptic(src, 0.55);
    try {
      if (m.id === 'tab:home') homeAsk();
      else if (m.id) {
        S.vtab = m.id.slice(4); cards.page = 0; if (S.vtab === 'ask') openAsk();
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
  // A fingertip that goes through the menu's face presses what it touches.
  const pokes = new WeakMap();
  function pokeMenu(frame) {
    if (!S.menuOpen || !menuPose || !frame.getJointPose) return;
    for (const src of frame.session.inputSources) {
      const j = src.hand && src.hand.get('index-finger-tip'), p = j && frame.getJointPose(j, S.refSpace); if (!p) continue;
      const t = p.transform.position, n = norm(cross(menuPose.u, menuPose.v)), d = dot(n, sub([t.x, t.y, t.z], menuPose.c)), was = pokes.get(src);
      pokes.set(src, d);
      if (was == null || !(was > 0.004 && d <= 0.004 && d > -0.06)) continue;
      const hit = pickMenu([t.x + n[0] * 0.1, t.y + n[1] * 0.1, t.z + n[2] * 0.1], n.map((x) => -x));
      if (hit && hit.menu >= 0) menuPress(hit.menu, src);
    }
  }
  function toggleMenu() {
    const card = S.menuOpen && S.vtab === 'part'; S.menuOpen = card || !S.menuOpen; if (S.vtab === 'part') S.vtab = 'quick';
    S.menuFixed = false; menuPose = null; S.menuDirty = true;
  }
  // Where the menu and the card stand, from you: angle, height, distance. Moved by hand (the grip,
  // or the trigger on an empty spot of it), the next one opens in the same place.
  const menuAt = { part: null, menu: null }, menuKind = () => (S.vtab === 'part' ? 'part' : 'menu');
  let menuDrag = null; const swipe = { src: null, x: 0, at: 0 };
  function shelfPage(d) { if (cardsOn()) { cards.page = Math.max(0, Math.min(cards.pages - 1, cards.page + d)); S.menuDirty = true; return; } const list = (picks.ready ? picks.list.ready : picks.list.models) || [], pages = Math.max(1, Math.ceil(list.length / 9)); picks.page = Math.max(0, Math.min(pages - 1, picks.page + d)); S.menuDirty = true; }
  function putMenu(k, W2) {
    const h = S.lastHeadPose; if (!h) return; const f = turned(h.fw, -k.a), c = [h.p[0] + f[0] * k.d, h.p[1] + k.y, h.p[2] + f[2] * k.d];
    faceMenu(c, W2);
  }
  function faceMenu(c, W2) {
    const h = S.lastHeadPose, to = norm(sub(h.p, c)), u = norm(cross([0, 1, 0], to)), v = cross(to, u);
    menuPose = { c, u: u.map((x) => x * W2), v: v.map((x) => x * W2 * 0.75) };
  }
  function dragMenu(src, hit) {
    if (S.vtab === 'draw' && hit.px != null) { ink.last = null; if (!ink.used) ink.v.fill(0); if (inkAt(hit.px, hit.py)) { ink.src = src; return true; } }
    if ((shelfOn() || cardsOn()) && S.menuOpen) { swipe.src = src; swipe.x = hit.px; return true; }
    if (boardOn() || !menuPose) return false; menuDrag = { src, t: hit.t, off: sub(menuPose.c, hit.p) }; haptic(src, 0.3); return true; }
  function dragStep(frame) {
    const h = S.lastHeadPose; if (!h) return;
    if (wb.drag) { const q = rayOf(wb.drag.src, frame); if (q && wb.pose && wb.pose.c) { const at = [0, 1, 2].map((i) => q.o[i] + q.d[i] * wb.drag.t + wb.drag.off[i]); wb.pose.c = at; wb.pose.f = norm([h.p[0] - at[0], 0, h.p[2] - at[2]]); } else wb.drag = null; }
    if (!S.menuOpen) { menuDrag = null; ink.src = null; swipe.src = null; return; }
    if (ink.src) { const q = rayOf(ink.src, frame), p = q && pickMenu(q.o, q.d); if (p) inkAt(p.px, p.py); return; }
    if (swipe.src) { const q = rayOf(swipe.src, frame), p = q && pickMenu(q.o, q.d); if (p && Math.abs(p.px - swipe.x) > 150) { shelfPage(p.px < swipe.x ? 1 : -1); swipe.x = p.px; } return; }
    if (S.vtab === 'pick' || cardsOn()) for (const src of frame.session.inputSources) { const a = src.gamepad && src.gamepad.axes, x = a ? (Math.abs(a[2] || 0) > Math.abs(a[3] || 0) ? a[2] : a[3]) || 0 : 0, now = performance.now(); if (Math.abs(x) > 0.6 && now - swipe.at > 380) { swipe.at = now; if (shelfOn() || cardsOn()) shelfPage(Math.sign(x)); else { picks.page = Math.max(0, picks.page + Math.sign(x)); S.menuDirty = true; } haptic(src, 0.3); } }
    // Left far behind, it is no longer read; it only kept the console away.
    if (menuPose && !boardOn() && len(sub(menuPose.c, h.p)) > 3) { S.menuOpen = false; S.vtab = 'quick'; menuDrag = null; return; }
    const g = menuDrag, ray = g && rayOf(g.src, frame); if (!ray || !menuPose) return;
    const c = [0, 1, 2].map((i) => ray.o[i] + ray.d[i] * g.t + g.off[i]), d = sub(c, h.p), far = Math.hypot(d[0], d[2]); if (far < 0.25) return;
    faceMenu(c, len(menuPose.u)); S.menuFixed = true;
    menuAt[menuKind()] = { a: Math.atan2(d[0] * -h.fw[2] + d[2] * h.fw[0], d[0] * h.fw[0] + d[2] * h.fw[2]), y: d[1], d: far };
  }
  function dropMenu(src) {
    if (wb.drag && wb.drag.src === src) { wb.drag = null; return true; }
    if (ink.src === src) { ink.src = null; ink.last = null; askInput({ drawing: [...ink.v].map((v) => Math.round(v * 9)).join('') }); return true; }
    if (swipe.src === src) { swipe.src = null; return true; }
    if (!menuDrag || menuDrag.src !== src) return false; menuDrag = null; return true; }
  // The card of a part: what you can do to it, beside it, turned to you.
  function openCard(n, at) {
    const h = S.lastHeadPose; if (!h) return;
    // Below the eyes and to the side the part is not on, so the part stays in sight; or where you
    // moved the last one.
    const hands = /hands/.test(S.inputs || ''), d = sub(at, h.p), left = d[0] * -h.fw[2] + d[2] * h.fw[0] < 0 ? 1 : -1, was = menuAt.part;
    putMenu(was || { a: left * 0.4, y: hands ? -0.28 : -0.4, d: hands ? 0.56 : 0.95 }, hands ? 0.2 : 0.34); air.v = [0, 0, 0]; dive.v = [0, 0, 0];
    S.play = false; S.cardOf = n.id; S.vtab = 'part'; S.menuOpen = true; S.menuFixed = true; S.menuDirty = true; S.menuHover = -1;
  }

  // ------------------------------------------------------------------------------------------
  // Connection

  function send(m) {
    if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(m));
  }

  function deviceName() {
    const ua = navigator.userAgent;
    // Apple Vision Pro says it is a Mac; a Mac has no touch and its Safari no headset.
    const vision = navigator.xr && navigator.maxTouchPoints > 0 && /Macintosh/.test(ua) && /Safari/.test(ua) && !/Chrome|Chromium|Edg/.test(ua);
    const known = [[vision ? /./ : /visionOS|Apple Vision/i, 'Apple Vision Pro'], [/Quest 3S/i, 'Meta Quest 3S'], [/Quest 3/i, 'Meta Quest 3'], [/Quest Pro/i, 'Meta Quest Pro'], [/Quest 2/i, 'Meta Quest 2'], [/OculusBrowser|Quest/i, 'Meta Quest'], [/Pico/i, 'Pico'], [/Vive|Wave/i, 'HTC VIVE'], [/Magic ?Leap/i, 'Magic Leap'], [/Android XR|Moohan/i, 'Android XR'], [/iPhone/i, 'iPhone'], [/iPad/i, 'iPad'], [/Android/i, 'Android'], [/Mac OS X/i, 'Mac browser'], [/Windows/i, 'Windows browser'], [/Linux/i, 'Linux browser']];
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
    // One connection at a time: a retry still waiting, or an older socket, must not open a second.
    clearTimeout(S.retryAt);
    if (S.ws && S.ws.readyState < 2) { S.ws.onclose = S.ws.onmessage = null; try { S.ws.close(); } catch (_) {} }
    setStatus(T('Connecting…'));
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    S.ws = ws;
    ws.onopen = () => send({ t: 'hello', token: authToken, have: S.seq, epoch: S.epoch || '', agent: navigator.userAgent, mode: S.mode, caps: S.caps });
    S.heard = performance.now();
    ws.onmessage = (ev) => { if (S.ws !== ws) return; S.heard = performance.now(); let m; try { m = JSON.parse(ev.data); } catch (_) { return; } handle(m); };
    ws.onclose = () => {
      if (S.ws !== ws) return;   // a newer connection took over
      if (S.connected && S.session) toast(T('Reconnecting…'));
      S.connected = false;
      showLink();
      if (!authToken) return;
      setStatus(T('Reconnecting…'), 'bad');
      S.retryAt = setTimeout(connect, S.retry);
      S.retry = Math.min(S.retry * 2, 10000);
    };
  }

  // Wi-Fi goes away without saying so (the headset sleeps, or you walk to another room): silence
  // for twelve seconds counts as gone, and coming back connects at once.
  function again() { if (!authToken) return; const old = S.ws; S.retry = 500; if (old) { old.onclose = null; old.onmessage = null; try { old.close(); } catch (_) {} } S.connected = false; connect(); }
  setInterval(() => { if (S.connected && document.visibilityState !== 'hidden' && performance.now() - (S.heard || 0) > 12000) again(); }, 3000);
  for (const [t, e] of [[window, 'online'], [document, 'visibilitychange']]) t.addEventListener(e, () => { if (authToken && document.visibilityState !== 'hidden' && !S.connected && S.ws && S.ws.readyState !== 0) again(); });

  function applyNodes(list, map) { for (const j of list || []) { if (j.k === 'portal' && j.b && !j.x) { j.x = doorFrame(j.b); if (j.a === undefined || j.a > 0.3) j.a = 0.3; } map.set(j.id, j); } }

  function handle(m) {
    if (m.seq != null && m.t !== 'full' && S.seq && m.seq <= S.seq) return;   // had it already
    if (m.seq != null && m.t !== 'full' && m.seq !== S.seq + 1 && S.seq) {
      // A gap: ask for everything again (ordered stream).
      send({ t: 'resync' });
      return;
    }
    switch (m.t) {
      case 'welcome':
        // A visit starts clean: a saved room, with its edits, opens only when it is asked for.
        setTimeout(() => send({ t: 'rooms' }), 300);
        // Left open while the app was updated: this page is an old one.
        if (m.page) { if (!S.page) S.page = m.page; else if (S.page !== m.page) { if (!S.session) { location.reload(); return; } S.stale = true; toast(T('ModelDive was updated: leave VR and enter again'), 12000); } }
        if (m.epoch !== S.epoch) { S.epoch = m.epoch; S.seq = 0; }   // the app was started again: its numbers are new
        // The brain of the entrance is made while the page is still flat: in the headset it would stop the picture.
        if (!brain) setTimeout(() => { if (!brain) try { brain = mind(); } catch (_) {} }, 400);
        S.connected = true; S.retry = 1000; S.me = m.peer; S.link = linkLabel(m.link);
        setStatus(T('Connected') + ' · ' + m.server, 'ok');
        showLink();
        break;
      case 'full':
        keepExhibit(m.scene && m.scene.source); S.nodes = new Map(); S.edges = new Map();
        loadScene(m.scene); S.state = m.state || {}; S.peers = m.peers || [];
        stateChanged();
        break;
      case 'scene':
        keepExhibit(m.scene && m.scene.source); S.nodes = new Map(); S.edges = new Map(); loadScene(m.scene);
        break;
      case 'delta': {
        const d = m.d || {};
        if (d.source !== undefined) keepExhibit(d.source);
        for (const id of d.del || []) S.nodes.delete(id);
        applyNodes(d.upd, S.nodes); applyNodes(d.add, S.nodes);
        for (const id of d.edel || []) S.edges.delete(id);
        applyNodes(d.eset, S.edges);
        if (d.source !== undefined) { S.source = d.source; S.title = d.title; S.timeline = d.timeline || null; S.family = d.family || ''; S.style = d.style || ''; legendUi(); arrived(); }
        if (S.selected && S.nodes.get(S.selected) && !$('info').hidden) describe(S.nodes.get(S.selected));
        S.dirty = true;
        break;
      }
      case 'state': {
        const prevView = S.state && S.state.view;
        const prevBusy = !!(S.state && S.state.busy);
        const mk = JSON.stringify((m.state && m.state.models) || []);
        S.state = m.state || {};
        if (S.state.lang && S.lang && S.state.lang !== S.lang) loadWords(S.state.lang);
        stateChanged();
        if (S.state.view && S.state.view !== prevView) {
          S.menuStatus = { text: TF('Opened {}', roomLabel(S.state.view)), at: performance.now() };
          S.menuDirty = true;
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
        } else if (m.ok && m.result && S.session && m.name !== 'workspace.set') {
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
        if (m.room && (m.op === 'room_load' || m.op === 'room_undo')) { applyRoom(m.room); S.roomOf = roomPlace(m.room); roomKey = JSON.stringify(roomJson()); }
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
    arrived();
  }
  // Another scene stands here now, sent whole or as a change of the one before: take the place in
  // it that belongs to it. (A world that came as a change kept the size of the room before it.)
  function arrived() {
    S.scenes = (S.scenes || 0) + 1;
    hallLayout();
    const rk = S.source + '|' + S.family + '|' + S.style;
    if (S.mode === '2d' && !hall.on && rk !== room.fitKey) { room.fitKey = rk; inside.on = false; fit(); if (world.arrive) { room.kind = roomKind(); roomWalk(null); } }
    // A voice or a painter is not run unasked: say which button builds its world.
    if (S.session && S.source === '3-D world' && S.style !== 'world' && rk !== world.key) setTimeout(() => { if (S.session && !inLobby() && S.source === '3-D world' && S.style !== 'world' && !S.state.busy) toast(T('Build the world') + ': ↻ ' + T('Run'), 9000); }, 2500);
    // In a headset: through a portal you arrive standing in the next room.
    // The 3-D world is a way to walk: one stands at its entrance (on a table, in passthrough).
    if (S.session && rk !== world.key && (world.arrive || (S.mode === 'immersive-vr' && roomKind() === 'world')) && !hall.on) { room.kind = roomKind(); if (room.kind) roomWalk(null); }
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
        orbit.target = c; orbit.dist = Math.max(0.6, e * 2.6); if (rich.kind === 'data') { orbit.target = [0, c[1] + 0.25, c[2]]; orbit.dist = Math.max(e * 2.2, 3.4); }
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
    const mine = mbPiece(n);
    if (mine) return [...S.nodes.values()].filter((m) => mbPiece(m) === mine).map((m) => m.id);
    if (n.k === 'layer' && t.layer != null) return [...S.nodes.values()].filter((m) => m.t && m.t.layer === t.layer && m.t.token == null).map((m) => m.id);
    return [n.id];
  }
  // Parts that can be taken out by pulling (a head, a layer's MLP); everything else you hold is the model.
  // Mindbreaker: the model lies in pieces, and what a hand does to one is done to the model. The
  // computer says what letting go here would do, so the hand and the mouse follow one rule.
  const mbPiece = (n) => { const m = n && S.source === 'mindbreaker' && viewAction('drop') && /^[ps](\d+)/.exec(n.id); return m ? 'id:' + m[1] : null; };
  // What the computer says about it: its answer in words, or what went wrong.
  const mbSays = (r) => { const w = r && (r.message || r.text || r); return typeof w === 'string' ? w.replace(/^error:\s*/i, '') : ''; };
  function mbAsk(g) {
    if (g.two) return;   // it is being stretched, not carried
    const now = performance.now(); if (g.asking || now - (g.asked || 0) < 160) return;
    g.asked = now; g.asking = true;
    ask(viewAction('drop').name, { piece: mbPiece(g.node), x: g.x[0], y: g.x[1], z: g.x[2], ask: true }, (r) => { g.asking = false; const w = mbSays(r); if (w && w !== g.words && g.held && !g.two) { g.words = w; haptic(g.src, 0.3); toast(w, 1800); } }, true);
  }
  function mbLetGo(g) {
    if (g.done) return;   // both hands held this one: the first to let go has said it
    g.done = true;
    // Only what this hand did counts: a piece made larger from the menu before is not a gesture.
    const piece = mbPiece(g.node), k = (S.scale[g.node.id] || 1) / (g.scale0 || 1), far = len(g.x) * place.scale;
    for (const id of g.ids) { if (g.scale0 && g.scale0 !== 1) S.scale[id] = g.scale0; else delete S.scale[id]; }
    phys.delete('g:' + g.node.id); offs.dirty = true;
    if (g.two && g.span0 == null) return;   // the other hand only helped to stretch
    if (Math.abs(k - 1) > 0.08 && (g.two || far < 0.15)) { mbDo('piece', { piece, times: k }); haptic(g.src, 0.8); return; }
    if (g.two || (far < 0.04 && S.session)) return;
    haptic(g.src, 0.8);
    ask(viewAction('drop').name, { piece, x: g.x[0], y: g.x[1], z: g.x[2] }, (r, err) => { const w = err || mbSays(r); if (w) toast(w, 2200); }, true);
  }
  function mbDo(what, args) { const a = viewAction(what); if (a) ask(a.name, args, (r, err) => { if (err) toast(err); }); }
  const canPull = (n) => !!mbPiece(n) || !!n && !!n.t && n.t.layer != null && (n.k === 'head' && n.t.head != null || /^F/.test(n.id)) && !!viewAction('intervene') || dataPoint(n);
  // Data by hand: hold a point and drop it on a label's swatch (or among points of another
  // label) to relabel its row, or on the red swatch to take the row out.
  const dataPoint = (n) => !!n && n.k === 'point' && S.family === 'dataset' && n.t && n.t.unit != null && !!viewAction('edit');
  const byLabel = () => S.nodes.has('bin1');
  function dropTarget(g) {
    const bins = [...S.nodes.values()].filter((n) => /^bin\d$/.test(n.id) || byLabel() && /^lg\d+$/.test(n.id));
    let best = null, near = 0.09;   // about five degrees off the beam
    if (g.ray) for (const n of bins) { const c = sub(M.point(modelMatrix(), n.p), g.ray.o), l = len(c), a = Math.acos(Math.max(-1, Math.min(1, dot(c, g.ray.d) / (l || 1)))); if (a < near) { near = a; best = n; } }
    if (best || !byLabel()) return best;
    const at = g.node.p.map((x, i) => x + g.x[i]), pts = [...S.nodes.values()].filter((n) => n.k === 'point' && n.id !== g.node.id).map((n) => [len(sub(n.p, at)), n.c]).filter((x) => x[0] < 0.12).sort((a, b) => a[0] - b[0]).slice(0, 5), votes = new Map();
    for (const [, c] of pts) votes.set(c, (votes.get(c) || 0) + 1);
    const [c, k] = [...votes].sort((a, b) => b[1] - a[1])[0] || [];
    return k >= 3 && c !== g.node.c ? bins.find((n) => n.id.startsWith('lg') && n.c === c) || null : null;
  }
  const swatchName = (n) => (n.l || '').replace(/ · \d+$/, '');
  function editRows(op, rows, label) { ask(viewAction('edit').name, label == null ? { op, rows } : { op, rows, label }, (r, err) => toast(err || (r && r.edit_error) || (op === 'undo' ? T('Undo') : op === 'drop' ? T('Take out') + ' · ' + rows.length : rows.length + ' → ' + label), 2500)); }
  function dropPoint(g) {
    const to = dropTarget(g); g.over = null;
    if (!to || to.c === g.node.c) return;
    haptic(g.src, 1); editRows(to.id.startsWith('bin') ? 'drop' : 'label', [g.node.t.unit], to.id.startsWith('bin') ? null : swatchName(to));
  }
  // Whatever is a body of its own can be picked up and put somewhere else.
  const movable = (n) => !!n && !n.portal && !/^(star|cloud|panel|portal|label|dots|estar|char|merge|rope)$/.test(n.k) && !/^(EMB|P\.|LT)/.test(n.id) && !(S.family === 'dataset' && n.k !== 'point' && !S.nodes.has('ca0'));
  function haptic(src, k) { try { const h = src && src.gamepad && src.gamepad.hapticActuators; if (h && h[0]) h[0].pulse(k, 30 + 40 * k); } catch (_) {} }
  function grabPart(n, src) {
    const key = 'g:' + n.id;
    const g = phys.get(key) || { ids: groupOf(n), x: [0, 0, 0], v: [0, 0, 0], node: n };
    g.scale0 = S.scale[n.id] || 1; g.two = false; g.span0 = null; g.done = false;
    g.held = true; g.src = src; g.start = null; g.since = performance.now(); phys.set(key, g);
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
    if (dataPoint(g.node)) { dropPoint(g); return; }
    if (mbPiece(g.node)) { mbLetGo(g); return; }
    const d = len(g.x);
    const n = g.node, t = n.t || {};
    // In a headset the pull is measured in the room (a hand's width and a half), at any size.
    const tear = S.session ? 0.22 / place.scale : TEAR;
    if (!canPull(n)) { g.torn = d * place.scale > 0.05; haptic(g.src, g.torn ? 0.5 : 0.2); return; }   // it stays where you let go
    if (performance.now() - (g.since || 0) < 450) { return; }
    if (!g.torn && d > tear && (n.k === 'head' || n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))) {
      g.torn = true; haptic(g.src, 1);
      if (n.k === 'head') intervene({ layer: t.layer, head: t.head, part: 'head' });
      else if (n.k === 'layer') intervene({ layer: t.layer, part: 'attention' });
      else intervene({ layer: t.layer, part: 'mlp' });
      toast(T('Torn off: silenced') + ' · ' + (n.l || n.id));
    } else if (g.torn && d < tear * 0.5) {
      // Put back: restore (clear, then re-apply the parts still torn off).
      haptic(g.src, 0.4); putBack((e) => isPart(e, n));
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
    if (inside.on && !ar.lockModel) return;   // where one stands inside is no place for the model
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
  // Hold the model where it stands: an anchor the headset remembers between visits.
  async function anchorHere() {
    const f = S.frame; if (!S.session || !f || !f.createAnchor) return;
    try {
      const h = place.yaw / 2; ar.anchor = null;
      ar.anchor = await f.createAnchor(new XRRigidTransform({ x: place.pos[0], y: place.pos[1], z: place.pos[2] }, { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }), S.refSpace);
      store.del('modeldive.anchor');
      if (ar.anchor.requestPersistentHandle) store.set('modeldive.anchor', await ar.anchor.requestPersistentHandle());
    } catch (_) { /* no anchors here: the saved placement holds it */ }
  }
  function anchorBack(handle, session) { if (handle && session && session.restorePersistentAnchor) return session.restorePersistentAnchor(handle).then((a) => { ar.anchor = a; ar.lockModel = true; return true; }).catch(() => false); return Promise.resolve(false); }
  async function toggleLockModel(frame) {
    ar.lockModel = !ar.lockModel; S.needPlace = false;
    if (ar.lockModel) await anchorHere();
    if (!ar.lockModel) { if (ar.anchor && ar.anchor.delete) ar.anchor.delete(); ar.anchor = null; }
    savePlacement(); S.menuDirty = true;
    toast(ar.lockModel ? T('Model locked in the room') : T('Model unlocked'));
  }
  // Saved rooms: the whole arrangement (placement, locks, dimming, shelf positions, anchor handle,
  // bookmarks, layouts, model, view) as a named room file in the app; autosaved 2 s after a
  // change; the last room loads by itself when this headset reconnects.
  S.rooms = []; S.room = '';
  // The model as seen from where you stand: a space opens the same way anywhere.
  function relPlace() { const h = S.lastHeadPose, a = Math.atan2(h.fw[0], h.fw[2]); return { pos: turned(sub(place.pos, [h.p[0], 0, h.p[2]]), -a), yaw: place.yaw - a }; }
  function placeRel(r) { const h = S.lastHeadPose; if (!h || !r || !Array.isArray(r.pos)) return; const a = Math.atan2(h.fw[0], h.fw[2]), p = turned(r.pos, a); place.pos = [h.p[0] + p[0], p[1], h.p[2] + p[2]]; place.yaw = r.yaw + a; }
  // The next free name: Room 1, Room 2, …
  function newRoomName() { let i = 1; const taken = new Set(S.rooms.map((r) => r.name)); while (taken.has(T('Room') + ' ' + i)) i++; return T('Room') + ' ' + i; }
  function roomJson() {
    alignTrack();
    return { place: { pos: place.pos, yaw: place.yaw, scale: place.scale }, lock_model: ar.lockModel, lock_me: ar.lockMe, dim: ar.dim, anchor: store.get('modeldive.anchor') || null, inside: inside.on ? inside.layer : null,
      shelf: S.shelf.map((it) => ({ key: it.key, title: it.title, off: it.off, scale: it.scale, on: it.on })), model: S.state.model || null, view: S.state.view || null,
      bookmarks: saved('modeldive.bookmarks'), layouts: saved('modeldive.layouts').slice(0, 5), mode: S.mode,
      // Round six: the file to pre-warm, every live model session (where it stands, whether it
      // was running and with which prompt), links between parts of different models, and the two
      // reference points (touched or read off the room marker) the placement is relative to.
      model_path: S.state.model_path || null,
      rel: S.session && S.lastHeadPose ? relPlace() : null, edits: S.edits, prompt: S.lastPrompt || null, console: vcon.on, selected: S.selected,
      sessions: liveModels().map((m) => ({ path: m.path, name: m.name, place: m.place, scale: m.scale, status: m.status, prompt: m.prompt })),
      links: S.links.slice(0, 64), align: ar.align.saved || null };
  }
  function applyRoom(r) {
    if (!r) return;
    if (r.place) { place.pos = r.place.pos; place.yaw = r.place.yaw; place.scale = r.place.scale; }
    ar.lockModel = !!r.lock_model; ar.lockMe = !!r.lock_me; ar.dim = r.dim || 0;
    if (r.anchor) store.set('modeldive.anchor', r.anchor);
    if (S.session) {
      blinkNow(); S.needPlace = false; S.placeUntil = 0; inside.on = false; inside.ride = null; rigMove([0, -rig.pos[1], 0]); vcon.pose = null; if (r.console != null) vcon.on = !!r.console;
      placeRel(r.rel); const lock = ar.lockModel;
      if (lock) anchorBack(r.anchor, S.session).then((ok) => { ar.lockModel = lock; if (!ok) ar.anchor = null; });
      if (r.inside != null) S.roomInside = r.inside;
    }
    if (r.prompt) { S.lastPrompt = r.prompt; store.set('modeldive.prompt', r.prompt); }
    if (r.selected) S.selected = r.selected;
    // Its edits, once its model and view are there.
    const edits = Array.isArray(r.edits) ? r.edits.filter((e) => e && e.layer != null) : [], sameEdits = JSON.stringify(edits) === JSON.stringify(S.edits);
    if (!sameEdits || S.roomInside != null) { let n = 0; const go = () => {
      if (S.room !== r.name || ++n > 60) return;
      if (!((!r.view || S.state.view === r.view) && (!r.model || S.state.model === r.model) && (sameEdits || viewAction('intervene')) && hall.on)) { setTimeout(go, 500); return; }
      if (!sameEdits && sendEdits([{ clear: true }, ...edits])) S.edits = edits;
      if (S.roomInside != null && S.session) { goInside(S.roomInside); S.roomInside = null; }
    }; setTimeout(go, 400); }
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
    const room = roomJson(); S.roomOf = roomPlace(room);
    send({ t: 'room_save', name, room });
  }
  function loadRoom(name) { S.room = name; store.set('modeldive.room', name); send({ t: 'room_load', name }); }
  // Saved by itself two seconds after a change, while you are in the place it was made of:
  // walking into another world must not turn a saved desk into that world.
  let roomTimer = null, roomKey = '';
  const roomPlace = (r) => (r.model || '') + '|' + (r.view || '');
  function autosaveRoom() {
    if (!S.room || roomTimer) return;
    const now = roomJson(); if (S.roomOf == null || roomPlace(now) !== S.roomOf || JSON.stringify(now) === roomKey) return;
    const name = S.room; roomTimer = setTimeout(() => { roomTimer = null; const r = roomJson(); if (S.room !== name || roomPlace(r) !== S.roomOf) return; roomKey = JSON.stringify(r); saveRoom(); }, 2000);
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
  // Where you stand: the room you walk in (WebXR's floor space), moved and turned in the world.
  const rig = { pos: [0, 0, 0], yaw: 0 };
  const turned = (v, a) => { const c = Math.cos(a), n = Math.sin(a); return [v[0] * c + v[2] * n, v[1], v[2] * c - v[0] * n]; };
  function rigApply() {
    if (!S.baseSpace) return;
    // WebXR asks where the world's origin lies in your room: the inverse of where you stand.
    const o = turned([-rig.pos[0], -rig.pos[1], -rig.pos[2]], -rig.yaw), h = -rig.yaw / 2;
    S.refSpace = S.baseSpace.getOffsetReferenceSpace(new XRRigidTransform({ x: o[0], y: o[1], z: o[2] }, { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }));
  }
  function rigMove(d) { rig.pos = [rig.pos[0] + d[0], rig.pos[1] + d[1], rig.pos[2] + d[2]]; if (S.lastHeadPose) S.lastHeadPose.p = S.lastHeadPose.p.map((x, i) => x + d[i]); if (menuPose) menuPose.c = menuPose.c.map((x, i) => x + d[i]); rigApply(); }
  // Turn on the spot: about your head, not about the middle of the room.
  function rigTurn(a) {
    const h = S.lastHeadPose; if (!h) return;
    const r = turned(sub(rig.pos, h.p), a); rig.pos = [h.p[0] + r[0], rig.pos[1], h.p[2] + r[2]]; rig.yaw += a; h.fw = turned(h.fw, a);
    // An open menu comes with you: left behind, it could not be reached.
    if (menuPose) { const m = turned(sub(menuPose.c, h.p), a); menuPose = { c: [h.p[0] + m[0], h.p[1] + m[1], h.p[2] + m[2]], u: turned(menuPose.u, a), v: turned(menuPose.v, a) }; }
    rigApply();
  }
  // Stand on the floor at (x, z), looking along `fw`.
  function rigTo(x, z, fw) {
    const h = S.lastHeadPose; if (!h) return;
    if (fw) rigTurn(Math.atan2(fw[0], fw[2]) - Math.atan2(h.fw[0], h.fw[2]));
    rigMove([x - h.p[0], -rig.pos[1], z - h.p[2]]);
  }
  // The doors stand round you, wherever in your room you put the headset on: the middle of the room
  // may be metres away, and a door would be in your face. The first poses of a visit can still
  // jump, so it is looked at once more a moment later.
  function centre() {
    if (!S.centre) return;
    const n = S.centre--, h = S.lastHeadPose; if (n !== 30 && n !== 1 || !inLobby() || ar.lockModel || S.menuOpen) return;
    if (n === 30 || Math.hypot(h.p[0], h.p[2]) > 0.2) { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; dock.key = ''; S.needPlace = true; }
  }
  // A short blink covers every jump of the viewpoint: a cut is comfortable, a slide is not.
  const blink = { at: -1e9 };
  function blinkNow() { blink.at = performance.now(); }
  // The model's box in its own space, without the sky, portals and wall panels around it.
  function modelBox() {
    if (hall.on) return { lo: hall.Y(0) - 0.16, hi: hall.top, r: hall.R * 1.12 };
    const all = shownParts(); return all.box || (all.box = boxOf(all.n));
  }
  function boxOf(parts) {
    // The parts' own middle: a room's contents can stand well away from its origin.
    // A molecule is its chain: the maps of numbers beside it do not move its middle.
    const mol = S.nodes.has('ca0');
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const n of parts) {
      if (!n.p || n.k === 'star' || (n.k === 'panel' && S.family !== 'network') || n.k === 'portal' || n.k === 'cloud' || (mol && n.k === 'point') || (n.k === 'label' && S.family === 'dataset')) continue;
      for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s || 0; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
    }
    if (!isFinite(lo[1])) return { lo: 0, hi: 1, r: 0.5 };
    return { lo: lo[1], hi: hi[1], r: Math.max(0.1, Math.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 2), c: [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2] };
  }
  // The model in front of you: its front to you, a little below your eyes, near enough to reach
  // into and small enough to see whole.
  // A molecule is shown from the side of its helices (end on, a coil is only a ring), turned a
  // little so that one does not hide the next.
  function longSide() {
    let n = 0, xx = 0, zz = 0, xz = 0; for (let i = 0; S.nodes.has('ca' + (i + 4)); i++) { const d = sub(S.nodes.get('ca' + (i + 4)).p, S.nodes.get('ca' + i).p); n++; xx += d[0] * d[0]; zz += d[2] * d[2]; xz += d[0] * d[2]; }
    return n < 2 ? 0 : 0.5 * Math.atan2(2 * xz, xx - zz) + 0.45;
  }
  function placeFront() { if (S.session && focus.stack.length && wb.pose && wb.pose.view === S.state.view) return;
    const h = S.lastHeadPose; if (!h) { S.needPlace = true; return; }
    S.needPlace = false;
    const b = modelBox(), sc = Math.min((rich.kind === 'data' ? 2.3 : 1.55) / Math.max(0.05, b.hi - b.lo), (S.nodes.has('ca0') ? 1.0 : /^algorithm/.test(S.family || '') ? 1.05 : (S.family === 'network' || rich.kind === 'graph') ? 1.5 : rich.kind === 'data' ? 2.1 : rich.kind === 'life' ? 1.6 : 0.85) / b.r, 4), dist = ((S.family === 'network' || rich.kind === 'graph') ? 0.95 : rich.kind === 'data' ? 0.35 : rich.kind === 'life' ? 0.3 : 1.35) + b.r * sc;
    const low = rich.kind === 'life' ? h.p[1] - 0.42 : Math.max(0.12, h.p[1] - 0.2 - (b.hi - b.lo) * sc / 2);
    place.scale = Math.max(0.05, sc); place.yaw = Math.atan2(-h.fw[0], -h.fw[2]) + longSide();
    const c = turned((b.c || [0, 0, 0]).map((v) => v * place.scale), place.yaw);
    place.pos = [h.p[0] + h.fw[0] * dist - c[0], low - b.lo * sc, h.p[2] + h.fw[2] * dist - c[2]];
    if (S.mode === 'immersive-ar') ar.floorY = 0;
    vcon.pose = null; S.dirty = true; S.labelsDirty = true;
  }
  function recenterXR() {
    if (S.lastHeadPose) { blinkNow(); rigMove([0, -rig.pos[1], 0]); }
    inside.on = false; dive.on = false; inside.ride = null; S.spin = false; menuPose = null; S.menuFixed = false; dock.c = null; air.v = [0, 0, 0];
    if (ar.lockModel) placeFront(); else enterPlace(); savePlacement();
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
  const tags = new Map();
  function drawTag(proj, view, id, head, text, colour, at, high, world) {
    if (!text || !S.lastHeadPose) return;
    const key = head + '|' + text + '|' + colour; let t = tags.get(id);
    if (!t) { t = { cv: document.createElement('canvas'), tex: gl.createTexture(), key: '' }; t.cv.width = 1024; t.cv.height = 128; tags.set(id, t); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.tex);
    if (t.key !== key) {
      t.key = key; const c = t.cv.getContext('2d'), rtl = /[\u0590-\u08ff]/.test(text); c.clearRect(0, 0, 1024, 128); c.textBaseline = 'middle'; c.textAlign = 'center'; c.direction = rtl ? 'rtl' : 'ltr';
      c.font = '700 31px system-ui, sans-serif'; c.lineWidth = 6; c.strokeStyle = 'rgba(4,8,18,0.85)'; c.strokeText(head, 512, 24); c.fillStyle = colour; c.fillText(head, 512, 24); c.font = '700 50px system-ui, sans-serif'; c.lineWidth = 8; c.lineJoin = 'round'; c.strokeStyle = 'rgba(4,8,18,0.85)';
      const tail = text.length > 200 ? text.slice(-200) : text, big = Math.max(30, Math.min(50, 50 * 975 / Math.max(1, c.measureText(tail).width))); c.font = '700 ' + big + 'px system-ui, sans-serif'; let w = tail;
      // The longest end that fits, found by halving: a model at work changes this text many times a second.
      if (tail !== text || c.measureText(tail).width > 990) { let lo = 4, hi = tail.length; while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (c.measureText('…' + tail.slice(-mid)).width > 990) hi = mid - 1; else lo = mid; } w = '…' + tail.slice(-lo).replace(/^[\udc00-\udfff]/, '').replace(/^\S{1,14}\s+(?=\S)/, ''); }
      c.strokeText(w, 512, 82); c.fillStyle = '#f4f8ff'; c.fillText(w, 512, 82);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, t.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    const c = world ? at : M.point(modelMatrix(), at), f = norm([S.lastHeadPose.p[0] - c[0], 0, S.lastHeadPose.p[2] - c[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, [f[2] * high * 8, 0, -f[0] * high * 8]); gl.uniform3fv(quadProg.u.uV, [0, high, 0]);
    gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  // The question itself, without the chat template's turns around it.
  const asked = (t) => { const i = t.search(/user[\s↵·]/), q = i < 0 ? t : t.slice(i + 4); return q.replace(/<\|[^|]*\|>/g, '').replace(/[\s↵·]*(assistant[\s↵·]*)?$/, '').replace(/^[\s↵·]+/, ''); };
  function drawStep(proj, view) {
    if (rich.kind !== 'algorithm' || S.mode === '2d' || inside.on || !S.timeline || S.timeline.count < 2 || !/ — /.test(S.title || '')) return;
    const b = modelBox(), c = b.c || [0, 0, 0], [name, ...note] = S.title.split(' — '); drawTag(proj, view, 'step', name + '  ' + S.timeline.position + ' / ' + S.timeline.count, note.join(' — '), '#ffd479', [c[0], b.hi + 0.2 / place.scale, c[2]], 0.078);
  }
  // How a text becomes numbers, as four steps going up and away from you: the letters; the letters
  // joining pair by pair, in the order the tokenizer learned; the number of each piece; and the row
  // of values that number picks. A column keeps its colour and its place on every step.
  const tok = { on: false, text: '', data: null, asked: '', at: 0, step: 0, page: 0, rows: [], key: [], cables: new Map() };
  const TOK_C = ['#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c4a2ff', '#ffd479', '#7de3ff', '#a3e635'], TOK_FIT = 25;
  function tokSay(text) { tok.text = text; tok.data = null; tok.asked = ''; tok.page = 0; const a = viewAction('tokenize'); if (a) ask(a.name, { text }); }
  function tokTick(dt) {
    const want = !!S.session && S.mode !== '2d' && S.source === 'Tokenization space' && !inside.on && !inLobby() && !focus.stack.length && !!tok.data;
    if (S.session && S.source === 'Tokenization space') { const text = tok.text || (tok.text = asked(S.lastPrompt || '') || 'The tokenizer splits unbelievable words'); if (tok.asked !== text && S.connected) { tok.asked = text; ask('spaces.tokenize', { text }, (r) => { if (r && r.words && tok.asked === text) { tok.data = r; tok.pages = tokPages(r); tok.page = 0; tok.step = 0; tok.at = 0; tok.key = []; } }); } }
    if (want !== tok.on) { tok.on = want; if (want) { S.play = true; tok.step = 0; tok.at = 0; } S.dirty = true; near.key = ''; S.labelsDirty = true; tok.c = null; labels.key = ''; } if (!want || S.menuOpen) return;
    const W = tok.pages[tok.page], most = Math.max(...W.map((w) => w.steps.length)), all = most + 5; if (S.play) tok.at += dt * S.speed; if (tok.at > 0.9) { tok.at = 0; if (++tok.step > all) { tok.step = 0; tok.page = (tok.page + 1) % tok.pages.length; } }
    tok.most = most;
  }
  const tokPages = (r) => { const P = [[]]; let n = 0; for (const w of r.words) { const l = w.chars.length + 0.6; if (n && n + l > TOK_FIT) { P.push([]); n = 0; } P[P.length - 1].push(w); n += l; } return P; };
  function drawTok(proj, view) {
    const h = S.lastHeadPose; if (!tok.on || !h || S.menuOpen) return; const words = tok.pages[tok.page], n = words.reduce((a, w) => a + w.chars.length + 0.6, 0), u = Math.min(84, 1960 / n), x0 = (2048 - n * u) / 2;
    if (!tok.c) { tok.c = [h.p[0] + h.fw[0] * 1.55, h.p[1], h.p[2] + h.fw[2] * 1.55]; tok.f = [...h.fw]; }
    // Where every piece stands now, letter by letter.
    const L = []; let x = x0; const T4 = [];
    for (const w of words) {
      let sym = w.chars.map((ch, i) => ({ a: i, b: i + 1, t: ch })); const k = Math.min(w.steps.length, tok.step); for (let i = 0; i < k; i++) { const q = w.steps[i], l = sym[q.at], r = sym[q.at + 1]; if (l && r) sym.splice(q.at, 2, { a: l.a, b: r.b, t: q.text, now: i === tok.step - 1 }); }
      const X = (a, b) => (w.rtl ? [x + (w.chars.length - b) * u, (b - a) * u] : [x + a * u, (b - a) * u]); w.chars.forEach((ch, i) => L.push([...X(i, i + 1), ch])); let a = 0; const P = w.path.map((b, i) => { const q = [...X(a, b), w.first + i, a, b]; a = b; return q; }); T4.push(...P);
      for (const q of sym) { const own = P.find((z) => z[3] <= q.a && z[4] >= q.b); L.push([...X(q.a, q.b), q.t, own ? own[2] : -1, q.now, 1]); } x += (w.chars.length + 0.6) * u;
    }
    const letters = L.filter((q) => q.length === 3), pieces = L.filter((q) => q.length > 3), ids = tok.step > tok.most, rows = tok.step > tok.most + 1, col = (k) => TOK_C[k % TOK_C.length], clean = (t) => String(t).replace(/␣/g, '␣').replace(/[₀-₉]/g, '');
    const said = words.flatMap((w) => (tok.step >= 1 && w.steps[tok.step - 1] ? [w.steps[tok.step - 1]] : [])).sort((a, b) => a.rank - b.rank)[0];
    const heads = [[T('Your text, letter by letter'), ''], [T('Letters that often stand together are joined'), ids ? T('Done: these are its pieces') : said ? '“' + said.text + '” · ' + T('pair number') + ' ' + (said.rank + 1).toLocaleString() : ''], [T('Every piece has a number in the vocabulary'), tok.data.vocab.toLocaleString() + ' ' + T('pieces in all')], [T('The number picks a row of values: that is what the model reads'), '']];
    const f = tok.f, rt = [-f[2], 0, f[0]], W = 0.92, H = W * 300 / 2048, quad = (c, U, V, tex, a) => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1f(quadProg.u.uAlpha, a); gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, U); gl.uniform3fv(quadProg.u.uV, V); gl.drawArrays(gl.TRIANGLES, 0, 6); };
    const at = (i) => [tok.c[0] + f[0] * i * 0.07, tok.c[1] - 0.3 + i * 0.32, tok.c[2] + f[2] * i * 0.07];
    gl.activeTexture(gl.TEXTURE0);
    for (let i = 0; i < 4; i++) {
      const key = [tok.asked, tok.page, i === 0 ? '' : i === 1 ? tok.step : i === 2 ? ids : rows, S.lang, S.nodes.size].join('|'); if (!tok.rows[i]) { const cv = document.createElement('canvas'); cv.width = 2048; cv.height = 300; tok.rows[i] = { cv, tex: gl.createTexture() }; } if (tok.key[i] === key) continue; tok.key[i] = key;
      const c = tok.rows[i].cv.getContext('2d'); c.clearRect(0, 0, 2048, 300); c.textBaseline = 'middle'; c.fillStyle = 'rgba(12,20,38,0.90)'; c.beginPath(); c.roundRect(4, 4, 2040, 292, 34); c.fill(); c.strokeStyle = 'rgba(125,180,255,0.45)'; c.lineWidth = 4; c.stroke();
      const rtl = document.documentElement.dir === 'rtl'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = rtl ? 'right' : 'left'; c.fillStyle = '#7de3ff'; c.font = '700 44px system-ui, sans-serif'; c.fillText((i + 1) + '   ' + heads[i][0], rtl ? 2006 : 42, 52, 1300); c.textAlign = rtl ? 'left' : 'right'; c.fillStyle = '#ffd479'; c.fillText(heads[i][1], rtl ? 42 : 2006, 52, 680); c.textAlign = 'center'; c.direction = 'ltr';
      const block = (a, w, t, fill, lit, tall = 128) => { c.fillStyle = 'rgba(0,0,0,0.45)'; c.beginPath(); c.roundRect(a + 3, 106, w - 6, tall + 16, 14); c.fill(); c.fillStyle = fill; c.beginPath(); c.roundRect(a + 3, 100, w - 6, tall, 14); c.fill(); c.fillStyle = 'rgba(255,255,255,0.22)'; c.beginPath(); c.roundRect(a + 8, 104, w - 16, 12, 6); c.fill(); if (lit) { c.strokeStyle = '#ffffff'; c.lineWidth = 7; c.beginPath(); c.roundRect(a + 3, 100, w - 6, tall, 14); c.stroke(); } c.fillStyle = '#081222'; let z = 58; c.font = '700 ' + z + 'px system-ui, sans-serif'; const m = c.measureText(t).width; if (m > w - 16) { z = Math.max(20, z * (w - 16) / m); c.font = '700 ' + z + 'px system-ui, sans-serif'; } c.fillText(t, a + w / 2, 100 + tall / 2 + 4, w - 10); };
      if (i === 0) for (let q = 0; q < letters.length; q++) { let [a, w, t] = letters[q]; while (q + 1 < letters.length && /[₂-₉]$/.test(letters[q + 1][2])) { q++; a = Math.min(a, letters[q][0]); w += letters[q][1]; } block(a, w, clean(t), '#c9d8ee'); }   // a letter kept as two or more bytes is one letter here
      if (i === 1) for (const [a, w, t, k, now] of pieces) block(a, w, /[₁-₉]$/.test(t) ? t : clean(t), k >= 0 && (now || ids || t.length > 1) ? col(k) : '#8fa3bf', now);
      if (i === 2) for (const [a, w, k] of T4) { if (ids) block(a, w, String((tok.data.tokens[k] || {}).id ?? ''), col(k)); else { c.strokeStyle = 'rgba(140,170,215,0.4)'; c.lineWidth = 3; c.setLineDash([10, 8]); c.beginPath(); c.roundRect(a + 5, 102, w - 10, 124, 14); c.stroke(); c.setLineDash([]); } }
      if (i === 3) for (const [a, w, k] of T4) { const id = (tok.data.tokens[k] || {}).id, e = [...S.nodes.values()].find((q) => q.k === 'panel' && q.t && q.t.unit === id && q.v && q.v.length), v = e ? e.v : null, m = Math.max(2, Math.floor((w - 12) / 26)); for (let r = 0; r < 5; r++) for (let q = 0; q < m; q++) { const g = v ? v[(r * m + q) % v.length] : null; c.fillStyle = !rows || g == null ? 'rgba(140,170,215,0.16)' : 'rgb(' + spectrum(0.5 + Math.max(-0.5, Math.min(0.5, g * 0.5 / (tokMax(v) || 1)))).map((z) => Math.round(z * 255)).join(',') + ')'; c.beginPath(); c.roundRect(a + 6 + q * (w - 12) / m, 98 + r * 32, (w - 12) / m - 3, 28, 5); c.fill(); } c.fillStyle = col(k); c.fillRect(a + 6, 266, w - 12, 8); }
      gl.bindTexture(gl.TEXTURE_2D, tok.rows[i].tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tok.rows[i].cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1i(quadProg.u.uTex, 0); gl.bindVertexArray(labels.vao); gl.disable(gl.CULL_FACE);
    for (let i = 3; i >= 0; i--) {
      const c = at(i), U = rt.map((v) => v * W), V = [0, H, 0]; gl.depthMask(false); quad(c, U, V, tok.rows[i].tex, 1); gl.depthMask(true); const on = i === 0 ? tok.step > 0 : i === 1 ? ids : rows; if (i > 2 || !on) continue;
      // A band from each piece to its place on the next step.
      const d = at(i + 1); for (const [a, w, k] of T4) { const e = ((a + w / 2) / 1024 - 1) * W, A = [c[0] + rt[0] * e, c[1] + H, c[2] + rt[2] * e], B = [d[0] + rt[0] * e, d[1] - H, d[2] + rt[2] * e], mid = A.map((v, q) => (v + B[q]) / 2), half = B.map((v, q) => (v - A[q]) / 2), g = w / 2048 * W * 0.42; quad(mid, rt.map((v) => v * g), half, tokSolid(col(k)), 0.55); }
    }
    gl.uniform1f(quadProg.u.uAlpha, 1);
  }
  const tokMax = (v) => { let m = 0; for (const x of v) m = Math.max(m, Math.abs(x)); return m; };
  function tokSolid(c) { let t = tok.cables.get(c); if (!t) { t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([...hex(c).map((v) => Math.round(v * 255)), 255])); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); tok.cables.set(c, t); } return t; }
  // Datasets: what is written on the cards, the signs and the two boards, all in one picture, and
  // laid on them from both sides. Written again only when the words change; it follows a card that
  // moves or is held.
  const written = (n) => n.k === 'island' || n.k === 'point' && !!n.b && !!n.l || n.id === 'about' || n.id === 'how' || !!n.b && /^(lg\d+|col\d+|rest)$/.test(n.id);
  const pages = { key: '', at: -1, tex: null, cv: null, list: [], was: new Map(), n: 0, vao: null, b: null, held: false };
  const pageProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec2 aUv; uniform mat4 uProj, uView, uModel; out vec2 vUv; void main() { vUv = aUv; gl_Position = uProj * uView * uModel * vec4(aPos, 1.0); }`,
    `in vec2 vUv; uniform sampler2D uTex; out vec4 o; void main() { o = texture(uTex, vUv); if (o.a < 0.02) discard; }`);
  function pageWords(c, text, x, y, w, h, most, least, weight, ink) {
    // The largest letters with which all of it fits; cut only when even the smallest do not do.
    const rtl = /[\u0590-\u08ff]/.test(text), parts = String(text).split('\n'); let size = most, rows = [];
    for (; ; size -= 1) {
      c.font = weight + ' ' + size + 'px system-ui, sans-serif'; rows = [];
      for (const p of parts) { let row = ''; for (const q of p.split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > w) { rows.push(row); row = q; } else row = row ? row + ' ' + q : q; } rows.push(row); }
      if (size <= least || (rows.length + (parts.length - 1) * 0.3) * size * 1.22 <= h && rows.every((r) => c.measureText(r).width <= w)) break;
    }
    const fit = Math.max(1, Math.floor(h / (size * 1.22))); if (rows.length > fit) { rows.length = fit; rows[fit - 1] += ' …'; }
    c.fillStyle = ink; c.textAlign = rtl ? 'right' : 'left'; c.direction = rtl ? 'rtl' : 'ltr'; c.textBaseline = 'top'; rows.forEach((r, i) => c.fillText(r, rtl ? x + w : x, y + i * size * 1.22, w)); return rows.length * size * 1.22;
  }
  function pagesPaint(list) {
    const W = 2048, L = S.lightTheme, ink = L ? '#0f172a' : '#f2f6fc', soft = L ? '#334155' : '#c9d6e6', paper = L ? '#ffffff' : '#141c29';
    // Shelves: things of one height side by side.
    const size = (n) => (n.id === 'about' || n.id === 'how' ? [1020, 510] : n.k === 'point' ? (n.b[0] > 0.1 ? [252, 143] : [200, 114]) : [Math.min(1000, Math.round(52 * n.b[0] / n.b[1])), 52]);
    const all = list.map((n) => ({ n, z: size(n) })).sort((a, b) => b.z[1] - a.z[1]); let x = 0, y = 0, row = 0;
    for (const e of all) { if (x + e.z[0] > W) { x = 0; y += row + 4; row = 0; } e.x = x; e.y = y; x += e.z[0] + 4; row = Math.max(row, e.z[1]); }
    const H = Math.min(4096, y + row + 2); pages.cv = pages.cv || document.createElement('canvas'); pages.cv.width = W; pages.cv.height = H; const c = pages.cv.getContext('2d');
    for (const e of all) {
      const { n, x, y } = e, [w, h] = e.z; c.save(); c.beginPath(); c.rect(x, y, w, h); c.clip();
      if (n.k === 'panel') {
        c.fillStyle = paper; c.fillRect(x, y, w, h); c.fillStyle = n.id === 'about' ? '#5fd6a8' : '#7db4ff'; c.fillRect(x, y, w, 8);
        pageWords(c, n.l, x + 32, y + 28, w - 64, 60, 48, 26, '700', ink); pageWords(c, n.d || '', x + 32, y + 98, w - 64, h - 116, 42, 17, '500', soft);
      } else if (n.k === 'label') {
        const k = calm(hex(n.c)), pale = k[0] * 0.3 + k[1] * 0.59 + k[2] * 0.11 > 0.5; c.fillStyle = css(k); c.fillRect(x, y, w, h); pageWords(c, n.l, x + 14, y + 10, w - 28, 40, 34, 12, '700', pale ? '#0b1220' : '#ffffff');
      } else {
        c.fillStyle = paper; c.fillRect(x, y, w, h); const bars = (n.x || []).length > 14 && !n.g; let left = 10;
        if (n.g && n.v && n.g[1] % 3 === 0) {
          const ph = n.g[0], pw = n.g[1] / 3, im = document.createElement('canvas'); im.width = pw; im.height = ph; const d = im.getContext('2d'), q = d.createImageData(pw, ph); for (let i = 0; i < pw * ph; i++) { for (let j = 0; j < 3; j++) q.data[i * 4 + j] = n.v[i * 3 + j] * 255; q.data[i * 4 + 3] = 255; } d.putImageData(q, 0, 0);
          const k = Math.min((h - 8) / ph, (w - 8) * 0.62 / pw); c.imageSmoothingQuality = 'high'; c.drawImage(im, x + 4, y + (h - ph * k) / 2, pw * k, ph * k); left = pw * k + 12;
        }
        pageWords(c, n.l || '', x + left, y + 8, w - left - 8, bars ? h * 0.42 : h - 14, Math.round(h * 0.26), 11, '600', ink);
      }
      c.restore();
    }
    pages.tex = pages.tex || gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pages.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pages.cv); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    pages.list = all.map((e) => ({ id: e.n.id, uv: [(e.x + 0.5) / W, (e.y + 0.5) / H, (e.x + e.z[0] - 0.5) / W, (e.y + e.z[1] - 0.5) / H] }));
  }
  function drawRows(proj, view, model) {
    const now = performance.now(), t = Math.min(1, (now - morph.start) / 350), m = t * t * (3 - 2 * t), moving = t < 1 || phys.size > 0;
    if (pages.at !== morph.start || pages.seen !== S.lightTheme) {
      // The cards were laid out anew: from where each one is seen now to its new place.
      const list = [...S.nodes.values()].filter((n) => n.k !== 'island' && written(n) && visible(n)), key = (S.lightTheme ? 'L' : 'D') + list.map((n) => n.id + n.l + (n.k === 'panel' ? n.d : '') + (n.k === 'label' ? n.c + n.b[0].toFixed(3) : n.b[0] > 0.1) + (n.g ? S.title + S.source : '')).join('|');
      const from = pages.to || new Map(); pages.was = from; pages.to = new Map(list.map((n) => [n.id, [...n.p, ...n.b]])); pages.at = morph.start; pages.seen = S.lightTheme; pages.fresh = true;
      if (key !== pages.key) { pages.key = key; pagesPaint(list); }
    }
    if (!pages.list.length) return;
    if (!pages.vao) { pages.vao = gl.createVertexArray(); pages.b = gl.createBuffer(); gl.bindVertexArray(pages.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pages.b); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12); }
    if ((moving || pages.fresh) && pages.frame !== S.frameNo || pages.frame === undefined) {
      const v = [];
      for (const e of pages.list) {
        const b = pages.to.get(e.id), n = S.nodes.get(e.id); if (!b || !n) continue; const a = pages.was.get(e.id) || b, q = b.map((x, i) => a[i] + (x - a[i]) * m), off = phys.size ? offsetOf(e.id) : null, k = S.scale[e.id] || 1, [u0, v0, u1, v1] = e.uv;
        if (off) for (let i = 0; i < 3; i++) q[i] += off[i];
        const board = n.k === 'panel', edge = board ? 1 : n.k === 'label' ? 1 : 0.94, w = q[3] * k * edge, h = q[4] * k * (board || n.k === 'label' ? 1 : 0.9);
        for (const s of [1, -1]) { const z = q[2] + s * (q[5] * k + 0.0012), P = [[-s * w, h, u0, v0], [-s * w, -h, u0, v1], [s * w, -h, u1, v1], [s * w, h, u1, v0]]; for (const i of [0, 1, 2, 0, 2, 3]) v.push(q[0] + P[i][0], q[1] + P[i][1], z, P[i][2], P[i][3]); }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, pages.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW); pages.n = v.length / 5; pages.frame = S.frameNo; pages.fresh = moving;
    }
    gl.useProgram(pageProg.p); for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(pageProg.u[k], false, v); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pages.tex); gl.uniform1i(pageProg.u.uTex, 0); gl.bindVertexArray(pages.vao); gl.drawArrays(gl.TRIANGLES, 0, pages.n); gl.bindVertexArray(null);
  }
  // A row as people read it: its words, then its numbers; not the file's own notation.
  function rowText(d) {
    let o = null; try { o = JSON.parse(String(d)); } catch (_) { return String(d).split('\n')[0]; } if (!o || typeof o !== 'object') return String(o);
    const e = Object.entries(o).filter(([k, v]) => v != null && typeof v !== 'object' && k[0] !== '_'), words = e.filter(([k, v]) => typeof v === 'string' && k !== 'label').map(([, v]) => v), nums = e.filter(([, v]) => typeof v === 'number').map(([k, v]) => k + ' ' + (Number.isInteger(v) ? v : v.toFixed(2)));
    return [...words, ...nums, ...(o.label != null ? [String(o.label)] : [])].join('  ·  ');
  }
  // The row, sign or island you point at, in full: what it says, its group, and why it is marked.
  function drawData(proj, view) {
    if (rich.kind === 'molecule' && S.mode !== '2d' && !inside.on) {
      const b = modelBox(), c = b.c || [0, 0, 0], p = rich.pick && S.nodes.get(rich.pick); const near = p ? touching(p) : [];
      const t = (S.nodes.get('title') || {}).l || S.title; drawTag(proj, view, 'mol', t, p ? p.l + (near.length ? '  ↔  ' + near.join(', ') : '') : ' ', '#ff8fb1', [c[0], b.hi + 0.17 / place.scale, c[2]], 0.062); return;
    }
    if (rich.kind !== 'data' || S.mode === '2d' || inside.on) return;
    const n = S.nodes.get(S.hover) || S.nodes.get(S.selected); if (!n || !n.d || n.k === 'panel' || !(n.k === 'point' || written(n))) return;
    const board = S.nodes.get('about'), b = modelBox(), c = b.c || [0, 0, 0], L = String(n.d).split('\n'), [head, text] = n.k === 'point' ? [L[1] || '', [L[0], ...L.slice(2)].join('  —  ')] : [n.l, L.join('  —  ')];
    drawTag(proj, view, 'data', head, text.length > 190 ? text.slice(0, 189) + '…' : text, n.c, [c[0], (board ? board.p[1] + board.b[1] : b.hi) + 0.14, board ? board.p[2] : c[2]], 0.095);
  }
  function drawInOut(proj, view) {
    if (!hall.on || S.mode === '2d' || S.session && !inside.on || (dive.on || S.session) && S.menuOpen) return;   // outside, in a headset, the card says it
    let inp = '', out = ''; for (const i of hall.ang.keys()) { const n = S.nodes.get('t' + i); if (!n || n.c !== '#96beff' && i > hall.stage) continue; if (n.c === '#96beff') inp += n.l || ''; else out += n.l || ''; }
    const lg = S.nodes.get('P.logits'), next = lg && lg.d ? stripPct(lg.d.split(' · ')[0]) : '', high = (dive.on ? 0.05 : 0.09) * place.scale;
    // On the side of the model you stand on, in front of its rings.
    const h = M.point(M.invert(modelMatrix()), S.lastHeadPose.p), a = Math.atan2(h[2], h[0]), rim = (y) => (inside.on ? [0, y, 0] : [Math.cos(a) * hall.R * 1.2, y, Math.sin(a) * hall.R * 1.2]);
    drawTag(proj, view, 'in', T('Prompt') + ' ↑', S.lastPrompt || asked(inp), '#7db4ff', rim(hall.Y(0) - 0.13), high);
    drawTag(proj, view, 'out', '↑ ' + T('Output'), (out + (next && S.state.busy ? ' ▸' + next : '')).trim(), '#ffd479', rim(hall.top + 0.2), high * 1.2);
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
      if (p && ar.lockModel && !inside.on) { const m = p.transform.matrix; place.pos = [m[12], m[13], m[14]]; place.yaw = Math.atan2(m[8], m[10]); }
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
    inside.on = true; inside.layer = l; S.dirty = true; vcon.pose = null; dive.on = false;
    if (hall.on) {
      // Stand on this floor's walkway side of the core, facing the column being written.
      const sa = hall.stageAng, p = hallP(sa + Math.PI, 0.5, y + 0.055);
      if (S.session) { blinkNow(); place.scale = 30; place.yaw = 0; place.pos = [-p[0] * 30, -y * 30 + 0.02, -p[2] * 30]; rigTo(0, 0, [Math.cos(sa), 0, Math.sin(sa)]); }
      else { flyTo(p, 0.0002); orbit.yaw = Math.atan2(-Math.cos(sa), -Math.sin(sa)); orbit.pitch = -0.05; }
    } else if (S.session) {
      // A layer becomes a hall: 30× scale, its floor at your feet, the token stream in front of you.
      place.scale = 30; place.yaw = 0;
      place.pos = [0, -y * place.scale + 0.05, -0.45 * place.scale + 1.2]; blinkNow(); rigTo(0, 0, [0, 0, -1]);
    } else {
      flyTo([0, y + 0.004, 0.25], 0.0001); orbit.pitch = 0.02; orbit.yaw = 0;
    }
    toast(T('Inside layer') + ' ' + l);
  }
  // Dive: the model fills the space around you and you swim in it. Grab and pull (grip or pinch)
  // to swim, let go to glide; the left stick swims where you look.
  const dive = { on: false, v: [0, 0, 0], hands: new Map() };
  function goDive() {
    if (!S.session) { goInside(inside.layer || 0); return; }
    if (layerY(0) == null) {
      // A molecule, a cloud of data, an algorithm: the same, you among its parts.
      const b = modelBox(), h = S.lastHeadPose, c = b.c || [0, 0, 0], k = 4.5 / Math.max(b.r, (b.hi - b.lo) / 2); if (!h) return;
      inside.on = true; inside.layer = 0; blinkNow(); place.scale = k; const q = turned([c[0] * k, 0, c[2] * k], place.yaw); place.pos = [h.p[0] + h.fw[0] * 2 - q[0], h.p[1] - (b.lo + b.hi) / 2 * k, h.p[2] + h.fw[2] * 2 - q[2]]; dive.reach = 4.5; dive.base = k;
      dive.on = true; dive.v = [0, 0, 0]; dive.hands.clear(); S.play = true; S.dirty = true; toast(T('Grab and pull to swim; let go to glide'), 5000); return;
    }
    goInside(Math.max(0, Math.min(layerCount() - 1, inside.layer || 0)));
    if (hall.on) { const k = 16 / place.scale, h = S.lastHeadPose, y = h ? h.p[1] : 1.6; place.scale = 16; place.pos = [place.pos[0] * k, (place.pos[1] - y) * k + y, place.pos[2] * k]; }
    dive.on = true; dive.v = [0, 0, 0]; dive.hands.clear(); S.play = true; toast(T('Grab and pull to swim; let go to glide'), 5000);
  }
  // Deeper: everything grows round you, so you stand among smaller things.
  // What is in front of the eyes: the nearest part close to the middle of the view, or a point a metre ahead.
  function ahead(h) {
    let best = null, low = 1e9;
    for (const n of S.nodes.values()) {
      if (n.k === 'panel' && n.id.startsWith('P.')) continue;
      const q = turned(n.p.map((v) => v * place.scale), place.yaw), d = [0, 1, 2].map((i) => place.pos[i] + q[i] - h.p[i]), r = len(d); if (r < 0.35 || r > 6) continue;
      const c = (d[0] * h.fw[0] + d[1] * h.fw[1] + d[2] * h.fw[2]) / r; if (c < 0.9) continue;
      const v = r * (1 + 12 * (1 - c)); if (v < low) { low = v; best = d; }
    }
    return best ? best.map((v, i) => h.p[i] + v) : h.p.map((v, i) => v + h.fw[i]);
  }
  function goDeeper() {
    const h = S.lastHeadPose; if (!h) return; if (place.scale > (hall.on ? 200 : 60 * Math.max(1, dive.base || 1))) { toast(T('This is as deep as it goes')); return; }
    blinkNow(); if (!dive.on) { goDive(); return; } const at = ahead(h);
    // Grown about what you look at, not about your eyes: about the eyes everything would grow and
    // move away together, and nothing would look any nearer.
    place.scale *= 2; place.pos = place.pos.map((v, i) => at[i] + (v - at[i]) * 2); dive.reach = (dive.reach || 4.5) * 2; dive.v = [0, 0, 0]; fly.v = [0, 0, 0]; S.dirty = true;
  }
  // Flight: point where you want to go and push the stick (or the trigger); its sideways turns you.
  // Bare hands: pinch, then push the hand forward to go faster, back to go backwards, sideways to turn.
  const fly = { on: false, v: [0, 0, 0], src: null, at: null };
  const flying = () => fly.on && dive.on;
  function goFly() { if (flying()) { popOut(); return; } if (!dive.on) goDive(); if (!dive.on) return; fly.on = true; fly.v = [0, 0, 0]; fly.src = null; toast(T('Point where to go and push the stick, or pinch and push your hand'), 7000); }
  function flyStep(frame, dt) {
    const h = S.lastHeadPose; if (!h) return; let want = [0, 0, 0], turn = 0;
    for (const src of frame.session.inputSources) {
      const gp = src.gamepad, ray = rayOf(src, frame); if (!ray) continue;
      if (gp && !src.hand && src.targetRayMode === 'tracked-pointer') {
        const [x, y] = stickOf(gp), trig = fly.src === src && fly.tap && performance.now() - fly.tap.at > 320 && gp.buttons[0] ? gp.buttons[0].value || 0 : 0, go = Math.abs(y) > 0.15 ? -y : trig; if (Math.abs(go) > Math.hypot(...want) / 8) want = ray.d.map((v) => v * go * 8); if (Math.abs(x) > 0.2 && Math.abs(x) > Math.abs(y) * 0.6) turn = -x * 1.15;
      } else if (fly.src === src) {
        const q = handAt(src, frame); if (!q) continue; const r = turned(sub(q.at, rig.pos), -rig.yaw); if (!fly.at) fly.at = r; const d = turned(sub(r, fly.at), rig.yaw), f = d[0] * h.fw[0] + d[2] * h.fw[2], sd = d[0] * -h.fw[2] + d[2] * h.fw[0];
        want = ray.d.map((v) => v * Math.max(-4, Math.min(8, 1.5 + f * 34))); if (Math.abs(sd) > 0.04) turn = -(sd - Math.sign(sd) * 0.04) * 6;
      }
    }
    const k = Math.min(1, dt * 2.6); fly.v = fly.v.map((v, i) => v + (want[i] - v) * k); if (len(fly.v) > 0.02) rigMove(fly.v.map((v) => v * dt)); if (turn) rigTurn(Math.max(-1.4, Math.min(1.4, turn)) * dt);
    comfort.k = Math.max(comfort.k, comfort.on ? Math.min(0.35, len(fly.v) / 16) : 0);
    // Round the outside as well as through it, but not out of sight of it.
    const m = toModel(), span = hall.on ? 3 * place.scale : 3 * (dive.reach || 4.5); if (m && m.far > span) { leftIt(); return; }
    const y = h.p[1] - place.pos[1], lo = hall.on ? (hall.Y(0) - 0.6) * place.scale : -3 * span, hi = hall.on ? (hall.top + 0.9) * place.scale : 3 * span; if (y < lo) rigMove([0, lo - y, 0]); else if (y > hi) rigMove([0, hi - y, 0]);
    if (hall.on) inside.layer = Math.max(0, Math.min(hall.layers - 1, Math.floor((y / place.scale - hall.y0) / hall.step)));
  }
  function drawSurface(proj, view, m, mat) {
    const u = surfProg.u, e = S.lastHeadPose; gl.useProgram(surfProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, mat); gl.uniform1f(u.uSwell, 0); gl.uniform1f(u.uTone, 1); gl.uniform4fv(u.uFog, [0, 0, 0, 500]); gl.uniform3fv(u.uEye, e ? e.p : [0, 1.6, 0]); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.n);
  }
  // Inside, always in view: which layer you are at, and the word the model would say there.
  const guide = { fw: null, l: -1, text: '', at: 0 };
  function drawGuide(proj, view) {
    const h = S.lastHeadPose, now = performance.now(); if (!h || S.mode === '2d' || S.menuOpen || journey.on || away.still < 0.6 || !S.nodes.size || inLobby()) { guide.fw = null; return; }
    if (focus.stack.length) return;   // the board of the part says it
    if (!inside.on) { drawPlacard(proj, view); return; }
    guide.fw = guide.fw ? norm(guide.fw.map((v, i) => v + (h.fw[i] - v) * 0.05)) : [...h.fw];
    if (now - guide.at > 300) {
      guide.at = now;
      if (hall.on) { const n = S.nodes.get('L' + inside.layer), g = n && /guess “(.*?)” (\d+%)/.exec(n.d || ''); guide.head = T('layer') + ' ' + inside.layer + ' / ' + (hall.layers - 1); guide.text = g ? T('Next word here') + ': “' + g[1].trim() + '”  ' + g[2] : T('One step of the model: every word passes through it'); }
      else { let best = null, low = 1e9; for (const n of shownParts().n) { if (!n.l && !n.d || n.k === 'label') continue; const w = M.point(modelMatrix(), n.p), d = sub(w, h.p), r = len(d); if (r > 5 || r < 0.05) continue; const v = r * (1 + 6 * (1 - dot(d, h.fw) / r)); if (v < low) { low = v; best = n; } } guide.head = placeSay()[0]; guide.text = best ? partTitle(best) + (plainly(best) ? ' · ' + plainly(best) : '') : placeSay()[1]; }
    }
    drawTag(proj, view, 'guide', guide.head, guide.text, '#7de3ff', [h.p[0] + guide.fw[0] * 1.6, h.p[1] + 0.46, h.p[2] + guide.fw[2] * 1.6], 0.062, true);
  }
  // The name of the place you are in, and what it shows, in a sentence.
  const KIND_SAY = () => ({
    network: T('What goes in is on the left. It passes through one layer after the other, and the answer comes out on the right'),
    graph: T('Every dot is one member and every line joins two that belong together. In each layer every member asks its neighbours once more'),
    text: T('Every word stands on the ring. Each floor is one layer: it looks back at the words before and prepares the next one'),
    vision: T('The picture is cut into tiles. Each floor is one layer in which the tiles look at each other'),
    vlm: T('The picture is cut into tiles, and the words look at them to find the answer'),
    audio: T('The sound flows from one side to the other, and each layer hears more of what it means'),
    diffusion: T('It begins with noise and takes a little of it away at every step, until the picture is there'),
  });
  function placeSay() {
    if (rich.kind === 'life') { const n = S.nodes.get('P.life'); if (n) return [n.l, n.d || '']; }
    const st = S.state, v = st.view || S.source, i = (st.views || []).indexOf(v), hint = (st.view_hints || [])[i] || '', live = worldOf(v) === 'Live';
    return [live ? [st.kind, st.model_title || st.model].filter(Boolean).join(' · ') : roomLabel(v), live && (st.about || KIND_SAY()[S.family]) || hint];
  }
  const placard = { cv: null, tex: null, key: '', h: 1, at: null };
  function drawPlacard(proj, view) {
    if (journey.on || rich.kind === 'data' && S.nodes.has('about')) return;   // the data tells it itself
    const [head, text] = placeSay(), h = S.lastHeadPose; if (!head) return; const key = head + '|' + text;
    if (!placard.cv) { placard.cv = document.createElement('canvas'); placard.cv.width = 1024; placard.cv.height = 256; placard.tex = gl.createTexture(); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, placard.tex);
    if (key !== placard.key) {
      placard.key = key; const c = placard.cv.getContext('2d'), rtl = document.documentElement.dir === 'rtl'; c.clearRect(0, 0, 1024, 256); c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.font = '500 31px system-ui, sans-serif'; const L = ['']; for (const w of String(text).split(/\s+/)) { const k = L.length - 1; if (L[k] && c.measureText(L[k] + ' ' + w).width > 930) L.push(w); else L[k] = L[k] ? L[k] + ' ' + w : w; } if (L.length > 3) { L.length = 3; L[2] += ' …'; }
      const rows = text ? L.length : 0, H = 84 + rows * 40; placard.h = H; c.fillStyle = 'rgba(10,18,34,0.86)'; c.beginPath(); c.roundRect(3, 256 - H + 3, 1018, H - 6, 26); c.fill(); c.strokeStyle = 'rgba(125,227,255,0.55)'; c.lineWidth = 3; c.stroke();
      c.fillStyle = '#7de3ff'; c.font = '800 42px system-ui, sans-serif'; c.fillText(head, 512, 256 - H + 44, 960); c.fillStyle = '#e8f1ff'; c.font = '500 31px system-ui, sans-serif'; for (let i = 0; i < rows; i++) c.fillText(L[i], 512, 256 - H + 92 + i * 40, 970);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, placard.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    // Over the model, no higher than one can read without bending the neck; always the same size to the eye.
    const b = modelBox(), q = M.point(modelMatrix(), [b.c ? b.c[0] : 0, b.hi, b.c ? b.c[2] : 0]), d = [q[0] - h.p[0], 0, q[2] - h.p[2]], far = len(d), side = netOn() || hall.on, dir = turned(far > 0.3 ? d.map((v) => v / far) : h.fw, side ? 0.36 : 0), r = Math.max(1.3, Math.min(far, 3.2)), W = (side ? 0.21 : 0.27) * r, V = W * 0.25, over = rich.kind === 'algorithm' || netOn() || S.state.view === 'Bioinformatics' ? 0.13 * r : tok.on ? 9 : 0.03 * r;
    const y = (netOn() || hall.on ? h.p[1] + 0.4 * r : Math.max(h.p[1] + 0.12 * r, Math.min(h.p[1] + (tok.on ? 0.53 : 0.46) * r, h.p[1] + (q[1] - h.p[1]) * r / Math.max(r, far) + over))) + V, at = [h.p[0] + dir[0] * r, y, h.p[2] + dir[2] * r]; placard.at = placard.at && len(sub(at, placard.at)) < 1.5 ? placard.at.map((v, i) => v + (at[i] - v) * 0.12) : at; const c = placard.at, f = norm([h.p[0] - c[0], 0, h.p[2] - c[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, [f[2] * W, 0, -f[0] * W]); gl.uniform3fv(quadProg.u.uV, [0, V, 0]); gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  function diveStep(frame, dt) {
    if (!dive.on) { fly.on = false; return; } if (dt <= 0) return;
    if (fly.on) { flyStep(frame, dt); return; }
    const pull = [0, 0, 0]; let n = 0;
    for (const src of [...dive.hands.keys()]) if (!grabs.has(src)) dive.hands.delete(src);
    for (const src of grabs.keys()) {
      const h = handAt(src, frame); if (!h) continue;
      // The hand in the room, not in the world: swimming must not count as moving the hand.
      const r = turned(sub(h.at, rig.pos), -rig.yaw), was = dive.hands.get(src); dive.hands.set(src, r);
      if (was) { const d = turned(sub(r, was), rig.yaw); n++; for (let i = 0; i < 3; i++) pull[i] -= d[i] / dt * 3.2; }
    }
    const mix = n ? Math.min(1, dt * 14) : 0, drag = Math.exp(-dt * (n ? 0.4 : 0.9));
    dive.v = dive.v.map((v, i) => (v + (pull[i] / Math.max(1, n) - v) * mix) * drag);
    const sp = len(dive.v); if (sp > 7) dive.v = dive.v.map((v) => v * 7 / sp);
    if (sp > 0.01) rigMove(dive.v.map((v) => v * dt));
    // Do not lose the model: swim no further than a little outside it.
    const h = S.lastHeadPose; if (h && !hall.on) { const m = toModel(); if (m && m.far > 1.45 * dive.reach && !grabs.size) { leftIt(); return; } }
    if (h && hall.on) {
      const d = [h.p[0] - place.pos[0], 0, h.p[2] - place.pos[2]], far = len(d), max = 1.9 * place.scale, y = (h.p[1] - place.pos[1]) / place.scale, lo = hall.Y(0) - 0.35, hi = hall.top + 0.5;
      if (far > 1.3 * place.scale && !grabs.size) { leftIt(); return; }
      const fix = [far > max ? d[0] * (max / far - 1) : 0, y < lo ? (lo - y) * place.scale : y > hi ? (hi - y) * place.scale : 0, far > max ? d[2] * (max / far - 1) : 0]; if (len(fix) > 1e-4) rigMove(fix);
      inside.layer = Math.max(0, Math.min(hall.layers - 1, Math.floor((y - hall.y0) / hall.step)));
      if (inside.layer !== dive.layer) { dive.layer = inside.layer; for (const src of grabs.keys()) haptic(src, 0.15); }
    }
  }
  // Step through the words; Play goes on by itself, and from the start again at the end.
  // Other scenes that run in steps (an algorithm, an alignment) are stepped by their own action.
  // On the way to another room nothing is stepped: a late step here would bring this one back.
  const leaving = () => !!S.going && S.state.view !== S.going.view && performance.now() < S.going.until;
  const stepper = () => (!leaving() && !hall.on && S.timeline && S.timeline.count > 1 ? viewAction('step') || viewAction('replay') : null);
  function stepScene(d, to) {
    const a = stepper(), one = /replay$/.test(a.name) ? 1 : 0, at = (S.timeline.position | 0) - 1, next = to != null ? to : Math.max(0, Math.min(S.timeline.count - 1, at + d));
    if (next !== at) ask(a.name, one ? { step: next + 1 } : { to: next }, (r, err) => { if (err) { S.play = false; toast(err); } }); S.playAt = performance.now();
  }
  function stepToken(d) {
    if (stepper()) { stepScene(d); return; }
    if (!hall.on && S.timeline) { send({ t: 'select', id: 'tl' + Date.now(), token: Math.max(0, Math.min(S.timeline.count - 1, (S.timeline.position | 0) - 1 + d)) }); return; }
    const k = [...hall.ang.keys()], i = k.indexOf(hall.stage); if (i < 0) { toast(T('Run a prompt first')); return; }
    const j = Math.max(0, Math.min(k.length - 1, i + d)); if (j !== i) send({ t: 'select', id: 'step' + Date.now(), token: k[j] }); S.playAt = performance.now();
  }
  function togglePlay() {
    S.play = !S.play; S.playAt = 0; if (!S.play) return;
    if (netOn() && net.front >= net.n + 1.3) net.front = -1;
    else if (stepper()) { if (S.timeline.position >= S.timeline.count) stepScene(1, 0); }
    else if (hall.on && !S.state.busy) { const k = [...hall.ang.keys()]; if (k.length && k.indexOf(hall.stage) >= k.length - 1) { const g = k.findIndex((t) => { const n = S.nodes.get('t' + t); return n && n.c !== '#96beff'; }); send({ t: 'select', id: 'step' + Date.now(), token: k[Math.max(0, g < 0 ? 0 : g - 1)] }); } }
  }
  function playStep(now) {
    // Short ones slowly enough to read, long ones in about twenty seconds; faster or slower from the desk.
    if (S.play && stepper()) { const end = S.timeline.position >= S.timeline.count, per = (rich.kind === 'life' ? 4200 : Math.max(90, Math.min(420, 20000 / S.timeline.count))) / S.speed, d = Math.max(1, Math.round(70 / per)); if (end) { S.play = false; return; } if (now - (S.playAt || 0) > Math.max(70, per)) stepScene(d); return; }
    if (!S.play || !hall.on || !hall.ang.size) return;
    const k = [...hall.ang.keys()], i = k.indexOf(hall.stage), busy = S.state && S.state.busy, last = i >= k.length - 1;
    if (now - (S.playAt || 0) < (busy ? 400 : last ? 3000 : 900 / S.speed)) return;
    S.playAt = now;
    if (journey.on) return;
    // At the last word it stops there, with the whole answer in view; Play goes through it again.
    if (!last) stepToken(1); else if (!busy) S.play = false;
  }
  // The first thing in a headset is the model at work: Live opens by itself and runs.
  function liveFirst(n = 0, asked = false, trip = S.trip) {
    if (trip !== S.trip) return;   // you went somewhere else meanwhile
    if (!S.session || n > 40 || !asked && store.get('modeldive.autolive') === '0') return;
    if (lobby.on) return; const v = modelView();
    if (S.state.view !== v) { if (n % 8 === 0 && (S.state.views || []).includes(v) && S.connected) openRoom(v, true); setTimeout(() => liveFirst(n + 1, asked, trip), 400); return; }
    const run = (S.state.actions || []).find((a) => a.name === 'view.live.run' || a.name === 'view.live_network.run'); if (!run) { setTimeout(() => liveFirst(n + 1, asked, trip), 400); return; }
    // Not a language model: it runs on its own example (as soon as it has loaded).
    if (v === 'Live network' || (S.state.kind && S.source === v && !/^(text|recurrent)?$/.test(S.family || '') && !hall.on)) { ask(run.name, {}, (r) => { if (r && /still loading|loading the/i.test(String(r.message || ''))) setTimeout(() => liveFirst(n + 1, asked, trip), 700); }); return; }
    S.play = true;
    const done = [...S.nodes.values()].some((x) => x.k === 'token' && x.c !== '#96beff');
    if (S.nodes.has('cellgemma_core')) { if (!S.state.busy && !S.nodes.has('gene_0')) ask('view.live.cell', {}); return; }
    if (!S.state.busy && !done) { toast(T('Starting the live run…')); call(run.name, S.lastPrompt ? { prompt: S.lastPrompt } : {}); }
  }
  function elevator(d) { const l = Math.max(0, Math.min(layerCount() - 1, inside.layer + d)); goInside(l); }
  // Where you were when you left: stepping out, going home or taking the headset off is no loss.
  let spot = null; try { spot = JSON.parse(store.get('modeldive.spot') || 'null'); if (!spot || ![...spot.head, ...spot.fw, ...spot.place.pos, spot.place.yaw, spot.place.scale, spot.up].every(Number.isFinite)) spot = null; } catch (_) { spot = null; }
  function keepSpot() {
    const h = S.lastHeadPose; if (!S.session || !h || lobby.on || !S.nodes.size || !S.state.view) return;
    spot = { view: S.state.view, model: S.state.model, inside: inside.on, layer: inside.layer, dive: dive.on, reach: dive.reach, base: dive.base, place: { pos: [...place.pos], yaw: place.yaw, scale: place.scale }, head: [...h.p], fw: [...h.fw], up: rig.pos[1] };
    store.set('modeldive.spot', JSON.stringify(spot));
  }
  const canBack = () => !!spot && spot.model === S.state.model && (S.state.views || []).includes(spot.view) && (inLobby() || !inside.on && spot.inside);
  function backToSpot() {
    const q = spot; if (!q) return; const trip = S.trip = (S.trip || 0) + 1; lobby.on = false; S.menuOpen = false; S.play = true; blinkNow(); let there = 0;
    const go = (n) => {
      if (trip !== S.trip || !S.session || n > 50) return;
      if (S.state.view !== q.view) { if (n % 8 === 0) openRoom(q.view, true); setTimeout(() => go(n + 1), 250); return; }
      if (n && ++there < 4) { setTimeout(() => go(n + 1), 200); return; }   // its scene is placed first
      blinkNow(); place.pos = [...q.place.pos]; place.yaw = q.place.yaw; place.scale = q.place.scale; ar.lockModel = false; S.needPlace = false; S.placeUntil = 0; S.centre = 0;
      inside.on = q.inside; inside.layer = q.layer; dive.on = q.dive; dive.v = [0, 0, 0]; dive.reach = q.reach; dive.base = q.base; fly.on = false; rigTo(q.head[0], q.head[2], q.fw); rigMove([0, q.up - rig.pos[1], 0]); vcon.pose = null; dock.c = null; dock.key = ''; S.dirty = true;
    };
    go(0);
  }
  function popOut(lost) { if (S.session && inside.on && lost !== 'lost') keepSpot(); inside.on = false; dive.on = false; inside.ride = null; S.dirty = true; vcon.pose = null; if (S.session) { blinkNow(); if (S.lastHeadPose) rigMove([0, -rig.pos[1], 0]); enterPlace(); } else if (hall.on) { fit(); const d = orbit.dist; flyTo([0, hall.top * 0.5, 0], d); orbit.dist = 0.3; orbit.pitch = 0.2; } else { fit(); flyTo([0, 0.6, 0], orbit.dist); orbit.pitch = 0.35; } }
  // Ride the token: follow the stage token's stream from the embedding to the last layer.
  function rideToken() {
    const st = [...S.nodes.values()].filter((n) => n.k === 'stream'); if (!st.length) { toast(T('Run a prompt first')); return; }
    const tok = Math.max(...st.map((n) => n.t.token));
    const path = st.filter((n) => n.t.token === tok).sort((a, b) => a.p[1] - b.p[1]).map((n) => n.p);
    inside.on = true; inside.ride = { path, t: 0 };
  }
  // Pressing the path walks there: so hands and gaze, which have no stick, can walk too.
  function walkTo(at) { const h = S.lastHeadPose; if (!h || ar.lockMe) return; inside.ride = { walk: at, v: 0, far: Math.hypot(at[0] - h.p[0], at[2] - h.p[2]) }; }
  function rideStep(dt) {
    const r = inside.ride; if (!r) return;
    if (r.walk) {   // to the place you pressed on the path, at a walking pace, gently at both ends
      const h = S.lastHeadPose, d = h && [r.walk[0] - h.p[0], 0, r.walk[2] - h.p[2]], far = d ? len(d) : 0;
      if (!S.session || far < 0.03) { inside.ride = null; return; }
      r.v = Math.min(r.v + dt * 5, 1.8 + r.far * 0.25, 0.15 + far * 3); const k = Math.min(1, r.v * dt / far);
      rigMove([d[0] * k, 0, d[2] * k]); if (comfort.on) comfort.k = Math.min(0.4, comfort.k + dt * 4); S.dirty = true; return;
    }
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
  // Every edit is kept, so one can be taken back: the app is told to clear, then the rest again,
  // each after the answer to the one before.
  S.edits = [];
  const editKey = (a) => [a.part, a.layer, a.head, a.unit].join(':');
  let editing = Promise.resolve();
  const netView = () => S.state.view === 'Live network';
  function sendEdits(list) {
    const a = (S.state.actions || []).find((x) => /\.intervene$/.test(x.name)); if (!a) { toast(T('This view cannot intervene')); return false; }
    S.edited = performance.now(); if (!vcon.on && S.session) { vcon.on = true; vcon.pose = null; }
    for (const args of list) editing = editing.then(() => new Promise((done) => {
      S.pendingCalls++; const t = setTimeout(done, 20000);
      ask(a.name, args, (r, err) => { clearTimeout(t); S.pendingCalls = Math.max(0, S.pendingCalls - 1); if (err) toast(T('The app said no') + ': ' + err); done(); });
    }));
    S.dirty = true; S.menuDirty = true; return true;
  }
  function intervene(args) {
    const key = editKey(args), had = S.edits.some((e) => editKey(e) === key);
    const next = args.clear ? [] : [...S.edits.filter((e) => editKey(e) !== key), args];
    if (sendEdits(had ? [{ clear: true }, ...next] : [args])) { S.edits = next; if (!args.clear && S.session) S.tell = { at: performance.now(), busy: false }; S.menuDirty = true; }
  }
  function putBack(test) {
    const rest = S.edits.filter((e) => !test(e)); if (rest.length === S.edits.length) return;
    if (sendEdits([{ clear: true }, ...rest])) { S.edits = rest; for (const [k, g] of phys) if (g.torn && !rest.some((e) => isPart(e, g.node))) { g.torn = false; g.v = [0, 0, 0]; } toast(T('Put back: restored')); }
  }
  // Does an edit belong to this part?
  function isPart(e, n) { const t = n.t || {}; return e.layer === t.layer && (n.k === 'head' ? e.head === t.head && /^head/.test(e.part) : n.k === 'neuron' ? e.part === 'neuron' && e.unit === t.unit : /^F/.test(n.id) ? e.part === 'mlp' : e.head == null && e.unit == null); }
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
  const lits = new Map();      // inputSource → the part its beam lights up, and when

  // The session the browser holds, from the moment it is given: a start that failed half way, or a
  // second press, must not leave one open that nothing can close (every later start is refused).
  let held = null, entering = false;
  async function leaveXR() { const old = held; held = null; if (old) await Promise.race([old.end().catch(() => {}), new Promise((r) => setTimeout(r, 1500))]); }
  async function askXR(mode, opts) {
    await leaveXR();
    // One that is still closing: a moment later it is gone.
    for (let i = 0; ; i++) try { return await navigator.xr.requestSession(mode, opts); } catch (e) { if (i > 3 || e.name !== 'InvalidStateError') throw e; await new Promise((r) => setTimeout(r, 400)); }
  }
  async function enterXR(mode) {
    if (!navigator.xr || entering) return;
    entering = true;
    try {
      const opts = { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking', 'anchors'] };
      if (mode === 'immersive-ar') {
        // Keep Quest 3S passthrough AR rock-solid: avoid gpu-optimized TEXTURE_2D_ARRAY depth-sensing
        // occlusion bugs that blank out the scene on Quest Browser.
        opts.optionalFeatures.push('hit-test', 'plane-detection', 'light-estimation');
        ar.dim = 0;
      }
      const session = await askXR(mode, opts); held = session; session.addEventListener('end', () => { if (held === session) held = null; });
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
      S.baseSpace = await session.requestReferenceSpace('local-floor').catch(() => session.requestReferenceSpace('local').then((s) => s.getOffsetReferenceSpace(new XRRigidTransform({ x: 0, y: -1.6, z: 0 }))));   // no floor known: it is a standing eye's height below
      S.refSpace = S.baseSpace;
      S.session = session; S.mode = mode;
      inside.on = false; dive.on = false; inside.ride = null; S.spin = false; lobby.on = store.get('modeldive.lobby') !== '0'; if (!lobby.on) { setTimeout(liveFirst, 700); setTimeout(() => { if (!lobby.on) walkIn(); }, 700); }
      vcon.pose = null; menuPose = null; rig.pos = [0, 0, 0]; rig.yaw = 0; S.lastHeadPose = null; S.centre = 30; blinkNow();
      // 72 Hz is what a headset page can hold; the lens edges get fewer pixels.
      try { const r = [...(session.supportedFrameRates || [])]; if (r.includes(72) && session.updateTargetFrameRate) session.updateTargetFrameRate(72).catch(() => {}); } catch (_) {}
      try { if ('fixedFoveation' in session.renderState.baseLayer) session.renderState.baseLayer.fixedFoveation = 0.6; } catch (_) {}
      if (S.baseSpace.addEventListener) S.baseSpace.addEventListener('reset', () => { S.centre = 30; if (!ar.lockModel && !inside.on) S.needPlace = true; });
      enterPlace();
      S.dirty = true; S.labelsDirty = true;
      const handle = store.get('modeldive.anchor');
      if (ar.lockModel) anchorBack(handle, session);
      ar.placing = false;
      session.addEventListener('end', () => { keepSpot(); if (S.stale) setTimeout(() => location.reload(), 50); savePlacement(); endSurfaces(); ar.placing = false; ar.reticle = null; ar.pointer = null; ar.lastHit = null; S.menuOpen = false; S.menuHover = -1; S.menuCursor = null; S.session = null; S.mode = '2d'; letGo(); S.dirty = true; gl.bindFramebuffer(gl.FRAMEBUFFER, null); requestAnimationFrame(frame2d); });
      session.addEventListener('selectstart', (e) => onSelectStart(e));
      session.addEventListener('selectend', (e) => onSelectEnd(e));
      session.addEventListener('squeezestart', (e) => {
        // The grip holds the model; inside, on a part near you, that part.
        const ray = rayOf(e.inputSource, e.frame), held = ray && pickMenu(ray.o, ray.d); if (held && dragMenu(e.inputSource, held)) return;
        const hit = inside.on && !dive.on && ray && pick(ray.o, ray.d);
        if (hit && hit.node && hit.t * place.scale < 2.5 && !grabs.size) { const g = grabPart(hit.node, e.inputSource); g.reach = hit.t * place.scale; g.d0 = wbGrabStart(e.inputSource, e.frame); partGrabs.set(e.inputSource, g); } else startGrab(e.inputSource, e.frame);
      });
      session.addEventListener('squeezeend', (e) => { if (dropMenu(e.inputSource)) return; const g = partGrabs.get(e.inputSource); if (g) { if (!wbGrabEnd(g, e.inputSource, e.frame)) releasePart(g); partGrabs.delete(e.inputSource); } if (grabs.delete(e.inputSource)) savePlacement(); });
      session.requestAnimationFrame(frameXR);
    } catch (err) {
      await leaveXR(); S.session = null; S.mode = '2d';
      toast(T('Could not start') + ': ' + err.message);
    } finally { entering = false; }
  }
  // Nothing stays in a hand, in the air or half spoken when a visit ends: what a hand held
  // belongs to that visit, and asking about it in the next one is an error on every frame.
  function letGo() {
    for (const m of [grabs, selecting, partGrabs, dive.hands]) if (m && m.clear) m.clear();
    menuDrag = null; learn.held = null; jump.src = jump.to = null; fly.src = null; fly.at = null; fly.tap = null; radial.on = false; radial.src = null;
    S.hold = null; S.two = null; S.grabKey = ''; ar.anchor = null; ar.probe = null; S.primary = null; hush();
  }

  // ------------------------------------------------------------------------------------------
  // Molecules, algorithms and data as solid, lit forms, made from the same nodes the app sends.
  const rich = { kind: '', base: '', max: 1, tiles: new Map() };
  // The one palette of the headset, from cool to warm at an even strength; everything that runs from
  // low to high or from first to last is coloured along it.
  const TIDE = [[0.20, 0.20, 0.96], [0.60, 0.12, 0.90], [0.98, 0.14, 0.48], [1.0, 0.36, 0.06], [1.0, 0.68, 0.08]];
  const spectrum = (t) => { const x = Math.max(0, Math.min(0.9999, t)) * 4, i = Math.floor(x); return mix3(TIDE[i], TIDE[i + 1], x - i); };
  // A colour sent by the computer, brought to the same strength as the rest: its hue stays, so its meaning does.
  const calm = (c) => { const hi = Math.max(...c), lo = Math.min(...c), l = (hi + lo) / 2, d = hi - lo; if (d < 0.12) return c; const s = d / (1 - Math.abs(2 * l - 1) + 1e-6), l2 = Math.max(0.48, Math.min(0.62, l)), s2 = Math.max(0.75, Math.min(0.95, s)), d2 = s2 * (1 - Math.abs(2 * l2 - 1)); return c.map((v) => l2 + ((v - l) / d) * d2); };
  const aurora = spectrum;
  function richKind(nodes, family) { return nodes.has('ca0') ? 'molecule' : nodes.has('cellgemma_core') ? 'cell' : /^algorithm/.test(family) ? 'algorithm' : family === 'dataset' && nodes.has('about') ? 'data' : family === 'network' ? 'network' : /^life/.test(family) ? 'life' : family === 'graph' && nodes.has('n0') && nodes.size < 1500 ? 'graph' : ''; }
  // What the solid forms stand for is not drawn a second time as dots.
  function richHides(n) {
    if (rich.kind === 'cell') return n.id === 'cellgemma_core'; if (rich.kind === 'data') return n.k === 'island'; if (rich.kind === 'life') return /^(backbone|base|trna|enzyme|ribosome|label)$/.test(n.k);
    if (rich.kind === 'network') return n.k !== 'label'; if (rich.kind === 'graph') return /^n\d/.test(n.id);
    if (rich.kind === 'molecule') return n.k === 'ribbon' || n.k === 'attention' || n.k === 'mutation' || (n.k === 'residue' && S.nodes.size > 0 && n.id !== rich.pick) || (n.k === 'point' && /^(scan|dp)\d/.test(n.id));
    return false;
  }
  // Yellow already means a large value here, so a bar being looked at is cyan instead.
  const atWork = (n) => { const c = hex(n.c); return c[0] > 0.7 && c[1] > 0.5 && c[2] < 0.55 ? [0.08, 0.88, 1.0] : calm(c); };
  function richColour(n) { return n.c !== rich.base ? atWork(n) : aurora(n.b ? n.b[1] / rich.max : 0.35); }
  // Triangles with a normal and a colour (its fourth number glows), as the terrain is drawn.
  function solid() {
    let d = new Float32Array(30000), n = 0;
    const v = (p, q, c, g) => { if (n + 10 > d.length) { const e = new Float32Array(d.length * 2); e.set(d); d = e; } d[n++] = p[0]; d[n++] = p[1]; d[n++] = p[2]; d[n++] = q[0]; d[n++] = q[1]; d[n++] = q[2]; d[n++] = c[0]; d[n++] = c[1]; d[n++] = c[2]; d[n++] = g || 0; };
    const o = {
      point: v,
      // Rings of points joined one after the other: [[place, normal]…, colour, glow].
      sweep(rings) { for (let i = 0; i + 1 < rings.length; i++) { const A = rings[i], B = rings[i + 1], m = A.p.length; for (let k = 0; k < m; k++) { const l = (k + 1) % m; v(A.p[k], A.n[k], A.c, A.g); v(B.p[k], B.n[k], B.c, B.g); v(B.p[l], B.n[l], B.c, B.g); v(A.p[k], A.n[k], A.c, A.g); v(B.p[l], B.n[l], B.c, B.g); v(A.p[l], A.n[l], A.c, A.g); } } },
      rod(a, b, r, c, g, sides = 7, c2) { const t = norm(sub(b, a)), u = norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), w = cross(t, u), ring = (p, col) => { const q = { p: [], n: [], c: col, g }; for (let k = 0; k < sides; k++) { const x = k / sides * TAU, m = [0, 1, 2].map((i) => u[i] * Math.cos(x) + w[i] * Math.sin(x)); q.n.push(m); q.p.push(p.map((z, i) => z + m[i] * r)); } return q; }; if (!c2) { o.sweep([ring(a, c), ring(b, c)]); return; } const h = a.map((x, i) => (x + b[i]) / 2); o.sweep([ring(a, c), ring(h, c)]); o.sweep([ring(h, c2), ring(b, c2)]); },
      box(c, b, col, g) { for (const [x, u, w] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const s of [-1, 1]) { const q = [0, 0, 0]; q[x] = s; const at = (i, j) => { const p = [...c]; p[x] += s * b[x]; p[u] += i * b[u]; p[w] += j * b[w]; return p; }; for (const [i, j] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) v(at(i, j), q, col, g); } },
      // A smooth surface through a grid of heights: pos(r, c), colour(r, c), `k` steps between neighbours.
      sheet(R, C, pos, col, k) { const H = (R - 1) * k + 1, W = (C - 1) * k + 1, at = (f, r, c) => { const i = Math.min(R - 2, Math.floor(r / k)), j = Math.min(C - 2, Math.floor(c / k)), y = r / k - i, x = c / k - j, s = (t) => t * t * (3 - 2 * t), a = mix3(f(i, j), f(i, j + 1), x), b = mix3(f(i + 1, j), f(i + 1, j + 1), x), z = mix3(a, b, y), e = mix3(mix3(f(i, j), f(i, j + 1), s(x)), mix3(f(i + 1, j), f(i + 1, j + 1), s(x)), s(y)); return [z, e]; }, P = [], K = [], N = [];
        for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { const [z, e] = at(pos, r, c); P.push([z[0], e[1], z[2]]); K.push(at(col, r, c)[0]); }
        for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { const a = P[r * W + Math.max(0, c - 1)], b = P[r * W + Math.min(W - 1, c + 1)], e = P[Math.max(0, r - 1) * W + c], f = P[Math.min(H - 1, r + 1) * W + c]; let q = norm(cross(sub(f, e), sub(b, a))); if (q[1] < 0) q = q.map((x) => -x); N.push(q); }
        for (let r = 0; r + 1 < H; r++) for (let c = 0; c + 1 < W; c++) for (const i of [r * W + c, (r + 1) * W + c, (r + 1) * W + c + 1, r * W + c, (r + 1) * W + c + 1, r * W + c + 1]) v(P[i], N[i], K[i], 0.06); },
      done: () => d.slice(0, n),
    };
    return o;
  }
  // The cartoon biologists read: helices as broad coils, strands as arrows, loops as cords.
  const whole = (work) => { let r; do r = work.next(); while (!r.done); return r.value; };
  function* cartoon(nodes, pick) {
    const ca = []; for (let i = 0; nodes.has('ca' + i); i++) ca.push(nodes.get('ca' + i)); const n = ca.length; if (n < 4) return null;
    const P = ca.map((x) => x.p), gaps = P.slice(1).map((p, i) => len(sub(p, P[i]))).sort((a, b) => a - b), step = gaps[gaps.length >> 1] || 0.1, A = step / 3.8, B = solid(), ss = new Array(n).fill('C');
    for (let i = 0; i + 3 < n; i++) { const r = len(sub(P[i + 3], P[i])) / A; if (r < 6.2) for (let k = 0; k < 4; k++) ss[i + k] = 'H'; }
    for (let i = 0; i + 3 < n; i++) { const r = len(sub(P[i + 3], P[i])) / A; if (r > 9.2) for (let k = 0; k < 4; k++) if (ss[i + k] !== 'H') ss[i + k] = 'E'; }
    const at = (i) => P[Math.max(0, Math.min(n - 1, i))], side = [];
    for (let i = 0; i < n; i++) { let b = cross(sub(at(i), at(i - 1)), sub(at(i + 1), at(i))); if (len(b) < 1e-9) b = side[i - 1] || [0, 1, 0]; b = norm(b); if (i && dot(b, side[i - 1]) < 0 && ss[i] !== 'H') b = b.map((x) => -x); side.push(b); }
    const K = n > 400 ? 4 : n > 150 ? 6 : 10, M = n > 400 ? 8 : 14, att = (i) => { const x = nodes.get('att' + i); return x ? Math.max(0, Math.min(1, (x.s - 0.02) / 0.05)) : 0; };
    const wide = (i) => (ss[i] === 'H' ? [1.45, 0.24] : ss[i] === 'E' ? [1.15, 0.26] : [0.32, 0.32]);
    let rings = []; const flush = () => { if (rings.length > 1) B.sweep(rings); rings = []; };
    for (let i = 0; i + 1 < n; i++) {
      if (i % 6 === 5) { const last = rings[rings.length - 1]; flush(); if (last) rings.push(last); yield; }
      if (len(sub(P[i + 1], P[i])) > 2.2 * step) { flush(); continue; }
      const p0 = at(i - 1), p1 = P[i], p2 = P[i + 1], p3 = at(i + 2), head = ss[i] === 'E' && ss[i + 1] !== 'E' || (ss[i] === 'E' && i + 2 === n);
      for (let k = 0; k <= (i + 2 === n ? K : K - 1); k++) {
        const t = k / K, t2 = t * t, t3 = t2 * t, c = [0, 1, 2].map((x) => 0.5 * (2 * p1[x] + (p2[x] - p0[x]) * t + (2 * p0[x] - 5 * p1[x] + 4 * p2[x] - p3[x]) * t2 + (3 * p1[x] - p0[x] - 3 * p2[x] + p3[x]) * t3)), d = norm([0, 1, 2].map((x) => (p2[x] - p0[x]) + 2 * (2 * p0[x] - 5 * p1[x] + 4 * p2[x] - p3[x]) * t + 3 * (3 * p1[x] - p0[x] - 3 * p2[x] + p3[x]) * t2));
        let u = [0, 1, 2].map((x) => side[i][x] + (side[i + 1][x] - side[i][x]) * t); const q = dot(u, d); u = norm(u.map((x, j) => x - d[j] * q)); const w = cross(d, u), a = wide(i), b = wide(i + 1), e = t * t * (3 - 2 * t);
        let hw = a[0] + (b[0] - a[0]) * e, ht = a[1] + (b[1] - a[1]) * e; if (head) { hw = 2.1 * (1 - t) + 0.32 * t; ht = 0.26; }
        const ring = { p: [], n: [], c: spectrum((i + t) / (n - 1)).map((x) => x * 0.55), g: 0.08 + 0.4 * (att(i) + (att(i + 1) - att(i)) * t) }; if (pick != null && Math.abs(i + t - pick) < 0.6) { ring.c = [1, 0.86, 0.35]; ring.g = 1; }
        for (let m = 0; m < M; m++) { const x = m / M * TAU, cx = Math.cos(x), sx = Math.sin(x), px = Math.sign(cx) * Math.pow(Math.abs(cx), 0.7), py = Math.sign(sx) * Math.pow(Math.abs(sx), 0.7); ring.p.push(c.map((z, j) => z + (u[j] * px * hw + w[j] * py * ht) * A)); ring.n.push(norm(u.map((z, j) => z * cx / hw + w[j] * sx / ht))); }
        rings.push(ring);
      }
    }
    flush(); return { data: B.done(), A };
  }
  function bondRods(nodes, edges, A) {
    const B = solid(); let any = false;
    for (const e of edges.values()) if (e.id.startsWith('bd')) { const a = nodes.get(e.a), b = nodes.get(e.b); if (a && b) { any = true; B.rod(a.p, b.p, 0.13 * A, calm(hex(a.c)), 0.04, 6, calm(hex(b.c))); } }
    return any ? B.done() : null;
  }
  // Numbers sent as a grid of dots (a mutation scan, an alignment table) stand as one surface.
  function gridSheet(nodes, re, k) {
    const g = new Map(); let R = 0, C = 0; for (const n of nodes.values()) { const m = re.exec(n.id); if (m) { g.set(m[1] + '_' + m[2], n); R = Math.max(R, +m[1] + 1); C = Math.max(C, +m[2] + 1); } }
    if (R < 2 || C < 2 || g.size < R * C) return null; const B = solid(), at = (r, c) => g.get(r + '_' + c);
    // Laid under the molecule, as the ground it stands on.
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], cl = [1e9, 1e9, 1e9], ch = [-1e9, -1e9, -1e9]; for (const n of g.values()) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], n.p[i]); hi[i] = Math.max(hi[i], n.p[i]); } for (const n of nodes.values()) if (n.k === 'residue') for (let i = 0; i < 3; i++) { cl[i] = Math.min(cl[i], n.p[i]); ch[i] = Math.max(ch[i], n.p[i]); }
    const wide = Math.max(0.5, (ch[0] - cl[0]) * 1.5, (ch[2] - cl[2]) * 1.5), z = wide / Math.max(hi[0] - lo[0], hi[2] - lo[2], 1e-3), spot = (p) => [(cl[0] + ch[0]) / 2 + (p[0] - (lo[0] + hi[0]) / 2) * z, cl[1] - 0.24 + (p[1] - hi[1]) * z * 0.45, (cl[2] + ch[2]) / 2 + (p[2] - (lo[2] + hi[2]) / 2) * z];
    B.sheet(R, C, (r, c) => spot(at(r, c).p), (r, c) => calm(hex(at(r, c).c)), k); return B.done();
  }
  function cached(name, key, make) { const o = rich.tiles.get(name); if (o && o.key === key) return o.data; const data = make(); rich.tiles.set(name, { key, data }); return data; }
  const sig3 = (n) => (n ? n.p.map((x) => x.toFixed(3)).join() + n.c : '');
  function* richTiles() {
    const out = [], N = S.nodes, add = (t) => { if (t && t.length) out.push(t); };
    if (rich.kind === 'molecule') {
      let last = 0; while (N.has('ca' + (last + 1))) last++; const key = last + sig3(N.get('ca0')) + sig3(N.get('ca' + last)) + (N.get('att0') || {}).s + rich.pick, had = rich.tiles.get('chain'), body = had && had.key === key ? had.data : yield* cartoon(N, rich.pick != null ? +rich.pick.slice(2) : null); rich.tiles.set('chain', { key, data: body }); yield;
      if (body) { add(body.data); add(cached('bonds', last + sig3(N.get('at0')) + S.edges.size, () => bondRods(N, S.edges, body.A))); }
      add(cached('scan', sig3(N.get('scan0_0')) + sig3(N.get('scan3_7')), () => gridSheet(N, /^scan(\d+)_(\d+)$/, 3))); add(cached('dp', sig3(N.get('dp0_0')) + sig3(N.get('dp3_3')), () => gridSheet(N, /^dp(\d+)_(\d+)$/, 3)));
    } else if (rich.kind === 'cell') {
      // Chromatin coiled in the nucleus, and mitochondria in the cytoplasm (a drawing, not data).
      add(cached('cell', sig3(N.get('cellgemma_core')), () => {
        const B = solid(), c = N.get('cellgemma_core').p, R = (i) => { const x = Math.sin(i * 91.7 + 3.1) * 43758.5453; return x - Math.floor(x); }, tube = (path, r, col, g, m = 9) => { const rings = []; let u = null; for (let i = 0; i < path.length; i++) { const d = norm(sub(path[Math.min(path.length - 1, i + 1)], path[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - d[j] * dot(u, d))) : norm(cross(d, [0.3, 0.9, 0.2])); const w = cross(d, u), q = { p: [], n: [], c: col, g }, z = typeof r === 'function' ? r(i / (path.length - 1)) : r; for (let k = 0; k < m; k++) { const a = k / m * TAU, n = u.map((x, j) => x * Math.cos(a) + w[j] * Math.sin(a)); q.n.push(n); q.p.push(path[i].map((x, j) => x + n[j] * z)); } rings.push(q); } B.sweep(rings); };
        for (let s = 0; s < 5; s++) { const path = []; for (let i = 0; i < 150; i++) { const t = i / 149, a = t * 19 + s * 1.3, q = 0.15 * Math.sqrt(1 - Math.pow(2 * t - 1, 2) * 0.96) * (0.72 + 0.28 * Math.sin(a * 2.7 + s)); path.push([c[0] + q * Math.cos(a), c[1] + (2 * t - 1) * 0.14, c[2] + q * Math.sin(a)]); } tube(path, 0.0055, spectrum(s / 5 + 0.05), 0.35, 7); }
        for (let i = 0; i < 9; i++) { const a = R(i) * TAU, y = (R(i + 20) - 0.5) * 0.6, r = 0.31 + 0.09 * R(i + 40), o = [c[0] + r * Math.cos(a), c[1] + y, c[2] + r * Math.sin(a)], d = norm([R(i + 60) - 0.5, R(i + 80) - 0.5, R(i + 90) - 0.5]), path = []; for (let k = 0; k <= 14; k++) { const t = k / 14 - 0.5; path.push(o.map((x, j) => x + d[j] * t * 0.12)); } tube(path, (t) => 0.024 * Math.sqrt(Math.max(0.0004, 1 - Math.pow(2 * t - 1, 4))) * (1 + 0.08 * Math.sin(t * 40)), [0.95, 0.45, 0.30], 0.12, 14); }
        return B.done();
      }));
    } else if (rich.kind === 'algorithm') {
      const U = [...N.values()].filter((n) => n.k === 'unit' && !n.local); if (!U.length) return out;
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const n of U) for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
      const B = solid(), c = [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2], w = (hi[0] - lo[0]) / 2 + 0.22, z = Math.max(0.35, (hi[2] - lo[2]) / 2 + 0.22), y = Math.min(0, lo[1]);
      B.box([c[0], y - 0.09, c[2]], [w, 0.07, z], [0.05, 0.075, 0.13], -1); B.box([c[0], y - 0.015, c[2]], [w - 0.05, 0.01, z - 0.05], [0.08, 0.13, 0.23], -1);
      for (const q of [-1, 1]) { B.box([c[0], y - 0.012, c[2] + q * (z - 0.02)], [w, 0.012, 0.012], [0.25, 0.65, 1], 1.3); B.box([c[0] + q * (w - 0.02), y - 0.012, c[2]], [0.012, 0.012, z], [0.25, 0.65, 1], 1.3); }
      for (const e of S.edges.values()) if (e.id[0] !== '~') { const a = N.get(e.a), b = N.get(e.b); if (a && b) { const on = (e.w || 0) > 0.8; B.rod(a.p, b.p, on ? 0.035 : 0.016, on ? hex(e.c) : [0.24, 0.36, 0.55], on ? 1.1 : 0.12, 8); } }
      add(B.done());
    } else if (rich.kind === 'life') {
      let h = 0; for (const n of N.values()) if (!n.local && n.p) h = (h * 31 + Math.round((n.p[0] * 7 + n.p[1] * 131 + n.p[2] * 17 + n.s) * 1000) + parseInt((n.c || '#0').slice(1), 16)) | 0;
      add(cached('life', h + '|' + N.size + '|' + S.edges.size + S.lightTheme, () => lifeSolid(N, S.edges)));
    } else if (rich.kind === 'data') {
      // The floor of each group: a low drum with its colour round the edge, standing on the ground.
      const I = [...N.values()].filter((n) => n.k === 'island' && visible(n)); add(cached('islands', (S.lightTheme ? 'L' : 'D') + I.map((n) => sig3(n) + n.b.join()).join('|'), () => {
        const B = solid(), L = S.lightTheme, top = L ? [0.80, 0.84, 0.89] : [0.10, 0.14, 0.21], wall = L ? [0.68, 0.73, 0.80] : [0.06, 0.085, 0.13], low = Math.min(...I.map((n) => n.p[1] - n.b[1])) - 0.03;
        for (const n of I) {
          const [x, y, z] = n.p, h = y + n.b[1], c = calm(hex(n.c)); if (n.b[0] !== n.b[2]) { B.box([x, (h + low) / 2, z], [n.b[0], (h - low) / 2, n.b[2]], top, -1); for (const s of [-1, 1]) B.box([x, h, z + s * n.b[2]], [n.b[0], 0.004, 0.004], c, 0.1); continue; }
          const m = 48, r = n.b[0], at = (q, k, e) => [x + q * Math.cos(k / m * TAU), e, z + q * Math.sin(k / m * TAU)];
          for (let k = 0; k < m; k++) for (const [r0, y0, r1, y1, col, g] of [[0, h, r * 0.965, h, top, -1], [r * 0.965, h, r * 0.965, h + 0.004, c, 0.1], [r * 0.965, h + 0.004, r, h + 0.004, c, 0.1], [r, h + 0.004, r, h - 0.012, c, 0.1], [r, h - 0.012, r, low, wall, -1]]) {
            const flat = y0 === y1, q = (j) => (flat ? [0, 1, 0] : [Math.cos(j / m * TAU), 0, Math.sin(j / m * TAU)]), P = [at(r0, k, y0), at(r0, k + 1, y0), at(r1, k + 1, y1), at(r1, k, y1)], K = [k, k + 1, k + 1, k]; for (const i of [0, 2, 1, 0, 3, 2]) B.point(P[i], q(K[i]), col, g);
          }
        }
        return B.done();
      }));
    }
    return out;
  }
  // The parts of a living cell at work: strands as smooth cords, every pair of bases as a rung in
  // the colours of its two letters, and the enzymes as folded bodies standing behind the strand
  // they work on, so that the letters stay readable.
  function lifeSolid(N, E) {
    const gel = N.get('gel'), B = solid(), next = new Map(), into = new Set(), pair = [];
    for (const e of E.values()) { const a = N.get(e.a), b = N.get(e.b); if (!a || !b) continue; if (/hb\d+$/.test(e.id)) { pair.push([a, b]); continue; } if (/^(fh|ac)/.test(e.id)) { B.rod(a.p, b.p, 0.0035, calm(hex(e.c)), 0.5, 6); continue; } next.set(e.a, [e.b, e]); into.add(e.b); }
    const cord = (P, r, col, g) => { const R = [], M = 9, k = P.length > 60 ? 3 : 5; let u = null; for (let i = 0; i + 1 < P.length; i++) for (let j = 0; j < k + (i + 2 === P.length ? 1 : 0); j++) { const t = j / k, a = P[Math.max(0, i - 1)], b = P[i], c = P[i + 1], d = P[Math.min(P.length - 1, i + 2)], at = [0, 1, 2].map((x) => 0.5 * (2 * b[x] + (c[x] - a[x]) * t + (2 * a[x] - 5 * b[x] + 4 * c[x] - d[x]) * t * t + (3 * b[x] - a[x] - 3 * c[x] + d[x]) * t * t * t)); R.push(at); }
      const rings = R.map((p, i) => { const t = norm(sub(R[Math.min(R.length - 1, i + 1)], R[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - t[j] * dot(u, t))) : norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])); const w = cross(t, u), q = { p: [], n: [], c: col, g }; for (let m = 0; m < M; m++) { const x = m / M * TAU, n = u.map((z, j) => z * Math.cos(x) + w[j] * Math.sin(x)); q.n.push(n); q.p.push(p.map((z, j) => z + n[j] * r)); } return q; }); B.sweep(rings); };
    for (const id of next.keys()) if (!into.has(id)) { const P = [], first = next.get(id)[1]; let at = id; while (at) { P.push(N.get(at).p); at = (next.get(at) || [])[0]; } const n = N.get(id); cord(P, n.k === 'trna' ? 0.02 : n.k === 'amino' ? 0.009 : n.k === 'backbone' ? 0.015 : 0.011, calm(hex(first.c)), 0.1); }
    // A rung runs from its own strand to the middle; a single strand's letters stand up from it.
    for (const n of N.values()) if (n.k === 'base') { const m = /^(\w)b([12])(\d+)$/.exec(n.id), o = m && N.get(m[1] + m[2] + m[3]), c = calm(hex(n.c)); if (o) { const to = [0, 1, 2].map((i) => o.p[i] + (n.p[i] - o.p[i]) * 1.72); B.rod(o.p, to, n.s * 0.52, c, 0.22, 8); } else B.rod([n.p[0], n.p[1] - 0.006, n.p[2]], [n.p[0], n.p[1] + 0.062, n.p[2]], n.s * 0.52, c, 0.22, 8); }
    if (gel && gel.b) { B.box([gel.p[0], gel.p[1], gel.p[2] - 0.02], [gel.b[0], gel.b[1], 0.012], S.lightTheme ? [0.72, 0.78, 0.86] : [0.07, 0.12, 0.24], 0.02); for (const q of [-1, 1]) { B.box([gel.p[0], gel.p[1] + q * gel.b[1], gel.p[2] - 0.01], [gel.b[0], 0.006, 0.02], [0.3, 0.55, 0.95], 0.5); B.box([gel.p[0] + q * gel.b[0], gel.p[1], gel.p[2] - 0.01], [0.006, gel.b[1], 0.02], [0.3, 0.55, 0.95], 0.5); } }
    for (const [a, b] of pair) B.rod(a.p, b.p, 0.0045, S.lightTheme ? [0.45, 0.5, 0.6] : [0.8, 0.86, 0.95], 0.5, 5);
    for (const n of N.values()) if (n.k === 'enzyme' || n.k === 'ribosome') {
      const R = n.s * (n.k === 'enzyme' && n.s < 0.12 ? 1.25 : 1), c = calm(hex(n.c)), seed = n.id.length * 1.7 + n.id.charCodeAt(0), o = [n.p[0], n.p[1], n.p[2] - R * 0.92], H = 34, W = 52, at = (i, j) => { const f = i / H * Math.PI, a = j / W * TAU, q = [Math.sin(f) * Math.cos(a), Math.cos(f), Math.sin(f) * Math.sin(a)], z = 1 + 0.075 * Math.sin(5 * q[0] + seed) * Math.sin(6 * q[1] + 2 * seed) + 0.05 * Math.sin(11 * q[0] + 9 * q[2] + seed) + 0.035 * Math.sin(17 * q[1] + 13 * q[2]); return [z, [o[0] + q[0] * R * z * 1.12, o[1] + q[1] * R * z * 0.94, o[2] + q[2] * R * z * 0.7]]; };
      const P = []; for (let i = 0; i <= H; i++) for (let j = 0; j <= W; j++) P.push(at(i, j)); const K = W + 1, nor = (i, j) => { const l = P[i * K + (j + W - 1) % W][1], r = P[i * K + (j + 1) % W][1], u = P[Math.max(0, i - 1) * K + j][1], d = P[Math.min(H, i + 1) * K + j][1]; const q = cross(sub(d, u), sub(r, l)), w = sub(P[i * K + j][1], o); return len(q) < 1e-9 ? norm(w) : norm(dot(q, w) < 0 ? q.map((x) => -x) : q); };
      for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) for (const [y, x] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) { const [z, p] = P[(i + y) * K + j + x], v = Math.max(0, Math.min(1, (z - 0.88) * 4.2)); B.point(p, nor(i + y, j + x), c.map((q) => q * (0.42 + 0.5 * v)), 0.04); }
    }
    return B.done();
  }
  // Parts of the page's own that explain the scene: which values are compared, how data clusters.
  function richLayout() {
    rich.kind = richKind(S.nodes, S.family || ''); if (!rich.kind) return; const N = S.nodes, put = (n) => { n.local = true; N.set(n.id, n); }, edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    if (rich.kind === 'cell') {
      // The cell the predicted genes belong to: its membrane as a shell of points round the core.
      const c = N.get('cellgemma_core').p, M3 = new Float32Array(5200 * 3); for (let i = 0; i < 5200; i++) { const y = 1 - 2 * (i + 0.5) / 5200, r = Math.sqrt(1 - y * y), a = i * 2.399963, q = 0.52 * (1 + 0.035 * Math.sin(5 * a + 4 * y) + 0.02 * Math.sin(9 * y + 2 * a)); M3[i * 3] = c[0] + q * r * Math.cos(a); M3[i * 3 + 1] = c[1] + q * 0.9 * y; M3[i * 3 + 2] = c[2] + q * r * Math.sin(a); }
      put({ id: '~membrane', k: 'dots', p: [...c], pts: M3, fc: [0.35, 0.75, 0.95], pa: 0.5, ps: 0.006, l: '' }); return;
    }
    if (rich.kind === 'network' || rich.kind === 'graph') return;
    if (rich.kind === 'molecule') { const at = S.timeline ? S.timeline.position - 1 : -1; rich.pick = N.has('ca' + at) ? 'ca' + at : null; return; }
    if (rich.kind === 'algorithm') {
      const U = [...N.values()].filter((n) => n.k === 'unit' && !n.local), by = new Map(); for (const n of U) by.set(n.c, (by.get(n.c) || 0) + 1);
      rich.base = ([...by].sort((a, b) => b[1] - a[1])[0] || [''])[0]; rich.max = Math.max(1e-6, ...U.map((n) => (n.b ? n.b[1] : 0)));
      const hot = U.filter((n) => n.c !== rich.base && n.b); if (hot.length > 1 && hot.length < 7) for (let i = 0; i + 1 < hot.length; i++) {
        const [a, b] = [hot[i], hot[i + 1]], top = (n, id) => put({ id, k: 'pin', p: [n.p[0], n.p[1] + n.b[1] + 0.1, n.p[2]], s: 0.06, c: n.c, a: 1 }); top(a, '~hot' + i + 'a'); top(b, '~hot' + i + 'b'); edge('~cmp' + i, '~hot' + i + 'a', '~hot' + i + 'b', 1, '#ffd479', 0.55 + 0.2 * len(sub(a.p, b.p)));
      }
      return;
    }
  }
  // ------------------------------------------------------------------------------------------
  // Networks as solid machines. Every plate, cell and bar is grown from the numbers the computer
  // sent; the signal walks from what goes in to the answer, and each part rises to its real value
  // as it is reached and stays there. The moving is done by the graphics card (`uFront`).
  const net = { key: '', front: -1, last: 0, n: 0, mesh: null, stages: [], doneAt: 0, words: '', best: null, b: null, say: '', sayAt: 0, job: null };
  const netProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec4 aRise;
     uniform mat4 uProj, uView, uModel; uniform float uFront, uTime, uIdle, uCount; out vec3 vNor; out vec4 vCol; out float vDist; out vec3 vWorld;
     void main() {
       // Not reached: flat and dim. Reached: up to its value with a small overshoot, then still.
       float t = uFront - aRise.w, g = t <= 0.0 ? 0.0 : 1.0 - exp(-4.5 * t) * cos(8.0 * t), seen = smoothstep(-0.15, 0.25, t);
       float q = (fract(uTime * 0.11) * 1.3 - 0.15) * uCount - 1.0 - aRise.w, pulse = exp(-t * t * 9.0) + uIdle * 0.45 * exp(-q * q * 7.0);
       vec4 w = uModel * vec4(aPos - aRise.xyz * (1.0 - g), 1.0); vNor = mat3(uModel) * aNor;
       vCol = vec4(aCol.rgb * (0.38 + 0.62 * seen) * (1.0 + 0.45 * pulse), aCol.a < 0.0 ? aCol.a : aCol.a * seen + 0.28 * pulse);
       vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vDist; in vec3 vWorld; out vec4 o;
     ` + LIGHT + `
     void main() { vec3 N = normalize(vNor); if (!gl_FrontFacing) N = -N;
       if (vCol.a < 0.0) { o = vec4(vCol.rgb * (0.45 + 0.9 * max(0.0, dot(N, normalize(vec3(0.35, 1.0, 0.6))))), 1.0); return; }
       o = vec4(shade(vCol.rgb, N, vWorld, 0.42, 0.12, vCol.a * 0.8, vDist), 1.0); }`
  );
  // The links between the parts, as solid cables plugged in at both ends, brighter
  // the stronger the link, with the signal running through them from one layer to the next.
  const threadProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec4 aRise;
     uniform mat4 uProj, uView, uModel; out vec3 vNor; out vec4 vCol; out float vAt, vDist; out vec3 vWorld;
     void main() { vec4 w = uModel * vec4(aPos, 1.0), v = uView * w; vNor = mat3(uModel) * aNor; vCol = aCol; vAt = aRise.w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vAt, vDist; in vec3 vWorld; uniform vec3 uEye; uniform vec4 uFog; uniform float uFront, uTime, uIdle, uInk; out vec4 o;
     void main() {
       if (vDist < 0.03) discard;
       vec3 N = normalize(vNor), E = normalize(uEye - vWorld); float n = abs(dot(N, E)), up = 0.5 + 0.5 * N.y;
       float t = uFront - vAt, seen = smoothstep(-0.05, 0.2, t), head = t < 0.0 ? 0.0 : exp(-t * 4.0);
       // A solid cable: lit from above, round from near, its colour as strong as the link.
       vec3 c = vCol.rgb * (0.40 + 0.60 * vCol.a) * (0.30 + 0.45 * n + 0.35 * up) + vec3(0.30) * pow(n, 26.0);
       c = mix(c * 0.30, c, seen) + vec3(1.0, 0.95, 0.80) * head * 0.75; c = mix(c, c * 0.55, uInk);
       o = vec4(mix(c, uFog.rgb, clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.8)), 1.0); }`
  );
  // One law of colour for every network: coral above zero, sea blue below, lighter the stronger.
  // Each runs through colours of the same family, so that a weak value is a quiet one, not a muddy one.
  const AMBER = [1.0, 0.46, 0.22], STEEL = [0.44, 0.49, 0.62], MINT = [0.08, 0.88, 0.70], GOLD = [1.0, 0.74, 0.12];
  const WARM = [[0.05, 0.07, 0.15], [0.50, 0.07, 0.38], [1.0, 0.20, 0.22], [1.0, 0.72, 0.16]], COOL = [[0.05, 0.07, 0.15], [0.04, 0.22, 0.78], [0.0, 0.58, 1.0], [0.25, 0.96, 1.0]];
  const ramp = (P, t) => { const x = Math.max(0, Math.min(0.9999, t)) * (P.length - 1), i = Math.floor(x); return mix3(P[i], P[i + 1], x - i); };
  const signed = (t) => ramp(t < 0 ? COOL : WARM, Math.pow(Math.min(1, Math.abs(t)), 0.75));
  function netKit() {
    let d = new Float32Array(1 << 16), n = 0; const O = [0, 0, 0];
    const v = (p, q, c, g, r, s) => { if (n + 14 > d.length) { const e = new Float32Array(d.length * 2); e.set(d); d = e; } d[n] = p[0]; d[n + 1] = p[1]; d[n + 2] = p[2]; d[n + 3] = q[0]; d[n + 4] = q[1]; d[n + 5] = q[2]; d[n + 6] = c[0]; d[n + 7] = c[1]; d[n + 8] = c[2]; d[n + 9] = g; d[n + 10] = r[0]; d[n + 11] = r[1]; d[n + 12] = r[2]; d[n + 13] = s; n += 14; };
    const K = {
      quad(a, b, c, e, q, col, g, s, ra = O, rb = O, rc = O, re = O) { v(a, q, col, g, ra, s); v(b, q, col, g, rb, s); v(c, q, col, g, rc, s); v(a, q, col, g, ra, s); v(c, q, col, g, rc, s); v(e, q, col, g, re, s); },
      // A block with cut edges that grows out of `z` towards you by `h`.
      cell(x, y, z, w, t, h, col, g, s) {
        const f = Math.sign(h) || 1, m = Math.min(w, t) * 0.22, r = [0, 0, h], a = [[x - w, y - t], [x + w, y - t], [x + w, y + t], [x - w, y + t]], i = [[x - w + m, y - t + m], [x + w - m, y - t + m], [x + w - m, y + t - m], [x - w + m, y + t - m]], N = [[0, -1], [1, 0], [0, 1], [-1, 0]], up = f * Math.max(0, Math.abs(h) - m), rl = [0, 0, up];
        K.quad([...i[0], z + h], [...i[1], z + h], [...i[2], z + h], [...i[3], z + h], [0, 0, 1], col, g, s, r, r, r, r);
        for (let k = 0; k < 4; k++) { const l = (k + 1) % 4, q = [f * N[k][0], f * N[k][1], 0], b = [f * N[k][0] * 0.7, f * N[k][1] * 0.7, 0.7], low = col.map((c) => c * 0.6); K.quad([...a[k], z], [...a[l], z], [...a[l], z + up], [...a[k], z + up], q, low, g * 0.4, s, O, O, rl, rl); K.quad([...a[k], z + up], [...a[l], z + up], [...i[l], z + h], [...i[k], z + h], b, col, g, s, rl, rl, r, r); }
      },
      // A profile of [radius, height, share of the growth] turned round an axis (2 = towards you, 1 = up).
      turn(o, axis, prof, h, col, g, s, m = 12) {
        const at = (r, a, y) => (axis === 1 ? [o[0] + r * Math.cos(a), o[1] + y, o[2] - r * Math.sin(a)] : [o[0] + r * Math.cos(a), o[1] + r * Math.sin(a), o[2] + y]), nor = (c, a, y) => (axis === 1 ? [c * Math.cos(a), y, -c * Math.sin(a)] : [c * Math.cos(a), c * Math.sin(a), y]), up = (f) => (axis === 1 ? [0, h * f, 0] : [0, 0, h * f]);
        for (let i = 0; i + 1 < prof.length; i++) { const [r0, y0, f0] = prof[i], [r1, y1, f1] = prof[i + 1], Y0 = y0 + h * f0, Y1 = y1 + h * f1, dy = Y1 - Y0, dr = r1 - r0, l = Math.hypot(dy, dr) || 1; for (let k = 0; k < m; k++) { const a = k / m * TAU, b = (k + 1) / m * TAU, na = nor(dy / l, a, -dr / l), nb = nor(dy / l, b, -dr / l), P = [at(r0, a, Y0), at(r0, b, Y0), at(r1, b, Y1), at(r1, a, Y1)], R0 = up(f0), R1 = up(f1); v(P[0], na, col, g, R0, s); v(P[1], nb, col, g, R0, s); v(P[2], nb, col, g, R1, s); v(P[0], na, col, g, R0, s); v(P[2], nb, col, g, R1, s); v(P[3], na, col, g, R1, s); } }
      },
      // A tube along points; the signal reaches its points one after the other, s0 to s1.
      tube(P, r, col, g, s0, s1, m = 6, colours) {
        let u = null, last = null; const n = P.length;
        for (let i = 0; i < n; i++) {
          const t = norm(sub(P[Math.min(n - 1, i + 1)], P[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - t[j] * dot(u, t))) : norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])); const w = cross(t, u), R = [], c = colours ? colours[i] : col, s = s0 + (s1 - s0) * i / (n - 1);
          for (let k = 0; k <= m; k++) { const a = k / m * TAU, q = [0, 1, 2].map((j) => u[j] * Math.cos(a) + w[j] * Math.sin(a)); R.push([P[i].map((x, j) => x + q[j] * r), q]); }
          if (last) for (let k = 0; k < m; k++) { const A = last.R[k], B = last.R[k + 1], C = R[k + 1], D = R[k]; v(A[0], A[1], last.c, g, O, last.s); v(B[0], B[1], last.c, g, O, last.s); v(C[0], C[1], c, g, O, s); v(A[0], A[1], last.c, g, O, last.s); v(C[0], C[1], c, g, O, s); v(D[0], D[1], c, g, O, s); }
          last = { R, c, s };
        }
      },
      frame(x, y, z, w, h, r, col, g, s) { const c = Math.min(w, h) * 0.12, P = []; for (const [sx, sy, a0] of [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]]) for (let k = 0; k <= 3; k++) { const a = (a0 + k / 3) * Math.PI / 2; P.push([x + sx * (w - c) + c * Math.cos(a), y + sy * (h - c) + c * Math.sin(a), z]); } P.push(P[0], P[1]); K.tube(P, r, col, g, s, s, 6); },
      slab(c, b, col, g, s) { for (const [x, u, w] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const k of [-1, 1]) { const q = [0, 0, 0]; q[x] = k; const at = (i, j) => { const p = [...c]; p[x] += k * b[x]; p[u] += i * b[u]; p[w] += j * b[w]; return p; }; K.quad(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1), q, col, g, s); } },
      done: () => d.subarray(0, n),
    };
    return K;
  }
  // A smaller grid by averaging, so that a plate at the back costs less.
  function pooled(v, R, C, most) { if (R <= most && C <= most) return [v, R, C]; const r2 = Math.min(R, most), c2 = Math.min(C, most), o = new Array(r2 * c2).fill(0); for (let r = 0; r < r2; r++) for (let c = 0; c < c2; c++) { let s = 0, k = 0; for (let y = Math.floor(r * R / r2); y < Math.max(Math.floor(r * R / r2) + 1, Math.floor((r + 1) * R / r2)); y++) for (let x = Math.floor(c * C / c2); x < Math.max(Math.floor(c * C / c2) + 1, Math.floor((c + 1) * C / c2)); x++) { s += v[y * C + x] || 0; k++; } o[r * c2 + c] = s / k; } return [o, r2, c2]; }
  // A picture (or a map of features) as raised tiles in a steel frame.
  function* netPlate(K, n, s, most) {
    const [x, y, z] = n.p, w = n.b[0], h = n.b[1]; K.frame(x, y, z, w * 1.07, h * 1.07, Math.min(w, h) * 0.035, STEEL, 0.05, s - 0.1); K.slab([x, y, z - 0.008], [w * 1.03, h * 1.03, 0.004], [0.06, 0.085, 0.14], -1, s);
    if (!n.g || !n.v) return; const [v, R, C] = pooled(n.v, n.g[0], n.g[1], most), m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9), cw = w / C, ch = h / R, deep = Math.min(0.05, w * 0.3);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) { if (!(c & 7)) yield; const t = v[r * C + c] / m, a = Math.abs(t); for (const f of [1, -1]) K.cell(x - w + (2 * c + 1) * cw, y + h - (2 * r + 1) * ch, f > 0 ? z - 0.003 : z - 0.013, cw * 0.93, ch * 0.93, f * (0.004 + deep * a), signed(t), 0.05 + 0.45 * a, s + 0.45 * (c + 0.4 * r) / (C + R)); }
  }
  // A layer that remembers: a strand per hidden number, running through time, and the loop it comes back by.
  function* netMemory(K, n, s) {
    const [x, y, z] = n.p, w = n.b[0], h = Math.max(n.b[1], w * 0.9), [v, T, H] = pooled(n.v, n.g[0], n.g[1], 14), m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9);
    K.frame(x, y, z, w * 1.08, h * 1.1, w * 0.035, STEEL, 0.05, s - 0.1);
    for (let k = 0; k < H; k++) { const P = [], c = []; for (let t = 0; t < T; t++) { const q = v[t * H + k] / m; P.push([x - w + 2 * w * (t + 0.5) / T, y + h - (2 * k + 1) * h / H + q * h / H * 0.9, z + 0.012 + 0.03 * Math.abs(q)]); c.push(signed(q)); } if (P.length > 1) K.tube(P, h / H * 0.2, AMBER, 0.12, s, s + 0.6, 5, c); yield; }
    const loop = []; for (let i = 0; i <= 22; i++) { const a = -0.35 + i / 22 * (Math.PI + 0.7); loop.push([x + Math.cos(a) * w * 0.8, y + h * 1.1 + 0.02 + Math.sin(a) * w * 0.55, z]); } K.tube(loop, w * 0.05, MINT, 0.2, s, s + 0.6, 8);
    const e = loop[22], d = norm(sub(e, loop[21])); for (let i = 0; i < 4; i++) K.tube([e.map((q, j) => q + d[j] * i * w * 0.05), e.map((q, j) => q + d[j] * (i + 1) * w * 0.05)], w * 0.12 * (1 - i / 4), MINT, 0.2, s + 0.6, s + 0.6, 8);
  }
  // One number: a lens in a socket, pushed out as far as the number is large.
  function netNeuron(K, n, t, s) {
    const r = n.r, a = Math.abs(t), col = signed(t); K.turn(n.p, 2, [[r * 0.62, -r * 0.7, 0], [r, -r * 0.55, 0], [r, r * 0.1, 0], [r * 0.86, r * 0.25, 0], [r * 0.7, r * 0.12, 0]], 0, STEEL, 0.04, s - 0.1, 12);
    K.turn(n.p, 2, [[r * 0.64, 0, 0], [r * 0.64, r * 0.1, 1], [r * 0.56, r * 0.3, 1], [r * 0.36, r * 0.46, 1], [0.0001, r * 0.54, 1]], r * 1.5 * a, col, 0.06 + 0.5 * a, s, 12);
    // The same lens at the back, so the number is read from behind too.
    K.turn(n.p, 2, [[r * 0.64, -r * 0.7, 0], [r * 0.64, -r * 0.8, 1], [r * 0.36, -r * 1.1, 1], [0.0001, -r * 1.2, 1]], -r * 1.5 * a, col, 0.06 + 0.5 * a, s, 10);
  }
  const netCurve = (a, b, bend = 0.5, m = 8) => { const P = []; for (let i = 0; i <= m; i++) { const t = i / m, u = t * t * (3 - 2 * t), e = t + (u - t) * bend; P.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * e]); } return P; };
  function netBuild() {
    const N = [...S.nodes.values()].filter((n) => !n.local), byStage = new Map(), into = [], out = [], K = netKit(), W = netKit(), steps = [];
    for (const n of N) { const m = /^([CU])(\d+)\.(\d+)$/.exec(n.id); if (m) { const i = +m[2]; if (!byStage.has(i)) byStage.set(i, []); byStage.get(i).push(n); } else if (/^I\d+$/.test(n.id)) into.push(n); else if (/^K\d+$/.test(n.id)) out.push(n); }
    const ids = [...byStage.keys()].sort((a, b) => a - b), shown = (n) => !S.isolate || S.isolate.has(n.id); net.n = ids.length; net.stages = ids.map((i) => { const L = byStage.get(i), n = L.find((q) => q.l) || L[0], d = String(n.d || '').split(' · '); let top = 0; for (const q of L) for (const x of q.v || []) if (Math.abs(x) > Math.abs(top)) top = x; return { say: d[0], op: d[1] || '', name: n.l || d[1] || '', top, x: n.p[0] }; });
    net.words = into.length > 1 || (into[0] && !into[0].v) ? into.map((n, i) => (i && into.every((q) => (q.l || '').length <= 1) && Math.abs(n.p[1] - into[i - 1].p[1]) > 1e-3 ? ' ' : '') + (n.l === '␣' ? ' ' : n.l)).join(into.every((n) => (n.l || '').length <= 1) ? '' : ' ').replace(/\s+/g, ' ') : ''; net.best = out[0] || null; net.b = modelBox(); net.wordsAt = into.length > 1 ? [into.reduce((a, n) => a + n.p[0], 0) / into.length, Math.max(...into.map((n) => n.p[1] + (n.b ? n.b[1] : 0))) + 0.13, 0.05] : null;
    // What goes in.
    steps.push(function* () { for (const n of into.filter(shown)) if (n.k === 'panel' && n.g) yield* netPlate(K, n, -0.8, 28); else if (n.k === 'panel') { const m = n.v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9), P = n.v.map((q, i) => [n.p[0] - n.b[0] + 2 * n.b[0] * i / Math.max(1, n.v.length - 1), n.p[1] + q / m * n.b[1] * 0.85, n.p[2] + 0.02]); K.frame(...n.p, n.b[0] * 1.08, n.b[1] * 1.12, 0.007, STEEL, 0.05, -0.9); if (P.length > 1) K.tube(P, 0.008, AMBER, 0.25, -0.8, -0.1, 8, n.v.map((q) => signed(q / m))); } else K.cell(n.p[0], n.p[1], n.p[2] - n.b[2], n.b[0], n.b[1], n.b[2] * 2, [0.05, 0.50, 0.62], 0.12, -0.8 + 0.6 * into.indexOf(n) / into.length); });
    ids.forEach((i, s) => steps.push(function* () {
      const L = byStage.get(i).filter(shown), U = L.filter((n) => n.id[0] === 'U'), C = L.filter((n) => n.id[0] === 'C').sort((a, b) => b.p[2] - a.p[2]);
      if (U.length) {
        const m = U.reduce((a, n) => Math.max(a, Math.abs(n.v[0])), 1e-9), y0 = Math.min(...U.map((n) => n.p[1])), y1 = Math.max(...U.map((n) => n.p[1])), x0 = Math.min(...U.map((n) => n.p[0])), x1 = Math.max(...U.map((n) => n.p[0])), gap = U.length > 1 ? Math.min(...U.slice(1, 40).map((n) => len(sub(n.p, U[0].p)))) : 0.08, r = Math.min(0.045, gap * 0.44);
        for (const n of U) { netNeuron(K, { p: n.p, r }, n.v[0] / m, s + 0.4 * (y1 - n.p[1]) / Math.max(0.01, y1 - y0)); yield; } K.frame((x0 + x1) / 2, (y0 + y1) / 2, -r * 0.8, (x1 - x0) / 2 + r * 1.7, (y1 - y0) / 2 + r * 1.7, r * 0.16, STEEL, 0.05, s - 0.1);
      } else if (/^(LSTM|GRU|RNN)$/.test((net.stages[s] || {}).op) && C[0] && C[0].g && C[0].g[0] > 1) yield* netMemory(K, C[0], s); else for (const [k, n] of C.slice(0, 5).entries()) yield* netPlate(K, n, s + k * 0.06, k ? 10 : 18);
    }));
    // The threads: every one ends at two real parts and is as thick as both are strong.
    steps.push(function* () {
      const plugged = new Set(), plug = (n, p, s) => { const k = n.id + (p[0] > n.p[0] ? '>' : '<'); if (n.id[0] === 'U' || plugged.has(k)) return; plugged.add(k); const q = 0.017; K.turn(p, 2, [[0.0001, -q, 0], [q * 0.7, -q * 0.7, 0], [q, 0, 0], [q * 0.7, q * 0.7, 0], [0.0001, q, 0]], 0, [0.80, 0.84, 0.95], 0.12, s, 10); };
      const E = new Map(); for (const e of S.edges.values()) { const m = /^w(\d+)\./.exec(e.id); if (m) { if (!E.has(+m[1])) E.set(+m[1], []); E.get(+m[1]).push(e); } }
      for (const [i, L] of E) for (const e of L.sort((a, b) => b.w - a.w).slice(0, 20)) { const a = S.nodes.get(e.a), b = S.nodes.get(e.b); if (!a || !b || !shown(a) || !shown(b)) continue; const A = [a.p[0] + (a.b ? a.b[0] * (a.id[0] === 'I' && !a.g ? 0.98 : 1.07) : 0), a.p[1], a.p[2]], B = [b.p[0] - (b.id[0] === 'K' ? b.b[0] - 0.004 : b.b ? b.b[0] * 1.07 : 0), b.p[1], b.p[2]]; plug(a, A, i - 0.75); plug(b, B, i - 0.05); const v0 = a.id[0] === 'U' && a.v ? a.v[0] : 0; W.tube(netCurve(A, B, 0.5, 14), 0.0028 + 0.0042 * e.w, v0 ? mix3((v0 < 0 ? COOL : WARM)[2], (v0 < 0 ? COOL : WARM)[3], e.w) : [0.66, 0.70, 0.94], e.w, i - 0.75, i - 0.05, 8); yield; }
      // Between two picture layers: the patch that one tile of the next layer looks at.
      for (let s = 1; s < ids.length; s++) { const a = (byStage.get(ids[s - 1]) || []).find((n) => n.id[0] === 'C' && n.g && n.l), b = (byStage.get(ids[s]) || []).find((n) => n.id[0] === 'C' && n.g && n.l); if (!a || !b || !shown(a) || !shown(b) || net.stages[s].op !== 'Conv') continue; const t = [b.p[0] - b.b[0] * 0.3, b.p[1] + b.b[1] * 0.25, b.p[2] + 0.05], q = 0.24; for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) W.tube([[a.p[0] + a.b[0] * (0.2 + q * x), a.p[1] + a.b[1] * (0.25 + q * y), a.p[2] + 0.055], t], 0.005, [0.80, 0.84, 1], 0.5, s - 0.8, s - 0.05, 8); K.frame(a.p[0] + a.b[0] * 0.2, a.p[1] + a.b[1] * 0.25, a.p[2] + 0.055, a.b[0] * q, a.b[1] * q, 0.0022, [0.95, 0.95, 1], 0.2, s - 0.8); yield; }
      // The answer: how likely each one is, as a bar in its groove.
      const k = ids.length; for (const n of out) { const x = n.p[0] - n.b[0], best = n === out[0], r = 0.026, L = 2 * n.b[0]; K.tube([[x, n.p[1], n.p[2]], [x + 0.36, n.p[1], n.p[2]]], r * 0.45, [0.09, 0.13, 0.21], -1, k, k, 8); const P = []; for (let i = 0; i <= 10; i++) P.push([x + L * i / 10, n.p[1], n.p[2]]); K.tube(P, r, best ? GOLD : [0.38, 0.46, 0.66], best ? 0.3 : 0.06, k, k + 0.9, 12); yield; }
      // What it all stands on, with a light that follows the signal.
      const b = net.b, y = b.lo - 0.09, c = b.c || [0, 0, 0]; let x0 = 1e9, x1 = -1e9; for (const n of N) if (n.p && n.k !== 'label' && !/^P\./.test(n.id)) { const e = n.b ? n.b[0] : n.s || 0; x0 = Math.min(x0, n.p[0] - e); x1 = Math.max(x1, n.p[0] + e); } x1 = Math.max(x1, out[0] ? out[0].p[0] - out[0].b[0] + 0.38 : x1); x0 -= 0.1; x1 += 0.1;
      K.slab([(x0 + x1) / 2, y, c[2]], [(x1 - x0) / 2, 0.022, 0.30], [0.05, 0.075, 0.13], -1, -2); K.slab([(x0 + x1) / 2, y + 0.026, c[2]], [(x1 - x0) / 2 - 0.03, 0.004, 0.27], [0.08, 0.12, 0.20], -1, -2); const P = []; for (let i = 0; i <= 40; i++) P.push([x0 + (x1 - x0) * i / 40, y + 0.024, c[2] + 0.30]); K.tube(P, 0.006, [0.46, 0.66, 0.86], 0.3, -1, k + 0.6, 6);
    });
    return { K, W, steps };
  }
  // A network of who knows whom: a counter for each member on every floor, joined by who it is told by.
  function graphBuild() {
    const K = netKit(), W = netKit(), G = [...S.nodes.values()].filter((n) => /^n\d+(\.\d+)?$/.test(n.id)), F = [...S.nodes.values()].filter((n) => /^L\d+$/.test(n.id)); net.stages = F.map((n) => ({ say: T('Each one listens to its neighbours'), op: n.l || '', top: null, x: n.p[0], y: n.p[1] })); net.n = F.length; net.best = null; { const t = / — ([^·(]+).*?\((\d+ [^·)]+)/.exec(S.title || ''); net.words = t ? t[1].trim() + ' · ' + t[2].trim() : ''; } net.b = modelBox(); const floor = (n) => { const m = /\.(\d+)$/.exec(n.id); return m ? +m[1] : -1; };
    return { K, W, steps: [function* () { for (const n of G) { const r = n.s * 1.35, s = floor(n) - 0.05, c = calm(hex(n.c)); K.turn([n.p[0], n.p[1], n.p[2]], 1, Array.from({ length: 9 }, (_, i) => { const a = Math.PI * (i / 8 - 0.5); return [Math.max(0.0001, r * Math.cos(a)), r * Math.sin(a), 1]; }), r, c, 0.14, s, 14); yield; } },
      function* () { for (const e of S.edges.values()) { const a = S.nodes.get(e.a), b = S.nodes.get(e.b); if (!a || !b) continue; if (/^e\d/.test(e.id)) { W.tube([a.p, b.p], 0.010, [0.70, 0.76, 0.98], 0.75, -0.9, -0.2, 8); } else if (/^u\d/.test(e.id)) { const s = floor(b); W.tube(netCurve(a.p, b.p, 0, 14).map((p, i) => { const t = i / 14, u = t * t * (3 - 2 * t); return [a.p[0] + (b.p[0] - a.p[0]) * t, a.p[1] + (b.p[1] - a.p[1]) * u, a.p[2] + (b.p[2] - a.p[2]) * u - 0.12 * Math.sin(Math.PI * t)]; }), 0.004, calm(hex(e.c)), 0.6, s - 0.85, s - 0.1, 8); } yield; } },
      function* () { for (const n of F) if (n.b) { const [x, y, z] = n.p, w = n.b[0], h = n.b[1], P = [[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1], [-1, 1]].map(([p, q]) => [x + p * w, y + q * h, z]); K.tube(P, 0.006, STEEL, 0.1, floorOf(n) - 0.4, floorOf(n), 6); } }] };
  }
  const floorOf = (n) => +n.id.slice(1);
  const netOn = () => (rich.kind === 'network' || rich.kind === 'graph') && !inLobby();
  // The finished shapes go to the graphics chip in pieces of half a megabyte, into buffers of
  // their own: what is on show stays until all of the new is there.
  function* netUpload(d) {
    const vao = gl.createVertexArray(), b = gl.createBuffer(), part = 1 << 17; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d.byteLength, gl.STATIC_DRAW);
    for (let i = 0; i < d.length; i += part) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, i * 4, d, i, Math.min(part, d.length - i)); yield true; }
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); for (const [l, z, o] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 4, 40]]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, z, gl.FLOAT, false, 56, o); } gl.bindVertexArray(null);
    return { vao, b, n: d.length / 14 };
  }
  function* netWork(job) {
    for (const f of job.steps) { yield* f(); yield; }
    const made = { mesh: yield* netUpload(job.K.done()), threads: yield* netUpload(job.W.done()) };
    for (const at of ['mesh', 'threads']) { if (net[at]) { gl.deleteVertexArray(net[at].vao); gl.deleteBuffer(net[at].b); } net[at] = made[at]; }
  }
  // Built a few milliseconds a frame, so the view never stops for it.
  function netStep(now) {
    const dt = Math.min(0.1, Math.max(0, (now - net.last) / 1000)); net.last = now;
    let k = rich.kind + S.state.model + S.nodes.size; let h = 0; for (const n of S.nodes.values()) if (!n.local && n.v) { h = (h * 31 + n.v.length + Math.round((n.v[0] || 0) * 1e4) + Math.round((n.v[n.v.length >> 1] || 0) * 1e4)) | 0; } k += ':' + h + (S.isolate ? S.only || S.isolate.size : '');
    if (k !== net.want) { net.want = k; net.wantAt = now; }
    if (net.want !== net.key && now - net.wantAt > 120) { net.key = net.want; net.job = netWork(rich.kind === 'graph' ? graphBuild() : netBuild()); }
    if (net.job) {
      const until = now + (S.session ? 2.5 : 8); let r; do r = net.job.next(); while (!r.done && !r.value && performance.now() < until);
      if (!r.done) { S.dirty = true; return; }
      net.job = null; net.front = -1; net.doneAt = 0; S.play = true;
    }
    const end = net.n + 1.4; if (net.front < end) { if (S.play && (!S.menuOpen || S.vtab === 'draw' || S.vtab === 'nums')) net.front += dt * (journey.on ? 0 : 0.6) * (S.speed || 1); if (net.front >= end) net.doneAt = now; S.dirty = true; } else if (!S.session) S.dirty = true;
  }
  function drawNet(proj, view, model, fog, eye, tone, time) {
    if (!(rich.kind === 'network' || rich.kind === 'graph')) return; const now = performance.now(); if (now - net.last > 3) netStep(now); if (!net.mesh || !net.mesh.n || net.job && net.front < 0) return;
    const u = netProg.u; gl.useProgram(netProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, model); gl.uniform4fv(u.uFog, fog); gl.uniform3fv(u.uEye, eye); gl.uniform1f(u.uTone, tone); gl.uniform1f(u.uTime, time); gl.uniform1f(u.uFront, net.front); gl.uniform1f(u.uCount, net.n + 2); gl.uniform1f(u.uIdle, 0); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    gl.bindVertexArray(net.mesh.vao); gl.drawArrays(gl.TRIANGLES, 0, net.mesh.n); gl.useProgram(meshProg.p);
  }
  function drawThreads(proj, view, model, fog, eye, time) {
    if (!(rich.kind === 'network' || rich.kind === 'graph') || !net.threads || !net.threads.n || net.job && net.front < 0) return;
    const u = threadProg.u; gl.useProgram(threadProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, model); gl.uniform4fv(u.uFog, fog); gl.uniform3fv(u.uEye, eye); gl.uniform1f(u.uTime, time); gl.uniform1f(u.uFront, net.front); gl.uniform1f(u.uIdle, 0); gl.uniform1f(u.uInk, S.lightTheme ? 1 : 0);
    gl.disable(gl.BLEND); gl.bindVertexArray(net.threads.vao); gl.drawArrays(gl.TRIANGLES, 0, net.threads.n); gl.enable(gl.BLEND);
  }
  const netAt = () => Math.max(-1, Math.min(net.n, Math.floor(net.front + 0.15)));
  // What is happening at the place the signal has reached, with its number running up.
  function drawNetSay(proj, view) {
    if (!netOn() || S.mode === '2d' || inside.on || S.menuOpen || journey.on || !net.b || !net.stages.length || net.front < -0.95) return; const now = performance.now(), i = netAt(), b = net.b, c = b.c || [0, 0, 0], done = i >= net.n;
    if (now - net.sayAt > 90 || net.sayI !== i) {
      net.sayAt = now; net.sayI = i; const t = Math.max(0, Math.min(1, (net.front + 0.15 - i) * 1.3)), up = t * t * (3 - 2 * t);
      if (i < 0) net.say = [T('What goes in'), net.words || '●']; else if (done) { const p = net.best && (net.best.v || [0])[0]; net.say = net.best ? [T('Answer'), String(net.best.l || '').replace(/\s*\d+%$/, '') + '   ' + Math.round(100 * p * up) + '%'] : S.state.kind && net.stages.some((s) => s.op === 'ConvTranspose') ? [T('Answer'), T('The picture, drawn again')] : ((r, z) => (r ? [T('Answer'), r[0].trim()] : [z.say, net.n + ' / ' + net.n + '   ' + (z.name || z.op)]))(/[^·(]*\d+\/\d+/.exec(S.title || ''), net.stages[net.n - 1]); } else { const s = net.stages[i]; net.say = [s.say, (i + 1) + ' / ' + net.n + '   ' + (s.name || s.op) + (s.top == null ? '' : '   ' + (s.top * up).toFixed(2))]; }
    }
    if (net.words && net.wordsAt && rich.kind === 'network') drawTag(proj, view, 'netin', T('What goes in'), net.words, '#5fd6c8', net.wordsAt, 0.05);
    if (S.session && !inside.on) return;   // the card beside it says it
    drawTag(proj, view, 'net', net.say[0], net.say[1], done ? '#ffd479' : '#7de3ff', [c[0], b.hi + (rich.kind === 'graph' ? 0.42 : 0.2) / place.scale, c[2]], 0.085);
  }
  // What each colour stands for, on a small card beside the thing itself.
  const css = (c) => 'rgb(' + c.map((v) => Math.round(255 * Math.max(0, Math.min(1, v)))).join(',') + ')';
  const hotColour = () => { for (const n of S.nodes.values()) if (n.k === 'unit' && !n.local && n.c !== rich.base) return atWork(n); return [0.08, 0.88, 1.0]; };
  function keyRows() {
    if (rich.kind === 'network') return [[WARM.slice(1).map(css).join('|'), T('Above zero: the brighter, the stronger')], [COOL.slice(1).map(css).join('|'), T('Below zero')], ['#ffffff', T('The signal on its way')], [css(GOLD), T('The most likely answer')]];
    if (rich.kind === 'graph') return [[[...new Set([...S.nodes.values()].filter((n) => /^n\d+$/.test(n.id) && n.c !== '#ff4646').map((n) => css(calm(hex(n.c)))))].slice(0, 5).join('|'), T('Same colour: same group')], [css(calm(hex('#ff4646'))), T('Wrong answer')], ['#ffffff', T('The signal on its way')]];
    if (rich.kind === 'molecule') return [[TIDE.map(css).join('|'), T('From the start of the chain to its end')], ['#909090', T('Carbon')], [css(calm(hex('#ff3030'))), T('Oxygen')], [css(calm(hex('#3a62ff'))), T('Nitrogen')], ['#ffd479', T('The strongest contacts')], ['#8fc4e8,#e8d9a0', T('The ground: what changing each amino acid does')]];
    if (rich.kind === 'algorithm') return [[css(TIDE[0]), T('Small value')], [css(TIDE[4]), T('Large value')], [css(hotColour()), T('Being worked on now')]];
    if (rich.kind === 'life') { const c = {}; for (const n of S.nodes.values()) if (n.k === 'base' && /^[ACGTU]$/.test(n.l || '')) c[n.l] = css(calm(hex(n.c))); return Object.keys(c).length ? [...Object.keys(c).sort().map((k) => [c[k], { A: T('A: adenine'), C: T('C: cytosine'), G: T('G: guanine'), T: T('T: thymine'), U: T('U: uracil, in RNA') }[k]])] : null; }
    if (rich.kind === 'data') return null;   // its signs and boards say it
    if (hall.on) return [['#96beff', T('Your words')], ['#ffd479', T('The words the model writes')], ['#59b8ff,#b88fff', T('Brighter: working harder here')]];
    return null;
  }
  const keyCard = { cv: null, tex: null, key: '', h: 1 };
  function drawKey(proj, view) {
    const h = S.lastHeadPose; if (!h || inLobby() || S.mode === '2d' || inside.on || S.menuOpen || journey.on || focus.stack.length || !S.nodes.size) return; const rows = keyRows(); if (!rows) return;
    if (!keyCard.cv) { keyCard.cv = document.createElement('canvas'); keyCard.cv.width = 768; keyCard.cv.height = 512; keyCard.tex = gl.createTexture(); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, keyCard.tex); const key = JSON.stringify(rows);
    if (key !== keyCard.key) {
      keyCard.key = key; const c = keyCard.cv.getContext('2d'), title = T('What the colours mean'), rtl = /[\u0590-\u08ff]/.test(title), H = 92 + rows.length * 66; c.clearRect(0, 0, 768, 512); c.beginPath(); c.roundRect(4, 4, 760, H, 26); c.fillStyle = 'rgba(12,20,38,0.88)'; c.fill(); c.strokeStyle = 'rgba(140,180,235,0.45)'; c.lineWidth = 3; c.stroke();
      c.textBaseline = 'middle'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = rtl ? 'right' : 'left'; const X = (x) => (rtl ? 768 - x : x); c.font = '700 34px system-ui, sans-serif'; c.fillStyle = '#ffd479'; c.fillText(title, X(32), 48, 700);
      rows.forEach(([col, text], i) => { const y = 112 + i * 66, L = col.split(/[|]|,(?=#)/), x = rtl ? 768 - 32 - 72 : 32; let f = L[0]; if (L.length > 1) { f = c.createLinearGradient(x, 0, x + 72, 0); L.forEach((q, k) => f.addColorStop(k / (L.length - 1), q)); } c.fillStyle = f; c.beginPath(); c.roundRect(x, y - 19, 72, 38, 12); c.fill(); c.fillStyle = '#eef4ff'; c.font = '600 31px system-ui, sans-serif'; c.fillText(text, X(124), y, 616); });
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, keyCard.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    // To the left of the thing as you see it, turned to you.
    const m = toModel(); if (!m) return; const s = [m.dir[2], 0, -m.dir[0]], away = Math.max(0.7, m.far), q = away * 0.15, b = modelBox(), top = place.pos[1] + b.hi * place.scale, wide = m.r > 0.6 * away || rich.kind === 'network';
    // Beside a narrow thing; over the near end of one that fills the view.
    const far = wide ? m.r * 0.72 : m.r + q * 1.5 + 0.08, p = [m.c[0] + s[0] * far, wide ? Math.min(h.p[1] + 0.9 * away, Math.max(h.p[1] + 0.1, top + q * 0.7 + (net.wordsAt && rich.kind === 'network' ? 0.16 : 0))) : h.p[1] + 0.05, m.c[2] + s[2] * far], f = norm([h.p[0] - p[0], 0, h.p[2] - p[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, p); gl.uniform3fv(quadProg.u.uU, [f[2] * q * 1.5, 0, -f[0] * q * 1.5]); gl.uniform3fv(quadProg.u.uV, [0, q, 0]); gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  // The run itself, in words, to the right of the model: what went in, what came out, and whether it
  // is still at work.
  const runCard = { cv: null, tex: null, key: '', at: 0 };
  function drawRun(proj, view) {
    const h = S.lastHeadPose, m = !h || !hall.on && !netOn() || !S.session || inLobby() || inside.on || S.menuOpen || journey.on || focus.stack.length ? null : toModel(), N = netOn(); if (!m || !(N ? net.stages.length : hall.ang.size)) return;
    if (!runCard.cv) { runCard.cv = document.createElement('canvas'); runCard.cv.width = 768; runCard.cv.height = 512; runCard.tex = gl.createTexture(); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, runCard.tex); const now = performance.now();
    if (!runCard.key || now - runCard.at > 200) {
      let inp = '', out = '', wrote = 0; for (const i of hall.ang.keys()) { const n = S.nodes.get('t' + i); if (!n || n.c !== '#96beff' && i > hall.stage) continue; if (n.c === '#96beff') inp += n.l || ''; else { out += n.l || ''; wrote++; } }
      const words = [...hall.ang.keys()], first = words.findIndex((t) => (S.nodes.get('t' + t) || {}).c !== '#96beff'), all = N ? net.n + 1 : first < 0 ? 1 : words.length - first, at = N ? Math.max(0, Math.min(all, Math.floor(net.front + 1.15))) : Math.max(0, Math.min(all, words.indexOf(hall.stage) - first + 1)), done = N ? net.front >= net.n : !S.state.busy && at >= all;
      const best = N ? answers().slice(0, 3) : [], pic = N && inputKind() === 'draw' && S.nodes.get('I0'); if (N) { out = done ? '' : ''; wrote = done ? 1 : 0; }
      const q = N ? net.words : S.lastPrompt || asked(inp), busy = !!S.state.busy || !done && S.play, key = [q, out, busy, S.lang, at, all, done, best.join(), pic ? pic.v[200] + ':' + pic.v[90] + ':' + net.key : ''].join('|'); runCard.at = now;
      if (key !== runCard.key) {
        runCard.key = key; const c = runCard.cv.getContext('2d'), rtl = document.documentElement.dir === 'rtl', X = rtl ? 736 : 32; c.clearRect(0, 0, 768, 512); c.beginPath(); c.roundRect(4, 4, 760, 504, 26); c.fillStyle = 'rgba(12,20,38,0.92)'; c.fill(); c.strokeStyle = busy ? '#7de3a0' : 'rgba(140,180,235,0.45)'; c.lineWidth = 3; c.stroke();
        c.textBaseline = 'middle'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = rtl ? 'right' : 'left';
        // The beginning of the question, the end of the answer.
        const lines = (t, most, end) => { const L = ['']; for (const w of t.replace(/[↵\n]+/g, ' ').split(/\s+/)) { const k = L.length - 1; if (L[k] && c.measureText(L[k] + ' ' + w).width > 700) L.push(w); else L[k] = L[k] ? L[k] + ' ' + w : w; } if (L.length <= most) return L; if (end) { const o = L.slice(-most); o[0] = '… ' + o[0]; return o; } const o = L.slice(0, most); o[most - 1] += ' …'; return o; };
        c.font = '700 30px system-ui, sans-serif'; c.fillStyle = '#7db4ff'; c.fillText('→ ' + T('What goes in'), X, 44, 700); c.font = '500 30px system-ui, sans-serif'; c.fillStyle = '#eef4ff'; lines(q, 3).forEach((t, i) => c.fillText(t, X, 88 + i * 38, 704)); if (pic && pic.g) { const [R, C] = pic.g, u = 128 / Math.max(R, C), z = pic.v.reduce((a, b) => Math.max(a, Math.abs(b)), 1e-9), x0 = rtl ? 608 : 32; c.fillStyle = '#05080f'; c.fillRect(x0, 66, u * C, u * R); for (let i = 0; i < R * C; i++) { const v = Math.max(0, pic.v[i] / z); if (v > 0.04) { c.fillStyle = 'rgba(255,240,205,' + v + ')'; c.fillRect(x0 + (i % C) * u, 66 + Math.floor(i / C) * u, u + 0.4, u + 0.4); } } }
        c.font = '700 30px system-ui, sans-serif'; c.fillStyle = '#ffd479'; c.fillText('← ' + T('Answer'), X, 220, 700); c.font = '600 31px system-ui, sans-serif'; c.fillStyle = '#fff'; if (N) { if (!done) { c.fillStyle = '#9fb4cc'; const z = net.stages[Math.max(0, Math.min(net.n - 1, at - 1))]; c.fillText('… ' + (at ? z.name || z.op : T('What goes in')), X, 268, 704); if (at) { c.fillStyle = '#eef4ff'; c.font = '500 27px system-ui, sans-serif'; lines(z.say || '', 2).forEach((t, i) => c.fillText(t, X, 312 + i * 36, 704)); } }
        else if (!best.length) { c.fillStyle = '#fff'; c.fillText(((/ · ([^·(]+ \d+%) \(/.exec(S.title || '') || [])[1] || (/[^·(]*\d+\/\d+/.exec(S.title || '') || [])[0] || T('The picture, drawn again')).trim(), X, 268, 704); } else best.forEach(([name, p], i) => { const y = 246 + i * 50; c.fillStyle = 'rgba(120,150,200,0.16)'; c.beginPath(); c.roundRect(32, y, 704, 43, 10); c.fill(); c.fillStyle = i ? 'rgba(110,150,215,0.7)' : '#d99a12'; c.beginPath(); c.roundRect(32, y, Math.max(14, 704 * p), 43, 10); c.fill(); c.fillStyle = '#fff'; c.font = (i ? '600 27px' : '800 33px') + ' system-ui, sans-serif'; c.textAlign = 'left'; c.fillText(name, 48, y + 23, 520); c.textAlign = 'right'; c.fillText(Math.round(p * 100) + '%', 724, y + 23); c.textAlign = rtl ? 'right' : 'left'; }); }
        else lines(out.trim() + (busy ? ' ▍' : ''), 4, true).forEach((t, i) => c.fillText(t, X, 264 + i * 39, 704));
        // How far it is: one bar from the question to the answer.
        c.fillStyle = 'rgba(140,170,215,0.25)'; c.beginPath(); c.roundRect(32, 428, 590, 14, 7); c.fill(); c.fillStyle = done ? '#ffd479' : '#7de3a0'; c.beginPath(); c.roundRect(32, 428, Math.max(14, 590 * at / Math.max(1, all)), 14, 7); c.fill(); c.font = '700 25px system-ui, sans-serif'; c.textAlign = 'right'; c.fillText(at + ' / ' + all, 736, 436, 104); c.textAlign = rtl ? 'right' : 'left';
        c.font = '600 24px system-ui, sans-serif'; c.fillStyle = busy ? '#7de3a0' : '#9fb4cc'; c.fillText((busy ? '● ' + T('Running') : wrote ? '✓ ' + T('Done') : '○ ' + T('Ready')) + ' · ' + T('Computed for real on your computer'), X, 480, 704);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, runCard.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      }
    }
    const w = Math.max(0.7, m.far), q = w * 0.2, side = N ? Math.max(0.2, m.r - q * 1.5) : m.r + q * 1.5 + 0.06, p = [m.c[0] - m.dir[2] * side, N ? Math.max(h.p[1] + 0.1, place.pos[1] + net.b.hi * place.scale + q + 0.12) : h.p[1] + 0.04, m.c[2] + m.dir[0] * side], f = norm([h.p[0] - p[0], 0, h.p[2] - p[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, p); gl.uniform3fv(quadProg.u.uU, [f[2] * q * 1.5, 0, -f[0] * q * 1.5]); gl.uniform3fv(quadProg.u.uV, [0, q, 0]); gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  // The entrance: four doors, each to a world of its own. Inside a world there is only that world;
  // Home brings you back to the doors.
  const PLACES = [['Live', 'AI models', -48, '#7db4ff'], ['Algorithms', 'Algorithms', -16, '#ffb454'], ['Datasets 3-D', 'Datasets', 16, '#5fd6a8'], ['Bioinformatics', 'Bioinformatics', 48, '#ff8fb1']], AWAY = 3.4;
  const exhibits = new Map(), asked3d = new Set(), lobby = { on: false };
  // Networks that are not language models have their live view under another name.
  const modelView = () => { const v = S.state.views || []; return v.includes('Live network') && !v.includes('Live') ? 'Live network' : 'Live'; };
  const worldOf = (v) => (v === 'Live network' ? 'Live' : PLACES.some((x) => x[0] === v) ? v : null), viewOf = (w) => (w === 'Live' ? modelView() : w), isHere = (w) => (worldOf(S.state.view) || S.state.view) === w;
  const inLobby = () => !!S.session && lobby.on;
  const placeDir = (v) => { const q = PLACES.find((x) => x[0] === worldOf(v)); if (!q) return null; const a = q[2] * Math.PI / 180; return [Math.sin(a), 0, -Math.cos(a)]; };
  // The 3-D world is a way to walk: in VR one stands at its entrance, also when it was open already.
  function walkIn() { if (S.session && S.mode === 'immersive-vr' && S.style === 'world' && !inside.on && !hall.on) { room.kind = roomKind(); if (room.kind) roomWalk(null); } }
  function goPlace(v) {
    const trip = S.trip = (S.trip || 0) + 1;
    if (inside.on) popOut();
    lobby.on = false; S.menuOpen = false; S.play = true; dock.c = null; dock.key = ''; blinkNow();
    if (isHere(v)) recenterXR(); else { openRoom(viewOf(v), true); if (S.lastHeadPose) rigTo(0, 0, [0, 0, -1]); }
    setTimeout(() => arrive(v, 0, trip), 900);
  }
  function goHome() {
    if (!S.session) return; S.trip = (S.trip || 0) + 1; keepSpot(); if (inside.on) popOut('lost');
    showDoor(); lobby.on = true; S.play = false; S.menuOpen = false; S.vtab = 'quick'; air.v = [0, 0, 0]; dock.c = null; dock.key = ''; blinkNow(); if (S.lastHeadPose) rigTo(0, 0, [0, 0, -1]);
  }
  function openPicks() { picks.at = ''; picks.page = 0; picks.list.models = null; S.vtab = 'pick'; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // What the door of the world you are in shows: what is open in it now.
  function showDoor() { const w = worldOf(S.state.view); if (w && S.nodes.size) try { putExhibit(w, exhibitOf([...S.nodes.values()], w)); } catch (e) { console.error('exhibit:', e); } }
  // Nothing there yet: start it (a run, a sample), so a place is never empty.
  // Only for the last place you chose: a slow one never pulls you back out of the next.
  function arrive(v, n, trip = S.trip) {
    if (trip !== S.trip || !S.session || lobby.on || n > 12) return; if (!isHere(v)) { if (n % 2 === 0) openRoom(viewOf(v), true); setTimeout(() => arrive(v, n + 1, trip), 400); return; }
    if (v === 'Live') liveFirst(); else if (v === 'Algorithms' && viewAction('run') && !S.timeline) viewCall('run', { play: false });
    else if (v === 'Bioinformatics' && viewAction('run') && !S.bioRan) { S.bioRan = true; ask(viewAction('run').name, {}, () => {}); }
    else if (v === 'Datasets 3-D' && viewAction('sample') && ![...S.nodes.values()].some((x) => x.k === 'point')) viewCall('sample', {});
  }
  // (Never in the way of the scene that is arriving.)
  function keepExhibit(next) { if (S.source && next !== undefined && next !== S.source) showDoor(); }
  function askExhibits() { for (const [v] of PLACES) if (!exhibits.has(v) && !asked3d.has(v)) { if (isHere(v)) { showDoor(); if (exhibits.has(v)) return; continue; } asked3d.add(v); ask('views.scene', { view: viewOf(v) }, (r) => { if (!exhibits.has(v)) exhibits.set(v, (r && r.scene && exhibitOf(r.scene.nodes || [], v)) || (v === 'Live' ? brain || (brain = mind()) : [figure(v, [])])); }); return; } }
  // A small still copy: its parts as plain bodies, at most seven hundred of them.
  function surfaceVao(d) { const vao = gl.createVertexArray(), b = gl.createBuffer(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); for (const [l, z, o] of [[0, 3, 0], [1, 3, 12], [2, 4, 24]]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, z, gl.FLOAT, false, 40, o); } gl.bindVertexArray(null); return { vao, ib: b, n: d.length / 10, sheet: true }; }
  // An exhibit that makes way for another gives its memory back; the brain is built once.
  let brain = null;
  function putExhibit(w, x) { const old = exhibits.get(w); if (old === x) return; if (old && old !== brain) for (const m of old) { gl.deleteVertexArray(m.vao); for (const b of [m.ib, m.vb]) if (b) gl.deleteBuffer(b); } exhibits.set(w, x); }
  let helix = null;   // always the same shape: worked out once
  function figure(v, pts) {
    if (v === 'Bioinformatics' && helix) { const x = surfaceVao(helix); x.fit = M.ident(); return x; }
    const B = solid(), ring = (r, y, w, c, g, tilt = 0, n = 64) => { const P = []; for (let i = 0; i <= n; i++) { const a = i / n * TAU, p = [r * Math.cos(a), 0, r * Math.sin(a)]; P.push([p[0], y + p[2] * Math.sin(tilt), p[2] * Math.cos(tilt)]); } for (let i = 0; i < n; i++) B.rod(P[i], P[i + 1], w, c, g, 6); };
    const drum = (r, y0, y1, c, g) => { const R = (y, q, up) => { const o = { p: [], n: [], c, g }; for (let i = 0; i < 40; i++) { const a = -i / 40 * TAU; o.p.push([q * Math.cos(a), y, q * Math.sin(a)]); o.n.push(up ? [0, up, 0] : [Math.cos(a), 0, Math.sin(a)]); } return o; }; B.sweep([R(y0, r), R(y1, r)]); B.sweep([R(y1, r, 1), R(y1, 0.001, 1)]); };
    const tint = hex((PLACES.find((x) => x[0] === v) || [])[3]);
    if (v[0] === '/') {
      // The stand: from the floor up to the thing it carries, all on one axis.
      const c = hex(v.slice(1)), dark = [0.11, 0.16, 0.28], lathe = (P) => { const R = P.map(([r, y], k) => { const a = P[Math.max(0, k - 1)], b = P[Math.min(P.length - 1, k + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, o = { p: [], n: [], c: dark, g: -1 }; for (let i = 0; i < 48; i++) { const t = -i / 48 * TAU; o.p.push([r * Math.cos(t), y, r * Math.sin(t)]); o.n.push([Math.cos(t) * (b[1] - a[1]) / l, -(b[0] - a[0]) / l, Math.sin(t) * (b[1] - a[1]) / l]); } return o; }); B.sweep(R); };
      lathe([[0.46, 0], [0.46, 0.035], [0.44, 0.05], [0.24, 0.065], [0.13, 0.11], [0.09, 0.20], [0.09, 0.30], [0.14, 0.38], [0.28, 0.43], [0.40, 0.45], [0.40, 0.475], [0.385, 0.485], [0.001, 0.485]]);
      const q = c.map((x) => x ** 1.9); ring(0.60, 0.012, 0.007, q, 0.7, 0, 96); ring(0.46, 0.04, 0.006, q, 0.7); ring(0.095, 0.25, 0.005, q, 0.7); ring(0.40, 0.465, 0.007, q, 0.8); ring(0.30, 0.487, 0.003, q, 0.4);
    }
    if (v === 'Bioinformatics') {
      // The double helix: two backbones and the base pairs between them.
      const pair = [[[0.95, 0.35, 0.40], [0.30, 0.70, 0.98]], [[0.98, 0.78, 0.28], [0.40, 0.88, 0.55]]], at = (t, s) => { const a = t * TAU * 2.1 + s * 2.4; return [0.21 * Math.cos(a), -0.65 + 1.21 * t, 0.21 * Math.sin(a)]; };
      for (const s of [0, 1]) for (let i = 0; i < 150; i++) B.rod(at(i / 150, s), at((i + 1) / 150, s), 0.024, s ? [0.98, 0.52, 0.68] : [0.62, 0.50, 0.98], 0.22, 9);
      for (let i = 1; i < 23; i++) { const a = at(i / 23, 0), b = at(i / 23, 1), m = a.map((x, k) => (x + b[k]) / 2), [p, q] = pair[(i * 7 + (i >> 1)) % 2], sw = (i * 5) % 3 === 0; B.rod(a, m, 0.013, sw ? q : p, 0.5, 7); B.rod(m, b, 0.013, sw ? p : q, 0.5, 7); }
    } else if (v === 'Datasets 3-D') {
      // A small galaxy of the rows themselves: threads to the nearest, orbits round the groups.
      for (const p of pts) { const near = pts.filter((q) => q !== p).map((q) => [len(sub(q.p, p.p)), q]).sort((a, b) => a[0] - b[0]).slice(0, 2); for (const [, q] of near) B.rod(p.p, q.p, 0.0035, mix3(p.c, q.c, 0.5), 0.7, 5); }
      const cols = [...new Map(pts.map((p) => [p.c.join(), p.c])).values()].slice(0, 5); cols.forEach((c, i) => ring(0.62 - i * 0.035, 0, 0.0045, c, 1.2, -0.5 + i * 0.33)); B.rod([0, -0.66, 0], [0, -0.50, 0], 0.01, tint, 0.8);
    }
    const d = B.done(); if (v === 'Bioinformatics') helix = d; const x = surfaceVao(d); x.fit = M.ident(); return x;
  }
  // The Models door: a mind, one half grown and one half built. The left is folded like a cortex; the
  // right is the same shape made of units and links, with signals running along them.
  function mind() {
    const B = solid(), Y = 0.02, lobe = (d) => { const e = d[1] < 0 ? 0.80 + 0.10 * Math.max(0, -d[2]) : 1, t = 1 + 0.07 * d[2] * d[1]; return [d[0] * 0.285, Y + d[1] * 0.335 * e * t, d[2] * 0.43 * (1 - 0.06 * d[1])]; };
    const fold = (q) => { const x = q[0] * 25, y = q[1] * 25, z = q[2] * 25, a = x + 1.3 * Math.sin(y * 0.55 + 1.7) + 0.8 * Math.sin(z * 0.8), b = y + 1.3 * Math.sin(z * 0.50 + 0.6) + 0.8 * Math.sin(x * 0.7 + 2), c = z + 1.3 * Math.sin(x * 0.6 + 2.9) + 0.8 * Math.sin(y * 0.75 + 1); return Math.min(1, Math.sqrt(Math.abs(Math.sin(a) * Math.cos(b) + Math.sin(b) * Math.cos(c) + Math.sin(c) * Math.cos(a))) * 1.05); };
    const skin = (u, w) => { const a = w * Math.PI, d = [-Math.sin(u * Math.PI) * Math.sin(a), Math.cos(u * Math.PI), Math.sin(u * Math.PI) * Math.cos(a)], q = lobe(d), f = fold(q), k = 0.865 + 0.135 * f; return [[q[0] * k - 0.012, Y + (q[1] - Y) * k, q[2] * k], f, d]; };
    const U = 150, W = 130, e = 0.002, rings = []; for (let i = 0; i <= U; i++) rings.push(Array.from({ length: W + 1 }, (_, k) => { const u = 0.002 + 0.996 * i / U, w = k / W, [p, f, d] = skin(u, w), a = skin(u + e, w)[0], b = skin(u - e, w)[0], c = skin(u, w + e)[0], g = skin(u, w - e)[0]; let n = norm(cross(sub(a, b), sub(c, g))); if (dot(n, d) < 0) n = n.map((x) => -x); const hue = spectrum(0.12 + 0.86 * (0.5 + 0.5 * d[2] * 0.8 + 0.12 * d[1])); return [p, n, mix3(hue.map((x, z) => x * [0.16, 0.10, 0.34][z]), hue, f * f)]; }));
    const T3 = (a, b, c) => { for (const q of [a, b, c]) B.point(q[0], q[1], q[2], 0.10); };
    for (let i = 0; i < U; i++) for (let k = 0; k < W; k++) { const a = rings[i][k], b = rings[i + 1][k], c = rings[i + 1][k + 1], d = rings[i][k + 1]; T3(a, b, c); T3(a, c, d); }
    // The cut between the halves, closed.
    for (let i = 0; i < U; i++) { const f = [1, 0, 0], col = [0.16, 0.05, 0.30], A = rings[i][0][0], C = rings[i + 1][0][0], D = rings[i + 1][W][0], E = rings[i][W][0]; T3([A, f, col], [C, f, col], [D, f, col]); T3([A, f, col], [D, f, col], [E, f, col]); }
    const N = [], R = (i) => { const x = Math.sin(i * 91.7 + 4.3) * 43758.5453; return x - Math.floor(x); }, cool = (z) => mix3([0.10, 0.36, 1.0], [0.18, 0.95, 0.98], z);
    for (let i = 0; i < 150; i++) { const y = 1 - (i + 0.5) / 75, a = i * 2.39996, r = Math.sqrt(1 - y * y), d = [r * Math.cos(a), y, r * Math.sin(a)]; if (d[0] < 0.02) continue; const q = lobe(d); N.push([q[0] + 0.02, q[1], q[2]]); }
    for (let i = 0; i < 26; i++) { const q = lobe([0.12 + R(i) * 0.5, R(i + 40) * 1.1 - 0.55, R(i + 80) * 1.2 - 0.6]); N.push(q); }
    const L = []; N.forEach((p, i) => { N.map((q, k) => [len(sub(p, q)), k]).filter((x) => x[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, 4).forEach(([, k]) => { if (!L.some((l) => l[0] === k && l[1] === i)) L.push([i, k]); }); });
    const hue = (p) => cool(Math.max(0, Math.min(1, 0.5 + p[2] * 1.1 + p[1] * 0.4))); for (const [a, b] of L) B.rod(N[a], N[b], 0.0032, hue(N[a]), 0.55, 6, hue(N[b]));
    // The stem both halves stand on.
    const stem = []; for (let i = 0; i <= 14; i++) { const t = i / 14, r = 0.052 * (1 - t) ** 1.5 + 0.009, o = { p: [], n: [], c: mix3([0.62, 0.16, 0.72], [0.16, 0.42, 0.95], t), g: 0.12 }; for (let k = 0; k < 24; k++) { const a = -k / 24 * TAU; o.p.push([r * Math.cos(a), -0.20 - 0.24 * t, r * Math.sin(a) - 0.05 * (1 - t) ** 2]); o.n.push([Math.cos(a), 0, Math.sin(a)]); } stem.push(o); } B.sweep(stem); B.rod([0, -0.665, 0], [0, -0.43, 0], 0.009, [0.16, 0.42, 0.95], 0.4, 12);
    const x = surfaceVao(B.done()); x.fit = M.ident();
    const row = (p, r, c, g) => [...p, r, r, r, ...c, g, ...p, r, r, r, 0], inst = (d, how) => { const m = meshVao(icosphere(1)); gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), how); m.n = d.length / 17; return m; };
    const units = inst(N.flatMap((p, i) => row(p, 0.010 + 0.008 * R(i + 7), hue(p), 1.0)), gl.STATIC_DRAW), runs = 46, buf = new Float32Array(runs * 17), sparks = inst(buf, gl.DYNAMIC_DRAW), next = N.map((_, i) => L.filter((l) => l.includes(i)).map((l) => (l[0] === i ? l[1] : l[0])));
    // Each spark walks from unit to unit along the links.
    const go = Array.from({ length: runs }, (_, i) => { const a = Math.floor(R(i + 200) * N.length); return { a, b: next[a][0], t: R(i + 300), v: 1.1 + R(i + 400) }; }); let was = 0;
    sparks.step = (time) => { const dt = Math.min(0.05, Math.max(0, time - was)); if (time === was) return; was = time; go.forEach((s, i) => { s.t += dt * s.v; if (s.t >= 1) { const c = next[s.b].filter((k) => k !== s.a); s.t = 0; [s.a, s.b] = [s.b, c.length ? c[Math.floor(Math.random() * c.length)] : s.a]; } buf.set(row(N[s.a].map((v, k) => v + (N[s.b][k] - v) * s.t), 0.0095, [1.0, 0.80, 0.30], 1.6), i * 17); }); gl.bindBuffer(gl.ARRAY_BUFFER, sparks.ib); gl.bufferSubData(gl.ARRAY_BUFFER, 0, buf); };
    return [x, units, sparks];
  }
  function exhibitOf(nodes, v) {
    if (v === 'Live') return brain || (brain = mind());
    const all = new Map(nodes.map((n) => [n.id, n])), mol = all.has('ca0') && whole(cartoon(all, null)), algo = !mol && nodes.some((n) => n.k === 'unit' && n.b);
    if (mol) nodes = nodes.filter((n) => n.k === 'residue');
    const use = nodes.filter((n) => n.p && !/^(star|panel|portal|cloud|field|terrain|dots|label|estar|char|merge|traj)$/.test(n.k) && (n.b || n.s)), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; if (!use.length) return null;
    for (const n of use) for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
    const c = lo.map((v, i) => (v + hi[i]) / 2), k = Math.min(1.1 / Math.max(0.05, hi[1] - lo[1]), 1.1 / Math.max(0.05, hi[0] - lo[0], hi[2] - lo[2])), rest = use.filter((n) => !n.ring), step = Math.max(1, rest.length / 650), out = { ring: [], box: [], ball: [] };
    const base = algo ? ([...use.reduce((m, n) => m.set(n.c, (m.get(n.c) || 0) + 1), new Map())].sort((a, b) => b[1] - a[1])[0] || [''])[0] : '', tall = Math.max(1e-6, ...use.map((n) => (n.b ? n.b[1] : 0)));
    const put = (n) => { const q = n.p.map((v, i) => (v - c[i]) * k + (algo && i === 1 ? (hi[1] - lo[1]) / 2 * k - 0.655 : 0)), z = (n.b || [n.s, n.s, n.s]).map((v) => v * k), col = algo && n.b && n.c === base ? aurora(n.b[1] / tall) : hex(n.c); (n.ring ? out.ring : n.b ? out.box : out.ball).push(...q, ...z, ...col, n.ring ? 0.5 : 1.15, ...q, ...z, 0); };
    const row = algo ? use.filter((n) => n.b && n.k === 'unit').sort((a, b) => a.p[0] - b.p[0]) : [];
    if (row.length > 3 && row.length <= 40 && hi[2] - lo[2] < 0.35 * (hi[0] - lo[0])) {
      // Values in a line: in a circle here, so they fill their stand from every side.
      const w = Math.min(0.05, Math.PI * 0.27 / row.length * 0.78); row.forEach((n, i) => { const a = i / row.length * TAU, h = 0.03 + 0.36 * n.b[1] / tall, q = [0.27 * Math.sin(a), h - 0.66, 0.27 * Math.cos(a)], z = [w, h, w]; out.box.push(...q, ...z, ...(n.c === base ? aurora(n.b[1] / tall) : hex(n.c)), 1.15, ...q, ...z, 0); });
      return [figure(v, []), Object.assign(meshVao(pillarMesh()), { n: row.length, rows: out.box })].map((m) => { if (m.rows) { gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.rows), gl.STATIC_DRAW); } return m; });
    }
    use.filter((n) => n.ring).forEach(put); for (let i = 0; i < rest.length; i += step) put(rest[Math.floor(i)]);
    
    if (mol) return [figure(v, [])];
    const mk = (geo, d) => { if (!d.length) return null; const m = meshVao(geo); gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), gl.STATIC_DRAW); m.n = d.length / 17; return m; };
    const dots = v === 'Datasets 3-D' ? rest.filter((n) => n.k === 'point').slice(0, 220).map((n) => ({ p: n.p.map((z, i) => (z - c[i]) * k * 0.9), c: hex(n.c) })) : []; if (dots.length) { out.ball = []; for (const d of dots) out.ball.push(...d.p, 0.026, 0.026, 0.026, ...d.c, 1.35, ...d.p, 0.026, 0.026, 0.026, 0); }
    return [figure(v, dots), mk(ringMesh(), out.ring), mk(algo ? pillarMesh() : cubeFlat(), out.box), mk(icosphere(1), out.ball)].filter(Boolean);
  }
  const placesOn = () => inLobby() && !ar.placing, stands = new Map();
  // The live one stands right before you; you are in the middle of the others.
  const placeAt = (v) => placeDir(v).map((x) => x * (S.mode === 'immersive-ar' ? 2.4 : AWAY));
  function drawPlaces(proj, view, time) {
    if (!placesOn()) return;
    gl.useProgram(meshProg.p); gl.uniform1i(meshProg.u.uHi, -1); gl.uniform1i(meshProg.u.uSel, -1); gl.uniform1f(meshProg.u.uMorph, 1); gl.uniform1f(meshProg.u.uWave, -99);
    const sheet = (m, at) => { const u = surfProg.u, e = S.lastHeadPose; gl.useProgram(surfProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, M.mul(at, m.fit)); gl.uniform1f(u.uSwell, 0); gl.uniform1f(u.uTone, 1); gl.uniform4fv(u.uFog, [0, 0, 0, 500]); gl.uniform3fv(u.uEye, e ? e.p : [0, 1.6, 0]); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]); gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.n); gl.useProgram(meshProg.p); };
    for (const [v, , , c] of PLACES) {
      const p = placeAt(v), stand = stands.get(v) || stands.set(v, figure('/' + c, [])).get(v); sheet(stand, M.trs(p, 0, 1));
      const x = exhibits.get(v); if (!x) continue;
      // It stands on its stand: turning, never drifting off it; the mind keeps both halves in view. Pointed at, it grows from its foot.
      const k = S.placeHover === v ? 1.1 : 1, at = M.trs([p[0], 0.485 + 0.665 * k, p[2]], v === 'Live' ? Math.atan2(-p[0], -p[2]) + 0.75 * Math.sin(time * 0.3) : time * 0.12, k); gl.uniformMatrix4fv(meshProg.u.uModel, false, at);
      for (const m of x) { if (m.sheet) { sheet(m, at); continue; } if (m.step) m.step(time); gl.bindVertexArray(m.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, m.count, m.n); }
    }
    const says = { Live: T('Different kinds of models: see how each one thinks'), Algorithms: T('Watch each step as it happens'), 'Datasets 3-D': T('Every row is a point you can hold'), Bioinformatics: T('DNA, RNA and proteins at work, letter by letter') };
    for (const [v, name, , c] of PLACES) { const p = placeAt(v); drawTag(proj, view, 'at:' + v, S.placeHover === v ? '▶  ' + T('Go in') : ' ', T(name), c, [p[0], 2.02, p[2]], 0.15, true); drawTag(proj, view, 'say:' + v, ' ', says[v], c, [p[0], 1.87, p[2]], 0.07, true); }
  }
  // The place a beam points at.
  function pickPlace(o, d) {
    if (!placesOn()) return null; let best = null, near = 1e9;
    for (const [v] of PLACES) { const p = placeAt(v), a = [p[0] - o[0], 0, p[2] - o[2]], q = [d[0], 0, d[2]], l = len(q); if (l < 0.05) continue; const t = dot(a, q) / l / l, y = o[1] + d[1] * t, off = Math.hypot(a[0] - q[0] * t, a[2] - q[2] * t); if (t > 0 && t < near && off < 0.62 && y > -0.1 && y < 2.2) { near = t; best = v; } }
    return best && { place: best, t: near };
  }
  // Start here: the app's lessons, drawn by the app and shown on this board; the beam works the
  // sliders and the answers. The board also shows the running equations.
  const learn = { data: null, at: null, step: 0, t: 0, was: 0, play: true, hand: null, answer: -1, img: null, busy: false, page: 0, level: -1, chapter: -1, voice: null, said: '', last: 0, key: '', eq: { on: false, img: null, count: 0, step: 0, title: '' } }, PIC = [20, 98, 984, 600];
  const boardOn = () => shelfOn() || cardsOn() || S.vtab === 'learn' || S.vtab === 'maths' || S.vtab === 'ask' || S.vtab === 'page';
  function openBoard(tab) { S.vtab = tab; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  function shutBoard() { hush(); S.menuOpen = false; S.vtab = 'quick'; return ' '; }
  function openLearn() { fetchLessons(); syncLessons(); openBoard('learn'); if (learn.at) goStep(learn.step); else { learn.page = 0; learn.chapter = learn.level = -1; learn.project = null; } }
  // The window and the headset are one reader: what is done here is done there, and the other way round.
  const readIds = () => (store.get('modeldive.lessons') || '').split(',').filter(Boolean);
  function syncLessons(at) {
    if (!S.connected) return; const said = store.get('modeldive.lessonsTold') || '', mine = readIds().filter((i) => !said.split(',').includes(i)), args = {};
    if (mine.length) args.finished = mine.join(','); if (at) args.at = at;
    ask('learn.progress', args, (r, err) => { if (err || !r) return; const all = [...new Set([...readIds(), ...(r.done || [])])].join(','); store.set('modeldive.lessons', all); store.set('modeldive.lessonsTold', (r.done || []).join(',')); learn.place = r.at || ''; learn.projects = r.projects || []; S.menuDirty = true; });
  }
  // Projects are done with the app's own tools; the place in them is the same on both screens.
  function openProject(id) { learn.project = id; ask('learn.progress', { project: id }, (r, err) => { if (err || !r) return; learn.projects = r.projects || []; S.menuDirty = true; }); S.menuDirty = true; }
  // Where to go on: the place left last, on either screen; else the first lesson not done.
  function goOn() { const d = learn.data; if (!d) return null; const read = readIds(), [id, step] = (learn.place || '').split(':'), l = lessonOf(id); if (l && !read.includes(id)) return [l, Math.min(+step || 0, l.steps.length - 1)]; const from = l ? d.lessons.indexOf(l) : 0, n = d.lessons.slice(from).find((q) => !read.includes(q.id)) || d.lessons.find((q) => !read.includes(q.id)); return n ? [n, 0] : null; }
  function openMaths() { learn.eq = { on: true, img: null, count: 0, step: 0, title: '' }; openBoard('maths'); ask('learn.equations', { on: true }, eqTake); }
  async function fetchLessons() { if (learn.data) return; try { const r = await fetch('/lessons.json'); if (r.ok) learn.data = await r.json(); } catch (_) {} if (!learn.data) toast(T('Loading…')); S.menuDirty = true; }
  const lessonOf = (id) => learn.data && learn.data.lessons.find((l) => l.id === id);
  function hush() { learn.talking = false; try { if (window.speechSynthesis) speechSynthesis.cancel(); } catch (_) {} }
  function say(text) { hush(); if (!learn.play || !window.speechSynthesis || typeof SpeechSynthesisUtterance === 'undefined') return; try { const u = new SpeechSynthesisUtterance(text); u.lang = document.documentElement.lang || 'en'; u.rate = 0.98; learn.voice = u; learn.talking = true; speechSynthesis.speak(u); } catch (_) {} }
  function openLesson(id, step = 0) { const l = lessonOf(id); if (!l) return; learn.at = l; goStep(step); }
  function goStep(k) { const l = learn.at; learn.step = Math.max(0, Math.min(l.steps.length - 1, k)); learn.t = 0; learn.was = performance.now(); learn.hand = null; learn.answer = -1; learn.play = true; learn.key = ''; clearTimeout(learn.told); learn.told = setTimeout(() => { if (learn.at === l) syncLessons(l.id + ':' + learn.step); }, 1500); const s = l.steps[learn.step]; if (s.kind === 'scene') say(s.say); else hush(); S.menuDirty = true; }
  function doneLesson(id) { const d = readIds(); if (!d.includes(id)) store.set('modeldive.lessons', [...d, id].join(',')); syncLessons(); }
  // Is a trigger or a pinch held on the board? Then the beam is a hand on the picture.
  const boardHeld = () => !!learn.held;
  async function lessonFrame() {
    const l = learn.at, now = performance.now(); if (!l || learn.busy || now - learn.last < 66) return;
    const s = l.steps[learn.step], cur = S.menuCursor, on = cur && cur[0] >= PIC[0] && cur[0] <= PIC[0] + PIC[2] && cur[1] >= PIC[1] && cur[1] <= PIC[1] + PIC[3], work = s.kind === 'try' || s.kind === 'quiz', down = work && on && boardHeld();
    const q = new URLSearchParams({ id: l.id, step: learn.step, t: learn.t.toFixed(2) }); if (learn.hand) q.set('hand', learn.hand); if (learn.answer >= 0) q.set('answer', learn.answer);
    if (work && on) { q.set('x', ((cur[0] - PIC[0]) / PIC[2]).toFixed(4)); q.set('y', ((cur[1] - PIC[1]) / PIC[3]).toFixed(4)); if (down) q.set('down', '1'); }
    const key = q.toString(); if (key === learn.key) return; learn.key = key; learn.busy = true; learn.last = now;
    try {
      const r = await fetch('/lesson.png?' + key, { headers: { authorization: 'Bearer ' + authToken } });
      if (r.ok) { const im = await createImageBitmap(await r.blob()); if (learn.at === l) { if (learn.img && learn.img.close) learn.img.close(); learn.img = im; if (work && learn.step === +q.get('step')) { learn.hand = r.headers.get('x-hand') || learn.hand; const a = r.headers.get('x-answer'); if (a && +a !== learn.answer) { learn.answer = +a; if (S.primary) haptic(S.primary, 0.4); } } S.menuDirty = true; } }
    } catch (_) {} finally { learn.busy = false; }
  }
  function eqTake(r, err) {
    learn.eq.busy = false; if (err || !r) { learn.eq.err = err; S.menuDirty = true; return; } learn.eq.err = null; if (r.count && (!learn.eq.count || r.step !== learn.eq.step || !learn.eq.t0)) { learn.eq.t0 = performance.now(); learn.eq.done = false; } learn.eq.count = r.count; learn.eq.step = r.step; learn.eq.title = r.title || ''; S.menuDirty = true; if (!r.png) return;
    const b = Uint8Array.from(atob(r.png), (c) => c.charCodeAt(0)); createImageBitmap(new Blob([b], { type: 'image/png' })).then((im) => { if (learn.eq.img && learn.eq.img.close) learn.eq.img.close(); learn.eq.img = im; S.menuDirty = true; }).catch(() => {});
  }
  function boardTick() {
    if (learn.talking && (!S.menuOpen || S.vtab !== 'learn')) hush();   // however the board went away
    if (!S.menuOpen) return; const now = performance.now();
    if (S.vtab === 'maths') { const e = learn.eq, at = e.t0 ? Math.min(1, (now - e.t0) / 7000) : 0; if (!e.busy && now - (e.last || 0) > (e.done ? 900 : 90)) { e.busy = true; e.last = now; e.done = at >= 1 && !!e.count; ask('learn.equations', { at }, eqTake); } return; }
    if (S.vtab !== 'learn' || !learn.at) return; const s = learn.at.steps[learn.step], dt = Math.min(0.2, (now - learn.was) / 1000); learn.was = now; if (learn.play) learn.t += dt;
    if (s.kind === 'scene' && learn.play && learn.t > s.secs && !(window.speechSynthesis && speechSynthesis.speaking && learn.t < s.secs * 2)) { if (learn.step < learn.at.steps.length - 1) goStep(learn.step + 1); }
    lessonFrame();
  }
  function paintBoard(c, W, H, rr) {
    const light = S.lightTheme, ink = light ? '#0f172a' : '#f4f8ff', soft = light ? '#475569' : '#a9bdd6', rtl = document.documentElement.dir === 'rtl';
    const press = (r, text, f, main) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.55)' : main ? '#1d6fb8' : light ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = main || !light ? '#f4f8ff' : ink; c.font = '700 25px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 16); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: text }); };
    const title = (big, small) => { c.textAlign = 'left'; c.fillStyle = ink; c.font = '800 34px system-ui, sans-serif'; c.fillText(big, 218, small ? 38 : 53, 710); if (small) { c.fillStyle = soft; c.font = '500 21px system-ui, sans-serif'; c.fillText(small, 218, 74, 710); } };
    const loading = (text) => { c.fillStyle = soft; c.font = '600 28px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, W / 2, H / 2, W - 120); c.textAlign = 'left'; };
    press([W - 86, 22, 66, 62], '✕', shutBoard);
    if (S.vtab === 'maths') {
      const e = learn.eq; press([20, 22, 180, 62], '⟵ ' + T('Back'), shutBoard); title(T('Equations'), e.title ? e.step + ' / ' + e.count + ' · ' + e.title : T('What is being calculated now, with the real numbers'));
      if (e.img) { c.save(); rr(...PIC, 18); c.clip(); c.drawImage(e.img, ...PIC); c.restore(); } else loading(e.err ? String(e.err) : T('Run something first: its calculation appears here'));
      const go = (step) => { e.busy = true; ask('learn.equations', { step, at: 0 }, eqTake); }; press([20, 706, 240, 54], '⟵ ' + T('Previous'), () => go('back')); press([W / 2 - 130, 706, 260, 54], '↻ ' + T('Run'), () => { e.t0 = 0; e.done = false; runHere(); }); press([W - 260, 706, 240, 54], T('Next') + ' ⟶', () => go('next'), true); return;
    }
    const d = learn.data; if (!d) { press([20, 22, 180, 62], '⟵ ' + T('Back'), shutBoard); title(T('Start here')); loading(T('Loading…')); fetchLessons(); return; }
    const l = learn.at;
    if (l) {
      const s = l.steps[learn.step], last = learn.step === l.steps.length - 1, i = d.lessons.indexOf(l), next = d.lessons[i + 1];
      press([20, 22, 180, 62], '⟵ ' + T('Back'), () => { hush(); learn.at = null; }); title(l.title, d.chapters[l.chapter] + ' · ' + s.name);
      if (learn.img) { c.save(); rr(...PIC, 18); c.clip(); c.drawImage(learn.img, ...PIC); c.restore(); } else loading(T('Loading…'));
      press([20, 706, 210, 54], '⟵ ' + T('Previous'), () => goStep(learn.step - 1));
      // The room where this can be done by hand, with the thing it is about on the stand.
      if (last && l.world) press([240, 706, 200, 54], '▶ ' + T('Try it there'), () => { doneLesson(l.id); hush(); S.menuOpen = false; S.vtab = 'quick'; if (l.run) ask('view.algorithms.select', { id: l.run }); if (S.state.view !== viewOf(l.world)) openRoom(viewOf(l.world)); });
      if (s.kind === 'scene') press([240, 706, 180, 54], learn.play ? '❚❚ ' + T('Pause') : '▶ ' + T('Resume'), () => { learn.play = !learn.play; if (learn.play) say(s.say); else hush(); });
      l.steps.forEach((_, k) => { const n = l.steps.length, x = 610 - (n - 1) * 13 + k * 26; c.fillStyle = k === learn.step ? '#38d6e8' : k < learn.step ? '#2b7f96' : light ? '#cbd5e1' : 'rgba(150,180,220,0.35)'; c.beginPath(); c.arc(x, 733, k === learn.step ? 9 : 6, 0, TAU); c.fill(); });
      press([W - 270, 706, 250, 54], (last ? (next ? T('Next lesson') : T('Done')) : T('Next')) + ' ⟶', () => { if (!last) { goStep(learn.step + 1); return; } doneLesson(l.id); if (next) openLesson(next.id); else learn.at = null; }, true); return;
    }
    press([20, 22, 180, 62], '⟵ ' + T('Back'), () => { if (learn.project) learn.project = null; else if (learn.level === 99) learn.level = -1; else if (learn.chapter >= 0) learn.chapter = -1; else if (learn.level >= 0) learn.level = -1; else shutBoard(); });
    const read = readIds(), cols = ['#38d6e8', '#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c77dff'];
    const card = (r, big, small, col, done, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = light ? (hot ? '#dbeafe' : '#ffffff') : hot ? 'rgba(52,88,140,0.98)' : 'rgba(36,54,88,0.96)'; rr(...r, 18); c.fill(); c.strokeStyle = hot ? '#ffffff' : col; c.globalAlpha = hot ? 1 : 0.7; c.lineWidth = hot ? 5 : 2.5; rr(...r, 18); c.stroke(); c.globalAlpha = 1; c.textAlign = rtl ? 'right' : 'left'; const x = rtl ? r[0] + r[2] - 18 : r[0] + 18; c.fillStyle = ink; c.font = '700 25px system-ui, sans-serif'; const L = ['']; for (const q of String(big).split(/\s+/)) { const z = L[L.length - 1]; if (z && c.measureText(z + ' ' + q).width > r[2] - 36) L.push(q); else L[L.length - 1] = z ? z + ' ' + q : q; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((q, k) => c.fillText(q, x, r[1] + 34 + k * 31, r[2] - 36)); c.fillStyle = done ? '#5fe3a1' : soft; c.font = '500 20px system-ui, sans-serif'; const two = L.length > 1 && r[3] < 112; if (two) { c.textAlign = rtl ? 'left' : 'right'; c.fillText(small, rtl ? r[0] + 16 : r[0] + r[2] - 16, r[1] + r[3] - 20, 90); } else c.fillText(small, x, r[1] + r[3] - 22, r[2] - 36); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: String(big) }); };
    if (learn.level === 99) {
      const all = learn.projects || [], p = all.find((q) => q.id === learn.project); title(p ? p.title : T('Projects'), p ? Math.min(p.step + 1, p.of) + ' / ' + p.of : '');
      if (!p) { all.forEach((q, k) => card([20 + (k % 3) * 332, 106 + Math.floor(k / 3) * 162, 320, 150], q.title, q.step >= q.of ? '✓ ' + T('Done') : q.step + ' / ' + q.of, cols[k % 6], q.step >= q.of, () => openProject(q.id))); return; }
      let y = 150; const para = (text, size, col, gap) => { c.font = size; c.fillStyle = col; c.textAlign = rtl ? 'right' : 'left'; const x = rtl ? W - 40 : 40; let line = ''; for (const w of String(text).split(/\s+/)) { if (line && c.measureText(line + ' ' + w).width > W - 80) { c.fillText(line, x, y); y += gap; line = w; } else line = line ? line + ' ' + w : w; } if (line) { c.fillText(line, x, y); y += gap; } c.textAlign = 'left'; };
      para(p.about, '500 25px system-ui, sans-serif', soft, 36); y += 34; para(p.step >= p.of ? '✓ ' + T('Done') : p.now, '700 34px system-ui, sans-serif', ink, 44); y += 10; para(p.how, '500 27px system-ui, sans-serif', ink, 40);
      if (p.world) press([W - 290, 706, 270, 54], '▶ ' + T('Take me there'), () => { hush(); S.menuOpen = false; S.vtab = 'quick'; if (S.state.view !== viewOf(p.world)) openRoom(viewOf(p.world)); }, true);
      return;
    }
    if (learn.chapter < 0) {
      title(T('Start here'), T('AI from zero, one small step at a time')); const why = (d.why[S.state.view] || []).map(lessonOf).filter(Boolean).slice(0, 3); let y = 104;
      // What this place rests on comes first, when it rests on something.
      if (why.length && !inLobby()) { c.fillStyle = soft; c.font = '600 21px system-ui, sans-serif'; c.fillText(T('The ideas behind what you see'), 24, 118, 700); why.forEach((q, k) => card([20 + k * 332, 134, 320, 100], q.title, T('Why?'), '#ffd479', false, () => openLesson(q.id))); y = 250; }
      const on = goOn(); if (on && learn.level < 0) { card([20, y, 984, 104], T('Go on') + ': ' + on[0].title, read.length + ' / ' + d.lessons.length, '#38d6e8', false, () => openLesson(on[0].id, on[1])); y += 116; }
      // The levels, then the chapters of the one chosen.
      const at = d.levels[learn.level], list = at ? at.chapters.map((k) => [d.chapters[k], [k], () => { learn.chapter = k; learn.page = 0; }]) : d.levels.map((l, k) => [(k + 1) + '. ' + l.name, l.chapters, () => { if (l.chapters.length > 1) learn.level = k; else { learn.chapter = l.chapters[0]; learn.page = 0; } }]);
      if (!at && (learn.projects || []).length) list.push([T('Projects'), null, () => { learn.level = 99; }]);
      const rows = Math.ceil(list.length / 3), h = Math.min(190, Math.floor((H - y - 16) / rows)); list.forEach(([name, chs, f], k) => { if (!chs) { const P = learn.projects, n = P.filter((q) => q.step >= q.of).length; card([20 + (k % 3) * 332, y + Math.floor(k / 3) * h, 320, h - 10], name, n + ' / ' + P.length, cols[k % 6], n === P.length, f); return; } const own = d.lessons.filter((q) => chs.includes(q.chapter)), n = own.filter((q) => read.includes(q.id)).length; card([20 + (k % 3) * 332, y + Math.floor(k / 3) * h, 320, h - 10], name, n + ' / ' + own.length, cols[k % 6], n === own.length, f); }); return;
    }
    const own = d.lessons.filter((q) => q.chapter === learn.chapter), per = 12, pages = Math.ceil(own.length / per); title(d.chapters[learn.chapter]); if (pages > 1) press([W - 290, 22, 194, 62], T('Next') + ' ' + (learn.page + 1) + '/' + pages, () => { learn.page = (learn.page + 1) % pages; });
    own.slice(learn.page * per, (learn.page + 1) * per).forEach((q, k) => card([20 + (k % 3) * 332, 106 + Math.floor(k / 3) * 162, 320, 150], q.title, read.includes(q.id) ? '✓ ' + T('Done') : String(k + 1 + learn.page * per), cols[learn.chapter % 6], read.includes(q.id), () => openLesson(q.id)));
  }
  // What to run: chosen here, run on the computer, shown here as it runs.
  const picks = { at: '', page: 0, list: {} };
  const pretty = (s) => String(s).replace(/^bio\./, '').replace(/[_-]+/g, ' ').replace(/^./, (c) => c.toUpperCase());
  function fetchPicks() {
    const get = (k, name, args, take) => { if (picks.list[k]) return; picks.list[k] = picks.was && picks.was[k] || []; picks.was = picks.was || {}; ask(name, args, (r, err) => { let v = []; try { v = err || !r ? [] : take(r); } catch (_) {} picks.list[k] = picks.was[k] = v; S.menuDirty = true; }, true); };
    get('algos', 'view.algorithms.search', { query: '', limit: 1000 }, (r) => JSON.parse(r.message).algorithms.filter((a) => a.implementation && !/^(listed|none|not)/i.test(a.implementation)));
    get('ready', 'models.ready', {}, (r) => (r.models || (r.data && r.data.models) || []).filter((m) => m.fits && !m.gated).map((m) => ({ ...m, ready: true, kind: T(m.purpose), about: T(m.what) + ' · ' + (m.downloaded ? T('On this computer') : sizeOf(m.bytes)) })));
    get('models', 'model.recent', {}, (r) => { const d = r.models ? r : r.data || {}; picks.open = d.open; return [...(d.examples || []).map((m) => ({ ...m, example: true })), ...(d.models || []).filter((m) => m.here)]; });
  }
  const sizeOf = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.max(1, Math.round(b / 1e6)) + ' MB');
  function openModel(m) {
    S.menuOpen = false; S.vtab = 'quick'; toast(T('Loading') + ' · ' + m.name, 6000); if (inside.on) popOut(); S.lastPrompt = '';
    ask(m.ready ? 'models.start' : m.example ? 'model.example' : 'model.reopen', m.ready ? { repo: m.repo } : m.example ? { name: m.id } : { index: m.index }, (r, err) => { if (err) { toast(err, 6000); return; } picks.list.models = null; exhibits.delete('Live'); S.play = true; setTimeout(() => arrive('Live', 0), 500); });
  }
  function onComputer(name, args, view) { S.menuOpen = false; S.vtab = 'quick'; S.play = true; toast(T('Running on the computer…'), 2500); ask(name, args, (r, err) => { if (err) { toast(err, 5000); return; } if (view && S.state.view !== view) openRoom(view); }); }
  // The shelf of models: one card for each, with a small moving picture of what that kind of model
  // does, so it can be told from the others without reading.
  const cardsOn = () => /^(quick|rooms|tools)$/.test(S.vtab || 'quick');
  const shelfOn = () => S.vtab === 'pick' && (worldOf(S.state.view) || 'Live') === 'Live';
  const MOTIONS = { language: '#7db4ff', digits: '#ff7a59', autoencoder: '#c77dff', dense: '#38d6e8', text: '#ff8fb1', wave: '#5fd6a8', transformer: '#ffb454', graph: '#6ee7b7', molecule: '#fda4af', diffusion: '#e879f9', audio: '#34d399', embed: '#93c5fd', tree: '#a3e635', image: '#ff7a59', experts: '#ffb454', code: '#7dd3fc', chat: '#8fd0ff', look: '#c4a2ff', map: '#c4a2ff', keys: '#9fb4ff', tools: '#fbbf24', enter: '#7de3ff', leave: '#7de3ff', fly: '#7de3ff', centre: '#7de3ff', journey: '#ffd479', alone: '#ff8fb1', maths: '#ffd479', lesson: '#5fd6a8', ask: '#c4a2ff', run: '#7de3a0', size: '#fbbf24', cut: '#ff7a7a', save: '#5fd6a8', eye: '#93c5fd', lock: '#fbbf24', helix: '#ff8fb1', bars: '#ffb454', cloud: '#5fd6a8', weights: '#e879f9', words: '#7db4ff' };
  function motionOf(m) {
    if (m.example) return MOTIONS[m.id] ? m.id : 'dense';
    const k = ((m.purpose || m.kind) + ' ' + m.name).toLowerCase(), has = (r) => r.test(k);
    if (has(/\bmoe\b|mixtral|experts/)) return 'experts';
    if (has(/write code|coder|starcoder|codellama/)) return 'code';
    if (has(/aloud|music|sound|\bclap\b/)) return 'audio';
    if (has(/match pictures|about a picture|vision-language|\bvl\b|vlm|llava|clip/)) return 'look';
    if (has(/make a picture/)) return 'diffusion';
    if (has(/the future|chronos|mamba|rwkv/)) return 'wave';
    if (has(/a table/)) return 'tree';
    if (has(/dna|nucleotide|rna\b/)) return 'helix';
    if (has(/play a game/)) return 'run';
    if (has(/understand a text|sentiment|emotion/)) return 'text';
    if (has(/translate|shorten/)) return 'words';
    if (has(/^chat|instruct|\bchat\b/)) return 'chat';
    return has(/diffus|flux|sdxl|stable/) ? 'diffusion' : has(/speech|audio|whisper|tts|voice/) ? 'audio' : has(/embed|bert|encoder|rerank/) ? 'embed' : has(/tree|forest|boost|xgb|lightgbm|linear|tabular/) ? 'tree' : has(/graph|gnn|gcn/) ? 'graph' : has(/protein|esm|molec|cell/) ? 'molecule' : has(/recurrent|lstm|gru|rnn/) ? 'wave' : has(/vision|image|picture|cnn|conv|yolo|vit|resnet/) ? 'image' : has(/language|text|gguf|llama|qwen|gemma|mistral|gpt|phi|causal|chat/) ? 'language' : 'dense';
  }
  // Drawn in a box 300 wide and 104 high; `t` in seconds. Each tells its story in about four seconds.
  function motion(c, id, x, y, w, h, t) {
    const col = MOTIONS[id], rgb = (q, a = 1) => 'rgba(' + q.map((v) => Math.round(v * 255)).join(',') + ',' + a + ')', heat = (v, a) => rgb(spectrum(v), a), cl = (v) => Math.max(0, Math.min(1, v)), ease = (v) => { v = cl(v); return v * v * (3 - 2 * v); }, ink = S.lightTheme ? '#334155' : '#dbe7f6', faint = S.lightTheme ? 'rgba(51,65,85,0.28)' : 'rgba(170,200,240,0.26)';
    const ball = (a, b, r, f, glow) => { if (glow) { const g = c.createRadialGradient(a, b, 0, a, b, r * 2.6); g.addColorStop(0, f); g.addColorStop(1, 'rgba(0,0,0,0)'); c.globalAlpha = 0.5 * glow; c.fillStyle = g; c.beginPath(); c.arc(a, b, r * 2.6, 0, TAU); c.fill(); c.globalAlpha = 1; } c.fillStyle = f; c.beginPath(); c.arc(a, b, r, 0, TAU); c.fill(); };
    const line = (P, f, k) => { c.strokeStyle = f; c.lineWidth = k; c.beginPath(); P.forEach((q, i) => (i ? c.lineTo(...q) : c.moveTo(...q))); c.stroke(); }, box = (a, b, e, f, r, q) => { c.fillStyle = q; c.beginPath(); c.roundRect(a, b, e, f, r); c.fill(); }, words = (q, a, b, size, f, bold = 600) => { c.font = bold + ' ' + size + 'px system-ui, sans-serif'; c.textAlign = 'center'; c.fillStyle = f; c.fillText(q, a, b); };
    const arrow = (a, b, e, f) => { line([[a, b], [e, b]], f, 3); const d = Math.sign(e - a) * 7; line([[e - d, b - 6], [e, b], [e - d, b + 6]], f, 3); }, face = (a, b, r, up, k) => { c.globalAlpha = k; c.strokeStyle = up ? '#5fe3a1' : '#ff7a7a'; c.lineWidth = 3.5; c.beginPath(); c.arc(a, b, r, 0, TAU); c.stroke(); ball(a - r * 0.36, b - r * 0.22, 2.8, c.strokeStyle); ball(a + r * 0.36, b - r * 0.22, 2.8, c.strokeStyle); c.beginPath(); c.arc(a, b + r * 0.08, r * 0.5, 0.15 * Math.PI, 0.85 * Math.PI); c.stroke(); c.globalAlpha = 1; };
    const grid = (P, a, b, u, f) => P.forEach((row, r) => [...row].forEach((v, k) => { const q = f(v === '#', r, k); if (q) box(a + k * u, b + r * u, u - 1.5, u - 1.5, 2, q); }));
    c.save(); c.translate(x, y); c.scale(w / 300, h / 104); c.beginPath(); c.rect(0, 0, 300, 104); c.clip(); c.lineCap = c.lineJoin = 'round'; c.textBaseline = 'middle';
    const SEVEN = ['.......', '.#####.', '.....#.', '....#..', '...#...', '...#...', '.......'], SMILE = ['.####.', '#....#', '##..##', '#....#', '#.##.#', '.####.'];
    if (id === 'language') {
      // Words come one by one; for the next, a few are weighed and the strongest is taken.
      const W = ['The', 'sky', 'is', 'deep', 'blue'], T0 = t % 5, k = Math.min(5, Math.floor(T0 / 0.8)), f = cl((T0 - k * 0.8) / 0.8); let a = 12;
      W.forEach((q, i) => { const e = [46, 44, 34, 54, 52][i]; if (i < k) { box(a, 14, e, 30, 8, i === k - 1 ? col : 'rgba(125,180,255,0.30)'); words(q, a + e / 2, 30, 18, i === k - 1 ? '#081222' : ink); } else if (i === k) { c.strokeStyle = col; c.lineWidth = 2; c.setLineDash([5, 5]); c.beginPath(); c.roundRect(a, 14, e, 30, 8); c.stroke(); c.setLineDash([]); [0.95, 0.5, 0.28].forEach((v, j) => { const m = (j === (i % 3) ? 1 : 0.42 - j * 0.08) * ease(f * 1.6); box(Math.min(a, 220), 54 + j * 15, 74, 10, 5, faint); box(Math.min(a, 220), 54 + j * 15, 74 * m, 10, 5, j === i % 3 ? '#ffd166' : 'rgba(125,180,255,0.7)'); }); } a += e + 8; });
    } else if (id === 'digits' || id === 'image') {
      // A small window slides over the picture; what it finds adds up to an answer.
      const k = (t / 4 % 1) * 1.25, i = Math.min(24, Math.floor(k * 25)), r = Math.floor(i / 5), q = i % 5; grid(SEVEN, 34, 7, 13, (on, a, b) => { const seen = a * 5 + b < i + 6 || i >= 24; return on ? (seen ? heat(0.95 - a * 0.1) : 'rgba(255,255,255,0.75)') : 'rgba(120,160,220,0.13)'; });
      if (k < 1) { c.strokeStyle = '#ffe08a'; c.lineWidth = 3; c.beginPath(); c.roundRect(34 + q * 13 - 1, 7 + r * 13 - 1, 39.5, 39.5, 5); c.stroke(); } arrow(142, 52, 176, faint); const g = ease(k * 1.05); [3, 7, 1].forEach((d, j) => { const v = d === 7 ? 0.15 + 0.85 * g : 0.35 * (1 - g) + 0.08; words(String(d), 198, 22 + j * 30, d === 7 ? 25 : 19, d === 7 ? '#ffd166' : ink, 700); box(214, 16 + j * 30, 70, 12, 6, faint); box(214, 16 + j * 30, 70 * v, 12, 6, d === 7 ? '#ffd166' : col); });
    } else if (id === 'autoencoder') {
      // A picture pressed through a narrow waist and drawn again on the other side.
      const k = t / 4 % 1 * 1.3; grid(SMILE, 12, 16, 12, (on) => (on ? '#ffd166' : 'rgba(120,160,220,0.13)')); grid(SMILE, 216, 16, 12, (on, r, q) => { const v = ease((k - 0.6) * 4 - (r * 6 + q) / 14); return on ? 'rgba(199,125,255,' + (0.10 + 0.9 * v) + ')' : 'rgba(120,160,220,0.13)'; });
      for (const s of [0, 1]) { c.fillStyle = s ? 'rgba(199,125,255,0.22)' : 'rgba(255,209,102,0.20)'; c.beginPath(); const X = (v) => (s ? 300 - v : v); c.moveTo(X(90), 14); c.lineTo(X(140), 38); c.lineTo(X(140), 66); c.lineTo(X(90), 90); c.fill(); } for (let i = 0; i < 9; i++) { const v = k - i * 0.035; if (v < 0 || v > 1) continue; const a = 88 + 124 * v, n = 0.18 + 0.82 * Math.abs(v - 0.5) * 2; ball(a, 52 + ((i * 37 % 9) / 8 - 0.5) * 68 * n, 3.4, v < 0.5 ? '#ffd166' : '#d9a6ff', 1); } [0, 1, 2].forEach((i) => ball(150, 40 + i * 12, 4.6, k > 0.35 && k < 0.95 ? '#ffffff' : '#9a86c9', k > 0.35 && k < 0.95 ? 1 : 0));
    } else if (id === 'dense') {
      // Every point joined to every point of the next column, and a wave going through.
      const N = [4, 6, 6, 3], P = N.map((n, i) => Array.from({ length: n }, (_, k) => [34 + i * 77, 52 + (k - (n - 1) / 2) * (n > 5 ? 17 : 23)])), f = t / 3.2 % 1 * 4.6 - 0.6; for (let i = 0; i < 3; i++) { const g = cl(1 - Math.abs(f - i - 0.5) * 1.5); for (const [a, p] of P[i].entries()) for (const [b, q] of P[i + 1].entries()) { const v = ((a * 7 + b * 5 + i * 3) % 10) / 10; line([p, q], 'rgba(56,214,232,' + (0.10 + g * v * 0.75).toFixed(2) + ')', 1 + g * v * 2); } }
      P.forEach((L, i) => L.forEach((p, k) => { const g = cl(1.3 - Math.abs(f - i) * 1.5), v = i === 3 ? (k === 1 ? 1 : 0.2) : ((k * 5 + i * 3) % 7) / 6; ball(p[0], p[1], 6.5, g > 0.05 ? heat(0.15 + 0.8 * v) : '#5b7ba6', g * v); }));
    } else if (id === 'text') {
      // Read both ways at once, then judged as a whole.
      const k = t / 4 % 1 * 1.35, W = ['not', 'bad', 'at', 'all']; W.forEach((q, i) => { const a = 14 + i * 50, on = Math.max(cl(1 - Math.abs(k * 4.4 - i - 0.4)), cl(1 - Math.abs(k * 4.4 - (3 - i) - 0.4))); box(a, 37, 44, 30, 8, 'rgba(255,143,177,' + (0.22 + 0.6 * on) + ')'); words(q, a + 22, 53, 18, on > 0.6 ? '#1b0a12' : ink); });
      const e = 14 + 194 * cl(k * 1.05); line([[14, 22], [208, 22]], faint, 3); line([[14, 84], [208, 84]], faint, 3); if (e > 24) arrow(14, 22, e, '#38d6e8'); if (e > 24) arrow(208, 84, 222 - e, '#ff8fb1'); face(258, 53, 26, true, 0.15 + 0.85 * ease((k - 0.95) * 5));
    } else if (id === 'wave') {
      // A signal followed step by step, until its shape can be named.
      const k = t / 4 % 1 * 1.3, Y = (a) => 52 - 32 * Math.sin((a - 12) / 196 * TAU * 2), P = []; for (let a = 12; a <= 208; a += 4) P.push([a, Y(a)]); line(P, faint, 3); const e = 12 + 196 * cl(k), Q = P.filter((q) => q[0] <= e); if (Q.length > 1) line(Q, col, 5); if (k < 1) { ball(e, Y(e), 7, '#ffffff', 1); c.strokeStyle = '#ffd166'; c.lineWidth = 3; c.beginPath(); c.arc(e, Y(e), 14, t * 6, t * 6 + 4.6); c.stroke(); }
      [(v) => Math.sin(v * TAU), (v) => (v < 0.5 ? 1 : -1), (v) => 1 - 4 * Math.abs(v - 0.5)].forEach((f, i) => { const on = i === 0 && k > 1, b = 20 + i * 32; if (on) box(228, b - 14, 62, 28, 8, 'rgba(95,214,168,0.35)'); line(Array.from({ length: 25 }, (_, j) => [236 + j * 1.92, b - 8 * f(j / 24)]), on ? '#ffffff' : 'rgba(150,185,230,0.55)', 3); });
    } else if (id === 'transformer') {
      // Each word looks at all the others and takes most from the ones that matter to it.
      const n = 6, f = Math.floor(t / 1.1) % n, k = ease(t / 1.1 % 1 * 2.2), X = (i) => 28 + i * 49; for (let i = 0; i < n; i++) { if (i === f) continue; const v = [0.9, 0.25, 0.6, 0.35, 0.75, 0.2][(i * 2 + f * 3) % 6], a = X(f), b = X(i), h = 10 + Math.abs(a - b) * 0.13; c.strokeStyle = heat(0.35 + 0.6 * v, 0.25 + 0.75 * v * k); c.lineWidth = 1.5 + 6 * v * k; c.beginPath(); c.moveTo(a, 74); c.quadraticCurveTo((a + b) / 2, 74 - h * 1.7, b, 74); c.stroke(); const u = t / 1.1 % 1, z = 1 - u; ball(b * z * z + 2 * u * z * (a + b) / 2 + a * u * u, 74 * z * z + 2 * u * z * (74 - h * 1.7) + 74 * u * u, 1.5 + 3 * v, '#fff4d6', v); } for (let i = 0; i < n; i++) box(X(i) - 17, 72, 34, 22, 7, i === f ? '#ffd166' : 'rgba(255,180,84,0.42)');
    } else if (id === 'graph') {
      // Friends of friends: the colour of each group spreads along who knows whom.
      const P = [[52, 52], [22, 26], [30, 84], [78, 18], [92, 74], [64, 92], [112, 44], [248, 52], [278, 24], [272, 86], [222, 16], [208, 76], [240, 94], [188, 42]], E = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [1, 3], [2, 5], [4, 5], [4, 6], [3, 6], [7, 8], [7, 9], [7, 10], [7, 11], [7, 12], [7, 13], [8, 10], [9, 12], [11, 12], [11, 13], [10, 13], [6, 13], [4, 11]], k = (t / 4 % 1) * 1.4, d = (i) => Math.hypot(P[i][0] - P[i < 7 ? 0 : 7][0], P[i][1] - P[i < 7 ? 0 : 7][1]) / 78;
      for (const [a, b] of E) { const on = (a < 7) === (b < 7) && k > Math.max(d(a), d(b)); line([P[a], P[b]], on ? (a < 7 ? 'rgba(255,143,90,0.8)' : 'rgba(80,190,255,0.8)') : faint, on ? 3 : 2); } P.forEach((p, i) => { const on = k > d(i); ball(p[0], p[1], i % 7 ? 7 : 10.5, on ? (i < 7 ? '#ff8f5a' : '#50beff') : '#7488a5', on ? cl(1.5 - (k - d(i)) * 2) : 0); });
    } else if (id === 'molecule') {
      // Atoms tell their neighbours what they are; then the whole is judged.
      const R = Array.from({ length: 6 }, (_, i) => [84 + 32 * Math.cos(i * TAU / 6), 52 + 32 * Math.sin(i * TAU / 6)]), A = [...R, [150, 52], [174, 26], [174, 78], [32, 52]], E = [[0, 1, 2], [1, 2, 1], [2, 3, 2], [3, 4, 1], [4, 5, 2], [5, 0, 1], [0, 6, 1], [6, 7, 2], [6, 8, 1], [3, 9, 1]], C = ['#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#4f8dff', '#ff5a5a', '#ff5a5a', '#ffd166'], k = t / 4 % 1 * 1.3;
      E.forEach(([a, b, n], i) => { const p = A[a], q = A[b], l = Math.hypot(q[0] - p[0], q[1] - p[1]), s = [(p[1] - q[1]) / l * 3.2, (q[0] - p[0]) / l * 3.2]; for (const z of n === 2 ? [-1, 1] : [0]) line([[p[0] + s[0] * z, p[1] + s[1] * z], [q[0] + s[0] * z, q[1] + s[1] * z]], S.lightTheme ? '#94a3b8' : '#8ba3c4', 3); const u = (t * 1.3 + i * 0.37) % 1; if (k < 1) ball(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, 3, '#ffffff', 1); }); A.forEach((p, i) => ball(p[0], p[1], i < 6 ? 8 : 10, C[i], k < 1 ? 0.5 + 0.5 * Math.sin(t * 5 - i) : 0.3)); const g = ease((k - 0.95) * 5); c.globalAlpha = 0.18 + 0.82 * g; c.strokeStyle = '#ff7a7a'; c.lineWidth = 5; c.beginPath(); c.moveTo(250, 24); c.lineTo(280, 78); c.lineTo(220, 78); c.closePath(); c.stroke(); words('!', 250, 60, 30, '#ff7a7a', 800); c.globalAlpha = 1;
    } else if (id === 'diffusion') {
      // Out of noise, a picture.
      const k = ease(t / 4 % 1 * 1.4); for (let r = 0; r < 8; r++) for (let q = 0; q < 22; q++) { const n = Math.abs(Math.sin(r * 12.9 + q * 78.2 + Math.floor(t * 9)) * 43758.5) % 1, hill = r > 5.4 - 2.6 * Math.exp(-((q - 7) ** 2) / 16) - 1.8 * Math.exp(-((q - 16) ** 2) / 9), sun = Math.hypot(q - 17.5, (r - 1.6) * 1.1) < 1.7, v = sun ? [1, 0.82, 0.3] : hill ? [0.16, 0.62 - r * 0.03, 0.5] : [0.45 - r * 0.02, 0.22 + r * 0.05, 0.75]; box(18 + q * 12, 4 + r * 12, 11, 11, 2, rgb(v.map((z) => z * k + n * (1 - k)))); }
    } else if (id === 'audio') {
      for (let i = 0; i < 17; i++) { const v = 0.15 + 0.85 * Math.abs(Math.sin(t * 3.1 + i * 0.7) * Math.sin(t * 1.3 + i * 0.31)); box(12 + i * 9, 52 - 38 * v, 6, 76 * v, 3, heat(0.15 + 0.8 * v)); } arrow(172, 52, 198, faint); [70, 46, 62].forEach((e, i) => { const v = cl(t / 3.4 % 1 * 4.2 - i); box(212, 24 + i * 22, e, 12, 6, faint); if (v > 0.02) box(212, 24 + i * 22, e * v, 12, 6, col); });
    } else if (id === 'embed') {
      const k = ease(t / 4 % 1 * 1.7); for (let i = 0; i < 27; i++) { const g = i % 3, a = i * 2.4, r = 6 + (i * 7 % 11) * 1.6, p = [24 + (i * 73 % 252), 12 + (i * 41 % 80)], q = [[60, 34], [150, 74], [240, 34]][g], z = [q[0] + r * Math.cos(a) * 1.4, q[1] + r * Math.sin(a)]; ball(p[0] + (z[0] - p[0]) * k, p[1] + (z[1] - p[1]) * k, 5, ['#ff8f5a', '#5fe3a1', '#6aa8ff'][g], k * 0.6); }
    } else if (id === 'tree') {
      const turn = Math.floor(t / 2.4), k = t / 2.4 % 1 * 3.6, X = (d, i) => 150 + (i - (2 ** d - 1) / 2) * (250 / 2 ** d), Y = (d) => 14 + d * 26, way = [0, (turn * 5 + 1) % 2, 0, 0]; way[2] = way[1] * 2 + (turn * 3 % 2); way[3] = way[2] * 2 + (turn >> 1) % 2; for (let d = 0; d < 3; d++) for (let i = 0; i < 2 ** d; i++) for (const s of [0, 1]) { const on = way[d] === i && way[d + 1] === i * 2 + s && k > d + 0.5; line([[X(d, i), Y(d)], [X(d + 1, i * 2 + s), Y(d + 1)]], on ? '#ffd166' : faint, on ? 4 : 2); } for (let d = 0; d < 4; d++) for (let i = 0; i < 2 ** d; i++) { const on = way[d] === i && k > d; ball(X(d, i), Y(d), d === 3 ? 7 : 8, on ? '#ffd166' : d === 3 ? (i % 3 ? '#a3e635' : '#38d6e8') : '#6b83a6', on ? 1 : 0); }
    } else if (id === 'experts') {
      // A word comes; two of the eight specialists are asked, the others rest.
      const n = Math.floor(t / 1.6), k = ease(t / 1.6 % 1 * 1.8), on = [n * 3 % 8, (n * 5 + 2) % 8]; box(8, 38, 52, 28, 8, 'rgba(125,180,255,0.45)'); words(['sky', 'if', '7×8', 'oui'][n % 4], 34, 53, 18, ink);
      for (let i = 0; i < 8; i++) { const X = 128 + (i % 4) * 44, Y = i < 4 ? 30 : 76, q = on.includes(i); line([[60, 52], [X - 16, Y]], q ? 'rgba(255,180,84,' + (0.2 + 0.8 * k) + ')' : 'rgba(140,170,215,0.13)', q ? 4 : 1.5); box(X - 15, Y - 15, 30, 30, 9, q && k > 0.5 ? col : 'rgba(120,160,220,0.22)'); }
    } else if (id === 'code') {
      const L = [['def ', 'sum', '(a, b):'], ['    ', 'return ', 'a + b'], ['print', '(sum(2, 3))', '']], C = ['#c4a2ff', '#7dd3fc', '#e8f1ff'], n = Math.floor(t * 9) % 46; let left = n; c.textAlign = 'left'; c.font = '600 19px ui-monospace, monospace'; L.forEach((r, i) => { let a = 22; r.forEach((w, j) => { const q = w.slice(0, Math.max(0, left)); left -= w.length; c.fillStyle = C[j]; c.fillText(q, a, 24 + i * 28); a += c.measureText(w).width; }); }); if (n > 36) { c.fillStyle = '#7de3a0'; c.fillText('→ 5', 236, 80); }
    } else if (id === 'chat') {
      const k = t / 3.6 % 1 * 1.3; box(12, 10, 150, 32, 14, 'rgba(125,180,255,0.35)'); box(28, 22, 104, 7, 3, ink); if (k > 0.3) { box(118, 56, 170, 36, 14, 'rgba(143,208,255,0.20)'); const e = Math.floor(cl((k - 0.35) * 1.6) * 6); for (let i = 0; i < e; i++) box(134 + i % 3 * 46, 65 + Math.floor(i / 3) * 12, 38, 7, 3, col); }
    } else if (id === 'look' || id === 'eye') {
      const k = t / 3.4 % 1, a = 60 + 180 * (0.5 - 0.5 * Math.cos(k * TAU)); ['#5fd6a8', '#ffb454', '#ff8fb1', '#7db4ff', '#c4a2ff'].forEach((f, i) => { const X = 36 + i * 57, g = cl(1 - Math.abs(a - X) / 34); ball(X, 52, 9 + 9 * g, f, g); }); c.strokeStyle = '#ffffff'; c.lineWidth = 4; c.beginPath(); c.arc(a, 52, 28, 0, TAU); c.stroke(); line([[a + 20, 72], [a + 36, 90]], '#ffffff', 6);
    } else if (id === 'map') {
      const P = [[40, 74], [94, 30], [150, 66], [208, 26], [262, 70]], k = t / 4 % 1 * 4.6; line(P, faint, 3); P.forEach((p, i) => { const g = cl(k - i + 0.6); ball(p[0], p[1], 9 + 3 * cl(1 - Math.abs(k - i)), g > 0.5 ? ['#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c4a2ff'][i] : '#5b7ba6', cl(1 - Math.abs(k - i))); }); const i = Math.min(3, Math.floor(k)), f = ease(k - i), a = P[i], b = P[i + 1]; ball(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f - 4, 5, '#ffffff', 1);
    } else if (id === 'keys' || id === 'words') {
      const W = 'hello world', n = Math.floor(t * 4) % 16; for (let r = 0; r < 2; r++) for (let i = 0; i < 10; i++) { const on = n < W.length && (W.charCodeAt(n) * 7) % 20 === r * 10 + i; box(24 + i * 26 + r * 6, 50 + r * 25, 21, 20, 4, on ? col : 'rgba(140,170,215,0.25)'); } c.textAlign = 'left'; words(W.slice(0, Math.min(n, W.length)) + '▏', 150, 26, 24, ink);
    } else if (id === 'tools') {
      for (let i = 0; i < 4; i++) { const v = 0.5 + 0.42 * Math.sin(t * (0.9 + i * 0.23) + i * 1.7), Y = 16 + i * 24; line([[34, Y], [266, Y]], faint, 5); line([[34, Y], [34 + 232 * v, Y]], col, 5); ball(34 + 232 * v, Y, 8, '#ffffff', 0); }
    } else if (id === 'enter' || id === 'leave' || id === 'fly' || id === 'centre') {
      const k = t / 2.6 % 1, D = id === 'leave' ? 1 - k : k; if (id === 'centre') { const f = ease(k * 1.6), a = 250 - 100 * f, b = 24 + 28 * f; line([[150, 14], [150, 90]], faint, 2); line([[104, 52], [196, 52]], faint, 2); box(a - 18, b - 18, 36, 36, 8, col); } else if (id === 'fly') { const P = []; for (let i = 0; i <= 40; i++) P.push([14 + i * 6.8, 52 - 30 * Math.sin(i / 40 * TAU * 1.3)]); line(P, faint, 3); for (let i = 0; i < 6; i++) ball(40 + i * 46, i % 2 ? 24 : 82, 6, 'rgba(125,180,255,0.55)', 0); const q = P[Math.floor(k * 39)], z = P[Math.floor(k * 39) + 1], h = Math.atan2(z[1] - q[1], z[0] - q[0]); c.save(); c.translate(q[0], q[1]); c.rotate(h); c.fillStyle = '#ffffff'; c.beginPath(); c.moveTo(16, 0); c.lineTo(-11, 9); c.lineTo(-6, 0); c.lineTo(-11, -9); c.fill(); c.restore(); } else for (let i = 0; i < 5; i++) { const z = (i + D) / 5, r = 6 + 62 * z * z * 1.5; c.globalAlpha = cl(1.3 - z); c.strokeStyle = col; c.lineWidth = 1.5 + 3 * z; c.beginPath(); c.roundRect(150 - r * 1.7, 52 - r, r * 3.4, r * 2, 8); c.stroke(); c.globalAlpha = 1; }
    } else if (id === 'journey') {
      const k = t / 1.3, f = Math.floor(k) % 5, g = ease(k % 1 * 2); for (let i = 0; i < 5; i++) { const on = i === f, h = on ? 24 + 12 * g : 20; box(30 + i * 52 - (h - 20) / 2 + 6, 46 - h, h, h * 2 - 4, 6, on ? col : 'rgba(140,170,215,0.28)'); if (i < 4) line([[60 + i * 52, 46], [82 + i * 52, 46]], faint, 2); } box(70, 88, 160, 7, 3, 'rgba(255,212,121,0.35)'); box(70, 88, 160 * (f + g) / 5, 7, 3, col);
    } else if (id === 'alone') {
      const f = Math.floor(t / 1.5) % 3, g = ease(t / 1.5 % 1 * 2.5); for (let i = 0; i < 21; i++) { const q = i % 3, X = 30 + (i % 7) * 40, Y = 20 + Math.floor(i / 7) * 32; c.globalAlpha = q === f ? 1 : 1 - 0.86 * g; ball(X, Y, 11, ['#ff8fb1', '#7db4ff', '#5fd6a8'][q], q === f ? g * 0.8 : 0); c.globalAlpha = 1; }
    } else if (id === 'maths') {
      const k = t / 4.4 % 1 * 4.4, L = ['2', '×', '0.7', '+', '1', '=', '2.4']; L.forEach((q, i) => { const g = cl(k * 1.9 - i * 0.9); if (g > 0) { c.globalAlpha = g; words(q, 34 + i * 39, 52 - 10 * (1 - ease(g)), i === 6 ? 36 : 30, i === 6 ? col : i % 2 ? '#a9bdd6' : ink); c.globalAlpha = 1; } });
    } else if (id === 'lesson') {
      const k = t / 4 % 1; box(52, 12, 196, 80, 10, 'rgba(95,214,168,0.16)'); const P = []; for (let i = 0; i <= 30 * Math.min(1, k * 1.4); i++) P.push([70 + i * 5.3, 74 - 48 * (1 - Math.exp(-i / 9))]); if (P.length > 1) line(P, col, 4); c.fillStyle = '#ffffff'; c.beginPath(); c.moveTo(22, 40); c.lineTo(40, 52); c.lineTo(22, 64); c.fill();
    } else if (id === 'ask') {
      const k = t / 3.4 % 1 * 1.3; ball(48, 52, 22, 'rgba(196,162,255,0.35)', 0.8); words('?', 48, 53, 32, '#ffffff'); if (k > 0.25) for (let i = 0; i < 3; i++) { const e = cl((k - 0.25) * 4 - i); if (e > 0) box(100, 24 + i * 23, (i === 2 ? 110 : 176) * e, 11, 5, i ? 'rgba(196,162,255,0.6)' : col); }
    } else if (id === 'run') {
      const k = t / 2.6 % 1 * 1.25; line([[30, 52], [270, 52]], faint, 4); [30, 90, 150, 210, 270].forEach((X, i) => ball(X, 52, 11, k * 4 >= i ? col : '#5b7ba6', cl(1 - Math.abs(k * 4 - i)))); ball(30 + 240 * cl(k), 52, 6, '#ffffff', 1);
    } else if (id === 'size') {
      const v = 0.5 - 0.5 * Math.cos(t * 1.7), r = 14 + 26 * v; box(150 - r, 52 - r, 2 * r, 2 * r, 8, col); for (const z of [-1, 1]) arrow(150 + z * (r + 8), 52, 150 + z * (r + 34), faint);
    } else if (id === 'cut') {
      const g = ease((t / 2.8 % 1 - 0.3) * 4), P = [60, 105, 150, 195, 240]; P.forEach((X, i) => { const m = i === 2; c.globalAlpha = m ? 1 - 0.75 * g : 1; box(X - 15, 37 - (m ? 26 * g : 0), 30, 30, 7, m ? col : 'rgba(125,180,255,0.6)'); c.globalAlpha = 1; });
    } else if (id === 'save') {
      const g = ease(t / 2.4 % 1 * 1.8); c.strokeStyle = faint; c.lineWidth = 4; c.beginPath(); c.moveTo(104, 62); c.lineTo(104, 90); c.lineTo(196, 90); c.lineTo(196, 62); c.stroke(); box(133, 8 + 44 * g, 34, 28, 6, col);
    } else if (id === 'lock') {
      const g = ease((t / 2.6 % 1) * 3); c.strokeStyle = '#ffffff'; c.lineWidth = 6; c.beginPath(); c.arc(150, 42 - 8 * (1 - g), 15, Math.PI, 0); c.stroke(); box(127, 44, 46, 38, 8, col); ball(150, 62, 5, '#081222', 0);
    } else if (id === 'helix') {
      for (let i = 0; i < 22; i++) { const X = 20 + i * 12.4, a = i * 0.5 + t * 1.6, y1 = 52 + 30 * Math.sin(a), y2 = 52 - 30 * Math.sin(a); line([[X, y1], [X, y2]], ['rgba(255,143,177,0.5)', 'rgba(125,180,255,0.5)', 'rgba(95,214,168,0.5)', 'rgba(255,212,121,0.5)'][i % 4], 3); ball(X, y1, 5, '#ff8fb1', 0); ball(X, y2, 5, '#7db4ff', 0); }
    } else if (id === 'bars') {
      const V = [5, 2, 7, 1, 6, 3, 4], n = Math.floor(t * 2.4) % 26; const A = [...V]; let s = 0; out: for (let i = 0; i < 6; i++) for (let j = 0; j < 6 - i; j++) { if (s++ >= n) break out; if (A[j] > A[j + 1]) [A[j], A[j + 1]] = [A[j + 1], A[j]]; } A.forEach((v, i) => box(38 + i * 33, 96 - v * 12, 26, v * 12, 5, heat(0.15 + v / 8.5)));
    } else if (id === 'cloud') {
      const k = ease(t / 4 % 1 * 1.8); for (let i = 0; i < 24; i++) { const g = i % 3, p = [20 + (i * 73 % 260), 12 + (i * 41 % 80)], q = [[62, 34], [152, 72], [242, 34]][g], X = p[0] + (q[0] - 26 + (i % 4) * 17 - p[0]) * k, Y = p[1] + (q[1] - 14 + Math.floor(i / 12) * 18 - p[1]) * k; box(X, Y, 13, 14, 3, ['#ff8fb1', '#ffb454', '#5fd6a8'][g]); }
    } else if (id === 'weights') {
      for (let r = 0; r < 5; r++) for (let q = 0; q < 14; q++) { const v = 0.5 + 0.5 * Math.sin(r * 2.1 + q * 1.3 + 1.4 * Math.sin(t * 0.8 + r + q * 0.4)); box(24 + q * 18.4, 8 + r * 18.4, 16, 16, 3, heat(v, 0.35 + 0.65 * v)); }
    }
    c.restore();
  }
  // Every choice of the menu: a small moving picture, its name and what it is for.
  const cards = { page: 0, pages: 1 };
  const ROOM_ART = { Live: 'transformer', 'Live network': 'dense', '3-D world': 'enter', 'Tokenization space': 'words', 'Embedding space': 'embed', 'Thought timeline': 'journey', 'Model MRI': 'look', 'Neuron biographies': 'alone', 'Concept search': 'eye', Probes: 'eye', See: 'image', Listen: 'audio', Math: 'maths', 'Agent lab': 'ask', Mindbreaker: 'cut', Tensors: 'weights', Convert: 'size', Edit: 'cut', Compare: 'alone', Calibration: 'bars', Fingerprint: 'weights', Train: 'lesson', 'How it learns': 'lesson', 'Loss landscape': 'lesson', 'Time machine': 'journey', 'Datasets 3-D': 'cloud', 'Data prep': 'cloud', 'Memorisation & privacy': 'lock', Recordings: 'save', Benchmark: 'bars', Models: 'transformer', Algorithms: 'bars', Bioinformatics: 'helix', Tokenizer: 'words', Embeddings: 'embed', Attention: 'transformer', Experts: 'experts', Chat: 'chat', Overview: 'eye' };
  const TOOL_SAY = [
    [/^(Undo|Redo)/, 'leave', 'Go one change back or forward'], [/^Isolate/, 'alone', 'Show only what is chosen'], [/^Hide/, 'alone', 'Put what is chosen out of sight'], [/^Show all/, 'eye', 'Bring everything back into sight'], [/^Expand/, 'size', 'Open or fold the parts of a layer'], [/^Detail/, 'eye', 'How much is drawn: less is faster'],
    [/^Bookmark/, 'save', 'Remember this part to come back to it'], [/^Save layout/, 'save', 'Remember how things stand now'], [/^(Pin run|Compare off)/, 'look', 'Keep this run and see the next one beside it'], [/token/, 'words', 'One word back or on'], [/^Run again/, 'run', 'The same input once more'], [/^(Bigger|Smaller|Size)/, 'size', 'Change the size of what you see'], [/^Clear selection/, 'alone', 'Choose nothing'],
    [/^Silence/, 'cut', 'Switch it off and see how the answer changes'], [/^Clear interventions/, 'leave', 'Undo every change'], [/^Colour/, 'weights', 'What the colours stand for'], [/^Gradient/, 'weights', 'Which parts the answer depended on most'], [/^(Head|Neuron) /, 'cut', 'Turn it up or down and run again'], [/^(Go inside|Layer)/, 'enter', 'Stand among the parts, one layer at a time'], [/^Ride/, 'journey', 'Travel with a word up through the layers'], [/^Overview/, 'leave', 'Step out and see the whole'],
    [/^(Layout|Wall panels)/, 'map', 'Another way to arrange the model'], [/^Flow/, 'run', 'The light that runs along the lines'], [/^Place on/, 'centre', 'Put the model on your table or floor'], [/spin/, 'size', 'Let it turn slowly by itself'], [/^(Lock|Unlock)/, 'lock', 'Keep it fixed where it is'], [/^(Passthrough|Re-align|Forget)/, 'eye', 'How your own room and the model fit together'], [/(shelf|Shelf|link|Link)/, 'save', 'Keep models side by side and join their parts'], [/^(Seated|Comfort|Left-handed)/, 'tools', 'Make it comfortable for you'], [/^(Theme|Quality)/, 'tools', 'How it looks'],
  ];
  function cardList() {
    const L = [], add = (id, name, say, f, on = true, lit = false) => L.push({ id, name, say, f, on: !!on, lit }), shut = (f) => () => { S.menuOpen = false; f(); };
    if (S.vtab === 'rooms') {
      const st = S.state, seen = new Set(), put = (v) => { if (seen.has(v) || !(st.views || []).includes(v)) return; seen.add(v); add(ROOM_ART[v] || 'eye', roomLabel(v), (st.view_hints || [])[st.views.indexOf(v)] || '', shut(() => openRoom(v)), true, v === st.view && !inLobby()); };
      for (const v of ['3-D world', modelView(), 'Algorithms', 'Datasets 3-D', 'Bioinformatics', 'Mindbreaker', ...SPINE]) put(v); for (const [, list] of WINGS) list.forEach(put); return L;
    }
    if (S.vtab === 'tools') {
      for (const [l, f, on] of commands().filter((x) => !/^(Theme|Quality|Left-handed)/.test(x[0])).sort((a, b) => (b[2] ? 1 : 0) - (a[2] ? 1 : 0))) { const q = TOOL_SAY.find((x) => x[0].test(l)) || [0, 'tools', '']; add(q[1], T(l.replace(/: .*/, '')) + (l.includes(': ') ? ': ' + T(l.split(': ')[1]) : ''), q[2] && T(q[2]), f, on); }
      add('lock', T('Console') + ': ' + T(vcon.on ? 'on' : 'off'), T('A small board with the numbers of this place'), vconToggle); return L;
    }
    const lob = inLobby(), steps = !!stepper() || hall.on || netOn();
    add('run', T('Run'), T('Let it work on what goes in, and watch'), shut(runHere), !lob, !!S.state.busy); add('keys', T('What goes in'), T('Change the words, the picture or the numbers it is given'), openInput, !lob); add('journey', T('Journey'), T('From part to part, each explained, with the rest in view'), shut(goJourney), !lob, journey.on);
    add('map', T('World map'), T('Every place there is, and what each one shows'), () => { S.vtab = 'rooms'; cards.page = 0; }); add('ask', T('Ask'), T('Ask the assistant about what you see'), openAsk); add('alone', T('One part alone'), T('Only one kind of part, such as the experts'), openParts, !lob, !!S.isolate);
    add('transformer', T('Choose'), T('Another model, dataset or method'), openPicks); add('maths', T('Equations'), T('The calculation itself, step by step'), openMaths, !lob && viewAction('equations')); add('lesson', T('Lessons'), T('Short lessons with moving pictures'), openLearn);
    add('enter', T('Go in'), T('Stand among the parts; walk away from them to come out'), shut(goDive), !lob && !inside.on); add('leave', T('Step out'), T('See the whole from outside again'), shut(popOut), inside.on); add('fly', T('Dive'), T('Fly through it: point where to go and push the stick'), shut(goFly), !lob, flying());
    add('centre', T('Recenter'), T('Everything in front of you again'), shut(recenterXR)); add('tools', T('Tools'), T('Hide, isolate, compare, resize, save'), () => { S.vtab = 'tools'; cards.page = 0; }); add('words', T('Language'), T('The language of everything you read here'), openLang);
    add('eye', T('Labels') + ': ' + T(S.labelMode === 'off' ? 'off' : 'on'), T('The names written on the parts'), () => labelsSet(S.labelMode === 'off' ? 'all' : 'off'), !lob); add('lock', T('Lock model'), T('Keep it fixed where it is'), toggleLockModel, !lob, ar.lockModel); add('run', T('Pause'), T('Hold everything still, then let it go on'), togglePlay, steps, !S.play);
    if (S.family === 'dataset' && viewAction('edit')) { add('leave', T('Undo'), T('Bring back the last change'), () => editRows('undo', [])); for (const [by, name] of [['label', 'Labels'], ['cluster', 'Clusters']]) add('cloud', T('Colour') + ': ' + T(name), T('Same colour: same group'), () => viewCall('color', { by })); }
    add('leave', T('Exit VR / AR'), T('Take the headset off the model and go back to the page'), () => { if (S.session) S.session.end(); }, !!S.session); return L;
  }
  function topBar(c, W, rr, ink) {
    const it = menuTabs(), w = (W - 40 - (it.length - 1) * 8) / it.length; c.textBaseline = 'middle'; c.textAlign = 'center';
    it.forEach(([id, l], i) => { const r = [20 + i * (w + 8), 20, w, 62], on = (S.vtab || 'quick') === id.slice(4), hot = S.menuHover === menuButtons.length, sure = id === 'tab:home' && homeAt(); c.fillStyle = sure ? '#ffd479' : on ? '#38bdf8' : hot ? 'rgba(56,189,248,0.4)' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.18)'; rr(...r, 16); c.fill(); c.fillStyle = on || sure ? '#06101c' : ink; c.font = '700 25px system-ui, sans-serif'; c.fillText(l, r[0] + w / 2, 52, w - 16); menuButtons.push({ r, id }); }); c.textAlign = 'left';
  }
  function paintCards(c, W, H, rr) {
    const ink = S.lightTheme ? '#0f172a' : '#f4f8ff', soft = S.lightTheme ? '#475569' : '#b7c9e0', t = performance.now() / 1000, L = cardList(), per = 9; cards.pages = Math.max(1, Math.ceil(L.length / per)); cards.page = Math.min(cards.page, cards.pages - 1); topBar(c, W, rr, ink);
    c.fillStyle = soft; c.font = '500 23px system-ui, sans-serif'; c.fillText(homeAt() ? T('Press Home again to leave this place') : S.vtab === 'rooms' ? T('Every place there is, and what each one shows') : S.vtab === 'tools' ? T('What you can do with what is in front of you') : placeSay()[0] || T('Pick a world and go in'), 24, 108, cards.pages > 1 ? 740 : 976);
    if (cards.pages > 1) { [['◀', -1, 790], ['▶', 1, 940]].forEach(([l, d, x]) => { const r = [x, 90, 64, 40], hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? '#38bdf8' : 'rgba(120,170,235,0.28)'; rr(...r, 12); c.fill(); c.fillStyle = ink; c.textAlign = 'center'; c.font = '700 24px system-ui, sans-serif'; c.fillText(l, x + 32, 111); menuButtons.push({ r, f: () => { shelfPage(d); return ' '; }, label: l }); }); c.fillText((cards.page + 1) + ' / ' + cards.pages, 897, 111, 80); c.textAlign = 'left'; }
    L.slice(cards.page * per, (cards.page + 1) * per).forEach((m, i) => {
      const w = 320, h = 200, r = [20 + (i % 3) * 332, 140 + Math.floor(i / 3) * 206, w, h], hot = m.on && S.menuHover === menuButtons.length, col = MOTIONS[m.id] || '#7db4ff'; c.globalAlpha = m.on ? 1 : 0.4;
      c.fillStyle = S.lightTheme ? (hot ? '#dbeafe' : '#ffffff') : hot ? 'rgba(52,88,140,0.98)' : 'rgba(36,54,88,0.96)'; rr(...r, 20); c.fill(); c.fillStyle = S.lightTheme ? '#e8eef7' : 'rgba(8,14,28,0.72)'; rr(r[0] + 8, r[1] + 8, w - 16, 92, 14); c.fill(); if (m.on) motion(c, m.id, r[0] + 26, r[1] + 11, w - 52, 86, t + i * 0.7); else motion(c, m.id, r[0] + 26, r[1] + 11, w - 52, 86, 1.2);
      c.globalAlpha = m.on ? 1 : 0.4; c.strokeStyle = m.lit ? '#5fe3a1' : hot ? '#ffffff' : col; c.lineWidth = m.lit || hot ? 5 : 2.5; rr(...r, 20); c.stroke(); c.textAlign = 'left'; c.textBaseline = 'middle'; c.fillStyle = ink; c.font = '700 26px system-ui, sans-serif'; c.fillText((m.lit ? '● ' : '') + m.name, r[0] + 16, r[1] + 122, w - 32);
      c.fillStyle = soft; c.font = '500 19px system-ui, sans-serif'; const Q = ['']; for (const q of String(m.say || '').split(/\s+/)) { const z = Q[Q.length - 1]; if (z && c.measureText(z + ' ' + q).width > w - 32) Q.push(q); else Q[Q.length - 1] = z ? z + ' ' + q : q; } if (Q.length > 2) { Q.length = 2; Q[1] += ' …'; } Q.forEach((q, k) => c.fillText(q, r[0] + 16, r[1] + 150 + k * 25, w - 32)); c.globalAlpha = 1;
      menuButtons.push({ r, f: m.on ? () => { m.f(); return ' '; } : null, label: m.name });
    });
  }
  // The assistant, asked from inside: about the part you chose, or the place you stand in.
  const asking = { turns: [], busy: false, err: '', wait: false, at: 0, from: 0, typed: '', look: '' };
  function openAsk() { S.askKeys = false; openTab('ask'); }
  function seenNow() {
    const n = S.nodes.get(focus.stack.length ? focus.stack[focus.stack.length - 1].id : S.selected || S.cardOf), [a, b] = placeSay();
    return [a + ': ' + b, inside.on && hall.on ? 'Standing inside layer ' + inside.layer : '', n ? 'Chosen part: ' + partTitle(n) + '. ' + (plainly(n) || '') + ' ' + String(n.d || '').slice(0, 500) : ''].filter(Boolean).join('\n');
  }
  function askNow(q) {
    q = String(q || '').trim(); if (!q || asking.busy) return; asking.err = ''; asking.busy = true; asking.wait = false; asking.typed = ''; S.askKeys = false; asking.q = q; asking.a = ''; S.menuDirty = true;
    ask('learn.ask', { question: q, seen: seenNow() }, (r, err) => { if (err) { asking.busy = false; asking.err = err; S.menuDirty = true; return; } asking.at = performance.now(); setTimeout(askLook, 600); });
  }
  function askLook() {
    if (!asking.busy) return;
    ask('assistant.state', {}, (r, err) => {
      if (err || !r) { asking.busy = false; asking.err = err || ''; S.menuDirty = true; return; }
      const turns = r.turns || []; let from = -1; turns.forEach((x, i) => { if (x.role === 'user') from = i; }); asking.a = turns.slice(from + 1).filter((x) => x.role === 'assistant' && x.text).map((x) => x.text).join('\n\n').replace(/[*_`#]+/g, '').trim();
      asking.wait = (r.confirm || []).length > 0; asking.err = r.look === 'NeedsSetup' ? T('Set up the assistant once in the ModelDive window') : r.error || ''; asking.busy = !!r.busy || asking.wait; asking.page = 0; S.menuDirty = true; if (asking.busy && !(asking.err && !r.busy)) setTimeout(askLook, 700);
    }, true);
  }
  function paintAsk(c, W, H, rr) {
    const ink = S.lightTheme ? '#0f172a' : '#f4f8ff', soft = S.lightTheme ? '#475569' : '#b7c9e0', t = performance.now() / 1000; topBar(c, W, rr, ink);
    const press = (r, text, f, main) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.55)' : main ? '#7c5cd6' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = main ? '#ffffff' : ink; c.font = '600 25px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 20); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: text }); };
    if (S.askKeys) { S.typed = asking.typed; paintKeyboard(c, W, H); return; }
    const n = S.nodes.get(focus.stack.length ? focus.stack[focus.stack.length - 1].id : S.selected || S.cardOf); c.fillStyle = soft; c.font = '500 24px system-ui, sans-serif'; c.fillText(T('About') + ': ' + (n ? partTitle(n) : placeSay()[0] || T('World map')), 24, 112, 976);
    c.fillStyle = S.lightTheme ? '#eef3fa' : 'rgba(8,14,28,0.72)'; rr(20, 136, W - 40, 390, 20); c.fill();
    if (!asking.q) { motion(c, 'ask', 332, 170, 360, 125, t); c.fillStyle = ink; c.font = '700 32px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(T('Ask the assistant about what you see'), 512, 350, 940); c.fillStyle = soft; c.font = '500 24px system-ui, sans-serif'; c.fillText(T('It knows the place you are in and the part you chose'), 512, 396, 940); c.textAlign = 'left'; } else {
      c.fillStyle = '#c4a2ff'; c.font = '700 27px system-ui, sans-serif'; c.fillText(asking.q, 44, 168, W - 90); c.font = '500 26px system-ui, sans-serif'; const R = [], body = asking.err || asking.a || ''; for (const para of body.split('\n')) { let row = ''; for (const w of para.split(/\s+/)) { if (row && c.measureText(row + ' ' + w).width > W - 96) { R.push(row); row = w; } else row = row ? row + ' ' + w : w; } if (row) R.push(row); }
      const per = 9, pages = Math.max(1, Math.ceil(R.length / per)); asking.page = Math.min(asking.page || 0, pages - 1); c.fillStyle = asking.err ? '#ff9d8a' : ink; R.slice(asking.page * per, asking.page * per + per).forEach((l, i) => c.fillText(l, 44, 212 + i * 34, W - 88));
      if (asking.busy) { c.fillStyle = '#ffd479'; c.font = '600 24px system-ui, sans-serif'; c.fillText(asking.wait ? T('It asks for your OK in the ModelDive window') : T('Thinking') + '.'.repeat(1 + Math.floor(t * 2) % 3), 44, R.length ? 508 : 220, W - 90); }
      if (pages > 1) { press([W - 260, 540, 70, 48], '◀', () => { asking.page = Math.max(0, asking.page - 1); }); press([W - 90, 540, 70, 48], '▶', () => { asking.page = Math.min(pages - 1, asking.page + 1); }); c.fillStyle = ink; c.textAlign = 'center'; c.fillText((asking.page + 1) + ' / ' + pages, W - 140, 565, 90); c.textAlign = 'left'; }
    }
    [T('What am I looking at?'), T('What does this part do?'), T('Why is the answer this one?'), T('Explain it as if I were new to this')].forEach((q, i) => press([20 + (i % 2) * 496, 600 + Math.floor(i / 2) * 56, 488, 48], q, () => askNow(q))); press([20, 712, 984, 44], '⌨ ' + T('Write your own question'), () => { S.askKeys = true; asking.typed = ''; }, true);
  }
  // A place that has no 3-D scene of its own shows its page as the window draws it, to read here.
  const pageShot = { img: null, of: '', at: 0, busy: false };
  function openPage() { openTab('page'); pageShot.img = null; pageShot.of = ''; }
  function paintPage(c, W, H, rr) {
    const ink = S.lightTheme ? '#0f172a' : '#f4f8ff', [head, text] = placeSay(), now = performance.now(); topBar(c, W, rr, ink); c.fillStyle = ink; c.font = '800 30px system-ui, sans-serif'; c.fillText(head, 24, 112, 380); c.font = '500 22px system-ui, sans-serif'; c.fillStyle = S.lightTheme ? '#475569' : '#b7c9e0'; c.fillText(text, 420, 112, 580);
    if (!pageShot.busy && (pageShot.of !== S.state.view || now - pageShot.at > 2500)) { pageShot.busy = true; const v = S.state.view; ask('snapshot.view', { view: v, width: 1000, height: 610, theme: S.lightTheme ? 'light' : 'dark' }, (r, err) => { pageShot.busy = false; pageShot.at = performance.now(); pageShot.of = v; const b64 = r && (r.png || r.data || (r.image && r.image.data)); if (err || !b64) { pageShot.err = err || ''; S.menuDirty = true; return; } createImageBitmap(new Blob([Uint8Array.from(atob(b64), (q) => q.charCodeAt(0))], { type: 'image/png' })).then((im) => { if (pageShot.img && pageShot.img.close) pageShot.img.close(); pageShot.img = im; S.menuDirty = true; }).catch(() => {}); }, true); }
    if (pageShot.img) c.drawImage(pageShot.img, 20, 140, W - 40, 600); else { c.fillStyle = ink; c.font = '600 28px system-ui, sans-serif'; c.fillText(pageShot.err || T('Loading…'), 26, 380, W - 60); }
  }
  // The shelf itself, on the menu's canvas.
  function paintShelf(c, W, H, rr) {
    fetchPicks(); const list = (picks.ready ? picks.list.ready : picks.list.models) || [], per = 9, pages = Math.max(1, Math.ceil(list.length / per)), ink = S.lightTheme ? '#0f172a' : '#f4f8ff', t = performance.now() / 1000; picks.page = Math.min(picks.page, pages - 1); c.textAlign = 'left';
    const press = (r, text, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.5)' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = ink; c.font = '700 26px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 16); c.textAlign = 'left'; menuButtons.push({ r, f, label: text }); };
    c.fillStyle = ink; c.font = '800 40px system-ui, sans-serif'; c.fillText(picks.ready ? T('Ready models') : T('AI models'), 218, 42, 270); c.fillStyle = S.lightTheme ? '#475569' : '#a9bdd6'; c.font = '500 21px system-ui, sans-serif'; c.fillText(picks.ready ? T('From Hugging Face, checked to run here') : T('Built-in examples and models on this computer'), 218, 80, 270); if (!inLobby()) press([20, 22, 180, 62], homeAt() ? T('Press again to go home') : '⌂ ' + T('Home'), () => { homeAsk(); return ' '; });
    let right = W - 20; const add = (w, text, f) => { right -= w; press([right, 22, w, 62], text, f); right -= 10; }; add(66, '✕', () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; }); if (pages > 1) { add(58, '▶', () => { shelfPage(1); return ' '; }); c.fillStyle = ink; c.font = '700 24px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText((picks.page + 1) + ' / ' + pages, right - 26, 53, 74); c.textAlign = 'left'; right -= 72; add(58, '◀', () => { shelfPage(-1); return ' '; }); } add(230, picks.ready ? '⌂ ' + T('Mine') : '⬇ ' + T('Ready models'), () => { picks.ready = !picks.ready; picks.page = 0; return ' '; });
    if (!list.length) { c.fillStyle = ink; c.font = '600 28px system-ui, sans-serif'; c.fillText(T('Loading…'), 26, 380); }
    list.slice(picks.page * per, (picks.page + 1) * per).forEach((m, i) => {
      const w = 320, h = 207, r = [20 + (i % 3) * 332, 106 + Math.floor(i / 3) * 218, w, h], idx = menuButtons.length, hot = S.menuHover === idx, id = motionOf(m), on = m.open || m.name === S.state.model, name = m.name.replace(/ \(.*\)$/, '').replace(/\.(gguf|safetensors|onnx|pt|bin)$/i, ''), top = m.example ? m.kind : name, sub = m.example || m.ready ? m.about : m.kind || T('On this computer');
      c.fillStyle = S.lightTheme ? (hot ? '#dbeafe' : '#ffffff') : hot ? 'rgba(52,88,140,0.98)' : 'rgba(36,54,88,0.96)'; rr(...r, 20); c.fill(); c.fillStyle = S.lightTheme ? '#e8eef7' : 'rgba(8,14,28,0.72)'; rr(r[0] + 8, r[1] + 8, w - 16, 108, 14); c.fill(); motion(c, id, r[0] + 12, r[1] + 11, w - 24, 102, t + i * 0.83);
      c.strokeStyle = on ? '#5fe3a1' : hot ? '#ffffff' : MOTIONS[id]; c.globalAlpha = on || hot ? 1 : 0.6; c.lineWidth = on || hot ? 5 : 2.5; rr(...r, 20); c.stroke(); c.globalAlpha = 1; c.textAlign = 'left'; c.textBaseline = 'middle';
      c.fillStyle = ink; c.font = '700 26px system-ui, sans-serif'; c.fillText((on ? '● ' : '') + top, r[0] + 16, r[1] + 137, w - 32); c.fillStyle = S.lightTheme ? '#475569' : '#b7c9e0'; c.font = '500 18px system-ui, sans-serif'; const L = ['']; for (const q of String(sub).split(/\s+/)) { const z = L[L.length - 1]; if (z && c.measureText(z + ' ' + q).width > w - 32) L.push(q); else L[L.length - 1] = z ? z + ' ' + q : q; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((q, k) => c.fillText(q, r[0] + 16, r[1] + 163 + k * 22, w - 32));
      menuButtons.push({ r, f: () => openModel(m), label: top });
    });
  }
  function pickItems(body) {
    fetchPicks(); const v = worldOf(S.state.view) || 'Live', L = [], go = (label, f, on, hint) => L.push([() => { f(); return label; }, label, on !== false, hint]), head = [];
    if (v === 'Algorithms') {
      const A = picks.list.algos || [], fam = picks.at;
      if (!fam) { const m = new Map(); for (const a of A) m.set(a.family, (m.get(a.family) || 0) + 1); for (const [f, n] of m) go('▸ ' + pretty(T(f)) + ' · ' + n, () => { picks.at = f; picks.page = 0; }); }
      else { head.push([() => { picks.at = ''; picks.page = 0; return T('Back'); }, '⟵ ' + T('Back'), true]); for (const a of A) if (a.family === fam) go(a.name, () => onComputer('view.algorithms.run', { id: a.id, play: false }, 'Algorithms')); }
    } else if (v === 'Bioinformatics') {
      for (const [k, name] of LIFE()) go('⌬ ' + name, () => lifeRun(k), true, T('Step by step, worked out from the letters')); for (const [k, name] of [['substitution', T('Change a letter')], ['insertion', T('Add a letter')], ['deletion', T('Remove a letter')]]) go('✎ ' + name, () => lifeRun('mutation', { kind: k }), true, T('Mutation'));
      go('⌬ ' + T('Run the protein model'), () => onComputer('view.bioinformatics.run', {}, v)); go('⌬ ' + T('Protein model'), () => onComputer('view.bioinformatics.tab', { tab: 'structure' }, v));
      const a = viewAction('algorithm'), p = a && (a.params || []).find((x) => x.name === 'id'); for (const x of (p && (p.enum || p.choices)) || []) go(pretty(x), () => onComputer('view.bioinformatics.algorithm', { id: x }, v));
    } else if (v === 'Datasets 3-D') {
      go('∷ ' + T('Show a sample dataset'), () => onComputer('view.datasets_3_d.sample', {}, v)); for (const [how, name] of [['map', T('Show as a map')], ['table', T('Show as a table')]]) go(name, () => onComputer('view.datasets_3_d.arrange', { how }, v)); for (const m of ['pca', 'umap', 'tsne']) go(T('Projection method') + ': ' + m.toUpperCase(), () => onComputer('view.datasets_3_d.method', { method: m }, v)); for (const m of ['kmeans', 'hdbscan']) go(T('Clustering') + ': ' + m, () => onComputer('view.datasets_3_d.cluster', { method: m }, v)); for (const m of ['label', 'cluster', 'outlier', 'length']) go(T('Colour') + ': ' + pretty(m), () => onComputer('view.datasets_3_d.color', { by: m }, v));
    } else {
      // A cell model: which cells, and what is done to them.
      if (S.nodes.has('cellgemma_core')) for (const n of S.nodes.values()) if (n.k === 'context' || n.k === 'perturbation') { const a = viewAction('cell'), key = n.k === 'context' ? 'context' : 'kind', p = a && (a.params || []).find((x) => x.name === key), o = (p && (p.enum || p.choices)) || [], w = o[+n.id.split('_')[1]]; if (w) go('◉ ' + (n.l || pretty(w)), () => onComputer('view.live.cell', { [key]: w }, 'Live')); }
      for (const m of picks.list.models || []) go((m.open || m.name === S.state.model ? '● ' : '◆ ') + (m.kind ? m.kind + ' · ' : '') + m.name.replace(/ \(.*\)$/, ''), () => openModel(m), true, m.about || T('On this computer'));
      if (modelView() === 'Live') go('⌨ ' + T('Prompt'), () => { S.vtab = 'keys'; }, true, T('Write your own words for the model'));
    }
    const per = v === 'Live' ? 9 : 14 - head.length, pages = Math.max(1, Math.ceil(L.length / per)); picks.page = Math.min(picks.page, pages - 1);
    body.push(...head, ...L.slice(picks.page * per, (picks.page + 1) * per)); if (pages > 1) body.push([() => { picks.page = (picks.page + 1) % pages; return T('Next'); }, T('Next') + ' ⟶ ' + (picks.page + 1) + '/' + pages, true]);
  }
  // What a part does, in a sentence anyone can read.
  const touching = (n) => { const L = []; for (const e of S.edges.values()) if (/^ct/.test(e.id) && (e.a === n.id || e.b === n.id)) { const o = S.nodes.get(e.a === n.id ? e.b : e.a); if (o && o.l) L.push([e.w || 0, o.l]); } return L.sort((a, b) => b[0] - a[0]).slice(0, 4).map((x) => x[1]); };
  const residueOf = (n) => { let best = n, far = 1e9; for (let i = 0; ; i++) { const c = S.nodes.get('ca' + i); if (!c) break; const d = len(sub(c.p, n.p)); if (d < far) { far = d; best = c; } } return best; };
  function plainly(n) {
    const r = roleOf(n); if (n.k === 'head') return r >= 0 ? [T('Copies from the word just before'), T('Resting: it looks at the first word when it has nothing to do'), T('Looks at the word itself'), T('Continues a pattern seen earlier'), T('Finds the same word earlier in the text'), T('Fixes on one particular word'), T('Spreads its attention over many words')][r] : T('Looks back at earlier words and brings over what it needs');
    if (/^F/.test(n.id)) return T('Rewrites each word with what the model has learned'); if (n.k === 'layer') return T('One step of the model: every word passes through it');
    if (n.k === 'terrain') return T('What the model has learned: each height is the size of its weights'); if (n.id === 'embed') return T('Turns each word into numbers the model can work with'); if (n.k === 'field' || n.k === 'neuron') return T('The numbers flowing through here, one point each');
    if (n.k === 'residue') { const near = touching(n); return T('One amino acid of the chain') + (near.length ? '  ↔  ' + near.join(', ') : ''); }
    if (rich.kind === 'algorithm') return String(S.title || '').split(' — ').slice(1).join(' — '); return /^(stream|token|kv|estar|traj)$/.test(n.k) ? T('A word on its way up through the layers') : '';
  }
  // Leaf through what a place holds: models, algorithms, datasets, proteins, one after the other.
  // The processes of life, each worked out from a sequence of letters.
  const LIFE = () => [['replication', T('DNA replication')], ['transcription', T('Transcription')], ['splicing', T('Splicing')], ['translation', T('Translation')], ['folding', T('Folding (simplified model)')], ['mutation', T('Mutation')], ['pcr', T('PCR')], ['digest', T('Restriction digest and gel')], ['crispr', T('CRISPR-Cas9')], ['compare', T('Compare two sequences')]];
  const lifeNow = () => (/^life-(\w+)/.exec(S.family || '') || [])[1] || 'replication';
  const lifeRun = (process, more) => { S.play = true; onComputer('view.bioinformatics.life', { process, ...more }, 'Bioinformatics'); };
  const leaf = { Live: 0, Algorithms: -1, 'Datasets 3-D': 0, Bioinformatics: 0 };
  function shelfOf(v) {
    fetchPicks();
    if (v === 'Algorithms') { const A = picks.list.algos || []; if (leaf[v] < 0) leaf[v] = Math.max(0, A.findIndex((a) => (S.title || '').startsWith(a.name))); return A.map((a) => [a.name, () => onComputer('view.algorithms.run', { id: a.id, play: false }, v)]); }
    if (v === 'Datasets 3-D') return [['sentences', T('Sentences')], ['colours', T('Colours')], ['cities', T('Cities')], ['messages', T('Messages')]].map(([k, name]) => [name, () => onComputer('view.datasets_3_d.sample', { name: k }, v)]);
    if (v === 'Bioinformatics') return [...LIFE().map(([k, name]) => [name, () => lifeRun(k)]), ...[['example', T('Protein model')], ['insulin', T('Human Insulin')], ['gfp', T('GFP Fluorophore')], ['hemoglobin', T('Hemoglobin Beta')], ['p53', T('p53 Tumor Suppressor')], ['lysozyme', 'P61626']].map(([k, name]) => [name, () => onComputer('view.bioinformatics.show', { name: k }, v)])];
    return (picks.list.models || []).map((m) => [(m.kind ? m.kind + ' · ' : '') + m.name, () => openModel(m)]);
  }
  function turnPage(d) { const v = worldOf(S.state.view) || 'Live', L = shelfOf(v); if (v === 'Live') leaf[v] = Math.max(0, (picks.list.models || []).findIndex((m) => m.open || m.name === S.state.model)); if (!L.length) { toast(T('Loading…')); return; } leaf[v] = (Math.max(0, leaf[v]) + d + L.length) % L.length; const [name, go] = L[leaf[v]]; go(); toast(name + '   ' + (leaf[v] + 1) + ' / ' + L.length, 3500); }
  // Run what is here, again, on the computer.
  function runHere() {
    const v = S.state.view; S.play = true;
    if (v === 'Algorithms') onComputer('view.algorithms.run', { play: false }, v); else if (rich.kind === 'life') lifeRun(lifeNow()); else if (v === 'Bioinformatics') onComputer('view.bioinformatics.run', {}, v); else if (v === '3-D world' && viewAction('build')) onComputer('view.3_d_world.build', {}, v); else if (v === 'Datasets 3-D') onComputer([...S.nodes.values()].some((n) => n.k === 'point') ? 'view.datasets_3_d.cluster' : 'view.datasets_3_d.sample', S.nodes.has('about') ? { method: 'kmeans' } : {}, v); else if (S.state.busy) call('view.live.stop', {}); else if (S.nodes.has('cellgemma_core')) onComputer('view.live.cell', {}, v); else if (v === 'Live network' || !hall.on && S.nodes.size) { liveFirst(0, true); } else runLiveInVR();
  }
  // What is on now, in one line: the thing, what kind it is, and what it is doing.
  function nowLine() {
    if (homeAt() && !inLobby()) return [T('Press Home again to leave this place'), '', '#ffd479'];
    if (inLobby()) return [T('Pick a world and go in'), '', '#ffd479'];
    const t = String(S.title || '').split(' — '), w = worldOf(S.state.view), tl = S.timeline, at = tl && tl.count > 1 && stepper() ? tl.position + ' / ' + tl.count : '';
    const what = w === 'Live' ? [S.state.kind, S.state.model_title || S.state.model].filter(Boolean).join(' · ') : [T((PLACES.find((x) => x[0] === w) || [])[1] || S.state.view || ''), w === 'Algorithms' ? t[0] : w === 'Bioinformatics' ? (rich.kind === 'life' ? t[0] : (S.nodes.get('title') || {}).l || '') : String(S.source || '').split(/[\\/]/).pop()].filter((x, i, a) => x && a.indexOf(x) === i).join(' · ');
    if (netOn() && net.stages.length && S.connected && !S.pendingCalls) { const i = netAt(), n = net.n; return [what, ...(i < n ? [(S.play ? '▶ ' : '❚❚ ') + Math.max(0, i + 1) + ' / ' + n, S.play ? '#7de3a0' : '#ffd479'] : [T('Ready'), '#9fb4ff'])]; }
    const does = !S.connected ? ['◌ ' + T('Connecting…'), '#ff8f8f'] : S.pendingCalls > 0 && !S.state.busy ? ['◌ ' + T('Loading…'), '#ffd479'] : S.state.busy ? ['● ' + T('Running'), '#7de3a0'] : S.play && stepper() ? ['▶ ' + at, '#7de3a0'] : at ? ['❚❚ ' + at, '#ffd479'] : [T('Ready'), '#9fb4ff'];
    return [what, ...does];
  }
  // A small desk of buttons that stays in front of you: what is on now, and what you need most.
  const dock = { c: null, u: null, v: null, cv: null, tex: null, key: '', hover: -1, aims: new Map(), pokes: new Map(), off: 0, at: 0 };
  // One stop after the other: the model glides so that the part at work stands before you, larger,
  // with what it does in words; the rest stays in view. At the end it is back where it stood.
  const journey = { on: false, i: 0, at: 0, stops: [], was: null, spot: null, y: null };
  function journeyStops() {
    const L = [];
    if (netOn() && net.stages.length) {
      const mid = (f) => { const P = [...S.nodes.values()].filter((n) => !n.local && f(n)); return P.length ? [0, 1, 2].map((k) => P.reduce((a, n) => a + n.p[k], 0) / P.length) : null; };
      const a = mid((n) => /^I\d/.test(n.id)); if (a) L.push({ p: a, r: 0.3, front: -0.5, head: T('What goes in'), say: net.words || '' });
      net.stages.forEach((q, i) => L.push({ p: mid((n) => n.id.startsWith('C' + i + '.') || n.id.startsWith('U' + i + '.') || n.id === 'L' + i) || [q.x, 0, 0], r: 0.35, front: i + 0.8, head: q.name || q.op, say: q.say }));
      const z = mid((n) => /^K\d/.test(n.id)); if (z) L.push({ p: z, r: 0.35, front: net.n + 1.4, head: T('Answer'), say: net.best ? String(net.best.l) : '' });
    } else if (hall.on) {
      const top = [...S.nodes.values()].filter((n) => n.k === 'layer' && n.t && n.t.layer != null).sort((a, b) => a.t.layer - b.t.layer), n = Math.min(8, top.length), lens = (l) => { const q = S.nodes.get('LT' + l); return q ? stripPct(String(q.l || q.d || '').split(' · ')[0]) : ''; };
      L.push({ p: [0, hall.Y(0), 0], r: hall.R * 0.8, y: hall.Y(0), head: T('What goes in'), say: S.lastPrompt || '' });
      for (let k = 0; k < n; k++) { const q = top[Math.round(k * (top.length - 1) / Math.max(1, n - 1))], w = lens(q.t.layer); L.push({ p: [0, q.p[1], 0], r: hall.R * 0.8, y: q.p[1], head: T('layer') + ' ' + (q.t.layer + 1) + ' / ' + top.length, say: T('One step of the model: every word passes through it') + (w ? ' → ' + w : '') }); }
      let out = ''; for (const i of hall.ang.keys()) { const n = S.nodes.get('t' + i); if (n && n.c !== '#96beff') out += n.l || ''; } L.push({ p: [0, hall.top, 0], r: hall.R * 0.8, y: hall.top, head: T('Answer'), say: out.trim() });
    }
    return L;
  }
  function goJourney() {
    if (journey.on) { endJourney(); return; } const h = S.lastHeadPose; if (stepper()) { stepScene(1, 0); S.speed = Math.min(S.speed, 0.5); S.play = true; return; }
    const L = journeyStops(); if (!h || !L.length || inside.on) { toast(T('Run something first: its calculation appears here')); return; }
    journey.stops = L; journey.i = 0; journey.at = 0; journey.on = true; journey.was = { pos: [...place.pos], scale: place.scale }; journey.spot = [h.p[0] + h.fw[0] * 1.7, h.p[1] - 0.12, h.p[2] + h.fw[2] * 1.7]; S.play = true; ar.lockModel = false;
  }
  function endJourney() { journey.on = false; journey.y = null; journey.back = journey.was; if (netOn()) net.front = net.n + 1.4; }
  function journeyStep(dt) {
    const glide = (pos, sc) => { const k = 1 - Math.exp(-dt * 2.6); place.scale += (sc - place.scale) * k; for (let i = 0; i < 3; i++) place.pos[i] += (pos[i] - place.pos[i]) * k; };
    if (!journey.on) { const b = journey.back; if (b) { if (S.needPlace || grabs.size) { journey.back = null; return; } glide(b.pos, b.scale); if (len(sub(b.pos, place.pos)) < 0.01) journey.back = null; } return; }
    if (inside.on || inLobby() || grabs.size || !hall.on && !netOn()) { journey.on = false; journey.y = null; return; }
    if (S.menuOpen) return; const q = journey.stops[journey.i], sc = Math.max(journey.was.scale, Math.min(journey.was.scale * 1.9, 0.62 / q.r)), c = turned(q.p.map((v) => v * sc), place.yaw); glide(sub(journey.spot, c), sc);
    if (q.y != null) journey.y = journey.y == null ? q.y : journey.y + (q.y - journey.y) * (1 - Math.exp(-dt * 3));
    if (q.front != null) net.front = journey.at === 0 && journey.i === 0 ? -0.9 : Math.min(q.front, net.front + dt * 0.9 * S.speed);
    if (S.play) journey.at += dt * S.speed; if (journey.at > 4.2) { journey.at = 0.001; if (++journey.i >= journey.stops.length) endJourney(); }
  }
  const trip = { cv: null, tex: null, key: '' };
  function drawJourney(proj, view) {
    const h = S.lastHeadPose; if (!journey.on || S.menuOpen || !h) return; const q = journey.stops[journey.i], n = journey.stops.length, part = Math.min(1, journey.at / 4.2), key = [journey.i, Math.round(part * 40), S.lang].join();
    if (!trip.cv) { trip.cv = document.createElement('canvas'); trip.cv.width = 1024; trip.cv.height = 220; trip.tex = gl.createTexture(); } gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, trip.tex);
    if (key !== trip.key) {
      trip.key = key; const c = trip.cv.getContext('2d'); c.clearRect(0, 0, 1024, 220); c.fillStyle = 'rgba(12,20,38,0.93)'; c.beginPath(); c.roundRect(4, 4, 1016, 212, 28); c.fill(); c.strokeStyle = '#ffd479'; c.lineWidth = 3; c.stroke(); c.textAlign = 'center'; c.textBaseline = 'middle'; c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr';
      c.fillStyle = '#ffd479'; c.font = '800 42px system-ui, sans-serif'; c.fillText(q.head, 512, 48, 960); c.fillStyle = '#f4f8ff'; c.font = '500 32px system-ui, sans-serif'; const L = ['']; for (const w of String(q.say).replace(/\s+/g, ' ').split(' ')) { const k = L.length - 1; if (L[k] && c.measureText(L[k] + ' ' + w).width > 960) L.push(w); else L[k] = L[k] ? L[k] + ' ' + w : w; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((t, i) => c.fillText(t, 512, 100 + i * 38, 960));
      const w = 960 / n; for (let i = 0; i < n; i++) { c.fillStyle = 'rgba(140,170,215,0.28)'; c.beginPath(); c.roundRect(32 + i * w, 184, w - 8, 12, 6); c.fill(); const k = i < journey.i ? 1 : i === journey.i ? part : 0; if (k > 0) { c.fillStyle = '#ffd479'; c.beginPath(); c.roundRect(32 + i * w, 184, Math.max(6, (w - 8) * k), 12, 6); c.fill(); } }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, trip.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    const p = [journey.spot[0], h.p[1] + 0.62, journey.spot[2]], f = norm([h.p[0] - p[0], 0, h.p[2] - p[2]]), W = 0.62;
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, p); gl.uniform3fv(quadProg.u.uU, [f[2] * W, 0, -f[0] * W]); gl.uniform3fv(quadProg.u.uV, [0, W * 220 / 1024, 0]); gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
  // One kind of part by itself: the experts, the heads, one kind of layer. The rest is put away.
  function partKinds() {
    const G = new Map(), add = (k, name, id) => { if (!G.has(k)) G.set(k, { name, ids: [] }); G.get(k).ids.push(id); };
    for (const n of S.nodes.values()) {
      if (n.local || /^P\./.test(n.id)) continue; const m = /^[CU](\d+)\./.exec(n.id);
      if (netOn() && m) { const q = net.stages[+m[1]]; if (q) add('net' + (q.name || q.op), q.name || q.op, n.id); }
      else if (n.k === 'head') add('head', T('Heads'), n.id); else if (n.k === 'expert') add('expert', T('experts'), n.id); else if (n.k === 'neuron') add('neuron', T('neurons'), n.id);
      else if (/^F\d/.test(n.id)) add('mlp', T('MLP neuron').replace(/ .*/, ''), n.id); else if (n.k === 'kv' || /^KV/.test(n.id)) add('kv', 'KV', n.id); else if (n.k === 'terrain') add('terrain', T('Weights and the file'), n.id); else if (n.k === 'token' || n.k === 'stream') add('token', T('tokens'), n.id); else if (n.k === 'layer') add('layer', T('layers'), n.id); else if (/^LT/.test(n.id)) add('lens', T('Logit lens'), n.id);
    }
    return G;
  }
  function openParts() { S.vtab = 'only'; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  function onlyPart(k) { const g = k && partKinds().get(k); S.only = g ? k : null; S.isolate = g ? new Set(g.ids) : null; S.dirty = true; S.labelsDirty = true; net.wantAt = 0; S.menuOpen = false; S.vtab = 'quick'; }
  const SPEEDS = [0.25, 0.5, 1, 2, 4], pace = (d) => { S.speed = SPEEDS[Math.max(0, Math.min(4, SPEEDS.indexOf(S.speed) + d))]; };
  // Home is one press away from losing your place, so it asks for a second one.
  let homeWas = -1e9; const homeAt = () => performance.now() - homeWas < 3500;
  function homeAsk() { if (homeAt()) { homeWas = -1e9; goHome(); } else homeWas = performance.now(); dock.key = ''; S.menuDirty = true; }
  const dockRows = () => Math.max(1, Math.ceil(dockItems().length / 6));
  // Four rows, always the same: where you are, how you move, what runs, what explains. A button
  // never gives its place to another: lit while it is on, dim (no action) while it cannot be used.
  function dockItems() {
    if (inLobby()) return [...PLACES.map(([v, name, , c]) => [T(name), () => goPlace(v), false, c, 1]), ['◎ ' + T('World map'), () => openTab('rooms'), false, '#c4a2ff', 1], ['✦ ' + T('Ask'), openAsk, false, '#c4a2ff', 1],
      ['▷ ' + T('Start here'), openLearn, false, '#ffd479'], ['⌖ ' + T('Recenter'), () => { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; }, false], ['↩ ' + T('Back'), canBack() ? backToSpot : null, false, '#7de3a0'], ['🌐 ' + T('Language'), openLang, false], ['⚒ ' + T('Tools'), () => openTab('tools'), false], ['☰ ' + T('Menu'), () => toggleMenu(), false]];
    const steps = !!stepper() || hall.on || netOn() || tok.on, busy = !!S.state.busy, eq = !!viewAction('equations'), out = inside.on || focus.stack.length > 0;
    return [
      ['⌂ ' + T('Home'), homeAsk, homeAt(), '#ffd479'], ['◀ ' + T('Previous'), () => turnPage(-1), false, '#9fb4ff'], ['☷ ' + T('Choose'), openPicks, false, '#9fb4ff', 1], [T('Next') + ' ▶', () => turnPage(1), false, '#9fb4ff'], ['◎ ' + T('World map'), () => openTab('rooms'), false, '#9fb4ff', 1], ['↩ ' + T('Back'), canBack() ? backToSpot : null, false, '#9fb4ff'],
      ['≋ ' + T('Go in'), () => (inside.on ? goDeeper() : goDive()), dive.on && !fly.on, '#7de3ff', 1], ['⟵ ' + T('Step out'), out ? () => (inside.on ? popOut() : focusOut(true)) : null, false, '#7de3ff'], ['➤ ' + T('Dive'), goFly, flying(), '#7de3ff'], ['➶ ' + T('Journey'), goJourney, journey.on, '#ffd479', 1], ['◫ ' + T('One part alone'), openParts, !!S.isolate, '#ff8fb1'], ['⌖ ' + T('Recenter'), () => recenterXR(), false, '#7de3ff'],
      ['↻ ' + T('Run'), busy && S.state.view === 'Live' ? () => call('view.live.stop', {}) : runHere, busy, '#7de3a0', 1], ['❚❚ ' + T('Pause'), steps ? togglePlay : null, !S.play, '#7de3a0'], ['− ' + T('Slower'), S.speed > SPEEDS[0] ? () => pace(-1) : null, false, '#7de3a0'], [T('Speed') + '  ' + S.speed + '×', () => { S.speed = 1; }, S.speed !== 1, '#7de3a0'], ['+ ' + T('Faster'), S.speed < SPEEDS[SPEEDS.length - 1] ? () => pace(1) : null, false, '#7de3a0'], ['✎ ' + T('What goes in'), openInput, false, '#96beff', 1],
      ['✦ ' + T('Ask'), openAsk, false, '#c4a2ff', 1], ['∑ ' + T('Equations'), eq ? openMaths : null, false, '#c4a2ff'], ['▷ ' + T('Lessons'), openLearn, false, '#c4a2ff'], ['⚒ ' + T('Tools'), () => openTab('tools'), false, '#c4a2ff'], ['🌐 ' + T('Language'), openLang, false, '#c4a2ff'], ['☰ ' + T('Menu'), () => toggleMenu(), false, '#c4a2ff'],
    ];
  }
  function openTab(tab) { S.vtab = tab; cards.page = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // While you move, the console and the line above you are put away: following you, they covered
  // the way. They are back, in reach, as soon as you stand still.
  const away = { rig: null, still: 9, go: 0 };
  function dockPlace(dt) {
    const h = S.lastHeadPose; if (!h || S.menuOpen) return;
    const went = away.rig ? len(sub(rig.pos, away.rig)) : 0; away.rig = [...rig.pos]; away.go = dt > 0 && went / dt > 0.25 ? away.go + 1 : 0;
    if (away.go > 2) { away.still = 0; dock.c = null; dock.hover = -1; dock.aims.clear(); } else away.still += dt;
    if (away.still < 0.6) return;
    const D = 0.62, spot = (f) => [h.p[0] + f[0] * D, h.p[1] - 0.56, h.p[2] + f[2] * D];
    if (dock.c) { const d = [dock.c[0] - h.p[0], 0, dock.c[2] - h.p[2]], l = len(d) || 1, lost = l > 1.1 || l < 0.3 || dot(d, h.fw) / l < 0.62 || Math.abs(dock.c[1] - h.p[1] + 0.56) > 0.3; dock.off = lost ? dock.off + dt : 0; if (dock.off < 0.35 && !dock.moving) return; dock.moving = true; }
    const to = spot(h.fw), k = dock.c ? Math.min(1, dt * 9) : 1; dock.c = dock.c ? dock.c.map((x, i) => x + (to[i] - x) * k) : to;
    if (len(sub(dock.c, to)) < 0.02) dock.moving = false;
    const f = norm([dock.c[0] - h.p[0], 0, dock.c[2] - h.p[2]]), W = 0.29, st = Math.sin(0.78), ct = Math.cos(0.78); dock.u = [-f[2] * W, 0, f[0] * W]; const R = W * (74 + 128 * dockRows()) / 1024; dock.v = [f[0] * st * R, ct * R, f[2] * st * R];
  }
  function dockPick(o, d) {
    if (S.menuOpen || !dock.c) return null; const n = cross(dock.u, dock.v), q = dot(n, d); if (Math.abs(q) < 1e-9) return null; const t = dot(n, sub(dock.c, o)) / q; if (t < 0) return null;
    const r = sub([0, 1, 2].map((i) => o[i] + d[i] * t), dock.c), a = dot(r, dock.u) / dot(dock.u, dock.u), b = dot(r, dock.v) / dot(dock.v, dock.v); if (Math.abs(a) > 1.04 || Math.abs(b) > 1.1) return null;
    return { dock: (() => { const y = (1 - b) / 2 * (74 + 128 * dockRows()) - 74; return y < 0 ? 99 : Math.min(5, Math.max(0, Math.floor((a + 1) * 3))) + 6 * Math.min(dockRows() - 1, Math.floor(y / 128)); })(), t };
  }
  function dockPress(i, src) { const now = performance.now(), it = dockItems()[i]; if (!it || now - dock.at < 350) return; dock.at = now; dock.key = ''; if (src) haptic(src, it[1] ? 0.6 : 0.15); if (!it[1]) return; try { it[1](); } catch (e) { console.error('dock:', e); } }
  function dockPoke(frame) {
    if (S.menuOpen || !dock.c || !frame.getJointPose) return;
    for (const src of frame.session.inputSources) {
      const j = src.hand && src.hand.get('index-finger-tip'), p = j && frame.getJointPose(j, S.refSpace); if (!p) continue;
      const t = p.transform.position, n = norm(cross(dock.u, dock.v)), d = dot(n, sub([t.x, t.y, t.z], dock.c)), was = dock.pokes.get(src); dock.pokes.set(src, d);
      if (was == null || !(was > 0.004 && d <= 0.004 && d > -0.06)) continue;
      const hit = dockPick([0, 1, 2].map((i) => [t.x, t.y, t.z][i] + n[i] * 0.1), n.map((x) => -x)); if (hit) dockPress(hit.dock, src);
    }
  }
  function drawDock(proj, view) {
    if (S.menuOpen || !dock.c) return; const it = dockItems(), now = performance.now(), say = now - (dock.sayAt || 0) > 240 || !dock.say ? (dock.sayAt = now, dock.say = nowLine()) : dock.say, key = it.map((x) => x[0] + (x[2] ? 1 : 0) + (x[1] ? 1 : 0)).join('|') + dock.hover + S.lightTheme + say.join('|'); gl.activeTexture(gl.TEXTURE0);
    if (key !== dock.key) {
      dock.key = key; if (!dock.cv) { dock.cv = document.createElement('canvas'); dock.cv.width = 1024; dock.tex = gl.createTexture(); }
      const DH = 74 + 128 * Math.ceil(it.length / 6); dock.cv.height = DH; const c = dock.cv.getContext('2d'); c.clearRect(0, 0, 1024, DH); c.textAlign = 'center'; c.textBaseline = 'middle'; c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr';
      c.fillStyle = 'rgba(16,26,46,0.94)'; c.beginPath(); c.roundRect(0, 0, 1024, DH, 34); c.fill();
      c.font = '700 34px system-ui, sans-serif'; c.fillStyle = say[2]; c.textAlign = 'right'; const sw = say[1] ? c.measureText(say[1]).width + 30 : 0; c.fillText(say[1], 998, 40); c.textAlign = say[1] ? 'left' : 'center'; c.fillStyle = say[1] ? '#f2f7ff' : say[2]; c.fillText(say[0], say[1] ? 26 : 512, 40, 970 - sw); c.textAlign = 'center'; c.save(); c.translate(0, 74);
      it.forEach(([t, f, on, col, main], i) => {
        const x = (i % 6) * 170.6 + 4, y = 6 + Math.floor(i / 6) * 128, hot = f && i === dock.hover; col = col || '#7890be';
        c.globalAlpha = f ? 1 : 0.38; c.fillStyle = hot ? 'rgba(56,120,190,0.96)' : on ? col : 'rgba(34,52,84,0.95)'; c.beginPath(); c.roundRect(x, y, 163, 116, 22); c.fill(); if (main && !on && !hot) { c.globalAlpha = 0.3; c.fillStyle = col; c.fill(); c.globalAlpha = 1; }
        c.strokeStyle = col; c.lineWidth = main || hot ? 5 : 2.5; c.stroke(); c.fillStyle = on && !hot ? '#081222' : '#f2f7ff'; c.font = (main || on ? '700' : '600') + ' 27px system-ui, sans-serif'; c.fillText(t, x + 81, y + 60, 150); c.globalAlpha = 1;
      });
      c.restore();
      gl.bindTexture(gl.TEXTURE_2D, dock.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dock.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, dock.tex);
    gl.uniform3fv(quadProg.u.uC, dock.c); gl.uniform3fv(quadProg.u.uU, dock.u); gl.uniform3fv(quadProg.u.uV, dock.v); gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
  // A new session or a new scene: where you locked it, else at its own place, in front of you.
  function enterPlace() {
    if (inside.on) { ar.lockModel = false; return; }   // one stands in it already, at its own size
    // Only a place that was locked comes back. Any other left the size and the spot of a visit long
    // ago over the new scene: one woke up thirty times too small, or far away.
    const was = { pos: [...place.pos], yaw: place.yaw, scale: place.scale };
    ar.lockModel = false; if (loadPlacement() && ar.lockModel) { S.needPlace = false; return; }
    ar.lockModel = false; Object.assign(place, was);
    if (S.session && S.lastHeadPose && worldOf(S.state.view)) { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; }
    placeFront();
  }
  function radius() { if (hall.on) return Math.max(hall.R * 1.2, hall.top * 0.6); let r = 0; for (const n of S.nodes.values()) r = Math.max(r, len(n.p)); return r; }

  function poseOf(space, frame) { const p = space && frame.getPose(space, S.refSpace); return p ? p.transform : null; }

  // A controller you put down: the headset goes on giving a place for it, a guess beside your face.
  // It is hidden, its beam too, until it is touched or seen again.
  const downs = new Map(), down = (src) => { const d = downs.get(src); return !!(d && d.off); };
  function watchDowns(frame) {
    const all = [...frame.session.inputSources], hands = all.some((x) => x.hand), h = S.lastHeadPose, now = performance.now();
    for (const src of downs.keys()) if (!all.includes(src)) downs.delete(src);
    for (const src of all) {
      if (src.hand || !src.gamepad || src.targetRayMode !== 'tracked-pointer') continue;
      const d = downs.get(src) || { since: 0, off: false, at: null, moved: now }; downs.set(src, d);
      const q = frame.getPose(src.gripSpace || src.targetRaySpace, S.refSpace), t = q && q.transform.position, g = src.gamepad;
      const used = [...g.buttons].some((b) => b && (b.pressed || b.touched || b.value > 0.02)) || [...g.axes].some((a) => Math.abs(a) > 0.1);
      if (t) { const at = turned(sub([t.x, t.y, t.z], rig.pos), -rig.yaw); if (!d.at || len(sub(at, d.at)) > 0.004) { d.at = at; d.moved = now; } }
      const face = t && h && len(sub([t.x, t.y, t.z], h.p)) < 0.2;
      if (used || !(!q || q.emulatedPosition || face || (hands && now - d.moved > 2000))) { d.since = 0; d.off = false; continue; }
      d.since = d.since || now; d.off = now - d.since > 400;
    }
  }

  function rayOf(src, frame) {
    if (down(src)) return null;
    const p = poseOf(src.targetRaySpace, frame);
    if (!p) return null;
    const m = p.matrix;
    return { o: [m[12], m[13], m[14]], d: [-m[8], -m[9], -m[10]] };
  }

  // The button a hand means: the one under its beam, or the one it left within the last fifth of
  // a second (closing the fingers or pulling the trigger moves the beam).
  const aims = new WeakMap();
  function aimAt(src, i) { const a = aims.get(src) || { i: -1, prev: -1, at: 0 }; if (i !== a.i) { a.prev = a.i; a.i = i; a.at = performance.now(); aims.set(src, a); } }
  function menuAim(src, mh) {
    if (!S.menuOpen) return -1;
    const a = aims.get(src), i = mh ? mh.menu : a ? a.i : -1;
    return a && a.prev >= 0 && a.prev < menuButtons.length && performance.now() - a.at < 200 && a.i !== a.prev ? a.prev : i;
  }
  function onSelectStart(e) {
    S.primary = e.inputSource;
    const ray = rayOf(e.inputSource, e.frame);
    const mh = ray && pickMenu(ray.o, ray.d);
    const over = menuAim(e.inputSource, mh);
    if (mh || over >= 0) { S.frame = e.frame; learn.held = e.inputSource; if (mh) S.menuCursor = [mh.px, mh.py]; if (over >= 0) menuPress(over, e.inputSource); else dragMenu(e.inputSource, mh); return; }
    { const dk = ray && dockPick(ray.o, ray.d), a = dock.aims.get(e.inputSource); if (dk || (!S.menuOpen && a && performance.now() - a.at < 200)) { selecting.set(e.inputSource, { dock: dk ? dk.dock : a.i, t: 1 }); haptic(e.inputSource, 0.2); return; } }
    if (flying()) { fly.src = e.inputSource; fly.at = null; const on = ray && pick(ray.o, ray.d); fly.tap = { at: performance.now(), hit: on && on.node ? on : null, ray }; return; }
    if (ar.align.mode === 'touch') { const p = touchPoint(e.inputSource, e.frame); if (p) alignPoint(p); return; }
    if (ar.placing) { placeAtReticle(e.inputSource, e.frame); return; }
    const wh = ray && wbPick(ray.o, ray.d);
    if (wh) { if (wbPress(wh)) haptic(e.inputSource, 0.4); else if (S.session && wb.pose && wb.pose.c) { wb.drag = { src: e.inputSource, t: wh.t, off: sub(wb.pose.c, [0, 1, 2].map((i) => ray.o[i] + ray.d[i] * wh.t)) }; haptic(e.inputSource, 0.3); } return; }
    const lit = lits.get(e.inputSource), hit = lit && lit.hit && performance.now() - lit.at < 120 ? lit.hit : ray && (pick(ray.o, ray.d) || pickPlace(ray.o, ray.d));
    if (!hit && S.menuOpen && S.vtab === 'part') { S.menuOpen = false; S.vtab = 'quick'; S.menuDirty = true; }
    if (hit) { hit.from = { t: performance.now(), d: ray && ray.d, at: roomAt(e.inputSource, e.frame) }; selecting.set(e.inputSource, hit); if (hit.timeline != null) choose(hit); if (hit.node) haptic(e.inputSource, 0.25); }
    else {
      // Hands and gaze have no menu button: two quick pinches on empty space open the menu.
      const now = performance.now();
      const hand = e.inputSource.handedness;   // two pinches by one hand; one by each is holding the model
      if (S.menuOpen && boardOn()) return;   // a hand that slips beside a lesson does not end it
      if (S.menuOpen) { S.menuOpen = false; S.vtab = 'quick'; S.menuDirty = true; S.lastEmpty = 0; return; }   // beside the menu: it closes
      if (!dive.on && now - (S.lastEmpty || 0) < 450 && S.lastHand === hand && !grabs.size) { toggleMenu(); S.lastEmpty = 0; return; }
      S.lastEmpty = now; S.lastHand = hand; S.tap = ray && { src: e.inputSource, t: now, ray };
      startGrab(e.inputSource, e.frame, true);
      // Held still for half a second: the eight quick things, around the hand.
      const at = !inLobby() && !dive.on && pinchPoint(e.inputSource, e.frame); S.hold = at ? { src: e.inputSource, at, t: now } : null;
    }
  }

  function onSelectEnd(e) {
    if (learn.held === e.inputSource) { learn.held = null; learn.key = ''; }
    if (dropMenu(e.inputSource)) return;
    if (S.hold && S.hold.src === e.inputSource) S.hold = null;
    if (fly.src === e.inputSource) {
      fly.src = null; fly.at = null; const t = fly.tap; fly.tap = null;
      // A quick press on a part, in flight, is a question about it: stop there and show its card.
      if (t && t.hit && performance.now() - t.at < 320) { fly.v = [0, 0, 0]; haptic(e.inputSource, 0.4); choose(t.hit); openCard(t.hit.node, [0, 1, 2].map((k) => t.ray.o[k] + t.ray.d[k] * t.hit.t * place.scale)); }
      return;
    }
    if (radial.on && radial.src === e.inputSource) { radialClose(true); grabs.delete(e.inputSource); selecting.delete(e.inputSource); return; }
    const pg = partGrabs.get(e.inputSource);
    if (pg) { partGrabs.delete(e.inputSource); selecting.delete(e.inputSource); releasePart(pg); return; }
    const hit = selecting.get(e.inputSource);
    selecting.delete(e.inputSource);
    grabs.delete(e.inputSource);
    // In the 3-D world a short press on the bare floor walks there too (a long one takes hold).
    const tap = S.tap; S.tap = null;
    if (tap && tap.src === e.inputSource && !hit && performance.now() - tap.t < 320 && inside.on && !dive.on && room.kind === 'world' && S.style === 'world' && !S.menuOpen) {
      const y = tap.ray.d[1], far = y < -0.05 ? (place.pos[1] - tap.ray.o[1]) / y : 0;
      if (far > 0 && far < 9) walkTo([0, 1, 2].map((k) => tap.ray.o[k] + tap.ray.d[k] * far));
    }
    // A button answers when it is let go: a pinch that moved away was a pull, not a press.
    if (hit && hit.dock != null) { dockPress(hit.dock, e.inputSource); return; }
    if (hit && hit.place) { haptic(e.inputSource, 0.5); goPlace(hit.place); return; }
    if (hit && hit.node && hit.node.id === 'path' && S.family === 'way' && inside.on) { const ray = rayOf(e.inputSource, e.frame); if (ray) { S.menuOpen = false; const at = [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * hit.t * place.scale), c = place.pos[0]; at[0] = Math.max(c - 0.3, Math.min(c + 0.3, at[0])); walkTo(at); } return; }
    // Only a short press with a still hand asks about a part. Inside a model there is a part behind
    // everything you do, and a pull to move opened its card in your face.
    if (hit && hit.timeline == null && !pressed(hit, e)) return;
    if (hit && hit.timeline == null) {
      choose(hit);
      const n = hit.node, ray = n && !portalOf(n) && !/^(cloud|star)$/.test(n.k) && rayOf(e.inputSource, e.frame);
      if (ray) openCard(n, [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * hit.t * place.scale)); else if (S.menuOpen && S.vtab === 'part') { S.menuOpen = false; S.vtab = 'quick'; }
    }
  }

  // Where the hand is in the room, whatever the world does.
  function roomAt(src, frame) { const h = handAt(src, frame); return h ? turned(sub(h.at, rig.pos), -rig.yaw) : null; }
  function pressed(hit, e) {
    const f = hit.from; if (!f) return true; const at = roomAt(e.inputSource, e.frame), ray = rayOf(e.inputSource, e.frame);
    return performance.now() - f.t < (dive.on ? 350 : 600) && !(f.at && at && len(sub(at, f.at)) > 0.03) && !(f.d && ray && dot(norm(f.d), norm(ray.d)) < 0.99);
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
  function startGrab(src, frame, inAir) { if (inLobby()) return; if (handAt(src, frame)) grabs.set(src, { air: !!inAir }); }
  // Where a hand is: the pinch (hands), else the grip.
  function handAt(src, frame) {
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) return null;
    const m = p.matrix, at = src.hand ? pinchPoint(src, frame) : [m[12], m[13], m[14]];
    return at ? { at, yaw: Math.atan2(-m[8], -m[10]) } : null;
  }

  const partGrabs = new Map();
  // What the hands do may fail without taking the picture with it.
  function safely(what, f) { try { f(); } catch (e) { if (S.failed !== what + e.message) { S.failed = what + e.message; console.error(what + ':', e); } for (const m of [grabs, selecting, partGrabs]) m.clear(); S.two = null; S.grabKey = ''; } }
  function updateGrabs(frame, dt) {
    // Parts in hand follow the hand (model space); a pinch held on a part and moved > 3 cm
    // turns into a grab (hands and gaze have no grip button).
    for (const [src, hit] of selecting) {
      if (!(hit.node || hit.place || hit.dock != null) || partGrabs.has(src)) continue;
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      // In the room, not in the world: flying past a part is not moving the hand.
      const at = turned(sub([p.position.x, p.position.y, p.position.z], rig.pos), -rig.yaw);
      if (!hit.at0) { hit.at0 = at; hit.t0 = performance.now(); }
      else if (hit.node && selecting.size + grabs.size < 2 && movable(hit.node) && (!dive.on || hit.t * place.scale < 1.2) && performance.now() - hit.t0 > 380 && len(sub(at, hit.at0)) <= 0.03) {
        // Held still for a moment: the part is in your hand.
        const g = grabPart(hit.node, src); g.reach = hit.t * place.scale; partGrabs.set(src, g); haptic(src, 0.9); toast('✋ ' + partTitle(hit.node), 1500);
      }
      else if (len(sub(at, hit.at0)) > 0.045 && performance.now() - hit.t0 > 160) {
        // Two hands hold the model. One moves you, unless it holds a part you chose before (or, among
        // the parts, any): the model fills the view, and moving must not tear pieces off it.
        if (selecting.size + grabs.size < 2 && hit.node && canPull(hit.node) && (inside.on || S.selected === hit.node.id || dataPoint(hit.node) || mbPiece(hit.node)) && (!dive.on || hit.t * place.scale < 1.2)) { const g = grabPart(hit.node, src); g.reach = hit.t * place.scale; partGrabs.set(src, g); }
        else { selecting.delete(src); startGrab(src, frame, true); }
      }
    }
    const inv = M.invert(modelMatrix());
    for (const [src, g] of partGrabs) {
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      // The part stays on the beam, as far away as you took it.
      const ray = g.reach > 0.12 && rayOf(src, frame);
      g.ray = ray || rayOf(src, frame);
      if (dataPoint(g.node)) { const o = dropTarget(g), id = o && o.c !== g.node.c ? o.id : null; if (id !== g.over) { g.over = id; if (id) { haptic(src, 0.4); toast('→ ' + swatchName(o), 1500); } } }
      if (mbPiece(g.node)) mbAsk(g);
      holdPart(g, M.point(inv, ray ? [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * g.reach) : [p.position.x, p.position.y, p.position.z]));
    }
    if (partGrabs.size === 2) {
      // Two hands on parts: stretch = scale the (first) part's group.
      const [[sa], [sb]] = [...partGrabs];
      const pa = poseOf(sa.gripSpace || sa.targetRaySpace, frame), pb = poseOf(sb.gripSpace || sb.targetRaySpace, frame);
      if (pa && pb) { const span = len(sub([pa.position.x, pa.position.y, pa.position.z], [pb.position.x, pb.position.y, pb.position.z])); const g = [...partGrabs.values()][0]; for (const h of partGrabs.values()) h.two = true; if (!g.span0) g.span0 = span; for (const id of g.ids) S.scale[id] = Math.max(0.2, Math.min(8, (g.scale0 || 1) * span / g.span0)); offs.dirty = true; }
    }
    const now = [];
    for (const [src, g] of grabs) { const h = handAt(src, frame); if (h) now.push([src, g, h]); }
    // Every time a hand joins or lets go, start again from where the model is now (else it jumps).
    const key = now.map((x) => (x[0].handedness || '?') + x[0].targetRayMode).join('+'), p0 = () => ({ pos: [...place.pos], yaw: place.yaw, scale: place.scale });
    if (key !== S.grabKey) { S.grabKey = key; S.two = null; for (const [, g, h] of now) { g.at = h.at; g.yaw = h.yaw; g.place = p0(); g.gain = 0; g.rig0 = [...rig.pos]; } }
    const one = now.length === 1 && now[0][1].air && !dive.on ? now[0] : null; airStep(one, dt);
    if (!now.length || dive.on || one || ar.lockModel) return;
    const about = (from, at0, at1, da, k) => { const r = turned(sub(from.pos, at0), da); place.pos = [at1[0] + r[0] * k, at1[1] + r[1] * k, at1[2] + r[2] * k]; place.yaw = from.yaw + da; place.scale = from.scale * k; };
    if (now.length >= 2) {
      const a = now[0][2].at, b = now[1][2].at, span = Math.max(0.02, len(sub(a, b))), angle = Math.atan2(b[0] - a[0], b[2] - a[2]), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
      if (!S.two) S.two = { span, angle, mid, place: p0() };
      const t = S.two, k = Math.min(40, Math.max(0.05, t.place.scale * span / t.span)) / t.place.scale;
      about(t.place, t.mid, mid, angle - t.angle, k);
    } else {
      // Out of reach, a small pull brings it a long way: up to four times the hand's movement.
      const [, g, h] = now[0], eye = S.lastHeadPose, away = eye ? Math.hypot(g.place.pos[0] - eye.p[0], g.place.pos[2] - eye.p[2]) - modelReach() : 0;
      if (!g.gain) g.gain = Math.min(4, Math.max(1, away / 0.5));
      // Only the hand's own movement is multiplied, not the steps you take while holding.
      const walked = sub(rig.pos, g.rig0);
      about(g.place, g.at, h.at.map((v, i) => g.at[i] + walked[i] + (v - g.at[i] - walked[i]) * g.gain), h.yaw - g.yaw, 1);
    }
    keepNear();
  }

  const stickState = new WeakMap();
  // Either stick: closer and away; left sideways goes round the model, right sideways turns you by
  // steps. Right stick forward while pointing at the floor aims a jump, letting go jumps; inside, forward and back = one layer up or down. B up, A down.
  // X = go in or out, Y = menu. With one controller only: its stick does both sticks' work, and
  // pressing the stick goes in or out. While a grip holds the model, that stick resizes it.
  // Sticks are axes 2 and 3; older controllers have a touchpad (axes 0 and 1), used while pressed.
  function stickOf(gp, raw) { const a = gp.axes, b = gp.buttons; if (a.length >= 4 && (b[3] || !b[2])) return [a[2] || 0, a[3] || 0]; const on = b[2] && (raw ? b[2].touched : b[2].pressed); return on ? [a[0] || 0, a[1] || 0] : [0, 0]; }
  const jump = { src: null, to: null };
  function sticks(frame, dt) {
    let walk = [0, 0];
    const kinds = new Set();
    // One controller alone does everything two do.
    const solo = [...frame.session.inputSources].filter((x) => !x.hand && x.gamepad && x.targetRayMode === 'tracked-pointer' && !down(x)).length === 1;
    for (const src of frame.session.inputSources) {
      kinds.add(src.hand ? 'hands' : src.targetRayMode === 'transient-pointer' ? 'gaze+pinch' : src.targetRayMode === 'gaze' ? 'gaze' : 'controllers');
      const gp = src.gamepad;
      if (!gp || src.hand || src.targetRayMode !== 'tracked-pointer') continue;
      let st = stickState.get(src);
      if (!st) { st = { menuWas: false, axWas: false, turned: false, tipped: false }; stickState.set(src, st); }
      const [x, y] = flying() || ar.lockMe ? [0, 0] : stickOf(gp), hand = S.lefty ? (src.handedness === 'left' ? 'right' : 'left') : src.handedness;   // left-handed: the two swap work
      const both = !!gp.buttons[5];   // A and B, or X and Y
      // Holding the model, the same hand's stick makes it larger and smaller.
      if (grabs.has(src) && !grabs.get(src).air && !dive.on && !ar.lockModel) { if (Math.abs(y) > 0.2) { const m = toModel(), k = Math.exp(-y * dt * 1.4), z = Math.max(0.05, Math.min(40, place.scale * k)) / place.scale, h0 = place.pos[1]; if (m) { place.pos = [m.c[0] + (place.pos[0] - m.c[0]) * z, h0, m.c[2] + (place.pos[2] - m.c[2]) * z]; place.scale *= z; S.grabKey = ''; } } continue; }
      // A part in this hand: the stick makes it larger and smaller.
      if (partGrabs.has(src)) { if (Math.abs(y) > 0.2) { for (const id of partGrabs.get(src).ids) S.scale[id] = Math.max(0.2, Math.min(8, (S.scale[id] || 1) * Math.exp(-y * dt * 1.6))); offs.dirty = true; } continue; }
      const m1 = solo && !inside.on && toModel(), round = m1 && S.lastHeadPose && dot(m1.dir, S.lastHeadPose.fw) > 0.35;
      if (hand === 'left' && !(solo && dive.on)) walk = [Math.abs(x) > 0.2 ? x : 0, Math.abs(y) > 0.2 ? y : 0];
      else {
        if (round && Math.abs(x) > 0.25 && Math.abs(x) > Math.abs(y)) walk = [x, walk[1]];   // alone, it also goes round the model
        else if (!st.turned && Math.abs(x) > 0.7 && Math.abs(x) > Math.abs(y)) { st.turned = true; blinkNow(); rigTurn(-Math.sign(x) * Math.PI / 6); }
        else if (Math.abs(x) < 0.4) st.turned = false;
        if (dive.on) { if (Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x) && !walk[1]) walk = [walk[0], y]; }   // swim where you look
        else if (inside.on) { if (Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x) && !walk[1]) walk = [walk[0], y]; }   // forwards, and back out
        else if (jump.src !== src && Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x)) {
          // Pointed at the floor, pushing forward aims a jump; pointed anywhere else, either stick
          // brings you closer and takes you away.
          const r = y < 0 && rayOf(src, frame), floor = r && r.d[1] < -0.25 && !pick(r.o, r.d); if (floor) { if (y < -0.7) jump.src = src; } else if (!walk[1]) walk = [walk[0], y];
        } else if (jump.src === src && Math.abs(y) < 0.3) { if (jump.to) { blinkNow(); haptic(src, 0.4); rigTo(jump.to[0], jump.to[2]); } jump.src = jump.to = null; }
        // B goes up, A goes down, for as long as they are held.
        if (solo && both) { const down = !!(gp.buttons[3] && gp.buttons[3].pressed); if (down && !st.stickWas) { if (inside.on) popOut(); else if (!inLobby() && !ar.lockMe) goDive(); } st.stickWas = down; }
        // One controller alone: its B, tapped, is the menu button; held, it goes up.
        const b5 = both && gp.buttons[5].pressed; if (b5 && !st.b5At) st.b5At = performance.now(); if (!b5 && st.b5At) { if (solo && performance.now() - st.b5At < 280) toggleMenu(); st.b5At = 0; }
        const lift = ar.lockMe ? 0 : both ? (b5 && !(solo && performance.now() - st.b5At < 280) ? 1 : 0) - (gp.buttons[4].pressed && menuAim(src) < 0 ? 1 : 0) : 0;
        if (lift && dive.on) S.diveUp = lift; else if (lift && !inside.on) rise(lift * 1.1 * dt); else if (lift && !st.lifted && layerCount() > 1) elevator(lift); st.lifted = !!lift;
      }
      const ax = !!(gp.buttons[4] && gp.buttons[4].pressed);
      if (ax && !st.axWas) {
        const over = menuAim(src);
        if (over >= 0) menuPress(over, src);
        else if (hand === 'left') { if (inside.on) popOut(); else if (!inLobby() && !ar.lockMe) goDive(); }
        else if (!both) recenterXR();
      }
      st.axWas = ax;
      // No B or Y (Index, Vive, Windows headsets keep it for themselves): pressing the stick or
      // the middle of the touchpad opens the menu.
      const has = !!gp.buttons[5], pad = !gp.buttons[3] && gp.buttons[2], alt = gp.buttons[3] || gp.buttons[2], mid = !pad || Math.hypot(gp.axes[0] || 0, gp.axes[1] || 0) < 0.4;
      const mb = has ? hand === 'left' && gp.buttons[5].pressed : !!(alt && alt.pressed && mid);
      if (mb && !st.menuWas) toggleMenu();
      st.menuWas = mb;
    }
    S.inputs = [...kinds].join(', ');
    S.caps.hands = S.caps.hands || kinds.has('hands');
    S.caps.controllers = S.caps.controllers || kinds.has('controllers');
    S.caps.transient_pointer = S.caps.transient_pointer || kinds.has('gaze+pinch');
    const h = S.lastHeadPose, moving = Math.min(1, Math.hypot(walk[0], walk[1]));
    // Comfort vignette: the view narrows while the stick moves you (eases in and out).
    comfort.k += ((comfort.on ? moving * 0.5 : 0) - comfort.k) * Math.min(1, dt * 8);
    if (h && dive.on) {
      const k = 5 * dt, side = [-h.fw[2], 0, h.fw[0]], up = S.diveUp || 0; S.diveUp = 0;
      if (moving || up) dive.v = dive.v.map((v, i) => v + ((h.look[i] * -walk[1] + side[i] * walk[0] + (i === 1 ? up : 0)) * Math.max(4, Math.min(6.5, 0.35 * place.scale)) - v) * Math.min(1, k));
      comfort.k = Math.max(comfort.k, comfort.on ? Math.min(0.45, len(dive.v) / 10) : 0);
    } else if (h && moving && !ar.lockMe) {
      if (inside.ride && inside.ride.walk) inside.ride = null;
      // Towards the model when it is in front of you, else where you look; sideways goes round it.
      const m = toModel(), ahead = !inside.on && m && dot(m.dir, h.fw) > 0.35, v = (inside.on ? Math.max(1.8, Math.min(6, 0.3 * place.scale)) : 1.8) * dt;
      if (ahead) { closer(-walk[1] * v, m); if (walk[0] && !dive.on) rigOrbit(walk[0] * dt * 1.1, toModel()); }
      else rigMove([(-h.fw[2] * walk[0] - h.fw[0] * walk[1]) * v, 0, (h.fw[0] * walk[0] - h.fw[2] * walk[1]) * v]);
    }
    if (h && !inside.on && !ar.lockMe) stayNear(h); if (h && inside.on && !dive.on) walkedOut(h);
    if (S.spin && !ar.lockModel && !grabs.size && !inside.on) place.yaw += 0.28 * dt;
  }
  // Far enough from its middle, you are outside again: no button is needed to leave.
  const leftIt = () => { popOut('lost'); toast(T('You are outside again'), 2500); };
  function walkedOut(h) { if (hall.on && !(inside.ride && inside.ride.walk) && Math.hypot(h.p[0] - place.pos[0], h.p[2] - place.pos[2]) > 1.3 * place.scale) leftIt(); }
  // Where the model's middle is, from you: distance and direction along the floor.
  function toModel() {
    if (inLobby()) return null; const h = S.lastHeadPose; if (!h) return null; const b = modelBox(), k = turned((b.c || [0, 0, 0]).map((v) => v * place.scale), place.yaw), c = [place.pos[0] + k[0], 0, place.pos[2] + k[2]];
    const d = [c[0] - h.p[0], 0, c[2] - h.p[2]], far = Math.max(1e-4, len(d)); return { c, far, dir: far < 0.02 ? [...h.fw] : d.map((v) => v / far), r: b.r * place.scale };
  }
  // Walk round it, still facing it.
  function rigOrbit(a, m) { const h = S.lastHeadPose; if (!h || !m || !a) return; const q = turned([h.p[0] - m.c[0], 0, h.p[2] - m.c[2]], a); rigMove([m.c[0] + q[0] - h.p[0], 0, m.c[2] + q[2] - h.p[2]]); rigTurn(a); }
  function rise(d) { const y = Math.max(-2.2, Math.min(2.6, rig.pos[1] + d)); if (y !== rig.pos[1]) rigMove([0, y - rig.pos[1], 0]); }
  // Closer (or away); close enough to touch it, you go in.
  function closer(d, m) {
    if (!m || !d) return;
    if (d > 0 && hall.on && !dive.on && m.far - d < m.r * 0.8) {
      // At its wall: only if you keep on do you go in.
      const now = performance.now(); if (now - (S.wallAt || 0) > 2500) { S.wall = 0; toast(T('Keep going to enter'), 2000); } S.wallAt = now; S.wall += d;
      if (S.wall > 0.7) { S.wallAt = 0; goDive(); air.v = [0, 0, 0]; } return;
    }
    const least = 0; d = Math.min(d, Math.max(0, m.far - least)); rigMove(m.dir.map((v) => v * d));
  }
  // One hand in the air (a pinch, or the trigger): you move and the model stays where it is. Sideways
  // goes round it, towards you comes closer, up and down lowers and raises you. Let go and it glides out.
  const air = { v: [0, 0, 0], held: null };
  function airStep(one, dt) {
    const [src, g, h] = one || []; if (!one) air.held = null;
    const m = toModel(); if (!m || dive.on || (ar.lockModel && S.mode === 'immersive-ar')) {   // locked in your room: you walk round it yourself
      air.v = [0, 0, 0]; return; }
    let want = null;
    if (one) {
      const r = turned(sub(h.at, rig.pos), -rig.yaw), was = air.held === src ? g.room : null; g.room = r; air.held = src;
      if (was) { const d = turned(sub(r, was), rig.yaw); want = [-(d[0] * m.dir[0] + d[2] * m.dir[2]) * Math.min(4, Math.max(1.2, m.far / 0.5)), (d[0] * -m.dir[2] + d[2] * m.dir[0]) / Math.max(0.3, 0.45 * m.far) * -1.3, -d[1] * 1.8].map((v) => v / Math.max(0.004, dt)); }
    }
    const k = Math.min(1, dt * 18); air.v = air.v.map((v, i) => (want ? v + (want[i] - v) * k : v * Math.exp(-dt * 4)));
    if (Math.abs(air.v[1]) > 0.004) rigOrbit(air.v[1] * dt, m); if (Math.abs(air.v[2]) > 0.004) rise(air.v[2] * dt); if (Math.abs(air.v[0]) > 0.004) closer(air.v[0] * dt, m);
  }
  // However you move, the model stays in sight: at most five metres from its edge.
  function stayNear(h) {
    // Not while the model is in your hands: your own hand would then carry it further at every
    // step (it ran away without end); the model is kept within reach instead (keepNear).
    if (!S.session || ar.lockModel || grabs.size) return;
    if (inLobby()) { const f = Math.hypot(h.p[0], h.p[2]); if (f > 2.2) rigMove([h.p[0] * (2.2 / f - 1), 0, h.p[2] * (2.2 / f - 1)]); return; }
    const d = [place.pos[0] - h.p[0], 0, place.pos[2] - h.p[2]], far = len(d), max = modelReach() + 5;
    if (far > max) rigMove(d.map((v) => v * (1 - max / far)));

  }
  function keepNear() { const h = S.lastHeadPose; if (!h) return; const d = [place.pos[0] - h.p[0], 0, place.pos[2] - h.p[2]], far = len(d), max = modelReach() + 5; if (far > max) { place.pos[0] = h.p[0] + d[0] * max / far; place.pos[2] = h.p[2] + d[2] * max / far; } place.pos[1] = Math.max(-30, Math.min(30, place.pos[1])); }
  function modelReach() { const now = performance.now(); if (!modelReach.at || now - modelReach.at > 500) { const b = modelBox(), c = b.c || [0, 0, 0]; modelReach.at = now; modelReach.r = b.r + Math.hypot(c[0], c[2]); } return modelReach.r * place.scale; }
  // The arc of a jump: thrown from the hand, it lands on the floor.
  function jumpArc(frame, out) {
    jump.to = null; if (!jump.src) return;
    const ray = rayOf(jump.src, frame); if (!ray) return;
    let p = ray.o, v = ray.d.map((x) => x * 5); const pts = [p]; if (!(p[1] > 0.05)) return;
    for (let i = 0; i < 60; i++) { const q = [p[0] + v[0] * 0.03, p[1] + v[1] * 0.03, p[2] + v[2] * 0.03]; v = [v[0], v[1] - 9.8 * 0.03, v[2]]; if (q[1] <= 0) { const f = p[1] / Math.max(1e-6, p[1] - q[1]); p = [p[0] + (q[0] - p[0]) * f, 0, p[2] + (q[2] - p[2]) * f]; pts.push(p); jump.to = p; break; } pts.push(p = q); }
    const col = jump.to ? [0.35, 0.85, 1, 0.9] : [1, 0.4, 0.35, 0.7];
    for (let i = 0; i + 1 < pts.length; i++) out.push(...pts[i], ...col, ...pts[i + 1], ...col);
    if (jump.to) for (const r of [0.1, 0.28]) for (let i = 0; i < 40; i++) { const a = i / 40 * TAU, b = (i + 1) / 40 * TAU; out.push(p[0] + r * Math.cos(a), 0.02, p[2] + r * Math.sin(a), ...col, p[0] + r * Math.cos(b), 0.02, p[2] + r * Math.sin(b), ...col); }
  }

  // ------------------------------------------------------------------------------------------
  // Hands and controllers: the WebXR input profiles' own models (client/models, MIT). The hand is
  // one skin on the 25 joints the headset tracks; the controller's buttons, stick, trigger and
  // grip move as yours do. Controllers without a model here get a plain smooth one.
  const FINGERS = ['index', 'middle', 'ring', 'pinky'];
  const JOINTS = ['wrist', 'thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip', ...FINGERS.flatMap((f) => ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'].map((j) => f + '-finger-' + j))];
  const smin = (a, b, k) => { const h = Math.max(0, k - Math.abs(a - b)) / k; return Math.min(a, b) - h * h * k * 0.25; };
  // A capsule whose ends have their own radii.
  const cone = (x, y, z, c) => { const [a, b, ra, rb] = c, bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2], px = x - a[0], py = y - a[1], pz = z - a[2], t = Math.max(0, Math.min(1, (px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz + 1e-12))); return Math.hypot(px - bx * t, py - by * t, pz - bz * t) - ra - (rb - ra) * t; };
  function surfaceNet(f, lo, hi, cell, bones) {
    const N = [0, 1, 2].map((i) => Math.ceil((hi[i] - lo[i]) / cell) + 1), [nx, ny, nz] = N, at = (i, j, k) => i + nx * (j + ny * k), d = new Float32Array(nx * ny * nz);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) d[at(i, j, k)] = f(lo[0] + i * cell, lo[1] + j * cell, lo[2] + k * cell);
    const id = new Int32Array(d.length).fill(-1), v = [], idx = [], C = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    let count = 0;
    for (let k = 0; k + 1 < nz; k++) for (let j = 0; j + 1 < ny; j++) for (let i = 0; i + 1 < nx; i++) {
      const q = C.map((c) => d[at(i + c[0], j + c[1], k + c[2])]); let n = 0, p = [0, 0, 0];
      for (const [a, b] of E) if ((q[a] < 0) !== (q[b] < 0)) { const t = q[a] / (q[a] - q[b]); n++; for (let m = 0; m < 3; m++) p[m] += C[a][m] + (C[b][m] - C[a][m]) * t; }
      if (!n) continue;
      p = [lo[0] + (i + p[0] / n) * cell, lo[1] + (j + p[1] / n) * cell, lo[2] + (k + p[2] / n) * cell];
      const e = 0.0012, g = norm([f(p[0] + e, p[1], p[2]) - f(p[0] - e, p[1], p[2]), f(p[0], p[1] + e, p[2]) - f(p[0], p[1] - e, p[2]), f(p[0], p[1], p[2] + e) - f(p[0], p[1], p[2] - e)]), o = f(...p);
      p = [p[0] - g[0] * o, p[1] - g[1] * o, p[2] - g[2] * o]; id[at(i, j, k)] = count++; v.push(...p, ...g, ...bones(p));
    }
    const quad = (a, b, c, e, flip) => { if (a < 0 || b < 0 || c < 0 || e < 0) return; flip ? idx.push(a, c, b, b, c, e) : idx.push(a, b, c, b, e, c); };
    for (let k = 1; k + 1 < nz; k++) for (let j = 1; j + 1 < ny; j++) for (let i = 1; i + 1 < nx; i++) {
      const s0 = d[at(i, j, k)] < 0;
      if (s0 !== d[at(i + 1, j, k)] < 0) quad(id[at(i, j - 1, k - 1)], id[at(i, j, k - 1)], id[at(i, j - 1, k)], id[at(i, j, k)], !s0);
      if (s0 !== d[at(i, j + 1, k)] < 0) quad(id[at(i - 1, j, k - 1)], id[at(i - 1, j, k)], id[at(i, j, k - 1)], id[at(i, j, k)], !s0);
      if (s0 !== d[at(i, j, k + 1)] < 0) quad(id[at(i - 1, j - 1, k)], id[at(i, j - 1, k)], id[at(i - 1, j, k)], id[at(i, j, k)], !s0);
    }
    return { v, idx };
  }
  const skinProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec2 aUv; layout(location=3) in vec4 aBone; layout(location=4) in vec4 aW; layout(location=5) in vec3 aCol;
     uniform mat4 uProj, uView, uB[25]; out vec3 vNor, vCol, vWorld; out vec2 vUv; out float vDist; flat out float vPart;
     void main() {
       mat4 B = uB[int(aBone.x + 0.5)] * aW.x + uB[int(aBone.y + 0.5)] * aW.y + uB[int(aBone.z + 0.5)] * aW.z + uB[int(aBone.w + 0.5)] * aW.w;
       vec4 w = B * vec4(aPos, 1.0); vNor = mat3(B) * aNor; vCol = aCol; vUv = aUv; vWorld = w.xyz; vec4 v = uView * w; vDist = -v.z; gl_Position = uProj * v; vPart = aBone.x;
     }`,
    `in vec3 vNor, vCol, vWorld; in vec2 vUv; in float vDist; flat in float vPart; uniform float uPinch; uniform float uHot[25]; uniform int uHand; uniform sampler2D uTex; out vec4 o;
     ` + LIGHT.replace(/float grain = [^;]*;/, 'float grain = 1.0;') + `
     void main() {
       // For a hand, vUv is (how far past the wrist, how much of a pinching fingertip).
       vec3 N = normalize(vNor), E = normalize(uEye - vWorld); float rim = pow(1.0 - max(0.0, dot(N, E)), 2.6);
       vec3 c = uHand == 1 ? vCol : vCol * texture(uTex, vUv).rgb; float hot = uHand == 1 ? uPinch * vUv.y : uHot[int(vPart + 0.5)];
       c = mix(c, vec3(1.0, 0.72, 0.32), hot * 0.6);
       vec3 l = shade(c, N, vWorld, uHand == 1 ? 0.6 : 0.5, 0.0, hot * 0.3, vDist);
       o = vec4(l + rim * vec3(0.30, 0.52, 0.80) * (uHand == 1 ? 0.5 : 0.3), uHand == 1 ? 1.0 - smoothstep(-0.012, 0.016, vUv.x) : 1.0);
     }`
  );
  // Vertices are 19 numbers: place, normal, uv, four bones, their weights, colour.
  function skinMesh({ v, idx, tex }) {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    [3, 3, 2, 4, 4, 3].reduce((o, n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 76, o * 4); return o + n; }, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW); gl.bindVertexArray(null);
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t);
    if (tex) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tex); gl.generateMipmap(gl.TEXTURE_2D); } else { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255])); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); }
    return { vao, n: idx.length, tex: t };
  }
  const col3 = (m, c) => [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
  const trs = (t = [0, 0, 0], [x, y, z, w] = [0, 0, 0, 1], s = [1, 1, 1]) => [(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0, 2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0, 2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0, ...t, 1];
  // A binary glTF file: its JSON, and each accessor as a plain typed array.
  function readGlb(buf) {
    const d = new DataView(buf); if (d.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
    const n = d.getUint32(12, true), j = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, n))), bin = 28 + n;
    const acc = (i) => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], T = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType], k = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[a.type], o = bin + (v.byteOffset || 0) + (a.byteOffset || 0); return new T(buf.slice(o, o + a.count * k * T.BYTES_PER_ELEMENT)); };
    const view = (i) => { const v = j.bufferViews[i], o = bin + (v.byteOffset || 0); return new Uint8Array(buf, o, v.byteLength); };
    return { j, acc, view };
  }
  function handModel({ j, acc }) {
    const sk = j.skins[0], q = j.meshes[j.nodes.find((n) => n.skin === 0).mesh].primitives[0], a = q.attributes, P = acc(a.POSITION), N = acc(a.NORMAL), J = acc(a.JOINTS_0), W = acc(a.WEIGHTS_0), ib = acc(sk.inverseBindMatrices), v = [];
    const to = sk.joints.map((n) => { const k = JOINTS.indexOf(j.nodes[n].name); if (k < 0) throw new Error('joint ' + j.nodes[n].name); return k; }), inv = []; to.forEach((k, i) => { inv[k] = [...ib.subarray(i * 16, i * 16 + 16)]; });
    for (let i = 0; i < P.length / 3; i++) {
      const p = [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], b = [0, 1, 2, 3].map((k) => to[J[i * 4 + k]]), w = [...W.subarray(i * 4, i * 4 + 4)], sum = w[0] + w[1] + w[2] + w[3] || 1, tip = b.reduce((t, x, k) => t + (x === 3 || x === 4 || x === 8 || x === 9 ? w[k] / sum : 0), 0);
      v.push(...p, N[i * 3], N[i * 3 + 1], N[i * 3 + 2], M.point(inv[0], p)[2], tip, ...b, ...w.map((x) => x / sum), 0.56, 0.60, 0.68);
    }
    return { ...skinMesh({ v, idx: acc(q.indices) }), inv };
  }
  async function padModel({ j, acc, view }) {
    const v = [], idx = [], parts = [], up = new Map(); j.nodes.forEach((n, i) => (n.children || []).forEach((c) => up.set(c, i)));
    j.nodes.forEach((n, i) => {
      if (n.mesh == null) return;
      for (const q of j.meshes[n.mesh].primitives) { const P = acc(q.attributes.POSITION), N = acc(q.attributes.NORMAL), U = acc(q.attributes.TEXCOORD_0), o = v.length / 19, b = parts.length; for (let k = 0; k < P.length / 3; k++) v.push(P[k * 3], P[k * 3 + 1], P[k * 3 + 2], N[k * 3], N[k * 3 + 1], N[k * 3 + 2], U[k * 2], U[k * 2 + 1], b, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1); for (const x of acc(q.indices)) idx.push(x + o); }
      const path = []; for (let k = i; k != null; k = up.get(k)) path.unshift(k); parts.push(path);
    });
    // The nodes a button moves: from where it rests to where it is when fully pressed.
    const named = (n) => j.nodes.find((x) => x.name === n), moves = new Map();
    j.nodes.forEach((n, i) => { const m = /^(.*)_pressed_value$/.exec(n.name || ''), a = m && named(m[1] + '_pressed_min'), b = m && named(m[1] + '_pressed_max'); if (a && b) moves.set(i, { of: m[1], a, b }); });
    const im = j.images && j.images[0]; let tex = null; if (im) tex = await createImageBitmap(new Blob([view(im.bufferView)], { type: im.mimeType }));
    return { ...skinMesh({ v, idx, tex }), parts, moves, nodes: j.nodes };
  }
  const models = {};
  function loadModel(name) {
    if (!(name in models)) { models[name] = null; fetch('/models/' + name + '.glb').then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.arrayBuffer(); }).then(async (b) => { const g = readGlb(b); models[name] = name.startsWith('hand') ? handModel(g) : await padModel(g); }).catch((e) => { console.error('model ' + name + ': ' + e.message); models[name] = false; }); }
    return models[name];
  }
  // How far each part of a controller is pressed, by the names its model uses.
  const PRESS = { xr_standard_trigger: 0, xr_standard_squeeze: 1, xr_standard_thumbstick: 3, a_button: 4, x_button: 4, b_button: 5, y_button: 5, thumbrest: 6, menu: 7 };
  function padBones(md, grip, v, x, y) {
    const local = md.nodes.map((n, i) => {
      const m = md.moves.get(i); if (!m) return trs(n.translation, n.rotation, n.scale);
      const k = m.of.endsWith('xaxis') ? (x + 1) / 2 : m.of.endsWith('yaxis') ? (y + 1) / 2 : v(PRESS[m.of] ?? -1), mix = (p, q) => p.map((a, c) => a + (q[c] - a) * k), a = m.a.rotation || [0, 0, 0, 1], b = m.b.rotation || [0, 0, 0, 1], near = a.reduce((t, c, z) => t + c * b[z], 0) < 0 ? b.map((c) => -c) : b, r = mix(a, near), l = Math.hypot(...r);
      return trs(mix(m.a.translation || [0, 0, 0], m.b.translation || [0, 0, 0]), r.map((c) => c / l), n.scale);
    });
    const out = new Float32Array(400), hot = new Float32Array(25);
    md.parts.forEach((path, i) => {
      out.set(path.reduce((m, k) => M.mul(m, local[k]), grip), i * 16);
      for (const k of path) { const m = md.moves.get(k); if (m) hot[i] = Math.max(hot[i], /axis$/.test(m.of) ? Math.min(1, Math.abs(/x/.test(m.of.slice(-5)) ? x : y)) : v(PRESS[m.of] ?? -1)); }
    });
    return { bones: out, hot };
  }
  // For controllers with no model here: a plain one held along its grip (−z towards the thumb): body, stick, two buttons, trigger, grip.
  const PADS = [[0, 0, 0], [-0.0065, 0.0165, -0.050], [0.0105, 0.0165, -0.041], [0.0125, 0.0165, -0.056], [0, -0.011, -0.068], [0.0135, -0.007, 0.004]];
  let padSkin = null;
  function controllerSkin() {
    const cap = (x, y, z, c, r, h) => Math.max(Math.hypot(x - c[0], z - c[2]) - r, Math.abs(y - c[1]) - h) - 0.0012, egg = (x, y, z, c, r) => { const k = Math.hypot((x - c[0]) / r[0], (y - c[1]) / r[1], (z - c[2]) / r[2]); return (k - 1) * Math.min(...r); };
    const body = (x, y, z) => { let d = smin(cone(x, y, z, [[0, -0.012, 0.072], [0, -0.003, 0.004], 0.0125, 0.0155]), cone(x, y, z, [[0, -0.003, 0.004], [0, 0.002, -0.036], 0.0155, 0.017]), 0.008); d = smin(d, egg(x, y, z, [0.002, 0.003, -0.050], [0.0235, 0.0135, 0.029]), 0.014); return Math.max(d, y - 0.0145); };
    const parts = [
      [body, [-0.034, -0.034, -0.09], [0.034, 0.024, 0.095], 0.0026, [0.085, 0.095, 0.12]],
      [(x, y, z) => smin(cap(x, y, z, [-0.0065, 0.0175, -0.050], 0.0032, 0.005), egg(x, y, z, [-0.0065, 0.0235, -0.050], [0.0082, 0.0024, 0.0082]), 0.002), [-0.018, 0.009, -0.062], [0.005, 0.03, -0.038], 0.0011, [0.045, 0.05, 0.065]],
      [(x, y, z) => cap(x, y, z, [0.0105, 0.0150, -0.041], 0.0038, 0.0014), [0.003, 0.009, -0.049], [0.018, 0.021, -0.033], 0.0009, [0.32, 0.36, 0.44]],
      [(x, y, z) => cap(x, y, z, [0.0125, 0.0150, -0.056], 0.0038, 0.0014), [0.005, 0.009, -0.064], [0.020, 0.021, -0.048], 0.0009, [0.32, 0.36, 0.44]],
      [(x, y, z) => egg(x, y, z, [0, -0.0125, -0.066], [0.0088, 0.0098, 0.0125]), [-0.014, -0.028, -0.084], [0.014, 0.002, -0.048], 0.0018, [0.14, 0.155, 0.19]],
      [(x, y, z) => egg(x, y, z, [0.0125, -0.006, 0.006], [0.0052, 0.0072, 0.0165]), [0.004, -0.017, -0.016], [0.022, 0.006, 0.028], 0.0015, [0.14, 0.155, 0.19]],
    ];
    const v = [], idx = [];
    parts.forEach(([f, lo, hi, cell, c], b) => { const m = surfaceNet(f, lo, hi, cell, () => [0, 0, b, 0, 0, 0, 1, 0, 0, 0, ...c]), o = v.length / 19; for (const x of m.v) v.push(x); for (const i of m.idx) idx.push(i + o); });
    return skinMesh({ v, idx });
  }
  // What is drawn this frame: skins (hands, controllers) and the dots where beams land.
  const bodies = [], dots = meshVao(icosphere(1));
  function drawControllerOrHand(src, frame) {
    if (src.hand && frame.getJointPose) {
      if (S.mode === 'immersive-ar') return;   // your own hands are in view
      const J = []; for (const n of JOINTS) { const j = src.hand.get(n), p = j && frame.getJointPose(j, S.refSpace); if (!p) return; J.push({ m: p.transform.matrix, r: p.radius || 0.008 }); }
      // A headset that lost the hands may put them where the head is: nothing is drawn over the eyes.
      { const h = S.lastHeadPose, w = J[0].m; if (h && Math.hypot(w[12] - h.p[0], w[13] - h.p[1], w[14] - h.p[2]) < 0.12) return; }
      const key = src.handedness, sk = loadModel('hand-' + (key === 'left' ? 'left' : 'right')); if (!sk) return;
      const at = (i) => col3(J[i].m, 3), pinch = Math.max(0, Math.min(1, 1 - (len(sub(at(4), at(9))) - 0.018) / 0.035)), b = new Float32Array(25 * 16);
      J.forEach((j, i) => b.set(M.mul(j.m, sk.inv[i]), i * 16)); bodies.push({ skin: sk, bones: b, pinch, hand: 1 });
      return;
    }
    if (src.targetRayMode !== 'tracked-pointer' || down(src)) return;
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) return;
    const g = src.gamepad, v = (i) => (g && g.buttons[i] ? g.buttons[i].value || (g.buttons[i].pressed ? 1 : 0) : 0), [x, y] = g ? stickOf(g, true) : [0, 0];
    if (S.mode !== 'immersive-ar' && (src.profiles || []).some((n) => /^(meta-quest-touch|oculus-touch)/.test(n))) { const md = loadModel('touch-plus-' + (src.handedness === 'left' ? 'left' : 'right')); if (md) { bodies.push({ skin: md, ...padBones(md, p.matrix, v, x, y), hand: 0 }); return; } if (md === null) return; }
    if (S.mode === 'immersive-ar') return;
    padSkin = padSkin || controllerSkin();
    const flip = src.handedness === 'left' ? -1 : 1, b = new Float32Array(25 * 16), hot = new Float32Array(25);
    const turn = (c, ax, a) => { const [k, n] = [Math.cos(a), Math.sin(a)], m = ax === 0 ? [1, 0, 0, 0, 0, k, n, 0, 0, -n, k, 0, 0, 0, 0, 1] : [k, n, 0, 0, -n, k, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], q = M.dir(m, c); m[12] = c[0] - q[0]; m[13] = c[1] - q[1]; m[14] = c[2] - q[2]; return m; }, shift = (d) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...d, 1];
    const base = M.mul(p.matrix, [flip, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const move = [M.ident(), M.mul(turn(PADS[1], 0, y * 0.35), turn(PADS[1], 2, -x * flip * 0.35)), shift([0, -0.0012 * v(4), 0]), shift([0, -0.0012 * v(5), 0]), turn([0, -0.004, -0.052], 0, -0.3 * v(0)), shift([-0.003 * v(1), 0, 0])];
    for (let i = 0; i < 25; i++) b.set(M.mul(base, move[i] || move[0]), i * 16);
    hot[1] = Math.min(1, Math.hypot(x, y)); hot[2] = v(4); hot[3] = v(5); hot[4] = v(0); hot[5] = v(1);
    bodies.push({ skin: padSkin, bones: b, hot, hand: 0 });
  }
  function drawBodies(proj, view) {
    if (!bodies.length) return;
    const eye = col3(M.invert(view), 3); gl.useProgram(skinProg.p); gl.uniformMatrix4fv(skinProg.u.uProj, false, proj); gl.uniformMatrix4fv(skinProg.u.uView, false, view); gl.uniform3fv(skinProg.u.uEye, eye);
    gl.uniform4fv(skinProg.u.uFog, [0, 0, 0, 500]); gl.uniform1f(skinProg.u.uTone, 1); gl.uniform1f(skinProg.u.uTime, 0); gl.uniform3fv(skinProg.u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(skinProg.u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    const balls = [], bones = gl.getUniformLocation(skinProg.p, 'uB'), hot = gl.getUniformLocation(skinProg.p, 'uHot');
    for (const b of bodies) {
      if (!b.skin) { balls.push(b.p[0], b.p[1], b.p[2], b.r, b.r, b.r, ...b.col, 1, b.p[0], b.p[1], b.p[2], b.r, b.r, b.r, 0); continue; }
      gl.uniform1i(skinProg.u.uHand, b.hand); if (b.hand) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE); gl.uniform1f(skinProg.u.uPinch, b.pinch || 0); gl.uniform1fv(hot, b.hot || new Float32Array(25)); gl.uniformMatrix4fv(bones, false, b.bones);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, b.skin.tex); gl.uniform1i(skinProg.u.uTex, 0); gl.bindVertexArray(b.skin.vao); gl.drawElements(gl.TRIANGLES, b.skin.n, gl.UNSIGNED_INT, 0);
    }
    gl.disable(gl.CULL_FACE);
    if (balls.length) {
      gl.useProgram(meshProg.p); gl.uniformMatrix4fv(meshProg.u.uProj, false, proj); gl.uniformMatrix4fv(meshProg.u.uView, false, view); gl.uniformMatrix4fv(meshProg.u.uModel, false, M.ident());
      gl.uniform1i(meshProg.u.uHi, -1); gl.uniform1i(meshProg.u.uSel, -1); gl.uniform1f(meshProg.u.uWave, -99); gl.uniform1f(meshProg.u.uMorph, 1); gl.uniform1f(meshProg.u.uTime, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, dots.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(balls), gl.STREAM_DRAW); gl.bindVertexArray(dots.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, dots.count, balls.length / 17);
    }
    gl.bindVertexArray(null);
  }

  function headFrom(pose) { const p = pose.transform.position, m = pose.transform.matrix, x = -m[8], z = -m[10], l = Math.hypot(x, z) || 1; S.lastHeadPose = { p: [p.x, p.y, p.z], fw: [x / l, 0, z / l], look: [x, -m[9], z] }; }
  let lastXR = 0, xrErrCount = 0;
  function frameXR(now, frame) {
    const session = frame.session;
    session.requestAnimationFrame(frameXR);
    // Vision Pro counts a frame's time from another start than performance.now(), which every
    // timer here uses: the blink on entering would never end and the view would stay black.
    now = performance.now();
    try {
      S.xrFrame = frame; S.frameNo = (S.frameNo || 0) + 1;
      // Fewer pixels at the lens edges: a headset may ignore this until frames are running.
      if (S.frameNo % 200 === 5) { const b = session.renderState.baseLayer; if (b && 'fixedFoveation' in b && b.fixedFoveation !== 1) b.fixedFoveation = 1; }
      post.active = false; S.deferLabels = false;
      const dt = Math.min(0.1, lastXR ? (now - lastXR) / 1000 : 0.016); lastXR = now;
      countFrame(now);
      rideStep(dt);
      physStep(dt);
      if (S.mode === 'immersive-ar') arFrame(frame);
      updatePlacementReticle(frame);
      if (S.session) {
        const pk = placeKey();
        if (S.lastPlaceKey && S.lastPlaceKey !== pk) { enterPlace(); S.needPlace = !ar.lockModel && !inside.on; S.placeUntil = now + 4000; }
        S.lastPlaceKey = pk;
      }
      safely('sticks', () => { watchDowns(frame); sticks(frame, dt); });
      if (![...rig.pos, rig.yaw, ...place.pos, place.scale].every(Number.isFinite) || Math.hypot(...rig.pos) > 400) { rig.pos = [0, 0, 0]; rig.yaw = 0; rigApply(); S.lastHeadPose = null; air.v = [0, 0, 0]; dive.on = false; inside.on = false; grabs.clear(); S.needPlace = true; return; }
      const pose0 = frame.getViewerPose(S.refSpace);
      if (pose0) headFrom(pose0);
      if (pose0) centre();
      // A scene that is still arriving changes size: fit it again until it stands still.
      const bk = Math.round((hall.on ? hall.top : 0) * 20) + ':' + hall.on + ':' + S.source + ':' + S.style + ':' + S.nodes.has('ca0') + (S.family === 'network' ? S.state.model + Math.round(modelBox().r * 10) : '');
      if (bk !== S.boxKey) { const what = S.style + '|' + S.source + (S.family === 'network' ? '|' + S.state.model : ''), other = S.boxStyle !== what; S.boxStyle = what; S.boxKey = bk; if ((other || now < (S.placeUntil || 0)) && !ar.lockModel && !inside.on && !grabs.size) S.needPlace = true; }
      if (S.needPlace && pose0) placeFront();
      if (pose0) { holdStep(frame, pose0); if (S.mode === 'immersive-ar') scanMarker(frame, pose0); }
      safely('hands', () => updateGrabs(frame, dt));
      diveStep(frame, Math.min(0.05, dt)); playStep(now); safely('journey', () => journeyStep(Math.min(0.05, dt)));
      const pose = frame.getViewerPose(S.refSpace);
      if (!pose) return;
      const layer = session.renderState.baseLayer;
      if (!layer) return;
      const hp = pose.transform.position;
      headFrom(pose);
      S.headModel = M.point(M.invert(modelMatrix()), [hp.x, hp.y, hp.z]).map((v) => Math.round(v * 100) / 100);
      const extraLines = []; bodies.length = 0;
      S.frame = frame;
      let hover = null, menuHover = -1, menuCursor = null, menuHoverSrc = null;
      if (S.menuOpen) { placeMenu(frame); pokeMenu(frame); }
      dragStep(frame); vconPlace(frame); tokTick(dt); dockPlace(dt); dockPoke(frame);
      if (S.frameNo % 20 === 0) tellChange();
      if (S.frameNo % 90 === 0 && S.connected && placesOn()) askExhibits();
      if (S.family === 'way' && inside.on && S.frameNo > 200) { if (!store.get('modeldive.walked')) { store.set('modeldive.walked', '1'); toast(T('Press the path to walk there. The left stick walks too.'), 9000); } }
      else if (!S.helped && S.inputs && S.frameNo > 200 && !inLobby()) { S.helped = true; if (!store.get('modeldive.helped')) toast(T(/controllers/.test(S.inputs) ? 'Left stick: closer and around it. A and B: down and up. Grips: move and resize it. X: go inside' : 'One hand: turn around it, come closer, go up and down. Two hands: move it and resize it'), 9000); store.set('modeldive.helped', '1'); }
      let dockHover = -1, placeHover = null;
      for (const src of session.inputSources) {
        const ray = rayOf(src, frame);
        if (ray && src.targetRayMode !== 'transient-pointer') {
          const mh = pickMenu(ray.o, ray.d);
          aimAt(src, mh ? mh.menu : -1);
          if (mh && (!menuHoverSrc || src === S.primary)) { menuHover = mh.menu; menuCursor = [mh.px, mh.py]; menuHoverSrc = src; }
          const dk = !mh && dockPick(ray.o, ray.d); if (dk) { dockHover = dk.dock; dock.aims.set(src, { i: dk.dock, at: now }); }
          let hit = mh || pick(ray.o, ray.d); if (!hit && !dk) { const q = pickPlace(ray.o, ray.d); if (q) { placeHover = q.place; hit = { t: q.t / place.scale }; } }
          if (hit && hit.node) hover = hit.node.id; lits.set(src, { hit: hit && hit.node ? hit : null, at: performance.now() });
          const l = dk ? dk.t : hit ? (mh ? hit.t : hit.t * place.scale) : 1.5;
          const end = [ray.o[0] + ray.d[0] * l, ray.o[1] + ray.d[1] * l, ray.o[2] + ray.d[2] * l];
          const c = mh ? [0.45, 0.88, 1.0] : hit ? [1.0, 0.84, 0.5] : [0.8, 0.88, 1.0], from = [ray.o[0] + ray.d[0] * 0.06, ray.o[1] + ray.d[1] * 0.06, ray.o[2] + ray.d[2] * 0.06];
          if (jump.src !== src && (hit || !src.hand)) extraLines.push(...from, ...c, 0.75, ...end, ...c, hit ? 0.35 : 0);
          if (hit) bodies.push({ p: end, r: Math.max(0.003, l * 0.0045), col: c });
        }
        drawControllerOrHand(src, frame, extraLines);
      }
      if (dockHover !== dock.hover && dockHover >= 0 && S.primary) haptic(S.primary, 0.1); dock.hover = dockHover; S.placeHover = placeHover;
      if (S.menuOpen) {
        const animBar = (S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected) && (now - (S.menuPaintAt || 0) > 66);
        if (menuHover !== S.menuHover) {
          if (menuHover >= 0 && menuHoverSrc) haptic(menuHoverSrc, 0.12);
          S.menuHover = menuHover; S.menuCursor = menuCursor; S.menuDirty = true;
        } else if (S.vtab === 'learn') { S.menuCursor = menuCursor;
        } else if (animBar) {
          S.menuCursor = menuCursor; S.menuPaintAt = now; S.menuDirty = true;
        }
      } else if (S.menuHover !== -1 || S.menuCursor) {
        S.menuHover = -1; S.menuCursor = null;
      }
      if (hover !== S.hover) { S.hover = hover; labels.key = ''; S.labelsDirty = true; }
      jumpArc(frame, extraLines);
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
        drawPlaces(view.projectionMatrix, view.transform.inverse.matrix, now / 1000); drawGuide(view.projectionMatrix, view.transform.inverse.matrix);
        if (!inLobby()) { drawInOut(view.projectionMatrix, view.transform.inverse.matrix); drawStep(view.projectionMatrix, view.transform.inverse.matrix); drawData(view.projectionMatrix, view.transform.inverse.matrix); drawNetSay(view.projectionMatrix, view.transform.inverse.matrix); drawTok(view.projectionMatrix, view.transform.inverse.matrix); drawKey(view.projectionMatrix, view.transform.inverse.matrix); drawRun(view.projectionMatrix, view.transform.inverse.matrix); drawJourney(view.projectionMatrix, view.transform.inverse.matrix); }
        drawDock(view.projectionMatrix, view.transform.inverse.matrix);
        drawRadial(view.projectionMatrix, view.transform.inverse.matrix);
        drawNote(view.projectionMatrix, view.transform.inverse.matrix);
        if (comfort.k > 0.02) drawComfort(comfort.k);
        const dark = 1 - (now - blink.at) / 260; if (dark > 0) drawComfort(1, dark);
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
  const comfortProg = compile(quadVs, `in vec2 vUv; uniform float uK, uAll; out vec4 o; void main() { vec2 d = vUv - 0.5; float r = length(d) * 2.0; float a = smoothstep(0.95 - 0.35 * uK, 1.25 - 0.3 * uK, r) * uK; o = vec4(0.05, 0.085, 0.15, uAll > 0.0 ? uAll : a); }`);
  function drawComfort(k, all) {
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(comfortProg.p); gl.uniform1f(comfortProg.u.uK, k); gl.uniform1f(comfortProg.u.uAll, all || 0);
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
  const ROOMS = ['Live', 'Live network', 'Probes', 'Concept search', 'Neuron biographies', 'Model MRI', 'Thought timeline', 'Loss landscape', 'Time machine', 'Train', 'How it learns', 'Datasets 3-D', 'Data prep', 'Mindbreaker', 'Edit', 'Convert', 'Compare', 'Calibration', 'Benchmark', 'Fingerprint', 'Memorisation & privacy', 'See', 'Listen', 'Recordings'];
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
    const out = [], N = 72, ri = 0.933;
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
  // A six-sided pillar with a cut top: what an algorithm's values stand as.
  function pillarMesh() {
    const out = [], N = 6, at = (i, r, y) => { const a = (i + 0.5) / N * TAU; return [r * Math.cos(a), y, r * Math.sin(a)]; };
    const tri = (a, b, c) => { const n = norm(cross(sub(b, a), sub(c, a))); for (const p of [a, b, c]) out.push(...p, ...n); }, quad = (a, b, c, d) => { tri(a, b, c); tri(a, c, d); };
    for (let i = 0; i < N; i++) { quad(at(i, 1, -1), at(i, 1, 0.94), at(i + 1, 1, 0.94), at(i + 1, 1, -1)); quad(at(i, 1, 0.94), at(i, 0.8, 1), at(i + 1, 0.8, 1), at(i + 1, 1, 0.94)); tri([0, 1, 0], at(i + 1, 0.8, 1), at(i, 0.8, 1)); }
    return new Float32Array(out);
  }
  const pillars = meshVao(pillarMesh());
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
       vec3 zenith = uLight > 0.5 ? vec3(0.76, 0.83, 0.93) : vec3(0.045, 0.075, 0.150);
       vec3 horiz  = uLight > 0.5 ? vec3(0.92, 0.94, 0.98) : vec3(0.110, 0.200, 0.320);
       vec3 nadir  = uLight > 0.5 ? vec3(0.84, 0.87, 0.92) : vec3(0.050, 0.080, 0.140);
       vec3 col = y >= 0.0 ? mix(horiz, zenith, pow(y, 0.55)) : mix(horiz, nadir, pow(-y, 0.45));
       // Luminous horizon ring + subtle observatory dome meridian ribs
       float band = exp(-abs(y) * 5.0);
       col += (uLight > 0.5 ? vec3(0.05, 0.12, 0.22) : vec3(0.06, 0.16, 0.26)) * band * 0.45;
       // Stars: a round dot in a few of the sphere's cells.
       if (uLight < 0.5 && y > -0.05) {
         vec3 q = d * 70.0, cell = floor(q); float st = h3(cell);
         if (st > 0.992) { float r = length(fract(q) - 0.5); col += mix(vec3(0.65, 0.82, 1.0), vec3(1.0, 0.88, 0.7), fract(st * 713.7)) * smoothstep(0.16, 0.02, r) * smoothstep(-0.02, 0.25, y) * (0.35 + 0.65 * fract(st * 97.0)); }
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
       vec3 baseFill = uLight > 0.5 ? vec3(0.88, 0.91, 0.95) : vec3(0.075, 0.120, 0.200);
       vec3 c = mix(baseFill, deckCol, glow);
       o = vec4(c, fade * (0.62 + glow * 0.35));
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
    if (journey.on && journey.y != null) return journey.y;
    const k = (performance.now() - hall.waveAt) / 950;
    if (k <= 1.15) return hall.Y(0) + (hall.top - hall.Y(0)) * k;
    return -99;
  }
  function hallDraw(proj, view, model, time) {
    const px = (S.session ? 900 : canvas.height) * 0.5 * modelScale();
    gl.depthMask(false);
    gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    if (hall.env && S.mode !== 'immersive-ar' && (!S.session || inside.on)) {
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
    if ((m = /^[CU](\d+)\.(\d+)$/.exec(n.id)) && netOn() && net.stages[+m[1]]) { const q = net.stages[+m[1]]; return (q.name || q.op) + ' · ' + (+m[2] + 1); }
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
    if (S.source === '3-D world' && S.style === 'world') return 'world';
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
      if (!n && S.family !== 'way') n = S.nodes.get('sign:Text');   // rooms stand on every side of this one: it begins at the text
      p = [0, 0, n ? n.p[2] + 0.85 : b.hi[2] + (S.family === 'way' ? 0.95 : 0.5)];
    } else if (n) {
      p = [n.p[0], 0, n.p[2] + 2.2 / sc];
    } else p = [(b.lo[0] + b.hi[0]) / 2, 0, b.hi[2] + 1.5 / sc];
    return { p: [p[0], floor, p[2]], eye, sc, yaw };
  }
  function roomWalk(n) {
    const s = roomStand(n); inside.on = true; inside.ride = null; S.dirty = true;
    if (S.session) { place.scale = s.sc; place.yaw = 0; place.pos = [-s.p[0] * s.sc, -s.p[1] * s.sc, -s.p[2] * s.sc]; blinkNow(); vcon.pose = null; rigTo(0, 0, [0, 0, -1]); }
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
    ['Weights and the file', ['Mindbreaker', 'Tensors', 'Convert', 'Edit', 'Compare', 'Calibration', 'Fingerprint']],
    ['Training', ['Train', 'How it learns', 'Loss landscape', 'Time machine']],
    ['Data', ['Datasets 3-D', 'Data prep', 'Memorisation & privacy']],
    ['Runs', ['Recordings', 'Benchmark', 'Models']],
  ];
  const world = { open: false, key: '', arrive: false };
  const roomsHere = () => { const have = new Set(S.state.views || []); return WINGS.map(([w, list]) => [w, list.filter((v) => have.has(v))]).filter((x) => x[1].length); };
  const roomLabel = (v) => { const st = S.state, i = (st.views || []).indexOf(v); return (i >= 0 && st.view_labels && st.view_labels[i]) || T(v); };
  function openRoom(view, still = false) {
    if (!view) return; if (!still) S.trip = (S.trip || 0) + 1; if (S.session) S.play = true;
    if (inLobby()) { lobby.on = false; dock.c = null; dock.key = ''; }
    // A network's equations are those of its own run, worked out with its numbers.
    if (view === 'Math' && modelView() === 'Live network') { const t = S.trip, go = (n) => { if (t !== S.trip || n > 30) return; if (S.state.view === 'Live network' && viewAction('equations')) openMaths(); else setTimeout(() => go(n + 1), 300); }; if (S.state.view !== 'Live network') openRoom('Live network', true); go(0); return; }
    if (view === S.state.view) { walkIn(); return; }
    world.arrive = inside.on; S.feedbackFrom = performance.now(); S.going = { view, until: performance.now() + 4000 };
    send({ t: 'open', id: 'room' + Date.now(), view });
    toast('→ ' + roomLabel(view), 1500);
    // No 3-D scene comes for it: its page is shown, so that something is always there.
    const trip = S.trip; setTimeout(() => { if (S.session && trip === S.trip && S.state.view === view && S.state.own_scene === false && !inLobby() && !S.menuOpen) openPage(); }, 2600);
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
  // A door is a frame round a pane, not a slab: two posts, a lintel, a sill and a lit inner edge.
  function doorFrame([w, h, d]) {
    const t = w * 0.09, k = 0x9fb4d8, lit = 0xe8f0ff, at = (...v) => [...v.map((x) => Math.round(x * 1e4)), k], edge = (...v) => [...v.map((x) => Math.round(x * 1e4)), lit];
    return [...at(-w, 0, 0, t, h + t, d * 2.2), ...at(w, 0, 0, t, h + t, d * 2.2), ...at(0, h, 0, w, t, d * 2.2), ...at(0, -h, 0, w, t * 0.5, d * 3),
      ...edge(-w + t * 1.2, 0, d, t * 0.14, h, d), ...edge(w - t * 1.2, 0, d, t * 0.14, h, d), ...edge(0, h - t * 1.2, d, w - t, t * 0.14, d)];
  }
  function portalsLayout() {
    const kind = roomKind();
    if (!kind || kind === 'world' || !S.connected || S.portalsOff || dive.on || !inside.on) return;   // seen from outside they are slabs in front of the model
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
      S.nodes.set('~portal:' + v, { id: '~portal:' + v, k: 'portal', p, b, s: b[1], c: SPINE.includes(v) ? spine : col, a: 0.22, l: '⇨ ' + roomLabel(v), d: T('Portal') + ' → ' + roomLabel(v), portal: v, local: true, x: doorFrame(b) });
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
  function ask(name, args, cb, whole) { const id = 'q' + Date.now() + Math.random().toString(16).slice(2, 6); cb = cb || (() => {}); cb.whole = !!whole; asks.set(id, cb); send({ t: 'call', id, name, args: args || {} }); }
  function askDone(m) {
    const cb = asks.get(m.id); if (!cb) return false;
    asks.delete(m.id);
    const err = m.ok ? null : (m.error && ((m.error.error && m.error.error.message) || m.error.message || m.error.code)) || 'error';
    try { cb(m.ok ? (!cb.whole && m.result && m.result.data && !m.result.tokens && !m.result.op ? m.result.data : m.result) : null, err); } catch (e) { console.error(e); }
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

  const vcon = { on: store.get('modeldive.vcon') === '1', pose: null, tex: null, key: '', at: 0, cv: document.createElement('canvas') };
  vcon.cv.width = 1024; vcon.cv.height = 512; vcon.ctx = vcon.cv.getContext('2d');
  function vconPlace(frame) {
    if (!vcon.on || vcon.pose) return;
    const h = S.lastHeadPose; if (!h) return;
    // Upright beside the model, turned to you; inside, ahead of you to the left.
    const rt = [-h.fw[2], 0, h.fw[0]], b = modelBox(), ahead = inside.on ? 1.3 : 1.0, side = inside.on ? -0.85 : Math.min(1, b.r * place.scale + 0.22);
    const c = [h.p[0] + h.fw[0] * ahead + rt[0] * side, h.p[1] - (inside.on ? 0.1 : 0.16), h.p[2] + h.fw[2] * ahead + rt[2] * side];
    const to = norm([h.p[0] - c[0], 0, h.p[2] - c[2]]);
    vcon.pose = { c, u: [to[2] * 0.4, 0, -to[0] * 0.4], v: [0, 0.2, 0], eye: h.p[1] };
  }
  function vconTexture() {
    const now = performance.now(), lg = S.nodes.get('P.logits'), cmp = S.nodes.get('P.compare'), ans = S.nodes.get('P.classes') || S.nodes.get('P.labels'), txt = S.nodes.get('P.text');
    const key = (S.lightTheme ? 'L' : 'D') + S.title + '|' + hall.stage + '|' + hall.ang.size + '|' + (lg ? lg.d : '') + '|' + (cmp ? cmp.d : '') + '|' + (ans ? ans.d : '') + '|' + (txt ? txt.d : '') + '|' + S.state.busy + '|' + S.state.layer + '|' + (S.nodes.has('LT1') ? S.nodes.get('LT1').l : '');
    if (vcon.tex && (key === vcon.key || now - vcon.at < (S.state && S.state.busy ? 200 : 250))) return vcon.tex;
    vcon.key = key; vcon.at = now;
    const c = vcon.ctx, W = 1024, H = 512, light = S.lightTheme, ink = light ? '#1f2328' : '#e6edf3', mut = light ? '#59636e' : '#8b949e', acc = light ? '#c96a00' : '#38bdf8', rtl = document.documentElement.dir === 'rtl';
    c.clearRect(0, 0, W, H); c.fillStyle = light ? 'rgba(246,248,250,0.96)' : 'rgba(10,16,28,0.94)'; c.beginPath(); c.roundRect ? c.roundRect(0, 0, W, H, 28) : c.rect(0, 0, W, H); c.fill();
    c.strokeStyle = S.state && S.state.busy ? 'rgba(56,189,248,0.65)' : (light ? 'rgba(15,23,42,0.14)' : 'rgba(56,189,248,0.34)'); c.lineWidth = 3; c.beginPath(); c.roundRect ? c.roundRect(2, 2, W - 4, H - 4, 26) : c.rect(2, 2, W - 4, H - 4); c.stroke();
    c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'start'; c.textBaseline = 'middle';
    const X = (x) => (rtl ? W - x : x);
    c.font = '600 34px system-ui, sans-serif'; c.fillStyle = ink; c.fillText((S.title || '').slice(0, 54), X(24), 36, W - 48);
    c.font = '24px system-ui, sans-serif'; c.fillStyle = mut;
    c.fillText(hall.on ? hall.ang.size + ' ' + T('tokens') + ' · ' + hall.layers + ' ' + T('layers') + (S.state.busy ? ' · ' + T('Running') : '') : S.nodes.size.toLocaleString() + ' ' + T('parts') + (S.state.busy ? ' · ' + T('Running') : ''), X(24), 68, W - 48);
    const bars = (n, x0, y0, w, max) => {
      const names = (n.d || '').split(' · '); let top = 1e-9; for (const x of n.v) top = Math.max(top, Math.abs(x)); const share = top <= 1.0001;
      n.v.slice(0, max).forEach((p, k) => {
        const y = y0 + k * 44; c.font = '27px system-ui, sans-serif'; c.fillStyle = ink; c.textAlign = 'start'; c.fillText(stripPct(names[k]).slice(0, 20), X(x0), y, w * 0.5);
        const bx = x0 + w * 0.52, bw = w * 0.3, f = Math.abs(p) / (share ? 1 : top); c.fillStyle = light ? '#d0d7de' : '#30363d'; c.fillRect(rtl ? W - bx - bw : bx, y - 9, bw, 18); c.fillStyle = acc; c.fillRect(rtl ? W - bx - bw * f : bx, y - 9, bw * f, 18);
        c.fillStyle = mut; c.textAlign = 'end'; c.fillText(share ? (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%' : fmt(p), X(x0 + w), y); c.textAlign = 'start';
      });
    };
    if (hall.on) {
      // The text, newest last, wrapped; written tokens tinted by how unsure the model was.
      const run = S.nodes.get('HUD.run'), rows = [[]]; let x = 0; c.font = '30px system-ui, sans-serif';
      for (const i of [...hall.ang.keys()].slice(-90)) {
        const n = S.nodes.get('t' + i); if (!n) continue; const t = n.l || '·', w = c.measureText(t).width + 9;
        if (x + w > 590) { rows.push([]); x = 0; }
        rows[rows.length - 1].push([i, n, t, x, w]); x += w;
      }
      const said = cmp && cmp.d ? cmp.d.split(' · ') : null, find = (k) => { const l = said && said.find((x) => x.startsWith(T(k)) || x.startsWith(k)); return l ? l.replace(/^[^:：]*[:：]\s*/, '') : ''; };
      rows.slice(said ? -5 : -9).forEach((row, r) => { for (const [i, n, t, rx, w] of row) {
        const y = 126 + r * 43, at = rtl ? W - 24 - rx - w : 24 + rx, prompt = n.c === '#96beff', p = run && run.v && run.t && i >= run.t.token ? run.v[i - run.t.token] : null;
        if (!prompt && p != null && p < 0.75) { c.fillStyle = 'rgba(' + (light ? '214,72,40,' : '255,110,70,') + (0.55 * (1 - p)).toFixed(2) + ')'; c.fillRect(at, y - 19, w - 2, 38); }
        if (i === hall.stage) { c.strokeStyle = acc; c.lineWidth = 3; c.strokeRect(at, y - 19, w - 2, 38); }
        c.fillStyle = prompt ? mut : ink; c.fillText(t, rtl ? at + w - 4 : at + 4, y);
      } });
      if (lg && lg.v) { c.font = '600 24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T('Top-k next tokens'), X(660), 126, 340); bars(lg, 660, 178, 340, said ? 4 : 5); }
      if (said) {
        const was = find('before:'), is = find('after:'), list = said.filter((x) => !/^(before|after):/.test(x) && !x.startsWith(T('before:')) && !x.startsWith(T('after:')));
        c.fillStyle = light ? '#fff4e0' : 'rgba(255,176,64,0.10)'; c.fillRect(12, 330, W - 24, 170);
        c.font = '600 24px system-ui, sans-serif'; c.fillStyle = light ? '#b35c00' : '#ffb040'; c.fillText(T('What changed') + ': ' + list.join(' · ').slice(0, 90), X(28), 354, W - 56);
        const line = (k, words, other, y) => {
          c.font = '24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T(k), X(28), y); let x = 128; c.font = '28px system-ui, sans-serif';
          words.split(/(?<=\s)/).slice(0, 60).some((w, i) => { const wd = c.measureText(w).width; if (x + wd > W - 30) { if (y >= 0 && line.y < 1) { line.y = 1; x = 128; y += 34; } else return true; } c.fillStyle = w.trim() === (other[i] || '').trim() ? ink : k === 'after:' ? (light ? '#c2410c' : '#ff9d5c') : mut; c.fillText(w, rtl ? W - x : x, y); x += wd; return false; });
        };
        const a = was.split(/(?<=\s)/), b = is.split(/(?<=\s)/); line.y = 0; line('before:', was, b, 392); line.y = 0; line('after:', is, a, 458);
      }
    } else {
      if (txt && txt.d) { c.font = '24px ui-monospace, monospace'; c.fillStyle = ink; const words = txt.d.split(' '); let line = '', y = 116; for (const w of words) { if (c.measureText(line + w).width > W - 60) { c.fillText(line, X(24), y, W - 48); y += 32; line = ''; if (y > 190) break; } line += w + ' '; } c.fillText(line, X(24), y, W - 48); }
      if (ans && ans.v) { c.font = '600 20px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(ans.l || '', X(24), 232, W - 48); bars(ans, 24, 268, 620, 6); }
      const st = roomStages(); c.font = '20px system-ui, sans-serif'; c.fillStyle = mut;
      c.fillText(st.length ? st.length + ' × ' + ((st[0].l || st[0].id).split(' · ')[0].slice(0, 20)) + ' … ' : '', X(680), 268, 320);
    }
    if (!vcon.tex) vcon.tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, vcon.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vcon.cv); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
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
    } else if (kind === 'world' && S.family === 'way') {
      add(null, T('Walk through the model: from what it reads, past a wall for every layer with the numbers it really handed on, to its answer.'));
      add(null, T('Sizes, heights and colours are the values the app measured for this view; point at a part to read them.'));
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
    S.isolate = netOn() ? new Set([n.id]) : S.session && n.k === 'head' ? new Set([n.id, 'L' + (n.t || {}).layer]) : related(n); for (const id of S.nodes.keys()) if (id.charCodeAt(0) === 126) S.isolate.add(id);
    if (n.k === 'neuron' || n.k === 'head') { const ly = S.nodes.get('L' + (n.t || {}).layer); if (ly) S.isolate.add(ly.id); }
    S.dirty = true; labels.key = '';
    const e = partExtent(n);
    if (S.session) {
      // The part a good step away, below the eyes, and its board next to it: both seen at once.
      const h = S.lastHeadPose || { p: [0, 1.6, 0], fw: [0, 0, -1] }, sc = Math.min(hall.on ? 9 : 40, Math.max(0.3, 0.26 / e)), rt = [-h.fw[2], 0, h.fw[0]], at = [0, 1, 2].map((i) => h.p[i] + h.fw[i] * 1.5 - rt[i] * 0.45); at[1] = h.p[1] - 0.2; if (inside.on) { inside.on = false; dive.on = false; fly.on = false; }
      const c = turned(n.p.map((v) => v * sc), place.yaw); place.scale = sc; place.pos = sub(at, c); S.needPlace = false; const bp = [0, 1, 2].map((i) => h.p[i] + h.fw[i] * 1.2 + rt[i] * 0.46); bp[1] = h.p[1] - 0.12; wb.pose = { c: bp, view: S.state.view }; S.menuOpen = false;
    }
    else { inside.on = false; flyTo(n.p, Math.max(0.16, e * 12)); orbit.pitch = 0.22; }
    circFocus(n); focusUi(); $('info').hidden = true;
  }
  function focusOut(all) {
    if (!focus.stack.length) return false; if (S.session) { S.isolate = null; S.only = null; }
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
        if (S.isolate && !S.session) for (const way of ['reads', 'read_by']) for (const w of ['q', 'k', 'v']) for (const x of r[way][w].slice(0, 3)) S.isolate.add('H' + x.layer + '.' + x.head);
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
  // In a headset there is one board, beside the part, and it stays where it stands.
  const WBX = [['part', 0, 0, 0.36, 0.3, 1024, 860, 0]], wbSpecs = () => (S.session ? WBX : WB);
  function wbOn() { return S.session ? S.mode !== '2d' && focus.stack.length > 0 && !inLobby() && !S.menuOpen : wb.show; }
  function wbAnchor(frame) {
    if (S.session) { if (!wb.pose || !wb.pose.c || wb.pose.view !== S.state.view) { focus.stack.length = 0; S.isolate = null; S.dirty = true; wb.pose = null; } return; }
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
    if (S.session) { const h = S.lastHeadPose, c = wb.pose.c, f = norm(h ? [h.p[0] - c[0], 0, h.p[2] - c[2]] : [0, 0, 1]); if (!wb.pose.f) wb.pose.f = f; const g = wb.pose.f; return { c, u: [g[2] * spec[3], 0, -g[0] * spec[3]], v: [0, spec[4], 0] }; }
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
    if (id === 'part') {
      if (!n) return; const say = (text, font, col, y, lh, most) => { c.font = font; c.fillStyle = col; let row = '', k = 0; for (const q of String(text).split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > W - 60) { if (k + 1 >= most) { row += ' …'; break; } c.fillText(row, X(30), y + k++ * lh); row = q; } else row = row ? row + ' ' + q : q; } if (row) c.fillText(row, X(30), y + k++ * lh); return y + k * lh; };
      c.font = '600 28px system-ui, sans-serif'; button(W - 92, 22, 70, 64, '✕', () => focusOut(true));
      c.font = '800 42px system-ui, sans-serif'; c.fillStyle = ink; c.fillText(partTitle(n), X(30), 54, W - 150);
      let y = say(plainly(n) || T('One part of what you were looking at, by itself'), '500 30px system-ui, sans-serif', light ? '#1d4ed8' : '#8fd0ff', 112, 38, 3) + 10;
      const where = [t.layer != null ? T('layer') + ' ' + t.layer : '', t.head != null ? T('head') + ' ' + t.head : ''].filter(Boolean).join(' · '); if (where) y = say(where, '600 26px system-ui, sans-serif', mut, y, 34, 1);
      if (n.v && n.v.length > 1 && n.k !== 'head') { paintChart(c, n, 30, y, W - 60, 200, false); c.textAlign = 'start'; c.textBaseline = 'middle'; y += 226; }
      for (const l of [...String(n.d || '').split(/\n| · /), ...circLines(n)].map((x) => String(x).trim()).filter(Boolean).slice(0, 7)) { if (y > 540) break; y = say('· ' + l, '500 25px system-ui, sans-serif', ink, y, 32, 2) + 2; }
      let kids = []; const L = (f) => [...S.nodes.values()].filter(f);
      if (n.k === 'layer') kids = L((x) => x.t && x.t.layer === t.layer && (x.k === 'head' || (x.k === 'field' && /^F/.test(x.id)))); else if (n.k === 'head' || /^F\d/.test(n.id)) kids = L((x) => x.k === 'neuron' && !x.local && x.t && x.t.layer === t.layer);
      if (kids.length) { c.font = '600 24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T('Step in'), X(30), 604); const bw = (W - 60 - 40) / 6; c.font = '600 23px system-ui, sans-serif'; kids.slice(0, 12).forEach((k, i) => button(30 + (i % 6) * (bw + 8), 624 + Math.floor(i / 6) * 62, bw, 54, (k.l || k.id).replace(/^L\d+ /, '').split(' · ')[0].slice(0, 12), () => focusOnPart(k, true))); }
      c.font = '700 27px system-ui, sans-serif'; const w3 = (W - 60 - 20) / 3; button(30, H - 104, w3, 80, '⟵ ' + T('Step out'), () => focusOut()); button(40 + w3, H - 104, w3, 80, '☰ ' + T('What can I do'), () => { const at = place.pos; openCard(n, wb.pose.c); }); button(50 + 2 * w3, H - 104, w3, 80, '✦ ' + T('Ask'), openAsk, 'primary');
      return;
    }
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
    gl.disable(gl.DEPTH_TEST);
    for (const spec of wbSpecs()) { const p = wbPanel(spec); gl.bindTexture(gl.TEXTURE_2D, p.tex); gl.uniform3fv(quadProg.u.uC, p.q.c); gl.uniform3fv(quadProg.u.uU, p.q.u); gl.uniform3fv(quadProg.u.uV, p.q.v); gl.drawArrays(gl.TRIANGLES, 0, 6); }
    gl.enable(gl.DEPTH_TEST);
    gl.uniform1f(quadProg.u.uScale, modelScale());
    return true;
  }
  function wbPick(o, d) {
    if (!wbOn() || !wb.pose) return null; let best = null;
    for (const p of wb.panels.values()) {
      if (S.session !== null && (p.id === 'part') !== !!S.session) continue;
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
    await loadWords();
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
  window.__modeldive = { learn, openLearn, openMaths, openLesson, goStep, paintBoard, paintShelf, boardTick, boardOn, bodies, motion, MOTIONS, shelfOn, lobby, net,  goHome, goDeeper, nowLine, openModel, openPicks, worldOf,  dive, dock, dockItems, rich, richTiles, picks, pickItems, runHere, exhibits, PLACES, placeAt, goPlace, building, air, fly, goFly, turnPage, shelfOf, menu: () => ({ pose: menuPose, buttons: menuButtons }), openCard, place, rig, phys, inside, note, ar, vcon, hall, labelsSet, state: S, applyTheme, flyTo, orbit, wb, wbShow, wbPick, wbPress, wbRay2d, wbTreeRows, wbPulled, WB, SDF, sdfSlot, circ, circLines, circFocus, focus, focusOnPart, focusOut, partFind, commandBar, lab, legendUi2, legendRows, neuronAsk, ROLE, vcon, vconTexture, vrRooms, emb, embNeighbours, embAnalogy, embDirection, embSteer, embSelect, embCompare, embAlign, embProjection, lassoPick, tk, tkType, ask, visitTyping, shot, samplerLocal, world, worldMap, openRoom, portalTargets, room, roomWalk, roomOverview, roomStages, roomKind, roomBox, visit, cloud, cloudFind, hall, hud, pick2d, choose, fit, camera2d, fxBench, alignMove, findFinders, markerCorners, radial2d, linkLines, saveRoom, loadRoom, roomJson, ar, shelve, phys, grabPart, holdPart, releasePart, goInside, elevator, rideToken, popOut, inside, orbit, selectRule, targets, scaleSel, silenceSel, intervene, flyTo, bench, S, visible, search, commands, panelNodes, undo, redo, isolateSelected, showAll, pinRun, runPrompt };
  hudInit(); roomInit(); worldInit(); embInit(); detailInit(); focusInit(); circInit(); wbInit(); labelsInit();
  boot();
})();
