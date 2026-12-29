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

