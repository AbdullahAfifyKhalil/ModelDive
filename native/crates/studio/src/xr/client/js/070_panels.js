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
    const lectern = S.session && vcon.on && vcon.pose && S.mode !== '2d' && hall.on && !lobby.on ? vcon.pose : null;
    if (!list.length && !lectern && !wbOn()) return;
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
  }
  // The open menu comes after everything else in the picture, over a dimmed scene: names and cards
  // drawn later used to lie on top of it. It leaves its own depth, so a hand and its beam still
  // stop at it.
  function drawMenu(proj, view) {
    if (!S.menuOpen || !S.session) return;
    if (S.mode === 'immersive-vr') drawComfort(1, 0.55);
    const q = menuQuad(), now = performance.now();
    const moves = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected || (S.menuFlash && now - S.menuFlash.at < 480) || shelfOn() || cardsOn() || S.vtab === 'ask'); boardTick();
    if (moves && now - (S.lastMenuPaint || 0) > 55) S.menuDirty = true;
    gl.activeTexture(gl.TEXTURE0); const tex = menuTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, q.c); gl.uniform3fv(quadProg.u.uU, q.u); gl.uniform3fv(quadProg.u.uV, q.v); gl.bindVertexArray(labels.vao);
    gl.depthFunc(gl.ALWAYS); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthFunc(gl.LESS);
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

