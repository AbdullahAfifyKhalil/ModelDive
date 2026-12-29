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

