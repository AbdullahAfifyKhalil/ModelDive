  // ------------------------------------------------------------------------------------------
  // What is shown: filters, isolate, collapse, level of detail.

  function visible(n) {
    if (tok.on) return false;   // four steps one can read stand in its place
    if (n.hid || S.hidden.has(n.id) || (n.s === 0 && n.id.startsWith('HUD.')) || n.id === 'IMG.g' || n.id === 'IMG.b') return false;
    if (S.session && n.id === 'legend' && n.k === 'panel') return false;   // four counts: the swatches and names say them
    if ((hall.on || (room.kind && room.kind !== 'room')) && !(S.session && inside.on && (S.charts || !hall.on)) && !hall.wall && n.k === 'panel' && n.id.charCodeAt(0) === 80 && n.id.charCodeAt(1) === 46) return false;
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
    if (inLobby()) { drawPanels(proj, view, model); if (!beamsLast()) { drawBodies(proj, view); drawExtra(proj, view, extraLines); } gl.bindVertexArray(null); return; }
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
      // Never wider than a sixth of a degree, near or enlarged; the more there are, the fainter each.
      gl.uniform1f(tubeProg.u.uCap, S.session ? 0.0015 : 0); gl.uniform1f(tubeProg.u.uSheer, Math.max(0.55, Math.min(1, Math.sqrt(24000 / tubes.n))));
      gl.blendFunc(gl.SRC_ALPHA, firm || S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE); gl.depthMask(false);
      gl.bindVertexArray(tubes.vao);
      gl.drawArrays(gl.TRIANGLES, 0, tubes.n);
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
    if (S.session && !beamsLast()) { drawBodies(proj, view); drawExtra(proj, view, extraLines); }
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

