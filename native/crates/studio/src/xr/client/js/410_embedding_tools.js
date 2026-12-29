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

