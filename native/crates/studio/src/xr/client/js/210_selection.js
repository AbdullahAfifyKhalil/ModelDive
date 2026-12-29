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

