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

