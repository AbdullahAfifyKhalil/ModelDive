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

