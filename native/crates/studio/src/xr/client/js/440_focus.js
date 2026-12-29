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

