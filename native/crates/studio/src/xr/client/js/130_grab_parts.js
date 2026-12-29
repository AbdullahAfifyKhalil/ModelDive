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

