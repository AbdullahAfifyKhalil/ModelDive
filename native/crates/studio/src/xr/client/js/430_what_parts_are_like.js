  // ------------------------------------------------------------------------------------------
  // Round eight: nothing generic. What a part looks like comes from what it did or is:
  // - a head's colour and proportions are its role over this run (the app classifies every head
  //   from where its strongest attention went on every token: back one token, to the first
  //   token, to itself, induction, an earlier copy, one other token, or nowhere in particular),
  //   its size the strength of its strongest look;
  // - a floor is as wide as the residual stream grew in that layer;
  // - choosing an MLP neuron asks the app what it writes and reads (`spaces.embedding
  //   op=neuron`): filaments run from the neuron to the tokens its output weights promote
  //   (warm) and suppress (cool) and to the tokens whose embeddings its input weights read
  //   (green), each at its own place in the vocabulary cloud.
  // The legend (the ? button, or L) says what every shape, colour and size in the room means,
  // with this run's own counts; the header chip says where you are (model, room, layer, token).

  const ROLE = [
    ['previous token', [0.35, 0.72, 1.0], [1.5, 0.55, 0.8]],
    ['first token (sink)', [0.55, 0.55, 0.62], [0.75, 0.5, 0.75]],
    ['itself', [0.72, 0.56, 1.0], [0.8, 0.8, 0.8]],
    ['induction', [1.0, 0.42, 0.62], [0.7, 1.9, 0.7]],
    ['same token earlier', [1.0, 0.72, 0.3], [0.9, 1.35, 0.9]],
    ['one other token', [0.42, 0.86, 0.6], [1.15, 1.0, 1.15]],
    ['diffuse', [0.5, 0.58, 0.68], [1.3, 0.4, 1.3]],
  ];
  const roleOf = (n) => (n.k === 'head' && n.v && n.v.length >= 2 && n.v[1] > 0 ? Math.max(0, Math.min(6, Math.round(n.v[1] * 8) - 1)) : -1);
  function legendRows() {
    const rows = [], kind = roomKind(), add = (sw, text) => rows.push([sw, text]);
    if (kind === 'hall') {
      const count = new Array(7).fill(0); let heads = 0;
      for (const n of S.nodes.values()) { const r = roleOf(n); if (r >= 0) { count[r]++; heads++; } }
      add(null, T('Columns on the ring: one per token; a bead per layer, as large as the residual stream there, coloured by its direction.'));
      add(null, T('Ring floors: one per layer, as wide as the stream grew in it. Ribbons: attention, from the token read (one floor down) through the head to the token being written; width = weight.'));
      if (heads) { add(null, T('Heads (the core): colour and proportions = what the head did on this text; size = its strongest weight.')); ROLE.forEach((r, i) => { if (count[i]) add(r[1], T(r[0]) + ' · ' + count[i]); }); }
      if (circ.anat) { add(null, (circ.anat.facts || []).join(' · ')); if (circ.anat.grouped) add(hex('#5ac8a0'), T('Trunks in the core: the keys and values a pod of heads shares (grouped-query attention).')); if (circ.anat.positions === 'rotary') add(hex('#b48cff'), T('Rings on the ground: rotary position bands, a tick every wavelength of tokens back from the token on stage; brightness = the chosen head’s QK energy in that band.')); add(hex('#5fd4c4'), T('Thin rings in the core: norms — under a block when they come before it, over it when after.')); }
      if (circ.heads) { add(hex('#ffd24a'), T('Satellite above a head: its OV circuit copies the token it attends to (gold) or suppresses it (blue) — from the weights.')); add(hex('#b48cff'), T('Plate under a head: its QK circuit matches by position (violet) or the same token (green) — from the weights.')); }
      add(null, T('Discs on each floor: every channel of the residual stream (inner) and of the MLP output (outer) for the token on stage; warm = positive, cool = negative, brightness = size.'));
      add(null, T('Lens words beside the stage column: what the model would say if it stopped after that layer.'));
      add(null, T('Below the floor: the vocabulary, every token where the embedding table puts it. In front of the entrance: what you are typing, split and merged into tokens.'));
    } else if (kind === 'nave') {
      add(null, T('You walk from the input to the answer; each bay is one layer (or operator).'));
      add(null, T('Floor relief: where the query looked over the picture (or the feature map itself); higher and brighter = more.'));
      add(null, T('Windows: one per head (or strongest channel) with its own map. Lanterns: one per head or channel, size = its strongest value. Beams: from a head to the patch it looked at most.'));
      add(null, T('Pillars at the far end: the answer; height = probability.'));
    } else if (kind === 'river') {
      add(null, T('Time runs along the walk. The floor is the sound; each line on the left wall is one layer, its bumps the size of every frame; arcs join a frame to the frame it attended to most.'));
      add(null, T('Letters stand where they were heard (size = confidence); words span their letters. The landscape on the right is layers × time.'));
    } else if (kind === 'lift') {
      add(null, T('The graph on the ground; each floor above is a layer, every node standing where that layer’s features put it. Colour = predicted class, red = wrong, size = confidence.'));
    } else if (kind === 'descent') {
      add(null, T('Each landing is a denoising step, as high as its noise level; its relief is the latent. Lanterns are the prompt’s words, as large as the picture attended to them at that step.'));
    } else if (kind === 'building') {
      add(null, T('A storey per layer, a room per tensor; floor area = bytes, colour = how it is stored.'));
    } else if (kind === 'formulas') {
      add(null, T('A bay per block of the model’s equations; every plate on the walls is one equation (its formula is its label, the tensors it names are in its details); the lit plate is the one the Math view shows. Pedestals in the aisle: a block walked on a real input — the first values of every stage, green when they match the engine’s own, red when they do not.'));
    } else if (kind === 'agents') {
      add(null, T('Time runs along the walk; a lane per kind of step; a block per step from its start to its end, as tall as the tokens it used, red when it failed, amber while it runs. Pillars at the far end: the models, as tall as their share of the tokens. The gate is the playhead.'));
    } else if (kind === 'world' && S.family === 'way') {
      add(null, T('Walk through the model: from what it reads, past a wall for every layer with the numbers it really handed on, to its answer.'));
      add(null, T('Sizes, heights and colours are the values the app measured for this view; point at a part to read them.'));
    } else if (kind === 'world') {
      add(null, T('One prompt, start to end: its text, tokens, embedding rows, the layers, the top logits, the distribution after the sampling rules (pillar height = probability), the output. Glass panes are portals.'));
    } else add(null, T('Sizes, heights and colours are the values the app measured for this view; point at a part to read them.'));
    return rows;
  }
  function legendUi2(show) {
    const p = $('legend'); if (!p) return;
    if (show != null) p.hidden = !show; else p.hidden = !p.hidden;
    if (p.hidden) return;
    p.textContent = ''; const h = el('div', 'row'); h.appendChild(el('b', null, T('What am I looking at?'))); h.appendChild(el('span', 'grow')); const x = el('button', 'small', '✕'); x.onclick = () => legendUi2(false); h.appendChild(x); p.appendChild(h);
    const keys = el('div', 'muted'); keys.textContent = T('Controls: drag = look around · wheel = zoom · W A S D Q E = move · click = choose · double click or F = focus · Esc = step out · / = find a part · N = walk in · O = overview · M = world map · Ctrl+drag = grab a part · right click = quick menu · Ctrl+Z = undo');
    for (const [sw, text] of legendRows()) { const r = el('div', 'lg'); if (sw) { const s = el('i'); s.style.background = HEX(sw); r.appendChild(s); } r.appendChild(el('span', null, text)); p.appendChild(r); }
    p.appendChild(keys);
  }
  // Where you are: model · room · layer · token.
  function hereUpdate() {
    const c = $('here'); if (!c) return;
    const st = S.state, bits = [];
    if (st.model) bits.push(st.model);
    if (st.view) bits.push(roomLabel(st.view));
    if (st.layer != null) bits.push(T('layer') + ' ' + st.layer);
    if (st.head != null) bits.push(T('head') + ' ' + st.head);
    const t = hall.on ? S.nodes.get('t' + hall.stage) : null;
    if (t) bits.push(T('token') + ' ' + hall.stage + ' “' + (t.l || '') + '”'); else if (st.token != null) bits.push(T('token') + ' ' + st.token);
    const text = bits.join(' · ');
    if (c.textContent !== text) c.textContent = text;
    c.hidden = !S.connected || !bits.length;
  }
  // A neuron up close.
  const neuron = { key: '' };
  function neuronAsk(n) {
    if (!n || n.k !== 'neuron' || !n.t || n.t.layer == null || n.t.unit == null || !hall.on) return;
    const key = n.t.layer + '.' + n.t.unit; if (key === neuron.key) return; neuron.key = key;
    ask('spaces.embedding', { op: 'neuron', layer: n.t.layer, unit: n.t.unit, k: 6 }, (r, err) => {
      if (!r || neuron.key !== key) { if (err) toast(err); return; }
      emb.marks.clear(); emb.arrows = [];
      for (const h of r.promotes) { emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'q', label: '↑ “' + h.text + '” ' + (h.cosine >= 0 ? '+' : '') + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#ffbe5a', w: 0.6 }); }
      for (const h of r.suppresses) { emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'far', label: '↓ “' + h.text + '” ' + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#7aa8ff', w: 0.4 }); }
      for (const h of r.reads) { if (emb.marks.has(h.id)) continue; emb.marks.set(h.id, { id: h.id, text: h.text, kind: 'near', label: '⇠ “' + h.text + '” ' + h.cosine.toFixed(2) }); emb.arrows.push({ from: n.id, b: h.id, c: '#78dcaa', w: 0.4 }); }
      const line = (l, a) => l + ' ' + a.map((h) => '“' + h.text + '”').join(' ');
      neuron.text = line(T('writes up') + ':', r.promotes) + '\n' + line(T('writes down') + ':', r.suppresses) + '\n' + line(T('reads') + ':', r.reads); if (focus.stack.length) focusUi();
      $('info-text').textContent = 'L' + r.layer + ' · ' + T('neuron') + ' ' + r.unit + ' / ' + r.neurons + '\n' + line(T('writes up') + ':', r.promotes) + '\n' + line(T('writes down') + ':', r.suppresses) + '\n' + line(T('reads') + ':', r.reads) + (n.d ? '\n' + n.d : '');
      S.dirty = true; labels.key = '';
    });
  }
  function detailInit() {
    const b = $('legend-btn'); if (b) b.onclick = () => legendUi2();
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === '?') legendUi2(); });
    setInterval(hereUpdate, 400);
  }

