  // ------------------------------------------------------------------------------------------
  // Round nine: what a part *is*, from the model's own weights and architecture (the app's
  // `spaces.circuits`), beside what it was seen doing.
  // - Anatomy (asked once per model): heads that share keys and values stand in pods around the
  //   key/value trunk they read (grouped-query attention; a model whose heads each have their
  //   own keeps the even ring and has no trunks); rotary positions are rings on the ground, one
  //   per frequency band, with a tick every wavelength of tokens back from the token on stage,
  //   as bright as the chosen head's (or layer's) QK energy in that band; learned positions are
  //   posts under the tokens instead; norm rings sit under a block (before it) or over it
  //   (after it); expert layers get a chamber per expert and the router's traffic to the ones
  //   chosen; recurrent layers get the state's lanes from token to token; the first token gets
  //   a drain when heads rest on it.
  // - Heads: a satellite above a head that copies what it attends to (gold) or suppresses it
  //   (blue), a plate under a head whose QK matches by position (violet) or the same token
  //   (green) — all from QK/OV statistics on the direct path, not from this run.
  // - A head in focus: its QK matrix (who it looks for) and its OV matrix (what attending
  //   writes) over this prompt's tokens stand beside it, its positional kernel under it, and
  //   ribbons run to the earlier heads it reads through Q, K and V and to the later heads that
  //   read it.
  // - Inside a layer (or an MLP in focus): the layer's neurons as districts, clustered by what
  //   they write and named by the tokens the district promotes; the neurons that fired on this
  //   token stand in their own district.
  // - A neuron in focus: its strongest activations over a small built-in corpus, in context.

  const circ = { model: '', anat: null, heads: null, at: 0, head: null, headKey: '', mlp: new Map(), mlpWait: new Set(), ex: null, exKey: '', exTimer: 0 };
  const QKC = ['#b48cff', '#78dc8c', '#ff7a7a', '#8aa0b8', '#59636e'], COMPC = { q: '#ffa24a', k: '#4ad2ff', v: '#7be08a' };
  function circTick() {
    const model = S.state.model || '';
    if (!S.connected || !hall.on) return;
    if (model !== circ.model) { circ.model = model; circ.anat = circ.heads = circ.head = circ.ex = null; circ.headKey = circ.exKey = ''; circ.mlp.clear(); circ.mlpWait.clear(); circ.at = 0; if (tk.data) { tk.data = null; const again = tk.text; tk.text = ''; if (again) tkType(again); } ask('spaces.circuits', { op: 'anatomy' }, (r) => { if (r && r.layers && circ.model === model) { circ.anat = r; S.dirty = true; } }); }
    const now = performance.now();
    if (circ.anat && !circ.heads && now - circ.at > 1500 && circ.anat.layers.some((l) => l.mixer === 'attention')) { circ.at = now; ask('spaces.circuits', { op: 'heads' }, (r) => { if (r && r.status === 'ready' && circ.model === model) { circ.heads = r; S.dirty = true; labels.key = ''; } }); }
    // The layer you stand in (or have in focus) gets its districts.
    const l = circLayer();
    if (l != null && circ.anat && (circ.anat.layers[l] || {}).ff === 'dense' && !circ.mlp.has(l) && !circ.mlpWait.has(l)) { circ.mlpWait.add(l); ask('spaces.circuits', { op: 'mlp', layer: l, k: 12 }, (r) => { circ.mlpWait.delete(l); if (r && r.clusters && circ.model === model) { circ.mlp.set(l, r); S.dirty = true; labels.key = ''; if (focus.stack.length) focusUi(); } }); }
  }
  // The layer whose inside is on show: the focused part's, else the one you stand in.
  function circLayer() {
    const top = focus.stack[focus.stack.length - 1], n = top && S.nodes.get(top.id);
    if (n && n.t && n.t.layer != null && (n.k === 'layer' || n.k === 'neuron' || (n.k === 'field' && /^F/.test(n.id)))) return n.t.layer;
    return inside.on && hall.on ? inside.layer : null;
  }
  const circE = (n) => Math.max(0.014, Math.min(0.03, (n.s || 0.01) * 3.2));
  function circStat(l, h) { const H = circ.heads; return H && H.layers[l] ? H.layers[l][h] : null; }
  function circLine(st) { return st ? 'QK: ' + st.qk_name + (st.qk === 0 ? ' (Δ ' + (st.offset ? '−' + st.offset : '0') + ')' : '') + ' · OV: ' + st.ov_name + ' · ' + T('copies') + ' ' + Math.round(st.copy * 100) + '% · ' + T('suppresses') + ' ' + Math.round(st.suppress * 100) + '% · ' + T('same token') + ' ' + st.same.toFixed(1) + 'σ' : ''; }
  function circFocus(n) {
    if (!n || !hall.on) return;
    if (n.k === 'head' && n.t && n.t.layer != null && n.t.head != null) {
      const key = n.t.layer + '.' + n.t.head; if (key === circ.headKey) return; circ.headKey = key; circ.head = null;
      const ids = tk.data && tk.data.tokens ? tk.data.tokens.map((t) => String(t.id)).slice(0, 24) : [];
      ask('spaces.circuits', { op: 'head', layer: n.t.layer, head: n.t.head, ids, text: tk.text || S.state.prompt || S.lastPrompt || '' }, (r, err) => {
        if (circ.headKey !== key) return; if (!r || !r.qk) { if (err) toast(err); return; }
        circ.head = r;
        // The heads it composes with stay in view.
        if (S.isolate && !S.session) for (const way of ['reads', 'read_by']) for (const w of ['q', 'k', 'v']) for (const x of r[way][w].slice(0, 3)) S.isolate.add('H' + x.layer + '.' + x.head);
        // Its own matrices take the place of the layer's weight terrain and channel discs.
        if (S.isolate) for (const m of S.nodes.values()) if (!m.local && (m.k === 'terrain' || m.k === 'field')) S.isolate.delete(m.id);
        S.dirty = true; labels.key = ''; focusUi();
        if (!S.session && focus.stack.length && focus.stack[focus.stack.length - 1].id === n.id) { flyTo(n.p, Math.max(0.14, circE(n) * 7.5)); orbit.pitch = 0.95; }
      });
    } else if (n.k === 'neuron' && n.t && n.t.layer != null && n.t.unit != null) circExamples(n.t.layer, n.t.unit);
    // An MLP (or a layer): look down on its districts.
    else if (!S.session && n.t && n.t.layer != null && (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))) {
      // Only this layer stays (the floors above would hide it), without the weight tiles and channel discs.
      const l = n.t.layer, keep = new Set(); for (const m of S.nodes.values()) if (!m.local && ((m.t && m.t.layer === l && m.k !== 'terrain' && m.k !== 'field' && m.k !== 'stream') || m.k === 'token')) keep.add(m.id);
      keep.add(n.id); S.isolate = keep; S.dirty = true;
      flyTo([0, hall.Y(l) + hall.step * 0.7, 0], 2.0); orbit.pitch = 1.15;
    }
  }
  function circExamples(layer, unit) {
    const key = layer + '.' + unit; if (key === circ.exKey && circ.ex && circ.ex.status === 'ready') return; circ.exKey = key; circ.ex = null; clearTimeout(circ.exTimer);
    const go = () => ask('spaces.circuits', { op: 'examples', layer, unit }, (r) => {
      if (circ.exKey !== key || !r) return; circ.ex = r; if (focus.stack.length) focusUi();
      if (r.status === 'building') circ.exTimer = setTimeout(go, 1500);
    });
    go();
  }
  // The workbench's own lines for the part in focus (2-D and, as text, the headset's panels).
  function circLines(n) {
    const out = [], t = n.t || {};
    if (n.k === 'head') {
      const st = circStat(t.layer, t.head); if (st) out.push(T('From the weights') + ' — ' + circLine(st));
      const r = circ.head && circ.headKey === t.layer + '.' + t.head ? circ.head : null;
      if (r) {
        if (r.groups < r.heads) out.push(T('Shares its keys and values with heads') + ' ' + r.shares_with.join(', ') + ' (' + T('group') + ' ' + r.group + ')');
        const names = (a) => a.map((x) => '“' + x.text + '” ' + (x.z >= 0 ? '+' : '') + x.z.toFixed(1) + 'σ').join(' ');
        out.push(T('Attending to a token raises it most for') + ': ' + names(r.copied.slice(0, 5)));
        out.push(T('and lowers it most for') + ': ' + names(r.suppressed.slice(0, 5)));
        if (r.kernel && r.kernel.length) { const k = r.kernel, lo = Math.min(...k), hi = Math.max(...k); out.push(T('Position kernel') + ': ' + T('peak') + ' Δ −' + k.indexOf(hi) + ' · ' + T('range') + ' ' + (hi - lo).toFixed(2)); }
        const comp = (way, label) => { const bits = []; for (const w of ['q', 'k', 'v']) { const x = r[way][w][0]; if (x) bits.push(w.toUpperCase() + ' L' + x.layer + ' H' + x.head + ' ' + x.score.toFixed(3) + ' (×' + x.times_typical.toFixed(1) + ')'); } if (bits.length) out.push(label + ': ' + bits.join(' · ')); };
        comp('reads', T('Reads earlier heads (composition)')); comp('read_by', T('Read by later heads'));
        out.push(r.note);
      } else if (circ.headKey === t.layer + '.' + t.head) out.push(T('Working out its QK and OV matrices…'));
    } else if (n.k === 'neuron') {
      const x = circ.ex && circ.exKey === t.layer + '.' + t.unit ? circ.ex : null;
      const m = circ.mlp.get(t.layer); if (m && t.unit < m.assign.length) { const c = parseInt(m.assign[t.unit], 36), cl = m.clusters[c]; if (cl) out.push(T('District') + ' ' + (c + 1) + ' / ' + m.k + ' (' + cl.size + ' ' + T('neurons') + '): ' + cl.promotes.slice(0, 5).map((p) => '“' + p.text + '”').join(' ')); }
      if (x && x.status === 'building') out.push(T('Reading the corpus…') + ' ' + Math.round((x.progress || 0) * 100) + '%');
      else if (x && x.examples) { out.push(T('Fires most on') + ' (' + x.corpus_tokens + ' ' + T('tokens') + '):'); for (const e of x.examples.slice(0, 6)) out.push('  ' + e.act.toFixed(2) + '  …' + e.before.slice(-36) + '⟦' + e.token + '⟧' + e.after.slice(0, 18) + '…'); if (!x.examples.length) out.push('  ' + T('nothing in the corpus fired it')); }
    } else if (n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id))) {
      const m = circ.mlp.get(t.layer);
      if (m) { out.push(T('MLP districts (neurons clustered by what they write)') + ':'); m.order.forEach((c) => { const cl = m.clusters[c]; out.push('  ' + (c + 1) + ' · ' + cl.size + ' · ' + cl.promotes.slice(0, 5).map((p) => '“' + p.text + '”').join(' ')); }); }
      const a = circ.anat && circ.anat.layers[t.layer]; if (a) out.push(anatLayerLine(a));
    }
    return out;
  }
  function anatLayerLine(a) {
    const b = [];
    if (a.mixer === 'attention') { b.push(a.heads + ' ' + T('heads') + (a.kv_heads && a.kv_heads < a.heads ? ' / ' + a.kv_heads + ' ' + T('key/value groups') : '')); if (a.rope) b.push(T('rotary') + ' λ ' + a.rope_shortest.toFixed(1) + '–' + Math.round(a.rope_longest)); if (a.window) b.push(T('window') + ' ' + a.window); if (a.sinks) b.push(T('sinks')); if (a.qk_norm) b.push('QK norm'); }
    else b.push(T(a.mixer));
    b.push(T('norm') + ': ' + [a.norm_before_mixer || a.norm_before_ff ? T('before') : '', a.norm_after_mixer || a.norm_after_ff ? T('after') : ''].filter(Boolean).join(' + '));
    b.push(a.ff === 'experts' ? a.experts + ' ' + T('experts') + ', ' + a.experts_per_token + ' ' + T('per token') : a.ff === 'dense' ? a.neurons + ' ' + T('neurons') : T(a.ff));
    return b.join(' · ');
  }
  function anatomyLayout() {
    if (!hall.on || !circ.anat) return;
    const A = circ.anat, L = Math.min(hall.layers, A.layers.length), step = hall.step, Y = hall.Y, R = hall.R, sa = hall.stageAng;
    const node = (n) => { n.local = true; S.nodes.set(n.id, n); return n; };
    const edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    const lit = S.state.layer, fl = circLayer();
    const top = focus.stack[focus.stack.length - 1], fn = top && S.nodes.get(top.id);
    let sinkHeads = 0;
    // A head's matrices are out: the overview's rings step back.
    const mat = !!(circ.head && fn && fn.k === 'head' && fn.t && circ.headKey === fn.t.layer + '.' + fn.t.head);
    for (let l = 0; l < L; l++) {
      const a = A.layers[l], y = Y(l);
      // A layer on its own (its districts are out): the other layers' anatomy steps back.
      if (fl != null && l !== fl && !(fn && fn.k === 'head')) continue;
      // Norms: under the block when they come before it, over it when after.
      const nr = (id, yy, text) => node({ id, k: 'norm', p: [0, yy, 0], ring: [0.3, 0.312], b: [0.312, step * 0.012, 0.312], c: '#5fd4c4', a: 0.45, d: text, t: { layer: l } });
      if (mat) { /* hidden */ } else if (a.norm_before_mixer || a.norm_before_ff) nr('~nb' + l, y + step * 0.2, 'L' + l + ' · ' + T('norm before the block'));
      if (!mat && (a.norm_after_mixer || a.norm_after_ff)) nr('~na' + l, y + step * 0.86, 'L' + l + ' · ' + T('norm after the block'));
      if (a.mixer === 'attention') {
        const H = a.heads, G = a.kv_heads && a.kv_heads < H ? a.kv_heads : 0;
        for (let h = 0; h < H; h++) {
          const n = S.nodes.get('H' + l + '.' + h); if (!n) continue;
          if (roleOf(n) === 1) sinkHeads++;
          if (G) {
            // Pods: the heads of a group stand together, a gap between groups.
            const g = Math.floor(h * G / H), per = H / G, j = h - Math.ceil(g * per);
            const ca = (g + 0.5) / G * TAU + l * 0.21, ang = ca + ((j + 0.5) / per - 0.5) * (TAU / G) * 0.6;
            n.p = hallP(ang, 0.2, y + step * 0.5);
          }
          const st = circStat(l, h);
          if (st) {
            if (!n._cd) { n._cd = 1; n.d = (n.d || '') + '\n' + circLine(st); }
            if (st.ov < 2) node({ id: '~ho' + l + '.' + h, k: 'mark', p: [n.p[0], n.p[1] + step * 0.2, n.p[2]], s: step * 0.035, c: st.ov ? '#6aa8ff' : '#ffd24a', a: 1.3, d: 'L' + l + ' H' + h + ' · OV: ' + st.ov_name, t: { layer: l, head: h } });
            if (st.qk < 2) node({ id: '~hq' + l + '.' + h, k: 'mark', p: [n.p[0], n.p[1] - step * 0.19, n.p[2]], b: [step * 0.07, step * 0.012, step * 0.07], c: QKC[st.qk], a: 1.1, d: 'L' + l + ' H' + h + ' · QK: ' + st.qk_name + (st.qk === 0 ? ' Δ −' + st.offset : ''), t: { layer: l, head: h } });
          }
        }
        if (G) for (let g = 0; g < G; g++) {
          const ca = (g + 0.5) / G * TAU + l * 0.21, id = '~kv' + l + '.' + g;
          node({ id, k: 'kvtrunk', p: hallP(ca, 0.085, y + step * 0.5), b: [step * 0.1, step * 0.3, step * 0.1], c: '#5ac8a0', a: l === lit || l === fl ? 1.3 : 0.85, l: l === lit || l === fl ? 'K/V ' + g : '', d: 'L' + l + ' · ' + T('keys and values of group') + ' ' + g + ' · ' + T('shared by heads') + ' ' + Math.ceil(g * H / G) + '–' + (Math.ceil((g + 1) * H / G) - 1), t: { layer: l } });
          // The trunk's branches, for the layer in hand (every layer would be 300 more ribbons).
          if (l === lit || l === fl || (fn && fn.t && fn.t.layer === l)) for (let h = Math.ceil(g * H / G); h < Math.ceil((g + 1) * H / G); h++) if (S.nodes.has('H' + l + '.' + h)) edge('~kve' + l + '.' + h, id, 'H' + l + '.' + h, 0.35, '#5ac8a0');
        }
      }
      // Experts: a chamber each, the router in the middle, traffic to the chosen ones.
      if (a.experts) {
        const E = Math.min(64, a.experts);
        for (let e = 0; e < E; e++) node({ id: '~xc' + l + '.' + e, k: 'chamber', p: hallP(e / E * TAU + l * 0.1, 0.5, y + step * 0.5), b: [Math.min(0.07, 0.5 * TAU / E * 0.3), step * 0.22, Math.min(0.07, 0.5 * TAU / E * 0.3)], c: '#6a5a8a', a: 0.35, d: 'L' + l + ' · ' + T('expert') + ' ' + e + ' · ' + T('not chosen for this token'), t: { layer: l, unit: e } });
        let used = 0;
        for (let e = 0; e < E; e++) { const n = S.nodes.get('E' + l + '.' + e); if (!n) continue; n.p = hallP(e / E * TAU + l * 0.1, 0.5, y + step * 0.5); const w = Math.max(0.05, Math.min(1, ((n.s0 || 0.01) - 0.006) / 0.01)); if (!used++) node({ id: '~rt' + l, k: 'router', p: [0, y + step * 0.5, 0], s: step * 0.12, c: '#e6a0ff', a: 1.2, l: l === lit || l === fl ? T('router') : '', d: 'L' + l + ' · ' + T('router') + ': ' + a.experts_per_token + ' / ' + a.experts + ' ' + T('experts per token'), t: { layer: l } }); edge('~rte' + l + '.' + e, '~rt' + l, n.id, w, '#e6a0ff'); const ch = S.nodes.get('~xc' + l + '.' + e); if (ch) { ch.a = 0.9; ch.c = '#b48cff'; ch.d = n.d; } }
      }
      // Recurrent layers: the state runs from token to token (no attention to draw).
      if (a.mixer !== 'attention') {
        const m = S.nodes.get('M' + l); let prev = null, k = 0;
        for (const [i] of hall.ang) { const s = S.nodes.get('st' + i + '.' + (l + 1)); if (s && !s.hid) { if (prev && k < 400) edge('~se' + l + '.' + k++, prev.id, s.id, 0.3, '#5ad2c8'); prev = s; } }
        if (m && m.v && m.v.length) node({ id: '~sc' + l, k: 'field', p: [0, y + step * 0.5, 0], v: m.v, g: [1, m.v.length], polar: [0.16, 0.24], ring: [0.16, 0.24], b: [0.24, step * 0.25, 0.24], l: l === lit ? T('state') : '', d: 'L' + l + ' · ' + T('state channels') + ' · ' + (m.d || ''), t: { layer: l }, fc: [0.35, 0.85, 0.8] });
      }
    }
    // Rotary positions: a ring per frequency band on the ground.
    const first = A.layers.find((x) => x.mixer === 'attention');
    if (mat || fl != null) { /* the rings would lie under the matrices or the districts */ } else if (A.positions === 'rotary' && A.band_wavelengths.length && first && first.rope) {
      const B = A.band_wavelengths.length, yg = Y(0) - 0.193; let en = null, who = '';
      const sel = S.nodes.get(S.selected), ht = (fn && fn.k === 'head' ? fn : sel && sel.k === 'head' ? sel : null);
      if (circ.heads) {
        const acc = new Array(B).fill(0); let cnt = 0;
        const addHead = (l, h) => { const st = circStat(l, h); if (st && st.bands.length === B) { st.bands.forEach((x, i) => { acc[i] += x; }); cnt++; } };
        if (ht && ht.t) { addHead(ht.t.layer, ht.t.head); who = 'L' + ht.t.layer + ' H' + ht.t.head; }
        else { const ls = lit != null ? [lit] : [...Array(L).keys()]; for (const l of ls) for (let h = 0; h < ((A.layers[l] || {}).heads || 0); h++) addHead(l, h); who = lit != null ? 'L' + lit : T('all heads'); }
        if (cnt) { const m = Math.max(1e-9, ...acc); en = acc.map((x) => x / m); }
      }
      const nt = hall.ang.size, pitch = nt > 1 ? (TAU - 0.95) / (nt - 1) : 0.2;
      for (let b = 0; b < B; b++) {
        const r = 0.3 + 0.62 * (b + 0.5) / B, wl = A.band_wavelengths[b], e = en ? en[b] : 0.35;
        node({ id: '~rp' + b, k: 'rope', p: [0, yg, 0], ring: [r - 0.003 - 0.009 * e, r + 0.003 + 0.009 * e], b: [r + 0.02, 0.002, r + 0.02], c: '#b48cff', a: 0.25 + 0.75 * e, l: b === 0 || b === B - 1 || e > 0.8 ? 'λ ' + (wl < 10 ? wl.toFixed(1) : Math.round(wl)) : '', lp: hallP(sa + 0.1, r, yg + 0.02), d: T('Rotary band') + ' ' + (b + 1) + ' / ' + B + ' · ' + T('one turn every') + ' ' + (wl < 10 ? wl.toFixed(1) : Math.round(wl)) + ' ' + T('tokens') + (en ? ' · ' + T('QK energy') + ' ' + Math.round(e * 100) + '% (' + who + ')' : '') });
        // A tick every wavelength, back from the token on stage.
        if (wl * pitch < TAU - 1 && wl >= 1.5) for (let k = 1; k <= 10 && k * wl * pitch < TAU - 1; k++) node({ id: '~rt' + b + '_' + k, k: 'rope', p: hallP(sa - k * wl * pitch, r, yg + 0.002), b: [0.004, 0.004, 0.004], c: '#d8c4ff', a: 0.6 + 0.6 * e, d: T('Rotary band') + ' ' + (b + 1) + ': ' + k + ' × ' + wl.toFixed(1) + ' ' + T('tokens') + ' ' + T('back') });
      }
    } else if (A.positions === 'learned') {
      let k = 0; for (const [i, ang] of hall.ang) if (k++ < 128) node({ id: '~pp' + i, k: 'rope', p: hallP(ang, R - 0.06, Y(0) - 0.07), b: [0.004, 0.012, 0.004], c: '#b48cff', a: 1, d: T('learned position row') + ' ' + i });
    }
    // The first token as a drain, when heads rest on it.
    if (sinkHeads && hall.ang.size) { const a0 = hall.ang.values().next().value; node({ id: '~sink', k: 'sink', p: hallP(a0, R, Y(0) - 0.15), b: [0.035, 0.004, 0.035], c: '#8a8f9c', a: 0.95, l: T('sink') + ' · ' + sinkHeads, d: sinkHeads + ' ' + T('heads rest on the first token when they have nothing to read (attention sink)') }); }
    if (first && first.sinks) for (let l = 0; l < L; l++) if (A.layers[l].sinks) node({ id: '~sk' + l, k: 'sink', p: hallP(sa + 0.3, 0.27, Y(l) + step * 0.5), s: step * 0.05, c: '#8a8f9c', d: 'L' + l + ' · ' + T('learned attention sink (an extra logit per head)') });
    // MLP districts of the layer in hand.
    const m = fl != null ? circ.mlp.get(fl) : null;
    if (m) {
      const y = Y(fl) + step * 0.72, gapA = 0.035, total = m.neurons, r0 = 0.63, r1 = 0.9;
      const act = new Map(); for (const n of S.nodes.values()) if (n.k === 'neuron' && n.t && n.t.layer === fl && !n.local) act.set(n.t.unit, n);
      const members = m.clusters.map(() => []); for (let u = 0; u < m.assign.length; u++) members[parseInt(m.assign[u], 36)].push(u);
      let a0 = sa + 0.5; const P = pal();
      m.order.forEach((c, oi) => {
        const cl = m.clusters[c], mem = members[c], span = (TAU - gapA * m.k) * cl.size / total, a1 = a0 + span;
        // The most typical neurons of the district at its rim.
        mem.sort((x, y2) => parseInt(m.typical[y2], 36) - parseInt(m.typical[x], 36));
        const rows = Math.max(4, Math.min(28, Math.round(Math.sqrt(mem.length * (r1 - r0) / Math.max(0.02, span * 0.76))))), cols = Math.ceil(mem.length / rows);
        const v = new Float32Array(mem.length), col = hueRgb(oi / m.k, S.lightTheme ? 0.38 : 0.62);
        for (let i = 0; i < mem.length; i++) { const an = act.get(mem[i]); v[i] = an ? 1 : 0.28 + 0.05 * parseInt(m.typical[mem[i]], 36); }
        node({ id: '~md' + c, k: 'field', ps: 0.018, p: [0, y, 0], v, g: [rows, cols], polar: [r1, r0], sector: [a0, a1], ring: [r0, r1], b: [r1, step * 0.02, r1], fc: col, members: mem, t: { layer: fl }, l: '', d: T('District') + ' ' + (c + 1) + ' · ' + cl.size + ' ' + T('neurons') + ' · ' + T('promotes') + ': ' + cl.promotes.map((p) => '“' + p.text + '”').join(' ') + ' · ' + T('suppresses') + ': ' + cl.suppresses.slice(0, 5).map((p) => '“' + p.text + '”').join(' ') });
        node({ id: '~ml' + c, k: 'label', p: hallP((a0 + a1) / 2, r1 + 0.03, y), b: [0.008, 0.008, 0.008], c: HEX(col), a: 1.2, l: cl.promotes.slice(0, 3).map((p) => p.text).join(' · '), lp: hallP((a0 + a1) / 2, r1 + 0.07, y + 0.01), d: T('District') + ' ' + (c + 1) + ' / ' + m.k + ' · ' + cl.size + ' ' + T('neurons') + ' · ' + cl.promotes.map((p) => '“' + p.text + '”').join(' '), t: { layer: fl } });
        // This token's strongest neurons stand in their own district.
        mem.forEach((u, i) => { const an = act.get(u); if (!an) return; const rr = r1 + (Math.floor(i / cols) + 0.5) / rows * (r0 - r1), ang = a0 + ((i % cols) + 0.5) / cols * span; an.p = [rr * Math.cos(ang), y + step * 0.06, rr * Math.sin(ang)]; });
        a0 = a1 + gapA;
      });
    }
    // The head in focus: its two matrices, its kernel, who it composes with.
    const r = circ.head;
    if (r && fn && fn.k === 'head' && fn.t && circ.headKey === fn.t.layer + '.' + fn.t.head) {
      const n = fn, e = circE(n), ang = Math.atan2(n.p[2], n.p[0]), out = [Math.cos(ang), 0, Math.sin(ang)], side = [-out[2], 0, out[0]];
      const tn = r.tokens.length, at = (k, up) => [n.p[0] + side[0] * k, n.p[1] + up, n.p[2] + side[2] * k];
      const mat = (id, k, v, title, info, fc) => {
        const c = at(k, 0);
        node({ id, k: 'field', p: c, v, g: [tn, tn], b: [e, e * 0.35, e], l: title, lp: [c[0], c[1] + e * 0.75, c[2]], d: info, fc: null, ps: e * 2 / tn * 0.62, t: { layer: n.t.layer, head: n.t.head }, names: r.tokens.map((x) => x.text) });
        node({ id: id + 'b', k: 'plate', p: [c[0], c[1] - e * 0.4, c[2]], b: [e * 1.06, e * 0.008, e * 1.06], c: fc, a: 0.16 });
        // Token names along the near edge (columns) — as many as fit.
        const stepL = Math.max(1, Math.ceil(tn / 8));
        for (let i = 0; i < tn; i += stepL) node({ id: id + 't' + i, k: 'label', p: [c[0] - e + (i + 0.5) / tn * 2 * e, c[1] - e * 0.3, c[2] + e * 1.12], s: e * 0.02, c: '#aab4c8', l: r.tokens[i].text });
      };
      mat('~qk', -e * 1.7, r.qk, 'QK · ' + T('who it looks for'), T('QK matrix: rows = the token looking, columns = the token looked at; warm = attracts, cool = repels') + ' · ' + r.note, '#b48cff');
      mat('~ov', e * 1.7, r.ov, 'OV · ' + T('what attending writes'), T('OV matrix through the unembedding: rows = the token attended to, columns = the token whose logit moves; a warm diagonal = copying') + ' · ' + r.note, '#ffd24a');
      if (r.kernel && r.kernel.length) {
        const k = r.kernel, lo = Math.min(...k), hi = Math.max(...k), w = e * 2.4 / k.length;
        k.forEach((x, i) => { const h = e * 0.06 + e * 0.6 * (hi > lo ? (x - lo) / (hi - lo) : 0); node({ id: '~kn' + i, k: 'kernel', p: [n.p[0] + side[0] * (i - k.length / 2) * w + out[0] * e * 1.4, n.p[1] - e * 0.9 + h, n.p[2] + side[2] * (i - k.length / 2) * w + out[2] * e * 1.4], b: [w * 0.38, h, w * 0.38], c: x === hi ? '#ffffff' : '#b48cff', a: x === hi ? 1.4 : 0.9, l: x === hi ? 'Δ −' + i : '', d: T('Position kernel') + ': ' + i + ' ' + T('tokens') + ' ' + T('back') + ' → ' + x.toFixed(3) }); });
      }
      for (const way of ['reads', 'read_by']) for (const w of ['q', 'k', 'v']) r[way][w].slice(0, 3).forEach((x, i) => { const id = 'H' + x.layer + '.' + x.head; if (S.nodes.has(id)) edge('~cp' + way + w + i, way === 'reads' ? id : n.id, way === 'reads' ? n.id : id, Math.min(1, 0.25 + x.times_typical * 0.12), COMPC[w]); });
    }
  }
  // A hue around the wheel at a fixed lightness (districts side by side read apart).
  function hueRgb(h, l) { const f = (n) => { const k = (n + h * 12) % 12; return l - 0.5 * Math.min(l, 1 - l) * 2 * Math.max(-1, Math.min(k - 3, 9 - k, 1)) * 0.9; }; return [f(0), f(8), f(4)]; }
  // The Labels setting (all / hover / off): kept by the app, so the desktop and every page agree.
  const LABEL_MODES = ['all', 'hover', 'off'], LABEL_NAMES = { all: 'all', hover: 'on hover and selection', off: 'off' };
  function labelsSet(mode, local) {
    if (!LABEL_MODES.includes(mode)) mode = LABEL_MODES[(LABEL_MODES.indexOf(S.labelMode || 'all') + 1) % 3];
    if (mode === S.labelMode) { labelsUi(); return; }
    S.labelMode = mode; store.set('modeldive.labels', mode); labels.key = ''; S.labelsDirty = true; S.menuDirty = true; labelsUi();
    if (!local) { send({ t: 'labels', mode }); toast(T('Labels') + ': ' + T(LABEL_NAMES[mode])); }
  }
  function labelsUi() { const b = $('labels-btn'); if (b) { b.textContent = T('Labels') + ': ' + T(LABEL_NAMES[S.labelMode || 'all']); b.classList.toggle('on', (S.labelMode || 'all') !== 'all'); } }
  function labelsInit() {
    S.labelMode = LABEL_MODES.includes(store.get('modeldive.labels')) ? store.get('modeldive.labels') : 'all';
    const b = $('labels-btn'); if (b) b.onclick = () => labelsSet();
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName) || e.ctrlKey || e.metaKey) return; if (e.key === 'l') labelsSet(); });
    labelsUi();
  }
  function circInit() { setInterval(circTick, 700); }

