  // ------------------------------------------------------------------------------------------
  // Round eight: the tokenization space, live. Whatever is being typed (the hall's prompt box,
  // a room's prompt or text field) is tokenized by the app as you type — no run — and explained
  // (`spaces.tokenize`): the bar above the console shows the tokens with their ids and, for the
  // word you point at, the merges across that word in the order the tokenizer applied them and
  // the pairs it could not join. In the hall the same thing stands on the ground in front of
  // the entrance: characters on the floor, every merge an arch over the two parts it joined (as
  // high as its place in the order), the tokens on top, a red post where no merge was learned,
  // faint arcs for every other vocabulary piece that matches a stretch of the word (the lattice
  // a SentencePiece or WordPiece tokenizer chooses its path through), the comparison model's
  // tokenization as a second row, and behind it the vocabulary forest (`spaces.vocabulary`:
  // a trunk per sampled token, as tall as its merge tree, standing where its last merge was
  // learned — early on the left).

  const asks = new Map();
  function ask(name, args, cb, whole) { const id = 'q' + Date.now() + Math.random().toString(16).slice(2, 6); cb = cb || (() => {}); cb.whole = !!whole; asks.set(id, cb); send({ t: 'call', id, name, args: args || {} }); }
  function askDone(m) {
    const cb = asks.get(m.id); if (!cb) return false;
    asks.delete(m.id);
    const err = m.ok ? null : (m.error && ((m.error.error && m.error.error.message) || m.error.message || m.error.code)) || 'error';
    try { cb(m.ok ? (!cb.whole && m.result && m.result.data && !m.result.tokens && !m.result.op ? m.result.data : m.result) : null, err); } catch (e) { console.error(e); }
    return true;
  }
  const tk = { text: '', data: null, err: null, timer: 0, seq: 0, forest: null, forestFor: '', forestOn: false, word: -1, ms: 0 };
  function tkType(text) {
    if (text === tk.text) return; tk.text = text; clearTimeout(tk.timer);
    tk.timer = setTimeout(() => {
      const my = ++tk.seq, t0 = performance.now();
      if (!text) { tk.data = null; tkShow(); return; }
      ask('spaces.tokenize', { text, compare: true }, (r, err) => { if (my !== tk.seq) return; tk.ms = performance.now() - t0; tk.data = r && r.tokens ? r : null; tk.err = err; tkShow(); });
    }, 60);
  }
  function tkWord(row, i) { return (row.words || []).findIndex((w) => i >= w.first && i < w.first + w.count); }
  function tkShow() {
    const bar = $('tk-live'); if (!bar) return;
    const d = tk.data; S.dirty = true;
    bar.hidden = !d && !tk.err; if (bar.hidden) return;
    bar.textContent = '';
    if (!d) { bar.appendChild(el('span', 'muted', tk.err || '')); return; }
    const head = el('div', 'row');
    head.appendChild(el('b', null, d.tokens.length + ' ' + T('tokens')));
    head.appendChild(el('span', 'muted', d.bytes + ' ' + T('bytes') + ' · ' + (d.merges ? 'BPE · ' + d.merges.toLocaleString() + ' ' + T('merges') : T('vocabulary')) + ' · ' + Math.round(tk.ms) + ' ms' + (d.other ? ' · ' + d.other.model + ': ' + d.other.tokens.length + ' ' + T('tokens') : '')));
    head.appendChild(el('span', 'grow'));
    const fb = el('button', 'small' + (tk.forestOn ? ' on' : ''), T('Vocabulary forest')); fb.onclick = () => { tk.forestOn = !tk.forestOn; if (tk.forestOn) tkForest(); tkShow(); if (tk.forestOn && hall.on) visitTyping(); }; head.appendChild(fb);
    if (hall.on) { const gb = el('button', 'small', T('Go there')); gb.onclick = visitTyping; head.appendChild(gb); }
    bar.appendChild(head);
    const rows = [d].concat(d.other ? [d.other] : []);
    rows.forEach((row, ri) => {
      const line = el('div', 'toks');
      row.tokens.slice(0, 400).forEach((t, i) => {
        const w = tkWord(row, i), sp = el('span', 'tk' + (w % 2 ? ' alt' : '') + (ri ? ' other' : ''), t.text);
        sp.appendChild(el('sub', null, String(t.id))); sp.title = '#' + t.id + ' · ' + t.bytes + ' ' + T('bytes');
        sp.onmouseenter = () => { tk.word = ri ? -1 : w; tkSteps(row, w); };
        line.appendChild(sp);
      });
      bar.appendChild(line);
    });
    const st = el('div', 'muted'); st.id = 'tk-steps'; bar.appendChild(st);
    if (d.words && d.words.length) tkSteps(d, Math.max(0, Math.min(d.words.length - 1, tk.word < 0 ? d.words.length - 1 : tk.word)));
  }
  function tkSteps(row, wi) {
    const st = $('tk-steps'), w = row.words && row.words[wi]; if (!st || !w) return;
    const parts = [];
    if (w.steps.length) parts.push('“' + w.text + '”: ' + w.steps.map((s) => s.text + ' #' + s.rank).join(' → '));
    else parts.push('“' + w.text + '”: ' + T('no merges (one piece of the vocabulary each)'));
    if (w.blocked.length) parts.push(T('no merge learned for') + ' ' + w.blocked.map((b) => { const a = row.tokens[w.first + b], c = row.tokens[w.first + b + 1]; return a && c ? a.text + ' + ' + c.text : ''; }).join(', '));
    const others = w.lattice.filter((l) => l[1] - l[0] > 1).length - w.count;
    if (others > 0) parts.push(others + ' ' + T('other vocabulary pieces match'));
    if (row.merges && !w.agrees) parts.push(T('(the replay differs from the tokenizer here)'));
    st.textContent = parts.join(' · ');
  }
  function tkForest() {
    const key = S.state.model || '';
    if (tk.forestFor === key) return; tk.forestFor = key; tk.forest = null;
    ask('spaces.vocabulary', { count: 1500 }, (r) => { if (r && r.rows) { tk.forest = r; S.dirty = true; } });
  }
  function visitTyping() {
    if (!hall.on) return;
    inside.on = false; inside.ride = null;
    if (S.session) { place.scale = 6; place.yaw = 0; place.pos = [0, -(hall.Y(0) - 0.2) * 6, -(hall.R + 1.25) * 6 - 1.2]; }
    else { flyTo([0, hall.Y(0) - 0.05, hall.R + 1.3 + (tk.forestOn ? 0.5 : 0)], tk.forestOn ? 2.6 : 1.5); orbit.yaw = 0; orbit.pitch = 0.5; cam.vy = 0; cam.vp = 0; }
  }
  const HEX = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
  function localsClear() {
    for (const [id, n] of [...S.nodes]) if (id.charCodeAt(0) === 126 && !(n.keep && focus.stack.some((f) => f.id === id))) S.nodes.delete(id);
    for (const id of [...S.edges.keys()]) if (id.charCodeAt(0) === 126) S.edges.delete(id);
  }
  function typingLayout() {
    if (!hall.on) return;
    const d = tk.data, y0 = hall.Y(0) - 0.2 + 0.012, z0 = hall.R + 1.25;
    const node = (n) => { n.local = true; S.nodes.set(n.id, n); return n; };
    const edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    if (d) [d].concat(d.other ? [d.other] : []).forEach((row, ri) => {
      const words = (row.words || []).slice(0, 40); let total = 0; for (const w of words) total += w.chars.length + 1;
      const cw = Math.min(0.03, 2.8 / Math.max(8, total)), z = z0 + ri * 0.42; let x = -total * cw / 2;
      const lv = 0.9 * cw + 0.012;
      node({ id: '~tkn' + ri, k: 'label', p: [x - 0.08, y0 + 0.03, z], s: 0.006, c: '#8b949e', l: ri ? row.model : (S.state.model || ''), d: row.tokens.length + ' ' + T('tokens') });
      words.forEach((w, wi) => {
        const n = w.chars.length, base = '~tk' + ri + '.' + wi + '.', sym = [], X = (u) => x + (w.rtl ? n - u : u) * cw;
        for (let c = 0; c < n; c++) { const id = base + 'c' + c; node({ id, k: 'char', p: [X(c + 0.5), y0, z], b: [cw * 0.42, 0.004, cw * 0.42], c: '#aab4c8', l: w.chars[c], d: T('character') + ' ' + c + ' · “' + w.text + '”' }); sym.push({ id, a: c, b: c + 1, lvl: 0 }); }
        w.steps.forEach((s, si) => {
          const L = sym[s.at], R = sym[s.at + 1]; if (!L || !R) return;
          const lvl = Math.max(L.lvl, R.lvl) + 1, id = base + 'm' + si;
          node({ id, k: 'merge', p: [X((L.a + R.b) / 2), y0 + lvl * lv, z], s: Math.min(0.008, cw * 0.3), c: '#78c8aa', l: s.text, v: [si + 1], d: T('merge') + ' #' + s.rank + ' · ' + (si + 1) + ' / ' + w.steps.length + ' · “' + w.text + '”' });
          edge(base + 'e' + si + 'a', L.id, id, 0.5, '#78c8aa'); edge(base + 'e' + si + 'b', R.id, id, 0.5, '#78c8aa');
          sym.splice(s.at, 2, { id, a: L.a, b: R.b, lvl });
        });
        let hi = 0; for (const s of sym) hi = Math.max(hi, s.lvl);
        const top = y0 + (hi + 1.5) * lv; let a = 0;
        const on = new Set();
        w.path.forEach((b, pi) => {
          const t = row.tokens[w.first + pi], id = base + 't' + pi; on.add(a + ':' + b);
          node({ id, k: 'token', p: [X((a + b) / 2), top, z], s: Math.min(0.012, cw * 0.55), c: ri ? '#96beff' : '#ffbe5a', l: t ? t.text + ' ' + t.id : '', d: t ? T('token id') + ' #' + t.id + ' · ' + t.bytes + ' ' + T('bytes') : '' });
          for (const s of sym) if (s.a >= a && s.b <= b) edge(base + 'p' + pi + '.' + s.a, s.id, id, 0.6, ri ? '#96beff' : '#ffbe5a');
          if (pi && w.blocked.includes(pi - 1)) node({ id: base + 'x' + pi, k: 'marker', p: [X(a), y0 + (top - y0) / 2, z], b: [0.0015, (top - y0) / 2, 0.006], c: '#ff5a5a', a: 0.8, d: T('no merge learned for') + ' ' + ((row.tokens[w.first + pi - 1] || {}).text || '') + ' + ' + (t ? t.text : '') });
          a = b;
        });
        let k = 0;
        for (const l of w.lattice) { if (l[1] - l[0] < 2 || on.has(l[0] + ':' + l[1]) || k >= 32) continue; edge(base + 'l' + k++, base + 'c' + l[0], base + 'c' + (l[1] - 1), 0.12, '#8892a6', -(0.008 + 0.004 * (l[1] - l[0]))); }
        x += (n + 1) * cw;
      });
    });
    if (tk.forestOn && tk.forest) {
      const f = tk.forest, lm = Math.log(f.merges + 2), P = pal();
      f.rows.forEach((r, i) => {
        const [id, text, depth, rank, bytes] = r, base = rank < 0;
        const fx = base ? -1.95 - 0.05 * (i % 7) : -1.8 + 3.6 * Math.log(rank + 2) / lm, fz = z0 + 1.0 + Math.min(24, bytes) * 0.045 + ((id * 7) % 11) * 0.004, h = 0.008 + depth * 0.014;
        node({ id: '~vf' + id, k: 'vocab', p: [fx, y0 + h, fz], b: [0.006, h, 0.006], c: HEX(mix3(P.layer[1], P.head[1], Math.min(1, depth / 8))), a: 0.9, d: T('token id') + ' #' + id + ' · “' + text + '” · ' + T('merge depth') + ' ' + depth + (base ? '' : ' · ' + T('merge') + ' #' + rank) + ' · ' + bytes + ' ' + T('bytes'), vocab: id });
      });
    }
  }

