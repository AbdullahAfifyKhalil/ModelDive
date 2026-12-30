  // A place that has no 3-D scene of its own shows its page as the window draws it, to read here.
  const pageShot = { img: null, of: '', at: 0, busy: false };
  function openPage() { openTab('page'); pageShot.img = null; pageShot.of = ''; }
  function paintPage(c, W, H, rr) {
    const ink = S.lightTheme ? '#0f172a' : '#f4f8ff', [head, text] = placeSay(), now = performance.now(); topBar(c, W, rr, ink); c.fillStyle = ink; c.font = '800 30px system-ui, sans-serif'; c.fillText(head, 24, 112, 380); c.font = '500 22px system-ui, sans-serif'; c.fillStyle = S.lightTheme ? '#475569' : '#b7c9e0'; c.fillText(text, 420, 112, 580);
    if (!pageShot.busy && (pageShot.of !== S.state.view || now - pageShot.at > 2500)) { pageShot.busy = true; const v = S.state.view; ask('snapshot.view', { view: v, width: 1000, height: 610, theme: S.lightTheme ? 'light' : 'dark' }, (r, err) => { pageShot.busy = false; pageShot.at = performance.now(); pageShot.of = v; const b64 = r && (r.png || r.data || (r.image && r.image.data)); if (err || !b64) { pageShot.err = err || ''; S.menuDirty = true; return; } createImageBitmap(new Blob([Uint8Array.from(atob(b64), (q) => q.charCodeAt(0))], { type: 'image/png' })).then((im) => { if (pageShot.img && pageShot.img.close) pageShot.img.close(); pageShot.img = im; S.menuDirty = true; }).catch(() => {}); }, true); }
    if (pageShot.img) c.drawImage(pageShot.img, 20, 140, W - 40, 600); else { c.fillStyle = ink; c.font = '600 28px system-ui, sans-serif'; c.fillText(pageShot.err || T('Loading…'), 26, 380, W - 60); }
  }
  // The shelf itself, on the menu's canvas.
  function paintShelf(c, W, H, rr) {
    fetchPicks(); const list = (picks.ready ? picks.list.ready : picks.list.models) || [], per = 9, pages = Math.max(1, Math.ceil(list.length / per)), ink = S.lightTheme ? '#0f172a' : '#f4f8ff', t = performance.now() / 1000; picks.page = Math.min(picks.page, pages - 1); c.textAlign = 'left';
    const press = (r, text, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.5)' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = ink; c.font = '700 26px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 16); c.textAlign = 'left'; menuButtons.push({ r, f, label: text }); };
    c.fillStyle = ink; c.font = '800 40px system-ui, sans-serif'; c.fillText(picks.ready ? T('Ready models') : T('AI models'), 218, 42, 270); c.fillStyle = S.lightTheme ? '#475569' : '#a9bdd6'; c.font = '500 21px system-ui, sans-serif'; c.fillText(picks.ready ? T('From Hugging Face, checked to run here') : T('Built-in examples and models on this computer'), 218, 80, 270); if (!inLobby()) press([20, 22, 180, 62], homeAt() ? T('Press again to go home') : '⌂ ' + T('Home'), () => { homeAsk(); return ' '; });
    let right = W - 20; const add = (w, text, f) => { right -= w; press([right, 22, w, 62], text, f); right -= 10; }; add(66, '✕', () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; }); if (pages > 1) { add(58, '▶', () => { shelfPage(1); return ' '; }); c.fillStyle = ink; c.font = '700 24px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText((picks.page + 1) + ' / ' + pages, right - 26, 53, 74); c.textAlign = 'left'; right -= 72; add(58, '◀', () => { shelfPage(-1); return ' '; }); } add(230, picks.ready ? '⌂ ' + T('Mine') : '⬇ ' + T('Ready models'), () => { picks.ready = !picks.ready; picks.page = 0; return ' '; });
    if (!list.length) { c.fillStyle = ink; c.font = '600 28px system-ui, sans-serif'; c.fillText(T('Loading…'), 26, 380); }
    list.slice(picks.page * per, (picks.page + 1) * per).forEach((m, i) => {
      const w = 320, h = 207, r = [20 + (i % 3) * 332, 106 + Math.floor(i / 3) * 218, w, h], idx = menuButtons.length, hot = S.menuHover === idx, id = motionOf(m), on = m.open || m.name === S.state.model, name = m.name.replace(/ \(.*\)$/, '').replace(/\.(gguf|safetensors|onnx|pt|bin)$/i, ''), top = m.example ? m.kind : name, sub = m.example || m.ready ? m.about : m.kind || T('On this computer');
      c.fillStyle = S.lightTheme ? (hot ? '#dbeafe' : '#ffffff') : hot ? 'rgba(52,88,140,0.98)' : 'rgba(36,54,88,0.96)'; rr(...r, 20); c.fill(); c.fillStyle = S.lightTheme ? '#e8eef7' : 'rgba(8,14,28,0.72)'; rr(r[0] + 8, r[1] + 8, w - 16, 108, 14); c.fill(); motion(c, id, r[0] + 12, r[1] + 11, w - 24, 102, t + i * 0.83);
      c.strokeStyle = on ? '#5fe3a1' : hot ? '#ffffff' : MOTIONS[id]; c.globalAlpha = on || hot ? 1 : 0.6; c.lineWidth = on || hot ? 5 : 2.5; rr(...r, 20); c.stroke(); c.globalAlpha = 1; c.textAlign = 'left'; c.textBaseline = 'middle';
      c.fillStyle = ink; c.font = '700 26px system-ui, sans-serif'; c.fillText((on ? '● ' : '') + top, r[0] + 16, r[1] + 137, w - 32); c.fillStyle = S.lightTheme ? '#475569' : '#b7c9e0'; c.font = '500 18px system-ui, sans-serif'; const L = ['']; for (const q of String(sub).split(/\s+/)) { const z = L[L.length - 1]; if (z && c.measureText(z + ' ' + q).width > w - 32) L.push(q); else L[L.length - 1] = z ? z + ' ' + q : q; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((q, k) => c.fillText(q, r[0] + 16, r[1] + 163 + k * 22, w - 32));
      menuButtons.push({ r, f: () => openModel(m), label: top });
    });
  }
  function pickItems(body) {
    fetchPicks(); const v = worldOf(S.state.view) || 'Live', L = [], go = (label, f, on, hint) => L.push([() => { f(); return label; }, label, on !== false, hint]), head = [];
    if (v === 'Algorithms') {
      const A = picks.list.algos || [], fam = picks.at;
      if (!fam) { const m = new Map(); for (const a of A) m.set(a.family, (m.get(a.family) || 0) + 1); for (const [f, n] of m) go('▸ ' + pretty(T(f)) + ' · ' + n, () => { picks.at = f; picks.page = 0; }); }
      else { head.push([() => { picks.at = ''; picks.page = 0; return T('Back'); }, '⟵ ' + T('Back'), true]); for (const a of A) if (a.family === fam) go(a.name, () => onComputer('view.algorithms.run', { id: a.id, play: false }, 'Algorithms')); }
    } else if (v === 'Bioinformatics') {
      for (const [k, name] of LIFE()) go('⌬ ' + name, () => lifeRun(k), true, T('Step by step, worked out from the letters')); for (const [k, name] of [['substitution', T('Change a letter')], ['insertion', T('Add a letter')], ['deletion', T('Remove a letter')]]) go('✎ ' + name, () => lifeRun('mutation', { kind: k }), true, T('Mutation'));
      go('⌬ ' + T('Run the protein model'), () => onComputer('view.bioinformatics.run', {}, v)); go('⌬ ' + T('Protein model'), () => onComputer('view.bioinformatics.tab', { tab: 'structure' }, v));
      const a = viewAction('algorithm'), p = a && (a.params || []).find((x) => x.name === 'id'); for (const x of (p && (p.enum || p.choices)) || []) go(pretty(x), () => onComputer('view.bioinformatics.algorithm', { id: x }, v));
    } else if (v === 'Datasets 3-D') {
      go('∷ ' + T('Show a sample dataset'), () => onComputer('view.datasets_3_d.sample', {}, v)); for (const [how, name] of [['map', T('Show as a map')], ['table', T('Show as a table')]]) go(name, () => onComputer('view.datasets_3_d.arrange', { how }, v)); for (const m of ['pca', 'umap', 'tsne']) go(T('Projection method') + ': ' + m.toUpperCase(), () => onComputer('view.datasets_3_d.method', { method: m }, v)); for (const m of ['kmeans', 'hdbscan']) go(T('Clustering') + ': ' + m, () => onComputer('view.datasets_3_d.cluster', { method: m }, v)); for (const m of ['label', 'cluster', 'outlier', 'length']) go(T('Colour') + ': ' + pretty(m), () => onComputer('view.datasets_3_d.color', { by: m }, v));
    } else {
      // A cell model: which cells, and what is done to them.
      if (S.nodes.has('cellgemma_core')) for (const n of S.nodes.values()) if (n.k === 'context' || n.k === 'perturbation') { const a = viewAction('cell'), key = n.k === 'context' ? 'context' : 'kind', p = a && (a.params || []).find((x) => x.name === key), o = (p && (p.enum || p.choices)) || [], w = o[+n.id.split('_')[1]]; if (w) go('◉ ' + (n.l || pretty(w)), () => onComputer('view.live.cell', { [key]: w }, 'Live')); }
      for (const m of picks.list.models || []) go((m.open || m.name === S.state.model ? '● ' : '◆ ') + (m.kind ? m.kind + ' · ' : '') + m.name.replace(/ \(.*\)$/, ''), () => openModel(m), true, m.about || T('On this computer'));
      if (modelView() === 'Live') go('⌨ ' + T('Prompt'), () => { S.vtab = 'keys'; }, true, T('Write your own words for the model'));
    }
    const per = v === 'Live' ? 9 : 14 - head.length, pages = Math.max(1, Math.ceil(L.length / per)); picks.page = Math.min(picks.page, pages - 1);
    body.push(...head, ...L.slice(picks.page * per, (picks.page + 1) * per)); if (pages > 1) body.push([() => { picks.page = (picks.page + 1) % pages; return T('Next'); }, T('Next') + ' ⟶ ' + (picks.page + 1) + '/' + pages, true]);
  }
  // What a part does, in a sentence anyone can read.
  const touching = (n) => { const L = []; for (const e of S.edges.values()) if (/^ct/.test(e.id) && (e.a === n.id || e.b === n.id)) { const o = S.nodes.get(e.a === n.id ? e.b : e.a); if (o && o.l) L.push([e.w || 0, o.l]); } return L.sort((a, b) => b[0] - a[0]).slice(0, 4).map((x) => x[1]); };
  const residueOf = (n) => { let best = n, far = 1e9; for (let i = 0; ; i++) { const c = S.nodes.get('ca' + i); if (!c) break; const d = len(sub(c.p, n.p)); if (d < far) { far = d; best = c; } } return best; };
  function plainly(n) {
    const r = roleOf(n); if (n.k === 'head') return r >= 0 ? [T('Copies from the word just before'), T('Resting: it looks at the first word when it has nothing to do'), T('Looks at the word itself'), T('Continues a pattern seen earlier'), T('Finds the same word earlier in the text'), T('Fixes on one particular word'), T('Spreads its attention over many words')][r] : T('Looks back at earlier words and brings over what it needs');
    if (/^F/.test(n.id)) return T('Rewrites each word with what the model has learned'); if (n.k === 'layer') return T('One step of the model: every word passes through it');
    if (n.k === 'terrain') return (/mlp|ffn|expert|\b(gate|up|down|fc\d?|dense|w[123]|wi|wo)\b/i.test(n.id + ' ' + n.l) ? T('Rewrites each word with what the model has learned') : T('Looks back at earlier words and brings over what it needs')) + ' · ' + T('What the model has learned: each height is the size of its weights'); if (n.id === 'embed') return T('Turns each word into numbers the model can work with'); if (n.k === 'field' || n.k === 'neuron') return T('The numbers flowing through here, one point each');
    if (n.k === 'residue') { const near = touching(n); return T('One amino acid of the chain') + (near.length ? '  ↔  ' + near.join(', ') : ''); }
    if (rich.kind === 'algorithm') return String(S.title || '').split(' — ').slice(1).join(' — '); return /^(stream|token|kv|estar|traj)$/.test(n.k) ? T('A word on its way up through the layers') : '';
  }
  // Leaf through what a place holds: models, algorithms, datasets, proteins, one after the other.
  // The processes of life, each worked out from a sequence of letters.
  // The live processes come from the app's own list (`life:keys`), so a new one shows up by itself.
  const LIFE = () => (S.strings['life:keys'] || 'replication,transcription,splicing,translation,folding,mutation,pcr,digest,crispr').split(',').map((k) => [k, S.strings['life:' + k] || pretty(k)]);
  const lifeNow = () => (/^life-(\w+)/.exec(S.family || '') || [])[1] || 'replication';
  const lifeRun = (process, more) => { S.play = true; onComputer('view.bioinformatics.life', { process, ...more }, 'Bioinformatics'); };
  const leaf = { Live: 0, Algorithms: -1, 'Datasets 3-D': 0, Bioinformatics: 0 };
  function shelfOf(v) {
    fetchPicks();
    if (v === 'Algorithms') { const A = picks.list.algos || []; if (leaf[v] < 0) leaf[v] = Math.max(0, A.findIndex((a) => (S.title || '').startsWith(a.name))); return A.map((a) => [a.name, () => onComputer('view.algorithms.run', { id: a.id, play: false }, v)]); }
    if (v === 'Datasets 3-D') return [['sentences', T('Sentences')], ['colours', T('Colours')], ['cities', T('Cities')], ['messages', T('Messages')]].map(([k, name]) => [name, () => onComputer('view.datasets_3_d.sample', { name: k }, v)]);
    if (v === 'Bioinformatics') return [...LIFE().map(([k, name]) => [name, () => lifeRun(k)]), ...[['example', T('Protein model')], ['insulin', T('Human Insulin')], ['gfp', T('GFP Fluorophore')], ['hemoglobin', T('Hemoglobin Beta')], ['p53', T('p53 Tumor Suppressor')], ['lysozyme', 'P61626']].map(([k, name]) => [name, () => onComputer('view.bioinformatics.show', { name: k }, v)])];
    return (picks.list.models || []).map((m) => [(m.kind ? m.kind + ' · ' : '') + m.name, () => openModel(m)]);
  }
  function turnPage(d) { const v = worldOf(S.state.view) || 'Live', L = shelfOf(v); if (v === 'Live') leaf[v] = Math.max(0, (picks.list.models || []).findIndex((m) => m.open || m.name === S.state.model)); if (!L.length) { toast(T('Loading…')); return; } leaf[v] = (Math.max(0, leaf[v]) + d + L.length) % L.length; const [name, go] = L[leaf[v]]; go(); toast(name + '   ' + (leaf[v] + 1) + ' / ' + L.length, 3500); }
  // Run what is here, again, on the computer.
  function runHere() {
    const v = S.state.view; S.play = true;
    if (v === 'Algorithms') onComputer('view.algorithms.run', { play: false }, v); else if (rich.kind === 'life') lifeRun(lifeNow()); else if (v === 'Bioinformatics') onComputer('view.bioinformatics.run', {}, v); else if (v === '3-D world' && viewAction('build')) onComputer('view.3_d_world.build', {}, v); else if (v === 'Datasets 3-D') onComputer([...S.nodes.values()].some((n) => n.k === 'point') ? 'view.datasets_3_d.cluster' : 'view.datasets_3_d.sample', S.nodes.has('about') ? { method: 'kmeans' } : {}, v); else if (S.state.busy) call('view.live.stop', {}); else if (S.nodes.has('cellgemma_core')) onComputer('view.live.cell', {}, v); else if (v === 'Live network' || !hall.on && S.nodes.size) { liveFirst(0, true); } else runLiveInVR();
  }
  // What is on now, in one line: the thing, what kind it is, and what it is doing.
  function nowLine() {
    if (homeAt() && !inLobby()) return [T('Press Home again to leave this place'), '', '#ffd479'];
    if (inLobby()) return [T('Pick a world and go in'), '', '#ffd479'];
    const t = String(S.title || '').split(' — '), w = worldOf(S.state.view), tl = S.timeline, at = tl && tl.count > 1 && stepper() ? tl.position + ' / ' + tl.count : '';
    const what = w === 'Live' ? [S.state.kind, S.state.model_title || S.state.model].filter(Boolean).join(' · ') : [T((PLACES.find((x) => x[0] === w) || [])[1] || S.state.view || ''), w === 'Algorithms' ? t[0] : w === 'Bioinformatics' ? (rich.kind === 'life' ? t[0] : (S.nodes.get('title') || {}).l || '') : String(S.source || '').split(/[\\/]/).pop()].filter((x, i, a) => x && a.indexOf(x) === i).join(' · ');
    if (netOn() && net.stages.length && S.connected && !S.pendingCalls) { const i = netAt(), n = net.n; return [what, ...(i < n ? [(S.play ? '▶ ' : '❚❚ ') + Math.max(0, i + 1) + ' / ' + n, S.play ? '#7de3a0' : '#ffd479'] : [T('Ready'), '#9fb4ff'])]; }
    const does = !S.connected ? ['◌ ' + T('Connecting…'), '#ff8f8f'] : S.pendingCalls > 0 && !S.state.busy ? ['◌ ' + T('Loading…'), '#ffd479'] : S.state.busy ? ['● ' + T('Running'), '#7de3a0'] : S.play && stepper() ? ['▶ ' + at, '#7de3a0'] : at ? ['❚❚ ' + at, '#ffd479'] : [T('Ready'), '#9fb4ff'];
    return [what, ...does];
  }
