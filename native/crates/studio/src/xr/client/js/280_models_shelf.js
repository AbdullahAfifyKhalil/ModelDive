  // What to run: chosen here, run on the computer, shown here as it runs.
  const picks = { at: '', page: 0, list: {} };
  const pretty = (s) => String(s).replace(/^bio\./, '').replace(/[_-]+/g, ' ').replace(/^./, (c) => c.toUpperCase());
  function fetchPicks() {
    const get = (k, name, args, take) => { if (picks.list[k]) return; picks.list[k] = picks.was && picks.was[k] || []; picks.was = picks.was || {}; ask(name, args, (r, err) => { let v = []; try { v = err || !r ? [] : take(r); } catch (_) {} picks.list[k] = picks.was[k] = v; S.menuDirty = true; }, true); };
    get('algos', 'view.algorithms.search', { query: '', limit: 1000 }, (r) => JSON.parse(r.message).algorithms.filter((a) => a.implementation && !/^(listed|none|not)/i.test(a.implementation)));
    get('ready', 'models.ready', {}, (r) => (r.models || (r.data && r.data.models) || []).filter((m) => m.fits && !m.gated).map((m) => ({ ...m, ready: true, kind: T(m.purpose), about: T(m.what) + ' · ' + (m.downloaded ? T('On this computer') : sizeOf(m.bytes)) })));
    get('models', 'model.recent', {}, (r) => { const d = r.models ? r : r.data || {}; picks.open = d.open; return [...(d.examples || []).map((m) => ({ ...m, example: true })), ...(d.models || []).filter((m) => m.here)]; });
  }
  const sizeOf = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.max(1, Math.round(b / 1e6)) + ' MB');
  function openModel(m) {
    S.menuOpen = false; S.vtab = 'quick'; toast(T('Loading') + ' · ' + m.name, 6000); if (inside.on) popOut(); S.lastPrompt = '';
    ask(m.ready ? 'models.start' : m.example ? 'model.example' : 'model.reopen', m.ready ? { repo: m.repo } : m.example ? { name: m.id } : { index: m.index }, (r, err) => { if (err) { toast(err, 6000); return; } picks.list.models = null; exhibits.delete('Live'); S.play = true; setTimeout(() => arrive('Live', 0), 500); });
  }
  function onComputer(name, args, view) { S.menuOpen = false; S.vtab = 'quick'; S.play = true; toast(T('Running on the computer…'), 2500); ask(name, args, (r, err) => { if (err) { toast(err, 5000); return; } if (view && S.state.view !== view) openRoom(view); }); }
  // The shelf of models: one card for each, with a small moving picture of what that kind of model
  // does, so it can be told from the others without reading.
  const cardsOn = () => /^(quick|rooms|tools)$/.test(S.vtab || 'quick');
  const shelfOn = () => S.vtab === 'pick' && (worldOf(S.state.view) || 'Live') === 'Live';
  const MOTIONS = { language: '#7db4ff', digits: '#ff7a59', autoencoder: '#c77dff', dense: '#38d6e8', text: '#ff8fb1', wave: '#5fd6a8', transformer: '#ffb454', graph: '#6ee7b7', molecule: '#fda4af', diffusion: '#e879f9', audio: '#34d399', embed: '#93c5fd', tree: '#a3e635', image: '#ff7a59', experts: '#ffb454', code: '#7dd3fc', chat: '#8fd0ff', look: '#c4a2ff', map: '#c4a2ff', keys: '#9fb4ff', tools: '#fbbf24', enter: '#7de3ff', leave: '#7de3ff', fly: '#7de3ff', centre: '#7de3ff', journey: '#ffd479', alone: '#ff8fb1', maths: '#ffd479', lesson: '#5fd6a8', ask: '#c4a2ff', run: '#7de3a0', pause: '#7de3a0', slow: '#7de3a0', pace: '#7de3a0', fast: '#7de3a0', prev: '#9fb4ff', next: '#9fb4ff', size: '#fbbf24', cut: '#ff7a7a', save: '#5fd6a8', eye: '#93c5fd', lock: '#fbbf24', helix: '#ff8fb1', bars: '#ffb454', cloud: '#5fd6a8', weights: '#e879f9', words: '#7db4ff' };
  function motionOf(m) {
    if (m.example) return MOTIONS[m.id] ? m.id : 'dense';
    const k = ((m.purpose || m.kind) + ' ' + m.name).toLowerCase(), has = (r) => r.test(k);
    if (has(/\bmoe\b|mixtral|experts/)) return 'experts';
    if (has(/write code|coder|starcoder|codellama/)) return 'code';
    if (has(/aloud|music|sound|\bclap\b/)) return 'audio';
    if (has(/match pictures|about a picture|vision-language|\bvl\b|vlm|llava|clip/)) return 'look';
    if (has(/make a picture/)) return 'diffusion';
    if (has(/the future|chronos|mamba|rwkv/)) return 'wave';
    if (has(/a table/)) return 'tree';
    if (has(/dna|nucleotide|rna\b/)) return 'helix';
    if (has(/play a game/)) return 'run';
    if (has(/understand a text|sentiment|emotion/)) return 'text';
    if (has(/translate|shorten/)) return 'words';
    if (has(/^chat|instruct|\bchat\b/)) return 'chat';
    return has(/diffus|flux|sdxl|stable/) ? 'diffusion' : has(/speech|audio|whisper|tts|voice/) ? 'audio' : has(/embed|bert|encoder|rerank/) ? 'embed' : has(/tree|forest|boost|xgb|lightgbm|linear|tabular/) ? 'tree' : has(/graph|gnn|gcn/) ? 'graph' : has(/protein|esm|molec|cell/) ? 'molecule' : has(/recurrent|lstm|gru|rnn/) ? 'wave' : has(/vision|image|picture|cnn|conv|yolo|vit|resnet/) ? 'image' : has(/language|text|gguf|llama|qwen|gemma|mistral|gpt|phi|causal|chat/) ? 'language' : 'dense';
  }
  // Drawn in a box 300 wide and 104 high; `t` in seconds. Each tells its story in about four seconds.
  function motion(c, id, x, y, w, h, t) {
    const col = MOTIONS[id], rgb = (q, a = 1) => 'rgba(' + q.map((v) => Math.round(v * 255)).join(',') + ',' + a + ')', heat = (v, a) => rgb(spectrum(v), a), cl = (v) => Math.max(0, Math.min(1, v)), ease = (v) => { v = cl(v); return v * v * (3 - 2 * v); }, ink = S.lightTheme ? '#334155' : '#dbe7f6', faint = S.lightTheme ? 'rgba(51,65,85,0.28)' : 'rgba(170,200,240,0.26)';
    const ball = (a, b, r, f, glow) => { if (glow) { const g = c.createRadialGradient(a, b, 0, a, b, r * 2.6); g.addColorStop(0, f); g.addColorStop(1, 'rgba(0,0,0,0)'); c.globalAlpha = 0.5 * glow; c.fillStyle = g; c.beginPath(); c.arc(a, b, r * 2.6, 0, TAU); c.fill(); c.globalAlpha = 1; } c.fillStyle = f; c.beginPath(); c.arc(a, b, r, 0, TAU); c.fill(); };
    const line = (P, f, k) => { c.strokeStyle = f; c.lineWidth = k; c.beginPath(); P.forEach((q, i) => (i ? c.lineTo(...q) : c.moveTo(...q))); c.stroke(); }, box = (a, b, e, f, r, q) => { c.fillStyle = q; c.beginPath(); c.roundRect(a, b, e, f, r); c.fill(); }, words = (q, a, b, size, f, bold = 600) => { c.font = bold + ' ' + size + 'px system-ui, sans-serif'; c.textAlign = 'center'; c.fillStyle = f; c.fillText(q, a, b); };
    const arrow = (a, b, e, f) => { line([[a, b], [e, b]], f, 3); const d = Math.sign(e - a) * 7; line([[e - d, b - 6], [e, b], [e - d, b + 6]], f, 3); }, face = (a, b, r, up, k) => { c.globalAlpha = k; c.strokeStyle = up ? '#5fe3a1' : '#ff7a7a'; c.lineWidth = 3.5; c.beginPath(); c.arc(a, b, r, 0, TAU); c.stroke(); ball(a - r * 0.36, b - r * 0.22, 2.8, c.strokeStyle); ball(a + r * 0.36, b - r * 0.22, 2.8, c.strokeStyle); c.beginPath(); c.arc(a, b + r * 0.08, r * 0.5, 0.15 * Math.PI, 0.85 * Math.PI); c.stroke(); c.globalAlpha = 1; };
    const grid = (P, a, b, u, f) => P.forEach((row, r) => [...row].forEach((v, k) => { const q = f(v === '#', r, k); if (q) box(a + k * u, b + r * u, u - 1.5, u - 1.5, 2, q); }));
    c.save(); c.translate(x, y); c.scale(w / 300, h / 104); c.beginPath(); c.rect(0, 0, 300, 104); c.clip(); c.lineCap = c.lineJoin = 'round'; c.textBaseline = 'middle';
    const SEVEN = ['.......', '.#####.', '.....#.', '....#..', '...#...', '...#...', '.......'], SMILE = ['.####.', '#....#', '##..##', '#....#', '#.##.#', '.####.'];
    if (id === 'language') {
      // Words come one by one; for the next, a few are weighed and the strongest is taken.
      const W = ['The', 'sky', 'is', 'deep', 'blue'], T0 = t % 5, k = Math.min(5, Math.floor(T0 / 0.8)), f = cl((T0 - k * 0.8) / 0.8); let a = 12;
      W.forEach((q, i) => { const e = [46, 44, 34, 54, 52][i]; if (i < k) { box(a, 14, e, 30, 8, i === k - 1 ? col : 'rgba(125,180,255,0.30)'); words(q, a + e / 2, 30, 18, i === k - 1 ? '#081222' : ink); } else if (i === k) { c.strokeStyle = col; c.lineWidth = 2; c.setLineDash([5, 5]); c.beginPath(); c.roundRect(a, 14, e, 30, 8); c.stroke(); c.setLineDash([]); [0.95, 0.5, 0.28].forEach((v, j) => { const m = (j === (i % 3) ? 1 : 0.42 - j * 0.08) * ease(f * 1.6); box(Math.min(a, 220), 54 + j * 15, 74, 10, 5, faint); box(Math.min(a, 220), 54 + j * 15, 74 * m, 10, 5, j === i % 3 ? '#ffd166' : 'rgba(125,180,255,0.7)'); }); } a += e + 8; });
    } else if (id === 'digits' || id === 'image') {
      // A small window slides over the picture; what it finds adds up to an answer.
      const k = (t / 4 % 1) * 1.25, i = Math.min(24, Math.floor(k * 25)), r = Math.floor(i / 5), q = i % 5; grid(SEVEN, 34, 7, 13, (on, a, b) => { const seen = a * 5 + b < i + 6 || i >= 24; return on ? (seen ? heat(0.95 - a * 0.1) : 'rgba(255,255,255,0.75)') : 'rgba(120,160,220,0.13)'; });
      if (k < 1) { c.strokeStyle = '#ffe08a'; c.lineWidth = 3; c.beginPath(); c.roundRect(34 + q * 13 - 1, 7 + r * 13 - 1, 39.5, 39.5, 5); c.stroke(); } arrow(142, 52, 176, faint); const g = ease(k * 1.05); [3, 7, 1].forEach((d, j) => { const v = d === 7 ? 0.15 + 0.85 * g : 0.35 * (1 - g) + 0.08; words(String(d), 198, 22 + j * 30, d === 7 ? 25 : 19, d === 7 ? '#ffd166' : ink, 700); box(214, 16 + j * 30, 70, 12, 6, faint); box(214, 16 + j * 30, 70 * v, 12, 6, d === 7 ? '#ffd166' : col); });
    } else if (id === 'autoencoder') {
      // A picture pressed through a narrow waist and drawn again on the other side.
      const k = t / 4 % 1 * 1.3; grid(SMILE, 12, 16, 12, (on) => (on ? '#ffd166' : 'rgba(120,160,220,0.13)')); grid(SMILE, 216, 16, 12, (on, r, q) => { const v = ease((k - 0.6) * 4 - (r * 6 + q) / 14); return on ? 'rgba(199,125,255,' + (0.10 + 0.9 * v) + ')' : 'rgba(120,160,220,0.13)'; });
      for (const s of [0, 1]) { c.fillStyle = s ? 'rgba(199,125,255,0.22)' : 'rgba(255,209,102,0.20)'; c.beginPath(); const X = (v) => (s ? 300 - v : v); c.moveTo(X(90), 14); c.lineTo(X(140), 38); c.lineTo(X(140), 66); c.lineTo(X(90), 90); c.fill(); } for (let i = 0; i < 9; i++) { const v = k - i * 0.035; if (v < 0 || v > 1) continue; const a = 88 + 124 * v, n = 0.18 + 0.82 * Math.abs(v - 0.5) * 2; ball(a, 52 + ((i * 37 % 9) / 8 - 0.5) * 68 * n, 3.4, v < 0.5 ? '#ffd166' : '#d9a6ff', 1); } [0, 1, 2].forEach((i) => ball(150, 40 + i * 12, 4.6, k > 0.35 && k < 0.95 ? '#ffffff' : '#9a86c9', k > 0.35 && k < 0.95 ? 1 : 0));
    } else if (id === 'dense') {
      // Every point joined to every point of the next column, and a wave going through.
      const N = [4, 6, 6, 3], P = N.map((n, i) => Array.from({ length: n }, (_, k) => [34 + i * 77, 52 + (k - (n - 1) / 2) * (n > 5 ? 17 : 23)])), f = t / 3.2 % 1 * 4.6 - 0.6; for (let i = 0; i < 3; i++) { const g = cl(1 - Math.abs(f - i - 0.5) * 1.5); for (const [a, p] of P[i].entries()) for (const [b, q] of P[i + 1].entries()) { const v = ((a * 7 + b * 5 + i * 3) % 10) / 10; line([p, q], 'rgba(56,214,232,' + (0.10 + g * v * 0.75).toFixed(2) + ')', 1 + g * v * 2); } }
      P.forEach((L, i) => L.forEach((p, k) => { const g = cl(1.3 - Math.abs(f - i) * 1.5), v = i === 3 ? (k === 1 ? 1 : 0.2) : ((k * 5 + i * 3) % 7) / 6; ball(p[0], p[1], 6.5, g > 0.05 ? heat(0.15 + 0.8 * v) : '#5b7ba6', g * v); }));
    } else if (id === 'text') {
      // Read both ways at once, then judged as a whole.
      const k = t / 4 % 1 * 1.35, W = ['not', 'bad', 'at', 'all']; W.forEach((q, i) => { const a = 14 + i * 50, on = Math.max(cl(1 - Math.abs(k * 4.4 - i - 0.4)), cl(1 - Math.abs(k * 4.4 - (3 - i) - 0.4))); box(a, 37, 44, 30, 8, 'rgba(255,143,177,' + (0.22 + 0.6 * on) + ')'); words(q, a + 22, 53, 18, on > 0.6 ? '#1b0a12' : ink); });
      const e = 14 + 194 * cl(k * 1.05); line([[14, 22], [208, 22]], faint, 3); line([[14, 84], [208, 84]], faint, 3); if (e > 24) arrow(14, 22, e, '#38d6e8'); if (e > 24) arrow(208, 84, 222 - e, '#ff8fb1'); face(258, 53, 26, true, 0.15 + 0.85 * ease((k - 0.95) * 5));
    } else if (id === 'wave') {
      // A signal followed step by step, until its shape can be named.
      const k = t / 4 % 1 * 1.3, Y = (a) => 52 - 32 * Math.sin((a - 12) / 196 * TAU * 2), P = []; for (let a = 12; a <= 208; a += 4) P.push([a, Y(a)]); line(P, faint, 3); const e = 12 + 196 * cl(k), Q = P.filter((q) => q[0] <= e); if (Q.length > 1) line(Q, col, 5); if (k < 1) { ball(e, Y(e), 7, '#ffffff', 1); c.strokeStyle = '#ffd166'; c.lineWidth = 3; c.beginPath(); c.arc(e, Y(e), 14, t * 6, t * 6 + 4.6); c.stroke(); }
      [(v) => Math.sin(v * TAU), (v) => (v < 0.5 ? 1 : -1), (v) => 1 - 4 * Math.abs(v - 0.5)].forEach((f, i) => { const on = i === 0 && k > 1, b = 20 + i * 32; if (on) box(228, b - 14, 62, 28, 8, 'rgba(95,214,168,0.35)'); line(Array.from({ length: 25 }, (_, j) => [236 + j * 1.92, b - 8 * f(j / 24)]), on ? '#ffffff' : 'rgba(150,185,230,0.55)', 3); });
    } else if (id === 'transformer') {
      // Each word looks at all the others and takes most from the ones that matter to it.
      const n = 6, f = Math.floor(t / 1.1) % n, k = ease(t / 1.1 % 1 * 2.2), X = (i) => 28 + i * 49; for (let i = 0; i < n; i++) { if (i === f) continue; const v = [0.9, 0.25, 0.6, 0.35, 0.75, 0.2][(i * 2 + f * 3) % 6], a = X(f), b = X(i), h = 10 + Math.abs(a - b) * 0.13; c.strokeStyle = heat(0.35 + 0.6 * v, 0.25 + 0.75 * v * k); c.lineWidth = 1.5 + 6 * v * k; c.beginPath(); c.moveTo(a, 74); c.quadraticCurveTo((a + b) / 2, 74 - h * 1.7, b, 74); c.stroke(); const u = t / 1.1 % 1, z = 1 - u; ball(b * z * z + 2 * u * z * (a + b) / 2 + a * u * u, 74 * z * z + 2 * u * z * (74 - h * 1.7) + 74 * u * u, 1.5 + 3 * v, '#fff4d6', v); } for (let i = 0; i < n; i++) box(X(i) - 17, 72, 34, 22, 7, i === f ? '#ffd166' : 'rgba(255,180,84,0.42)');
    } else if (id === 'graph') {
      // Friends of friends: the colour of each group spreads along who knows whom.
      const P = [[52, 52], [22, 26], [30, 84], [78, 18], [92, 74], [64, 92], [112, 44], [248, 52], [278, 24], [272, 86], [222, 16], [208, 76], [240, 94], [188, 42]], E = [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [0, 6], [1, 3], [2, 5], [4, 5], [4, 6], [3, 6], [7, 8], [7, 9], [7, 10], [7, 11], [7, 12], [7, 13], [8, 10], [9, 12], [11, 12], [11, 13], [10, 13], [6, 13], [4, 11]], k = (t / 4 % 1) * 1.4, d = (i) => Math.hypot(P[i][0] - P[i < 7 ? 0 : 7][0], P[i][1] - P[i < 7 ? 0 : 7][1]) / 78;
      for (const [a, b] of E) { const on = (a < 7) === (b < 7) && k > Math.max(d(a), d(b)); line([P[a], P[b]], on ? (a < 7 ? 'rgba(255,143,90,0.8)' : 'rgba(80,190,255,0.8)') : faint, on ? 3 : 2); } P.forEach((p, i) => { const on = k > d(i); ball(p[0], p[1], i % 7 ? 7 : 10.5, on ? (i < 7 ? '#ff8f5a' : '#50beff') : '#7488a5', on ? cl(1.5 - (k - d(i)) * 2) : 0); });
    } else if (id === 'molecule') {
      // Atoms tell their neighbours what they are; then the whole is judged.
      const R = Array.from({ length: 6 }, (_, i) => [84 + 32 * Math.cos(i * TAU / 6), 52 + 32 * Math.sin(i * TAU / 6)]), A = [...R, [150, 52], [174, 26], [174, 78], [32, 52]], E = [[0, 1, 2], [1, 2, 1], [2, 3, 2], [3, 4, 1], [4, 5, 2], [5, 0, 1], [0, 6, 1], [6, 7, 2], [6, 8, 1], [3, 9, 1]], C = ['#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#9fb4cc', '#4f8dff', '#ff5a5a', '#ff5a5a', '#ffd166'], k = t / 4 % 1 * 1.3;
      E.forEach(([a, b, n], i) => { const p = A[a], q = A[b], l = Math.hypot(q[0] - p[0], q[1] - p[1]), s = [(p[1] - q[1]) / l * 3.2, (q[0] - p[0]) / l * 3.2]; for (const z of n === 2 ? [-1, 1] : [0]) line([[p[0] + s[0] * z, p[1] + s[1] * z], [q[0] + s[0] * z, q[1] + s[1] * z]], S.lightTheme ? '#94a3b8' : '#8ba3c4', 3); const u = (t * 1.3 + i * 0.37) % 1; if (k < 1) ball(p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, 3, '#ffffff', 1); }); A.forEach((p, i) => ball(p[0], p[1], i < 6 ? 8 : 10, C[i], k < 1 ? 0.5 + 0.5 * Math.sin(t * 5 - i) : 0.3)); const g = ease((k - 0.95) * 5); c.globalAlpha = 0.18 + 0.82 * g; c.strokeStyle = '#ff7a7a'; c.lineWidth = 5; c.beginPath(); c.moveTo(250, 24); c.lineTo(280, 78); c.lineTo(220, 78); c.closePath(); c.stroke(); words('!', 250, 60, 30, '#ff7a7a', 800); c.globalAlpha = 1;
    } else if (id === 'diffusion') {
      // Out of noise, a picture.
      const k = ease(t / 4 % 1 * 1.4); for (let r = 0; r < 8; r++) for (let q = 0; q < 22; q++) { const n = Math.abs(Math.sin(r * 12.9 + q * 78.2 + Math.floor(t * 9)) * 43758.5) % 1, hill = r > 5.4 - 2.6 * Math.exp(-((q - 7) ** 2) / 16) - 1.8 * Math.exp(-((q - 16) ** 2) / 9), sun = Math.hypot(q - 17.5, (r - 1.6) * 1.1) < 1.7, v = sun ? [1, 0.82, 0.3] : hill ? [0.16, 0.62 - r * 0.03, 0.5] : [0.45 - r * 0.02, 0.22 + r * 0.05, 0.75]; box(18 + q * 12, 4 + r * 12, 11, 11, 2, rgb(v.map((z) => z * k + n * (1 - k)))); }
    } else if (id === 'audio') {
      for (let i = 0; i < 17; i++) { const v = 0.15 + 0.85 * Math.abs(Math.sin(t * 3.1 + i * 0.7) * Math.sin(t * 1.3 + i * 0.31)); box(12 + i * 9, 52 - 38 * v, 6, 76 * v, 3, heat(0.15 + 0.8 * v)); } arrow(172, 52, 198, faint); [70, 46, 62].forEach((e, i) => { const v = cl(t / 3.4 % 1 * 4.2 - i); box(212, 24 + i * 22, e, 12, 6, faint); if (v > 0.02) box(212, 24 + i * 22, e * v, 12, 6, col); });
    } else if (id === 'embed') {
      const k = ease(t / 4 % 1 * 1.7); for (let i = 0; i < 27; i++) { const g = i % 3, a = i * 2.4, r = 6 + (i * 7 % 11) * 1.6, p = [24 + (i * 73 % 252), 12 + (i * 41 % 80)], q = [[60, 34], [150, 74], [240, 34]][g], z = [q[0] + r * Math.cos(a) * 1.4, q[1] + r * Math.sin(a)]; ball(p[0] + (z[0] - p[0]) * k, p[1] + (z[1] - p[1]) * k, 5, ['#ff8f5a', '#5fe3a1', '#6aa8ff'][g], k * 0.6); }
    } else if (id === 'tree') {
      const turn = Math.floor(t / 2.4), k = t / 2.4 % 1 * 3.6, X = (d, i) => 150 + (i - (2 ** d - 1) / 2) * (250 / 2 ** d), Y = (d) => 14 + d * 26, way = [0, (turn * 5 + 1) % 2, 0, 0]; way[2] = way[1] * 2 + (turn * 3 % 2); way[3] = way[2] * 2 + (turn >> 1) % 2; for (let d = 0; d < 3; d++) for (let i = 0; i < 2 ** d; i++) for (const s of [0, 1]) { const on = way[d] === i && way[d + 1] === i * 2 + s && k > d + 0.5; line([[X(d, i), Y(d)], [X(d + 1, i * 2 + s), Y(d + 1)]], on ? '#ffd166' : faint, on ? 4 : 2); } for (let d = 0; d < 4; d++) for (let i = 0; i < 2 ** d; i++) { const on = way[d] === i && k > d; ball(X(d, i), Y(d), d === 3 ? 7 : 8, on ? '#ffd166' : d === 3 ? (i % 3 ? '#a3e635' : '#38d6e8') : '#6b83a6', on ? 1 : 0); }
    } else if (id === 'experts') {
      // A word comes; two of the eight specialists are asked, the others rest.
      const n = Math.floor(t / 1.6), k = ease(t / 1.6 % 1 * 1.8), on = [n * 3 % 8, (n * 5 + 2) % 8]; box(8, 38, 52, 28, 8, 'rgba(125,180,255,0.45)'); words(['sky', 'if', '7×8', 'oui'][n % 4], 34, 53, 18, ink);
      for (let i = 0; i < 8; i++) { const X = 128 + (i % 4) * 44, Y = i < 4 ? 30 : 76, q = on.includes(i); line([[60, 52], [X - 16, Y]], q ? 'rgba(255,180,84,' + (0.2 + 0.8 * k) + ')' : 'rgba(140,170,215,0.13)', q ? 4 : 1.5); box(X - 15, Y - 15, 30, 30, 9, q && k > 0.5 ? col : 'rgba(120,160,220,0.22)'); }
    } else if (id === 'code') {
      const L = [['def ', 'sum', '(a, b):'], ['    ', 'return ', 'a + b'], ['print', '(sum(2, 3))', '']], C = ['#c4a2ff', '#7dd3fc', '#e8f1ff'], n = Math.floor(t * 9) % 46; let left = n; c.textAlign = 'left'; c.font = '600 19px ui-monospace, monospace'; L.forEach((r, i) => { let a = 22; r.forEach((w, j) => { const q = w.slice(0, Math.max(0, left)); left -= w.length; c.fillStyle = C[j]; c.fillText(q, a, 24 + i * 28); a += c.measureText(w).width; }); }); if (n > 36) { c.fillStyle = '#7de3a0'; c.fillText('→ 5', 236, 80); }
    } else if (id === 'chat') {
      const k = t / 3.6 % 1 * 1.3; box(12, 10, 150, 32, 14, 'rgba(125,180,255,0.35)'); box(28, 22, 104, 7, 3, ink); if (k > 0.3) { box(118, 56, 170, 36, 14, 'rgba(143,208,255,0.20)'); const e = Math.floor(cl((k - 0.35) * 1.6) * 6); for (let i = 0; i < e; i++) box(134 + i % 3 * 46, 65 + Math.floor(i / 3) * 12, 38, 7, 3, col); }
    } else if (id === 'look' || id === 'eye') {
      const k = t / 3.4 % 1, a = 60 + 180 * (0.5 - 0.5 * Math.cos(k * TAU)); ['#5fd6a8', '#ffb454', '#ff8fb1', '#7db4ff', '#c4a2ff'].forEach((f, i) => { const X = 36 + i * 57, g = cl(1 - Math.abs(a - X) / 34); ball(X, 52, 9 + 9 * g, f, g); }); c.strokeStyle = '#ffffff'; c.lineWidth = 4; c.beginPath(); c.arc(a, 52, 28, 0, TAU); c.stroke(); line([[a + 20, 72], [a + 36, 90]], '#ffffff', 6);
    } else if (id === 'map') {
      const P = [[40, 74], [94, 30], [150, 66], [208, 26], [262, 70]], k = t / 4 % 1 * 4.6; line(P, faint, 3); P.forEach((p, i) => { const g = cl(k - i + 0.6); ball(p[0], p[1], 9 + 3 * cl(1 - Math.abs(k - i)), g > 0.5 ? ['#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c4a2ff'][i] : '#5b7ba6', cl(1 - Math.abs(k - i))); }); const i = Math.min(3, Math.floor(k)), f = ease(k - i), a = P[i], b = P[i + 1]; ball(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f - 4, 5, '#ffffff', 1);
    } else if (id === 'keys' || id === 'words') {
      const W = 'hello world', n = Math.floor(t * 4) % 16; for (let r = 0; r < 2; r++) for (let i = 0; i < 10; i++) { const on = n < W.length && (W.charCodeAt(n) * 7) % 20 === r * 10 + i; box(24 + i * 26 + r * 6, 50 + r * 25, 21, 20, 4, on ? col : 'rgba(140,170,215,0.25)'); } c.textAlign = 'left'; words(W.slice(0, Math.min(n, W.length)) + '▏', 150, 26, 24, ink);
    } else if (id === 'tools') {
      for (let i = 0; i < 4; i++) { const v = 0.5 + 0.42 * Math.sin(t * (0.9 + i * 0.23) + i * 1.7), Y = 16 + i * 24; line([[34, Y], [266, Y]], faint, 5); line([[34, Y], [34 + 232 * v, Y]], col, 5); ball(34 + 232 * v, Y, 8, '#ffffff', 0); }
    } else if (id === 'enter' || id === 'leave' || id === 'fly' || id === 'centre') {
      const k = t / 2.6 % 1, D = id === 'leave' ? 1 - k : k; if (id === 'centre') { const f = ease(k * 1.6), a = 250 - 100 * f, b = 24 + 28 * f; line([[150, 14], [150, 90]], faint, 2); line([[104, 52], [196, 52]], faint, 2); box(a - 18, b - 18, 36, 36, 8, col); } else if (id === 'fly') { const P = []; for (let i = 0; i <= 40; i++) P.push([14 + i * 6.8, 52 - 30 * Math.sin(i / 40 * TAU * 1.3)]); line(P, faint, 3); for (let i = 0; i < 6; i++) ball(40 + i * 46, i % 2 ? 24 : 82, 6, 'rgba(125,180,255,0.55)', 0); const q = P[Math.floor(k * 39)], z = P[Math.floor(k * 39) + 1], h = Math.atan2(z[1] - q[1], z[0] - q[0]); c.save(); c.translate(q[0], q[1]); c.rotate(h); c.fillStyle = '#ffffff'; c.beginPath(); c.moveTo(16, 0); c.lineTo(-11, 9); c.lineTo(-6, 0); c.lineTo(-11, -9); c.fill(); c.restore(); } else for (let i = 0; i < 5; i++) { const z = (i + D) / 5, r = 6 + 62 * z * z * 1.5; c.globalAlpha = cl(1.3 - z); c.strokeStyle = col; c.lineWidth = 1.5 + 3 * z; c.beginPath(); c.roundRect(150 - r * 1.7, 52 - r, r * 3.4, r * 2, 8); c.stroke(); c.globalAlpha = 1; }
    } else if (id === 'journey') {
      const k = t / 1.3, f = Math.floor(k) % 5, g = ease(k % 1 * 2); for (let i = 0; i < 5; i++) { const on = i === f, h = on ? 24 + 12 * g : 20; box(30 + i * 52 - (h - 20) / 2 + 6, 46 - h, h, h * 2 - 4, 6, on ? col : 'rgba(140,170,215,0.28)'); if (i < 4) line([[60 + i * 52, 46], [82 + i * 52, 46]], faint, 2); } box(70, 88, 160, 7, 3, 'rgba(255,212,121,0.35)'); box(70, 88, 160 * (f + g) / 5, 7, 3, col);
    } else if (id === 'alone') {
      const f = Math.floor(t / 1.5) % 3, g = ease(t / 1.5 % 1 * 2.5); for (let i = 0; i < 21; i++) { const q = i % 3, X = 30 + (i % 7) * 40, Y = 20 + Math.floor(i / 7) * 32; c.globalAlpha = q === f ? 1 : 1 - 0.86 * g; ball(X, Y, 11, ['#ff8fb1', '#7db4ff', '#5fd6a8'][q], q === f ? g * 0.8 : 0); c.globalAlpha = 1; }
    } else if (id === 'maths') {
      const k = t / 4.4 % 1 * 4.4, L = ['2', '×', '0.7', '+', '1', '=', '2.4']; L.forEach((q, i) => { const g = cl(k * 1.9 - i * 0.9); if (g > 0) { c.globalAlpha = g; words(q, 34 + i * 39, 52 - 10 * (1 - ease(g)), i === 6 ? 36 : 30, i === 6 ? col : i % 2 ? '#a9bdd6' : ink); c.globalAlpha = 1; } });
    } else if (id === 'lesson') {
      const k = t / 4 % 1; box(52, 12, 196, 80, 10, 'rgba(95,214,168,0.16)'); const P = []; for (let i = 0; i <= 30 * Math.min(1, k * 1.4); i++) P.push([70 + i * 5.3, 74 - 48 * (1 - Math.exp(-i / 9))]); if (P.length > 1) line(P, col, 4); c.fillStyle = '#ffffff'; c.beginPath(); c.moveTo(22, 40); c.lineTo(40, 52); c.lineTo(22, 64); c.fill();
    } else if (id === 'ask') {
      const k = t / 3.4 % 1 * 1.3; ball(48, 52, 22, 'rgba(196,162,255,0.35)', 0.8); words('?', 48, 53, 32, '#ffffff'); if (k > 0.25) for (let i = 0; i < 3; i++) { const e = cl((k - 0.25) * 4 - i); if (e > 0) box(100, 24 + i * 23, (i === 2 ? 110 : 176) * e, 11, 5, i ? 'rgba(196,162,255,0.6)' : col); }
    } else if (id === 'pause') {
      const k = t / 3 % 1, hold = k > 0.45, a = 40 + 220 * Math.min(k, 0.45) / 0.45 * 0.55; line([[30, 52], [270, 52]], faint, 4); ball(a, 52, 10, '#ffffff', hold ? 0 : 1); if (hold) { box(214, 30, 14, 44, 4, col); box(238, 30, 14, 44, 4, col); }
    } else if (id === 'slow' || id === 'pace' || id === 'fast') {
      const v = { slow: 0.22, pace: 0.6, fast: 1.7 }[id], n = { slow: 1, pace: 2, fast: 3 }[id]; line([[30, 76], [270, 76]], faint, 4); ball(30 + 240 * (t * v % 1), 76, 10, '#ffffff', 1); for (let i = 0; i < 3; i++) { const a = 118 + i * 26; c.fillStyle = i < n ? col : 'rgba(140,170,215,0.25)'; c.beginPath(); c.moveTo(a, 18); c.lineTo(a + 20, 32); c.lineTo(a, 46); c.fill(); }
    } else if (id === 'prev' || id === 'next') {
      const s = id === 'next' ? -1 : 1, g = ease(t / 1.8 % 1 * 1.8), n = Math.floor(t / 1.8), C = ['#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c4a2ff']; for (let i = -2; i <= 2; i++) { const X = 150 + (i + s * g - s) * 84, k = cl(1 - Math.abs(X - 150) / 170); c.globalAlpha = 0.25 + 0.75 * k; box(X - 20 - 14 * k, 52 - 22 - 14 * k, 40 + 28 * k, 44 + 28 * k, 9, C[(((i - s * n) % 5) + 5) % 5]); c.globalAlpha = 1; }
    } else if (id === 'run') {
      const k = t / 2.6 % 1 * 1.25; line([[30, 52], [270, 52]], faint, 4); [30, 90, 150, 210, 270].forEach((X, i) => ball(X, 52, 11, k * 4 >= i ? col : '#5b7ba6', cl(1 - Math.abs(k * 4 - i)))); ball(30 + 240 * cl(k), 52, 6, '#ffffff', 1);
    } else if (id === 'size') {
      const v = 0.5 - 0.5 * Math.cos(t * 1.7), r = 14 + 26 * v; box(150 - r, 52 - r, 2 * r, 2 * r, 8, col); for (const z of [-1, 1]) arrow(150 + z * (r + 8), 52, 150 + z * (r + 34), faint);
    } else if (id === 'cut') {
      const g = ease((t / 2.8 % 1 - 0.3) * 4), P = [60, 105, 150, 195, 240]; P.forEach((X, i) => { const m = i === 2; c.globalAlpha = m ? 1 - 0.75 * g : 1; box(X - 15, 37 - (m ? 26 * g : 0), 30, 30, 7, m ? col : 'rgba(125,180,255,0.6)'); c.globalAlpha = 1; });
    } else if (id === 'save') {
      const g = ease(t / 2.4 % 1 * 1.8); c.strokeStyle = faint; c.lineWidth = 4; c.beginPath(); c.moveTo(104, 62); c.lineTo(104, 90); c.lineTo(196, 90); c.lineTo(196, 62); c.stroke(); box(133, 8 + 44 * g, 34, 28, 6, col);
    } else if (id === 'lock') {
      const g = ease((t / 2.6 % 1) * 3); c.strokeStyle = '#ffffff'; c.lineWidth = 6; c.beginPath(); c.arc(150, 42 - 8 * (1 - g), 15, Math.PI, 0); c.stroke(); box(127, 44, 46, 38, 8, col); ball(150, 62, 5, '#081222', 0);
    } else if (id === 'helix') {
      for (let i = 0; i < 22; i++) { const X = 20 + i * 12.4, a = i * 0.5 + t * 1.6, y1 = 52 + 30 * Math.sin(a), y2 = 52 - 30 * Math.sin(a); line([[X, y1], [X, y2]], ['rgba(255,143,177,0.5)', 'rgba(125,180,255,0.5)', 'rgba(95,214,168,0.5)', 'rgba(255,212,121,0.5)'][i % 4], 3); ball(X, y1, 5, '#ff8fb1', 0); ball(X, y2, 5, '#7db4ff', 0); }
    } else if (id === 'bars') {
      const V = [5, 2, 7, 1, 6, 3, 4], n = Math.floor(t * 2.4) % 26; const A = [...V]; let s = 0; out: for (let i = 0; i < 6; i++) for (let j = 0; j < 6 - i; j++) { if (s++ >= n) break out; if (A[j] > A[j + 1]) [A[j], A[j + 1]] = [A[j + 1], A[j]]; } A.forEach((v, i) => box(38 + i * 33, 96 - v * 12, 26, v * 12, 5, heat(0.15 + v / 8.5)));
    } else if (id === 'cloud') {
      const k = ease(t / 4 % 1 * 1.8); for (let i = 0; i < 24; i++) { const g = i % 3, p = [20 + (i * 73 % 260), 12 + (i * 41 % 80)], q = [[62, 34], [152, 72], [242, 34]][g], X = p[0] + (q[0] - 26 + (i % 4) * 17 - p[0]) * k, Y = p[1] + (q[1] - 14 + Math.floor(i / 12) * 18 - p[1]) * k; box(X, Y, 13, 14, 3, ['#ff8fb1', '#ffb454', '#5fd6a8'][g]); }
    } else if (id === 'weights') {
      for (let r = 0; r < 5; r++) for (let q = 0; q < 14; q++) { const v = 0.5 + 0.5 * Math.sin(r * 2.1 + q * 1.3 + 1.4 * Math.sin(t * 0.8 + r + q * 0.4)); box(24 + q * 18.4, 8 + r * 18.4, 16, 16, 3, heat(v, 0.35 + 0.65 * v)); }
    }
    c.restore();
  }
