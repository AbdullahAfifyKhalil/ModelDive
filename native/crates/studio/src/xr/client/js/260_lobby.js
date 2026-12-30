  // The entrance: four doors, each to a world of its own. Inside a world there is only that world;
  // Home brings you back to the doors.
  const PLACES = [['Algorithms', 'Algorithms', -42, '#ffb454'], ['Live', 'AI models', -14, '#7db4ff'], ['Datasets 3-D', 'Datasets', 14, '#5fd6a8'], ['Bioinformatics', 'Bioinformatics', 42, '#ff8fb1']], AWAY = 4.5;
  const exhibits = new Map(), asked3d = new Set(), lobby = { on: false };
  // Networks that are not language models have their live view under another name.
  const modelView = () => { const v = S.state.views || []; return v.includes('Live network') && !v.includes('Live') ? 'Live network' : 'Live'; };
  const worldOf = (v) => (v === 'Live network' ? 'Live' : PLACES.some((x) => x[0] === v) ? v : null), viewOf = (w) => (w === 'Live' ? modelView() : w), isHere = (w) => (worldOf(S.state.view) || S.state.view) === w;
  const inLobby = () => !!S.session && lobby.on;
  const placeDir = (v) => { const q = PLACES.find((x) => x[0] === worldOf(v)); if (!q) return null; const a = q[2] * Math.PI / 180; return [Math.sin(a), 0, -Math.cos(a)]; };
  // The 3-D world is a way to walk: in VR one stands at its entrance, also when it was open already.
  function walkIn() { if (S.session && S.mode === 'immersive-vr' && S.style === 'world' && !inside.on && !hall.on) { room.kind = roomKind(); if (room.kind) roomWalk(null); } }
  function goPlace(v) {
    const trip = S.trip = (S.trip || 0) + 1;
    if (inside.on) popOut();
    lobby.on = false; S.menuOpen = false; S.play = true; dock.c = null; dock.key = ''; blinkNow();
    if (isHere(v)) recenterXR(); else { openRoom(viewOf(v), true); if (S.lastHeadPose) rigTo(0, 0, [0, 0, -1]); }
    setTimeout(() => arrive(v, 0, trip), 900);
  }
  function goHome() {
    if (!S.session) return; S.trip = (S.trip || 0) + 1; keepSpot(); if (inside.on) popOut('lost');
    showDoor(); lobby.on = true; S.play = false; S.menuOpen = false; S.vtab = 'quick'; air.v = [0, 0, 0]; dock.c = null; dock.key = ''; blinkNow(); if (S.lastHeadPose) rigTo(0, 0, [0, 0, -1]);
  }
  function openPicks() { picks.at = ''; picks.page = 0; picks.list.models = null; S.vtab = 'pick'; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // What the door of the world you are in shows: what is open in it now.
  function showDoor() { const w = worldOf(S.state.view); if (w && S.nodes.size) try { putExhibit(w, exhibitOf([...S.nodes.values()], w)); } catch (e) { console.error('exhibit:', e); } }
  // Nothing there yet: start it (a run, a sample), so a place is never empty.
  // Only for the last place you chose: a slow one never pulls you back out of the next.
  function arrive(v, n, trip = S.trip) {
    if (trip !== S.trip || !S.session || lobby.on || n > 12) return; if (!isHere(v)) { if (n % 2 === 0) openRoom(viewOf(v), true); setTimeout(() => arrive(v, n + 1, trip), 400); return; }
    if (v === 'Live') liveFirst(); else if (v === 'Algorithms' && viewAction('run') && !S.timeline) viewCall('run', { play: false });
    else if (v === 'Bioinformatics' && viewAction('run') && !S.bioRan) { S.bioRan = true; ask(viewAction('run').name, {}, () => {}); }
    else if (v === 'Datasets 3-D' && viewAction('sample') && ![...S.nodes.values()].some((x) => x.k === 'point')) viewCall('sample', {});
  }
  // (Never in the way of the scene that is arriving.)
  function keepExhibit(next) { if (S.source && next !== undefined && next !== S.source) showDoor(); }
  function askExhibits() { for (const [v] of PLACES) if (!exhibits.has(v) && !asked3d.has(v)) { if (isHere(v)) { showDoor(); if (exhibits.has(v)) return; continue; } asked3d.add(v); ask('views.scene', { view: viewOf(v) }, (r) => { if (!exhibits.has(v)) exhibits.set(v, (r && r.scene && exhibitOf(r.scene.nodes || [], v)) || (v === 'Live' ? brain || (brain = mind()) : [figure(v, [])])); }); return; } }
  // A small still copy: its parts as plain bodies, at most seven hundred of them.
  function surfaceVao(d) { const vao = gl.createVertexArray(), b = gl.createBuffer(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); for (const [l, z, o] of [[0, 3, 0], [1, 3, 12], [2, 4, 24]]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, z, gl.FLOAT, false, 40, o); } gl.bindVertexArray(null); return { vao, ib: b, n: d.length / 10, sheet: true }; }
  // An exhibit that makes way for another gives its memory back; the brain is built once.
  let brain = null;
  function putExhibit(w, x) { const old = exhibits.get(w); if (old === x) return; if (old && old !== brain) for (const m of old) { gl.deleteVertexArray(m.vao); for (const b of [m.ib, m.vb]) if (b) gl.deleteBuffer(b); } exhibits.set(w, x); }
  let helix = null;   // always the same shape: worked out once
  function figure(v, pts) {
    if (v === 'Bioinformatics' && helix) { const x = surfaceVao(helix); x.fit = M.ident(); return x; }
    const B = solid(), ring = (r, y, w, c, g, tilt = 0, n = 64) => { const P = []; for (let i = 0; i <= n; i++) { const a = i / n * TAU, p = [r * Math.cos(a), 0, r * Math.sin(a)]; P.push([p[0], y + p[2] * Math.sin(tilt), p[2] * Math.cos(tilt)]); } for (let i = 0; i < n; i++) B.rod(P[i], P[i + 1], w, c, g, 6); };
    const drum = (r, y0, y1, c, g) => { const R = (y, q, up) => { const o = { p: [], n: [], c, g }; for (let i = 0; i < 40; i++) { const a = -i / 40 * TAU; o.p.push([q * Math.cos(a), y, q * Math.sin(a)]); o.n.push(up ? [0, up, 0] : [Math.cos(a), 0, Math.sin(a)]); } return o; }; B.sweep([R(y0, r), R(y1, r)]); B.sweep([R(y1, r, 1), R(y1, 0.001, 1)]); };
    const tint = hex((PLACES.find((x) => x[0] === v) || [])[3]);
    if (v[0] === '/') {
      // The stand: from the floor up to the thing it carries, all on one axis.
      const c = hex(v.slice(1)), dark = [0.11, 0.16, 0.28], lathe = (P) => { const R = P.map(([r, y], k) => { const a = P[Math.max(0, k - 1)], b = P[Math.min(P.length - 1, k + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, o = { p: [], n: [], c: dark, g: -1 }; for (let i = 0; i < 48; i++) { const t = -i / 48 * TAU; o.p.push([r * Math.cos(t), y, r * Math.sin(t)]); o.n.push([Math.cos(t) * (b[1] - a[1]) / l, -(b[0] - a[0]) / l, Math.sin(t) * (b[1] - a[1]) / l]); } return o; }); B.sweep(R); };
      lathe([[0.46, 0], [0.46, 0.035], [0.44, 0.05], [0.24, 0.065], [0.13, 0.11], [0.09, 0.20], [0.09, 0.30], [0.14, 0.38], [0.28, 0.43], [0.40, 0.45], [0.40, 0.475], [0.385, 0.485], [0.001, 0.485]]);
      const q = c.map((x) => x ** 1.9); ring(0.60, 0.012, 0.007, q, 0.7, 0, 96); ring(0.46, 0.04, 0.006, q, 0.7); ring(0.095, 0.25, 0.005, q, 0.7); ring(0.40, 0.465, 0.007, q, 0.8); ring(0.30, 0.487, 0.003, q, 0.4);
    }
    if (v === 'Bioinformatics') {
      // The double helix: two backbones and the base pairs between them.
      const pair = [[[0.95, 0.35, 0.40], [0.30, 0.70, 0.98]], [[0.98, 0.78, 0.28], [0.40, 0.88, 0.55]]], at = (t, s) => { const a = t * TAU * 2.1 + s * 2.4; return [0.21 * Math.cos(a), -0.65 + 1.21 * t, 0.21 * Math.sin(a)]; };
      for (const s of [0, 1]) for (let i = 0; i < 150; i++) B.rod(at(i / 150, s), at((i + 1) / 150, s), 0.024, s ? [0.98, 0.52, 0.68] : [0.62, 0.50, 0.98], 0.22, 9);
      for (let i = 1; i < 23; i++) { const a = at(i / 23, 0), b = at(i / 23, 1), m = a.map((x, k) => (x + b[k]) / 2), [p, q] = pair[(i * 7 + (i >> 1)) % 2], sw = (i * 5) % 3 === 0; B.rod(a, m, 0.013, sw ? q : p, 0.5, 7); B.rod(m, b, 0.013, sw ? p : q, 0.5, 7); }
    } else if (v === 'Datasets 3-D') {
      // A small galaxy of the rows themselves: threads to the nearest, orbits round the groups.
      for (const p of pts) { const near = pts.filter((q) => q !== p).map((q) => [len(sub(q.p, p.p)), q]).sort((a, b) => a[0] - b[0]).slice(0, 2); for (const [, q] of near) B.rod(p.p, q.p, 0.0035, mix3(p.c, q.c, 0.5), 0.7, 5); }
      const cols = [...new Map(pts.map((p) => [p.c.join(), p.c])).values()].slice(0, 5); cols.forEach((c, i) => ring(0.62 - i * 0.035, 0, 0.0045, c, 1.2, -0.5 + i * 0.33)); B.rod([0, -0.66, 0], [0, -0.50, 0], 0.01, tint, 0.8);
    }
    const d = B.done(); if (v === 'Bioinformatics') helix = d; const x = surfaceVao(d); x.fit = M.ident(); return x;
  }
  // The Models door: a mind, one half grown and one half built. The left is folded like a cortex; the
  // right is the same shape made of units and links, with signals running along them.
  function mind() {
    const B = solid(), Y = 0.02, lobe = (d) => { const e = d[1] < 0 ? 0.80 + 0.10 * Math.max(0, -d[2]) : 1, t = 1 + 0.07 * d[2] * d[1]; return [d[0] * 0.285, Y + d[1] * 0.335 * e * t, d[2] * 0.43 * (1 - 0.06 * d[1])]; };
    const fold = (q) => { const x = q[0] * 25, y = q[1] * 25, z = q[2] * 25, a = x + 1.3 * Math.sin(y * 0.55 + 1.7) + 0.8 * Math.sin(z * 0.8), b = y + 1.3 * Math.sin(z * 0.50 + 0.6) + 0.8 * Math.sin(x * 0.7 + 2), c = z + 1.3 * Math.sin(x * 0.6 + 2.9) + 0.8 * Math.sin(y * 0.75 + 1); return Math.min(1, Math.sqrt(Math.abs(Math.sin(a) * Math.cos(b) + Math.sin(b) * Math.cos(c) + Math.sin(c) * Math.cos(a))) * 1.05); };
    const skin = (u, w) => { const a = w * Math.PI, d = [-Math.sin(u * Math.PI) * Math.sin(a), Math.cos(u * Math.PI), Math.sin(u * Math.PI) * Math.cos(a)], q = lobe(d), f = fold(q), k = 0.865 + 0.135 * f; return [[q[0] * k - 0.012, Y + (q[1] - Y) * k, q[2] * k], f, d]; };
    const U = 150, W = 130, e = 0.002, rings = []; for (let i = 0; i <= U; i++) rings.push(Array.from({ length: W + 1 }, (_, k) => { const u = 0.002 + 0.996 * i / U, w = k / W, [p, f, d] = skin(u, w), a = skin(u + e, w)[0], b = skin(u - e, w)[0], c = skin(u, w + e)[0], g = skin(u, w - e)[0]; let n = norm(cross(sub(a, b), sub(c, g))); if (dot(n, d) < 0) n = n.map((x) => -x); const hue = spectrum(0.12 + 0.86 * (0.5 + 0.5 * d[2] * 0.8 + 0.12 * d[1])); return [p, n, mix3(hue.map((x, z) => x * [0.16, 0.10, 0.34][z]), hue, f * f)]; }));
    const T3 = (a, b, c) => { for (const q of [a, b, c]) B.point(q[0], q[1], q[2], 0.10); };
    for (let i = 0; i < U; i++) for (let k = 0; k < W; k++) { const a = rings[i][k], b = rings[i + 1][k], c = rings[i + 1][k + 1], d = rings[i][k + 1]; T3(a, b, c); T3(a, c, d); }
    // The cut between the halves, closed.
    for (let i = 0; i < U; i++) { const f = [1, 0, 0], col = [0.16, 0.05, 0.30], A = rings[i][0][0], C = rings[i + 1][0][0], D = rings[i + 1][W][0], E = rings[i][W][0]; T3([A, f, col], [C, f, col], [D, f, col]); T3([A, f, col], [D, f, col], [E, f, col]); }
    const N = [], R = (i) => { const x = Math.sin(i * 91.7 + 4.3) * 43758.5453; return x - Math.floor(x); }, cool = (z) => mix3([0.10, 0.36, 1.0], [0.18, 0.95, 0.98], z);
    for (let i = 0; i < 150; i++) { const y = 1 - (i + 0.5) / 75, a = i * 2.39996, r = Math.sqrt(1 - y * y), d = [r * Math.cos(a), y, r * Math.sin(a)]; if (d[0] < 0.02) continue; const q = lobe(d); N.push([q[0] + 0.02, q[1], q[2]]); }
    for (let i = 0; i < 26; i++) { const q = lobe([0.12 + R(i) * 0.5, R(i + 40) * 1.1 - 0.55, R(i + 80) * 1.2 - 0.6]); N.push(q); }
    const L = []; N.forEach((p, i) => { N.map((q, k) => [len(sub(p, q)), k]).filter((x) => x[1] !== i).sort((a, b) => a[0] - b[0]).slice(0, 4).forEach(([, k]) => { if (!L.some((l) => l[0] === k && l[1] === i)) L.push([i, k]); }); });
    const hue = (p) => cool(Math.max(0, Math.min(1, 0.5 + p[2] * 1.1 + p[1] * 0.4))); for (const [a, b] of L) B.rod(N[a], N[b], 0.0032, hue(N[a]), 0.55, 6, hue(N[b]));
    // The stem both halves stand on.
    const stem = []; for (let i = 0; i <= 14; i++) { const t = i / 14, r = 0.052 * (1 - t) ** 1.5 + 0.009, o = { p: [], n: [], c: mix3([0.62, 0.16, 0.72], [0.16, 0.42, 0.95], t), g: 0.12 }; for (let k = 0; k < 24; k++) { const a = -k / 24 * TAU; o.p.push([r * Math.cos(a), -0.20 - 0.24 * t, r * Math.sin(a) - 0.05 * (1 - t) ** 2]); o.n.push([Math.cos(a), 0, Math.sin(a)]); } stem.push(o); } B.sweep(stem); B.rod([0, -0.665, 0], [0, -0.43, 0], 0.009, [0.16, 0.42, 0.95], 0.4, 12);
    const x = surfaceVao(B.done()); x.fit = M.ident();
    const row = (p, r, c, g) => [...p, r, r, r, ...c, g, ...p, r, r, r, 0], inst = (d, how) => { const m = meshVao(icosphere(1)); gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), how); m.n = d.length / 17; return m; };
    const units = inst(N.flatMap((p, i) => row(p, 0.010 + 0.008 * R(i + 7), hue(p), 1.0)), gl.STATIC_DRAW), runs = 46, buf = new Float32Array(runs * 17), sparks = inst(buf, gl.DYNAMIC_DRAW), next = N.map((_, i) => L.filter((l) => l.includes(i)).map((l) => (l[0] === i ? l[1] : l[0])));
    // Each spark walks from unit to unit along the links.
    const go = Array.from({ length: runs }, (_, i) => { const a = Math.floor(R(i + 200) * N.length); return { a, b: next[a][0], t: R(i + 300), v: 1.1 + R(i + 400) }; }); let was = 0;
    sparks.step = (time) => { const dt = Math.min(0.05, Math.max(0, time - was)); if (time === was) return; was = time; go.forEach((s, i) => { s.t += dt * s.v; if (s.t >= 1) { const c = next[s.b].filter((k) => k !== s.a); s.t = 0; [s.a, s.b] = [s.b, c.length ? c[Math.floor(Math.random() * c.length)] : s.a]; } buf.set(row(N[s.a].map((v, k) => v + (N[s.b][k] - v) * s.t), 0.0095, [1.0, 0.80, 0.30], 1.6), i * 17); }); gl.bindBuffer(gl.ARRAY_BUFFER, sparks.ib); gl.bufferSubData(gl.ARRAY_BUFFER, 0, buf); };
    return [x, units, sparks];
  }
  function exhibitOf(nodes, v) {
    if (v === 'Live') return brain || (brain = mind());
    const all = new Map(nodes.map((n) => [n.id, n])), mol = all.has('ca0') && whole(cartoon(all, null)), algo = !mol && nodes.some((n) => n.k === 'unit' && n.b);
    if (mol) nodes = nodes.filter((n) => n.k === 'residue');
    const use = nodes.filter((n) => n.p && !/^(star|panel|portal|cloud|field|terrain|dots|label|estar|char|merge|traj)$/.test(n.k) && (n.b || n.s)), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; if (!use.length) return null;
    for (const n of use) for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
    const c = lo.map((v, i) => (v + hi[i]) / 2), k = Math.min(1.1 / Math.max(0.05, hi[1] - lo[1]), 1.1 / Math.max(0.05, hi[0] - lo[0], hi[2] - lo[2])), rest = use.filter((n) => !n.ring), step = Math.max(1, rest.length / 650), out = { ring: [], box: [], ball: [] };
    const base = algo ? ([...use.reduce((m, n) => m.set(n.c, (m.get(n.c) || 0) + 1), new Map())].sort((a, b) => b[1] - a[1])[0] || [''])[0] : '', tall = Math.max(1e-6, ...use.map((n) => (n.b ? n.b[1] : 0)));
    const put = (n) => { const q = n.p.map((v, i) => (v - c[i]) * k + (algo && i === 1 ? (hi[1] - lo[1]) / 2 * k - 0.655 : 0)), z = (n.b || [n.s, n.s, n.s]).map((v) => v * k), col = algo && n.b && n.c === base ? aurora(n.b[1] / tall) : hex(n.c); (n.ring ? out.ring : n.b ? out.box : out.ball).push(...q, ...z, ...col, n.ring ? 0.5 : 1.15, ...q, ...z, 0); };
    const row = algo ? use.filter((n) => n.b && n.k === 'unit').sort((a, b) => a.p[0] - b.p[0]) : [];
    if (row.length > 3 && row.length <= 40 && hi[2] - lo[2] < 0.35 * (hi[0] - lo[0])) {
      // Values in a line: in a circle here, so they fill their stand from every side.
      const w = Math.min(0.05, Math.PI * 0.27 / row.length * 0.78); row.forEach((n, i) => { const a = i / row.length * TAU, h = 0.03 + 0.36 * n.b[1] / tall, q = [0.27 * Math.sin(a), h - 0.66, 0.27 * Math.cos(a)], z = [w, h, w]; out.box.push(...q, ...z, ...(n.c === base ? aurora(n.b[1] / tall) : hex(n.c)), 1.15, ...q, ...z, 0); });
      return [figure(v, []), Object.assign(meshVao(pillarMesh()), { n: row.length, rows: out.box })].map((m) => { if (m.rows) { gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.rows), gl.STATIC_DRAW); } return m; });
    }
    use.filter((n) => n.ring).forEach(put); for (let i = 0; i < rest.length; i += step) put(rest[Math.floor(i)]);
    
    if (mol) return [figure(v, [])];
    const mk = (geo, d) => { if (!d.length) return null; const m = meshVao(geo); gl.bindBuffer(gl.ARRAY_BUFFER, m.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(d), gl.STATIC_DRAW); m.n = d.length / 17; return m; };
    const dots = v === 'Datasets 3-D' ? rest.filter((n) => n.k === 'point').slice(0, 220).map((n) => ({ p: n.p.map((z, i) => (z - c[i]) * k * 0.9), c: hex(n.c) })) : []; if (dots.length) { out.ball = []; for (const d of dots) out.ball.push(...d.p, 0.026, 0.026, 0.026, ...d.c, 1.35, ...d.p, 0.026, 0.026, 0.026, 0); }
    return [figure(v, dots), mk(ringMesh(), out.ring), mk(algo ? pillarMesh() : cubeFlat(), out.box), mk(icosphere(1), out.ball)].filter(Boolean);
  }
  const placeWords = () => ({ Live: T('Different kinds of models: see how each one thinks'), Algorithms: T('Watch each step as it happens'), 'Datasets 3-D': T('Every row is a point you can hold'), Bioinformatics: T('DNA, RNA and proteins at work, letter by letter') });
  const placesOn = () => inLobby() && !ar.placing, stands = new Map();
  // Far enough to see all four at once. The models stand where a resting hand points, and are the
  // one that is lifted until another is pointed at.
  const placeAt = (v) => placeDir(v).map((x) => x * (S.mode === 'immersive-ar' ? 2.9 : AWAY));
  function drawPlaces(proj, view, time) {
    if (!placesOn()) return;
    gl.useProgram(meshProg.p); gl.uniform1i(meshProg.u.uHi, -1); gl.uniform1i(meshProg.u.uSel, -1); gl.uniform1f(meshProg.u.uMorph, 1); gl.uniform1f(meshProg.u.uWave, -99);
    const sheet = (m, at) => { const u = surfProg.u, e = S.lastHeadPose; gl.useProgram(surfProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, M.mul(at, m.fit)); gl.uniform1f(u.uSwell, 0); gl.uniform1f(u.uTone, 1); gl.uniform4fv(u.uFog, [0, 0, 0, 500]); gl.uniform3fv(u.uEye, e ? e.p : [0, 1.6, 0]); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]); gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.n); gl.useProgram(meshProg.p); };
    for (const [v, , , c] of PLACES) {
      const p = placeAt(v), stand = stands.get(v) || stands.set(v, figure('/' + c, [])).get(v); sheet(stand, M.trs(p, 0, 1));
      const x = exhibits.get(v); if (!x) continue;
      // It stands on its stand: turning, never drifting off it; the mind keeps both halves in view. Pointed at, it grows from its foot.
      const k = (v === 'Live' ? 1.18 : 1) * ((S.placeHover || 'Live') === v ? 1.1 : 1), at = M.trs([p[0], 0.485 + 0.665 * k, p[2]], v === 'Live' ? Math.atan2(-p[0], -p[2]) + 0.75 * Math.sin(time * 0.3) : time * 0.12, k); gl.uniformMatrix4fv(meshProg.u.uModel, false, at);
      for (const m of x) { if (m.sheet) { sheet(m, at); continue; } if (m.step) m.step(time); gl.bindVertexArray(m.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, m.count, m.n); }
    }
    const says = placeWords();
    for (const [v, name, , c] of PLACES) { const p = placeAt(v); drawTag(proj, view, 'at:' + v, S.placeHover === v ? '▶  ' + T('Go in') : ' ', T(name), c, [p[0], 2.09, p[2]], 0.2, true); drawTag(proj, view, 'say:' + v, ' ', says[v], c, [p[0], 1.88, p[2]], 0.108, true); }
  }
  // The place a beam points at.
  function pickPlace(o, d) {
    if (!placesOn()) return null; let best = null, near = 1e9;
    for (const [v] of PLACES) { const p = placeAt(v), a = [p[0] - o[0], 0, p[2] - o[2]], q = [d[0], 0, d[2]], l = len(q); if (l < 0.05) continue; const t = dot(a, q) / l / l, y = o[1] + d[1] * t, off = Math.hypot(a[0] - q[0] * t, a[2] - q[2] * t); if (t > 0 && t < near && off < 0.62 && y > -0.1 && y < 2.2) { near = t; best = v; } }
    return best && { place: best, t: near };
  }
