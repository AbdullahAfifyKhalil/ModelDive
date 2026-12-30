  // ------------------------------------------------------------------------------------------
  // Molecules, algorithms and data as solid, lit forms, made from the same nodes the app sends.
  const rich = { kind: '', base: '', max: 1, tiles: new Map() };
  // The one palette of the headset, from cool to warm at an even strength; everything that runs from
  // low to high or from first to last is coloured along it.
  const TIDE = [[0.20, 0.20, 0.96], [0.60, 0.12, 0.90], [0.98, 0.14, 0.48], [1.0, 0.36, 0.06], [1.0, 0.68, 0.08]];
  const spectrum = (t) => { const x = Math.max(0, Math.min(0.9999, t)) * 4, i = Math.floor(x); return mix3(TIDE[i], TIDE[i + 1], x - i); };
  // A colour sent by the computer, brought to the same strength as the rest: its hue stays, so its meaning does.
  const calm = (c) => { const hi = Math.max(...c), lo = Math.min(...c), l = (hi + lo) / 2, d = hi - lo; if (d < 0.12) return c; const s = d / (1 - Math.abs(2 * l - 1) + 1e-6), l2 = Math.max(0.48, Math.min(0.62, l)), s2 = Math.max(0.75, Math.min(0.95, s)), d2 = s2 * (1 - Math.abs(2 * l2 - 1)); return c.map((v) => l2 + ((v - l) / d) * d2); };
  const aurora = spectrum;
  function richKind(nodes, family) { return nodes.has('ca0') ? 'molecule' : nodes.has('cellgemma_core') ? 'cell' : /^algorithm/.test(family) ? 'algorithm' : family === 'dataset' && nodes.has('about') ? 'data' : family === 'network' ? 'network' : /^life/.test(family) ? 'life' : family === 'graph' && nodes.has('n0') && nodes.size < 1500 ? 'graph' : ''; }
  // What the solid forms stand for is not drawn a second time as dots.
  function richHides(n) {
    if (rich.kind === 'cell') return n.id === 'cellgemma_core'; if (rich.kind === 'data') return n.k === 'island'; if (rich.kind === 'life') return /^(backbone|base|trna|enzyme|ribosome|label)$/.test(n.k);
    if (rich.kind === 'network') return n.k !== 'label'; if (rich.kind === 'graph') return /^n\d/.test(n.id);
    if (rich.kind === 'molecule') return n.k === 'ribbon' || n.k === 'attention' || n.k === 'mutation' || (n.k === 'residue' && S.nodes.size > 0 && n.id !== rich.pick) || (n.k === 'point' && /^(scan|dp)\d/.test(n.id));
    return false;
  }
  // Yellow already means a large value here, so a bar being looked at is cyan instead.
  const atWork = (n) => { const c = hex(n.c); return c[0] > 0.7 && c[1] > 0.5 && c[2] < 0.55 ? [0.08, 0.88, 1.0] : calm(c); };
  function richColour(n) { return n.c !== rich.base ? atWork(n) : aurora(n.b ? n.b[1] / rich.max : 0.35); }
  // Triangles with a normal and a colour (its fourth number glows), as the terrain is drawn.
  function solid() {
    let d = new Float32Array(30000), n = 0;
    const v = (p, q, c, g) => { if (n + 10 > d.length) { const e = new Float32Array(d.length * 2); e.set(d); d = e; } d[n++] = p[0]; d[n++] = p[1]; d[n++] = p[2]; d[n++] = q[0]; d[n++] = q[1]; d[n++] = q[2]; d[n++] = c[0]; d[n++] = c[1]; d[n++] = c[2]; d[n++] = g || 0; };
    const o = {
      point: v,
      // Rings of points joined one after the other: [[place, normal]…, colour, glow].
      sweep(rings) { for (let i = 0; i + 1 < rings.length; i++) { const A = rings[i], B = rings[i + 1], m = A.p.length; for (let k = 0; k < m; k++) { const l = (k + 1) % m; v(A.p[k], A.n[k], A.c, A.g); v(B.p[k], B.n[k], B.c, B.g); v(B.p[l], B.n[l], B.c, B.g); v(A.p[k], A.n[k], A.c, A.g); v(B.p[l], B.n[l], B.c, B.g); v(A.p[l], A.n[l], A.c, A.g); } } },
      rod(a, b, r, c, g, sides = 7, c2) { const t = norm(sub(b, a)), u = norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])), w = cross(t, u), ring = (p, col) => { const q = { p: [], n: [], c: col, g }; for (let k = 0; k < sides; k++) { const x = k / sides * TAU, m = [0, 1, 2].map((i) => u[i] * Math.cos(x) + w[i] * Math.sin(x)); q.n.push(m); q.p.push(p.map((z, i) => z + m[i] * r)); } return q; }; if (!c2) { o.sweep([ring(a, c), ring(b, c)]); return; } const h = a.map((x, i) => (x + b[i]) / 2); o.sweep([ring(a, c), ring(h, c)]); o.sweep([ring(h, c2), ring(b, c2)]); },
      box(c, b, col, g) { for (const [x, u, w] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const s of [-1, 1]) { const q = [0, 0, 0]; q[x] = s; const at = (i, j) => { const p = [...c]; p[x] += s * b[x]; p[u] += i * b[u]; p[w] += j * b[w]; return p; }; for (const [i, j] of [[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]]) v(at(i, j), q, col, g); } },
      // A smooth surface through a grid of heights: pos(r, c), colour(r, c), `k` steps between neighbours.
      sheet(R, C, pos, col, k) { const H = (R - 1) * k + 1, W = (C - 1) * k + 1, at = (f, r, c) => { const i = Math.min(R - 2, Math.floor(r / k)), j = Math.min(C - 2, Math.floor(c / k)), y = r / k - i, x = c / k - j, s = (t) => t * t * (3 - 2 * t), a = mix3(f(i, j), f(i, j + 1), x), b = mix3(f(i + 1, j), f(i + 1, j + 1), x), z = mix3(a, b, y), e = mix3(mix3(f(i, j), f(i, j + 1), s(x)), mix3(f(i + 1, j), f(i + 1, j + 1), s(x)), s(y)); return [z, e]; }, P = [], K = [], N = [];
        for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { const [z, e] = at(pos, r, c); P.push([z[0], e[1], z[2]]); K.push(at(col, r, c)[0]); }
        for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) { const a = P[r * W + Math.max(0, c - 1)], b = P[r * W + Math.min(W - 1, c + 1)], e = P[Math.max(0, r - 1) * W + c], f = P[Math.min(H - 1, r + 1) * W + c]; let q = norm(cross(sub(f, e), sub(b, a))); if (q[1] < 0) q = q.map((x) => -x); N.push(q); }
        for (let r = 0; r + 1 < H; r++) for (let c = 0; c + 1 < W; c++) for (const i of [r * W + c, (r + 1) * W + c, (r + 1) * W + c + 1, r * W + c, (r + 1) * W + c + 1, r * W + c + 1]) v(P[i], N[i], K[i], 0.06); },
      done: () => d.slice(0, n),
    };
    return o;
  }
  // The cartoon biologists read: helices as broad coils, strands as arrows, loops as cords.
  const whole = (work) => { let r; do r = work.next(); while (!r.done); return r.value; };
  function* cartoon(nodes, pick) {
    const ca = []; for (let i = 0; nodes.has('ca' + i); i++) ca.push(nodes.get('ca' + i)); const n = ca.length; if (n < 4) return null;
    const P = ca.map((x) => x.p), gaps = P.slice(1).map((p, i) => len(sub(p, P[i]))).sort((a, b) => a - b), step = gaps[gaps.length >> 1] || 0.1, A = step / 3.8, B = solid(), ss = new Array(n).fill('C');
    for (let i = 0; i + 3 < n; i++) { const r = len(sub(P[i + 3], P[i])) / A; if (r < 6.2) for (let k = 0; k < 4; k++) ss[i + k] = 'H'; }
    for (let i = 0; i + 3 < n; i++) { const r = len(sub(P[i + 3], P[i])) / A; if (r > 9.2) for (let k = 0; k < 4; k++) if (ss[i + k] !== 'H') ss[i + k] = 'E'; }
    const at = (i) => P[Math.max(0, Math.min(n - 1, i))], side = [];
    for (let i = 0; i < n; i++) { let b = cross(sub(at(i), at(i - 1)), sub(at(i + 1), at(i))); if (len(b) < 1e-9) b = side[i - 1] || [0, 1, 0]; b = norm(b); if (i && dot(b, side[i - 1]) < 0 && ss[i] !== 'H') b = b.map((x) => -x); side.push(b); }
    const K = n > 400 ? 4 : n > 150 ? 6 : 10, M = n > 400 ? 8 : 14, att = (i) => { const x = nodes.get('att' + i); return x ? Math.max(0, Math.min(1, (x.s - 0.02) / 0.05)) : 0; };
    const wide = (i) => (ss[i] === 'H' ? [1.45, 0.24] : ss[i] === 'E' ? [1.15, 0.26] : [0.32, 0.32]);
    let rings = []; const flush = () => { if (rings.length > 1) B.sweep(rings); rings = []; };
    for (let i = 0; i + 1 < n; i++) {
      if (i % 6 === 5) { const last = rings[rings.length - 1]; flush(); if (last) rings.push(last); yield; }
      if (len(sub(P[i + 1], P[i])) > 2.2 * step) { flush(); continue; }
      const p0 = at(i - 1), p1 = P[i], p2 = P[i + 1], p3 = at(i + 2), head = ss[i] === 'E' && ss[i + 1] !== 'E' || (ss[i] === 'E' && i + 2 === n);
      for (let k = 0; k <= (i + 2 === n ? K : K - 1); k++) {
        const t = k / K, t2 = t * t, t3 = t2 * t, c = [0, 1, 2].map((x) => 0.5 * (2 * p1[x] + (p2[x] - p0[x]) * t + (2 * p0[x] - 5 * p1[x] + 4 * p2[x] - p3[x]) * t2 + (3 * p1[x] - p0[x] - 3 * p2[x] + p3[x]) * t3)), d = norm([0, 1, 2].map((x) => (p2[x] - p0[x]) + 2 * (2 * p0[x] - 5 * p1[x] + 4 * p2[x] - p3[x]) * t + 3 * (3 * p1[x] - p0[x] - 3 * p2[x] + p3[x]) * t2));
        let u = [0, 1, 2].map((x) => side[i][x] + (side[i + 1][x] - side[i][x]) * t); const q = dot(u, d); u = norm(u.map((x, j) => x - d[j] * q)); const w = cross(d, u), a = wide(i), b = wide(i + 1), e = t * t * (3 - 2 * t);
        let hw = a[0] + (b[0] - a[0]) * e, ht = a[1] + (b[1] - a[1]) * e; if (head) { hw = 2.1 * (1 - t) + 0.32 * t; ht = 0.26; }
        const ring = { p: [], n: [], c: spectrum((i + t) / (n - 1)).map((x) => x * 0.55), g: 0.08 + 0.4 * (att(i) + (att(i + 1) - att(i)) * t) }; if (pick != null && Math.abs(i + t - pick) < 0.6) { ring.c = [1, 0.86, 0.35]; ring.g = 1; }
        for (let m = 0; m < M; m++) { const x = m / M * TAU, cx = Math.cos(x), sx = Math.sin(x), px = Math.sign(cx) * Math.pow(Math.abs(cx), 0.7), py = Math.sign(sx) * Math.pow(Math.abs(sx), 0.7); ring.p.push(c.map((z, j) => z + (u[j] * px * hw + w[j] * py * ht) * A)); ring.n.push(norm(u.map((z, j) => z * cx / hw + w[j] * sx / ht))); }
        rings.push(ring);
      }
    }
    flush(); return { data: B.done(), A };
  }
  function bondRods(nodes, edges, A) {
    const B = solid(); let any = false;
    for (const e of edges.values()) if (e.id.startsWith('bd')) { const a = nodes.get(e.a), b = nodes.get(e.b); if (a && b) { any = true; B.rod(a.p, b.p, 0.13 * A, calm(hex(a.c)), 0.04, 6, calm(hex(b.c))); } }
    return any ? B.done() : null;
  }
  // Numbers sent as a grid of dots (a mutation scan, an alignment table) stand as one surface.
  function gridSheet(nodes, re, k) {
    const g = new Map(); let R = 0, C = 0; for (const n of nodes.values()) { const m = re.exec(n.id); if (m) { g.set(m[1] + '_' + m[2], n); R = Math.max(R, +m[1] + 1); C = Math.max(C, +m[2] + 1); } }
    if (R < 2 || C < 2 || g.size < R * C) return null; const B = solid(), at = (r, c) => g.get(r + '_' + c);
    // Laid under the molecule, as the ground it stands on.
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], cl = [1e9, 1e9, 1e9], ch = [-1e9, -1e9, -1e9]; for (const n of g.values()) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], n.p[i]); hi[i] = Math.max(hi[i], n.p[i]); } for (const n of nodes.values()) if (n.k === 'residue') for (let i = 0; i < 3; i++) { cl[i] = Math.min(cl[i], n.p[i]); ch[i] = Math.max(ch[i], n.p[i]); }
    const wide = Math.max(0.5, (ch[0] - cl[0]) * 1.5, (ch[2] - cl[2]) * 1.5), z = wide / Math.max(hi[0] - lo[0], hi[2] - lo[2], 1e-3), spot = (p) => [(cl[0] + ch[0]) / 2 + (p[0] - (lo[0] + hi[0]) / 2) * z, cl[1] - 0.24 + (p[1] - hi[1]) * z * 0.45, (cl[2] + ch[2]) / 2 + (p[2] - (lo[2] + hi[2]) / 2) * z];
    B.sheet(R, C, (r, c) => spot(at(r, c).p), (r, c) => calm(hex(at(r, c).c)), k); return B.done();
  }
  function cached(name, key, make) { const o = rich.tiles.get(name); if (o && o.key === key) return o.data; const data = make(); rich.tiles.set(name, { key, data }); return data; }
  const sig3 = (n) => (n ? n.p.map((x) => x.toFixed(3)).join() + n.c : '');
  function* richTiles() {
    const out = [], N = S.nodes, add = (t) => { if (t && t.length) out.push(t); };
    if (rich.kind === 'molecule') {
      let last = 0; while (N.has('ca' + (last + 1))) last++; const key = last + sig3(N.get('ca0')) + sig3(N.get('ca' + last)) + (N.get('att0') || {}).s + rich.pick, had = rich.tiles.get('chain'), body = had && had.key === key ? had.data : yield* cartoon(N, rich.pick != null ? +rich.pick.slice(2) : null); rich.tiles.set('chain', { key, data: body }); yield;
      if (body) { add(body.data); add(cached('bonds', last + sig3(N.get('at0')) + S.edges.size, () => bondRods(N, S.edges, body.A))); }
      add(cached('scan', sig3(N.get('scan0_0')) + sig3(N.get('scan3_7')), () => gridSheet(N, /^scan(\d+)_(\d+)$/, 3))); add(cached('dp', sig3(N.get('dp0_0')) + sig3(N.get('dp3_3')), () => gridSheet(N, /^dp(\d+)_(\d+)$/, 3)));
    } else if (rich.kind === 'cell') {
      // Chromatin coiled in the nucleus, and mitochondria in the cytoplasm (a drawing, not data).
      add(cached('cell', sig3(N.get('cellgemma_core')), () => {
        const B = solid(), c = N.get('cellgemma_core').p, R = (i) => { const x = Math.sin(i * 91.7 + 3.1) * 43758.5453; return x - Math.floor(x); }, tube = (path, r, col, g, m = 9) => { const rings = []; let u = null; for (let i = 0; i < path.length; i++) { const d = norm(sub(path[Math.min(path.length - 1, i + 1)], path[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - d[j] * dot(u, d))) : norm(cross(d, [0.3, 0.9, 0.2])); const w = cross(d, u), q = { p: [], n: [], c: col, g }, z = typeof r === 'function' ? r(i / (path.length - 1)) : r; for (let k = 0; k < m; k++) { const a = k / m * TAU, n = u.map((x, j) => x * Math.cos(a) + w[j] * Math.sin(a)); q.n.push(n); q.p.push(path[i].map((x, j) => x + n[j] * z)); } rings.push(q); } B.sweep(rings); };
        for (let s = 0; s < 5; s++) { const path = []; for (let i = 0; i < 150; i++) { const t = i / 149, a = t * 19 + s * 1.3, q = 0.15 * Math.sqrt(1 - Math.pow(2 * t - 1, 2) * 0.96) * (0.72 + 0.28 * Math.sin(a * 2.7 + s)); path.push([c[0] + q * Math.cos(a), c[1] + (2 * t - 1) * 0.14, c[2] + q * Math.sin(a)]); } tube(path, 0.0055, spectrum(s / 5 + 0.05), 0.35, 7); }
        for (let i = 0; i < 9; i++) { const a = R(i) * TAU, y = (R(i + 20) - 0.5) * 0.6, r = 0.31 + 0.09 * R(i + 40), o = [c[0] + r * Math.cos(a), c[1] + y, c[2] + r * Math.sin(a)], d = norm([R(i + 60) - 0.5, R(i + 80) - 0.5, R(i + 90) - 0.5]), path = []; for (let k = 0; k <= 14; k++) { const t = k / 14 - 0.5; path.push(o.map((x, j) => x + d[j] * t * 0.12)); } tube(path, (t) => 0.024 * Math.sqrt(Math.max(0.0004, 1 - Math.pow(2 * t - 1, 4))) * (1 + 0.08 * Math.sin(t * 40)), [0.95, 0.45, 0.30], 0.12, 14); }
        return B.done();
      }));
    } else if (rich.kind === 'algorithm') {
      const U = [...N.values()].filter((n) => n.k === 'unit' && !n.local); if (!U.length) return out;
      const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const n of U) for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
      const B = solid(), c = [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2], w = (hi[0] - lo[0]) / 2 + 0.22, z = Math.max(0.35, (hi[2] - lo[2]) / 2 + 0.22), y = Math.min(0, lo[1]);
      B.box([c[0], y - 0.09, c[2]], [w, 0.07, z], [0.05, 0.075, 0.13], -1); B.box([c[0], y - 0.015, c[2]], [w - 0.05, 0.01, z - 0.05], [0.08, 0.13, 0.23], -1);
      for (const q of [-1, 1]) { B.box([c[0], y - 0.012, c[2] + q * (z - 0.02)], [w, 0.012, 0.012], [0.25, 0.65, 1], 1.3); B.box([c[0] + q * (w - 0.02), y - 0.012, c[2]], [0.012, 0.012, z], [0.25, 0.65, 1], 1.3); }
      for (const e of S.edges.values()) if (e.id[0] !== '~') { const a = N.get(e.a), b = N.get(e.b); if (a && b) { const on = (e.w || 0) > 0.8; B.rod(a.p, b.p, on ? 0.014 : 0.006, on ? hex(e.c) : [0.24, 0.36, 0.55], on ? 1.1 : 0.12, 8); } }
      add(B.done());
    } else if (rich.kind === 'life') {
      let h = 0; for (const n of N.values()) if (!n.local && n.p) h = (h * 31 + Math.round((n.p[0] * 7 + n.p[1] * 131 + n.p[2] * 17 + n.s) * 1000) + parseInt((n.c || '#0').slice(1), 16)) | 0;
      add(cached('life', h + '|' + N.size + '|' + S.edges.size + S.lightTheme, () => lifeSolid(N, S.edges)));
    } else if (rich.kind === 'data') {
      // The floor of each group: a low drum with its colour round the edge, standing on the ground.
      const I = [...N.values()].filter((n) => n.k === 'island' && visible(n)); add(cached('islands', (S.lightTheme ? 'L' : 'D') + I.map((n) => sig3(n) + n.b.join()).join('|'), () => {
        const B = solid(), L = S.lightTheme, top = L ? [0.80, 0.84, 0.89] : [0.10, 0.14, 0.21], wall = L ? [0.68, 0.73, 0.80] : [0.06, 0.085, 0.13], low = Math.min(...I.map((n) => n.p[1] - n.b[1])) - 0.03;
        for (const n of I) {
          const [x, y, z] = n.p, h = y + n.b[1], c = calm(hex(n.c)); if (n.b[0] !== n.b[2]) { B.box([x, (h + low) / 2, z], [n.b[0], (h - low) / 2, n.b[2]], top, -1); for (const s of [-1, 1]) B.box([x, h, z + s * n.b[2]], [n.b[0], 0.004, 0.004], c, 0.1); continue; }
          const m = 48, r = n.b[0], at = (q, k, e) => [x + q * Math.cos(k / m * TAU), e, z + q * Math.sin(k / m * TAU)];
          for (let k = 0; k < m; k++) for (const [r0, y0, r1, y1, col, g] of [[0, h, r * 0.965, h, top, -1], [r * 0.965, h, r * 0.965, h + 0.004, c, 0.1], [r * 0.965, h + 0.004, r, h + 0.004, c, 0.1], [r, h + 0.004, r, h - 0.012, c, 0.1], [r, h - 0.012, r, low, wall, -1]]) {
            const flat = y0 === y1, q = (j) => (flat ? [0, 1, 0] : [Math.cos(j / m * TAU), 0, Math.sin(j / m * TAU)]), P = [at(r0, k, y0), at(r0, k + 1, y0), at(r1, k + 1, y1), at(r1, k, y1)], K = [k, k + 1, k + 1, k]; for (const i of [0, 2, 1, 0, 3, 2]) B.point(P[i], q(K[i]), col, g);
          }
        }
        return B.done();
      }));
    }
    return out;
  }
  // The parts of a living cell at work: strands as smooth cords, every pair of bases as a rung in
  // the colours of its two letters, and the enzymes as folded bodies standing behind the strand
  // they work on, so that the letters stay readable.
  function lifeSolid(N, E) {
    const gel = N.get('gel'), B = solid(), next = new Map(), into = new Set(), pair = [];
    for (const e of E.values()) { const a = N.get(e.a), b = N.get(e.b); if (!a || !b) continue; if (/hb\d+$/.test(e.id)) { pair.push([a, b]); continue; } if (/^(fh|ac)/.test(e.id)) { B.rod(a.p, b.p, 0.0035, calm(hex(e.c)), 0.5, 6); continue; } next.set(e.a, [e.b, e]); into.add(e.b); }
    const cord = (P, r, col, g) => { const R = [], M = 9, k = P.length > 60 ? 3 : 5; let u = null; for (let i = 0; i + 1 < P.length; i++) for (let j = 0; j < k + (i + 2 === P.length ? 1 : 0); j++) { const t = j / k, a = P[Math.max(0, i - 1)], b = P[i], c = P[i + 1], d = P[Math.min(P.length - 1, i + 2)], at = [0, 1, 2].map((x) => 0.5 * (2 * b[x] + (c[x] - a[x]) * t + (2 * a[x] - 5 * b[x] + 4 * c[x] - d[x]) * t * t + (3 * b[x] - a[x] - 3 * c[x] + d[x]) * t * t * t)); R.push(at); }
      const rings = R.map((p, i) => { const t = norm(sub(R[Math.min(R.length - 1, i + 1)], R[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - t[j] * dot(u, t))) : norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])); const w = cross(t, u), q = { p: [], n: [], c: col, g }; for (let m = 0; m < M; m++) { const x = m / M * TAU, n = u.map((z, j) => z * Math.cos(x) + w[j] * Math.sin(x)); q.n.push(n); q.p.push(p.map((z, j) => z + n[j] * r)); } return q; }); B.sweep(rings); };
    for (const id of next.keys()) if (!into.has(id)) { const P = [], first = next.get(id)[1]; let at = id; while (at) { P.push(N.get(at).p); at = (next.get(at) || [])[0]; } const n = N.get(id); cord(P, n.k === 'trna' ? 0.02 : n.k === 'amino' ? 0.009 : n.k === 'backbone' ? 0.015 : 0.011, calm(hex(first.c)), 0.1); }
    // A rung runs from its own strand to the middle; a single strand's letters stand up from it.
    for (const n of N.values()) if (n.k === 'base') { const m = /^(\w)b([12])(\d+)$/.exec(n.id), o = m && N.get(m[1] + m[2] + m[3]), c = calm(hex(n.c)); if (o) { const to = [0, 1, 2].map((i) => o.p[i] + (n.p[i] - o.p[i]) * 1.72); B.rod(o.p, to, n.s * 0.52, c, 0.22, 8); } else B.rod([n.p[0], n.p[1] - 0.006, n.p[2]], [n.p[0], n.p[1] + 0.062, n.p[2]], n.s * 0.52, c, 0.22, 8); }
    if (gel && gel.b) { B.box([gel.p[0], gel.p[1], gel.p[2] - 0.02], [gel.b[0], gel.b[1], 0.012], S.lightTheme ? [0.72, 0.78, 0.86] : [0.07, 0.12, 0.24], 0.02); for (const q of [-1, 1]) { B.box([gel.p[0], gel.p[1] + q * gel.b[1], gel.p[2] - 0.01], [gel.b[0], 0.006, 0.02], [0.3, 0.55, 0.95], 0.5); B.box([gel.p[0] + q * gel.b[0], gel.p[1], gel.p[2] - 0.01], [0.006, gel.b[1], 0.02], [0.3, 0.55, 0.95], 0.5); } }
    for (const [a, b] of pair) B.rod(a.p, b.p, 0.0045, S.lightTheme ? [0.45, 0.5, 0.6] : [0.8, 0.86, 0.95], 0.5, 5);
    for (const n of N.values()) if (n.k === 'enzyme' || n.k === 'ribosome') {
      const R = n.s * (n.k === 'enzyme' && n.s < 0.12 ? 1.25 : 1), c = calm(hex(n.c)), seed = n.id.length * 1.7 + n.id.charCodeAt(0), o = [n.p[0], n.p[1], n.p[2] - R * 0.92], H = 34, W = 52, at = (i, j) => { const f = i / H * Math.PI, a = j / W * TAU, q = [Math.sin(f) * Math.cos(a), Math.cos(f), Math.sin(f) * Math.sin(a)], z = 1 + 0.075 * Math.sin(5 * q[0] + seed) * Math.sin(6 * q[1] + 2 * seed) + 0.05 * Math.sin(11 * q[0] + 9 * q[2] + seed) + 0.035 * Math.sin(17 * q[1] + 13 * q[2]); return [z, [o[0] + q[0] * R * z * 1.12, o[1] + q[1] * R * z * 0.94, o[2] + q[2] * R * z * 0.7]]; };
      const P = []; for (let i = 0; i <= H; i++) for (let j = 0; j <= W; j++) P.push(at(i, j)); const K = W + 1, nor = (i, j) => { const l = P[i * K + (j + W - 1) % W][1], r = P[i * K + (j + 1) % W][1], u = P[Math.max(0, i - 1) * K + j][1], d = P[Math.min(H, i + 1) * K + j][1]; const q = cross(sub(d, u), sub(r, l)), w = sub(P[i * K + j][1], o); return len(q) < 1e-9 ? norm(w) : norm(dot(q, w) < 0 ? q.map((x) => -x) : q); };
      for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) for (const [y, x] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) { const [z, p] = P[(i + y) * K + j + x], v = Math.max(0, Math.min(1, (z - 0.88) * 4.2)); B.point(p, nor(i + y, j + x), c.map((q) => q * (0.42 + 0.5 * v)), 0.04); }
    }
    return B.done();
  }
  // Parts of the page's own that explain the scene: which values are compared, how data clusters.
  function richLayout() {
    rich.kind = richKind(S.nodes, S.family || ''); if (!rich.kind) return; const N = S.nodes, put = (n) => { n.local = true; N.set(n.id, n); }, edge = (id, a, b, w, c, h) => S.edges.set(id, { id, a, b, w, c, h });
    if (rich.kind === 'cell') {
      // The cell the predicted genes belong to: its membrane as a shell of points round the core.
      const c = N.get('cellgemma_core').p, M3 = new Float32Array(5200 * 3); for (let i = 0; i < 5200; i++) { const y = 1 - 2 * (i + 0.5) / 5200, r = Math.sqrt(1 - y * y), a = i * 2.399963, q = 0.52 * (1 + 0.035 * Math.sin(5 * a + 4 * y) + 0.02 * Math.sin(9 * y + 2 * a)); M3[i * 3] = c[0] + q * r * Math.cos(a); M3[i * 3 + 1] = c[1] + q * 0.9 * y; M3[i * 3 + 2] = c[2] + q * r * Math.sin(a); }
      put({ id: '~membrane', k: 'dots', p: [...c], pts: M3, fc: [0.35, 0.75, 0.95], pa: 0.5, ps: 0.006, l: '' }); return;
    }
    if (rich.kind === 'network' || rich.kind === 'graph') return;
    if (rich.kind === 'molecule') { const at = S.timeline ? S.timeline.position - 1 : -1; rich.pick = N.has('ca' + at) ? 'ca' + at : null; return; }
    if (rich.kind === 'algorithm') {
      const U = [...N.values()].filter((n) => n.k === 'unit' && !n.local), by = new Map(); for (const n of U) by.set(n.c, (by.get(n.c) || 0) + 1);
      rich.base = ([...by].sort((a, b) => b[1] - a[1])[0] || [''])[0]; rich.max = Math.max(1e-6, ...U.map((n) => (n.b ? n.b[1] : 0)));
      const hot = U.filter((n) => n.c !== rich.base && n.b); if (hot.length > 1 && hot.length < 7) for (let i = 0; i + 1 < hot.length; i++) {
        const [a, b] = [hot[i], hot[i + 1]], top = (n, id) => put({ id, k: 'pin', p: [n.p[0], n.p[1] + n.b[1] + 0.1, n.p[2]], s: 0.06, c: n.c, a: 1 }); top(a, '~hot' + i + 'a'); top(b, '~hot' + i + 'b'); edge('~cmp' + i, '~hot' + i + 'a', '~hot' + i + 'b', 1, '#ffd479', 0.55 + 0.2 * len(sub(a.p, b.p)));
      }
      return;
    }
  }
