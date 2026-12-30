  // ------------------------------------------------------------------------------------------
  // Networks as solid machines. Every plate, cell and bar is grown from the numbers the computer
  // sent; the signal walks from what goes in to the answer, and each part rises to its real value
  // as it is reached and stays there. The moving is done by the graphics card (`uFront`).
  const net = { key: '', front: -1, last: 0, n: 0, mesh: null, stages: [], doneAt: 0, words: '', best: null, b: null, say: '', sayAt: 0, job: null };
  const netProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec4 aRise;
     uniform mat4 uProj, uView, uModel; uniform float uFront, uTime, uIdle, uCount; out vec3 vNor; out vec4 vCol; out float vDist; out vec3 vWorld;
     void main() {
       // Not reached: flat and dim. Reached: up to its value with a small overshoot, then still.
       float t = uFront - aRise.w, g = t <= 0.0 ? 0.0 : 1.0 - exp(-4.5 * t) * cos(8.0 * t), seen = smoothstep(-0.15, 0.25, t);
       float q = (fract(uTime * 0.11) * 1.3 - 0.15) * uCount - 1.0 - aRise.w, pulse = exp(-t * t * 9.0) + uIdle * 0.45 * exp(-q * q * 7.0);
       vec4 w = uModel * vec4(aPos - aRise.xyz * (1.0 - g), 1.0); vNor = mat3(uModel) * aNor;
       vCol = vec4(aCol.rgb * (0.38 + 0.62 * seen) * (1.0 + 0.45 * pulse), aCol.a < 0.0 ? aCol.a : aCol.a * seen + 0.28 * pulse);
       vec4 v = uView * w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vDist; in vec3 vWorld; out vec4 o;
     ` + LIGHT + `
     void main() { vec3 N = normalize(vNor); if (!gl_FrontFacing) N = -N;
       if (vCol.a < 0.0) { o = vec4(vCol.rgb * (0.45 + 0.9 * max(0.0, dot(N, normalize(vec3(0.35, 1.0, 0.6))))), 1.0); return; }
       o = vec4(shade(vCol.rgb, N, vWorld, 0.42, 0.12, vCol.a * 0.8, vDist), 1.0); }`
  );
  // The links between the parts, as solid cables plugged in at both ends, brighter
  // the stronger the link, with the signal running through them from one layer to the next.
  const threadProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec4 aCol; layout(location=3) in vec4 aRise;
     uniform mat4 uProj, uView, uModel; uniform float uCap; out vec3 vNor; out vec4 vCol; out float vAt, vDist; out vec3 vWorld;
     // (aRise.x is how thick it was made: from near, or enlarged, it is drawn thinner than that.)
     void main() { vec4 w = uModel * vec4(aPos, 1.0), v = uView * w; float R = aRise.x * length(uModel[0].xyz), lim = max(0.0, -v.z) * uCap; if (uCap > 0.0 && R > lim) { w = uModel * vec4(aPos - aNor * aRise.x * (1.0 - lim / R), 1.0); v = uView * w; } vNor = mat3(uModel) * aNor; vCol = aCol; vAt = aRise.w; vDist = -v.z; vWorld = w.xyz; gl_Position = uProj * v; }`,
    `in vec3 vNor; in vec4 vCol; in float vAt, vDist; in vec3 vWorld; uniform vec3 uEye; uniform vec4 uFog; uniform float uFront, uTime, uIdle, uInk, uCap; out vec4 o;
     void main() {
       if (vDist < 0.03) discard;
       vec3 N = normalize(vNor), E = normalize(uEye - vWorld); float n = dot(N, E); if (uCap > 0.0 && n < 0.0) discard; n = abs(n); float up = 0.5 + 0.5 * N.y;
       float t = uFront - vAt, seen = smoothstep(-0.05, 0.2, t), head = t < 0.0 ? 0.0 : exp(-t * 4.0);
       // A solid cable: lit from above, round from near, its colour as strong as the link.
       vec3 c = vCol.rgb * (0.40 + 0.60 * vCol.a) * (0.30 + 0.45 * n + 0.35 * up) + vec3(0.30) * pow(n, 26.0);
       c = mix(c * 0.30, c, seen) + vec3(1.0, 0.95, 0.80) * head * 0.75; c = mix(c, c * 0.55, uInk);
       o = vec4(mix(c, uFog.rgb, clamp((vDist - uFog.w * 0.6) / (uFog.w * 1.6), 0.0, 0.8)), uCap > 0.0 ? min(0.9, 0.20 + 0.45 * vCol.a + 0.4 * head) : 1.0); }`
  );
  // One law of colour for every network: coral above zero, sea blue below, lighter the stronger.
  // Each runs through colours of the same family, so that a weak value is a quiet one, not a muddy one.
  const AMBER = [1.0, 0.46, 0.22], STEEL = [0.44, 0.49, 0.62], MINT = [0.08, 0.88, 0.70], GOLD = [1.0, 0.74, 0.12];
  const WARM = [[0.05, 0.07, 0.15], [0.50, 0.07, 0.38], [1.0, 0.20, 0.22], [1.0, 0.72, 0.16]], COOL = [[0.05, 0.07, 0.15], [0.04, 0.22, 0.78], [0.0, 0.58, 1.0], [0.25, 0.96, 1.0]];
  const ramp = (P, t) => { const x = Math.max(0, Math.min(0.9999, t)) * (P.length - 1), i = Math.floor(x); return mix3(P[i], P[i + 1], x - i); };
  const signed = (t) => ramp(t < 0 ? COOL : WARM, Math.pow(Math.min(1, Math.abs(t)), 0.75));
  function netKit(threads) {
    let d = new Float32Array(1 << 16), n = 0; const O = [0, 0, 0];
    const v = (p, q, c, g, r, s) => { if (n + 14 > d.length) { const e = new Float32Array(d.length * 2); e.set(d); d = e; } d[n] = p[0]; d[n + 1] = p[1]; d[n + 2] = p[2]; d[n + 3] = q[0]; d[n + 4] = q[1]; d[n + 5] = q[2]; d[n + 6] = c[0]; d[n + 7] = c[1]; d[n + 8] = c[2]; d[n + 9] = g; d[n + 10] = r[0]; d[n + 11] = r[1]; d[n + 12] = r[2]; d[n + 13] = s; n += 14; };
    const K = {
      quad(a, b, c, e, q, col, g, s, ra = O, rb = O, rc = O, re = O) { v(a, q, col, g, ra, s); v(b, q, col, g, rb, s); v(c, q, col, g, rc, s); v(a, q, col, g, ra, s); v(c, q, col, g, rc, s); v(e, q, col, g, re, s); },
      // A block with cut edges that grows out of `z` towards you by `h`.
      cell(x, y, z, w, t, h, col, g, s) {
        const f = Math.sign(h) || 1, m = Math.min(w, t) * 0.22, r = [0, 0, h], a = [[x - w, y - t], [x + w, y - t], [x + w, y + t], [x - w, y + t]], i = [[x - w + m, y - t + m], [x + w - m, y - t + m], [x + w - m, y + t - m], [x - w + m, y + t - m]], N = [[0, -1], [1, 0], [0, 1], [-1, 0]], up = f * Math.max(0, Math.abs(h) - m), rl = [0, 0, up];
        K.quad([...i[0], z + h], [...i[1], z + h], [...i[2], z + h], [...i[3], z + h], [0, 0, 1], col, g, s, r, r, r, r);
        for (let k = 0; k < 4; k++) { const l = (k + 1) % 4, q = [f * N[k][0], f * N[k][1], 0], b = [f * N[k][0] * 0.7, f * N[k][1] * 0.7, 0.7], low = col.map((c) => c * 0.6); K.quad([...a[k], z], [...a[l], z], [...a[l], z + up], [...a[k], z + up], q, low, g * 0.4, s, O, O, rl, rl); K.quad([...a[k], z + up], [...a[l], z + up], [...i[l], z + h], [...i[k], z + h], b, col, g, s, rl, rl, r, r); }
      },
      // A profile of [radius, height, share of the growth] turned round an axis (2 = towards you, 1 = up).
      turn(o, axis, prof, h, col, g, s, m = 12) {
        const at = (r, a, y) => (axis === 1 ? [o[0] + r * Math.cos(a), o[1] + y, o[2] - r * Math.sin(a)] : [o[0] + r * Math.cos(a), o[1] + r * Math.sin(a), o[2] + y]), nor = (c, a, y) => (axis === 1 ? [c * Math.cos(a), y, -c * Math.sin(a)] : [c * Math.cos(a), c * Math.sin(a), y]), up = (f) => (axis === 1 ? [0, h * f, 0] : [0, 0, h * f]);
        for (let i = 0; i + 1 < prof.length; i++) { const [r0, y0, f0] = prof[i], [r1, y1, f1] = prof[i + 1], Y0 = y0 + h * f0, Y1 = y1 + h * f1, dy = Y1 - Y0, dr = r1 - r0, l = Math.hypot(dy, dr) || 1; for (let k = 0; k < m; k++) { const a = k / m * TAU, b = (k + 1) / m * TAU, na = nor(dy / l, a, -dr / l), nb = nor(dy / l, b, -dr / l), P = [at(r0, a, Y0), at(r0, b, Y0), at(r1, b, Y1), at(r1, a, Y1)], R0 = up(f0), R1 = up(f1); v(P[0], na, col, g, R0, s); v(P[1], nb, col, g, R0, s); v(P[2], nb, col, g, R1, s); v(P[0], na, col, g, R0, s); v(P[2], nb, col, g, R1, s); v(P[3], na, col, g, R1, s); } }
      },
      // A tube along points; the signal reaches its points one after the other, s0 to s1.
      tube(P, r, col, g, s0, s1, m = 6, colours) {
        let u = null, last = null; const n = P.length, rise = threads ? [r, 0, 0] : O;
        for (let i = 0; i < n; i++) {
          const t = norm(sub(P[Math.min(n - 1, i + 1)], P[Math.max(0, i - 1)])); u = u ? norm(u.map((x, j) => x - t[j] * dot(u, t))) : norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0])); const w = cross(t, u), R = [], c = colours ? colours[i] : col, s = s0 + (s1 - s0) * i / (n - 1);
          for (let k = 0; k <= m; k++) { const a = k / m * TAU, q = [0, 1, 2].map((j) => u[j] * Math.cos(a) + w[j] * Math.sin(a)); R.push([P[i].map((x, j) => x + q[j] * r), q]); }
          if (last) for (let k = 0; k < m; k++) { const A = last.R[k], B = last.R[k + 1], C = R[k + 1], D = R[k]; v(A[0], A[1], last.c, g, rise, last.s); v(B[0], B[1], last.c, g, rise, last.s); v(C[0], C[1], c, g, rise, s); v(A[0], A[1], last.c, g, rise, last.s); v(C[0], C[1], c, g, rise, s); v(D[0], D[1], c, g, rise, s); }
          last = { R, c, s };
        }
      },
      frame(x, y, z, w, h, r, col, g, s) { const c = Math.min(w, h) * 0.12, P = []; for (const [sx, sy, a0] of [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]]) for (let k = 0; k <= 3; k++) { const a = (a0 + k / 3) * Math.PI / 2; P.push([x + sx * (w - c) + c * Math.cos(a), y + sy * (h - c) + c * Math.sin(a), z]); } P.push(P[0], P[1]); K.tube(P, r, col, g, s, s, 6); },
      slab(c, b, col, g, s) { for (const [x, u, w] of [[0, 1, 2], [1, 2, 0], [2, 0, 1]]) for (const k of [-1, 1]) { const q = [0, 0, 0]; q[x] = k; const at = (i, j) => { const p = [...c]; p[x] += k * b[x]; p[u] += i * b[u]; p[w] += j * b[w]; return p; }; K.quad(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1), q, col, g, s); } },
      done: () => d.subarray(0, n),
    };
    return K;
  }
  // A smaller grid by averaging, so that a plate at the back costs less.
  function pooled(v, R, C, most) { if (R <= most && C <= most) return [v, R, C]; const r2 = Math.min(R, most), c2 = Math.min(C, most), o = new Array(r2 * c2).fill(0); for (let r = 0; r < r2; r++) for (let c = 0; c < c2; c++) { let s = 0, k = 0; for (let y = Math.floor(r * R / r2); y < Math.max(Math.floor(r * R / r2) + 1, Math.floor((r + 1) * R / r2)); y++) for (let x = Math.floor(c * C / c2); x < Math.max(Math.floor(c * C / c2) + 1, Math.floor((c + 1) * C / c2)); x++) { s += v[y * C + x] || 0; k++; } o[r * c2 + c] = s / k; } return [o, r2, c2]; }
  // A picture (or a map of features) as raised tiles in a steel frame.
  function* netPlate(K, n, s, most) {
    const [x, y, z] = n.p, w = n.b[0], h = n.b[1]; K.frame(x, y, z, w * 1.07, h * 1.07, Math.min(w, h) * 0.035, STEEL, 0.05, s - 0.1); K.slab([x, y, z - 0.008], [w * 1.03, h * 1.03, 0.004], [0.06, 0.085, 0.14], -1, s);
    if (!n.g || !n.v) return; const [v, R, C] = pooled(n.v, n.g[0], n.g[1], most), m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9), cw = w / C, ch = h / R, deep = Math.min(0.05, w * 0.3);
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) { if (!(c & 7)) yield; const t = v[r * C + c] / m, a = Math.abs(t); for (const f of [1, -1]) K.cell(x - w + (2 * c + 1) * cw, y + h - (2 * r + 1) * ch, f > 0 ? z - 0.003 : z - 0.013, cw * 0.93, ch * 0.93, f * (0.004 + deep * a), signed(t), 0.05 + 0.45 * a, s + 0.45 * (c + 0.4 * r) / (C + R)); }
  }
  // A layer that remembers: a strand per hidden number, running through time, and the loop it comes back by.
  function* netMemory(K, n, s) {
    const [x, y, z] = n.p, w = n.b[0], h = Math.max(n.b[1], w * 0.9), [v, T, H] = pooled(n.v, n.g[0], n.g[1], 14), m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9);
    K.frame(x, y, z, w * 1.08, h * 1.1, w * 0.035, STEEL, 0.05, s - 0.1);
    for (let k = 0; k < H; k++) { const P = [], c = []; for (let t = 0; t < T; t++) { const q = v[t * H + k] / m; P.push([x - w + 2 * w * (t + 0.5) / T, y + h - (2 * k + 1) * h / H + q * h / H * 0.9, z + 0.012 + 0.03 * Math.abs(q)]); c.push(signed(q)); } if (P.length > 1) K.tube(P, h / H * 0.2, AMBER, 0.12, s, s + 0.6, 5, c); yield; }
    const loop = []; for (let i = 0; i <= 22; i++) { const a = -0.35 + i / 22 * (Math.PI + 0.7); loop.push([x + Math.cos(a) * w * 0.8, y + h * 1.1 + 0.02 + Math.sin(a) * w * 0.55, z]); } K.tube(loop, w * 0.05, MINT, 0.2, s, s + 0.6, 8);
    const e = loop[22], d = norm(sub(e, loop[21])); for (let i = 0; i < 4; i++) K.tube([e.map((q, j) => q + d[j] * i * w * 0.05), e.map((q, j) => q + d[j] * (i + 1) * w * 0.05)], w * 0.12 * (1 - i / 4), MINT, 0.2, s + 0.6, s + 0.6, 8);
  }
  // One number: a lens in a socket, pushed out as far as the number is large.
  function netNeuron(K, n, t, s) {
    const r = n.r, a = Math.abs(t), col = signed(t); K.turn(n.p, 2, [[r * 0.62, -r * 0.7, 0], [r, -r * 0.55, 0], [r, r * 0.1, 0], [r * 0.86, r * 0.25, 0], [r * 0.7, r * 0.12, 0]], 0, STEEL, 0.04, s - 0.1, 12);
    K.turn(n.p, 2, [[r * 0.64, 0, 0], [r * 0.64, r * 0.1, 1], [r * 0.56, r * 0.3, 1], [r * 0.36, r * 0.46, 1], [0.0001, r * 0.54, 1]], r * 1.5 * a, col, 0.06 + 0.5 * a, s, 12);
    // The same lens at the back, so the number is read from behind too.
    K.turn(n.p, 2, [[r * 0.64, -r * 0.7, 0], [r * 0.64, -r * 0.8, 1], [r * 0.36, -r * 1.1, 1], [0.0001, -r * 1.2, 1]], -r * 1.5 * a, col, 0.06 + 0.5 * a, s, 10);
  }
  const netCurve = (a, b, bend = 0.5, m = 8) => { const P = []; for (let i = 0; i <= m; i++) { const t = i / m, u = t * t * (3 - 2 * t), e = t + (u - t) * bend; P.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * e]); } return P; };
  function netBuild() {
    const N = [...S.nodes.values()].filter((n) => !n.local), byStage = new Map(), into = [], out = [], K = netKit(), W = netKit(true), steps = [];
    for (const n of N) { const m = /^([CU])(\d+)\.(\d+)$/.exec(n.id); if (m) { const i = +m[2]; if (!byStage.has(i)) byStage.set(i, []); byStage.get(i).push(n); } else if (/^I\d+$/.test(n.id)) into.push(n); else if (/^K\d+$/.test(n.id)) out.push(n); }
    const ids = [...byStage.keys()].sort((a, b) => a - b), shown = (n) => !S.isolate || S.isolate.has(n.id); net.n = ids.length; net.stages = ids.map((i) => { const L = byStage.get(i), n = L.find((q) => q.l) || L[0], d = String(n.d || '').split(' · '); let top = 0; for (const q of L) for (const x of q.v || []) if (Math.abs(x) > Math.abs(top)) top = x; return { say: d[0], op: d[1] || '', name: n.l || d[1] || '', top, x: n.p[0] }; });
    net.words = into.length > 1 || (into[0] && !into[0].v) ? into.map((n, i) => (i && into.every((q) => (q.l || '').length <= 1) && Math.abs(n.p[1] - into[i - 1].p[1]) > 1e-3 ? ' ' : '') + (n.l === '␣' ? ' ' : n.l)).join(into.every((n) => (n.l || '').length <= 1) ? '' : ' ').replace(/\s+/g, ' ') : ''; net.best = out[0] || null; net.b = modelBox(); net.wordsAt = into.length > 1 ? [into.reduce((a, n) => a + n.p[0], 0) / into.length, Math.max(...into.map((n) => n.p[1] + (n.b ? n.b[1] : 0))) + 0.13, 0.05] : null;
    // What goes in.
    steps.push(function* () { for (const n of into.filter(shown)) if (n.k === 'panel' && n.g) yield* netPlate(K, n, -0.8, 28); else if (n.k === 'panel') { const m = n.v.reduce((a, q) => Math.max(a, Math.abs(q)), 1e-9), P = n.v.map((q, i) => [n.p[0] - n.b[0] + 2 * n.b[0] * i / Math.max(1, n.v.length - 1), n.p[1] + q / m * n.b[1] * 0.85, n.p[2] + 0.02]); K.frame(...n.p, n.b[0] * 1.08, n.b[1] * 1.12, 0.007, STEEL, 0.05, -0.9); if (P.length > 1) K.tube(P, 0.008, AMBER, 0.25, -0.8, -0.1, 8, n.v.map((q) => signed(q / m))); } else K.cell(n.p[0], n.p[1], n.p[2] - n.b[2], n.b[0], n.b[1], n.b[2] * 2, [0.05, 0.50, 0.62], 0.12, -0.8 + 0.6 * into.indexOf(n) / into.length); });
    ids.forEach((i, s) => steps.push(function* () {
      const L = byStage.get(i).filter(shown), U = L.filter((n) => n.id[0] === 'U'), C = L.filter((n) => n.id[0] === 'C').sort((a, b) => b.p[2] - a.p[2]);
      if (U.length) {
        const m = U.reduce((a, n) => Math.max(a, Math.abs(n.v[0])), 1e-9), y0 = Math.min(...U.map((n) => n.p[1])), y1 = Math.max(...U.map((n) => n.p[1])), x0 = Math.min(...U.map((n) => n.p[0])), x1 = Math.max(...U.map((n) => n.p[0])), gap = U.length > 1 ? Math.min(...U.slice(1, 40).map((n) => len(sub(n.p, U[0].p)))) : 0.08, r = Math.min(0.045, gap * 0.44);
        for (const n of U) { netNeuron(K, { p: n.p, r }, n.v[0] / m, s + 0.4 * (y1 - n.p[1]) / Math.max(0.01, y1 - y0)); yield; } K.frame((x0 + x1) / 2, (y0 + y1) / 2, -r * 0.8, (x1 - x0) / 2 + r * 1.7, (y1 - y0) / 2 + r * 1.7, r * 0.16, STEEL, 0.05, s - 0.1);
      } else if (/^(LSTM|GRU|RNN)$/.test((net.stages[s] || {}).op) && C[0] && C[0].g && C[0].g[0] > 1) yield* netMemory(K, C[0], s); else for (const [k, n] of C.slice(0, 5).entries()) yield* netPlate(K, n, s + k * 0.06, k ? 10 : 18);
    }));
    // The threads: every one ends at two real parts and is as thick as both are strong.
    steps.push(function* () {
      const plugged = new Set(), plug = (n, p, s) => { const k = n.id + (p[0] > n.p[0] ? '>' : '<'); if (n.id[0] === 'U' || plugged.has(k)) return; plugged.add(k); const q = 0.017; K.turn(p, 2, [[0.0001, -q, 0], [q * 0.7, -q * 0.7, 0], [q, 0, 0], [q * 0.7, q * 0.7, 0], [0.0001, q, 0]], 0, [0.80, 0.84, 0.95], 0.12, s, 10); };
      const E = new Map(); for (const e of S.edges.values()) { const m = /^w(\d+)\./.exec(e.id); if (m) { if (!E.has(+m[1])) E.set(+m[1], []); E.get(+m[1]).push(e); } }
      for (const [i, L] of E) for (const e of L.sort((a, b) => b.w - a.w).slice(0, 20)) { const a = S.nodes.get(e.a), b = S.nodes.get(e.b); if (!a || !b || !shown(a) || !shown(b)) continue; const A = [a.p[0] + (a.b ? a.b[0] * (a.id[0] === 'I' && !a.g ? 0.98 : 1.07) : 0), a.p[1], a.p[2]], B = [b.p[0] - (b.id[0] === 'K' ? b.b[0] - 0.004 : b.b ? b.b[0] * 1.07 : 0), b.p[1], b.p[2]]; plug(a, A, i - 0.75); plug(b, B, i - 0.05); const v0 = a.id[0] === 'U' && a.v ? a.v[0] : 0; W.tube(netCurve(A, B, 0.5, 14), 0.0028 + 0.0042 * e.w, v0 ? mix3((v0 < 0 ? COOL : WARM)[2], (v0 < 0 ? COOL : WARM)[3], e.w) : [0.66, 0.70, 0.94], e.w, i - 0.75, i - 0.05, 8); yield; }
      // Between two picture layers: the patch that one tile of the next layer looks at.
      for (let s = 1; s < ids.length; s++) { const a = (byStage.get(ids[s - 1]) || []).find((n) => n.id[0] === 'C' && n.g && n.l), b = (byStage.get(ids[s]) || []).find((n) => n.id[0] === 'C' && n.g && n.l); if (!a || !b || !shown(a) || !shown(b) || net.stages[s].op !== 'Conv') continue; const t = [b.p[0] - b.b[0] * 0.3, b.p[1] + b.b[1] * 0.25, b.p[2] + 0.05], q = 0.24; for (const [x, y] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) W.tube([[a.p[0] + a.b[0] * (0.2 + q * x), a.p[1] + a.b[1] * (0.25 + q * y), a.p[2] + 0.055], t], 0.005, [0.80, 0.84, 1], 0.5, s - 0.8, s - 0.05, 8); K.frame(a.p[0] + a.b[0] * 0.2, a.p[1] + a.b[1] * 0.25, a.p[2] + 0.055, a.b[0] * q, a.b[1] * q, 0.0022, [0.95, 0.95, 1], 0.2, s - 0.8); yield; }
      // The answer: how likely each one is, as a bar in its groove.
      const k = ids.length; for (const n of out) { const x = n.p[0] - n.b[0], best = n === out[0], r = 0.026, L = 2 * n.b[0]; K.tube([[x, n.p[1], n.p[2]], [x + 0.36, n.p[1], n.p[2]]], r * 0.45, [0.09, 0.13, 0.21], -1, k, k, 8); const P = []; for (let i = 0; i <= 10; i++) P.push([x + L * i / 10, n.p[1], n.p[2]]); K.tube(P, r, best ? GOLD : [0.38, 0.46, 0.66], best ? 0.3 : 0.06, k, k + 0.9, 12); yield; }
      // What it all stands on, with a light that follows the signal.
      const b = net.b, y = b.lo - 0.09, c = b.c || [0, 0, 0]; let x0 = 1e9, x1 = -1e9; for (const n of N) if (n.p && n.k !== 'label' && !/^P\./.test(n.id)) { const e = n.b ? n.b[0] : n.s || 0; x0 = Math.min(x0, n.p[0] - e); x1 = Math.max(x1, n.p[0] + e); } x1 = Math.max(x1, out[0] ? out[0].p[0] - out[0].b[0] + 0.38 : x1); x0 -= 0.1; x1 += 0.1;
      K.slab([(x0 + x1) / 2, y, c[2]], [(x1 - x0) / 2, 0.022, 0.30], [0.05, 0.075, 0.13], -1, -2); K.slab([(x0 + x1) / 2, y + 0.026, c[2]], [(x1 - x0) / 2 - 0.03, 0.004, 0.27], [0.08, 0.12, 0.20], -1, -2); const P = []; for (let i = 0; i <= 40; i++) P.push([x0 + (x1 - x0) * i / 40, y + 0.024, c[2] + 0.30]); K.tube(P, 0.006, [0.46, 0.66, 0.86], 0.3, -1, k + 0.6, 6);
    });
    return { K, W, steps };
  }
  // A network of who knows whom: a counter for each member on every floor, joined by who it is told by.
  function graphBuild() {
    const K = netKit(), W = netKit(true), G = [...S.nodes.values()].filter((n) => /^n\d+(\.\d+)?$/.test(n.id)), F = [...S.nodes.values()].filter((n) => /^L\d+$/.test(n.id)); net.stages = F.map((n) => ({ say: T('Each one listens to its neighbours'), op: n.l || '', top: null, x: n.p[0], y: n.p[1] })); net.n = F.length; net.best = null; { const t = / — ([^·(]+).*?\((\d+ [^·)]+)/.exec(S.title || ''); net.words = t ? t[1].trim() + ' · ' + t[2].trim() : ''; } net.b = modelBox(); const floor = (n) => { const m = /\.(\d+)$/.exec(n.id); return m ? +m[1] : -1; };
    return { K, W, steps: [function* () { for (const n of G) { const r = n.s * 1.35, s = floor(n) - 0.05, c = calm(hex(n.c)); K.turn([n.p[0], n.p[1], n.p[2]], 1, Array.from({ length: 9 }, (_, i) => { const a = Math.PI * (i / 8 - 0.5); return [Math.max(0.0001, r * Math.cos(a)), r * Math.sin(a), 1]; }), r, c, 0.14, s, 14); yield; } },
      function* () { for (const e of S.edges.values()) { const a = S.nodes.get(e.a), b = S.nodes.get(e.b); if (!a || !b) continue; if (/^e\d/.test(e.id)) { W.tube([a.p, b.p], 0.010, [0.70, 0.76, 0.98], 0.75, -0.9, -0.2, 8); } else if (/^u\d/.test(e.id)) { const s = floor(b); W.tube(netCurve(a.p, b.p, 0, 14).map((p, i) => { const t = i / 14, u = t * t * (3 - 2 * t); return [a.p[0] + (b.p[0] - a.p[0]) * t, a.p[1] + (b.p[1] - a.p[1]) * u, a.p[2] + (b.p[2] - a.p[2]) * u - 0.12 * Math.sin(Math.PI * t)]; }), 0.004, calm(hex(e.c)), 0.6, s - 0.85, s - 0.1, 8); } yield; } },
      function* () { for (const n of F) if (n.b) { const [x, y, z] = n.p, w = n.b[0], h = n.b[1], P = [[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1], [-1, 1]].map(([p, q]) => [x + p * w, y + q * h, z]); K.tube(P, 0.006, STEEL, 0.1, floorOf(n) - 0.4, floorOf(n), 6); } }] };
  }
  const floorOf = (n) => +n.id.slice(1);
  const netOn = () => (rich.kind === 'network' || rich.kind === 'graph') && !inLobby();
  // The finished shapes go to the graphics chip in pieces of half a megabyte, into buffers of
  // their own: what is on show stays until all of the new is there.
  function* netUpload(d) {
    const vao = gl.createVertexArray(), b = gl.createBuffer(), part = 1 << 17; gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, d.byteLength, gl.STATIC_DRAW);
    for (let i = 0; i < d.length; i += part) { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferSubData(gl.ARRAY_BUFFER, i * 4, d, i, Math.min(part, d.length - i)); yield true; }
    gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, b); for (const [l, z, o] of [[0, 3, 0], [1, 3, 12], [2, 4, 24], [3, 4, 40]]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, z, gl.FLOAT, false, 56, o); } gl.bindVertexArray(null);
    return { vao, b, n: d.length / 14 };
  }
  function* netWork(job) {
    for (const f of job.steps) { yield* f(); yield; }
    const made = { mesh: yield* netUpload(job.K.done()), threads: yield* netUpload(job.W.done()) };
    for (const at of ['mesh', 'threads']) { if (net[at]) { gl.deleteVertexArray(net[at].vao); gl.deleteBuffer(net[at].b); } net[at] = made[at]; }
  }
  // Built a few milliseconds a frame, so the view never stops for it.
  function netStep(now) {
    const dt = Math.min(0.1, Math.max(0, (now - net.last) / 1000)); net.last = now;
    let k = rich.kind + S.state.model + S.nodes.size; let h = 0; for (const n of S.nodes.values()) if (!n.local && n.v) { h = (h * 31 + n.v.length + Math.round((n.v[0] || 0) * 1e4) + Math.round((n.v[n.v.length >> 1] || 0) * 1e4)) | 0; } k += ':' + h + (S.isolate ? S.only || S.isolate.size : '');
    if (k !== net.want) { net.want = k; net.wantAt = now; }
    if (net.want !== net.key && now - net.wantAt > 120) { net.key = net.want; net.job = netWork(rich.kind === 'graph' ? graphBuild() : netBuild()); }
    if (net.job) {
      const until = now + (S.session ? 2.5 : 8); let r; do r = net.job.next(); while (!r.done && !r.value && performance.now() < until);
      if (!r.done) { S.dirty = true; return; }
      net.job = null; net.front = -1; net.doneAt = 0; S.play = true;
    }
    const end = net.n + 1.4; if (net.front < end) { if (S.play && (!S.menuOpen || S.vtab === 'draw' || S.vtab === 'nums')) net.front += dt * (journey.on ? 0 : 0.6) * (S.speed || 1); if (net.front >= end) net.doneAt = now; S.dirty = true; } else if (!S.session) S.dirty = true;
  }
  function drawNet(proj, view, model, fog, eye, tone, time) {
    if (!(rich.kind === 'network' || rich.kind === 'graph')) return; const now = performance.now(); if (now - net.last > 3) netStep(now); if (!net.mesh || !net.mesh.n || net.job && net.front < 0) return;
    const u = netProg.u; gl.useProgram(netProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, model); gl.uniform4fv(u.uFog, fog); gl.uniform3fv(u.uEye, eye); gl.uniform1f(u.uTone, tone); gl.uniform1f(u.uTime, time); gl.uniform1f(u.uFront, net.front); gl.uniform1f(u.uCount, net.n + 2); gl.uniform1f(u.uIdle, 0); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    gl.bindVertexArray(net.mesh.vao); gl.drawArrays(gl.TRIANGLES, 0, net.mesh.n); gl.useProgram(meshProg.p);
  }
  function drawThreads(proj, view, model, fog, eye, time) {
    if (!(rich.kind === 'network' || rich.kind === 'graph') || !net.threads || !net.threads.n || net.job && net.front < 0) return;
    const u = threadProg.u; gl.useProgram(threadProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, model); gl.uniform4fv(u.uFog, fog); gl.uniform3fv(u.uEye, eye); gl.uniform1f(u.uTime, time); gl.uniform1f(u.uFront, net.front); gl.uniform1f(u.uIdle, 0); gl.uniform1f(u.uInk, S.lightTheme ? 1 : 0); gl.uniform1f(u.uCap, S.session ? 0.002 : 0);
    if (S.session) gl.depthMask(false); else gl.disable(gl.BLEND); gl.bindVertexArray(net.threads.vao); gl.drawArrays(gl.TRIANGLES, 0, net.threads.n); gl.enable(gl.BLEND); gl.depthMask(true);
  }
  const netAt = () => Math.max(-1, Math.min(net.n, Math.floor(net.front + 0.15)));
  // What is happening at the place the signal has reached, with its number running up.
  function drawNetSay(proj, view) {
    if (!netOn() || S.mode === '2d' || inside.on || S.menuOpen || journey.on || !net.b || !net.stages.length || net.front < -0.95) return; const now = performance.now(), i = netAt(), b = net.b, c = b.c || [0, 0, 0], done = i >= net.n;
    if (now - net.sayAt > 90 || net.sayI !== i) {
      net.sayAt = now; net.sayI = i; const t = Math.max(0, Math.min(1, (net.front + 0.15 - i) * 1.3)), up = t * t * (3 - 2 * t);
      if (i < 0) net.say = [T('What goes in'), net.words || '●']; else if (done) { const p = net.best && (net.best.v || [0])[0]; net.say = net.best ? [T('Answer'), String(net.best.l || '').replace(/\s*\d+%$/, '') + '   ' + Math.round(100 * p * up) + '%'] : S.state.kind && net.stages.some((s) => s.op === 'ConvTranspose') ? [T('Answer'), T('The picture, drawn again')] : ((r, z) => (r ? [T('Answer'), r[0].trim()] : [z.say, net.n + ' / ' + net.n + '   ' + (z.name || z.op)]))(/[^·(]*\d+\/\d+/.exec(S.title || ''), net.stages[net.n - 1]); } else { const s = net.stages[i]; net.say = [s.say, (i + 1) + ' / ' + net.n + '   ' + (s.name || s.op) + (s.top == null ? '' : '   ' + (s.top * up).toFixed(2))]; }
    }
    if (net.words && net.wordsAt && rich.kind === 'network') drawTag(proj, view, 'netin', T('What goes in'), net.words, '#5fd6c8', net.wordsAt, 0.05);
    if (S.session && !inside.on) return;   // the card beside it says it
    drawTag(proj, view, 'net', net.say[0], net.say[1], done ? '#ffd479' : '#7de3ff', [c[0], b.hi + (rich.kind === 'graph' ? 0.42 : 0.2) / place.scale, c[2]], 0.085);
  }
  // What each colour stands for, on a small card beside the thing itself.
  const css = (c) => 'rgb(' + c.map((v) => Math.round(255 * Math.max(0, Math.min(1, v)))).join(',') + ')';
  const hotColour = () => { for (const n of S.nodes.values()) if (n.k === 'unit' && !n.local && n.c !== rich.base) return atWork(n); return [0.08, 0.88, 1.0]; };
  function keyRows() {
    if (rich.kind === 'network') return [[WARM.slice(1).map(css).join('|'), T('Above zero: the brighter, the stronger')], [COOL.slice(1).map(css).join('|'), T('Below zero')], ['#ffffff', T('The signal on its way')], [css(GOLD), T('The most likely answer')]];
    if (rich.kind === 'graph') return [[[...new Set([...S.nodes.values()].filter((n) => /^n\d+$/.test(n.id) && n.c !== '#ff4646').map((n) => css(calm(hex(n.c)))))].slice(0, 5).join('|'), T('Same colour: same group')], [css(calm(hex('#ff4646'))), T('Wrong answer')], ['#ffffff', T('The signal on its way')]];
    if (rich.kind === 'molecule') return [[TIDE.map(css).join('|'), T('From the start of the chain to its end')], ['#909090', T('Carbon')], [css(calm(hex('#ff3030'))), T('Oxygen')], [css(calm(hex('#3a62ff'))), T('Nitrogen')], ['#ffd479', T('The strongest contacts')], ['#8fc4e8,#e8d9a0', T('The ground: what changing each amino acid does')]];
    if (rich.kind === 'algorithm') return [[css(TIDE[0]), T('Small value')], [css(TIDE[4]), T('Large value')], [css(hotColour()), T('Being worked on now')]];
    if (rich.kind === 'life') { const c = {}; for (const n of S.nodes.values()) if (n.k === 'base' && /^[ACGTU]$/.test(n.l || '')) c[n.l] = css(calm(hex(n.c))); return Object.keys(c).length ? [...Object.keys(c).sort().map((k) => [c[k], { A: T('A: adenine'), C: T('C: cytosine'), G: T('G: guanine'), T: T('T: thymine'), U: T('U: uracil, in RNA') }[k]])] : null; }
    if (rich.kind === 'data') return null;   // its signs and boards say it
    if (hall.on) return [['#96beff', T('Your words')], ['#ffd479', T('The words the model writes')], ['#59b8ff,#b88fff', T('Brighter: working harder here')]];
    return null;
  }
  const keyCard = { cv: null, tex: null, key: '', h: 1 };
  function drawKey(proj, view) {
    const h = S.lastHeadPose; if (!h || inLobby() || S.mode === '2d' || inside.on || S.menuOpen || journey.on || focus.stack.length || !S.nodes.size) return; const rows = keyRows(); if (!rows) return;
    if (!keyCard.cv) { keyCard.cv = document.createElement('canvas'); keyCard.cv.width = 768; keyCard.cv.height = 512; keyCard.tex = gl.createTexture(); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, keyCard.tex); const key = JSON.stringify(rows);
    if (key !== keyCard.key) {
      keyCard.key = key; const c = keyCard.cv.getContext('2d'), title = T('What the colours mean'), rtl = /[\u0590-\u08ff]/.test(title), H = 92 + rows.length * 66; c.clearRect(0, 0, 768, 512); c.beginPath(); c.roundRect(4, 4, 760, H, 26); c.fillStyle = 'rgba(12,20,38,0.88)'; c.fill(); c.strokeStyle = 'rgba(140,180,235,0.45)'; c.lineWidth = 3; c.stroke();
      c.textBaseline = 'middle'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = rtl ? 'right' : 'left'; const X = (x) => (rtl ? 768 - x : x); c.font = '700 34px system-ui, sans-serif'; c.fillStyle = '#ffd479'; c.fillText(title, X(32), 48, 700);
      rows.forEach(([col, text], i) => { const y = 112 + i * 66, L = col.split(/[|]|,(?=#)/), x = rtl ? 768 - 32 - 72 : 32; let f = L[0]; if (L.length > 1) { f = c.createLinearGradient(x, 0, x + 72, 0); L.forEach((q, k) => f.addColorStop(k / (L.length - 1), q)); } c.fillStyle = f; c.beginPath(); c.roundRect(x, y - 19, 72, 38, 12); c.fill(); c.fillStyle = '#eef4ff'; c.font = '600 31px system-ui, sans-serif'; c.fillText(text, X(124), y, 616); });
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, keyCard.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    // To the left of the thing as you see it, turned to you.
    const m = toModel(); if (!m) return; const s = [m.dir[2], 0, -m.dir[0]], away = Math.max(0.7, m.far), q = away * 0.15, b = modelBox(), top = place.pos[1] + b.hi * place.scale, wide = m.r > 0.6 * away || rich.kind === 'network';
    // Beside a narrow thing; over the near end of one that fills the view.
    const far = wide ? m.r * (rich.kind === 'algorithm' ? 0.98 : 0.72) : m.r + q * 1.5 + 0.08, p = [m.c[0] + s[0] * far, wide ? Math.min(h.p[1] + 0.9 * away, Math.max(h.p[1] + 0.1, top + q * 0.7 + (net.wordsAt && rich.kind === 'network' ? 0.16 : 0))) : h.p[1] + 0.05, m.c[2] + s[2] * far], f = norm([h.p[0] - p[0], 0, h.p[2] - p[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, p); gl.uniform3fv(quadProg.u.uU, [f[2] * q * 1.5, 0, -f[0] * q * 1.5]); gl.uniform3fv(quadProg.u.uV, [0, q, 0]); gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
