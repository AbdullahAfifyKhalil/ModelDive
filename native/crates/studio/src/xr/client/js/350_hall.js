  // ------------------------------------------------------------------------------------------
  // Round seven: the hall. A text model's Live scene is laid out by the page as a place you stand
  // in, not a tower you look at: every token's residual stream is a column on a ring around you,
  // every layer a floor of that ring, the heads a core in the middle with the attention they
  // carried running through them (source column, one floor down → head → the column being
  // written), the residual and MLP channels of the token on stage as spectral discs on each
  // floor, the KV cache behind each column, the weights of the chosen layer as terrain on the
  // ground. The app still sends the same nodes (ids are the contract: `t`, `st`, `L`, `H`, `R`,
  // `F`, `KVs`, `N`, `LT`, `W`, `P.`); only where they stand and how they are drawn is decided
  // here, so selection, grab, isolate, rules and interventions work on them unchanged.
  // At the headset's 30× "inside" scale the ring is 30 m across and a floor is ~3.4 m high.

  const TAU = Math.PI * 2;
  const ROOMS = ['Live', 'Live network', 'Probes', 'Concept search', 'Neuron biographies', 'Model MRI', 'Thought timeline', 'Loss landscape', 'Time machine', 'Train', 'How it learns', 'Datasets 3-D', 'Data prep', 'Mindbreaker', 'Edit', 'Convert', 'Compare', 'Calibration', 'Benchmark', 'Fingerprint', 'Memorisation & privacy', 'See', 'Listen', 'Recordings'];
  const hall = { on: false, R: 1, step: 0.11, y0: 0.12, layers: 0, top: 3, ang: new Map(), stage: -1, stageAng: 0, waveAt: -1e9, lastKey: '', wall: false, flat: store.get('modeldive.flat') === '1', fitKey: '', flow: true };
  hall.Y = (s) => hall.y0 + s * hall.step;
  const hallP = (a, r, y) => [r * Math.cos(a), y, r * Math.sin(a)];
  const WALL = ['P.logits', 'P.lens', 'P.attention', 'P.heads', 'P.dla', 'P.headout', 'P.norms', 'P.focus', 'P.neurons', 'P.neuron', 'P.hist', 'P.histf', 'P.topn', 'P.grad', 'P.quant', 'P.compare'];

  function hallLayout() {
    const on = !hall.flat && S.source === 'Live' && (S.family === 'text' || S.family === 'recurrent') && S.nodes.has('L0');
    if (hall.on && !on) for (const n of S.nodes.values()) if (n.p0) { n.p = n.p0.slice(); n.b = n.b0 ? n.b0.slice() : n.b; n.s = n.s0; n.ring = n.polar = n.arc = n.lp = undefined; n.hid = false; }
    hall.on = on;
    if (!on) return;
    let L = 0; while (S.nodes.has('L' + L)) L++;
    hall.layers = L;
    const step = hall.step = Math.max(0.03, Math.min(0.12, 2.2 / Math.max(1, L))), R = hall.R, Y = hall.Y;
    hall.top = Y(L);
    // How much the residual stream grew in each layer (of the token on stage), 0…1 of the largest.
    { const pn = S.nodes.get('P.norms'); hall.grow = null; if (pn && pn.v && pn.v.length > L) { const g = []; let m = 1e-9; for (let l = 0; l < L; l++) { g.push(Math.abs(pn.v[l + 1] - pn.v[l])); m = Math.max(m, g[l]); } hall.grow = g.map((x) => Math.sqrt(x / m)); } }
    const toks = [], hc = new Map(); let nw = 0, streamTok = -1;
    for (const n of S.nodes.values()) {
      let m;
      if (n.k === 'token' && (m = /^t(\d+)$/.exec(n.id))) toks.push(+m[1]);
      else if (n.k === 'head' && (m = /^H(\d+)\.(\d+)$/.exec(n.id))) hc.set(+m[1], Math.max(hc.get(+m[1]) || 0, +m[2] + 1));
      else if (n.k === 'terrain') nw++;
      else if (n.k === 'stream' && (m = /^st(\d+)\.0$/.exec(n.id))) streamTok = Math.max(streamTok, +m[1]);
    }
    toks.sort((a, b) => a - b);
    const gap = 0.95, span = TAU - gap, nt = toks.length;
    hall.ang.clear();
    toks.forEach((i, k) => hall.ang.set(i, Math.PI / 2 + gap / 2 + span * (nt > 1 ? k / (nt - 1) : 0.5)));
    const st = S.state.token;
    hall.stage = st != null && hall.ang.has(st) ? st : streamTok >= 0 ? streamTok : nt ? toks[nt - 1] : -1;
    const sa = hall.stageAng = hall.ang.has(hall.stage) ? hall.ang.get(hall.stage) : Math.PI / 2 - gap / 2;
    // A new token on stage: the wave climbs the hall.
    const key = hall.stage + '/' + nt;
    if (key !== hall.lastKey) { hall.lastKey = key; hall.waveAt = performance.now(); }
    let wi = 0;
    for (const n of S.nodes.values()) {
      const id = n.id; let m;
      if (!n.p0) { n.p0 = n.p.slice(); n.b0 = n.b ? n.b.slice() : null; n.s0 = n.s; }
      n.hid = false;
      if (n.k === 'token' && (m = /^t(\d+)$/.exec(id))) {
        const a = hall.ang.get(+m[1]), k = toks.indexOf(+m[1]);
        n.p = hallP(a, R, Y(0) - 0.07); n.lp = hallP(a, R + 0.07 + 0.05 * (k % 3), Y(0) - 0.12 - 0.035 * (k % 3));
      } else if (n.k === 'stream' && (m = /^st(\d+)\.(\d+)$/.exec(id))) {
        const a = hall.ang.get(+m[1]);
        if (a === undefined) { n.hid = true; continue; }
        n.p = hallP(a, R, Y(+m[2])); n.s = n.s0 * 0.75;
      } else if (n.k === 'layer' && (m = /^L(\d+)$/.exec(id))) {
        const l = +m[1];
        const grow = hall.grow && hall.grow[l] != null ? hall.grow[l] : 0.3, ro = R * (1.02 + 0.09 * grow);
        n.p = [0, Y(l + 1), 0]; n.ring = [R * 0.975, ro]; n.b = [ro, step * 0.03, ro];
        n.lp = hallP(sa - 0.17, R + 0.22, Y(l + 1));
      } else if (id === 'embed') {
        n.p = [0, Y(0), 0]; n.ring = [R * 0.975, R * 1.045]; n.b = [R * 1.045, step * 0.05, R * 1.045]; n.lp = hallP(sa - 0.17, R + 0.22, Y(0));
      } else if (n.k === 'head' && (m = /^H(\d+)\.(\d+)$/.exec(id))) {
        const l = +m[1], h = +m[2], hn = hc.get(l) || 1;
        n.p = hallP(h / hn * TAU + l * 0.21, 0.2, Y(l) + step * 0.5); n.s = Math.min(n.s0 * 0.95, step * 0.16);
      } else if (n.k === 'field' && (m = /^R(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1) + step * 0.06, 0]; n.polar = [0.36, 0.6]; n.ring = n.polar; n.b = [0.6, step * 0.2, 0.6];
      } else if (n.k === 'field' && (m = /^F(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1) - step * 0.3, 0]; n.polar = [0.66, 0.84]; n.ring = n.polar; n.b = [0.84, step * 0.16, 0.84];
      } else if (n.k === 'field' && (m = /^KVs(\d+)$/.exec(id))) {
        n.p = [0, Y(+m[1] + 1), 0]; n.arc = R * 1.15; n.ring = [R * 1.13, R * 1.17]; n.b = [R * 1.17, step * 0.3, R * 1.17];
      } else if (n.k === 'field' && (m = /^([KV])r(\d+)$/.exec(id))) {
        const r = m[1] === 'K' ? 0.885 : 0.905;
        n.p = [0, Y(+m[2]) + step * 0.5, 0]; n.polar = [r, r + 0.012]; n.ring = n.polar; n.b = [r, step * 0.2, r];
      } else if (n.k === 'kv') {
        n.hid = true;
      } else if (n.k === 'neuron' && (m = /^N(\d+)\.(\d+)$/.exec(id))) {
        n.p = hallP(+m[2] * 2.399963, 0.72 + 0.05 * ((+m[2] * 0.6180339) % 1), Y(+m[1]) + step * 0.7);
      } else if (n.k === 'panel' && (m = /^LT(\d+)$/.exec(id))) {
        n.p = hallP(sa + 0.13, R + 0.2, Y(+m[1])); n.b = [0.026, 0.02, 0.004];
      } else if (n.k === 'terrain') {
        const a = wi++ / Math.max(1, nw) * TAU;
        n.p = hallP(a, 0.56, Y(0) - 0.16); n.b = [0.17, 0.07, 0.17]; n.lp = [n.p[0], n.p[1] + 0.12, n.p[2]];
      } else if (n.k === 'panel' && id.startsWith('P.')) {
        const k = Math.max(0, WALL.indexOf(id)), side = k % 2 ? 1 : -1, row = Math.floor(k / 2);
        n.p = [side * (R + 0.85), 0.34 + row * 0.4, 0.75]; n.b = [0.24, 0.18, 0.004];
      } else if (n.k === 'expert' && (m = /^E(\d+)\.(\d+)$/.exec(id))) {
        n.p = hallP(+m[2] * 2.399963, 0.5, Y(+m[1]) + step * 0.5);
      } else if (n.k === 'panel' && (m = /^M(\d+)$/.exec(id))) {
        n.p = hallP(sa + 0.5, R + 0.5, Y(+m[1] + 1)); n.b = [0.14, 0.05, 0.004];
      } else if ((n.k === 'char' || n.k === 'merge') && n.v && (m = /^(?:ch|mg)(\d+)\./.exec(id))) {
        const a = hall.ang.get(+m[1]); if (a === undefined) { n.hid = true; continue; }
        const lvl = n.v[1], pitch = Math.min(0.14, (TAU - 0.95) / Math.max(8, nt));
        n.p = hallP(a + (n.v[0] - 0.5) * pitch * 0.9, R + 0.13 + 0.46 * Math.exp(-lvl * 0.5), Y(0) - 0.12 + lvl * 0.01); n.s = n.k === 'char' ? 0.0045 : 0.0055;
        n.lp = [n.p[0], n.p[1] + 0.022, n.p[2]];
      } else if ((n.k === 'estar' || n.k === 'nbr' || n.k === 'traj') && n.v && n.v.length === 3) {
        n.p = galP(n.v); n.s = n.k === 'estar' ? 0.014 : n.k === 'nbr' ? 0.011 : 0.008; n.lp = [n.p[0], n.p[1] + 0.035, n.p[2]];
      } else if (n.k === 'cloud') {
        n.hid = true;
      } else if (n.k === 'star') {
        if (S.nodes.has('EMB')) { n.hid = true; continue; }
        const d = n.p0, l = len(d) || 1; n.p = [d[0] / l * (2.4 + l * 1.4), hall.top * 0.45 + d[1] * 1.6, d[2] / l * (2.4 + l * 1.4)];
      } else if (/^S\d+\./.test(id)) {
        n.p = [n.p0[0] + R + 2.2, n.p0[1], n.p0[2]];
      }
    }
    // The guess after every layer of the token on stage comes from the app on its own (worked
    // out after the fact, off its run thread): the page no longer turns `guesses` up, which
    // made every generated token pay for every layer's unembedding.
    const fk = S.source + S.family + L + (S.session ? 'x' : '2');
    if (fk !== hall.fitKey) { hall.fitKey = fk; if (!S.session && !inside.on) { fit(); orbit.yaw = 0.42; orbit.pitch = 0.2; cam.dist = 0; } }
  }

  // An edge as the page draws it: its two ends, the curve between them, how wide, and how many
  // particles travel it. In the hall a head's attention edge is routed through the head.
  function bez(A, C, B, n) { const o = []; for (let i = 0; i <= n; i++) { const t = i / n, u = 1 - t; o.push([u * u * A[0] + 2 * u * t * C[0] + t * t * B[0], u * u * A[1] + 2 * u * t * C[1] + t * t * B[1], u * u * A[2] + 2 * u * t * C[2] + t * t * B[2]]); } return o; }
  function hallEdge(e, a, b) {
    const w = e.w || 0.5; let width = 0.25 + 1.75 * w, np = 0, speed = 0.3, C = null, m, segs = 14, dim = 1;
    if (hall.on) {
      if (/^(la|r)\d/.test(e.id)) return null;
      if ((m = /^ha(\d+)\.(\d+)\./.exec(e.id))) {
        const h = S.nodes.get('H' + m[1] + '.' + m[2]), src = S.nodes.get(b.id.replace(/\.\d+$/, '.' + m[1])) || b;
        if (h && visible(h)) { const dst = a; a = src; b = dst; C = [0, 1, 2].map((k) => 2 * h.p[k] - (a.p[k] + b.p[k]) / 2); np = 1 + Math.round(w * 3); speed = 0.22 + 0.45 * w; width *= 0.7; }
      } else if (/^sl/.test(e.id)) { width *= 2.6; np = 1; speed = 0.55; }
      else if (/^at/.test(e.id)) { np = 3; speed = 0.4; }
      else if (/^et/.test(e.id)) { np = 2; speed = 0.16; width *= 0.5; dim = 0.3; }
      else if (/^(mt|me)/.test(e.id)) { np = 1; speed = 0.5; width *= 0.6; }
      else if (/^tje/.test(e.id)) { np = 1; speed = 0.6; width *= 1.4; }
      else if (/^ta/.test(e.id)) { C = [(a.p[0] + b.p[0]) * 0.27, (a.p[1] + b.p[1]) / 2, (a.p[2] + b.p[2]) * 0.27]; width *= 0.4; np = w > 0.3 ? 1 : 0; speed = 0.3; segs = 8; dim = S.lightTheme ? 0.7 : 0.3; }
    } else if (S.style !== 'points' && S.edges.size < 5000) { np = e.h ? 2 : 1; }
    const A = a.p, B = b.p, curved = C || e.h;
    if (!C) C = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2 + (e.h || 0) * 2, (A[2] + B[2]) / 2];
    return { a, b, A, B, C, pts: curved ? bez(A, C, B, segs) : [A, B], width, np: hall.flow ? np : 0, speed, dim };
  }

  const flowProg = compile(
    `layout(location=0) in vec3 aA; layout(location=1) in vec3 aC; layout(location=2) in vec3 aB; layout(location=3) in vec4 aCol; layout(location=4) in vec4 aP; layout(location=5) in vec2 aN;
     uniform mat4 uProj, uView, uModel; uniform float uPx, uTime; out vec4 vCol; uniform highp sampler2D uOffTex; vec4 offOf(float i) { int k = int(i + 0.5); return texelFetch(uOffTex, ivec2(k % 1024, k / 1024), 0); }
     void main() {
       float t = fract(aP.x + uTime * aP.y);
       vec3 p = mix(mix(aA, aC, t), mix(aC, aB, t), t) + mix(offOf(aN.x).xyz, offOf(aN.y).xyz, t);
       vec4 v = uView * uModel * vec4(p, 1.0); gl_Position = uProj * v;
       gl_PointSize = clamp(aP.z * uPx / max(0.05, -v.z), 1.5, 40.0);
       vCol = vec4(aCol.rgb, aCol.a * smoothstep(0.0, 0.1, t) * smoothstep(1.0, 0.9, t));
     }`,
    `in vec4 vCol; out vec4 o; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0; if (r > 1.0) discard; float g = exp(-r * 3.5); o = vec4(vCol.rgb * (0.7 + 1.3 * g), vCol.a * g); }`
  );
  const flow = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    for (const [loc, size, off] of [[0, 3, 0], [1, 3, 12], [2, 3, 24], [3, 4, 36], [4, 4, 52], [5, 2, 68]]) { gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 76, off); }
    gl.bindVertexArray(null);
    return { vao, b, n: 0 };
  })();
  function flowAdd(fv, ed, c, e, ia, ib) {
    let h = 0; for (let i = 0; i < e.id.length; i++) h = (h * 31 + e.id.charCodeAt(i)) >>> 0;
    const w = e.w || 0.5, light = S.lightTheme ? 0.42 : 1, lift = S.lightTheme ? 0 : 0.15;
    for (let k = 0; k < ed.np; k++) fv.push(...ed.A, ...ed.C, ...ed.B, Math.min(1, c[0] * light + lift), Math.min(1, c[1] * light + lift), Math.min(1, c[2] * light + lift), 0.95, ((h % 997) / 997 + k / ed.np) % 1, ed.speed, 0.007 + 0.009 * w, 0, ia, ib);
  }

  // The ring a layer is (a walkway around the columns), and the faceted body a head is.
  function ringMesh() {
    const out = [], N = 72, ri = 0.933;
    const v = (r, y, a, n) => out.push(r * Math.cos(a), y, r * Math.sin(a), ...n);
    for (let i = 0; i < N; i++) {
      const a0 = i / N * TAU, a1 = (i + 1) / N * TAU, c0 = [Math.cos(a0), 0, Math.sin(a0)], c1 = [Math.cos(a1), 0, Math.sin(a1)];
      for (const [y, ny] of [[1, 1], [-1, -1]]) { const n = [0, ny, 0]; v(ri, y, a0, n); v(1, y, a0, n); v(1, y, a1, n); v(ri, y, a0, n); v(1, y, a1, n); v(ri, y, a1, n); }
      v(1, -1, a0, c0); v(1, 1, a0, c0); v(1, 1, a1, c1); v(1, -1, a0, c0); v(1, 1, a1, c1); v(1, -1, a1, c1);
      const m0 = c0.map((x) => -x), m1 = c1.map((x) => -x);
      v(ri, -1, a0, m0); v(ri, 1, a0, m0); v(ri, 1, a1, m1); v(ri, -1, a0, m0); v(ri, 1, a1, m1); v(ri, -1, a1, m1);
    }
    return new Float32Array(out);
  }
  function gemMesh() {
    const out = [], N = 6, top = [0, 1.7, 0], bot = [0, -1.7, 0];
    const g = (i) => { const a = i / N * TAU; return [Math.cos(a), 0.25 * (i % 2 ? 1 : -1), Math.sin(a)]; };
    const tri = (a, b, c) => { const u = sub(b, a), w = sub(c, a); let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]; const l = len(n) || 1; n = n.map((x) => x / l); if (dot(n, a) + dot(n, b) + dot(n, c) < 0) { n = n.map((x) => -x); } out.push(...a, ...n, ...b, ...n, ...c, ...n); };
    for (let i = 0; i < N; i++) { tri(top, g(i), g(i + 1)); tri(bot, g(i + 1), g(i)); }
    return new Float32Array(out);
  }
  const rings = meshVao(ringMesh());
  // A six-sided pillar with a cut top: what an algorithm's values stand as.
  function pillarMesh() {
    const out = [], N = 6, at = (i, r, y) => { const a = (i + 0.5) / N * TAU; return [r * Math.cos(a), y, r * Math.sin(a)]; };
    const tri = (a, b, c) => { const n = norm(cross(sub(b, a), sub(c, a))); for (const p of [a, b, c]) out.push(...p, ...n); }, quad = (a, b, c, d) => { tri(a, b, c); tri(a, c, d); };
    for (let i = 0; i < N; i++) { quad(at(i, 1, -1), at(i, 1, 0.94), at(i + 1, 1, 0.94), at(i + 1, 1, -1)); quad(at(i, 1, 0.94), at(i, 0.8, 1), at(i + 1, 0.8, 1), at(i + 1, 1, 0.94)); tri([0, 1, 0], at(i + 1, 0.8, 1), at(i, 0.8, 1)); }
    return new Float32Array(out);
  }
  const pillars = meshVao(pillarMesh());
  const gems = meshVao(gemMesh());

  // 360° Procedural Cosmic Observatory Dome + Grounded Holographic Floor Deck + Depth Motes (VR)
  const skyProg = compile(
    `layout(location=0) in vec3 aPos; uniform mat4 uProj, uView; out vec3 vDir;
     void main() {
       vDir = aPos;
       mat4 rot = mat4(mat3(uView));
       vec4 p = uProj * rot * vec4(aPos * 90.0, 1.0);
       gl_Position = p.xyww;
     }`,
    `in vec3 vDir; uniform float uTime, uLight; out vec4 o;
     float h3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
     void main() {
       vec3 d = normalize(vDir);
       float y = d.y;
       vec3 zenith = uLight > 0.5 ? vec3(0.76, 0.83, 0.93) : vec3(0.045, 0.075, 0.150);
       vec3 horiz  = uLight > 0.5 ? vec3(0.92, 0.94, 0.98) : vec3(0.110, 0.200, 0.320);
       vec3 nadir  = uLight > 0.5 ? vec3(0.84, 0.87, 0.92) : vec3(0.050, 0.080, 0.140);
       vec3 col = y >= 0.0 ? mix(horiz, zenith, pow(y, 0.55)) : mix(horiz, nadir, pow(-y, 0.45));
       // Luminous horizon ring + subtle observatory dome meridian ribs
       float band = exp(-abs(y) * 5.0);
       col += (uLight > 0.5 ? vec3(0.05, 0.12, 0.22) : vec3(0.06, 0.16, 0.26)) * band * 0.45;
       // Stars: a round dot in a few of the sphere's cells.
       if (uLight < 0.5 && y > -0.05) {
         vec3 q = d * 70.0, cell = floor(q); float st = h3(cell);
         if (st > 0.992) { float r = length(fract(q) - 0.5); col += mix(vec3(0.65, 0.82, 1.0), vec3(1.0, 0.88, 0.7), fract(st * 713.7)) * smoothstep(0.16, 0.02, r) * smoothstep(-0.02, 0.25, y) * (0.35 + 0.65 * fract(st * 97.0)); }
       }
       o = vec4(col, 1.0);
     }`
  );
  const skyVao = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const v = new Float32Array([
      -1,-1,-1, 1,-1,-1, 1, 1,-1, -1,-1,-1, 1, 1,-1, -1, 1,-1,
      -1,-1, 1, 1, 1, 1, 1,-1, 1, -1,-1, 1, -1, 1, 1, 1, 1, 1,
      -1,-1,-1, -1, 1, 1, -1,-1, 1, -1,-1,-1, -1, 1,-1, -1, 1, 1,
       1,-1,-1,  1,-1, 1,  1, 1, 1,  1,-1,-1,  1, 1, 1,  1, 1,-1,
      -1, 1,-1,  1, 1, 1, -1, 1, 1, -1, 1,-1,  1, 1,-1,  1, 1, 1,
      -1,-1,-1, -1,-1, 1,  1,-1, 1, -1,-1,-1,  1,-1, 1,  1,-1,-1,
    ]);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindVertexArray(null); return vao;
  })();
  const deckProg = compile(
    `layout(location=0) in vec2 aCorner; uniform mat4 uProj, uView; uniform float uExt; out vec2 vP;
     void main() { vP = aCorner * 2.0 * uExt; gl_Position = uProj * uView * vec4(vP.x, 0.0, vP.y, 1.0); }`,
    `in vec2 vP; uniform vec2 uAnchor; uniform float uTime, uLight; out vec4 o;
     void main() {
       vec2 rel = vP - uAnchor;
       float r = length(rel), a = atan(rel.y, rel.x);
       float fw = fwidth(r) * 1.25 + 1e-4;
       // Crisp metric architectural tiles + polar rings around the locked model pedestal
       vec2 g1 = abs(fract(vP * 1.0 - 0.5) - 0.5) / max(fwidth(vP * 1.0), vec2(1e-4));
       float minor = 1.0 - min(min(g1.x, g1.y), 1.0);
       vec2 g4 = abs(fract(vP * 0.25 - 0.5) - 0.5) / max(fwidth(vP * 0.25), vec2(1e-4));
       float major = 1.0 - min(min(g4.x, g4.y), 1.0);
       float ring = 1.0 - smoothstep(0.0, fw * 1.6, abs(fract(r * 0.5 + 0.5) - 0.5) * 2.0);
       float stage = 1.0 - smoothstep(0.0, fw * 3.0, abs(r - 1.2));
       float pulse = exp(-pow((r - fract(uTime * 0.18) * 9.0) / 0.28, 2.0)) * 0.45;
       float fade = exp(-length(vP) * 0.11) * clamp(1.0 - length(vP) / 18.0, 0.0, 1.0);
       float glow = clamp(minor * 0.14 + major * 0.34 + ring * 0.32 + stage * 0.95 + pulse * 0.5, 0.0, 1.0);
       vec3 deckCol = uLight > 0.5 ? vec3(0.22, 0.34, 0.52) : mix(vec3(0.16, 0.62, 0.96), vec3(0.55, 0.52, 1.0), clamp(r * 0.12, 0.0, 1.0));
       vec3 baseFill = uLight > 0.5 ? vec3(0.88, 0.91, 0.95) : vec3(0.075, 0.120, 0.200);
       vec3 c = mix(baseFill, deckCol, glow);
       o = vec4(c, fade * (0.62 + glow * 0.35));
     }`
  );
  const vrMotes = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    const v = []; let s = 918273; const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
    for (let i = 0; i < 900; i++) {
      const ang = rnd() * TAU, rad = 1.4 + Math.sqrt(rnd()) * 11.0, y = 0.25 + rnd() * 6.5;
      const warm = rnd() > 0.82;
      v.push(Math.cos(ang) * rad, y, Math.sin(ang) * rad, warm ? 1.0 : 0.36, warm ? 0.72 : 0.78, warm ? 0.32 : 1.0, 0.16 + rnd() * 0.32, 0.012 + rnd() * 0.02, 0);
    }
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, n: v.length / 9 };
  })();
  function drawObservatory(proj, view, time) {
    // 1) 360° Cosmic Observatory Sky Dome
    gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.BLEND);
    gl.useProgram(skyProg.p);
    gl.uniformMatrix4fv(skyProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(skyProg.u.uView, false, view);
    gl.uniform1f(skyProg.u.uTime, time);
    gl.uniform1f(skyProg.u.uLight, S.lightTheme ? 1 : 0);
    gl.bindVertexArray(skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 36);
    // 2) Real-floor holographic observatory deck locked to y = 0
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(deckProg.p);
    gl.uniformMatrix4fv(deckProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(deckProg.u.uView, false, view);
    gl.uniform1f(deckProg.u.uExt, 18.0);
    gl.uniform2f(deckProg.u.uAnchor, place.pos[0], place.pos[2]);
    gl.uniform1f(deckProg.u.uTime, time);
    gl.uniform1f(deckProg.u.uLight, S.lightTheme ? 1 : 0);
    gl.bindVertexArray(floorVao);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
    // 3) Stereoscopic 3-D ambient motes for scale & motion parallax
    gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    gl.useProgram(pointProg.p);
    gl.uniformMatrix4fv(pointProg.u.uProj, false, proj);
    gl.uniformMatrix4fv(pointProg.u.uView, false, view);
    gl.uniformMatrix4fv(pointProg.u.uModel, false, M.ident());
    gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, 450); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
    gl.bindVertexArray(vrMotes.vao);
    gl.drawArrays(gl.POINTS, 0, vrMotes.n);
    gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(null);
  }

  // The hall's ground (a polar grid that fades out) and still dust for depth.
  const floorProg = compile(
    `layout(location=0) in vec2 aCorner; uniform mat4 uProj, uView, uModel; uniform float uY, uExt; out vec2 vP; out float vDist;
     void main() { vP = aCorner * 2.0 * uExt; vec4 v = uView * uModel * vec4(vP.x, uY, vP.y, 1.0); vDist = -v.z; gl_Position = uProj * v; }`,
    `in vec2 vP; in float vDist; uniform vec4 uCol; uniform float uR, uTime, uWaveK; out vec4 o;
     void main() {
       float r = length(vP), a = atan(vP.y, vP.x);
       float fw = fwidth(r) * 1.2 + 1e-4;
       float ring = 1.0 - smoothstep(0.0, fw, abs(fract(r / (uR * 0.25) + 0.5) - 0.5) * uR * 0.25);
       float sp = abs(fract(a / 6.2831853 * 48.0 + 0.5) - 0.5) / 48.0 * 6.2831853 * r;
       float spoke = (1.0 - smoothstep(0.0, fw, sp)) * step(uR * 0.25, r);
       float edge = 1.0 - smoothstep(0.0, fw * 2.5, abs(r - uR));
       float pulse = exp(-pow((r - uWaveK * uR * 4.0) / (uR * 0.12), 2.0)) * (1.0 - uWaveK);
       float fade = exp(-r / (uR * 2.2)) * clamp(1.0 - r / (uR * 5.5), 0.0, 1.0);
       float g = max(max(ring, spoke) * 0.5, edge) + pulse * 0.8;
       o = vec4(uCol.rgb, uCol.a * (g * fade + 0.05 * fade));
     }`
  );
  const floorVao = (() => { const vao = gl.createVertexArray(); gl.bindVertexArray(vao); const q = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, q); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, 0.5]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0); gl.bindVertexArray(null); return vao; })();
  const dust = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, key: '' };
  })();
  function dustBuild() {
    const R = hall.env[1], top = hall.env[2];
    const key = (S.lightTheme ? 'L' : 'D') + top.toFixed(1) + R.toFixed(1);
    if (dust.key === key) return; dust.key = key;
    const v = []; let s = 12345; const rnd = () => (s = (s * 1664525 + 1013904223) >>> 0) / 4294967296;
    const c = S.lightTheme ? [0.3, 0.38, 0.5] : [0.55, 0.7, 1.0];
    for (let i = 0; i < 1400; i++) { const a = rnd() * TAU, r = R * (0.3 + 4.2 * Math.sqrt(rnd())); v.push(r * Math.cos(a), hall.env[0] + rnd() * (top - hall.env[0] + R), r * Math.sin(a), c[0], c[1], c[2], (S.lightTheme ? 0.25 : 0.1) + 0.25 * rnd(), R * (0.004 + 0.008 * rnd()), 0); }
    gl.bindBuffer(gl.ARRAY_BUFFER, dust.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW); dust.n = v.length / 9;
  }
  // Where the generation wave is (model-space height): continuously sweeps up from L0 → Ln
  // while the model is actively generating tokens, and fires a bright burst on each new token.
  function hallWave() {
    if (!hall.on) return -99;
    if (journey.on && journey.y != null) return journey.y;
    const k = (performance.now() - hall.waveAt) / 950;
    if (k <= 1.15) return hall.Y(0) + (hall.top - hall.Y(0)) * k;
    return -99;
  }
  function hallDraw(proj, view, model, time) {
    const px = (S.session ? 900 : canvas.height) * 0.5 * modelScale();
    gl.depthMask(false);
    gl.blendFunc(gl.SRC_ALPHA, S.lightTheme ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
    if (hall.env && S.mode !== 'immersive-ar' && (!S.session || inside.on)) {
      gl.useProgram(floorProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(floorProg.u[k], false, v);
      const p = pal(), c = S.lightTheme ? [0.25, 0.33, 0.45, 0.5] : [...(p.prompt || [0.35, 0.6, 1.0]), 0.6];
      gl.uniform4fv(floorProg.u.uCol, c); gl.uniform1f(floorProg.u.uY, hall.env[0]); gl.uniform1f(floorProg.u.uExt, hall.env[1] * 5.5); gl.uniform1f(floorProg.u.uR, hall.env[1]);
      gl.uniform1f(floorProg.u.uWaveK, Math.min(1, (performance.now() - hall.waveAt) / 1600));
      gl.bindVertexArray(floorVao);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      dustBuild();
      gl.useProgram(pointProg.p);
      gl.uniformMatrix4fv(pointProg.u.uProj, false, proj); gl.uniformMatrix4fv(pointProg.u.uView, false, view); gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
      gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, px); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
      gl.bindVertexArray(dust.vao); gl.drawArrays(gl.POINTS, 0, dust.n);
    }
    cloudBuild(); cloudDraw(proj, view, model);
    if (flow.n) {
      gl.useProgram(flowProg.p);
      for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(flowProg.u[k], false, v);
      const liveBoost = S.state && S.state.busy ? 1.45 : 1.0;
      gl.uniform1i(flowProg.u.uOffTex, 3); gl.uniform1f(flowProg.u.uPx, px * (S.state && S.state.busy ? 1.28 : 1.0)); gl.uniform1f(flowProg.u.uTime, time * liveBoost);
      gl.bindVertexArray(flow.vao); gl.drawArrays(gl.POINTS, 0, flow.n);
    }
    gl.depthMask(true); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

