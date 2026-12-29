  // ------------------------------------------------------------------------------------------
  // Round seven: the tokenization and embedding spaces, in the same world as the hall. On the
  // ground outside the ring every token's characters stand at the rim and merge inward (BPE
  // order, real ranks) until they are the token at the foot of its column. Below the floor is
  // the embedding space: the whole vocabulary on the embedding table's main directions (node
  // `EMB`, one point per token id), each prompt token's own place with a line up to its column,
  // the nearest neighbours of the token on stage, and that token's residual stream after every
  // layer drawn as a path through the same space. `visit` flies along the pipeline
  // (text → tokens → embedding → a layer → the output).

  const GAL = { y: -3.0, s: 0.6 };
  const galP = (g) => [g[0] * GAL.s, GAL.y + g[2] * GAL.s, g[1] * GAL.s];
  const cloud = (() => {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 36, 0);
    gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 36, 12);
    gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 36, 28);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 1, gl.FLOAT, false, 36, 32);
    gl.bindVertexArray(null);
    return { vao, b, n: 0, pos: null, ids: null, texts: [], src: null, key: '' };
  })();
  // The cloud is rebuilt only when the app sends a new vocabulary (or the theme changes). Points
  // are stored in a shuffled order, so drawing a prefix is an even sample (level of detail).
  function cloudBuild() {
    const n = hall.on ? S.nodes.get('EMB') : null;
    if (!n || !n.v) { cloud.n = 0; cloud.src = null; return; }
    const U = emb.proj === 'umap' && emb.umap ? emb.umap : null, sel = emb.sel;
    const key = (S.lightTheme ? 'L' : 'D') + emb.ver + emb.proj;
    if (cloud.src === n.v && cloud.key === key) return;
    cloud.src = n.v; cloud.key = key;
    const N = U ? U.ids.length : Math.floor(n.v.length / 3), v = U ? U.xyz : n.v, out = new Float32Array(N * 9), pos = new Float32Array(N * 3), ids = new Uint32Array(N);
    cloud.texts = (n.d || '').split('\u0001');
    const step = 2654435761 % N || 1; let g = 1; { let a = step, b = N; while (b) { [a, b] = [b, a % b]; } g = a; }
    const stride = g === 1 ? step : 1;
    for (let k = 0, i = 0; k < N; k++, i = (i + stride) % N) {
      const x = v[i * 3], y = v[i * 3 + 1], z = v[i * 3 + 2], o = k * 9;
      const p0 = x * GAL.s, p1 = GAL.y + z * GAL.s, p2 = y * GAL.s;
      // Hue from the direction off the centre (the nebulae), brightness from how far out.
      const h = (Math.atan2(y, x) / TAU + 1) % 1, r = Math.min(1, Math.hypot(x, y, z) / 3.5), l = S.lightTheme ? 0.42 - 0.12 * r : 0.55 + 0.25 * r;
      const f = (t) => { t = (t + 1) % 1; return t < 1 / 6 ? t * 6 : t < 0.5 ? 1 : t < 2 / 3 ? (2 / 3 - t) * 6 : 0; };
      const sat = 0.75, q = l < 0.5 ? l * (1 + sat) : l + sat - l * sat, pp = 2 * l - q;
      out[o] = p0; out[o + 1] = p1; out[o + 2] = p2;
      out[o + 3] = pp + (q - pp) * f(h + 1 / 3); out[o + 4] = pp + (q - pp) * f(h); out[o + 5] = pp + (q - pp) * f(h - 1 / 3);
      out[o + 6] = S.lightTheme ? 0.8 : 0.75; out[o + 7] = (0.0085 + 0.006 * ((i * 2654435761 >>> 0) % 97) / 97) * (U ? 2.2 : 1); out[o + 8] = 0;
      const tid = U ? U.ids[i] : i;
      if (sel && sel.has(tid)) { out[o + 3] = 1; out[o + 4] = 0.93; out[o + 5] = 0.55; out[o + 6] = 1; out[o + 7] *= 1.9; } else if (sel) out[o + 6] *= 0.45;
      pos[k * 3] = p0; pos[k * 3 + 1] = p1; pos[k * 3 + 2] = p2; ids[k] = tid;
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, cloud.b); gl.bufferData(gl.ARRAY_BUFFER, out, gl.STATIC_DRAW);
    cloud.n = N; cloud.pos = pos; cloud.ids = ids;
  }
  function cloudDraw(proj, view, model) {
    if (!cloud.n || cloud.hide) return;
    gl.useProgram(pointProg.p);
    gl.uniformMatrix4fv(pointProg.u.uProj, false, proj); gl.uniformMatrix4fv(pointProg.u.uView, false, view); gl.uniformMatrix4fv(pointProg.u.uModel, false, model);
    gl.uniform1i(pointProg.u.uOffTex, 3); gl.uniform1f(pointProg.u.uPx, (S.session ? 900 : canvas.height) * 0.5 * modelScale()); gl.uniform1f(pointProg.u.uWave, -99); gl.uniform1f(pointProg.u.uGain, 1);
    gl.bindVertexArray(cloud.vao);
    // A headset far from the galaxy draws a third of it; close up (or on the page) all of it.
    gl.drawArrays(gl.POINTS, 0, S.session && place.scale < 3 ? Math.floor(cloud.n / 3) : cloud.n);
  }
  // The vocabulary point nearest a ray (model space), or null.
  function cloudPick(o, d) {
    if (!cloud.n) return null;
    const inv = M.invert(modelMatrix()); const oo = M.point(inv, o), dd = M.dir(inv, d); const dl = len(dd), d0 = dd[0] / dl, d1 = dd[1] / dl, d2 = dd[2] / dl;
    const P = cloud.pos; let best = -1, bd = 0.004;
    for (let i = 0, n = cloud.n; i < n; i++) {
      const v0 = P[i * 3] - oo[0], v1 = P[i * 3 + 1] - oo[1], v2 = P[i * 3 + 2] - oo[2], t = v0 * d0 + v1 * d1 + v2 * d2; if (t <= 0.02) continue;
      const q0 = v0 - d0 * t, q1 = v1 - d1 * t, q2 = v2 - d2 * t, dist = Math.sqrt(q0 * q0 + q1 * q1 + q2 * q2) / t;
      if (dist < bd) { bd = dist; best = i; }
    }
    return best < 0 ? null : cloudNode(best);
  }
  function cloudNode(k) { const id = cloud.ids[k]; return { id: 'EMB#' + id, k: 'cloud', vocab: id, p: [cloud.pos[k * 3], cloud.pos[k * 3 + 1], cloud.pos[k * 3 + 2]], s: 0.006, l: '“' + (cloud.texts[id] || '') + '”', d: T('token id') + ' #' + id + ' · ' + T('Embedding space') }; }
  function cloudPick2d(x, y) {
    const cam = camera2d(), r = canvas.getBoundingClientRect();
    const nx = ((x - r.left) / r.width) * 2 - 1, ny = 1 - ((y - r.top) / r.height) * 2, th = Math.tan(0.5), aspect = r.width / r.height;
    return cloudPick(cam.eye, [cam.fw[0] + (cam.rt[0] * nx * aspect + cam.up[0] * ny) * th, cam.fw[1] + (cam.rt[1] * nx * aspect + cam.up[1] * ny) * th, cam.fw[2] + (cam.rt[2] * nx * aspect + cam.up[2] * ny) * th]);
  }
  // Any token of the vocabulary by its text: exact first, then starts-with, then contains.
  function cloudFind(q) {
    q = q.trim(); if (!q || !cloud.n) return null;
    const t = cloud.texts, alt = '␣' + q; let hit = -1, rank = 9;
    for (let i = 0; i < t.length && rank > 0; i++) { const s = t[i]; const r = s === q || s === alt ? 0 : s.startsWith(q) || s.startsWith(alt) ? 1 : s.includes(q) ? 2 : 9; if (r < rank) { rank = r; hit = i; } }
    if (hit < 0) return null;
    for (let k = 0; k < cloud.n; k++) if (cloud.ids[k] === hit) return cloudNode(k);
    return null;
  }
  // Fly along the pipeline. In a headset the place comes to you (scale 8, at arm's length).
  function visit(where) {
    if (!hall.on) return;
    const sa = hall.stageAng, R = hall.R; let p, dist, pitch, yaw = Math.atan2(Math.cos(sa), Math.sin(sa));
    if (where === 'tokens') { p = hallP(sa - 0.25, R + 0.3, hall.Y(0) - 0.11); dist = 0.6; pitch = 1.0; }
    else if (where === 'embedding') { const e = S.nodes.get('es' + hall.stage); p = e ? e.p.slice() : [0, GAL.y, 0]; dist = e ? 1.1 : 3.4; pitch = 0.25; }
    else if (where === 'space') { p = [0, GAL.y, 0]; dist = 4.2; pitch = 0.3; }
    else if (where === 'output') { p = hallP(sa, R, hall.top); dist = 0.8; pitch = 0.2; }
    else { popOut(); return; }
    inside.on = false; inside.ride = null; S.dirty = true;
    if (S.session) { place.scale = 8; place.yaw = 0; place.pos = [-p[0] * 8, -p[1] * 8 + 1.2, -p[2] * 8 - 0.9]; }
    else { flyTo(p, dist); orbit.pitch = pitch; orbit.yaw = yaw; cam.vy = 0; cam.vp = 0; }
  }

