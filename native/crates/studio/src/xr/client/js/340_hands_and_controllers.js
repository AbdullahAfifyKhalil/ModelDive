  // ------------------------------------------------------------------------------------------
  // Hands and controllers: the WebXR input profiles' own models (client/models, MIT). The hand is
  // one skin on the 25 joints the headset tracks; the controller's buttons, stick, trigger and
  // grip move as yours do. Controllers without a model here get a plain smooth one.
  const FINGERS = ['index', 'middle', 'ring', 'pinky'];
  const JOINTS = ['wrist', 'thumb-metacarpal', 'thumb-phalanx-proximal', 'thumb-phalanx-distal', 'thumb-tip', ...FINGERS.flatMap((f) => ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'].map((j) => f + '-finger-' + j))];
  const smin = (a, b, k) => { const h = Math.max(0, k - Math.abs(a - b)) / k; return Math.min(a, b) - h * h * k * 0.25; };
  // A capsule whose ends have their own radii.
  const cone = (x, y, z, c) => { const [a, b, ra, rb] = c, bx = b[0] - a[0], by = b[1] - a[1], bz = b[2] - a[2], px = x - a[0], py = y - a[1], pz = z - a[2], t = Math.max(0, Math.min(1, (px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz + 1e-12))); return Math.hypot(px - bx * t, py - by * t, pz - bz * t) - ra - (rb - ra) * t; };
  function surfaceNet(f, lo, hi, cell, bones) {
    const N = [0, 1, 2].map((i) => Math.ceil((hi[i] - lo[i]) / cell) + 1), [nx, ny, nz] = N, at = (i, j, k) => i + nx * (j + ny * k), d = new Float32Array(nx * ny * nz);
    for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) d[at(i, j, k)] = f(lo[0] + i * cell, lo[1] + j * cell, lo[2] + k * cell);
    const id = new Int32Array(d.length).fill(-1), v = [], idx = [], C = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]], E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    let count = 0;
    for (let k = 0; k + 1 < nz; k++) for (let j = 0; j + 1 < ny; j++) for (let i = 0; i + 1 < nx; i++) {
      const q = C.map((c) => d[at(i + c[0], j + c[1], k + c[2])]); let n = 0, p = [0, 0, 0];
      for (const [a, b] of E) if ((q[a] < 0) !== (q[b] < 0)) { const t = q[a] / (q[a] - q[b]); n++; for (let m = 0; m < 3; m++) p[m] += C[a][m] + (C[b][m] - C[a][m]) * t; }
      if (!n) continue;
      p = [lo[0] + (i + p[0] / n) * cell, lo[1] + (j + p[1] / n) * cell, lo[2] + (k + p[2] / n) * cell];
      const e = 0.0012, g = norm([f(p[0] + e, p[1], p[2]) - f(p[0] - e, p[1], p[2]), f(p[0], p[1] + e, p[2]) - f(p[0], p[1] - e, p[2]), f(p[0], p[1], p[2] + e) - f(p[0], p[1], p[2] - e)]), o = f(...p);
      p = [p[0] - g[0] * o, p[1] - g[1] * o, p[2] - g[2] * o]; id[at(i, j, k)] = count++; v.push(...p, ...g, ...bones(p));
    }
    const quad = (a, b, c, e, flip) => { if (a < 0 || b < 0 || c < 0 || e < 0) return; flip ? idx.push(a, c, b, b, c, e) : idx.push(a, b, c, b, e, c); };
    for (let k = 1; k + 1 < nz; k++) for (let j = 1; j + 1 < ny; j++) for (let i = 1; i + 1 < nx; i++) {
      const s0 = d[at(i, j, k)] < 0;
      if (s0 !== d[at(i + 1, j, k)] < 0) quad(id[at(i, j - 1, k - 1)], id[at(i, j, k - 1)], id[at(i, j - 1, k)], id[at(i, j, k)], !s0);
      if (s0 !== d[at(i, j + 1, k)] < 0) quad(id[at(i - 1, j, k - 1)], id[at(i - 1, j, k)], id[at(i, j, k - 1)], id[at(i, j, k)], !s0);
      if (s0 !== d[at(i, j, k + 1)] < 0) quad(id[at(i - 1, j - 1, k)], id[at(i, j - 1, k)], id[at(i - 1, j, k)], id[at(i, j, k)], !s0);
    }
    return { v, idx };
  }
  const skinProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; layout(location=2) in vec2 aUv; layout(location=3) in vec4 aBone; layout(location=4) in vec4 aW; layout(location=5) in vec3 aCol;
     uniform mat4 uProj, uView, uB[25]; out vec3 vNor, vCol, vWorld; out vec2 vUv; out float vDist; flat out float vPart;
     void main() {
       mat4 B = uB[int(aBone.x + 0.5)] * aW.x + uB[int(aBone.y + 0.5)] * aW.y + uB[int(aBone.z + 0.5)] * aW.z + uB[int(aBone.w + 0.5)] * aW.w;
       vec4 w = B * vec4(aPos, 1.0); vNor = mat3(B) * aNor; vCol = aCol; vUv = aUv; vWorld = w.xyz; vec4 v = uView * w; vDist = -v.z; gl_Position = uProj * v; vPart = aBone.x;
     }`,
    `in vec3 vNor, vCol, vWorld; in vec2 vUv; in float vDist; flat in float vPart; uniform float uPinch; uniform float uHot[25]; uniform int uHand; uniform sampler2D uTex; out vec4 o;
     ` + LIGHT.replace(/float grain = [^;]*;/, 'float grain = 1.0;') + `
     void main() {
       // For a hand, vUv is (how far past the wrist, how much of a pinching fingertip).
       vec3 N = normalize(vNor), E = normalize(uEye - vWorld); float rim = pow(1.0 - max(0.0, dot(N, E)), 2.6);
       vec3 c = uHand == 1 ? vCol : vCol * texture(uTex, vUv).rgb; float hot = uHand == 1 ? uPinch * vUv.y : uHot[int(vPart + 0.5)];
       c = mix(c, vec3(1.0, 0.72, 0.32), hot * 0.6);
       vec3 l = shade(c, N, vWorld, uHand == 1 ? 0.6 : 0.5, 0.0, hot * 0.3, vDist);
       o = vec4(l + rim * vec3(0.30, 0.52, 0.80) * (uHand == 1 ? 0.5 : 0.3), uHand == 1 ? 1.0 - smoothstep(-0.012, 0.016, vUv.x) : 1.0);
     }`
  );
  // Vertices are 19 numbers: place, normal, uv, four bones, their weights, colour.
  function skinMesh({ v, idx, tex }) {
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
    [3, 3, 2, 4, 4, 3].reduce((o, n, i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 76, o * 4); return o + n; }, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(idx), gl.STATIC_DRAW); gl.bindVertexArray(null);
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t);
    if (tex) { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tex); gl.generateMipmap(gl.TEXTURE_2D); } else { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255])); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); }
    return { vao, n: idx.length, tex: t };
  }
  const col3 = (m, c) => [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
  const trs = (t = [0, 0, 0], [x, y, z, w] = [0, 0, 0, 1], s = [1, 1, 1]) => [(1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0, 2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0, 2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0, ...t, 1];
  // A binary glTF file: its JSON, and each accessor as a plain typed array.
  function readGlb(buf) {
    const d = new DataView(buf); if (d.getUint32(0, true) !== 0x46546c67) throw new Error('not a glb');
    const n = d.getUint32(12, true), j = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, n))), bin = 28 + n;
    const acc = (i) => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], T = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType], k = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 }[a.type], o = bin + (v.byteOffset || 0) + (a.byteOffset || 0); return new T(buf.slice(o, o + a.count * k * T.BYTES_PER_ELEMENT)); };
    const view = (i) => { const v = j.bufferViews[i], o = bin + (v.byteOffset || 0); return new Uint8Array(buf, o, v.byteLength); };
    return { j, acc, view };
  }
  function handModel({ j, acc }) {
    const sk = j.skins[0], q = j.meshes[j.nodes.find((n) => n.skin === 0).mesh].primitives[0], a = q.attributes, P = acc(a.POSITION), N = acc(a.NORMAL), J = acc(a.JOINTS_0), W = acc(a.WEIGHTS_0), ib = acc(sk.inverseBindMatrices), v = [];
    const to = sk.joints.map((n) => { const k = JOINTS.indexOf(j.nodes[n].name); if (k < 0) throw new Error('joint ' + j.nodes[n].name); return k; }), inv = []; to.forEach((k, i) => { inv[k] = [...ib.subarray(i * 16, i * 16 + 16)]; });
    for (let i = 0; i < P.length / 3; i++) {
      const p = [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]], b = [0, 1, 2, 3].map((k) => to[J[i * 4 + k]]), w = [...W.subarray(i * 4, i * 4 + 4)], sum = w[0] + w[1] + w[2] + w[3] || 1, tip = b.reduce((t, x, k) => t + (x === 3 || x === 4 || x === 8 || x === 9 ? w[k] / sum : 0), 0);
      v.push(...p, N[i * 3], N[i * 3 + 1], N[i * 3 + 2], M.point(inv[0], p)[2], tip, ...b, ...w.map((x) => x / sum), 0.56, 0.60, 0.68);
    }
    return { ...skinMesh({ v, idx: acc(q.indices) }), inv };
  }
  async function padModel({ j, acc, view }) {
    const v = [], idx = [], parts = [], up = new Map(); j.nodes.forEach((n, i) => (n.children || []).forEach((c) => up.set(c, i)));
    j.nodes.forEach((n, i) => {
      if (n.mesh == null) return;
      for (const q of j.meshes[n.mesh].primitives) { const P = acc(q.attributes.POSITION), N = acc(q.attributes.NORMAL), U = acc(q.attributes.TEXCOORD_0), o = v.length / 19, b = parts.length; for (let k = 0; k < P.length / 3; k++) v.push(P[k * 3], P[k * 3 + 1], P[k * 3 + 2], N[k * 3], N[k * 3 + 1], N[k * 3 + 2], U[k * 2], U[k * 2 + 1], b, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1); for (const x of acc(q.indices)) idx.push(x + o); }
      const path = []; for (let k = i; k != null; k = up.get(k)) path.unshift(k); parts.push(path);
    });
    // The nodes a button moves: from where it rests to where it is when fully pressed.
    const named = (n) => j.nodes.find((x) => x.name === n), moves = new Map();
    j.nodes.forEach((n, i) => { const m = /^(.*)_pressed_value$/.exec(n.name || ''), a = m && named(m[1] + '_pressed_min'), b = m && named(m[1] + '_pressed_max'); if (a && b) moves.set(i, { of: m[1], a, b }); });
    const im = j.images && j.images[0]; let tex = null; if (im) tex = await createImageBitmap(new Blob([view(im.bufferView)], { type: im.mimeType }));
    return { ...skinMesh({ v, idx, tex }), parts, moves, nodes: j.nodes };
  }
  const models = {};
  function loadModel(name) {
    if (!(name in models)) { models[name] = null; fetch('/models/' + name + '.glb').then((r) => { if (!r.ok) throw new Error('HTTP ' + r.status); return r.arrayBuffer(); }).then(async (b) => { const g = readGlb(b); models[name] = name.startsWith('hand') ? handModel(g) : await padModel(g); }).catch((e) => { console.error('model ' + name + ': ' + e.message); models[name] = false; }); }
    return models[name];
  }
  // How far each part of a controller is pressed, by the names its model uses.
  const PRESS = { xr_standard_trigger: 0, xr_standard_squeeze: 1, xr_standard_thumbstick: 3, a_button: 4, x_button: 4, b_button: 5, y_button: 5, thumbrest: 6, menu: 7 };
  function padBones(md, grip, v, x, y) {
    const local = md.nodes.map((n, i) => {
      const m = md.moves.get(i); if (!m) return trs(n.translation, n.rotation, n.scale);
      const k = m.of.endsWith('xaxis') ? (x + 1) / 2 : m.of.endsWith('yaxis') ? (y + 1) / 2 : v(PRESS[m.of] ?? -1), mix = (p, q) => p.map((a, c) => a + (q[c] - a) * k), a = m.a.rotation || [0, 0, 0, 1], b = m.b.rotation || [0, 0, 0, 1], near = a.reduce((t, c, z) => t + c * b[z], 0) < 0 ? b.map((c) => -c) : b, r = mix(a, near), l = Math.hypot(...r);
      return trs(mix(m.a.translation || [0, 0, 0], m.b.translation || [0, 0, 0]), r.map((c) => c / l), n.scale);
    });
    const out = new Float32Array(400), hot = new Float32Array(25);
    md.parts.forEach((path, i) => {
      out.set(path.reduce((m, k) => M.mul(m, local[k]), grip), i * 16);
      for (const k of path) { const m = md.moves.get(k); if (m) hot[i] = Math.max(hot[i], /axis$/.test(m.of) ? Math.min(1, Math.abs(/x/.test(m.of.slice(-5)) ? x : y)) : v(PRESS[m.of] ?? -1)); }
    });
    return { bones: out, hot };
  }
  // For controllers with no model here: a plain one held along its grip (−z towards the thumb): body, stick, two buttons, trigger, grip.
  const PADS = [[0, 0, 0], [-0.0065, 0.0165, -0.050], [0.0105, 0.0165, -0.041], [0.0125, 0.0165, -0.056], [0, -0.011, -0.068], [0.0135, -0.007, 0.004]];
  let padSkin = null;
  function controllerSkin() {
    const cap = (x, y, z, c, r, h) => Math.max(Math.hypot(x - c[0], z - c[2]) - r, Math.abs(y - c[1]) - h) - 0.0012, egg = (x, y, z, c, r) => { const k = Math.hypot((x - c[0]) / r[0], (y - c[1]) / r[1], (z - c[2]) / r[2]); return (k - 1) * Math.min(...r); };
    const body = (x, y, z) => { let d = smin(cone(x, y, z, [[0, -0.012, 0.072], [0, -0.003, 0.004], 0.0125, 0.0155]), cone(x, y, z, [[0, -0.003, 0.004], [0, 0.002, -0.036], 0.0155, 0.017]), 0.008); d = smin(d, egg(x, y, z, [0.002, 0.003, -0.050], [0.0235, 0.0135, 0.029]), 0.014); return Math.max(d, y - 0.0145); };
    const parts = [
      [body, [-0.034, -0.034, -0.09], [0.034, 0.024, 0.095], 0.0026, [0.085, 0.095, 0.12]],
      [(x, y, z) => smin(cap(x, y, z, [-0.0065, 0.0175, -0.050], 0.0032, 0.005), egg(x, y, z, [-0.0065, 0.0235, -0.050], [0.0082, 0.0024, 0.0082]), 0.002), [-0.018, 0.009, -0.062], [0.005, 0.03, -0.038], 0.0011, [0.045, 0.05, 0.065]],
      [(x, y, z) => cap(x, y, z, [0.0105, 0.0150, -0.041], 0.0038, 0.0014), [0.003, 0.009, -0.049], [0.018, 0.021, -0.033], 0.0009, [0.32, 0.36, 0.44]],
      [(x, y, z) => cap(x, y, z, [0.0125, 0.0150, -0.056], 0.0038, 0.0014), [0.005, 0.009, -0.064], [0.020, 0.021, -0.048], 0.0009, [0.32, 0.36, 0.44]],
      [(x, y, z) => egg(x, y, z, [0, -0.0125, -0.066], [0.0088, 0.0098, 0.0125]), [-0.014, -0.028, -0.084], [0.014, 0.002, -0.048], 0.0018, [0.14, 0.155, 0.19]],
      [(x, y, z) => egg(x, y, z, [0.0125, -0.006, 0.006], [0.0052, 0.0072, 0.0165]), [0.004, -0.017, -0.016], [0.022, 0.006, 0.028], 0.0015, [0.14, 0.155, 0.19]],
    ];
    const v = [], idx = [];
    parts.forEach(([f, lo, hi, cell, c], b) => { const m = surfaceNet(f, lo, hi, cell, () => [0, 0, b, 0, 0, 0, 1, 0, 0, 0, ...c]), o = v.length / 19; for (const x of m.v) v.push(x); for (const i of m.idx) idx.push(i + o); });
    return skinMesh({ v, idx });
  }
  // What is drawn this frame: skins (hands, controllers) and the dots where beams land.
  const bodies = [], dots = meshVao(icosphere(1));
  function drawControllerOrHand(src, frame) {
    if (src.hand && frame.getJointPose) {
      if (S.mode === 'immersive-ar') return;   // your own hands are in view
      const J = []; for (const n of JOINTS) { const j = src.hand.get(n), p = j && frame.getJointPose(j, S.refSpace); if (!p) return; J.push({ m: p.transform.matrix, r: p.radius || 0.008 }); }
      // A headset that lost the hands may put them where the head is: nothing is drawn over the eyes.
      { const h = S.lastHeadPose, w = J[0].m; if (h && Math.hypot(w[12] - h.p[0], w[13] - h.p[1], w[14] - h.p[2]) < 0.12) return; }
      const key = src.handedness, sk = loadModel('hand-' + (key === 'left' ? 'left' : 'right')); if (!sk) return;
      const at = (i) => col3(J[i].m, 3), pinch = Math.max(0, Math.min(1, 1 - (len(sub(at(4), at(9))) - 0.018) / 0.035)), b = new Float32Array(25 * 16);
      J.forEach((j, i) => b.set(M.mul(j.m, sk.inv[i]), i * 16)); bodies.push({ skin: sk, bones: b, pinch, hand: 1 });
      return;
    }
    if (src.targetRayMode !== 'tracked-pointer' || down(src)) return;
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) return;
    const g = src.gamepad, v = (i) => (g && g.buttons[i] ? g.buttons[i].value || (g.buttons[i].pressed ? 1 : 0) : 0), [x, y] = g ? stickOf(g, true) : [0, 0];
    if (S.mode !== 'immersive-ar' && (src.profiles || []).some((n) => /^(meta-quest-touch|oculus-touch)/.test(n))) { const md = loadModel('touch-plus-' + (src.handedness === 'left' ? 'left' : 'right')); if (md) { bodies.push({ skin: md, ...padBones(md, p.matrix, v, x, y), hand: 0 }); return; } if (md === null) return; }
    if (S.mode === 'immersive-ar') return;
    padSkin = padSkin || controllerSkin();
    const flip = src.handedness === 'left' ? -1 : 1, b = new Float32Array(25 * 16), hot = new Float32Array(25);
    const turn = (c, ax, a) => { const [k, n] = [Math.cos(a), Math.sin(a)], m = ax === 0 ? [1, 0, 0, 0, 0, k, n, 0, 0, -n, k, 0, 0, 0, 0, 1] : [k, n, 0, 0, -n, k, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], q = M.dir(m, c); m[12] = c[0] - q[0]; m[13] = c[1] - q[1]; m[14] = c[2] - q[2]; return m; }, shift = (d) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...d, 1];
    const base = M.mul(p.matrix, [flip, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const move = [M.ident(), M.mul(turn(PADS[1], 0, y * 0.35), turn(PADS[1], 2, -x * flip * 0.35)), shift([0, -0.0012 * v(4), 0]), shift([0, -0.0012 * v(5), 0]), turn([0, -0.004, -0.052], 0, -0.3 * v(0)), shift([-0.003 * v(1), 0, 0])];
    for (let i = 0; i < 25; i++) b.set(M.mul(base, move[i] || move[0]), i * 16);
    hot[1] = Math.min(1, Math.hypot(x, y)); hot[2] = v(4); hot[3] = v(5); hot[4] = v(0); hot[5] = v(1);
    bodies.push({ skin: padSkin, bones: b, hot, hand: 0 });
  }
  function drawBodies(proj, view) {
    if (!bodies.length) return;
    const eye = col3(M.invert(view), 3); gl.useProgram(skinProg.p); gl.uniformMatrix4fv(skinProg.u.uProj, false, proj); gl.uniformMatrix4fv(skinProg.u.uView, false, view); gl.uniform3fv(skinProg.u.uEye, eye);
    gl.uniform4fv(skinProg.u.uFog, [0, 0, 0, 500]); gl.uniform1f(skinProg.u.uTone, 1); gl.uniform1f(skinProg.u.uTime, 0); gl.uniform3fv(skinProg.u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(skinProg.u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    const balls = [], bones = gl.getUniformLocation(skinProg.p, 'uB'), hot = gl.getUniformLocation(skinProg.p, 'uHot');
    for (const b of bodies) {
      if (!b.skin) { balls.push(b.p[0], b.p[1], b.p[2], b.r, b.r, b.r, ...b.col, 1, b.p[0], b.p[1], b.p[2], b.r, b.r, b.r, 0); continue; }
      gl.uniform1i(skinProg.u.uHand, b.hand); if (b.hand) gl.enable(gl.CULL_FACE); else gl.disable(gl.CULL_FACE); gl.uniform1f(skinProg.u.uPinch, b.pinch || 0); gl.uniform1fv(hot, b.hot || new Float32Array(25)); gl.uniformMatrix4fv(bones, false, b.bones);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, b.skin.tex); gl.uniform1i(skinProg.u.uTex, 0); gl.bindVertexArray(b.skin.vao); gl.drawElements(gl.TRIANGLES, b.skin.n, gl.UNSIGNED_INT, 0);
    }
    gl.disable(gl.CULL_FACE);
    if (balls.length) {
      gl.useProgram(meshProg.p); gl.uniformMatrix4fv(meshProg.u.uProj, false, proj); gl.uniformMatrix4fv(meshProg.u.uView, false, view); gl.uniformMatrix4fv(meshProg.u.uModel, false, M.ident());
      gl.uniform1i(meshProg.u.uHi, -1); gl.uniform1i(meshProg.u.uSel, -1); gl.uniform1f(meshProg.u.uWave, -99); gl.uniform1f(meshProg.u.uMorph, 1); gl.uniform1f(meshProg.u.uTime, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, dots.ib); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(balls), gl.STREAM_DRAW); gl.bindVertexArray(dots.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, dots.count, balls.length / 17);
    }
    gl.bindVertexArray(null);
  }

  function headFrom(pose) { const p = pose.transform.position, m = pose.transform.matrix, x = -m[8], z = -m[10], l = Math.hypot(x, z) || 1; S.lastHeadPose = { p: [p.x, p.y, p.z], fw: [x / l, 0, z / l], look: [x, -m[9], z] }; }
  let lastXR = 0, xrErrCount = 0;
  function frameXR(now, frame) {
    const session = frame.session;
    session.requestAnimationFrame(frameXR);
    // Vision Pro counts a frame's time from another start than performance.now(), which every
    // timer here uses: the blink on entering would never end and the view would stay black.
    now = performance.now();
    try {
      S.xrFrame = frame; S.frameNo = (S.frameNo || 0) + 1;
      // Fewer pixels at the lens edges: a headset may ignore this until frames are running.
      if (S.frameNo % 200 === 5) { const b = session.renderState.baseLayer; if (b && 'fixedFoveation' in b && b.fixedFoveation !== 1) b.fixedFoveation = 1; }
      post.active = false; S.deferLabels = false;
      const dt = Math.min(0.1, lastXR ? (now - lastXR) / 1000 : 0.016); lastXR = now;
      countFrame(now);
      rideStep(dt);
      physStep(dt);
      if (S.mode === 'immersive-ar') arFrame(frame);
      updatePlacementReticle(frame);
      if (S.session) {
        const pk = placeKey();
        if (S.lastPlaceKey && S.lastPlaceKey !== pk) { enterPlace(); S.needPlace = !ar.lockModel && !inside.on; S.placeUntil = now + 4000; }
        S.lastPlaceKey = pk;
      }
      safely('sticks', () => { watchDowns(frame); sticks(frame, dt); });
      if (![...rig.pos, rig.yaw, ...place.pos, place.scale].every(Number.isFinite) || Math.hypot(...rig.pos) > 400) { rig.pos = [0, 0, 0]; rig.yaw = 0; rigApply(); S.lastHeadPose = null; air.v = [0, 0, 0]; dive.on = false; inside.on = false; grabs.clear(); S.needPlace = true; return; }
      const pose0 = frame.getViewerPose(S.refSpace);
      if (pose0) headFrom(pose0);
      if (pose0) centre();
      // A scene that is still arriving changes size: fit it again until it stands still.
      const bk = Math.round((hall.on ? hall.top : 0) * 20) + ':' + hall.on + ':' + S.source + ':' + S.style + ':' + S.nodes.has('ca0') + (S.family === 'network' ? S.state.model + Math.round(modelBox().r * 10) : '');
      if (bk !== S.boxKey) { const what = S.style + '|' + S.source + (S.family === 'network' ? '|' + S.state.model : ''), other = S.boxStyle !== what; S.boxStyle = what; S.boxKey = bk; if ((other || now < (S.placeUntil || 0)) && !ar.lockModel && !inside.on && !grabs.size) S.needPlace = true; }
      if (S.needPlace && pose0) placeFront();
      if (pose0) { holdStep(frame, pose0); if (S.mode === 'immersive-ar') scanMarker(frame, pose0); }
      safely('hands', () => updateGrabs(frame, dt));
      diveStep(frame, Math.min(0.05, dt)); playStep(now); safely('journey', () => journeyStep(Math.min(0.05, dt)));
      const pose = frame.getViewerPose(S.refSpace);
      if (!pose) return;
      const layer = session.renderState.baseLayer;
      if (!layer) return;
      const hp = pose.transform.position;
      headFrom(pose);
      S.headModel = M.point(M.invert(modelMatrix()), [hp.x, hp.y, hp.z]).map((v) => Math.round(v * 100) / 100);
      const extraLines = []; bodies.length = 0;
      S.frame = frame;
      let hover = null, menuHover = -1, menuCursor = null, menuHoverSrc = null;
      if (S.menuOpen) { placeMenu(frame); pokeMenu(frame); }
      dragStep(frame); vconPlace(frame); tokTick(dt); dockPlace(dt); dockPoke(frame);
      if (S.frameNo % 20 === 0) tellChange();
      if (S.frameNo % 90 === 0 && S.connected && placesOn()) askExhibits();
      if (S.family === 'way' && inside.on && S.frameNo > 200) { if (!store.get('modeldive.walked')) { store.set('modeldive.walked', '1'); toast(T('Press the path to walk there. The left stick walks too.'), 9000); } }
      else if (!S.helped && S.inputs && S.frameNo > 200 && !inLobby()) { S.helped = true; if (!store.get('modeldive.helped')) toast(T(/controllers/.test(S.inputs) ? 'Left stick: closer and around it. A and B: down and up. Grips: move and resize it. X: go inside' : 'One hand: turn around it, come closer, go up and down. Two hands: move it and resize it'), 9000); store.set('modeldive.helped', '1'); }
      let dockHover = -1, placeHover = null;
      for (const src of session.inputSources) {
        const ray = rayOf(src, frame);
        if (ray && src.targetRayMode !== 'transient-pointer') {
          const mh = pickMenu(ray.o, ray.d);
          aimAt(src, mh ? mh.menu : -1);
          if (mh && (!menuHoverSrc || src === S.primary)) { menuHover = mh.menu; menuCursor = [mh.px, mh.py]; menuHoverSrc = src; }
          const dk = !mh && dockPick(ray.o, ray.d); if (dk) { dockHover = dk.dock; dock.aims.set(src, { i: dk.dock, at: now }); }
          let hit = mh || pick(ray.o, ray.d); if (!hit && !dk) { const q = pickPlace(ray.o, ray.d); if (q) { placeHover = q.place; hit = { t: q.t / place.scale }; } }
          if (hit && hit.node) hover = hit.node.id; lits.set(src, { hit: hit && hit.node ? hit : null, at: performance.now() });
          const l = dk ? dk.t : hit ? (mh ? hit.t : hit.t * place.scale) : 1.5;
          const end = [ray.o[0] + ray.d[0] * l, ray.o[1] + ray.d[1] * l, ray.o[2] + ray.d[2] * l];
          const c = mh ? [0.45, 0.88, 1.0] : hit ? [1.0, 0.84, 0.5] : [0.8, 0.88, 1.0], from = [ray.o[0] + ray.d[0] * 0.06, ray.o[1] + ray.d[1] * 0.06, ray.o[2] + ray.d[2] * 0.06];
          if (jump.src !== src && (hit || !src.hand)) extraLines.push(...from, ...c, 0.75, ...end, ...c, hit ? 0.35 : 0);
          if (hit) bodies.push({ p: end, r: Math.max(0.003, l * 0.0045), col: c });
        }
        drawControllerOrHand(src, frame, extraLines);
      }
      if (dockHover !== dock.hover && dockHover >= 0 && S.primary) haptic(S.primary, 0.1); dock.hover = dockHover; S.placeHover = placeHover;
      if (S.menuOpen) {
        const animBar = (S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected) && (now - (S.menuPaintAt || 0) > 66);
        if (menuHover !== S.menuHover) {
          if (menuHover >= 0 && menuHoverSrc) haptic(menuHoverSrc, 0.12);
          S.menuHover = menuHover; S.menuCursor = menuCursor; S.menuDirty = true;
        } else if (S.vtab === 'learn') { S.menuCursor = menuCursor;
        } else if (animBar) {
          S.menuCursor = menuCursor; S.menuPaintAt = now; S.menuDirty = true;
        }
      } else if (S.menuHover !== -1 || S.menuCursor) {
        S.menuHover = -1; S.menuCursor = null;
      }
      if (hover !== S.hover) { S.hover = hover; labels.key = ''; S.labelsDirty = true; }
      jumpArc(frame, extraLines);
      extraLines.push(...peerLines(), ...arExtras());
      const ll = linkLines(); if (ll.length) { const mm = modelMatrix(); for (let i = 0; i < ll.length; i += 7) { const w = M.point(mm, [ll[i], ll[i + 1], ll[i + 2]]); ll[i] = w[0]; ll[i + 1] = w[1]; ll[i + 2] = w[2]; } extraLines.push(...ll); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
      gl.disable(gl.SCISSOR_TEST);
      gl.disable(gl.CULL_FACE);
      gl.colorMask(true, true, true, true);
      gl.depthMask(true);
      gl.depthFunc(gl.LESS);
      gl.viewport(0, 0, layer.framebufferWidth, layer.framebufferHeight);
      // Passthrough dimming (mixed mode): 0 = full passthrough, up to 0.9 = nearly VR.
      if (S.mode === 'immersive-ar') gl.clearColor(0, 0, 0, ar.dim); else gl.clearColor(...BG(), 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      for (const view of pose.views) {
        const vp = layer.getViewport(view);
        if (!vp || vp.width <= 0 || vp.height <= 0) continue;
        gl.viewport(vp.x, vp.y, vp.width, vp.height);
        if (S.mode === 'immersive-ar') occludeWithDepth(frame, view);
        drawScene(view.projectionMatrix, view.transform.inverse.matrix, extraLines);
        drawPlaces(view.projectionMatrix, view.transform.inverse.matrix, now / 1000); drawGuide(view.projectionMatrix, view.transform.inverse.matrix);
        if (!inLobby()) { drawInOut(view.projectionMatrix, view.transform.inverse.matrix); drawStep(view.projectionMatrix, view.transform.inverse.matrix); drawData(view.projectionMatrix, view.transform.inverse.matrix); drawNetSay(view.projectionMatrix, view.transform.inverse.matrix); drawTok(view.projectionMatrix, view.transform.inverse.matrix); drawKey(view.projectionMatrix, view.transform.inverse.matrix); drawRun(view.projectionMatrix, view.transform.inverse.matrix); drawJourney(view.projectionMatrix, view.transform.inverse.matrix); }
        drawDock(view.projectionMatrix, view.transform.inverse.matrix);
        drawRadial(view.projectionMatrix, view.transform.inverse.matrix);
        drawNote(view.projectionMatrix, view.transform.inverse.matrix);
        if (comfort.k > 0.02) drawComfort(comfort.k);
        const dark = 1 - (now - blink.at) / 260; if (dark > 0) drawComfort(1, dark);
      }
    } catch (err) {
      if (xrErrCount++ < 3) { console.error('XR frame error:', err); toast(T('Error') + ': ' + (err && err.message ? err.message : err)); }
    }
  }
  // Depth occlusion in AR (round six, where the browser gives depth sensing): before the scene,
  // a full-screen pass writes the real room's depth into the depth buffer (no colour), so a real
  // hand, chair or wall in front of a part hides it. GPU depth (a texture) or CPU depth (copied
  // into a float texture); luminance-alpha / unsigned-short are 16-bit raw values.
  const depthProg = compile(quadVs, `in vec2 vUv; uniform highp sampler2D uDepth; uniform mat4 uUvXf; uniform mat4 uProj; uniform float uRaw; uniform int uPacked; out vec4 o;
    void main() {
      vec2 uv = (uUvXf * vec4(vUv.x, 1.0 - vUv.y, 0.0, 1.0)).xy;
      vec4 t = texture(uDepth, uv);
      float m = (uPacked == 1 ? (t.r * 255.0 + t.a * 255.0 * 256.0) : t.r) * uRaw;
      if (m <= 0.0) discard;
      vec4 c = uProj * vec4(0.0, 0.0, -m, 1.0);
      gl_FragDepth = clamp(c.z / c.w * 0.5 + 0.5, 0.0, 1.0);
      o = vec4(0.0);
    }`);
  const depthCpu = { tex: null, buf: null };
  function occludeWithDepth(frame, view) {
    if (!ar.depth || S.quality === 'fast') return;
    let tex = null, packed = 0, raw = 1, xf = null;
    try {
      if (frame.session.depthUsage === 'gpu-optimized') {
        ar.binding = ar.binding || new XRWebGLBinding(frame.session, gl);
        const d = ar.binding.getDepthInformation(view); if (!d || d.textureType === 'texture-array') return;
        tex = d.texture; raw = d.rawValueToMeters; xf = d.normDepthBufferFromNormView.matrix; packed = frame.session.depthDataFormat === 'float32' ? 0 : 1;
      } else {
        const d = frame.getDepthInformation(view); if (!d) return;
        const n = d.width * d.height, src = frame.session.depthDataFormat === 'float32' ? new Float32Array(d.data) : new Uint16Array(d.data);
        if (!depthCpu.buf || depthCpu.buf.length !== n) depthCpu.buf = new Float32Array(n);
        for (let i = 0; i < n; i++) depthCpu.buf[i] = src[i];
        depthCpu.tex = depthCpu.tex || gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, depthCpu.tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, d.width, d.height, 0, gl.RED, gl.FLOAT, depthCpu.buf);
        for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
        tex = depthCpu.tex; raw = d.rawValueToMeters; xf = d.normDepthBufferFromNormView.matrix;
      }
    } catch (_) { ar.depth = false; return; }
    gl.useProgram(depthProg.p); gl.colorMask(false, false, false, false); gl.depthFunc(gl.ALWAYS);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1i(depthProg.u.uDepth, 0);
    gl.uniformMatrix4fv(depthProg.u.uUvXf, false, xf); gl.uniformMatrix4fv(depthProg.u.uProj, false, view.projectionMatrix);
    gl.uniform1f(depthProg.u.uRaw, raw); gl.uniform1i(depthProg.u.uPacked, packed);
    gl.bindVertexArray(labels.vao); gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.colorMask(true, true, true, true); gl.depthFunc(gl.LESS);
    ar.occluded = (ar.occluded || 0) + 1;
  }
  // Comfort vignette (locomotion): a soft dark ring over each eye, strength 0..1.
  const comfort = { on: store.get('modeldive.comfort') !== 'off', k: 0 };
  const comfortProg = compile(quadVs, `in vec2 vUv; uniform float uK, uAll; out vec4 o; void main() { vec2 d = vUv - 0.5; float r = length(d) * 2.0; float a = smoothstep(0.95 - 0.35 * uK, 1.25 - 0.3 * uK, r) * uK; o = vec4(0.05, 0.085, 0.15, uAll > 0.0 ? uAll : a); }`);
  function drawComfort(k, all) {
    gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(comfortProg.p); gl.uniform1f(comfortProg.u.uK, k); gl.uniform1f(comfortProg.u.uAll, all || 0);
    gl.bindVertexArray(labels.vao); gl.drawArrays(gl.TRIANGLES, 0, 6);
    gl.enable(gl.DEPTH_TEST);
  }

