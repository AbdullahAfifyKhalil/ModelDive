  // Datasets: what is written on the cards, the signs and the two boards, all in one picture, and
  // laid on them from both sides. Written again only when the words change; it follows a card that
  // moves or is held.
  const written = (n) => n.k === 'island' || n.k === 'point' && !!n.b && !!n.l || n.id === 'about' || n.id === 'how' || !!n.b && /^(lg\d+|col\d+|rest)$/.test(n.id);
  const pages = { key: '', at: -1, tex: null, cv: null, list: [], was: new Map(), n: 0, vao: null, b: null, held: false };
  const pageProg = compile(
    `layout(location=0) in vec3 aPos; layout(location=1) in vec2 aUv; uniform mat4 uProj, uView, uModel; out vec2 vUv; void main() { vUv = aUv; gl_Position = uProj * uView * uModel * vec4(aPos, 1.0); }`,
    `in vec2 vUv; uniform sampler2D uTex; out vec4 o; void main() { o = texture(uTex, vUv); if (o.a < 0.02) discard; }`);
  function pageWords(c, text, x, y, w, h, most, least, weight, ink) {
    // The largest letters with which all of it fits; cut only when even the smallest do not do.
    const rtl = /[\u0590-\u08ff]/.test(text), parts = String(text).split('\n'); let size = most, rows = [];
    for (; ; size -= 1) {
      c.font = weight + ' ' + size + 'px system-ui, sans-serif'; rows = [];
      for (const p of parts) { let row = ''; for (const q of p.split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > w) { rows.push(row); row = q; } else row = row ? row + ' ' + q : q; } rows.push(row); }
      if (size <= least || (rows.length + (parts.length - 1) * 0.3) * size * 1.22 <= h && rows.every((r) => c.measureText(r).width <= w)) break;
    }
    const fit = Math.max(1, Math.floor(h / (size * 1.22))); if (rows.length > fit) { rows.length = fit; rows[fit - 1] += ' …'; }
    c.fillStyle = ink; c.textAlign = rtl ? 'right' : 'left'; c.direction = rtl ? 'rtl' : 'ltr'; c.textBaseline = 'top'; rows.forEach((r, i) => c.fillText(r, rtl ? x + w : x, y + i * size * 1.22, w)); return rows.length * size * 1.22;
  }
  function pagesPaint(list) {
    const W = 2048, L = S.lightTheme, ink = L ? '#0f172a' : '#f2f6fc', soft = L ? '#334155' : '#c9d6e6', paper = L ? '#ffffff' : '#141c29';
    // Shelves: things of one height side by side.
    const size = (n) => (n.id === 'about' || n.id === 'how' ? [1020, 510] : n.k === 'point' ? (n.b[0] > 0.1 ? [252, 143] : [200, 114]) : [Math.min(1000, Math.round(52 * n.b[0] / n.b[1])), 52]);
    const all = list.map((n) => ({ n, z: size(n) })).sort((a, b) => b.z[1] - a.z[1]); let x = 0, y = 0, row = 0;
    for (const e of all) { if (x + e.z[0] > W) { x = 0; y += row + 4; row = 0; } e.x = x; e.y = y; x += e.z[0] + 4; row = Math.max(row, e.z[1]); }
    const H = Math.min(4096, y + row + 2); pages.cv = pages.cv || document.createElement('canvas'); pages.cv.width = W; pages.cv.height = H; const c = pages.cv.getContext('2d');
    for (const e of all) {
      const { n, x, y } = e, [w, h] = e.z; c.save(); c.beginPath(); c.rect(x, y, w, h); c.clip();
      if (n.k === 'panel') {
        c.fillStyle = paper; c.fillRect(x, y, w, h); c.fillStyle = n.id === 'about' ? '#5fd6a8' : '#7db4ff'; c.fillRect(x, y, w, 8);
        pageWords(c, n.l, x + 32, y + 28, w - 64, 60, 48, 26, '700', ink); pageWords(c, n.d || '', x + 32, y + 98, w - 64, h - 116, 42, 17, '500', soft);
      } else if (n.k === 'label') {
        const k = calm(hex(n.c)), pale = k[0] * 0.3 + k[1] * 0.59 + k[2] * 0.11 > 0.5; c.fillStyle = css(k); c.fillRect(x, y, w, h); pageWords(c, n.l, x + 14, y + 10, w - 28, 40, 34, 12, '700', pale ? '#0b1220' : '#ffffff');
      } else {
        c.fillStyle = paper; c.fillRect(x, y, w, h); const bars = (n.x || []).length > 14 && !n.g; let left = 10;
        if (n.g && n.v && n.g[1] % 3 === 0) {
          const ph = n.g[0], pw = n.g[1] / 3, im = document.createElement('canvas'); im.width = pw; im.height = ph; const d = im.getContext('2d'), q = d.createImageData(pw, ph); for (let i = 0; i < pw * ph; i++) { for (let j = 0; j < 3; j++) q.data[i * 4 + j] = n.v[i * 3 + j] * 255; q.data[i * 4 + 3] = 255; } d.putImageData(q, 0, 0);
          const k = Math.min((h - 8) / ph, (w - 8) * 0.62 / pw); c.imageSmoothingQuality = 'high'; c.drawImage(im, x + 4, y + (h - ph * k) / 2, pw * k, ph * k); left = pw * k + 12;
        }
        pageWords(c, n.l || '', x + left, y + 8, w - left - 8, bars ? h * 0.42 : h - 14, Math.round(h * 0.26), 11, '600', ink);
      }
      c.restore();
    }
    pages.tex = pages.tex || gl.createTexture(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pages.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, pages.cv); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    pages.list = all.map((e) => ({ id: e.n.id, uv: [(e.x + 0.5) / W, (e.y + 0.5) / H, (e.x + e.z[0] - 0.5) / W, (e.y + e.z[1] - 0.5) / H] }));
  }
  function drawRows(proj, view, model) {
    const now = performance.now(), t = Math.min(1, (now - morph.start) / 350), m = t * t * (3 - 2 * t), moving = t < 1 || phys.size > 0;
    if (pages.at !== morph.start || pages.seen !== S.lightTheme) {
      // The cards were laid out anew: from where each one is seen now to its new place.
      const list = [...S.nodes.values()].filter((n) => n.k !== 'island' && written(n) && visible(n)), key = (S.lightTheme ? 'L' : 'D') + list.map((n) => n.id + n.l + (n.k === 'panel' ? n.d : '') + (n.k === 'label' ? n.c + n.b[0].toFixed(3) : n.b[0] > 0.1) + (n.g ? S.title + S.source : '')).join('|');
      const from = pages.to || new Map(); pages.was = from; pages.to = new Map(list.map((n) => [n.id, [...n.p, ...n.b]])); pages.at = morph.start; pages.seen = S.lightTheme; pages.fresh = true;
      if (key !== pages.key) { pages.key = key; pagesPaint(list); }
    }
    if (!pages.list.length) return;
    if (!pages.vao) { pages.vao = gl.createVertexArray(); pages.b = gl.createBuffer(); gl.bindVertexArray(pages.vao); gl.bindBuffer(gl.ARRAY_BUFFER, pages.b); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 20, 0); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 20, 12); }
    if ((moving || pages.fresh) && pages.frame !== S.frameNo || pages.frame === undefined) {
      const v = [];
      for (const e of pages.list) {
        const b = pages.to.get(e.id), n = S.nodes.get(e.id); if (!b || !n) continue; const a = pages.was.get(e.id) || b, q = b.map((x, i) => a[i] + (x - a[i]) * m), off = phys.size ? offsetOf(e.id) : null, k = S.scale[e.id] || 1, [u0, v0, u1, v1] = e.uv;
        if (off) for (let i = 0; i < 3; i++) q[i] += off[i];
        const board = n.k === 'panel', edge = board ? 1 : n.k === 'label' ? 1 : 0.94, w = q[3] * k * edge, h = q[4] * k * (board || n.k === 'label' ? 1 : 0.9);
        for (const s of [1, -1]) { const z = q[2] + s * (q[5] * k + 0.0012), P = [[-s * w, h, u0, v0], [-s * w, -h, u0, v1], [s * w, -h, u1, v1], [s * w, h, u1, v0]]; for (const i of [0, 1, 2, 0, 2, 3]) v.push(q[0] + P[i][0], q[1] + P[i][1], z, P[i][2], P[i][3]); }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, pages.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW); pages.n = v.length / 5; pages.frame = S.frameNo; pages.fresh = moving;
    }
    gl.useProgram(pageProg.p); for (const [k, v] of [['uProj', proj], ['uView', view], ['uModel', model]]) gl.uniformMatrix4fv(pageProg.u[k], false, v); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, pages.tex); gl.uniform1i(pageProg.u.uTex, 0); gl.bindVertexArray(pages.vao); gl.drawArrays(gl.TRIANGLES, 0, pages.n); gl.bindVertexArray(null);
  }
  // A row as people read it: its words, then its numbers; not the file's own notation.
  function rowText(d) {
    let o = null; try { o = JSON.parse(String(d)); } catch (_) { return String(d).split('\n')[0]; } if (!o || typeof o !== 'object') return String(o);
    const e = Object.entries(o).filter(([k, v]) => v != null && typeof v !== 'object' && k[0] !== '_'), words = e.filter(([k, v]) => typeof v === 'string' && k !== 'label').map(([, v]) => v), nums = e.filter(([, v]) => typeof v === 'number').map(([k, v]) => k + ' ' + (Number.isInteger(v) ? v : v.toFixed(2)));
    return [...words, ...nums, ...(o.label != null ? [String(o.label)] : [])].join('  ·  ');
  }
  // The row, sign or island you point at, in full: what it says, its group, and why it is marked.
  function drawData(proj, view) {
    if (rich.kind === 'molecule' && S.mode !== '2d' && !inside.on) {
      const b = modelBox(), c = b.c || [0, 0, 0], p = rich.pick && S.nodes.get(rich.pick); const near = p ? touching(p) : [];
      const t = (S.nodes.get('title') || {}).l || S.title; drawTag(proj, view, 'mol', t, p ? p.l + (near.length ? '  ↔  ' + near.join(', ') : '') : ' ', '#ff8fb1', [c[0], b.hi + 0.17 / place.scale, c[2]], 0.062); return;
    }
    if (rich.kind !== 'data' || S.mode === '2d' || inside.on) return;
    const n = S.nodes.get(S.hover) || S.nodes.get(S.selected); if (!n || !n.d || n.k === 'panel' || !(n.k === 'point' || written(n))) return;
    const board = S.nodes.get('about'), b = modelBox(), c = b.c || [0, 0, 0], L = String(n.d).split('\n'), [head, text] = n.k === 'point' ? [L[1] || '', [L[0], ...L.slice(2)].join('  —  ')] : [n.l, L.join('  —  ')];
    drawTag(proj, view, 'data', head, text.length > 190 ? text.slice(0, 189) + '…' : text, n.c, [c[0], (board ? board.p[1] + board.b[1] : b.hi) + 0.14, board ? board.p[2] : c[2]], 0.095);
  }
  function drawInOut(proj, view) {
    if (!hall.on || S.mode === '2d' || S.session && !inside.on || (dive.on || S.session) && S.menuOpen) return;   // outside, in a headset, the card says it
    let inp = '', out = ''; for (const i of hall.ang.keys()) { const n = S.nodes.get('t' + i); if (!n || n.c !== '#96beff' && i > hall.stage) continue; if (n.c === '#96beff') inp += n.l || ''; else out += n.l || ''; }
    const lg = S.nodes.get('P.logits'), next = lg && lg.d ? stripPct(lg.d.split(' · ')[0]) : '', high = (dive.on ? 0.05 : 0.09) * place.scale;
    // On the side of the model you stand on, in front of its rings.
    const h = M.point(M.invert(modelMatrix()), S.lastHeadPose.p), a = Math.atan2(h[2], h[0]), rim = (y) => (inside.on ? [0, y, 0] : [Math.cos(a) * hall.R * 1.2, y, Math.sin(a) * hall.R * 1.2]);
    drawTag(proj, view, 'in', T('Prompt') + ' ↑', S.lastPrompt || asked(inp), '#7db4ff', rim(hall.Y(0) - 0.13), high);
    drawTag(proj, view, 'out', '↑ ' + T('Output'), (out + (next && S.state.busy ? ' ▸' + next : '')).trim(), '#ffd479', rim(hall.top + 0.2), high * 1.2);
  }
  function drawRadial(proj, view) {
    if (!radial.on) return;
    gl.useProgram(quadProg.p);
    gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 0.97);
    gl.activeTexture(gl.TEXTURE0); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, radialTexture());
    gl.uniform3fv(quadProg.u.uC, radial.c); gl.uniform3fv(quadProg.u.uU, radial.u.map((x) => x * 0.11)); gl.uniform3fv(quadProg.u.uV, radial.v.map((x) => x * 0.11));
    gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
