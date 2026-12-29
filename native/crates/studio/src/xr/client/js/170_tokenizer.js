  // How a text becomes numbers, as four steps going up and away from you: the letters; the letters
  // joining pair by pair, in the order the tokenizer learned; the number of each piece; and the row
  // of values that number picks. A column keeps its colour and its place on every step.
  const tok = { on: false, text: '', data: null, asked: '', at: 0, step: 0, page: 0, rows: [], key: [], cables: new Map() };
  const TOK_C = ['#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c4a2ff', '#ffd479', '#7de3ff', '#a3e635'], TOK_FIT = 25;
  function tokSay(text) { tok.text = text; tok.data = null; tok.asked = ''; tok.page = 0; const a = viewAction('tokenize'); if (a) ask(a.name, { text }); }
  function tokTick(dt) {
    const want = !!S.session && S.mode !== '2d' && S.source === 'Tokenization space' && !inside.on && !inLobby() && !focus.stack.length && !!tok.data;
    if (S.session && S.source === 'Tokenization space') { const text = tok.text || (tok.text = asked(S.lastPrompt || '') || 'The tokenizer splits unbelievable words'); if (tok.asked !== text && S.connected) { tok.asked = text; ask('spaces.tokenize', { text }, (r) => { if (r && r.words && tok.asked === text) { tok.data = r; tok.pages = tokPages(r); tok.page = 0; tok.step = 0; tok.at = 0; tok.key = []; } }); } }
    if (want !== tok.on) { tok.on = want; if (want) { S.play = true; tok.step = 0; tok.at = 0; } S.dirty = true; near.key = ''; S.labelsDirty = true; tok.c = null; labels.key = ''; } if (!want || S.menuOpen) return;
    const W = tok.pages[tok.page], most = Math.max(...W.map((w) => w.steps.length)), all = most + 5; if (S.play) tok.at += dt * S.speed; if (tok.at > 0.9) { tok.at = 0; if (++tok.step > all) { tok.step = 0; tok.page = (tok.page + 1) % tok.pages.length; } }
    tok.most = most;
  }
  const tokPages = (r) => { const P = [[]]; let n = 0; for (const w of r.words) { const l = w.chars.length + 0.6; if (n && n + l > TOK_FIT) { P.push([]); n = 0; } P[P.length - 1].push(w); n += l; } return P; };
  function drawTok(proj, view) {
    const h = S.lastHeadPose; if (!tok.on || !h || S.menuOpen) return; const words = tok.pages[tok.page], n = words.reduce((a, w) => a + w.chars.length + 0.6, 0), u = Math.min(84, 1960 / n), x0 = (2048 - n * u) / 2;
    if (!tok.c) { tok.c = [h.p[0] + h.fw[0] * 1.55, h.p[1], h.p[2] + h.fw[2] * 1.55]; tok.f = [...h.fw]; }
    // Where every piece stands now, letter by letter.
    const L = []; let x = x0; const T4 = [];
    for (const w of words) {
      let sym = w.chars.map((ch, i) => ({ a: i, b: i + 1, t: ch })); const k = Math.min(w.steps.length, tok.step); for (let i = 0; i < k; i++) { const q = w.steps[i], l = sym[q.at], r = sym[q.at + 1]; if (l && r) sym.splice(q.at, 2, { a: l.a, b: r.b, t: q.text, now: i === tok.step - 1 }); }
      const X = (a, b) => (w.rtl ? [x + (w.chars.length - b) * u, (b - a) * u] : [x + a * u, (b - a) * u]); w.chars.forEach((ch, i) => L.push([...X(i, i + 1), ch])); let a = 0; const P = w.path.map((b, i) => { const q = [...X(a, b), w.first + i, a, b]; a = b; return q; }); T4.push(...P);
      for (const q of sym) { const own = P.find((z) => z[3] <= q.a && z[4] >= q.b); L.push([...X(q.a, q.b), q.t, own ? own[2] : -1, q.now, 1]); } x += (w.chars.length + 0.6) * u;
    }
    const letters = L.filter((q) => q.length === 3), pieces = L.filter((q) => q.length > 3), ids = tok.step > tok.most, rows = tok.step > tok.most + 1, col = (k) => TOK_C[k % TOK_C.length], clean = (t) => String(t).replace(/␣/g, '␣').replace(/[₀-₉]/g, '');
    const said = words.flatMap((w) => (tok.step >= 1 && w.steps[tok.step - 1] ? [w.steps[tok.step - 1]] : [])).sort((a, b) => a.rank - b.rank)[0];
    const heads = [[T('Your text, letter by letter'), ''], [T('Letters that often stand together are joined'), ids ? T('Done: these are its pieces') : said ? '“' + said.text + '” · ' + T('pair number') + ' ' + (said.rank + 1).toLocaleString() : ''], [T('Every piece has a number in the vocabulary'), tok.data.vocab.toLocaleString() + ' ' + T('pieces in all')], [T('The number picks a row of values: that is what the model reads'), '']];
    const f = tok.f, rt = [-f[2], 0, f[0]], W = 0.92, H = W * 300 / 2048, quad = (c, U, V, tex, a) => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.uniform1f(quadProg.u.uAlpha, a); gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, U); gl.uniform3fv(quadProg.u.uV, V); gl.drawArrays(gl.TRIANGLES, 0, 6); };
    const at = (i) => [tok.c[0] + f[0] * i * 0.07, tok.c[1] - 0.3 + i * 0.32, tok.c[2] + f[2] * i * 0.07];
    gl.activeTexture(gl.TEXTURE0);
    for (let i = 0; i < 4; i++) {
      const key = [tok.asked, tok.page, i === 0 ? '' : i === 1 ? tok.step : i === 2 ? ids : rows, S.lang, S.nodes.size].join('|'); if (!tok.rows[i]) { const cv = document.createElement('canvas'); cv.width = 2048; cv.height = 300; tok.rows[i] = { cv, tex: gl.createTexture() }; } if (tok.key[i] === key) continue; tok.key[i] = key;
      const c = tok.rows[i].cv.getContext('2d'); c.clearRect(0, 0, 2048, 300); c.textBaseline = 'middle'; c.fillStyle = 'rgba(12,20,38,0.90)'; c.beginPath(); c.roundRect(4, 4, 2040, 292, 34); c.fill(); c.strokeStyle = 'rgba(125,180,255,0.45)'; c.lineWidth = 4; c.stroke();
      const rtl = document.documentElement.dir === 'rtl'; c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = rtl ? 'right' : 'left'; c.fillStyle = '#7de3ff'; c.font = '700 44px system-ui, sans-serif'; c.fillText((i + 1) + '   ' + heads[i][0], rtl ? 2006 : 42, 52, 1300); c.textAlign = rtl ? 'left' : 'right'; c.fillStyle = '#ffd479'; c.fillText(heads[i][1], rtl ? 42 : 2006, 52, 680); c.textAlign = 'center'; c.direction = 'ltr';
      const block = (a, w, t, fill, lit, tall = 128) => { c.fillStyle = 'rgba(0,0,0,0.45)'; c.beginPath(); c.roundRect(a + 3, 106, w - 6, tall + 16, 14); c.fill(); c.fillStyle = fill; c.beginPath(); c.roundRect(a + 3, 100, w - 6, tall, 14); c.fill(); c.fillStyle = 'rgba(255,255,255,0.22)'; c.beginPath(); c.roundRect(a + 8, 104, w - 16, 12, 6); c.fill(); if (lit) { c.strokeStyle = '#ffffff'; c.lineWidth = 7; c.beginPath(); c.roundRect(a + 3, 100, w - 6, tall, 14); c.stroke(); } c.fillStyle = '#081222'; let z = 58; c.font = '700 ' + z + 'px system-ui, sans-serif'; const m = c.measureText(t).width; if (m > w - 16) { z = Math.max(20, z * (w - 16) / m); c.font = '700 ' + z + 'px system-ui, sans-serif'; } c.fillText(t, a + w / 2, 100 + tall / 2 + 4, w - 10); };
      if (i === 0) for (let q = 0; q < letters.length; q++) { let [a, w, t] = letters[q]; while (q + 1 < letters.length && /[₂-₉]$/.test(letters[q + 1][2])) { q++; a = Math.min(a, letters[q][0]); w += letters[q][1]; } block(a, w, clean(t), '#c9d8ee'); }   // a letter kept as two or more bytes is one letter here
      if (i === 1) for (const [a, w, t, k, now] of pieces) block(a, w, /[₁-₉]$/.test(t) ? t : clean(t), k >= 0 && (now || ids || t.length > 1) ? col(k) : '#8fa3bf', now);
      if (i === 2) for (const [a, w, k] of T4) { if (ids) block(a, w, String((tok.data.tokens[k] || {}).id ?? ''), col(k)); else { c.strokeStyle = 'rgba(140,170,215,0.4)'; c.lineWidth = 3; c.setLineDash([10, 8]); c.beginPath(); c.roundRect(a + 5, 102, w - 10, 124, 14); c.stroke(); c.setLineDash([]); } }
      if (i === 3) for (const [a, w, k] of T4) { const id = (tok.data.tokens[k] || {}).id, e = [...S.nodes.values()].find((q) => q.k === 'panel' && q.t && q.t.unit === id && q.v && q.v.length), v = e ? e.v : null, m = Math.max(2, Math.floor((w - 12) / 26)); for (let r = 0; r < 5; r++) for (let q = 0; q < m; q++) { const g = v ? v[(r * m + q) % v.length] : null; c.fillStyle = !rows || g == null ? 'rgba(140,170,215,0.16)' : 'rgb(' + spectrum(0.5 + Math.max(-0.5, Math.min(0.5, g * 0.5 / (tokMax(v) || 1)))).map((z) => Math.round(z * 255)).join(',') + ')'; c.beginPath(); c.roundRect(a + 6 + q * (w - 12) / m, 98 + r * 32, (w - 12) / m - 3, 28, 5); c.fill(); } c.fillStyle = col(k); c.fillRect(a + 6, 266, w - 12, 8); }
      gl.bindTexture(gl.TEXTURE_2D, tok.rows[i].tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tok.rows[i].cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1i(quadProg.u.uTex, 0); gl.bindVertexArray(labels.vao); gl.disable(gl.CULL_FACE);
    for (let i = 3; i >= 0; i--) {
      const c = at(i), U = rt.map((v) => v * W), V = [0, H, 0]; gl.depthMask(false); quad(c, U, V, tok.rows[i].tex, 1); gl.depthMask(true); const on = i === 0 ? tok.step > 0 : i === 1 ? ids : rows; if (i > 2 || !on) continue;
      // A band from each piece to its place on the next step.
      const d = at(i + 1); for (const [a, w, k] of T4) { const e = ((a + w / 2) / 1024 - 1) * W, A = [c[0] + rt[0] * e, c[1] + H, c[2] + rt[2] * e], B = [d[0] + rt[0] * e, d[1] - H, d[2] + rt[2] * e], mid = A.map((v, q) => (v + B[q]) / 2), half = B.map((v, q) => (v - A[q]) / 2), g = w / 2048 * W * 0.42; quad(mid, rt.map((v) => v * g), half, tokSolid(col(k)), 0.55); }
    }
    gl.uniform1f(quadProg.u.uAlpha, 1);
  }
  const tokMax = (v) => { let m = 0; for (const x of v) m = Math.max(m, Math.abs(x)); return m; };
  function tokSolid(c) { let t = tok.cables.get(c); if (!t) { t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([...hex(c).map((v) => Math.round(v * 255)), 255])); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); tok.cables.set(c, t); } return t; }
