  // ------------------------------------------------------------------------------------------
  // Round eight: the console inside the headset. The 2-D page's console is DOM; in a headset
  // the same readings are painted on a lectern that stands in front of you, below eye level and
  // tilted back (it follows when you walk or turn away from it): the room's title, the text
  // with each token's confidence, the next token's top five, the guess after every layer, what
  // the interventions did — or, in the other rooms, the answer and what was heard. The headset
  // menu's World map tab lists the rooms next door, Walk in / Overview and this console's switch.

  const vcon = { on: store.get('modeldive.vcon') === '1', pose: null, tex: null, key: '', at: 0, cv: document.createElement('canvas') };
  vcon.cv.width = 1024; vcon.cv.height = 512; vcon.ctx = vcon.cv.getContext('2d');
  function vconPlace(frame) {
    if (!vcon.on || vcon.pose) return;
    const h = S.lastHeadPose; if (!h) return;
    // Upright beside the model, turned to you; inside, ahead of you to the left.
    const rt = [-h.fw[2], 0, h.fw[0]], b = modelBox(), ahead = inside.on ? 1.3 : 1.0, side = inside.on ? -0.85 : Math.min(1, b.r * place.scale + 0.22);
    const c = [h.p[0] + h.fw[0] * ahead + rt[0] * side, h.p[1] - (inside.on ? 0.1 : 0.16), h.p[2] + h.fw[2] * ahead + rt[2] * side];
    const to = norm([h.p[0] - c[0], 0, h.p[2] - c[2]]);
    vcon.pose = { c, u: [to[2] * 0.4, 0, -to[0] * 0.4], v: [0, 0.2, 0], eye: h.p[1] };
  }
  function vconTexture() {
    const now = performance.now(), lg = S.nodes.get('P.logits'), cmp = S.nodes.get('P.compare'), ans = S.nodes.get('P.classes') || S.nodes.get('P.labels'), txt = S.nodes.get('P.text');
    const key = (S.lightTheme ? 'L' : 'D') + S.title + '|' + hall.stage + '|' + hall.ang.size + '|' + (lg ? lg.d : '') + '|' + (cmp ? cmp.d : '') + '|' + (ans ? ans.d : '') + '|' + (txt ? txt.d : '') + '|' + S.state.busy + '|' + S.state.layer + '|' + (S.nodes.has('LT1') ? S.nodes.get('LT1').l : '');
    if (vcon.tex && (key === vcon.key || now - vcon.at < (S.state && S.state.busy ? 200 : 250))) return vcon.tex;
    vcon.key = key; vcon.at = now;
    const c = vcon.ctx, W = 1024, H = 512, light = S.lightTheme, ink = light ? '#1f2328' : '#e6edf3', mut = light ? '#59636e' : '#8b949e', acc = light ? '#c96a00' : '#38bdf8', rtl = document.documentElement.dir === 'rtl';
    c.clearRect(0, 0, W, H); c.fillStyle = light ? 'rgba(246,248,250,0.96)' : 'rgba(10,16,28,0.94)'; c.beginPath(); c.roundRect ? c.roundRect(0, 0, W, H, 28) : c.rect(0, 0, W, H); c.fill();
    c.strokeStyle = S.state && S.state.busy ? 'rgba(56,189,248,0.65)' : (light ? 'rgba(15,23,42,0.14)' : 'rgba(56,189,248,0.34)'); c.lineWidth = 3; c.beginPath(); c.roundRect ? c.roundRect(2, 2, W - 4, H - 4, 26) : c.rect(2, 2, W - 4, H - 4); c.stroke();
    c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'start'; c.textBaseline = 'middle';
    const X = (x) => (rtl ? W - x : x);
    c.font = '600 34px system-ui, sans-serif'; c.fillStyle = ink; c.fillText((S.title || '').slice(0, 54), X(24), 36, W - 48);
    c.font = '24px system-ui, sans-serif'; c.fillStyle = mut;
    c.fillText(hall.on ? hall.ang.size + ' ' + T('tokens') + ' · ' + hall.layers + ' ' + T('layers') + (S.state.busy ? ' · ' + T('Running') : '') : S.nodes.size.toLocaleString() + ' ' + T('parts') + (S.state.busy ? ' · ' + T('Running') : ''), X(24), 68, W - 48);
    const bars = (n, x0, y0, w, max) => {
      const names = (n.d || '').split(' · '); let top = 1e-9; for (const x of n.v) top = Math.max(top, Math.abs(x)); const share = top <= 1.0001;
      n.v.slice(0, max).forEach((p, k) => {
        const y = y0 + k * 44; c.font = '27px system-ui, sans-serif'; c.fillStyle = ink; c.textAlign = 'start'; c.fillText(stripPct(names[k]).slice(0, 20), X(x0), y, w * 0.5);
        const bx = x0 + w * 0.52, bw = w * 0.3, f = Math.abs(p) / (share ? 1 : top); c.fillStyle = light ? '#d0d7de' : '#30363d'; c.fillRect(rtl ? W - bx - bw : bx, y - 9, bw, 18); c.fillStyle = acc; c.fillRect(rtl ? W - bx - bw * f : bx, y - 9, bw * f, 18);
        c.fillStyle = mut; c.textAlign = 'end'; c.fillText(share ? (p * 100).toFixed(p < 0.1 ? 1 : 0) + '%' : fmt(p), X(x0 + w), y); c.textAlign = 'start';
      });
    };
    if (hall.on) {
      // The text, newest last, wrapped; written tokens tinted by how unsure the model was.
      const run = S.nodes.get('HUD.run'), rows = [[]]; let x = 0; c.font = '30px system-ui, sans-serif';
      for (const i of [...hall.ang.keys()].slice(-90)) {
        const n = S.nodes.get('t' + i); if (!n) continue; const t = n.l || '·', w = c.measureText(t).width + 9;
        if (x + w > 590) { rows.push([]); x = 0; }
        rows[rows.length - 1].push([i, n, t, x, w]); x += w;
      }
      const said = cmp && cmp.d ? cmp.d.split(' · ') : null, find = (k) => { const l = said && said.find((x) => x.startsWith(T(k)) || x.startsWith(k)); return l ? l.replace(/^[^:：]*[:：]\s*/, '') : ''; };
      rows.slice(said ? -5 : -9).forEach((row, r) => { for (const [i, n, t, rx, w] of row) {
        const y = 126 + r * 43, at = rtl ? W - 24 - rx - w : 24 + rx, prompt = n.c === '#96beff', p = run && run.v && run.t && i >= run.t.token ? run.v[i - run.t.token] : null;
        if (!prompt && p != null && p < 0.75) { c.fillStyle = 'rgba(' + (light ? '214,72,40,' : '255,110,70,') + (0.55 * (1 - p)).toFixed(2) + ')'; c.fillRect(at, y - 19, w - 2, 38); }
        if (i === hall.stage) { c.strokeStyle = acc; c.lineWidth = 3; c.strokeRect(at, y - 19, w - 2, 38); }
        c.fillStyle = prompt ? mut : ink; c.fillText(t, rtl ? at + w - 4 : at + 4, y);
      } });
      if (lg && lg.v) { c.font = '600 24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T('Top-k next tokens'), X(660), 126, 340); bars(lg, 660, 178, 340, said ? 4 : 5); }
      if (said) {
        const was = find('before:'), is = find('after:'), list = said.filter((x) => !/^(before|after):/.test(x) && !x.startsWith(T('before:')) && !x.startsWith(T('after:')));
        c.fillStyle = light ? '#fff4e0' : 'rgba(255,176,64,0.10)'; c.fillRect(12, 330, W - 24, 170);
        c.font = '600 24px system-ui, sans-serif'; c.fillStyle = light ? '#b35c00' : '#ffb040'; c.fillText(T('What changed') + ': ' + list.join(' · ').slice(0, 90), X(28), 354, W - 56);
        const line = (k, words, other, y) => {
          c.font = '24px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(T(k), X(28), y); let x = 128; c.font = '28px system-ui, sans-serif';
          words.split(/(?<=\s)/).slice(0, 60).some((w, i) => { const wd = c.measureText(w).width; if (x + wd > W - 30) { if (y >= 0 && line.y < 1) { line.y = 1; x = 128; y += 34; } else return true; } c.fillStyle = w.trim() === (other[i] || '').trim() ? ink : k === 'after:' ? (light ? '#c2410c' : '#ff9d5c') : mut; c.fillText(w, rtl ? W - x : x, y); x += wd; return false; });
        };
        const a = was.split(/(?<=\s)/), b = is.split(/(?<=\s)/); line.y = 0; line('before:', was, b, 392); line.y = 0; line('after:', is, a, 458);
      }
    } else {
      if (txt && txt.d) { c.font = '24px ui-monospace, monospace'; c.fillStyle = ink; const words = txt.d.split(' '); let line = '', y = 116; for (const w of words) { if (c.measureText(line + w).width > W - 60) { c.fillText(line, X(24), y, W - 48); y += 32; line = ''; if (y > 190) break; } line += w + ' '; } c.fillText(line, X(24), y, W - 48); }
      if (ans && ans.v) { c.font = '600 20px system-ui, sans-serif'; c.fillStyle = mut; c.fillText(ans.l || '', X(24), 232, W - 48); bars(ans, 24, 268, 620, 6); }
      const st = roomStages(); c.font = '20px system-ui, sans-serif'; c.fillStyle = mut;
      c.fillText(st.length ? st.length + ' × ' + ((st[0].l || st[0].id).split(' · ')[0].slice(0, 20)) + ' … ' : '', X(680), 268, 320);
    }
    if (!vcon.tex) vcon.tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, vcon.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, vcon.cv); gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return vcon.tex;
  }
  function vconToggle() { vcon.on = !vcon.on; vcon.pose = null; store.set('modeldive.vcon', vcon.on ? '1' : '0'); S.menuDirty = true; }
  function vrRooms(body) {
    body.push([() => { if (inside.on) (hall.on ? popOut() : roomOverview()); else if (hall.on) goInside(inside.layer || 0); else roomWalk(null); S.menuDirty = true; }, T(inside.on ? 'Overview' : 'Walk in'), true]);
    body.push([vconToggle, T('Console') + ': ' + T(vcon.on ? 'on' : 'off'), true]);
    body.push([() => labelsSet(), T('Labels') + ': ' + T(LABEL_NAMES[S.labelMode || 'all']), true]);
    body.push([() => legendUi2(), T('What am I looking at?'), true]);
    body.push([() => focusOnPart(S.nodes.get(S.selected), true), T('Focus on the chosen part'), !!(S.selected && S.nodes.get(S.selected))]);
    body.push([() => focusOut(), '⟵ ' + T('Step out'), focus.stack.length > 0]);
    body.push([() => { wb.treeOpen = !wb.treeOpen; wb.pose = null; S.menuDirty = true; }, T('Structure') + ': ' + T(wb.treeOpen || focus.stack.length ? 'on' : 'off'), true]);
    const list = []; for (const v of SPINE.concat(portalTargets())) if (!list.includes(v) && (S.state.views || []).includes(v)) list.push(v);
    for (const v of list.slice(0, 12)) body.push([() => openRoom(v), (v === S.state.view ? '● ' : '⇨ ') + roomLabel(v), v !== S.state.view]);
  }

