  // A small desk of buttons that stays in front of you: what is on now, and what you need most.
  const dock = { c: null, u: null, v: null, cv: null, tex: null, key: '', hover: -1, aims: new Map(), pokes: new Map(), off: 0, at: 0 };
  // One stop after the other: the model glides so that the part at work stands before you, larger,
  // with what it does in words; the rest stays in view. At the end it is back where it stood.
  const journey = { on: false, i: 0, at: 0, stops: [], was: null, spot: null, y: null };
  function journeyStops() {
    const L = [];
    if (netOn() && net.stages.length) {
      const mid = (f) => { const P = [...S.nodes.values()].filter((n) => !n.local && f(n)); return P.length ? [0, 1, 2].map((k) => P.reduce((a, n) => a + n.p[k], 0) / P.length) : null; };
      const a = mid((n) => /^I\d/.test(n.id)); if (a) L.push({ p: a, r: 0.3, front: -0.5, head: T('What goes in'), say: net.words || '' });
      net.stages.forEach((q, i) => L.push({ p: mid((n) => n.id.startsWith('C' + i + '.') || n.id.startsWith('U' + i + '.') || n.id === 'L' + i) || [q.x, 0, 0], r: 0.35, front: i + 0.8, head: q.name || q.op, say: q.say }));
      const z = mid((n) => /^K\d/.test(n.id)); if (z) L.push({ p: z, r: 0.35, front: net.n + 1.4, head: T('Answer'), say: net.best ? String(net.best.l) : '' });
    } else if (hall.on) {
      const top = [...S.nodes.values()].filter((n) => n.k === 'layer' && n.t && n.t.layer != null).sort((a, b) => a.t.layer - b.t.layer), n = Math.min(8, top.length), lens = (l) => { const q = S.nodes.get('LT' + l); return q ? stripPct(String(q.l || q.d || '').split(' · ')[0]) : ''; };
      L.push({ p: [0, hall.Y(0), 0], r: hall.R * 0.8, y: hall.Y(0), head: T('What goes in'), say: S.lastPrompt || '' });
      for (let k = 0; k < n; k++) { const q = top[Math.round(k * (top.length - 1) / Math.max(1, n - 1))], w = lens(q.t.layer); L.push({ p: [0, q.p[1], 0], r: hall.R * 0.8, y: q.p[1], head: T('layer') + ' ' + (q.t.layer + 1) + ' / ' + top.length, say: T('One step of the model: every word passes through it') + (w ? ' → ' + w : '') }); }
      let out = ''; for (const i of hall.ang.keys()) { const n = S.nodes.get('t' + i); if (n && n.c !== '#96beff') out += n.l || ''; } L.push({ p: [0, hall.top, 0], r: hall.R * 0.8, y: hall.top, head: T('Answer'), say: out.trim() });
    }
    return L;
  }
  function goJourney() {
    if (journey.on) { endJourney(); return; } const h = S.lastHeadPose; if (stepper()) { stepScene(1, 0); S.speed = Math.min(S.speed, 0.5); S.play = true; return; }
    const L = journeyStops(); if (!h || !L.length || inside.on) { toast(T('Run something first: its calculation appears here')); return; }
    journey.stops = L; journey.i = 0; journey.at = 0; journey.on = true; journey.was = { pos: [...place.pos], scale: place.scale }; journey.spot = [h.p[0] + h.fw[0] * 1.7, h.p[1] - 0.12, h.p[2] + h.fw[2] * 1.7]; S.play = true; ar.lockModel = false;
  }
  function endJourney() { journey.on = false; journey.y = null; journey.back = journey.was; if (netOn()) net.front = net.n + 1.4; }
  function journeyStep(dt) {
    const glide = (pos, sc) => { const k = 1 - Math.exp(-dt * 2.6); place.scale += (sc - place.scale) * k; for (let i = 0; i < 3; i++) place.pos[i] += (pos[i] - place.pos[i]) * k; };
    if (!journey.on) { const b = journey.back; if (b) { if (S.needPlace || grabs.size) { journey.back = null; return; } glide(b.pos, b.scale); if (len(sub(b.pos, place.pos)) < 0.01) journey.back = null; } return; }
    if (inside.on || inLobby() || grabs.size || !hall.on && !netOn()) { journey.on = false; journey.y = null; return; }
    if (S.menuOpen) return; const q = journey.stops[journey.i], sc = Math.max(journey.was.scale, Math.min(journey.was.scale * 1.9, 0.62 / q.r)), c = turned(q.p.map((v) => v * sc), place.yaw); glide(sub(journey.spot, c), sc);
    if (q.y != null) journey.y = journey.y == null ? q.y : journey.y + (q.y - journey.y) * (1 - Math.exp(-dt * 3));
    if (q.front != null) net.front = journey.at === 0 && journey.i === 0 ? -0.9 : Math.min(q.front, net.front + dt * 0.9 * S.speed);
    if (S.play) journey.at += dt * S.speed; if (journey.at > 4.2) { journey.at = 0.001; if (++journey.i >= journey.stops.length) endJourney(); }
  }
  const trip = { cv: null, tex: null, key: '' };
  function drawJourney(proj, view) {
    const h = S.lastHeadPose; if (!journey.on || S.menuOpen || !h) return; const q = journey.stops[journey.i], n = journey.stops.length, part = Math.min(1, journey.at / 4.2), key = [journey.i, Math.round(part * 40), S.lang].join();
    if (!trip.cv) { trip.cv = document.createElement('canvas'); trip.cv.width = 1024; trip.cv.height = 220; trip.tex = gl.createTexture(); } gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, trip.tex);
    if (key !== trip.key) {
      trip.key = key; const c = trip.cv.getContext('2d'); c.clearRect(0, 0, 1024, 220); c.fillStyle = 'rgba(12,20,38,0.93)'; c.beginPath(); c.roundRect(4, 4, 1016, 212, 28); c.fill(); c.strokeStyle = '#ffd479'; c.lineWidth = 3; c.stroke(); c.textAlign = 'center'; c.textBaseline = 'middle'; c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr';
      c.fillStyle = '#ffd479'; c.font = '800 42px system-ui, sans-serif'; c.fillText(q.head, 512, 48, 960); c.fillStyle = '#f4f8ff'; c.font = '500 32px system-ui, sans-serif'; const L = ['']; for (const w of String(q.say).replace(/\s+/g, ' ').split(' ')) { const k = L.length - 1; if (L[k] && c.measureText(L[k] + ' ' + w).width > 960) L.push(w); else L[k] = L[k] ? L[k] + ' ' + w : w; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((t, i) => c.fillText(t, 512, 100 + i * 38, 960));
      const w = 960 / n; for (let i = 0; i < n; i++) { c.fillStyle = 'rgba(140,170,215,0.28)'; c.beginPath(); c.roundRect(32 + i * w, 184, w - 8, 12, 6); c.fill(); const k = i < journey.i ? 1 : i === journey.i ? part : 0; if (k > 0) { c.fillStyle = '#ffd479'; c.beginPath(); c.roundRect(32 + i * w, 184, Math.max(6, (w - 8) * k), 12, 6); c.fill(); } }
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, trip.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    const p = [journey.spot[0], h.p[1] + 0.62, journey.spot[2]], f = norm([h.p[0] - p[0], 0, h.p[2] - p[2]]), W = 0.62;
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, p); gl.uniform3fv(quadProg.u.uU, [f[2] * W, 0, -f[0] * W]); gl.uniform3fv(quadProg.u.uV, [0, W * 220 / 1024, 0]); gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
  // One kind of part by itself: the experts, the heads, one kind of layer. The rest is put away.
  function partKinds() {
    const G = new Map(), add = (k, name, id) => { if (!G.has(k)) G.set(k, { name, ids: [] }); G.get(k).ids.push(id); };
    for (const n of S.nodes.values()) {
      if (n.local || /^P\./.test(n.id)) continue; const m = /^[CU](\d+)\./.exec(n.id);
      if (netOn() && m) { const q = net.stages[+m[1]]; if (q) add('net' + (q.name || q.op), q.name || q.op, n.id); }
      else if (n.k === 'head') add('head', T('Heads'), n.id); else if (n.k === 'expert') add('expert', T('experts'), n.id); else if (n.k === 'neuron') add('neuron', T('neurons'), n.id);
      else if (/^F\d/.test(n.id)) add('mlp', T('MLP neuron').replace(/ .*/, ''), n.id); else if (n.k === 'kv' || /^KV/.test(n.id)) add('kv', 'KV', n.id); else if (n.k === 'terrain') add('terrain', T('Weights and the file'), n.id); else if (n.k === 'token' || n.k === 'stream') add('token', T('tokens'), n.id); else if (n.k === 'layer') add('layer', T('layers'), n.id); else if (/^LT/.test(n.id)) add('lens', T('Logit lens'), n.id);
    }
    return G;
  }
  function openParts() { S.vtab = 'only'; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  function onlyPart(k) { const g = k && partKinds().get(k); S.only = g ? k : null; S.isolate = g ? new Set(g.ids) : null; S.dirty = true; S.labelsDirty = true; net.wantAt = 0; S.menuOpen = false; S.vtab = 'quick'; }
  const SPEEDS = [0.25, 0.5, 1, 2, 4], pace = (d) => { S.speed = SPEEDS[Math.max(0, Math.min(4, SPEEDS.indexOf(S.speed) + d))]; };
  // Home is one press away from losing your place, so it asks for a second one.
  let homeWas = -1e9; const homeAt = () => performance.now() - homeWas < 3500;
  function homeAsk() { if (homeAt()) { homeWas = -1e9; goHome(); } else homeWas = performance.now(); dock.key = ''; S.menuDirty = true; }
  const dockRows = () => Math.max(1, Math.ceil(dockItems().length / 6));
  // Four rows, always the same: where you are, how you move, what runs, what explains. A button
  // never gives its place to another: lit while it is on, dim (no action) while it cannot be used.
  function dockItems() {
    if (inLobby()) return [...PLACES.map(([v, name, , c]) => [T(name), () => goPlace(v), false, c, 1]), ['◎ ' + T('World map'), () => openTab('rooms'), false, '#c4a2ff', 1], ['✦ ' + T('Ask'), openAsk, false, '#c4a2ff', 1],
      ['▷ ' + T('Start here'), openLearn, false, '#ffd479'], ['⌖ ' + T('Recenter'), () => { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; }, false], ['↩ ' + T('Back'), canBack() ? backToSpot : null, false, '#7de3a0'], ['🌐 ' + T('Language'), openLang, false], ['⚒ ' + T('Tools'), () => openTab('tools'), false], ['☰ ' + T('Menu'), () => toggleMenu(), false]];
    const steps = !!stepper() || hall.on || netOn() || tok.on, busy = !!S.state.busy, eq = !!viewAction('equations'), out = inside.on || focus.stack.length > 0;
    return [
      ['⌂ ' + T('Home'), homeAsk, homeAt(), '#ffd479'], ['◀ ' + T('Previous'), () => turnPage(-1), false, '#9fb4ff'], ['☷ ' + T('Choose'), openPicks, false, '#9fb4ff', 1], [T('Next') + ' ▶', () => turnPage(1), false, '#9fb4ff'], ['◎ ' + T('World map'), () => openTab('rooms'), false, '#9fb4ff', 1], ['↩ ' + T('Back'), canBack() ? backToSpot : null, false, '#9fb4ff'],
      ['≋ ' + T('Go in'), () => (inside.on ? goDeeper() : goDive()), dive.on && !fly.on, '#7de3ff', 1], ['⟵ ' + T('Step out'), out ? () => (inside.on ? popOut() : focusOut(true)) : null, false, '#7de3ff'], ['➤ ' + T('Dive'), goFly, flying(), '#7de3ff'], ['➶ ' + T('Journey'), goJourney, journey.on, '#ffd479', 1], ['◫ ' + T('One part alone'), openParts, !!S.isolate, '#ff8fb1'], ['⌖ ' + T('Recenter'), () => recenterXR(), false, '#7de3ff'],
      ['↻ ' + T('Run'), busy && S.state.view === 'Live' ? () => call('view.live.stop', {}) : runHere, busy, '#7de3a0', 1], ['❚❚ ' + T('Pause'), steps ? togglePlay : null, !S.play, '#7de3a0'], ['− ' + T('Slower'), S.speed > SPEEDS[0] ? () => pace(-1) : null, false, '#7de3a0'], [T('Speed') + '  ' + S.speed + '×', () => { S.speed = 1; }, S.speed !== 1, '#7de3a0'], ['+ ' + T('Faster'), S.speed < SPEEDS[SPEEDS.length - 1] ? () => pace(1) : null, false, '#7de3a0'], ['✎ ' + T('What goes in'), openInput, false, '#96beff', 1],
      ['✦ ' + T('Ask'), openAsk, false, '#c4a2ff', 1], ['∑ ' + T('Equations'), eq ? openMaths : null, false, '#c4a2ff'], ['▷ ' + T('Lessons'), openLearn, false, '#c4a2ff'], ['⚒ ' + T('Tools'), () => openTab('tools'), false, '#c4a2ff'], ['🌐 ' + T('Language'), openLang, false, '#c4a2ff'], ['☰ ' + T('Menu'), () => toggleMenu(), false, '#c4a2ff'],
    ];
  }
  function openTab(tab) { S.vtab = tab; cards.page = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // While you move, the console and the line above you are put away: following you, they covered
  // the way. They are back, in reach, as soon as you stand still.
  const away = { rig: null, still: 9, go: 0 };
  function dockPlace(dt) {
    const h = S.lastHeadPose; if (!h || S.menuOpen) return;
    const went = away.rig ? len(sub(rig.pos, away.rig)) : 0; away.rig = [...rig.pos]; away.go = dt > 0 && went / dt > 0.25 ? away.go + 1 : 0;
    if (away.go > 2) { away.still = 0; dock.c = null; dock.hover = -1; dock.aims.clear(); } else away.still += dt;
    if (away.still < 0.6) return;
    const D = 0.62, spot = (f) => [h.p[0] + f[0] * D, h.p[1] - 0.56, h.p[2] + f[2] * D];
    if (dock.c) { const d = [dock.c[0] - h.p[0], 0, dock.c[2] - h.p[2]], l = len(d) || 1, lost = l > 1.1 || l < 0.3 || dot(d, h.fw) / l < 0.62 || Math.abs(dock.c[1] - h.p[1] + 0.56) > 0.3; dock.off = lost ? dock.off + dt : 0; if (dock.off < 0.35 && !dock.moving) return; dock.moving = true; }
    const to = spot(h.fw), k = dock.c ? Math.min(1, dt * 9) : 1; dock.c = dock.c ? dock.c.map((x, i) => x + (to[i] - x) * k) : to;
    if (len(sub(dock.c, to)) < 0.02) dock.moving = false;
    const f = norm([dock.c[0] - h.p[0], 0, dock.c[2] - h.p[2]]), W = 0.29, st = Math.sin(0.78), ct = Math.cos(0.78); dock.u = [-f[2] * W, 0, f[0] * W]; const R = W * (74 + 128 * dockRows()) / 1024; dock.v = [f[0] * st * R, ct * R, f[2] * st * R];
  }
  function dockPick(o, d) {
    if (S.menuOpen || !dock.c) return null; const n = cross(dock.u, dock.v), q = dot(n, d); if (Math.abs(q) < 1e-9) return null; const t = dot(n, sub(dock.c, o)) / q; if (t < 0) return null;
    const r = sub([0, 1, 2].map((i) => o[i] + d[i] * t), dock.c), a = dot(r, dock.u) / dot(dock.u, dock.u), b = dot(r, dock.v) / dot(dock.v, dock.v); if (Math.abs(a) > 1.04 || Math.abs(b) > 1.1) return null;
    return { dock: (() => { const y = (1 - b) / 2 * (74 + 128 * dockRows()) - 74; return y < 0 ? 99 : Math.min(5, Math.max(0, Math.floor((a + 1) * 3))) + 6 * Math.min(dockRows() - 1, Math.floor(y / 128)); })(), t };
  }
  function dockPress(i, src) { const now = performance.now(), it = dockItems()[i]; if (!it || now - dock.at < 350) return; dock.at = now; dock.key = ''; if (src) haptic(src, it[1] ? 0.6 : 0.15); if (!it[1]) return; try { it[1](); } catch (e) { console.error('dock:', e); } }
  function dockPoke(frame) {
    if (S.menuOpen || !dock.c || !frame.getJointPose) return;
    for (const src of frame.session.inputSources) {
      const j = src.hand && src.hand.get('index-finger-tip'), p = j && frame.getJointPose(j, S.refSpace); if (!p) continue;
      const t = p.transform.position, n = norm(cross(dock.u, dock.v)), d = dot(n, sub([t.x, t.y, t.z], dock.c)), was = dock.pokes.get(src); dock.pokes.set(src, d);
      if (was == null || !(was > 0.004 && d <= 0.004 && d > -0.06)) continue;
      const hit = dockPick([0, 1, 2].map((i) => [t.x, t.y, t.z][i] + n[i] * 0.1), n.map((x) => -x)); if (hit) dockPress(hit.dock, src);
    }
  }
  function drawDock(proj, view) {
    if (S.menuOpen || !dock.c) return; const it = dockItems(), now = performance.now(), say = now - (dock.sayAt || 0) > 240 || !dock.say ? (dock.sayAt = now, dock.say = nowLine()) : dock.say, key = it.map((x) => x[0] + (x[2] ? 1 : 0) + (x[1] ? 1 : 0)).join('|') + dock.hover + S.lightTheme + say.join('|'); gl.activeTexture(gl.TEXTURE0);
    if (key !== dock.key) {
      dock.key = key; if (!dock.cv) { dock.cv = document.createElement('canvas'); dock.cv.width = 1024; dock.tex = gl.createTexture(); }
      const DH = 74 + 128 * Math.ceil(it.length / 6); dock.cv.height = DH; const c = dock.cv.getContext('2d'); c.clearRect(0, 0, 1024, DH); c.textAlign = 'center'; c.textBaseline = 'middle'; c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr';
      c.fillStyle = 'rgba(16,26,46,0.94)'; c.beginPath(); c.roundRect(0, 0, 1024, DH, 34); c.fill();
      c.font = '700 34px system-ui, sans-serif'; c.fillStyle = say[2]; c.textAlign = 'right'; const sw = say[1] ? c.measureText(say[1]).width + 30 : 0; c.fillText(say[1], 998, 40); c.textAlign = say[1] ? 'left' : 'center'; c.fillStyle = say[1] ? '#f2f7ff' : say[2]; c.fillText(say[0], say[1] ? 26 : 512, 40, 970 - sw); c.textAlign = 'center'; c.save(); c.translate(0, 74);
      it.forEach(([t, f, on, col, main], i) => {
        const x = (i % 6) * 170.6 + 4, y = 6 + Math.floor(i / 6) * 128, hot = f && i === dock.hover; col = col || '#7890be';
        c.globalAlpha = f ? 1 : 0.38; c.fillStyle = hot ? 'rgba(56,120,190,0.96)' : on ? col : 'rgba(34,52,84,0.95)'; c.beginPath(); c.roundRect(x, y, 163, 116, 22); c.fill(); if (main && !on && !hot) { c.globalAlpha = 0.3; c.fillStyle = col; c.fill(); c.globalAlpha = 1; }
        c.strokeStyle = col; c.lineWidth = main || hot ? 5 : 2.5; c.stroke(); c.fillStyle = on && !hot ? '#081222' : '#f2f7ff'; c.font = (main || on ? '700' : '600') + ' 27px system-ui, sans-serif'; c.fillText(t, x + 81, y + 60, 150); c.globalAlpha = 1;
      });
      c.restore();
      gl.bindTexture(gl.TEXTURE_2D, dock.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dock.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, dock.tex);
    gl.uniform3fv(quadProg.u.uC, dock.c); gl.uniform3fv(quadProg.u.uU, dock.u); gl.uniform3fv(quadProg.u.uV, dock.v); gl.bindVertexArray(labels.vao); gl.disable(gl.DEPTH_TEST); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.enable(gl.DEPTH_TEST);
  }
