  // A small desk of buttons that stays in front of you: what is on now, and what you need most.
  const dock = { c: null, u: null, v: null, cv: null, tex: null, key: '', hover: -1, aims: new Map(), pokes: new Map(), off: 0, at: 0, shut: false };
  // Hands and beams are drawn after the board, or the open menu: drawn before, they were under it.
  const beamsLast = () => S.menuOpen || !!(S.session && dock.c);
  // Put away, a small button is left where the board was; that, or pressing a stick, brings it back.
  function dockShut(on) { dock.shut = on; dock.c = null; dock.hover = -1; dock.aims.clear(); dock.key = ''; dock.moving = false; away.still = 9; if (on && !dock.told1) { dock.told1 = true; toast(T('Press the stick, or the small button, to bring the buttons back'), 5000); } }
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
  // The console, from the top: the assistant, always there, saying what you point at; where you are,
  // between Home and Menu; the groups; and the six things of the chosen group, each with a moving
  // picture, its name and what it does. A thing never leaves its place: dim while it has no use.
  const DOCK_H = 596, dockTab = { page: 'run', lobby: 'worlds' };
  const dockGroups = () => (inLobby() ? [['worlds', T('Worlds'), '#7db4ff'], ['more', T('More'), '#c4a2ff']] : [['run', T('Run'), '#7de3a0'], ['move', T('Move around'), '#7de3ff'], ['places', T('Places'), '#9fb4ff'], ['learn', T('Learn'), '#c4a2ff']]);
  function dockTiles(tab) {
    if (tab === 'worlds') { const say = placeWords(); return [...[...PLACES].sort((a, b) => (b[0] === 'Live') - (a[0] === 'Live')).map(([v, name, , c]) => [{ Live: 'language', Algorithms: 'bars', 'Datasets 3-D': 'cloud', Bioinformatics: 'helix' }[v], T(name), say[v], () => goPlace(v), false, c]), ['map', T('World map'), T('Every place there is, and what each one shows'), () => openTab('rooms'), false, '#c4a2ff'], ['lesson', T('Start here'), T('AI from zero, one small step at a time'), openLearn, false, '#ffd479']]; }
    const centre = (f) => ['centre', T('Recenter'), T('Everything in front of you again'), f], back = ['leave', T('Back'), T('To where you stood before'), canBack() ? backToSpot : null], tools = ['tools', T('Tools'), T('Hide, isolate, compare, resize, save'), () => openTab('tools')], tongue = ['words', T('Language'), T('The language of everything you read here'), openLang], lessons = ['lesson', T('Lessons'), T('Short lessons with moving pictures'), openLearn], chat = ['ask', T('Ask'), T('Ask the assistant about what you see'), openAsk];
    if (tab === 'more') return [centre(() => { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; }), back, lessons, tongue, tools, chat];
    if (tab === 'places') return [['map', T('World map'), T('Every place there is, and what each one shows'), () => openTab('rooms')], ['transformer', T('Choose'), T('Another model, dataset or method'), openPicks], back, ['prev', T('Previous'), T('The one before this in the list'), () => turnPage(-1)], ['next', T('Next'), T('The one after this in the list'), () => turnPage(1)], centre(() => recenterXR())];
    if (tab === 'move') return [['enter', T('Go in'), T('Stand among the parts; walk away from them to come out'), () => (inside.on ? goDeeper() : goDive()), dive.on && !fly.on], ['leave', T('Step out'), T('See the whole from outside again'), inside.on ? popOut : focus.stack.length ? () => focusOut(true) : null], ['fly', T('Dive'), T('Fly through it: point where to go and push the stick'), goFly, flying()], ['journey', T('Journey'), T('From part to part, each explained, with the rest in view'), goJourney, journey.on], ['alone', T('One part alone'), T('Only one kind of part, such as the experts'), openParts, !!S.isolate], ['lock', T('Lock model'), T('Keep it fixed where it is'), toggleLockModel, ar.lockModel]];
    if (tab === 'learn') return [lessons, ['maths', T('Equations'), T('The calculation itself, step by step'), viewAction('equations') ? openMaths : null], ['eye', T('Labels') + ': ' + T(S.labelMode === 'off' ? 'off' : 'on'), T('The names written on the parts'), () => labelsSet(S.labelMode === 'off' ? 'all' : 'off')], tools, tongue, ['bars', T('Charts'), T('The numbers of this layer, on the wall beside you'), hall.on ? () => { S.charts = !S.charts; S.dirty = true; S.labelsDirty = true; if (S.charts && !inside.on) toast(T('Go in') + ' → ' + T('Charts')); } : null, !!S.charts && hall.on]];
    const steps = !!stepper() || hall.on || netOn() || tok.on, busy = !!S.state.busy;
    return [['run', busy ? T('Running') : T('Run'), T('Let it work on what goes in, and watch'), busy && S.state.view === 'Live' ? () => call('view.live.stop', {}) : runHere, busy], ['pause', T('Pause'), T('Hold everything still, then let it go on'), steps ? togglePlay : null, !S.play], ['keys', T('What goes in'), T('Change the words, the picture or the numbers it is given'), openInput],
      ['slow', T('Slower'), T('Easier to follow, step by step'), S.speed > SPEEDS[0] ? () => pace(-1) : null], ['pace', T('Speed') + '  ' + S.speed + '×', T('Back to the usual speed'), S.speed !== 1 ? () => { S.speed = 1; } : null], ['fast', T('Faster'), T('Through the long parts quickly'), S.speed < SPEEDS[SPEEDS.length - 1] ? () => pace(1) : null]];
  }
  function dockItems() {
    if (dock.shut) return [{ kind: 'press', r: [0, 0, 1024, DOCK_H], name: T('Buttons'), f: () => dockShut(false) }];
    const G = dockGroups(), at = inLobby() ? 'lobby' : 'page', tab = dockTab[at], w = (1008 - (G.length - 1) * 8) / G.length, col = G.find((g) => g[0] === tab)[2], told = asking.a || asking.err, L = [];
    L.push({ kind: 'press', r: [640, 22, 176, 84], name: told ? T('Read') : T('What is this?'), f: asking.busy ? null : told ? openAsk : () => askNow(T('What am I looking at?')) }, { kind: 'press', r: [826, 22, 182, 84], name: '✦ ' + T('Ask'), f: openAsk, main: true });
    if (!inLobby()) L.push({ kind: 'press', r: [8, 128, 158, 58], name: '⌂ ' + T('Home'), f: homeAsk, on: homeAt(), col: '#ffd479' });
    L.push({ kind: 'press', r: [858, 128, 158, 58], name: '☰ ' + T('Menu'), f: () => toggleMenu() });
    L.push({ kind: 'press', r: [738, 128, 112, 58], name: T('Hide'), f: () => dockShut(true) });
    G.forEach(([id, name, c], i) => L.push({ kind: 'tab', r: [8 + i * (w + 8), 196, w, 56], name, col: c, on: id === tab, f: () => { dockTab[at] = id; } }));
    dockTiles(tab).forEach(([art, name, say, f, on, c], i) => L.push({ kind: 'tile', r: [8 + (i % 3) * 338, 262 + Math.floor(i / 3) * 165, 332, 158], art, name, say, f, on, col: c || col }));
    return L;
  }
  // What the assistant says by itself: its answer while it is new, else the thing you point at.
  function dockSaid() {
    const now = performance.now(), told = asking.err || asking.a; if (told !== dock.told) { dock.told = told; dock.toldAt = now; }
    if (asking.busy) return [asking.q, (asking.wait ? T('It asks for your OK in the ModelDive window') : told || T('Thinking') + ' …'), 1];
    if (told && now - dock.toldAt > 90000) { asking.a = asking.err = ''; }
    if (told) return [asking.q, told, 1];
    if (inLobby() && S.placeHover) return [T(PLACES.find((x) => x[0] === S.placeHover)[1]), placeWords()[S.placeHover], 0];
    const n = !inLobby() && S.nodes.get(S.hover || S.selected); if (n && (n.l || n.d)) return [partTitle(n), plainly(n) || (/^(char|merge)$/.test(n.k) ? T('What goes in') + ' · ' : '') + String(n.d || ''), 0];
    return [T('Assistant'), T('Point at anything and I say what it is'), 0];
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
    const f = norm([dock.c[0] - h.p[0], 0, dock.c[2] - h.p[2]]), W = dock.shut ? 0.055 : 0.29, st = Math.sin(0.78), ct = Math.cos(0.78); dock.u = [-f[2] * W, 0, f[0] * W]; const R = W * DOCK_H / 1024; dock.v = [f[0] * st * R, ct * R, f[2] * st * R];
  }
  function dockPick(o, d) {
    if (S.menuOpen || !dock.c) return null; const n = cross(dock.u, dock.v), q = dot(n, d); if (Math.abs(q) < 1e-9) return null; const t = dot(n, sub(dock.c, o)) / q; if (t < 0) return null;
    const r = sub([0, 1, 2].map((i) => o[i] + d[i] * t), dock.c), a = dot(r, dock.u) / dot(dock.u, dock.u), b = dot(r, dock.v) / dot(dock.v, dock.v); if (Math.abs(a) > 1.04 || Math.abs(b) > 1.1) return null;
    const x = (a + 1) * 512, y = (1 - b) / 2 * DOCK_H, i = dockItems().findIndex((q) => x >= q.r[0] - 3 && x <= q.r[0] + q.r[2] + 3 && y >= q.r[1] - 3 && y <= q.r[1] + q.r[3] + 3); return { dock: i < 0 ? 99 : i, t };
  }
  function dockPress(i, src) { const now = performance.now(), it = dockItems()[i]; if (!it || now - dock.at < 350) return; dock.at = now; dock.key = ''; if (src) haptic(src, it.f ? 0.6 : 0.15); if (!it.f) return; try { it.f(); } catch (e) { console.error('dock:', e); } }
  function dockPoke(frame) {
    if (S.menuOpen || !dock.c || !frame.getJointPose) return;
    for (const src of frame.session.inputSources) {
      const j = src.hand && src.hand.get('index-finger-tip'), p = j && frame.getJointPose(j, S.refSpace); if (!p) continue;
      const t = p.transform.position, n = norm(cross(dock.u, dock.v)), d = dot(n, sub([t.x, t.y, t.z], dock.c)), was = dock.pokes.get(src); dock.pokes.set(src, d);
      if (was == null || !(was > 0.004 && d <= 0.004 && d > -0.06)) continue;
      const hit = dockPick([0, 1, 2].map((i) => [t.x, t.y, t.z][i] + n[i] * 0.1), n.map((x) => -x)); if (hit) dockPress(hit.dock, src);
    }
  }
  // Words in rows no wider than `w`, at most `most` of them.
  function dockWrap(c, text, w, most) {
    const L = ['']; for (const q of String(text || '').replace(/\s+/g, ' ').trim().split(' ')) { const z = L[L.length - 1]; if (z && c.measureText(z + ' ' + q).width > w) L.push(q); else L[L.length - 1] = z ? z + ' ' + q : q; }
    if (L.length > most) { L.length = most; L[most - 1] += ' …'; } return L;
  }
  const dockArt = (q, flip) => [flip ? q.r[0] + q.r[2] - 159 : q.r[0] + 10, q.r[1] + 9, 150, 66];
  function paintDock(it, line, said) {
    if (dock.shut) { const c = dock.cv.getContext('2d'), hot = dock.hover === 0, L = S.lightTheme; c.clearRect(0, 0, 1024, DOCK_H); c.globalAlpha = 1; c.fillStyle = hot ? '#2f7fc0' : L ? 'rgb(236,241,248)' : 'rgb(20,32,58)'; c.beginPath(); c.roundRect(12, 12, 1000, DOCK_H - 24, 120); c.fill(); c.strokeStyle = hot ? '#ffffff' : '#a98bf0'; c.lineWidth = 20; c.stroke(); for (let i = 0; i < 6; i++) { c.fillStyle = ['#7de3a0', '#7de3ff', '#9fb4ff', '#c4a2ff', '#ffd479', '#ff8fb1'][i]; c.beginPath(); c.roundRect(272 + (i % 3) * 170, 90 + Math.floor(i / 3) * 110, 140, 84, 22); c.fill(); } c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = hot || !L ? '#ffffff' : '#0f172a'; c.font = '800 150px system-ui, sans-serif'; c.fillText(T('Buttons'), 512, 430, 900); return; }
    const c = dock.cv.getContext('2d'), flip = document.documentElement.dir === 'rtl', box = (r, k, f) => { c.fillStyle = f; c.beginPath(); c.roundRect(...r, k); c.fill(); }, font = (k, z) => { c.font = k + ' ' + z + 'px system-ui, sans-serif'; }, L = S.lightTheme, ink = L ? '#0f172a' : '#f4f8ff', soft = L ? '#475569' : '#bccde4';
    c.clearRect(0, 0, 1024, DOCK_H); c.textBaseline = 'middle'; c.direction = flip ? 'rtl' : 'ltr'; box([0, 0, 1024, DOCK_H], 32, L ? 'rgb(236,241,248)' : 'rgb(14,23,41)');
    box([8, 8, 1008, 112], 26, L ? 'rgb(232,224,252)' : 'rgb(42,33,78)'); c.strokeStyle = '#a98bf0'; c.lineWidth = 3; c.beginPath(); c.roundRect(9.5, 9.5, 1005, 109, 25); c.stroke();
    // (The buttons beside it stay on the right in every language, so its words end before them.)
    const x = flip ? 628 : 186; c.textAlign = flip ? 'right' : 'left'; font(700, 26); c.fillStyle = L ? '#5b3fb0' : '#d9c8ff'; c.fillText(said[0], x, 34, 442); font(500, 21); c.fillStyle = ink; dockWrap(c, said[1], 442, 2).forEach((q, i) => c.fillText(q, x, 66 + i * 28, 442));
    c.textAlign = 'center'; font(700, 27); c.fillStyle = line[1] ? ink : line[2]; const mid = inLobby() ? [368, 710] : [452, 550]; c.fillText(line[0], mid[0], line[1] ? 143 : 157, mid[1]); if (line[1]) { font(700, 23); c.fillStyle = line[2]; c.fillText(line[1], mid[0], 173, mid[1]); }
    it.forEach((q, i) => {
      const [a, b, w, h] = q.r, hot = q.f && i === dock.hover, col = q.col || '#7890be'; c.globalAlpha = q.f ? 1 : 0.42;
      if (q.kind !== 'tile') {
        box(q.r, q.kind === 'tab' ? 18 : 20, q.on ? col : hot ? '#2f7fc0' : q.main ? '#7c5cd6' : L ? '#cfd9e8' : 'rgb(43,60,94)'); if (q.kind === 'tab' && !q.on) { c.fillStyle = col; c.beginPath(); c.roundRect(a + 18, b + h - 7, w - 36, 4, 2); c.fill(); }
        c.textAlign = 'center'; c.fillStyle = q.on ? '#081222' : q.main || hot ? '#ffffff' : ink; font(700, q.kind === 'tab' ? 27 : 25); const R = q.r[3] > 70 ? dockWrap(c, q.name, w - 20, 2) : [q.name]; R.forEach((l, k) => c.fillText(l, a + w / 2, b + h / 2 + 1 + (k - (R.length - 1) / 2) * 30, w - 16)); c.globalAlpha = 1; return;
      }
      box(q.r, 20, hot ? (L ? '#cfe3fb' : 'rgb(46,82,134)') : L ? '#ffffff' : 'rgb(30,45,74)'); const A = dockArt(q, flip); box(A, 12, L ? '#e2e9f4' : 'rgb(10,17,32)'); motion(c, q.art, ...A, q.f ? performance.now() / 1000 + i * 0.6 : 1.2); c.globalAlpha = q.f ? 1 : 0.42;
      c.strokeStyle = q.on ? col : hot ? '#ffffff' : col; c.lineWidth = q.on || hot ? 5 : 2; c.globalAlpha *= q.on || hot ? 1 : 0.6; c.beginPath(); c.roundRect(a + 1.5, b + 1.5, w - 3, h - 3, 19); c.stroke(); c.globalAlpha = q.f ? 1 : 0.42;
      c.textAlign = flip ? 'right' : 'left'; const X = flip ? a + w - 170 : a + 170; font(700, 25); c.fillStyle = q.on ? col : ink; const N = dockWrap(c, q.name, 150, 2); N.forEach((l, k) => c.fillText(l, X, b + 42 + (k - (N.length - 1) / 2) * 27, 152));
      font(500, 21); c.fillStyle = soft; dockWrap(c, q.say, w - 26, 3).forEach((l, k) => c.fillText(l, flip ? a + w - 13 : a + 13, b + 92 + k * 25, w - 24)); c.globalAlpha = 1;
    });
  }
  // The small pictures move one at a time, a few pixels each frame: the whole board drawn again
  // many times a second would be felt in the headset.
  function dockMoves(it) {
    if (dock.shut) return;
    const flip = document.documentElement.dir === 'rtl', L = S.lightTheme, T0 = it.map((q, i) => [q, i]).filter(([q]) => q.kind === 'tile' && q.f), n = (dock.turn = ((dock.turn || 0) + 1) % (T0.length + 1)), e = T0[n - 1], q = e && e[0], hot = e && e[1] === dock.hover;
    if (!dock.mv) { dock.mv = document.createElement('canvas'); } const A = q ? dockArt(q, flip) : [22, 22, 150, 84], c = dock.mv.getContext('2d', { willReadFrequently: true });
    const [, , w, h] = A; if (dock.mv.width !== w || dock.mv.height !== h) { dock.mv.width = w; dock.mv.height = h; } c.globalAlpha = 1; c.fillStyle = q ? (hot ? (L ? '#cfe3fb' : 'rgb(46,82,134)') : L ? '#ffffff' : 'rgb(30,45,74)') : L ? 'rgb(232,224,252)' : 'rgb(42,33,78)'; c.fillRect(0, 0, w, h);
    const t = performance.now() / 1000; if (q) { c.fillStyle = L ? '#e2e9f4' : 'rgb(10,17,32)'; c.beginPath(); c.roundRect(0, 0, w, h, 12); c.fill(); motion(c, q.art, 0, 0, w, h, t + e[1] * 0.6); } else dockOrb(c, w, h, t);
    gl.bindTexture(gl.TEXTURE_2D, dock.tex); gl.texSubImage2D(gl.TEXTURE_2D, 0, A[0], A[1], gl.RGBA, gl.UNSIGNED_BYTE, dock.mv);
  }
  // The assistant itself: a light that breathes, and turns fast while it thinks.
  function dockOrb(c, w, h, t) {
    const x = w / 2, y = h / 2, v = asking.busy ? 3.2 : 0.7, b = 1 + 0.07 * Math.sin(t * (asking.busy ? 6 : 1.8)), g = c.createRadialGradient(x - 8, y - 8, 2, x, y, 30 * b); g.addColorStop(0, '#ffffff'); g.addColorStop(0.35, '#c9b2ff'); g.addColorStop(1, '#6a45d8'); c.fillStyle = g; c.beginPath(); c.arc(x, y, 25 * b, 0, TAU); c.fill();
    for (let i = 0; i < 3; i++) { c.save(); c.translate(x, y); c.rotate(i * 1.05 + t * 0.2); c.strokeStyle = 'rgba(217,200,255,0.55)'; c.lineWidth = 2; c.beginPath(); c.ellipse(0, 0, 39, 13, 0, 0, TAU); c.stroke(); const a = t * v + i * 2.1; c.fillStyle = ['#7de3ff', '#ffd479', '#ff8fb1'][i]; c.beginPath(); c.arc(39 * Math.cos(a), 13 * Math.sin(a), 4.5, 0, TAU); c.fill(); c.restore(); }
  }
  function drawDock(proj, view) {
    if (S.menuOpen || !dock.c) return; const now = performance.now(), it = dockItems(); gl.activeTexture(gl.TEXTURE0);
    if (now - (dock.sayAt || 0) > 240 || !dock.say) { dock.sayAt = now; dock.say = nowLine(); dock.said = dockSaid(); }
    const key = it.map((q) => q.name + (q.on ? 1 : 0) + (q.f ? 1 : 0)).join('|') + dock.hover + S.lightTheme + dock.say.join('|') + dock.said.join('|');
    if (key !== dock.key) {
      dock.key = key; if (!dock.cv) { dock.cv = document.createElement('canvas'); dock.cv.width = 1024; dock.cv.height = DOCK_H; dock.tex = gl.createTexture(); }
      paintDock(it, dock.say, dock.said); if (!dock.shut) { const c = dock.cv.getContext('2d'); c.save(); c.translate(22, 22); dockOrb(c, 150, 84, now / 1000); c.restore(); }
      gl.bindTexture(gl.TEXTURE_2D, dock.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, dock.cv); for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v); dock.frame = S.frameNo;
    } else if (dock.frame !== S.frameNo) { dock.frame = S.frameNo; dockMoves(it); }
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0); gl.bindTexture(gl.TEXTURE_2D, dock.tex);
    gl.uniform3fv(quadProg.u.uC, dock.c); gl.uniform3fv(quadProg.u.uU, dock.u); gl.uniform3fv(quadProg.u.uV, dock.v); gl.bindVertexArray(labels.vao); gl.depthFunc(gl.ALWAYS); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthFunc(gl.LESS);
  }
