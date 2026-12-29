  // ------------------------------------------------------------------------------------------
  // Inside the model: human scale. In 2-D the camera stands inside a layer (first person: drag to
  // look, WASD to walk, PageUp/PageDown = elevator to the next/previous layer, R = ride the token
  // on stage up through the layers, O = pop out to the overview). In a headset the model is
  // scaled so a layer is a hall around you (Inside button in the menu), with the same moves.

  const inside = { on: false, layer: 0, ride: null };
  function layerY(l) { const n = S.nodes.get('L' + l); return n ? n.p[1] : null; }
  function layerCount() { let k = 0; while (S.nodes.get('L' + k)) k++; return k; }
  function goInside(l) {
    const y = layerY(l); if (y == null) { toast(T('No layers in this scene')); return; }
    inside.on = true; inside.layer = l; S.dirty = true; vcon.pose = null; dive.on = false;
    if (hall.on) {
      // Stand on this floor's walkway side of the core, facing the column being written.
      const sa = hall.stageAng, p = hallP(sa + Math.PI, 0.5, y + 0.055);
      if (S.session) { blinkNow(); place.scale = 30; place.yaw = 0; place.pos = [-p[0] * 30, -y * 30 + 0.02, -p[2] * 30]; rigTo(0, 0, [Math.cos(sa), 0, Math.sin(sa)]); }
      else { flyTo(p, 0.0002); orbit.yaw = Math.atan2(-Math.cos(sa), -Math.sin(sa)); orbit.pitch = -0.05; }
    } else if (S.session) {
      // A layer becomes a hall: 30× scale, its floor at your feet, the token stream in front of you.
      place.scale = 30; place.yaw = 0;
      place.pos = [0, -y * place.scale + 0.05, -0.45 * place.scale + 1.2]; blinkNow(); rigTo(0, 0, [0, 0, -1]);
    } else {
      flyTo([0, y + 0.004, 0.25], 0.0001); orbit.pitch = 0.02; orbit.yaw = 0;
    }
    toast(T('Inside layer') + ' ' + l);
  }
  // Dive: the model fills the space around you and you swim in it. Grab and pull (grip or pinch)
  // to swim, let go to glide; the left stick swims where you look.
  const dive = { on: false, v: [0, 0, 0], hands: new Map() };
  function goDive() {
    if (!S.session) { goInside(inside.layer || 0); return; }
    if (layerY(0) == null) {
      // A molecule, a cloud of data, an algorithm: the same, you among its parts.
      const b = modelBox(), h = S.lastHeadPose, c = b.c || [0, 0, 0], k = 4.5 / Math.max(b.r, (b.hi - b.lo) / 2); if (!h) return;
      inside.on = true; inside.layer = 0; blinkNow(); place.scale = k; const q = turned([c[0] * k, 0, c[2] * k], place.yaw); place.pos = [h.p[0] + h.fw[0] * 2 - q[0], h.p[1] - (b.lo + b.hi) / 2 * k, h.p[2] + h.fw[2] * 2 - q[2]]; dive.reach = 4.5; dive.base = k;
      dive.on = true; dive.v = [0, 0, 0]; dive.hands.clear(); S.play = true; S.dirty = true; toast(T('Grab and pull to swim; let go to glide'), 5000); return;
    }
    goInside(Math.max(0, Math.min(layerCount() - 1, inside.layer || 0)));
    if (hall.on) { const k = 16 / place.scale, h = S.lastHeadPose, y = h ? h.p[1] : 1.6; place.scale = 16; place.pos = [place.pos[0] * k, (place.pos[1] - y) * k + y, place.pos[2] * k]; }
    dive.on = true; dive.v = [0, 0, 0]; dive.hands.clear(); S.play = true; toast(T('Grab and pull to swim; let go to glide'), 5000);
  }
  // Deeper: everything grows round you, so you stand among smaller things.
  // What is in front of the eyes: the nearest part close to the middle of the view, or a point a metre ahead.
  function ahead(h) {
    let best = null, low = 1e9;
    for (const n of S.nodes.values()) {
      if (n.k === 'panel' && n.id.startsWith('P.')) continue;
      const q = turned(n.p.map((v) => v * place.scale), place.yaw), d = [0, 1, 2].map((i) => place.pos[i] + q[i] - h.p[i]), r = len(d); if (r < 0.35 || r > 6) continue;
      const c = (d[0] * h.fw[0] + d[1] * h.fw[1] + d[2] * h.fw[2]) / r; if (c < 0.9) continue;
      const v = r * (1 + 12 * (1 - c)); if (v < low) { low = v; best = d; }
    }
    return best ? best.map((v, i) => h.p[i] + v) : h.p.map((v, i) => v + h.fw[i]);
  }
  function goDeeper() {
    const h = S.lastHeadPose; if (!h) return; if (place.scale > (hall.on ? 200 : 60 * Math.max(1, dive.base || 1))) { toast(T('This is as deep as it goes')); return; }
    blinkNow(); if (!dive.on) { goDive(); return; } const at = ahead(h);
    // Grown about what you look at, not about your eyes: about the eyes everything would grow and
    // move away together, and nothing would look any nearer.
    place.scale *= 2; place.pos = place.pos.map((v, i) => at[i] + (v - at[i]) * 2); dive.reach = (dive.reach || 4.5) * 2; dive.v = [0, 0, 0]; fly.v = [0, 0, 0]; S.dirty = true;
  }
  // Flight: point where you want to go and push the stick (or the trigger); its sideways turns you.
  // Bare hands: pinch, then push the hand forward to go faster, back to go backwards, sideways to turn.
  const fly = { on: false, v: [0, 0, 0], src: null, at: null };
  const flying = () => fly.on && dive.on;
  function goFly() { if (flying()) { popOut(); return; } if (!dive.on) goDive(); if (!dive.on) return; fly.on = true; fly.v = [0, 0, 0]; fly.src = null; toast(T('Point where to go and push the stick, or pinch and push your hand'), 7000); }
  function flyStep(frame, dt) {
    const h = S.lastHeadPose; if (!h) return; let want = [0, 0, 0], turn = 0;
    for (const src of frame.session.inputSources) {
      const gp = src.gamepad, ray = rayOf(src, frame); if (!ray) continue;
      if (gp && !src.hand && src.targetRayMode === 'tracked-pointer') {
        const [x, y] = stickOf(gp), trig = fly.src === src && fly.tap && performance.now() - fly.tap.at > 320 && gp.buttons[0] ? gp.buttons[0].value || 0 : 0, go = Math.abs(y) > 0.15 ? -y : trig; if (Math.abs(go) > Math.hypot(...want) / 8) want = ray.d.map((v) => v * go * 8); if (Math.abs(x) > 0.2 && Math.abs(x) > Math.abs(y) * 0.6) turn = -x * 1.15;
      } else if (fly.src === src) {
        const q = handAt(src, frame); if (!q) continue; const r = turned(sub(q.at, rig.pos), -rig.yaw); if (!fly.at) fly.at = r; const d = turned(sub(r, fly.at), rig.yaw), f = d[0] * h.fw[0] + d[2] * h.fw[2], sd = d[0] * -h.fw[2] + d[2] * h.fw[0];
        want = ray.d.map((v) => v * Math.max(-4, Math.min(8, 1.5 + f * 34))); if (Math.abs(sd) > 0.04) turn = -(sd - Math.sign(sd) * 0.04) * 6;
      }
    }
    const k = Math.min(1, dt * 2.6); fly.v = fly.v.map((v, i) => v + (want[i] - v) * k); if (len(fly.v) > 0.02) rigMove(fly.v.map((v) => v * dt)); if (turn) rigTurn(Math.max(-1.4, Math.min(1.4, turn)) * dt);
    comfort.k = Math.max(comfort.k, comfort.on ? Math.min(0.35, len(fly.v) / 16) : 0);
    // Round the outside as well as through it, but not out of sight of it.
    const m = toModel(), span = hall.on ? 3 * place.scale : 3 * (dive.reach || 4.5); if (m && m.far > span) { leftIt(); return; }
    const y = h.p[1] - place.pos[1], lo = hall.on ? (hall.Y(0) - 0.6) * place.scale : -3 * span, hi = hall.on ? (hall.top + 0.9) * place.scale : 3 * span; if (y < lo) rigMove([0, lo - y, 0]); else if (y > hi) rigMove([0, hi - y, 0]);
    if (hall.on) inside.layer = Math.max(0, Math.min(hall.layers - 1, Math.floor((y / place.scale - hall.y0) / hall.step)));
  }
  function drawSurface(proj, view, m, mat) {
    const u = surfProg.u, e = S.lastHeadPose; gl.useProgram(surfProg.p); gl.uniformMatrix4fv(u.uProj, false, proj); gl.uniformMatrix4fv(u.uView, false, view); gl.uniformMatrix4fv(u.uModel, false, mat); gl.uniform1f(u.uSwell, 0); gl.uniform1f(u.uTone, 1); gl.uniform4fv(u.uFog, [0, 0, 0, 500]); gl.uniform3fv(u.uEye, e ? e.p : [0, 1.6, 0]); gl.uniform3fv(u.uLight, S.light ? S.light.dir : [0, 0, 0]); gl.uniform3fv(u.uLightCol, S.light ? S.light.col : [0, 0, 0]);
    gl.bindVertexArray(m.vao); gl.drawArrays(gl.TRIANGLES, 0, m.n);
  }
  // Inside, always in view: which layer you are at, and the word the model would say there.
  const guide = { fw: null, l: -1, text: '', at: 0 };
  function drawGuide(proj, view) {
    const h = S.lastHeadPose, now = performance.now(); if (!h || S.mode === '2d' || S.menuOpen || journey.on || away.still < 0.6 || !S.nodes.size || inLobby()) { guide.fw = null; return; }
    if (focus.stack.length) return;   // the board of the part says it
    if (!inside.on) { drawPlacard(proj, view); return; }
    guide.fw = guide.fw ? norm(guide.fw.map((v, i) => v + (h.fw[i] - v) * 0.05)) : [...h.fw];
    if (now - guide.at > 300) {
      guide.at = now;
      if (hall.on) { const n = S.nodes.get('L' + inside.layer), g = n && /guess “(.*?)” (\d+%)/.exec(n.d || ''); guide.head = T('layer') + ' ' + inside.layer + ' / ' + (hall.layers - 1); guide.text = g ? T('Next word here') + ': “' + g[1].trim() + '”  ' + g[2] : T('One step of the model: every word passes through it'); }
      else { let best = null, low = 1e9; for (const n of shownParts().n) { if (!n.l && !n.d || n.k === 'label') continue; const w = M.point(modelMatrix(), n.p), d = sub(w, h.p), r = len(d); if (r > 5 || r < 0.05) continue; const v = r * (1 + 6 * (1 - dot(d, h.fw) / r)); if (v < low) { low = v; best = n; } } guide.head = placeSay()[0]; guide.text = best ? partTitle(best) + (plainly(best) ? ' · ' + plainly(best) : '') : placeSay()[1]; }
    }
    drawTag(proj, view, 'guide', guide.head, guide.text, '#7de3ff', [h.p[0] + guide.fw[0] * 1.6, h.p[1] + 0.46, h.p[2] + guide.fw[2] * 1.6], 0.062, true);
  }
  // The name of the place you are in, and what it shows, in a sentence.
  const KIND_SAY = () => ({
    network: T('What goes in is on the left. It passes through one layer after the other, and the answer comes out on the right'),
    graph: T('Every dot is one member and every line joins two that belong together. In each layer every member asks its neighbours once more'),
    text: T('Every word stands on the ring. Each floor is one layer: it looks back at the words before and prepares the next one'),
    vision: T('The picture is cut into tiles. Each floor is one layer in which the tiles look at each other'),
    vlm: T('The picture is cut into tiles, and the words look at them to find the answer'),
    audio: T('The sound flows from one side to the other, and each layer hears more of what it means'),
    diffusion: T('It begins with noise and takes a little of it away at every step, until the picture is there'),
  });
  function placeSay() {
    if (rich.kind === 'life') { const n = S.nodes.get('P.life'); if (n) return [n.l, n.d || '']; }
    const st = S.state, v = st.view || S.source, i = (st.views || []).indexOf(v), hint = (st.view_hints || [])[i] || '', live = worldOf(v) === 'Live';
    return [live ? [st.kind, st.model_title || st.model].filter(Boolean).join(' · ') : roomLabel(v), live && (st.about || KIND_SAY()[S.family]) || hint];
  }
  const placard = { cv: null, tex: null, key: '', h: 1, at: null };
  function drawPlacard(proj, view) {
    if (journey.on || rich.kind === 'data' && S.nodes.has('about')) return;   // the data tells it itself
    const [head, text] = placeSay(), h = S.lastHeadPose; if (!head) return; const key = head + '|' + text;
    if (!placard.cv) { placard.cv = document.createElement('canvas'); placard.cv.width = 1024; placard.cv.height = 256; placard.tex = gl.createTexture(); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, placard.tex);
    if (key !== placard.key) {
      placard.key = key; const c = placard.cv.getContext('2d'), rtl = document.documentElement.dir === 'rtl'; c.clearRect(0, 0, 1024, 256); c.direction = rtl ? 'rtl' : 'ltr'; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.font = '500 31px system-ui, sans-serif'; const L = ['']; for (const w of String(text).split(/\s+/)) { const k = L.length - 1; if (L[k] && c.measureText(L[k] + ' ' + w).width > 930) L.push(w); else L[k] = L[k] ? L[k] + ' ' + w : w; } if (L.length > 3) { L.length = 3; L[2] += ' …'; }
      const rows = text ? L.length : 0, H = 84 + rows * 40; placard.h = H; c.fillStyle = 'rgba(10,18,34,0.86)'; c.beginPath(); c.roundRect(3, 256 - H + 3, 1018, H - 6, 26); c.fill(); c.strokeStyle = 'rgba(125,227,255,0.55)'; c.lineWidth = 3; c.stroke();
      c.fillStyle = '#7de3ff'; c.font = '800 42px system-ui, sans-serif'; c.fillText(head, 512, 256 - H + 44, 960); c.fillStyle = '#e8f1ff'; c.font = '500 31px system-ui, sans-serif'; for (let i = 0; i < rows; i++) c.fillText(L[i], 512, 256 - H + 92 + i * 40, 970);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, placard.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    // Over the model, no higher than one can read without bending the neck; always the same size to the eye.
    const b = modelBox(), q = M.point(modelMatrix(), [b.c ? b.c[0] : 0, b.hi, b.c ? b.c[2] : 0]), d = [q[0] - h.p[0], 0, q[2] - h.p[2]], far = len(d), side = netOn() || hall.on, dir = turned(far > 0.3 ? d.map((v) => v / far) : h.fw, side ? 0.36 : 0), r = Math.max(1.3, Math.min(far, 3.2)), W = (side ? 0.21 : 0.27) * r, V = W * 0.25, over = rich.kind === 'algorithm' || netOn() || S.state.view === 'Bioinformatics' ? 0.13 * r : tok.on ? 9 : 0.03 * r;
    const y = (netOn() || hall.on ? h.p[1] + 0.4 * r : Math.max(h.p[1] + 0.12 * r, Math.min(h.p[1] + (tok.on ? 0.53 : 0.46) * r, h.p[1] + (q[1] - h.p[1]) * r / Math.max(r, far) + over))) + V, at = [h.p[0] + dir[0] * r, y, h.p[2] + dir[2] * r]; placard.at = placard.at && len(sub(at, placard.at)) < 1.5 ? placard.at.map((v, i) => v + (at[i] - v) * 0.12) : at; const c = placard.at, f = norm([h.p[0] - c[0], 0, h.p[2] - c[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident()); gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, [f[2] * W, 0, -f[0] * W]); gl.uniform3fv(quadProg.u.uV, [0, V, 0]); gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  function diveStep(frame, dt) {
    if (!dive.on) { fly.on = false; return; } if (dt <= 0) return;
    if (fly.on) { flyStep(frame, dt); return; }
    const pull = [0, 0, 0]; let n = 0;
    for (const src of [...dive.hands.keys()]) if (!grabs.has(src)) dive.hands.delete(src);
    for (const src of grabs.keys()) {
      const h = handAt(src, frame); if (!h) continue;
      // The hand in the room, not in the world: swimming must not count as moving the hand.
      const r = turned(sub(h.at, rig.pos), -rig.yaw), was = dive.hands.get(src); dive.hands.set(src, r);
      if (was) { const d = turned(sub(r, was), rig.yaw); n++; for (let i = 0; i < 3; i++) pull[i] -= d[i] / dt * 3.2; }
    }
    const mix = n ? Math.min(1, dt * 14) : 0, drag = Math.exp(-dt * (n ? 0.4 : 0.9));
    dive.v = dive.v.map((v, i) => (v + (pull[i] / Math.max(1, n) - v) * mix) * drag);
    const sp = len(dive.v); if (sp > 7) dive.v = dive.v.map((v) => v * 7 / sp);
    if (sp > 0.01) rigMove(dive.v.map((v) => v * dt));
    // Do not lose the model: swim no further than a little outside it.
    const h = S.lastHeadPose; if (h && !hall.on) { const m = toModel(); if (m && m.far > 1.45 * dive.reach && !grabs.size) { leftIt(); return; } }
    if (h && hall.on) {
      const d = [h.p[0] - place.pos[0], 0, h.p[2] - place.pos[2]], far = len(d), max = 1.9 * place.scale, y = (h.p[1] - place.pos[1]) / place.scale, lo = hall.Y(0) - 0.35, hi = hall.top + 0.5;
      if (far > 1.3 * place.scale && !grabs.size) { leftIt(); return; }
      const fix = [far > max ? d[0] * (max / far - 1) : 0, y < lo ? (lo - y) * place.scale : y > hi ? (hi - y) * place.scale : 0, far > max ? d[2] * (max / far - 1) : 0]; if (len(fix) > 1e-4) rigMove(fix);
      inside.layer = Math.max(0, Math.min(hall.layers - 1, Math.floor((y - hall.y0) / hall.step)));
      if (inside.layer !== dive.layer) { dive.layer = inside.layer; for (const src of grabs.keys()) haptic(src, 0.15); }
    }
  }
  // Step through the words; Play goes on by itself, and from the start again at the end.
  // Other scenes that run in steps (an algorithm, an alignment) are stepped by their own action.
  // On the way to another room nothing is stepped: a late step here would bring this one back.
  const leaving = () => !!S.going && S.state.view !== S.going.view && performance.now() < S.going.until;
  const stepper = () => (!leaving() && !hall.on && S.timeline && S.timeline.count > 1 ? viewAction('step') || viewAction('replay') : null);
  function stepScene(d, to) {
    const a = stepper(), one = /replay$/.test(a.name) ? 1 : 0, at = (S.timeline.position | 0) - 1, next = to != null ? to : Math.max(0, Math.min(S.timeline.count - 1, at + d));
    if (next !== at) ask(a.name, one ? { step: next + 1 } : { to: next }, (r, err) => { if (err) { S.play = false; toast(err); } }); S.playAt = performance.now();
  }
  function stepToken(d) {
    if (stepper()) { stepScene(d); return; }
    if (!hall.on && S.timeline) { send({ t: 'select', id: 'tl' + Date.now(), token: Math.max(0, Math.min(S.timeline.count - 1, (S.timeline.position | 0) - 1 + d)) }); return; }
    const k = [...hall.ang.keys()], i = k.indexOf(hall.stage); if (i < 0) { toast(T('Run a prompt first')); return; }
    const j = Math.max(0, Math.min(k.length - 1, i + d)); if (j !== i) send({ t: 'select', id: 'step' + Date.now(), token: k[j] }); S.playAt = performance.now();
  }
  function togglePlay() {
    S.play = !S.play; S.playAt = 0; if (!S.play) return;
    if (netOn() && net.front >= net.n + 1.3) net.front = -1;
    else if (stepper()) { if (S.timeline.position >= S.timeline.count) stepScene(1, 0); }
    else if (hall.on && !S.state.busy) { const k = [...hall.ang.keys()]; if (k.length && k.indexOf(hall.stage) >= k.length - 1) { const g = k.findIndex((t) => { const n = S.nodes.get('t' + t); return n && n.c !== '#96beff'; }); send({ t: 'select', id: 'step' + Date.now(), token: k[Math.max(0, g < 0 ? 0 : g - 1)] }); } }
  }
  function playStep(now) {
    // Short ones slowly enough to read, long ones in about twenty seconds; faster or slower from the desk.
    if (S.play && stepper()) { const end = S.timeline.position >= S.timeline.count, per = (rich.kind === 'life' ? 4200 : Math.max(90, Math.min(420, 20000 / S.timeline.count))) / S.speed, d = Math.max(1, Math.round(70 / per)); if (end) { S.play = false; return; } if (now - (S.playAt || 0) > Math.max(70, per)) stepScene(d); return; }
    if (!S.play || !hall.on || !hall.ang.size) return;
    const k = [...hall.ang.keys()], i = k.indexOf(hall.stage), busy = S.state && S.state.busy, last = i >= k.length - 1;
    if (now - (S.playAt || 0) < (busy ? 400 : last ? 3000 : 900 / S.speed)) return;
    S.playAt = now;
    if (journey.on) return;
    // At the last word it stops there, with the whole answer in view; Play goes through it again.
    if (!last) stepToken(1); else if (!busy) S.play = false;
  }
  // The first thing in a headset is the model at work: Live opens by itself and runs.
  function liveFirst(n = 0, asked = false, trip = S.trip) {
    if (trip !== S.trip) return;   // you went somewhere else meanwhile
    if (!S.session || n > 40 || !asked && store.get('modeldive.autolive') === '0') return;
    if (lobby.on) return; const v = modelView();
    if (S.state.view !== v) { if (n % 8 === 0 && (S.state.views || []).includes(v) && S.connected) openRoom(v, true); setTimeout(() => liveFirst(n + 1, asked, trip), 400); return; }
    const run = (S.state.actions || []).find((a) => a.name === 'view.live.run' || a.name === 'view.live_network.run'); if (!run) { setTimeout(() => liveFirst(n + 1, asked, trip), 400); return; }
    // Not a language model: it runs on its own example (as soon as it has loaded).
    if (v === 'Live network' || (S.state.kind && S.source === v && !/^(text|recurrent)?$/.test(S.family || '') && !hall.on)) { ask(run.name, {}, (r) => { if (r && /still loading|loading the/i.test(String(r.message || ''))) setTimeout(() => liveFirst(n + 1, asked, trip), 700); }); return; }
    S.play = true;
    const done = [...S.nodes.values()].some((x) => x.k === 'token' && x.c !== '#96beff');
    if (S.nodes.has('cellgemma_core')) { if (!S.state.busy && !S.nodes.has('gene_0')) ask('view.live.cell', {}); return; }
    if (!S.state.busy && !done) { toast(T('Starting the live run…')); call(run.name, S.lastPrompt ? { prompt: S.lastPrompt } : {}); }
  }
  function elevator(d) { const l = Math.max(0, Math.min(layerCount() - 1, inside.layer + d)); goInside(l); }
  // Where you were when you left: stepping out, going home or taking the headset off is no loss.
  let spot = null; try { spot = JSON.parse(store.get('modeldive.spot') || 'null'); if (!spot || ![...spot.head, ...spot.fw, ...spot.place.pos, spot.place.yaw, spot.place.scale, spot.up].every(Number.isFinite)) spot = null; } catch (_) { spot = null; }
  function keepSpot() {
    const h = S.lastHeadPose; if (!S.session || !h || lobby.on || !S.nodes.size || !S.state.view) return;
    spot = { view: S.state.view, model: S.state.model, inside: inside.on, layer: inside.layer, dive: dive.on, reach: dive.reach, base: dive.base, place: { pos: [...place.pos], yaw: place.yaw, scale: place.scale }, head: [...h.p], fw: [...h.fw], up: rig.pos[1] };
    store.set('modeldive.spot', JSON.stringify(spot));
  }
  const canBack = () => !!spot && spot.model === S.state.model && (S.state.views || []).includes(spot.view) && (inLobby() || !inside.on && spot.inside);
  function backToSpot() {
    const q = spot; if (!q) return; const trip = S.trip = (S.trip || 0) + 1; lobby.on = false; S.menuOpen = false; S.play = true; blinkNow(); let there = 0;
    const go = (n) => {
      if (trip !== S.trip || !S.session || n > 50) return;
      if (S.state.view !== q.view) { if (n % 8 === 0) openRoom(q.view, true); setTimeout(() => go(n + 1), 250); return; }
      if (n && ++there < 4) { setTimeout(() => go(n + 1), 200); return; }   // its scene is placed first
      blinkNow(); place.pos = [...q.place.pos]; place.yaw = q.place.yaw; place.scale = q.place.scale; ar.lockModel = false; S.needPlace = false; S.placeUntil = 0; S.centre = 0;
      inside.on = q.inside; inside.layer = q.layer; dive.on = q.dive; dive.v = [0, 0, 0]; dive.reach = q.reach; dive.base = q.base; fly.on = false; rigTo(q.head[0], q.head[2], q.fw); rigMove([0, q.up - rig.pos[1], 0]); vcon.pose = null; dock.c = null; dock.key = ''; S.dirty = true;
    };
    go(0);
  }
  function popOut(lost) { if (S.session && inside.on && lost !== 'lost') keepSpot(); inside.on = false; dive.on = false; inside.ride = null; S.dirty = true; vcon.pose = null; if (S.session) { blinkNow(); if (S.lastHeadPose) rigMove([0, -rig.pos[1], 0]); enterPlace(); } else if (hall.on) { fit(); const d = orbit.dist; flyTo([0, hall.top * 0.5, 0], d); orbit.dist = 0.3; orbit.pitch = 0.2; } else { fit(); flyTo([0, 0.6, 0], orbit.dist); orbit.pitch = 0.35; } }
  // Ride the token: follow the stage token's stream from the embedding to the last layer.
  function rideToken() {
    const st = [...S.nodes.values()].filter((n) => n.k === 'stream'); if (!st.length) { toast(T('Run a prompt first')); return; }
    const tok = Math.max(...st.map((n) => n.t.token));
    const path = st.filter((n) => n.t.token === tok).sort((a, b) => a.p[1] - b.p[1]).map((n) => n.p);
    inside.on = true; inside.ride = { path, t: 0 };
  }
  // Pressing the path walks there: so hands and gaze, which have no stick, can walk too.
  function walkTo(at) { const h = S.lastHeadPose; if (!h || ar.lockMe) return; inside.ride = { walk: at, v: 0, far: Math.hypot(at[0] - h.p[0], at[2] - h.p[2]) }; }
  function rideStep(dt) {
    const r = inside.ride; if (!r) return;
    if (r.walk) {   // to the place you pressed on the path, at a walking pace, gently at both ends
      const h = S.lastHeadPose, d = h && [r.walk[0] - h.p[0], 0, r.walk[2] - h.p[2]], far = d ? len(d) : 0;
      if (!S.session || far < 0.03) { inside.ride = null; return; }
      r.v = Math.min(r.v + dt * 5, 1.8 + r.far * 0.25, 0.15 + far * 3); const k = Math.min(1, r.v * dt / far);
      rigMove([d[0] * k, 0, d[2] * k]); if (comfort.on) comfort.k = Math.min(0.4, comfort.k + dt * 4); S.dirty = true; return;
    }
    r.t = Math.min(r.path.length - 1, r.t + dt * 1.6);
    const i = Math.floor(r.t), f = r.t - i, a = r.path[i], b = r.path[Math.min(i + 1, r.path.length - 1)];
    const p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    if (S.session) { place.scale = 30; place.pos = [-p[0] * 30, -p[1] * 30 + 1.4, -p[2] * 30 + 0.3]; }
    else { orbit.target = [p[0], p[1] + 0.002, p[2] + 0.02]; orbit.dist = 0.0001; orbit.pitch = 0.25; }
    inside.layer = Math.max(0, i - 1);
    if (r.t >= r.path.length - 1) inside.ride = null;
  }

