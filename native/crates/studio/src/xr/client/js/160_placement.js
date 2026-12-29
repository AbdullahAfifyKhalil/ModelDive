  // Links between parts of different models (the open one, each live tower `S<n>.…`, shelf
  // copies): drawn as a thin line, choosing one end lights the other; saved with the room.
  S.links = saved('modeldive.links');
  function saveLinks() { store.set('modeldive.links', JSON.stringify(S.links)); }
  const groupKey = (id) => { const m = /^(S\d+|R\d+)\./.exec(id || ''); return m ? m[1] : 'main'; };
  function startLink() { if (!S.selected) { toast(T('Choose something first')); return; } S.linking = S.selected; toast(T('Now choose the part of another model to link')); }
  function finishLink(id) {
    const a = S.linking; S.linking = null;
    if (!a || !id || a === id) return false;
    if (groupKey(a) === groupKey(id)) { toast(T('Link parts of two different models')); return true; }
    if (!S.links.some((l) => (l.a === a && l.b === id) || (l.a === id && l.b === a))) S.links.push({ a, b: id });
    saveLinks(); toast(T('Linked')); S.dirty = true; return true;
  }
  function linkedTo(id) { return S.links.filter((l) => l.a === id || l.b === id).map((l) => (l.a === id ? l.b : l.a)); }
  function linkLines() {
    const out = [];
    for (const l of S.links) {
      const a = S.nodes.get(l.a), b = S.nodes.get(l.b); if (!a || !b) continue;
      const hot = S.selected === l.a || S.selected === l.b;
      const c = S.lightTheme ? [0.85, 0.35, 0.05, hot ? 1 : 0.6] : [1, 0.75, 0.3, hot ? 1 : 0.55];
      out.push(...a.p, ...c, ...b.p, ...c);
    }
    return out;
  }

  // Radial menu at the pinch point (hands: pinch and hold on empty space; controllers: hold
  // trigger on empty space; 2-D: right-click or long-press): eight commands on a ring facing
  // you; move toward one and let go to run it, let go in the middle to cancel.
  // Where you stand: the room you walk in (WebXR's floor space), moved and turned in the world.
  const rig = { pos: [0, 0, 0], yaw: 0 };
  const turned = (v, a) => { const c = Math.cos(a), n = Math.sin(a); return [v[0] * c + v[2] * n, v[1], v[2] * c - v[0] * n]; };
  function rigApply() {
    if (!S.baseSpace) return;
    // WebXR asks where the world's origin lies in your room: the inverse of where you stand.
    const o = turned([-rig.pos[0], -rig.pos[1], -rig.pos[2]], -rig.yaw), h = -rig.yaw / 2;
    S.refSpace = S.baseSpace.getOffsetReferenceSpace(new XRRigidTransform({ x: o[0], y: o[1], z: o[2] }, { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }));
  }
  function rigMove(d) { rig.pos = [rig.pos[0] + d[0], rig.pos[1] + d[1], rig.pos[2] + d[2]]; if (S.lastHeadPose) S.lastHeadPose.p = S.lastHeadPose.p.map((x, i) => x + d[i]); if (menuPose) menuPose.c = menuPose.c.map((x, i) => x + d[i]); rigApply(); }
  // Turn on the spot: about your head, not about the middle of the room.
  function rigTurn(a) {
    const h = S.lastHeadPose; if (!h) return;
    const r = turned(sub(rig.pos, h.p), a); rig.pos = [h.p[0] + r[0], rig.pos[1], h.p[2] + r[2]]; rig.yaw += a; h.fw = turned(h.fw, a);
    // An open menu comes with you: left behind, it could not be reached.
    if (menuPose) { const m = turned(sub(menuPose.c, h.p), a); menuPose = { c: [h.p[0] + m[0], h.p[1] + m[1], h.p[2] + m[2]], u: turned(menuPose.u, a), v: turned(menuPose.v, a) }; }
    rigApply();
  }
  // Stand on the floor at (x, z), looking along `fw`.
  function rigTo(x, z, fw) {
    const h = S.lastHeadPose; if (!h) return;
    if (fw) rigTurn(Math.atan2(fw[0], fw[2]) - Math.atan2(h.fw[0], h.fw[2]));
    rigMove([x - h.p[0], -rig.pos[1], z - h.p[2]]);
  }
  // The doors stand round you, wherever in your room you put the headset on: the middle of the room
  // may be metres away, and a door would be in your face. The first poses of a visit can still
  // jump, so it is looked at once more a moment later.
  function centre() {
    if (!S.centre) return;
    const n = S.centre--, h = S.lastHeadPose; if (n !== 30 && n !== 1 || !inLobby() || ar.lockModel || S.menuOpen) return;
    if (n === 30 || Math.hypot(h.p[0], h.p[2]) > 0.2) { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; dock.key = ''; S.needPlace = true; }
  }
  // A short blink covers every jump of the viewpoint: a cut is comfortable, a slide is not.
  const blink = { at: -1e9 };
  function blinkNow() { blink.at = performance.now(); }
  // The model's box in its own space, without the sky, portals and wall panels around it.
  function modelBox() {
    if (hall.on) return { lo: hall.Y(0) - 0.16, hi: hall.top, r: hall.R * 1.12 };
    const all = shownParts(); return all.box || (all.box = boxOf(all.n));
  }
  function boxOf(parts) {
    // The parts' own middle: a room's contents can stand well away from its origin.
    // A molecule is its chain: the maps of numbers beside it do not move its middle.
    const mol = S.nodes.has('ca0');
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const n of parts) {
      if (!n.p || n.k === 'star' || (n.k === 'panel' && S.family !== 'network') || n.k === 'portal' || n.k === 'cloud' || (mol && n.k === 'point') || (n.k === 'label' && S.family === 'dataset')) continue;
      for (let i = 0; i < 3; i++) { const e = n.b ? n.b[i] : n.s || 0; lo[i] = Math.min(lo[i], n.p[i] - e); hi[i] = Math.max(hi[i], n.p[i] + e); }
    }
    if (!isFinite(lo[1])) return { lo: 0, hi: 1, r: 0.5 };
    return { lo: lo[1], hi: hi[1], r: Math.max(0.1, Math.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 2), c: [(lo[0] + hi[0]) / 2, 0, (lo[2] + hi[2]) / 2] };
  }
  // The model in front of you: its front to you, a little below your eyes, near enough to reach
  // into and small enough to see whole.
  // A molecule is shown from the side of its helices (end on, a coil is only a ring), turned a
  // little so that one does not hide the next.
  function longSide() {
    let n = 0, xx = 0, zz = 0, xz = 0; for (let i = 0; S.nodes.has('ca' + (i + 4)); i++) { const d = sub(S.nodes.get('ca' + (i + 4)).p, S.nodes.get('ca' + i).p); n++; xx += d[0] * d[0]; zz += d[2] * d[2]; xz += d[0] * d[2]; }
    return n < 2 ? 0 : 0.5 * Math.atan2(2 * xz, xx - zz) + 0.45;
  }
  function placeFront() { if (S.session && focus.stack.length && wb.pose && wb.pose.view === S.state.view) return;
    const h = S.lastHeadPose; if (!h) { S.needPlace = true; return; }
    S.needPlace = false;
    const b = modelBox(), sc = Math.min((rich.kind === 'data' ? 2.3 : 1.55) / Math.max(0.05, b.hi - b.lo), (S.nodes.has('ca0') ? 1.0 : /^algorithm/.test(S.family || '') ? 1.05 : (S.family === 'network' || rich.kind === 'graph') ? 1.5 : rich.kind === 'data' ? 2.1 : rich.kind === 'life' ? 1.6 : 0.85) / b.r, 4), dist = ((S.family === 'network' || rich.kind === 'graph') ? 0.95 : rich.kind === 'data' ? 0.35 : rich.kind === 'life' ? 0.3 : 1.35) + b.r * sc;
    const low = rich.kind === 'life' ? h.p[1] - 0.42 : Math.max(0.12, h.p[1] - 0.2 - (b.hi - b.lo) * sc / 2);
    place.scale = Math.max(0.05, sc); place.yaw = Math.atan2(-h.fw[0], -h.fw[2]) + longSide();
    const c = turned((b.c || [0, 0, 0]).map((v) => v * place.scale), place.yaw);
    place.pos = [h.p[0] + h.fw[0] * dist - c[0], low - b.lo * sc, h.p[2] + h.fw[2] * dist - c[2]];
    if (S.mode === 'immersive-ar') ar.floorY = 0;
    vcon.pose = null; S.dirty = true; S.labelsDirty = true;
  }
  function recenterXR() {
    if (S.lastHeadPose) { blinkNow(); rigMove([0, -rig.pos[1], 0]); }
    inside.on = false; dive.on = false; inside.ride = null; S.spin = false; menuPose = null; S.menuFixed = false; dock.c = null; air.v = [0, 0, 0];
    if (ar.lockModel) placeFront(); else enterPlace(); savePlacement();
    toast(T('Overview'));
  }
  const RADIAL = [
    ['Walk in', () => (inside.on ? popOut() : goInside(inside.layer || 0))],
    ['Auto-spin', () => { S.spin = !S.spin; toast(T('Auto-spin') + ': ' + T(S.spin ? 'on' : 'off')); }],
    ['Bigger', () => { place.scale = Math.min(40, place.scale * 1.35); S.dirty = true; savePlacement(); }],
    ['Smaller', () => { place.scale = Math.max(0.05, place.scale / 1.35); S.dirty = true; savePlacement(); }],
    ['Lock model', () => toggleLockModel()],
    ['Size: desk', () => preset('desk')],
    ['Reset', () => recenterXR()],
    ['Menu', () => toggleMenu()],
  ];
  const radial = { on: false, c: null, u: null, v: null, pick: -1, src: null, at: 0, tex: null, key: '' };
  function radialOpen(c, head, src) {
    const f = norm(sub(head, c)), up = [0, 1, 0];
    let u = cross(up, f); if (len(u) < 1e-3) u = [1, 0, 0]; u = norm(u); const v = cross(f, u);
    Object.assign(radial, { on: true, c, u, v, pick: -1, src, at: performance.now() });
    haptic(src, 0.3);
  }
  function radialAim(p) {
    const d = sub(p, radial.c), x = dot(d, radial.u), y = dot(d, radial.v);
    const r = Math.hypot(x, y), k = r < 0.035 ? -1 : (Math.round(Math.atan2(y, x) / (Math.PI / 4)) + 8) % 8;
    if (k !== radial.pick) { radial.pick = k; radial.key = ''; if (k >= 0) haptic(radial.src, 0.1); }
  }
  function radialClose(run) { const k = radial.pick; radial.on = false; if (run && k >= 0) { toast(T(RADIAL[k][0])); RADIAL[k][1](); } }
  const rcanvas = document.createElement('canvas'); rcanvas.width = rcanvas.height = 512; const rctx = rcanvas.getContext('2d');
  function radialTexture() {
    const key = (S.lightTheme ? 'L' : 'D') + radial.pick;
    if (radial.tex && radial.key === key) return radial.tex;
    const c = rctx; c.clearRect(0, 0, 512, 512);
    for (let i = 0; i < 8; i++) {
      const a0 = (i - 0.5) * Math.PI / 4, a1 = (i + 0.5) * Math.PI / 4;
      c.beginPath(); c.arc(256, 256, 250, -a1, -a0); c.arc(256, 256, 90, -a0, -a1, true); c.closePath();
      c.fillStyle = i === radial.pick ? (S.lightTheme ? '#d9730d' : '#ffb040') : (S.lightTheme ? 'rgba(255,255,255,0.94)' : 'rgba(22,27,34,0.92)'); c.fill();
      c.strokeStyle = S.lightTheme ? '#c8ced6' : '#30363d'; c.lineWidth = 3; c.stroke();
      const a = i * Math.PI / 4; c.fillStyle = i === radial.pick ? '#111' : (S.lightTheme ? '#1f2328' : '#e6edf3');
      c.font = '600 30px system-ui, sans-serif'; c.textAlign = 'center'; c.textBaseline = 'middle';
      c.fillText(T(RADIAL[i][0]).slice(0, 12), 256 + Math.cos(a) * 170, 256 - Math.sin(a) * 170);
    }
    radial.tex = radial.tex || gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, radial.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, rcanvas);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    radial.key = key; return radial.tex;
  }
  const tags = new Map();
  function drawTag(proj, view, id, head, text, colour, at, high, world) {
    if (!text || !S.lastHeadPose) return;
    const key = head + '|' + text + '|' + colour; let t = tags.get(id);
    if (!t) { t = { cv: document.createElement('canvas'), tex: gl.createTexture(), key: '' }; t.cv.width = 1024; t.cv.height = 128; tags.set(id, t); }
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.tex);
    if (t.key !== key) {
      t.key = key; const c = t.cv.getContext('2d'), rtl = /[\u0590-\u08ff]/.test(text); c.clearRect(0, 0, 1024, 128); c.textBaseline = 'middle'; c.textAlign = 'center'; c.direction = rtl ? 'rtl' : 'ltr';
      c.font = '700 31px system-ui, sans-serif'; c.lineWidth = 6; c.strokeStyle = 'rgba(4,8,18,0.85)'; c.strokeText(head, 512, 24); c.fillStyle = colour; c.fillText(head, 512, 24); c.font = '700 50px system-ui, sans-serif'; c.lineWidth = 8; c.lineJoin = 'round'; c.strokeStyle = 'rgba(4,8,18,0.85)';
      const tail = text.length > 200 ? text.slice(-200) : text, big = Math.max(30, Math.min(50, 50 * 975 / Math.max(1, c.measureText(tail).width))); c.font = '700 ' + big + 'px system-ui, sans-serif'; let w = tail;
      // The longest end that fits, found by halving: a model at work changes this text many times a second.
      if (tail !== text || c.measureText(tail).width > 990) { let lo = 4, hi = tail.length; while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (c.measureText('…' + tail.slice(-mid)).width > 990) hi = mid - 1; else lo = mid; } w = '…' + tail.slice(-lo).replace(/^[\udc00-\udfff]/, '').replace(/^\S{1,14}\s+(?=\S)/, ''); }
      c.strokeText(w, 512, 82); c.fillStyle = '#f4f8ff'; c.fillText(w, 512, 82);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, t.cv); gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    const c = world ? at : M.point(modelMatrix(), at), f = norm([S.lastHeadPose.p[0] - c[0], 0, S.lastHeadPose.p[2] - c[2]]);
    gl.useProgram(quadProg.p); gl.uniformMatrix4fv(quadProg.u.uProj, false, proj); gl.uniformMatrix4fv(quadProg.u.uView, false, view); gl.uniformMatrix4fv(quadProg.u.uModel, false, M.ident());
    gl.uniform1f(quadProg.u.uScale, 1); gl.uniform1i(quadProg.u.uBill, 0); gl.uniform1f(quadProg.u.uAlpha, 1); gl.uniform1i(quadProg.u.uTex, 0);
    gl.uniform3fv(quadProg.u.uC, c); gl.uniform3fv(quadProg.u.uU, [f[2] * high * 8, 0, -f[0] * high * 8]); gl.uniform3fv(quadProg.u.uV, [0, high, 0]);
    gl.bindVertexArray(labels.vao); gl.depthMask(false); gl.drawArrays(gl.TRIANGLES, 0, 6); gl.depthMask(true);
  }
  // The question itself, without the chat template's turns around it.
  const asked = (t) => { const i = t.search(/user[\s↵·]/), q = i < 0 ? t : t.slice(i + 4); return q.replace(/<\|[^|]*\|>/g, '').replace(/[\s↵·]*(assistant[\s↵·]*)?$/, '').replace(/^[\s↵·]+/, ''); };
  function drawStep(proj, view) {
    if (rich.kind !== 'algorithm' || S.mode === '2d' || inside.on || !S.timeline || S.timeline.count < 2 || !/ — /.test(S.title || '')) return;
    const b = modelBox(), c = b.c || [0, 0, 0], [name, ...note] = S.title.split(' — '); drawTag(proj, view, 'step', name + '  ' + S.timeline.position + ' / ' + S.timeline.count, note.join(' — '), '#ffd479', [c[0], b.hi + 0.2 / place.scale, c[2]], 0.078);
  }
