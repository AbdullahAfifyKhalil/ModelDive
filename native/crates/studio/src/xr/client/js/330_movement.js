  // A new session or a new scene: where you locked it, else at its own place, in front of you.
  function enterPlace() {
    if (inside.on) { ar.lockModel = false; return; }   // one stands in it already, at its own size
    // Only a place that was locked comes back. Any other left the size and the spot of a visit long
    // ago over the new scene: one woke up thirty times too small, or far away.
    const was = { pos: [...place.pos], yaw: place.yaw, scale: place.scale };
    ar.lockModel = false; if (loadPlacement() && ar.lockModel) { S.needPlace = false; return; }
    ar.lockModel = false; Object.assign(place, was);
    if (S.session && S.lastHeadPose && worldOf(S.state.view)) { blinkNow(); rigTo(0, 0, [0, 0, -1]); dock.c = null; }
    placeFront();
  }
  function radius() { if (hall.on) return Math.max(hall.R * 1.2, hall.top * 0.6); let r = 0; for (const n of S.nodes.values()) r = Math.max(r, len(n.p)); return r; }

  function poseOf(space, frame) { const p = space && frame.getPose(space, S.refSpace); return p ? p.transform : null; }

  // A controller you put down: the headset goes on giving a place for it, a guess beside your face.
  // It is hidden, its beam too, until it is touched or seen again.
  const downs = new Map(), down = (src) => { const d = downs.get(src); return !!(d && d.off); };
  function watchDowns(frame) {
    const all = [...frame.session.inputSources], hands = all.some((x) => x.hand), h = S.lastHeadPose, now = performance.now();
    for (const src of downs.keys()) if (!all.includes(src)) downs.delete(src);
    for (const src of all) {
      if (src.hand || !src.gamepad || src.targetRayMode !== 'tracked-pointer') continue;
      const d = downs.get(src) || { since: 0, off: false, at: null, moved: now }; downs.set(src, d);
      const q = frame.getPose(src.gripSpace || src.targetRaySpace, S.refSpace), t = q && q.transform.position, g = src.gamepad;
      const used = [...g.buttons].some((b) => b && (b.pressed || b.touched || b.value > 0.02)) || [...g.axes].some((a) => Math.abs(a) > 0.1);
      if (t) { const at = turned(sub([t.x, t.y, t.z], rig.pos), -rig.yaw); if (!d.at || len(sub(at, d.at)) > 0.004) { d.at = at; d.moved = now; } }
      const face = t && h && len(sub([t.x, t.y, t.z], h.p)) < 0.2;
      if (used || !(!q || q.emulatedPosition || face || (hands && now - d.moved > 2000))) { d.since = 0; d.off = false; continue; }
      d.since = d.since || now; d.off = now - d.since > 400;
    }
  }

  function rayOf(src, frame) {
    if (down(src)) return null;
    const p = poseOf(src.targetRaySpace, frame);
    if (!p) return null;
    const m = p.matrix;
    return { o: [m[12], m[13], m[14]], d: [-m[8], -m[9], -m[10]] };
  }

  // The button a hand means: the one under its beam, or the one it left within the last fifth of
  // a second (closing the fingers or pulling the trigger moves the beam).
  const aims = new WeakMap();
  function aimAt(src, i) { const a = aims.get(src) || { i: -1, prev: -1, at: 0 }; if (i !== a.i) { a.prev = a.i; a.i = i; a.at = performance.now(); aims.set(src, a); } }
  function menuAim(src, mh) {
    if (!S.menuOpen) return -1;
    const a = aims.get(src), i = mh ? mh.menu : a ? a.i : -1;
    return a && a.prev >= 0 && a.prev < menuButtons.length && performance.now() - a.at < 200 && a.i !== a.prev ? a.prev : i;
  }
  function onSelectStart(e) {
    S.primary = e.inputSource;
    const ray = rayOf(e.inputSource, e.frame);
    const mh = ray && pickMenu(ray.o, ray.d);
    const over = menuAim(e.inputSource, mh);
    if (mh || over >= 0) { S.frame = e.frame; learn.held = e.inputSource; if (mh) S.menuCursor = [mh.px, mh.py]; if (over >= 0) menuPress(over, e.inputSource); else dragMenu(e.inputSource, mh); return; }
    { const dk = ray && dockPick(ray.o, ray.d), a = dock.aims.get(e.inputSource); if (dk || (!S.menuOpen && a && performance.now() - a.at < 200)) { selecting.set(e.inputSource, { dock: dk ? dk.dock : a.i, t: 1 }); haptic(e.inputSource, 0.2); return; } }
    if (flying()) { fly.src = e.inputSource; fly.at = null; const on = ray && pick(ray.o, ray.d); fly.tap = { at: performance.now(), hit: on && on.node ? on : null, ray }; return; }
    if (ar.align.mode === 'touch') { const p = touchPoint(e.inputSource, e.frame); if (p) alignPoint(p); return; }
    if (ar.placing) { placeAtReticle(e.inputSource, e.frame); return; }
    const wh = ray && wbPick(ray.o, ray.d);
    if (wh) { if (wbPress(wh)) haptic(e.inputSource, 0.4); else if (S.session && wb.pose && wb.pose.c) { wb.drag = { src: e.inputSource, t: wh.t, off: sub(wb.pose.c, [0, 1, 2].map((i) => ray.o[i] + ray.d[i] * wh.t)) }; haptic(e.inputSource, 0.3); } return; }
    const lit = lits.get(e.inputSource), hit = lit && lit.hit && performance.now() - lit.at < 120 ? lit.hit : ray && (pick(ray.o, ray.d) || pickPlace(ray.o, ray.d));
    if (!hit && S.menuOpen && S.vtab === 'part') { S.menuOpen = false; S.vtab = 'quick'; S.menuDirty = true; }
    if (hit) { hit.from = { t: performance.now(), d: ray && ray.d, at: roomAt(e.inputSource, e.frame) }; selecting.set(e.inputSource, hit); if (hit.timeline != null) choose(hit); if (hit.node) haptic(e.inputSource, 0.25); }
    else {
      // Hands and gaze have no menu button: two quick pinches on empty space open the menu.
      const now = performance.now();
      const hand = e.inputSource.handedness;   // two pinches by one hand; one by each is holding the model
      if (S.menuOpen && boardOn()) return;   // a hand that slips beside a lesson does not end it
      if (S.menuOpen) { S.menuOpen = false; S.vtab = 'quick'; S.menuDirty = true; S.lastEmpty = 0; return; }   // beside the menu: it closes
      if (!dive.on && now - (S.lastEmpty || 0) < 450 && S.lastHand === hand && !grabs.size) { toggleMenu(); S.lastEmpty = 0; return; }
      S.lastEmpty = now; S.lastHand = hand; S.tap = ray && { src: e.inputSource, t: now, ray };
      startGrab(e.inputSource, e.frame, true);
      // Held still for half a second: the eight quick things, around the hand.
      const at = !inLobby() && !dive.on && pinchPoint(e.inputSource, e.frame); S.hold = at ? { src: e.inputSource, at, t: now } : null;
    }
  }

  function onSelectEnd(e) {
    if (learn.held === e.inputSource) { learn.held = null; learn.key = ''; }
    if (dropMenu(e.inputSource)) return;
    if (S.hold && S.hold.src === e.inputSource) S.hold = null;
    if (fly.src === e.inputSource) {
      fly.src = null; fly.at = null; const t = fly.tap; fly.tap = null;
      // A quick press on a part, in flight, is a question about it: stop there and show its card.
      if (t && t.hit && performance.now() - t.at < 320) { fly.v = [0, 0, 0]; haptic(e.inputSource, 0.4); choose(t.hit); openCard(t.hit.node, [0, 1, 2].map((k) => t.ray.o[k] + t.ray.d[k] * t.hit.t * place.scale)); }
      return;
    }
    if (radial.on && radial.src === e.inputSource) { radialClose(true); grabs.delete(e.inputSource); selecting.delete(e.inputSource); return; }
    const pg = partGrabs.get(e.inputSource);
    if (pg) { partGrabs.delete(e.inputSource); selecting.delete(e.inputSource); releasePart(pg); return; }
    const hit = selecting.get(e.inputSource);
    selecting.delete(e.inputSource);
    grabs.delete(e.inputSource);
    // In the 3-D world a short press on the bare floor walks there too (a long one takes hold).
    const tap = S.tap; S.tap = null;
    if (tap && tap.src === e.inputSource && !hit && performance.now() - tap.t < 320 && inside.on && !dive.on && room.kind === 'world' && S.style === 'world' && !S.menuOpen) {
      const y = tap.ray.d[1], far = y < -0.05 ? (place.pos[1] - tap.ray.o[1]) / y : 0;
      if (far > 0 && far < 9) walkTo([0, 1, 2].map((k) => tap.ray.o[k] + tap.ray.d[k] * far));
    }
    // A button answers when it is let go: a pinch that moved away was a pull, not a press.
    if (hit && hit.dock != null) { dockPress(hit.dock, e.inputSource); return; }
    if (hit && hit.place) { haptic(e.inputSource, 0.5); goPlace(hit.place); return; }
    if (hit && hit.node && hit.node.id === 'path' && S.family === 'way' && inside.on) { const ray = rayOf(e.inputSource, e.frame); if (ray) { S.menuOpen = false; const at = [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * hit.t * place.scale), c = place.pos[0]; at[0] = Math.max(c - 0.3, Math.min(c + 0.3, at[0])); walkTo(at); } return; }
    // Only a short press with a still hand asks about a part. Inside a model there is a part behind
    // everything you do, and a pull to move opened its card in your face.
    if (hit && hit.timeline == null && !pressed(hit, e)) return;
    if (hit && hit.timeline == null) {
      choose(hit);
      const n = hit.node, ray = n && !portalOf(n) && !/^(cloud|star)$/.test(n.k) && rayOf(e.inputSource, e.frame);
      if (ray) openCard(n, [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * hit.t * place.scale)); else if (S.menuOpen && S.vtab === 'part') { S.menuOpen = false; S.vtab = 'quick'; }
    }
  }

  // Where the hand is in the room, whatever the world does.
  function roomAt(src, frame) { const h = handAt(src, frame); return h ? turned(sub(h.at, rig.pos), -rig.yaw) : null; }
  function pressed(hit, e) {
    const f = hit.from; if (!f) return true; const at = roomAt(e.inputSource, e.frame), ray = rayOf(e.inputSource, e.frame);
    return performance.now() - f.t < (dive.on ? 350 : 600) && !(f.at && at && len(sub(at, f.at)) > 0.03) && !(f.d && ray && dot(norm(f.d), norm(ray.d)) < 0.99);
  }
  // Where a hand pinches (between thumb and index tips), or 30 cm along a controller's ray.
  function pinchPoint(src, frame) {
    if (src.hand && frame.getJointPose) {
      const a = src.hand.get('thumb-tip'), b = src.hand.get('index-finger-tip');
      const pa = a && frame.getJointPose(a, S.refSpace), pb = b && frame.getJointPose(b, S.refSpace);
      if (pa && pb) { const x = pa.transform.position, y = pb.transform.position; return [(x.x + y.x) / 2, (x.y + y.y) / 2, (x.z + y.z) / 2]; }
    }
    const r = rayOf(src, frame); return r ? [r.o[0] + r.d[0] * 0.3, r.o[1] + r.d[1] * 0.3, r.o[2] + r.d[2] * 0.3] : null;
  }
  function holdStep(frame, pose) {
    if (radial.on) { const p = pinchPoint(radial.src, frame); if (p) radialAim(p); return; }
    const h = S.hold; if (!h) return;
    const p = pinchPoint(h.src, frame); if (!p) return;
    if (len(sub(p, h.at)) > 0.02) { S.hold = null; return; }
    if (performance.now() - h.t > 450) {
      S.hold = null; grabs.delete(h.src);
      const hp = pose.transform.position; radialOpen(h.at, [hp.x, hp.y, hp.z], h.src);
    }
  }
  function startGrab(src, frame, inAir) { if (inLobby()) return; if (handAt(src, frame)) grabs.set(src, { air: !!inAir }); }
  // Where a hand is: the pinch (hands), else the grip.
  function handAt(src, frame) {
    const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) return null;
    const m = p.matrix, at = src.hand ? pinchPoint(src, frame) : [m[12], m[13], m[14]];
    return at ? { at, yaw: Math.atan2(-m[8], -m[10]) } : null;
  }

  const partGrabs = new Map();
  // What the hands do may fail without taking the picture with it.
  function safely(what, f) { try { f(); } catch (e) { if (S.failed !== what + e.message) { S.failed = what + e.message; console.error(what + ':', e); } for (const m of [grabs, selecting, partGrabs]) m.clear(); S.two = null; S.grabKey = ''; } }
  function updateGrabs(frame, dt) {
    // Parts in hand follow the hand (model space); a pinch held on a part and moved > 3 cm
    // turns into a grab (hands and gaze have no grip button).
    for (const [src, hit] of selecting) {
      if (!(hit.node || hit.place || hit.dock != null) || partGrabs.has(src)) continue;
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      // In the room, not in the world: flying past a part is not moving the hand.
      const at = turned(sub([p.position.x, p.position.y, p.position.z], rig.pos), -rig.yaw);
      if (!hit.at0) { hit.at0 = at; hit.t0 = performance.now(); }
      else if (hit.node && selecting.size + grabs.size < 2 && movable(hit.node) && (!dive.on || hit.t * place.scale < 1.2) && performance.now() - hit.t0 > 380 && len(sub(at, hit.at0)) <= 0.03) {
        // Held still for a moment: the part is in your hand.
        const g = grabPart(hit.node, src); g.reach = hit.t * place.scale; partGrabs.set(src, g); haptic(src, 0.9); toast('✋ ' + partTitle(hit.node), 1500);
      }
      else if (len(sub(at, hit.at0)) > 0.045 && performance.now() - hit.t0 > 160) {
        // Two hands hold the model. One moves you, unless it holds a part you chose before (or, among
        // the parts, any): the model fills the view, and moving must not tear pieces off it.
        if (selecting.size + grabs.size < 2 && hit.node && canPull(hit.node) && (inside.on || S.selected === hit.node.id || dataPoint(hit.node) || mbPiece(hit.node)) && (!dive.on || hit.t * place.scale < 1.2)) { const g = grabPart(hit.node, src); g.reach = hit.t * place.scale; partGrabs.set(src, g); }
        else { selecting.delete(src); startGrab(src, frame, true); }
      }
    }
    const inv = M.invert(modelMatrix());
    for (const [src, g] of partGrabs) {
      const p = poseOf(src.gripSpace || src.targetRaySpace, frame); if (!p) continue;
      // The part stays on the beam, as far away as you took it.
      const ray = g.reach > 0.12 && rayOf(src, frame);
      g.ray = ray || rayOf(src, frame);
      if (dataPoint(g.node)) { const o = dropTarget(g), id = o && o.c !== g.node.c ? o.id : null; if (id !== g.over) { g.over = id; if (id) { haptic(src, 0.4); toast('→ ' + swatchName(o), 1500); } } }
      if (mbPiece(g.node)) mbAsk(g);
      holdPart(g, M.point(inv, ray ? [0, 1, 2].map((k) => ray.o[k] + ray.d[k] * g.reach) : [p.position.x, p.position.y, p.position.z]));
    }
    if (partGrabs.size === 2) {
      // Two hands on parts: stretch = scale the (first) part's group.
      const [[sa], [sb]] = [...partGrabs];
      const pa = poseOf(sa.gripSpace || sa.targetRaySpace, frame), pb = poseOf(sb.gripSpace || sb.targetRaySpace, frame);
      if (pa && pb) { const span = len(sub([pa.position.x, pa.position.y, pa.position.z], [pb.position.x, pb.position.y, pb.position.z])); const g = [...partGrabs.values()][0]; for (const h of partGrabs.values()) h.two = true; if (!g.span0) g.span0 = span; for (const id of g.ids) S.scale[id] = Math.max(0.2, Math.min(8, (g.scale0 || 1) * span / g.span0)); offs.dirty = true; }
    }
    const now = [];
    for (const [src, g] of grabs) { const h = handAt(src, frame); if (h) now.push([src, g, h]); }
    // Every time a hand joins or lets go, start again from where the model is now (else it jumps).
    const key = now.map((x) => (x[0].handedness || '?') + x[0].targetRayMode).join('+'), p0 = () => ({ pos: [...place.pos], yaw: place.yaw, scale: place.scale });
    if (key !== S.grabKey) { S.grabKey = key; S.two = null; for (const [, g, h] of now) { g.at = h.at; g.yaw = h.yaw; g.place = p0(); g.gain = 0; g.rig0 = [...rig.pos]; } }
    const one = now.length === 1 && now[0][1].air && !dive.on ? now[0] : null; airStep(one, dt);
    if (!now.length || dive.on || one || ar.lockModel) return;
    const about = (from, at0, at1, da, k) => { const r = turned(sub(from.pos, at0), da); place.pos = [at1[0] + r[0] * k, at1[1] + r[1] * k, at1[2] + r[2] * k]; place.yaw = from.yaw + da; place.scale = from.scale * k; };
    if (now.length >= 2) {
      const a = now[0][2].at, b = now[1][2].at, span = Math.max(0.02, len(sub(a, b))), angle = Math.atan2(b[0] - a[0], b[2] - a[2]), mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
      if (!S.two) S.two = { span, angle, mid, place: p0() };
      const t = S.two, k = Math.min(40, Math.max(0.05, t.place.scale * span / t.span)) / t.place.scale;
      about(t.place, t.mid, mid, angle - t.angle, k);
    } else {
      // Out of reach, a small pull brings it a long way: up to four times the hand's movement.
      const [, g, h] = now[0], eye = S.lastHeadPose, away = eye ? Math.hypot(g.place.pos[0] - eye.p[0], g.place.pos[2] - eye.p[2]) - modelReach() : 0;
      if (!g.gain) g.gain = Math.min(4, Math.max(1, away / 0.5));
      // Only the hand's own movement is multiplied, not the steps you take while holding.
      const walked = sub(rig.pos, g.rig0);
      about(g.place, g.at, h.at.map((v, i) => g.at[i] + walked[i] + (v - g.at[i] - walked[i]) * g.gain), h.yaw - g.yaw, 1);
    }
    keepNear();
  }

  const stickState = new WeakMap();
  // Either stick: closer and away; left sideways goes round the model, right sideways turns you by
  // steps. Right stick forward while pointing at the floor aims a jump, letting go jumps; inside, forward and back = one layer up or down. B up, A down.
  // X = go in or out, Y = menu. With one controller only: its stick does both sticks' work, and
  // pressing the stick goes in or out. While a grip holds the model, that stick resizes it.
  // Sticks are axes 2 and 3; older controllers have a touchpad (axes 0 and 1), used while pressed.
  function stickOf(gp, raw) { const a = gp.axes, b = gp.buttons; if (a.length >= 4 && (b[3] || !b[2])) return [a[2] || 0, a[3] || 0]; const on = b[2] && (raw ? b[2].touched : b[2].pressed); return on ? [a[0] || 0, a[1] || 0] : [0, 0]; }
  const jump = { src: null, to: null };
  function sticks(frame, dt) {
    let walk = [0, 0];
    const kinds = new Set();
    // One controller alone does everything two do.
    const solo = [...frame.session.inputSources].filter((x) => !x.hand && x.gamepad && x.targetRayMode === 'tracked-pointer' && !down(x)).length === 1;
    for (const src of frame.session.inputSources) {
      kinds.add(src.hand ? 'hands' : src.targetRayMode === 'transient-pointer' ? 'gaze+pinch' : src.targetRayMode === 'gaze' ? 'gaze' : 'controllers');
      const gp = src.gamepad;
      if (!gp || src.hand || src.targetRayMode !== 'tracked-pointer') continue;
      let st = stickState.get(src);
      if (!st) { st = { menuWas: false, axWas: false, turned: false, tipped: false }; stickState.set(src, st); }
      const [x, y] = flying() || ar.lockMe ? [0, 0] : stickOf(gp), hand = S.lefty ? (src.handedness === 'left' ? 'right' : 'left') : src.handedness;   // left-handed: the two swap work
      const both = !!gp.buttons[5];   // A and B, or X and Y
      // Holding the model, the same hand's stick makes it larger and smaller.
      if (grabs.has(src) && !grabs.get(src).air && !dive.on && !ar.lockModel) { if (Math.abs(y) > 0.2) { const m = toModel(), k = Math.exp(-y * dt * 1.4), z = Math.max(0.05, Math.min(40, place.scale * k)) / place.scale, h0 = place.pos[1]; if (m) { place.pos = [m.c[0] + (place.pos[0] - m.c[0]) * z, h0, m.c[2] + (place.pos[2] - m.c[2]) * z]; place.scale *= z; S.grabKey = ''; } } continue; }
      // A part in this hand: the stick makes it larger and smaller.
      if (partGrabs.has(src)) { if (Math.abs(y) > 0.2) { for (const id of partGrabs.get(src).ids) S.scale[id] = Math.max(0.2, Math.min(8, (S.scale[id] || 1) * Math.exp(-y * dt * 1.6))); offs.dirty = true; } continue; }
      const m1 = solo && !inside.on && toModel(), round = m1 && S.lastHeadPose && dot(m1.dir, S.lastHeadPose.fw) > 0.35;
      if (hand === 'left' && !(solo && dive.on)) walk = [Math.abs(x) > 0.2 ? x : 0, Math.abs(y) > 0.2 ? y : 0];
      else {
        if (round && Math.abs(x) > 0.25 && Math.abs(x) > Math.abs(y)) walk = [x, walk[1]];   // alone, it also goes round the model
        else if (!st.turned && Math.abs(x) > 0.7 && Math.abs(x) > Math.abs(y)) { st.turned = true; blinkNow(); rigTurn(-Math.sign(x) * Math.PI / 6); }
        else if (Math.abs(x) < 0.4) st.turned = false;
        if (dive.on) { if (Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x) && !walk[1]) walk = [walk[0], y]; }   // swim where you look
        else if (inside.on) { if (Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x) && !walk[1]) walk = [walk[0], y]; }   // forwards, and back out
        else if (jump.src !== src && Math.abs(y) > 0.2 && Math.abs(y) > Math.abs(x)) {
          // Pointed at the floor, pushing forward aims a jump; pointed anywhere else, either stick
          // brings you closer and takes you away.
          const r = y < 0 && rayOf(src, frame), floor = r && r.d[1] < -0.25 && !pick(r.o, r.d); if (floor) { if (y < -0.7) jump.src = src; } else if (!walk[1]) walk = [walk[0], y];
        } else if (jump.src === src && Math.abs(y) < 0.3) { if (jump.to) { blinkNow(); haptic(src, 0.4); rigTo(jump.to[0], jump.to[2]); } jump.src = jump.to = null; }
        // B goes up, A goes down, for as long as they are held.
        if (solo && both) { const down = !!(gp.buttons[3] && gp.buttons[3].pressed); if (down && !st.stickWas) { if (inside.on) popOut(); else if (!inLobby() && !ar.lockMe) goDive(); } st.stickWas = down; }
        // With two controllers, pressing a stick puts the board of buttons away and brings it back.
        if (!solo && both && !S.menuOpen) { const down = !!(gp.buttons[3] && gp.buttons[3].pressed); if (down && !st.stickWas) dockShut(!dock.shut); st.stickWas = down; }
        // One controller alone: its B, tapped, is the menu button; held, it goes up.
        const b5 = both && gp.buttons[5].pressed; if (b5 && !st.b5At) st.b5At = performance.now(); if (!b5 && st.b5At) { if (solo && performance.now() - st.b5At < 280) toggleMenu(); st.b5At = 0; }
        const lift = ar.lockMe ? 0 : both ? (b5 && !(solo && performance.now() - st.b5At < 280) ? 1 : 0) - (gp.buttons[4].pressed && menuAim(src) < 0 ? 1 : 0) : 0;
        if (lift && dive.on) S.diveUp = lift; else if (lift && !inside.on) rise(lift * 1.1 * dt); else if (lift && sink(lift * 1.1 * dt)) { /* below the lowest floor */ } else if (lift && !st.lifted && layerCount() > 1) elevator(lift); st.lifted = !!lift;
      }
      const ax = !!(gp.buttons[4] && gp.buttons[4].pressed);
      if (ax && !st.axWas) {
        const over = menuAim(src);
        if (over >= 0) menuPress(over, src);
        else if (hand === 'left') { if (inside.on) popOut(); else if (!inLobby() && !ar.lockMe) goDive(); }
        else if (!both) recenterXR();
      }
      st.axWas = ax;
      // No B or Y (Index, Vive, Windows headsets keep it for themselves): pressing the stick or
      // the middle of the touchpad opens the menu.
      const has = !!gp.buttons[5], pad = !gp.buttons[3] && gp.buttons[2], alt = gp.buttons[3] || gp.buttons[2], mid = !pad || Math.hypot(gp.axes[0] || 0, gp.axes[1] || 0) < 0.4;
      const mb = has ? hand === 'left' && gp.buttons[5].pressed : !!(alt && alt.pressed && mid);
      if (mb && !st.menuWas) toggleMenu();
      st.menuWas = mb;
    }
    S.inputs = [...kinds].join(', ');
    S.caps.hands = S.caps.hands || kinds.has('hands');
    S.caps.controllers = S.caps.controllers || kinds.has('controllers');
    S.caps.transient_pointer = S.caps.transient_pointer || kinds.has('gaze+pinch');
    const h = S.lastHeadPose, moving = Math.min(1, Math.hypot(walk[0], walk[1]));
    // Comfort vignette: the view narrows while the stick moves you (eases in and out).
    comfort.k += ((comfort.on ? moving * 0.5 : 0) - comfort.k) * Math.min(1, dt * 8);
    if (h && dive.on) {
      const k = 5 * dt, side = [-h.fw[2], 0, h.fw[0]], up = S.diveUp || 0; S.diveUp = 0;
      if (moving || up) dive.v = dive.v.map((v, i) => v + ((h.look[i] * -walk[1] + side[i] * walk[0] + (i === 1 ? up : 0)) * Math.max(4, Math.min(6.5, 0.35 * place.scale)) - v) * Math.min(1, k));
      comfort.k = Math.max(comfort.k, comfort.on ? Math.min(0.45, len(dive.v) / 10) : 0);
    } else if (h && moving && !ar.lockMe) {
      if (inside.ride && inside.ride.walk) inside.ride = null;
      // Towards the model when it is in front of you, else where you look; sideways goes round it.
      // Pointed up (or looking well up), forwards is also upwards, straight up when you point there;
      // pointed steeply down, it is downwards.
      const tip = walk[1] ? steep(h, frame) : 0, along = walk[1] * Math.sqrt(1 - tip * tip); if (tip) { const d = -walk[1] * tip * 1.8 * dt; if (!inside.on) rise(d); else if (!sink(d)) { S.floors = (S.floors || 0) + d; if (Math.abs(S.floors) > 0.9 && layerCount() > 1) { elevator(Math.sign(S.floors)); S.floors = 0; } } }
      const m = toModel(), ahead = !inside.on && m && dot(m.dir, h.fw) > 0.35, v = (inside.on ? Math.max(1.8, Math.min(6, 0.3 * place.scale)) : 1.8) * dt;
      if (ahead) { closer(-along * v, m, Math.abs(tip) > 0.35); if (walk[0] && !dive.on) rigOrbit(walk[0] * dt * 1.1, toModel()); }
      else rigMove([(-h.fw[2] * walk[0] - h.fw[0] * along) * v, 0, (h.fw[0] * walk[0] - h.fw[2] * along) * v]);
    }
    if (h && !inside.on && !ar.lockMe) stayNear(h); if (h && inside.on && !dive.on) walkedOut(h);
    if (S.spin && !ar.lockModel && !grabs.size && !inside.on) place.yaw += 0.28 * dt;
  }
  // Far enough from its middle, you are outside again: no button is needed to leave.
  const leftIt = () => { popOut('lost'); toast(T('You are outside again'), 2500); };
  function walkedOut(h) { if (hall.on && !(inside.ride && inside.ride.walk) && Math.hypot(h.p[0] - place.pos[0], h.p[2] - place.pos[2]) > 1.3 * place.scale) leftIt(); }
  // Where the model's middle is, from you: distance and direction along the floor.
  function toModel() {
    if (inLobby()) return null; const h = S.lastHeadPose; if (!h) return null; const b = modelBox(), k = turned((b.c || [0, 0, 0]).map((v) => v * place.scale), place.yaw), c = [place.pos[0] + k[0], 0, place.pos[2] + k[2]];
    const d = [c[0] - h.p[0], 0, c[2] - h.p[2]], far = Math.max(1e-4, len(d)); return { c, far, dir: far < 0.02 ? [...h.fw] : d.map((v) => v / far), r: b.r * place.scale };
  }
  // Walk round it, still facing it.
  function rigOrbit(a, m) { const h = S.lastHeadPose; if (!h || !m || !a) return; const q = turned([h.p[0] - m.c[0], 0, h.p[2] - m.c[2]], a); rigMove([m.c[0] + q[0] - h.p[0], 0, m.c[2] + q[2] - h.p[2]]); rigTurn(a); }
  // Up to the top of what stands there, however tall it is.
  function rise(d) { const b = hall.on || S.nodes.size ? modelBox() : null, top = b && Number.isFinite(b.hi) ? place.pos[1] + b.hi * place.scale : 0, low = b && Number.isFinite(b.lo) ? place.pos[1] + b.lo * place.scale - 2.2 : 0, y = Math.max(Math.min(-2.2, Math.max(-30, low)), Math.min(Math.max(2.6, Math.min(30, top)), rig.pos[1] + d)); if (y !== rig.pos[1]) rigMove([0, y - rig.pos[1], 0]); }
  // Inside, under the lowest floor, lies what the model has learned: down there you go freely.
  function sink(d) {
    if (dive.on || !hall.on || inside.layer > 0) return false; const under = rig.pos[1] < -0.01; if (d > 0 && !under) return false;
    const most = 0.16 * place.scale + 0.9, y = Math.max(-most, Math.min(0, rig.pos[1] + d * 1.6)); rigMove([0, y - rig.pos[1], 0]); S.floors = 0; return true;
  }
  // How far up (1) or down (-1) the hand that pushes its stick points; a resting hand is neither.
  function steep(h, frame) {
    let up = h.look && h.look[1] > 0.45 ? h.look[1] : 0;
    for (const src of frame.session.inputSources) { const gp = src.gamepad; if (!gp || src.hand || Math.abs(stickOf(gp)[1]) < 0.2) continue; const r = rayOf(src, frame); if (!r) continue; const y = r.d[1]; if (y > 0.25 && y > up) up = y; else if (y < -0.7 && !up) up = y; }
    return Math.abs(up) > 0.93 ? Math.sign(up) : up;
  }
  // Closer (or away); close enough to touch it, you go in.
  function closer(d, m, rising) {
    if (!m || !d) return;
    if (d > 0 && hall.on && !dive.on && m.far - d < m.r * 0.8) {
      // At its wall: only if you keep on do you go in; on your way up beside it, you stay outside.
      if (rising) return;
      const now = performance.now(); if (now - (S.wallAt || 0) > 2500) { S.wall = 0; toast(T('Keep going to enter'), 2000); } S.wallAt = now; S.wall += d;
      if (S.wall > 0.7) { S.wallAt = 0; goDive(); air.v = [0, 0, 0]; } return;
    }
    const least = 0; d = Math.min(d, Math.max(0, m.far - least)); rigMove(m.dir.map((v) => v * d));
  }
  // One hand in the air (a pinch, or the trigger): you move and the model stays where it is. Sideways
  // goes round it, towards you comes closer, up and down lowers and raises you. Let go and it glides out.
  const air = { v: [0, 0, 0], held: null };
  function airStep(one, dt) {
    const [src, g, h] = one || []; if (!one) air.held = null;
    const m = toModel(); if (!m || dive.on || (ar.lockModel && S.mode === 'immersive-ar')) {   // locked in your room: you walk round it yourself
      air.v = [0, 0, 0]; return; }
    let want = null;
    if (one) {
      const r = turned(sub(h.at, rig.pos), -rig.yaw), was = air.held === src ? g.room : null; g.room = r; air.held = src;
      if (was) { const d = turned(sub(r, was), rig.yaw); want = [-(d[0] * m.dir[0] + d[2] * m.dir[2]) * Math.min(4, Math.max(1.2, m.far / 0.5)), (d[0] * -m.dir[2] + d[2] * m.dir[0]) / Math.max(0.3, 0.45 * m.far) * -1.3, -d[1] * 1.8].map((v) => v / Math.max(0.004, dt)); }
    }
    const k = Math.min(1, dt * 18); air.v = air.v.map((v, i) => (want ? v + (want[i] - v) * k : v * Math.exp(-dt * 4)));
    if (Math.abs(air.v[1]) > 0.004) rigOrbit(air.v[1] * dt, m); if (Math.abs(air.v[2]) > 0.004) rise(air.v[2] * dt); if (Math.abs(air.v[0]) > 0.004) closer(air.v[0] * dt, m);
  }
  // However you move, the model stays in sight: at most five metres from its edge.
  function stayNear(h) {
    // Not while the model is in your hands: your own hand would then carry it further at every
    // step (it ran away without end); the model is kept within reach instead (keepNear).
    if (!S.session || ar.lockModel || grabs.size) return;
    if (inLobby()) { const f = Math.hypot(h.p[0], h.p[2]); if (f > 2.2) rigMove([h.p[0] * (2.2 / f - 1), 0, h.p[2] * (2.2 / f - 1)]); return; }
    const d = [place.pos[0] - h.p[0], 0, place.pos[2] - h.p[2]], far = len(d), max = modelReach() + 5;
    if (far > max) rigMove(d.map((v) => v * (1 - max / far)));

  }
  function keepNear() { const h = S.lastHeadPose; if (!h) return; const d = [place.pos[0] - h.p[0], 0, place.pos[2] - h.p[2]], far = len(d), max = modelReach() + 5; if (far > max) { place.pos[0] = h.p[0] + d[0] * max / far; place.pos[2] = h.p[2] + d[2] * max / far; } place.pos[1] = Math.max(-30, Math.min(30, place.pos[1])); }
  function modelReach() { const now = performance.now(); if (!modelReach.at || now - modelReach.at > 500) { const b = modelBox(), c = b.c || [0, 0, 0]; modelReach.at = now; modelReach.r = b.r + Math.hypot(c[0], c[2]); } return modelReach.r * place.scale; }
  // The arc of a jump: thrown from the hand, it lands on the floor.
  function jumpArc(frame, out) {
    jump.to = null; if (!jump.src) return;
    const ray = rayOf(jump.src, frame); if (!ray) return;
    let p = ray.o, v = ray.d.map((x) => x * 5); const pts = [p]; if (!(p[1] > 0.05)) return;
    for (let i = 0; i < 60; i++) { const q = [p[0] + v[0] * 0.03, p[1] + v[1] * 0.03, p[2] + v[2] * 0.03]; v = [v[0], v[1] - 9.8 * 0.03, v[2]]; if (q[1] <= 0) { const f = p[1] / Math.max(1e-6, p[1] - q[1]); p = [p[0] + (q[0] - p[0]) * f, 0, p[2] + (q[2] - p[2]) * f]; pts.push(p); jump.to = p; break; } pts.push(p = q); }
    const col = jump.to ? [0.35, 0.85, 1, 0.9] : [1, 0.4, 0.35, 0.7];
    for (let i = 0; i + 1 < pts.length; i++) out.push(...pts[i], ...col, ...pts[i + 1], ...col);
    if (jump.to) for (const r of [0.1, 0.28]) for (let i = 0; i < 40; i++) { const a = i / 40 * TAU, b = (i + 1) / 40 * TAU; out.push(p[0] + r * Math.cos(a), 0.02, p[2] + r * Math.sin(a), ...col, p[0] + r * Math.cos(b), 0.02, p[2] + r * Math.sin(b), ...col); }
  }

