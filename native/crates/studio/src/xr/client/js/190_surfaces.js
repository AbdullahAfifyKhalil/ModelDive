  // 2-D: the same ring as page buttons around the pointer.
  function radial2d(x, y) {
    let box = $('radial'); if (box) box.remove();
    box = document.createElement('div'); box.id = 'radial'; box.className = 'radial'; box.setAttribute('role', 'menu');
    // Kept whole on screen (the ring is ~230 px across).
    x = Math.max(120, Math.min(innerWidth - 120, x)); y = Math.max(120, Math.min(innerHeight - 120, y));
    box.style.left = x + 'px'; box.style.top = y + 'px';
    RADIAL.forEach(([l, f], i) => { const b = document.createElement('button'); b.textContent = T(l); b.setAttribute('role', 'menuitem'); const a = i * Math.PI / 4; b.style.transform = `translate(calc(${Math.cos(a) * 100}px - 50%), calc(${-Math.sin(a) * 100}px - 50%))`; b.onclick = (e) => { e.stopPropagation(); box.remove(); f(); }; box.appendChild(b); });
    const close = () => { box.remove(); document.removeEventListener('pointerdown', away, true); };
    const away = (e) => { if (!box.contains(e.target)) close(); };
    setTimeout(() => document.addEventListener('pointerdown', away, true), 0);
    document.body.appendChild(box); box.firstChild.focus();
    box.addEventListener('keydown', (e) => { if (e.key === 'Escape') close(); });
  }

  // <surface-finder>  (scripts/test_xr.mjs runs this block on a mock WebXR session)
  // Where each pointer meets a real surface: one hit-test source per tracked controller or hand,
  // along its own target ray, so the reticle follows the hand and not the head. The viewer's ray
  // is used only while no pointer is tracked (gaze, phone AR) or none of them can hit-test.
  function surfaceFinder(session) {
    const own = new Map();   // input source → entry
    let viewer = null, closed = false, found = new Map();
    const cancel = (h) => { try { h.cancel(); } catch (_) { /* already gone with the session */ } };
    const drop = (e) => { if (!e) return; e.gone = true; if (e.hits) cancel(e.hits); e.hits = null; };
    // A source that arrives after its pointer (or the session) left is cancelled at once.
    const ask = (space) => {
      const e = { hits: null, failed: false, gone: false };
      Promise.resolve().then(space).then((sp) => session.requestHitTestSource({ space: sp })).then((h) => { if (e.gone) cancel(h); else e.hits = h; }).catch(() => { e.failed = true; });
      return e;
    };
    return {
      // Follow the pointers there are now.
      update(sources) {
        if (closed) return;
        const now = new Set();
        for (const src of sources) if (src.targetRayMode === 'tracked-pointer' && src.targetRaySpace) now.add(src);
        for (const [src, e] of own) if (!now.has(src)) { drop(e); own.delete(src); }
        for (const src of now) if (!own.has(src)) own.set(src, ask(() => src.targetRaySpace));
        const head = [...own.values()].every((e) => e.failed);
        if (head && !viewer) viewer = ask(() => session.requestReferenceSpace('viewer'));
        if (!head && viewer) { drop(viewer); viewer = null; }
      },
      // This frame's surfaces; what was hit in an earlier frame is forgotten.
      read(frame, refSpace) {
        found = new Map();
        for (const [src, e] of [...own, [null, viewer]]) {
          const hit = e && e.hits && frame.getHitTestResults(e.hits)[0], pose = hit && hit.getPose(refSpace);
          if (pose) { const p = pose.transform.position; found.set(src, { pos: [p.x, p.y, p.z], hit }); }
        }
      },
      // The preferred pointer's surface; another pointer's only when none is preferred.
      at(src) { return found.get(src) || (src && own.has(src) ? null : found.values().next().value) || null; },
      close() { closed = true; for (const e of own.values()) drop(e); own.clear(); drop(viewer); viewer = null; found = new Map(); },
      get size() { return own.size + (viewer ? 1 : 0); },
    };
  }
  // </surface-finder>
  function endSurfaces() { if (ar.surfaces) ar.surfaces.close(); ar.surfaces = null; }
  function startPlacing() {
    if (ar.lockModel) { ar.lockModel = false; }
    ar.placing = true;
    S.menuStatus = { text: T('Point at a floor or table and press select'), at: performance.now() };
    S.menuDirty = true;
    toast(T('Point at a floor or table and press select'));
  }
  async function arFrame(frame) {
    const session = frame.session;
    if (ar.placing && session.requestHitTestSource) {
      ar.surfaces = ar.surfaces || surfaceFinder(session);
      ar.surfaces.update(session.inputSources);
      ar.surfaces.read(frame, S.refSpace);
    } else if (ar.surfaces) endSurfaces();
    if (ar.anchor && frame.trackedAnchors && frame.trackedAnchors.has(ar.anchor)) {
      const p = frame.getPose(ar.anchor.anchorSpace, S.refSpace);
      if (p && ar.lockModel && !inside.on) { const m = p.transform.matrix; place.pos = [m[12], m[13], m[14]]; place.yaw = Math.atan2(m[8], m[10]); }
    }
    if (ar.probe) {
      const est = frame.getLightEstimate && frame.getLightEstimate(ar.probe);
      if (est) { const d = est.primaryLightDirection, i = est.primaryLightIntensity; S.light = { dir: [d.x, d.y, d.z], col: [Math.min(2, i.x), Math.min(2, i.y), Math.min(2, i.z)] }; }
    }
  }
  // Where the pointer in use (the last one that pressed select) meets a surface this frame, else
  // where its ray meets the floor plane (VR, and AR where nothing was hit). Nothing: no reticle.
  function placementSpot(src, frame) {
    const s = ar.surfaces && ar.surfaces.at(src);
    if (s) return s;
    const floorY = S.mode === 'immersive-ar' ? ar.floorY : 0;
    const all = [...frame.session.inputSources], list = src && all.includes(src) ? [src] : all;
    for (const one of list) {
      const ray = rayOf(one, frame);
      if (!ray || ray.d[1] >= -0.04) continue;
      const t = (floorY - ray.o[1]) / ray.d[1];
      if (t > 0.5 && t < 12.0) return { pos: [ray.o[0] + ray.d[0] * t, floorY, ray.o[2] + ray.d[2] * t], hit: null };
    }
    return null;
  }
  function updatePlacementReticle(frame) {
    ar.reticle = null;
    if (!ar.placing) return;
    if (ar.pointer && ![...frame.session.inputSources].includes(ar.pointer)) ar.pointer = null;
    const s = placementSpot(ar.pointer, frame);
    ar.lastHit = s && s.hit;
    if (s) ar.reticle = s.pos;
  }
  // Select while placing: with the pointer that pressed. No surface under it keeps placing on
  // and says so, instead of using an old spot.
  function placeAtReticle(src, frame) {
    ar.pointer = src;
    const s = placementSpot(src, frame);
    if (!s) { haptic(src, 0.15); S.menuDirty = true; toast(T('No surface there: point at a floor or a table')); return; }
    const lift = S.mode === 'immersive-ar' ? 0.04 : (hall.on ? 0.45 : 0.55);
    place.pos = [s.pos[0], s.pos[1] + lift, s.pos[2]];
    ar.floorY = s.pos[1]; ar.lastHit = s.hit;
    ar.placing = false; ar.reticle = null;
    endSurfaces();
    savePlacement();
    S.menuStatus = { text: T('Placed') + ': ' + (S.state.view ? roomLabel(S.state.view) : S.title || ''), at: performance.now() };
    S.menuDirty = true;
    toast(T('Placed'));
  }
  // Reticle ring and floor shadow (world-space lines and a dark disc of lines).
  function arExtras() {
    const out = [];
    const ring = (c, r, col) => { for (let i = 0; i < 48; i++) { const a = i / 48 * 6.2832, b = (i + 1) / 48 * 6.2832; out.push(c[0] + r * Math.cos(a), c[1], c[2] + r * Math.sin(a), ...col, c[0] + r * Math.cos(b), c[1], c[2] + r * Math.sin(b), ...col); } };
    if (ar.reticle) {
      const rc = [ar.reticle[0], ar.reticle[1] + 0.015, ar.reticle[2]];
      ring(rc, 0.24, [0.22, 0.85, 1.0, 0.95]);
      ring(rc, 0.14, [1.0, 0.78, 0.28, 0.95]);
      ring(rc, 0.05, [1.0, 1.0, 1.0, 0.9]);
    }
    // Contact shadow: concentric dark rings on the surface under the model.
    if (S.mode === 'immersive-ar' && !inside.on) { const r = radius() * place.scale * 0.6; for (let k = 1; k <= 10; k++) ring([place.pos[0], ar.floorY + 0.002, place.pos[2]], r * k / 10, [0, 0, 0, 0.35 * (1 - k / 11)]); }
    return out;
  }

