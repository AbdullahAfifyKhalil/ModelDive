  // ------------------------------------------------------------------------------------------
  // 2-D view (any browser): orbit, zoom, fly with WASD, click to choose.

  function fit() {
    if (!hall.on && roomKind() && roomKind() !== 'room') { room.kind = roomKind(); roomFit(); return; }
    if (hall.on) { orbit.target = [0, hall.top * 0.3, 0]; orbit.dist = Math.max(hall.top * 1.7, hall.R * 4.8) * Math.max(1, 1.25 * canvas.clientHeight / Math.max(1, canvas.clientWidth)); return; }
    let r = 0;
    for (const n of S.nodes.values()) r = Math.max(r, len(n.p) + (n.b ? len(n.b) : n.s));
    orbit.dist = Math.max(0.6, r * 2.4);
    // A point cloud floats at head height: aim at its centre and frame its own extent.
    if (S.style === 'points') {
      const pts = [...S.nodes.values()].filter((n) => n.k === 'point');
      if (pts.length) {
        const c = [0, 1, 2].map((i) => pts.reduce((s, n) => s + n.p[i], 0) / pts.length);
        let e = 0.1; for (const n of pts) e = Math.max(e, len(sub(n.p, c)));
        orbit.target = c; orbit.dist = Math.max(0.6, e * 2.6); if (rich.kind === 'data') { orbit.target = [0, c[1] + 0.25, c[2]]; orbit.dist = Math.max(e * 2.2, 3.4); }
      }
    }
  }

  function camera2d() {
    const ce = Math.cos(orbit.pitch), eye = [orbit.target[0] + orbit.dist * ce * Math.sin(orbit.yaw), orbit.target[1] + orbit.dist * Math.sin(orbit.pitch), orbit.target[2] + orbit.dist * ce * Math.cos(orbit.yaw)];
    const f = sub(orbit.target, eye), fl = len(f);
    const fw = [f[0] / fl, f[1] / fl, f[2] / fl];
    let rt = [-fw[2], 0, fw[0]];
    const rl = len(rt) || 1; rt = [rt[0] / rl, 0, rt[2] / rl];
    const up = [rt[1] * fw[2] - rt[2] * fw[1], rt[2] * fw[0] - rt[0] * fw[2], rt[0] * fw[1] - rt[1] * fw[0]];
    const view = [rt[0], up[0], -fw[0], 0, rt[1], up[1], -fw[1], 0, rt[2], up[2], -fw[2], 0, -dot(rt, eye), -dot(up, eye), dot(fw, eye), 1];
    return { eye, view, fw, rt, up };
  }

  let drag = null;
  const pointers = new Map();
  canvas.addEventListener('pointerdown', (e) => {
    canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
    drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: 0, box: e.shiftKey && e.altKey };
    cam.vy = 0; cam.vp = 0;
    if (e.ctrlKey || e.metaKey) { const h = pick2d(e.clientX, e.clientY); if (h && h.node) { const t0 = performance.now(); drag.part = grabPart(h.node, null); drag.part.depth = len(sub(h.node.p, camera2d().eye)); S.grabLatency = performance.now() - t0; } }
  });
  // Radial menu in 2-D: right-click, or a long press (touch) that does not move.
  canvas.addEventListener('contextmenu', (e) => { e.preventDefault(); radial2d(e.clientX, e.clientY); });
  canvas.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'touch') return; const t = setTimeout(() => { if (drag && drag.moved < 8) { drag = null; radial2d(e.clientX, e.clientY); } }, 550); canvas.addEventListener('pointerup', () => clearTimeout(t), { once: true }); });
  canvas.addEventListener('pointermove', (e) => {
    if (S.session) return;
    const prev = pointers.get(e.pointerId);
    if (prev && pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      const before = Math.hypot(a[0] - b[0], a[1] - b[1]);
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      const [c, d] = [...pointers.values()];
      const after = Math.hypot(c[0] - d[0], c[1] - d[1]);
      if (before > 0 && after > 0) orbit.dist = Math.min(50, Math.max(0.05, orbit.dist * before / after));
      return;
    }
    if (prev) pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (drag && prev) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.moved += Math.abs(dx) + Math.abs(dy);
      if (drag.box) { boxRect(drag.x0, drag.y0, e.clientX, e.clientY); drag.x = e.clientX; drag.y = e.clientY; return; }
      if (drag.part) {
        // Move the part in the view plane at its depth.
        const c = camera2d(), r = canvas.getBoundingClientRect(), k = drag.part.depth * Math.tan(0.5) * 2 / r.height;
        const dxp = (e.clientX - drag.x0) * k, dyp = -(e.clientY - drag.y0) * k;
        holdPart(drag.part, [c.rt[0] * dxp + c.up[0] * dyp, c.rt[1] * dxp + c.up[1] * dyp, c.rt[2] * dxp + c.up[2] * dyp]);
        return;
      }
      orbit.yaw -= dx * 0.008; orbit.pitch = Math.min(1.45, Math.max(-1.45, orbit.pitch + dy * 0.008));
      cam.vy = -dx * 0.008; cam.vp = dy * 0.008; // inertia
      drag.x = e.clientX; drag.y = e.clientY;
    } else {
      const h = pick2d(e.clientX, e.clientY) || pickPoint2d(e.clientX, e.clientY);
      if (h && h.point) { showPoint(h.point); return; }
      if (!h) { const c = cloudPick2d(e.clientX, e.clientY); if (c && (!S.cloudSel || S.cloudSel.id !== c.id)) { S.cloudSel = c; describe(c); labels.key = ''; S.labelsDirty = true; } }
      const id = h && h.node ? h.node.id : null;
      if (id !== S.hover) { S.hover = id; labels.key = ''; if (h && h.node) describe(h.node); S.labelsDirty = true; }
    }
  });
  canvas.addEventListener('pointerup', (e) => {
    pointers.delete(e.pointerId);
    if (drag && drag.part) { releasePart(drag.part); drag = null; return; }
    if (drag && drag.box) { boxSelect(drag.x0, drag.y0, e.clientX, e.clientY); boxRect(); }
    else if (drag && drag.moved < 6 && !pick2d(e.clientX, e.clientY) && pickPoint2d(e.clientX, e.clientY)) { const h = pickPoint2d(e.clientX, e.clientY); const m = S.nodes.get(h.point[3]); showPoint(h.point); if (m && m.t) send({ t: 'select', id: 'pt' + Date.now(), layer: m.t.layer, unit: h.point[4] }); }
    else if (drag && drag.moved < 6 && !pick2d(e.clientX, e.clientY) && cloudPick2d(e.clientX, e.clientY)) { const c = cloudPick2d(e.clientX, e.clientY); S.cloudSel = c; describe(c); flyTo(c.p, Math.min(orbit.dist, 0.5)); labels.key = ''; S.labelsDirty = true; S.feedbackFrom = e.timeStamp; }
    else if (drag && drag.moved < 6) { const t0 = performance.now(); choose(pick2d(e.clientX, e.clientY), false, e.shiftKey); S.latency = performance.now() - t0; S.feedbackFrom = e.timeStamp; }
    drag = null;
  });
  // Smooth zoom: the wheel moves a target distance; the camera eases to it (whole model → one neuron).
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); if (drag && drag.part) { for (const id of drag.part.ids) S.scale[id] = Math.max(0.2, Math.min(8, (S.scale[id] || 1) * Math.exp(-e.deltaY * 0.002))); offs.dirty = true; return; } cam.dist = Math.min(50, Math.max(0.01, (cam.dist || orbit.dist) * Math.exp(e.deltaY * 0.0015))); }, { passive: false });
  const cam = { vy: 0, vp: 0, dist: 0, fly: null };
  function flyTo(p, dist) { cam.fly = { from: [...orbit.target], to: [...p], t: 0 }; cam.dist = dist; }
  function easeCamera(dt) {
    if (!drag) { orbit.yaw += cam.vy; orbit.pitch = Math.min(1.45, Math.max(-1.45, orbit.pitch + cam.vp)); cam.vy *= 0.9; cam.vp *= 0.9; }
    if (cam.dist) { orbit.dist += (cam.dist - orbit.dist) * Math.min(1, dt * 10); if (Math.abs(cam.dist - orbit.dist) < 1e-4) cam.dist = 0; }
    if (cam.fly) { cam.fly.t = Math.min(1, cam.fly.t + dt * 2.5); const k = cam.fly.t * cam.fly.t * (3 - 2 * cam.fly.t); for (let i = 0; i < 3; i++) orbit.target[i] = cam.fly.from[i] + (cam.fly.to[i] - cam.fly.from[i]) * k; if (cam.fly.t >= 1) cam.fly = null; }
  }
