  // ------------------------------------------------------------------------------------------
  // Room recognition without persistent anchors (round six). A room keeps two reference points on
  // a floor or table (touched with the reticle / a controller / a fingertip, or the two top finder
  // squares of the room's printed or displayed marker seen through the camera where WebXR raw
  // camera access exists) and the placement relative to them. Next time, the same two points
  // give the rigid move (turn about y + shift) that puts every model back where it stood.
  ar.align = { mode: null, pts: [], saved: null };
  ar.camera = false;
  const ang = (a, b) => Math.atan2(b[2] - a[2], b[0] - a[0]);
  // The move that takes saved points (a1, a2) onto new ones (b1, b2), applied to a placement.
  function alignMove(a1, a2, b1, b2, pos, yaw) {
    const phi = ang(a1, a2) - ang(b1, b2), c = Math.cos(phi), n = Math.sin(phi);
    const dx = pos[0] - a1[0], dz = pos[2] - a1[2];
    return { pos: [b1[0] + c * dx + n * dz, pos[1] + (b1[1] - a1[1]), b1[2] - n * dx + c * dz], yaw: yaw + phi };
  }
  function startAlign(mode) {
    if (S.mode !== 'immersive-ar') { toast(T('Align in passthrough AR')); return; }
    if (mode === 'marker' && !ar.camera) { toast(T('No camera access here: touch two points instead')); mode = 'touch'; }
    ar.align.mode = mode; ar.align.pts = []; ar.placing = false;
    toast(mode === 'marker' ? T('Look at the room marker') : (ar.align.saved ? T('Touch the same two points as when the room was saved') : T('Touch two points on the floor or a table')));
    S.menuDirty = true;
  }
  function alignPoint(p) {
    ar.align.pts.push(p.slice(0, 3));
    if (ar.align.pts.length < 2) { toast(T('One more point')); return; }
    const [b1, b2] = ar.align.pts; ar.align.mode = null;
    const sv = ar.align.saved;
    if (sv && sv.a && sv.b && Math.hypot(b2[0] - b1[0], b2[2] - b1[2]) > 0.02) {
      const m = alignMove(sv.a, sv.b, b1, b2, sv.pos || place.pos, sv.yaw != null ? sv.yaw : place.yaw);
      place.pos = m.pos; place.yaw = m.yaw; ar.lockModel = true; savePlacement();
      toast(T('Room re-aligned'));
    } else {
      ar.align.saved = { a: b1, b: b2, pos: place.pos.slice(), yaw: place.yaw };
      toast(T('Reference points saved with the room')); saveRoom();
    }
    S.menuDirty = true; panelsUi();
  }
  // Keep the saved placement relative to the points current when the model moves.
  function alignTrack() { const sv = ar.align.saved; if (sv && ar.lockModel) { sv.pos = place.pos.slice(); sv.yaw = place.yaw; } }
  // The touch point: the reticle on a surface when there is hit-test, else the controller tip /
  // index fingertip.
  function touchPoint(src, frame) {
    if (ar.reticle) return ar.reticle;
    if (src && src.hand && frame.getJointPose) { const j = src.hand.get('index-finger-tip'); const p = j && frame.getJointPose(j, S.refSpace); if (p) return [p.transform.position.x, p.transform.position.y, p.transform.position.z]; }
    const p = poseOf(src && (src.gripSpace || src.targetRaySpace), frame); return p ? [p.position.x, p.position.y, p.position.z] : null;
  }

  // QR finder squares in a grey image (w × h, 0..255): rows scanned for the 1:1:3:1:1 run, each
  // candidate checked down its column, nearby ones merged. Returns centres in pixels, strongest
  // first. Enough to place a marker; the code itself is not decoded (the room is chosen by name).
  function findFinders(g, w, h) {
    let sum = 0; for (let i = 0; i < g.length; i++) sum += g[i];
    const thr = sum / g.length * 0.85;
    const dark = (x, y) => g[y * w + x] < thr;
    const ratio = (r) => { const t = r[0] + r[1] + r[2] + r[3] + r[4]; if (t < 7) return false; const m = t / 7, v = m * 0.7; return Math.abs(r[0] - m) < v && Math.abs(r[1] - m) < v && Math.abs(r[2] - 3 * m) < 3 * v && Math.abs(r[3] - m) < v && Math.abs(r[4] - m) < v; };
    const col = (cx, cy, span) => {
      const r = [0, 0, 0, 0, 0]; let y = cy;
      while (y >= 0 && dark(cx, y)) { r[2]++; y--; } while (y >= 0 && !dark(cx, y)) { r[1]++; y--; } while (y >= 0 && dark(cx, y)) { r[0]++; y--; }
      const top = y; y = cy + 1;
      while (y < h && dark(cx, y)) { r[2]++; y++; } while (y < h && !dark(cx, y)) { r[3]++; y++; } while (y < h && dark(cx, y)) { r[4]++; y++; }
      return ratio(r) && Math.abs(r.reduce((a, b) => a + b) - span) < span * 0.6 ? (top + y) / 2 : null;
    };
    const found = [];
    for (let y = 0; y < h; y += 2) {
      const r = [0, 0, 0, 0, 0]; let k = 0;
      for (let x = 0; x < w; x++) {
        const d = dark(x, y);
        if (d === (k % 2 === 0)) r[k]++;
        else if (k === 4) {
          if (ratio(r)) { const span = r.reduce((a, b) => a + b), cx = Math.round(x - r[4] - r[3] - r[2] / 2); const cy = col(cx, y, span); if (cy != null) found.push([cx, cy, span]); }
          r[0] = r[2]; r[1] = r[3]; r[2] = r[4]; r[3] = 1; r[4] = 0; k = 3;
        } else { k++; r[k]++; }
      }
    }
    const groups = [];
    for (const f of found) { const g2 = groups.find((q) => Math.hypot(q.x / q.n - f[0], q.y / q.n - f[1]) < f[2] * 0.5); if (g2) { g2.x += f[0]; g2.y += f[1]; g2.s += f[2]; g2.n++; } else groups.push({ x: f[0], y: f[1], s: f[2], n: 1 }); }
    return groups.filter((q) => q.n >= 2).sort((a, b) => b.n - a.n).slice(0, 3).map((q) => [q.x / q.n, q.y / q.n, q.s / q.n]);
  }
  // Three finder centres → the marker's top-left (the corner with the right angle) and top-right
  // (the next one clockwise in the image).
  function markerCorners(f) {
    if (f.length < 3) return null;
    let best = 0, bd = -1;
    for (let i = 0; i < 3; i++) { const a = f[i], b = f[(i + 1) % 3], c = f[(i + 2) % 3]; const d = Math.abs((b[0] - a[0]) * (c[0] - a[0]) + (b[1] - a[1]) * (c[1] - a[1])) / (Math.hypot(b[0] - a[0], b[1] - a[1]) * Math.hypot(c[0] - a[0], c[1] - a[1]) + 1e-6); if (bd < 0 || d < bd) { bd = d; best = i; } }
    const a = f[best], b = f[(best + 1) % 3], c = f[(best + 2) % 3];
    const turn = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    return turn > 0 ? [a, b] : [a, c];
  }
  // A camera pixel (u, v in 0..1, v down) → a ray in the reference space → the surface at y.
  function pixelOnSurface(view, u, v, y) {
    const inv = M.invert(view.projectionMatrix);
    const pv = M.point(inv, [u * 2 - 1, 1 - v * 2, 1]);
    const w = view.transform.matrix, o = [w[12], w[13], w[14]];
    const d = [w[0] * pv[0] + w[4] * pv[1] + w[8] * pv[2], w[1] * pv[0] + w[5] * pv[1] + w[9] * pv[2], w[2] * pv[0] + w[6] * pv[1] + w[10] * pv[2]];
    if (Math.abs(d[1]) < 1e-4) return null;
    const t = (y - o[1]) / d[1]; return t > 0 ? [o[0] + d[0] * t, y, o[2] + d[2] * t] : null;
  }
  const camImg = { fb: null, tex: null, w: 256, h: 192, buf: null, grey: null, n: 0 };
  function scanMarker(frame, pose) {
    if (ar.align.mode !== 'marker' || (camImg.n++ % 8)) return;
    const view = pose.views.find((v) => v.camera); if (!view) return;
    try {
      ar.binding = ar.binding || new XRWebGLBinding(frame.session, gl);
      const src = ar.binding.getCameraImage(view.camera); if (!src) return;
      if (!camImg.fb) { const t = target(camImg.w, camImg.h, false); camImg.fb = t.f; camImg.tex = t.t; camImg.buf = new Uint8Array(camImg.w * camImg.h * 4); camImg.grey = new Uint8Array(camImg.w * camImg.h); }
      gl.bindFramebuffer(gl.FRAMEBUFFER, camImg.fb); gl.viewport(0, 0, camImg.w, camImg.h); gl.disable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      fullQuad(copyProg, src);
      gl.readPixels(0, 0, camImg.w, camImg.h, gl.RGBA, gl.UNSIGNED_BYTE, camImg.buf);
      gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND);
      // Rows come bottom-up from readPixels: flip to image order.
      for (let y = 0; y < camImg.h; y++) for (let x = 0; x < camImg.w; x++) { const i = ((camImg.h - 1 - y) * camImg.w + x) * 4; camImg.grey[y * camImg.w + x] = (camImg.buf[i] * 3 + camImg.buf[i + 1] * 6 + camImg.buf[i + 2]) / 10; }
      const c = markerCorners(findFinders(camImg.grey, camImg.w, camImg.h)); if (!c) return;
      const y = ar.reticle ? ar.reticle[1] : ar.floorY;
      const a = pixelOnSurface(view, c[0][0] / camImg.w, c[0][1] / camImg.h, y), b = pixelOnSurface(view, c[1][0] / camImg.w, c[1][1] / camImg.h, y);
      if (a && b) { ar.align.pts = []; alignPoint(a); alignPoint(b); }
    } catch (_) { ar.camera = false; ar.align.mode = 'touch'; toast(T('No camera access here: touch two points instead')); }
  }

