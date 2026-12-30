  // ------------------------------------------------------------------------------------------
  // WebXR: immersive VR / passthrough AR. Inputs: controllers (trigger = select, grip = grab,
  // sticks = walk/fly/turn), hands (pinch = select; pinch on empty space = grab; two hands =
  // scale and turn), gaze + pinch (Vision Pro transient-pointer: the same, large targets).

  const grabs = new Map(); // inputSource → {start pose, place at start}
  const selecting = new Map(); // inputSource → hit at selectstart
  const lits = new Map();      // inputSource → the part its beam lights up, and when

  // The session the browser holds, from the moment it is given: a start that failed half way, or a
  // second press, must not leave one open that nothing can close (every later start is refused).
  let held = null, entering = 0;
  async function leaveXR() { const old = held; held = null; if (old) await Promise.race([old.end().catch(() => {}), new Promise((r) => setTimeout(r, 1500))]); }
  async function askXR(mode, opts) {
    await leaveXR();
    // One that is still closing: a moment later it is gone.
    for (let i = 0; ; i++) try { return await navigator.xr.requestSession(mode, opts); } catch (e) { if (i > 3 || e.name !== 'InvalidStateError') throw e; await new Promise((r) => setTimeout(r, 400)); }
  }
  async function enterXR(mode) {
    // A start the headset never answers (its question is waiting somewhere) is said, and does not
    // swallow every later press.
    if (!navigator.xr || entering && performance.now() - entering < 5000) return;
    const mine = entering = performance.now(); let own = null;
    toast(T('Opening {}').replace('{}', mode === 'immersive-ar' ? 'AR' : 'VR'), 5000);
    const slow = setTimeout(() => { if (entering === mine) toast(T('The headset has not answered yet. Look for a question from the browser or the headset, answer it, then press again.'), 15000); }, 5000);
    try {
      const opts = { optionalFeatures: ['local-floor', 'bounded-floor', 'hand-tracking', 'anchors'] };
      if (mode === 'immersive-ar') {
        // Keep Quest 3S passthrough AR rock-solid: avoid gpu-optimized TEXTURE_2D_ARRAY depth-sensing
        // occlusion bugs that blank out the scene on Quest Browser.
        opts.optionalFeatures.push('hit-test', 'plane-detection', 'light-estimation');
        ar.dim = 0;
      }
      const session = await askXR(mode, opts); clearTimeout(slow); if (held) { session.end().catch(() => {}); return; } own = held = session; session.addEventListener('end', () => { if (held === session) held = null; });
      ar.features = session.enabledFeatures ? [...session.enabledFeatures] : [];
      ar.camera = ar.features.includes('camera-access'); ar.depth = ar.features.includes('depth-sensing'); ar.binding = null;
      S.caps.features = ar.features;
      if (mode === 'immersive-ar' && session.requestLightProbe) session.requestLightProbe().then((p) => { ar.probe = p; }).catch(() => {});
      await gl.makeXRCompatible();
      post.active = false; S.deferLabels = false; S.labelArgs = null;
      // Keep alpha: true on XRWebGLLayer (matches the WebGL2 context): passing alpha: false on
      // Meta Quest Browser produces an incomplete framebuffer (GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT).
      session.updateRenderState({
        baseLayer: new XRWebGLLayer(session, gl, { alpha: true, antialias: true, depth: true }),
        depthNear: 0.02,
        depthFar: 250,
      });
      S.baseSpace = await session.requestReferenceSpace('local-floor').catch(() => session.requestReferenceSpace('local').then((s) => s.getOffsetReferenceSpace(new XRRigidTransform({ x: 0, y: -1.6, z: 0 }))));   // no floor known: it is a standing eye's height below
      S.refSpace = S.baseSpace;
      S.session = session; S.mode = mode;
      inside.on = false; dive.on = false; inside.ride = null; S.spin = false; lobby.on = store.get('modeldive.lobby') !== '0'; if (!lobby.on) { setTimeout(liveFirst, 700); setTimeout(() => { if (!lobby.on) walkIn(); }, 700); }
      vcon.pose = null; menuPose = null; rig.pos = [0, 0, 0]; rig.yaw = 0; S.lastHeadPose = null; S.centre = 30; blinkNow();
      // 72 Hz is what a headset page can hold; the lens edges get fewer pixels.
      try { const r = [...(session.supportedFrameRates || [])]; if (r.includes(72) && session.updateTargetFrameRate) session.updateTargetFrameRate(72).catch(() => {}); } catch (_) {}
      try { if ('fixedFoveation' in session.renderState.baseLayer) session.renderState.baseLayer.fixedFoveation = 0.6; } catch (_) {}
      if (S.baseSpace.addEventListener) S.baseSpace.addEventListener('reset', () => { S.centre = 30; if (!ar.lockModel && !inside.on) S.needPlace = true; });
      enterPlace();
      S.dirty = true; S.labelsDirty = true;
      const handle = store.get('modeldive.anchor');
      if (ar.lockModel) anchorBack(handle, session);
      ar.placing = false;
      session.addEventListener('end', () => { keepSpot(); if (S.stale) setTimeout(() => location.reload(), 50); savePlacement(); endSurfaces(); ar.placing = false; ar.reticle = null; ar.pointer = null; ar.lastHit = null; S.menuOpen = false; S.menuHover = -1; S.menuCursor = null; S.session = null; S.mode = '2d'; letGo(); S.dirty = true; gl.bindFramebuffer(gl.FRAMEBUFFER, null); requestAnimationFrame(frame2d); });
      session.addEventListener('selectstart', (e) => onSelectStart(e));
      session.addEventListener('selectend', (e) => onSelectEnd(e));
      session.addEventListener('squeezestart', (e) => {
        // The grip holds the model; inside, on a part near you, that part.
        const ray = rayOf(e.inputSource, e.frame), held = ray && pickMenu(ray.o, ray.d); if (held && dragMenu(e.inputSource, held)) return;
        const hit = inside.on && !dive.on && ray && pick(ray.o, ray.d);
        if (hit && hit.node && hit.t * place.scale < 2.5 && !grabs.size) { const g = grabPart(hit.node, e.inputSource); g.reach = hit.t * place.scale; g.d0 = wbGrabStart(e.inputSource, e.frame); partGrabs.set(e.inputSource, g); } else startGrab(e.inputSource, e.frame);
      });
      session.addEventListener('squeezeend', (e) => { if (dropMenu(e.inputSource)) return; const g = partGrabs.get(e.inputSource); if (g) { if (!wbGrabEnd(g, e.inputSource, e.frame)) releasePart(g); partGrabs.delete(e.inputSource); } if (grabs.delete(e.inputSource)) savePlacement(); });
      session.requestAnimationFrame(frameXR);
    } catch (err) {
      if (held && held !== own) return;   // another press got in
      await leaveXR(); S.session = null; S.mode = '2d';
      toast(T('Could not start') + ': ' + err.message);
    } finally { clearTimeout(slow); if (entering === mine) entering = 0; }
  }
  // Nothing stays in a hand, in the air or half spoken when a visit ends: what a hand held
  // belongs to that visit, and asking about it in the next one is an error on every frame.
  function letGo() {
    for (const m of [grabs, selecting, partGrabs, dive.hands]) if (m && m.clear) m.clear();
    menuDrag = null; learn.held = null; jump.src = jump.to = null; fly.src = null; fly.at = null; fly.tap = null; radial.on = false; radial.src = null;
    S.hold = null; S.two = null; S.grabKey = ''; ar.anchor = null; ar.probe = null; S.primary = null; hush();
  }

