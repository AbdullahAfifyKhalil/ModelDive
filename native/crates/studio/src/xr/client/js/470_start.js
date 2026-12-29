  // ------------------------------------------------------------------------------------------
  // Start

  async function detect() {
    if (navigator.xr) {
      S.caps.vr = await navigator.xr.isSessionSupported('immersive-vr').catch(() => false);
      S.caps.ar = await navigator.xr.isSessionSupported('immersive-ar').catch(() => false);
    }
    const a = document.createElement('a');
    S.caps.quicklook = !!(a.relList && a.relList.supports && a.relList.supports('ar'));
    $('enter-vr').hidden = !S.caps.vr;
    $('enter-ar').hidden = !S.caps.ar;
    // No live passthrough (Vision Pro Safari today, iPhone, iPad): the scene in the room as a still copy.
    $('quicklook').hidden = !(S.caps.quicklook && !S.caps.ar);
    if (!window.isSecureContext) toast(T('This page is not a secure context: headsets need HTTPS (or the USB cable link) for VR.'), 8000);
  }

  async function boot() {
    await loadWords();
    applyTheme();
    if (window.matchMedia) matchMedia('(prefers-color-scheme: light)').addEventListener('change', applyTheme);
    if ('serviceWorker' in navigator && window.isSecureContext) navigator.serviceWorker.register('/sw.js').catch(() => {});
    $('enter-vr').onclick = () => enterXR('immersive-vr');
    $('enter-ar').onclick = () => enterXR('immersive-ar');
    $('quicklook').addEventListener('click', (e) => { if (!$('quicklook').href.includes('ticket=')) { e.preventDefault(); send({ t: 'ticket' }); } else setTimeout(() => { $('quicklook').href = '#'; }, 1000); });
    $('pair').onclick = () => pair({ code: $('code').value.trim() });
    $('code').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('pair').click(); });
    $('code').addEventListener('input', () => {
      const clean = $('code').value.replace(/\D/g, '').slice(0, 6);
      if ($('code').value !== clean) $('code').value = clean;
      if (clean.length === 6) pair({ code: clean });
    });
    for (const b of document.querySelectorAll('#pair-pad button')) {
      b.onclick = () => {
        const d = b.dataset.d;
        const cur = $('code').value.replace(/\D/g, '');
        if (d === 'clear') $('code').value = '';
        else if (d === 'back') $('code').value = cur.slice(0, -1);
        else if (cur.length < 6) {
          const next = cur + d;
          $('code').value = next;
          if (next.length === 6) pair({ code: next });
        }
      };
    }
    S.lastPrompt = store.get('modeldive.prompt') || '';
    $('menu-toggle').onclick = () => { $('menu').hidden = !$('menu').hidden; const t = $('tools-tray'); if (t && !$('menu').hidden) t.hidden = true; panelsUi(); };
    if ($('tools-toggle')) $('tools-toggle').onclick = () => {
      const t = $('tools-tray'); if (!t) return;
      t.hidden = !t.hidden;
      $('tools-toggle').setAttribute('aria-expanded', String(!t.hidden));
      $('tools-toggle').classList.toggle('on', !t.hidden);
      if (!t.hidden) $('menu').hidden = true;
    };
    if ($('info-close')) $('info-close').onclick = () => { $('info').hidden = true; S.selected = null; S.labelsDirty = true; };
    if ($('console-fab')) $('console-fab').onclick = () => setConsoleOpen(true);
    // Add a clean collapse button to both docks so users can tuck the console away in 1 tap.
    for (const barId of ['dk-path', 'rd-bar']) {
      const bar = $(barId);
      if (bar && !bar.querySelector('.dk-close')) {
        const b = el('button', 'dk-close', '✕');
        b.type = 'button'; b.title = T('Hide console'); b.setAttribute('aria-label', T('Hide console')); b.style.marginInlineStart = '4px';
        b.onclick = () => setConsoleOpen(false);
        bar.appendChild(b);
      }
    }
    for (const b of document.querySelectorAll('#menu .tabs button')) b.onclick = () => { S.tab = b.dataset.tab; panelsUi(); };
    addEventListener('keydown', (e) => {
      if (/INPUT|TEXTAREA/.test(e.target.tagName)) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); (e.shiftKey ? redo : undo)(); }
      else if (e.key === 'i') isolateSelected(); else if (e.key === 'h') hideSelected(); else if (e.key === 'Escape') showAll();
      else if (e.key === 'c') toggleCollapse(); else if (e.key === 'b') addBookmark(); else if (e.key === '/') { e.preventDefault(); $('menu').hidden = false; S.tab = 'find'; panelsUi(); }
      else if (e.key === '[') stepToken(-1); else if (e.key === ']') stepToken(1);
      else if (e.key === 'PageUp') { e.preventDefault(); elevator(1); } else if (e.key === 'PageDown') { e.preventDefault(); elevator(-1); }
      else if (e.key === 'r') rideToken(); else if (e.key === 'o') popOut(); else if (e.key === 'n') { if (hall.on || !roomKind()) goInside(inside.layer); else roomWalk(null); }
      else if (e.key === '1') visit('tokens'); else if (e.key === '2') visit('embedding'); else if (e.key === '3') visit('space'); else if (e.key === '4') visit('model'); else if (e.key === '5') visit('output');
      else if (e.key === 'x') silenceSel(); else if (e.key === '-') steerSel(0.5); else if (e.key === '=') steerSel(2); else if (e.key === '0') intervene({ clear: true });
      else if (e.key === 'f') { const n = S.nodes.get(S.selected); if (n) flyTo(n.p, Math.max(0.25, orbit.dist * 0.35)); }
    });
    $('views').onchange = (e) => send({ t: 'open', id: 'open' + Date.now(), view: e.target.value });
    await detect();
    const m = /pair=([0-9a-f]+)/.exec(location.hash);
    authToken = tokenStore.get();
    if (m) {
      history.replaceState(null, '', location.pathname);
      await pair({ secret: m[1] });
    } else connect();
    requestAnimationFrame(frame2d);
  }

  // For tests and debugging in a desktop browser (read-only view of the client state).
  // Frame cost without the browser's frame pacing (a hidden pane throttles requestAnimationFrame).
  function bench(n) {
    const t0 = performance.now(); S.dirty = true; rebuild(); gl.finish(); const t1 = performance.now();
    const cam = camera2d();
    for (let i = 0; i < n; i++) drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []);
    gl.finish();
    const frame_ms = +((performance.now() - t1) / n).toFixed(2);
    // Dragging a part (physics every frame): offsets only, no rebuild.
    let drag_ms = null, dragRebuilds = null;
    const layer = [...S.nodes.values()].find((x) => x.k === 'layer');
    if (layer) {
      const g = grabPart(layer, null), t2 = performance.now(), r0 = S.rebuilds;
      for (let i = 0; i < n; i++) { holdPart(g, [0.001 * i, 0, 0]); drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []); }
      gl.finish(); drag_ms = +((performance.now() - t2) / n).toFixed(2); dragRebuilds = S.rebuilds - r0;
      phys.clear(); offs.dirty = true;
    }
    // Hover change (labels only, no rebuild).
    const t3 = performance.now();
    const ids = [...S.nodes.keys()];
    for (let i = 0; i < n; i++) { S.hover = ids[i % ids.length]; labels.key = ''; S.labelsDirty = true; drawScene(M.persp(1.0, canvas.width / Math.max(1, canvas.height), 0.01, 200), cam.view, []); }
    gl.finish(); const hover_ms = +((performance.now() - t3) / n).toFixed(2); S.hover = null;
    return { rebuild_ms: +(t1 - t0).toFixed(1), frame_ms, drag_frame_ms: drag_ms, hover_frame_ms: hover_ms, rebuilds_during_drag: dragRebuilds, canvas: [canvas.width, canvas.height] };
  }
  // Whole 2-D frames (scene + post: bloom, AO, DOF, fog) to the GPU's end, effects on and off.
  function fxBench(n) {
    const run = (fx) => {
      S.fx = fx; const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
      const out = [];
      for (let i = 0; i < n; i++) {
        const t0 = performance.now();
        post.active = setupPost(w, h); gl.bindFramebuffer(gl.FRAMEBUFFER, post.msaa); gl.viewport(0, 0, w, h); gl.clearColor(...BG(), 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        const c = camera2d(), pr = M.persp(1.0, w / Math.max(1, h), 0.01, 200);
        post.cam = { proj: pr, view: c.view, near: 0.01, far: 200, focus: orbit.dist };
        drawScene(pr, c.view, []); finishPost(w, h); gl.finish();
        out.push(performance.now() - t0);
      }
      out.sort((a, b) => a - b); return { median_ms: +out[n >> 1].toFixed(2), p90_ms: +out[Math.floor(n * 0.9)].toFixed(2) };
    };
    const on = run(true), off = run(false); S.fx = true;
    return { fx_on: on, fx_off: off, canvas: [canvas.width, canvas.height] };
  }
  window.__modeldive = { learn, openLearn, openMaths, openLesson, goStep, paintBoard, paintShelf, boardTick, boardOn, bodies, motion, MOTIONS, shelfOn, lobby, net,  goHome, goDeeper, nowLine, openModel, openPicks, worldOf,  dive, dock, dockItems, rich, richTiles, picks, pickItems, runHere, exhibits, PLACES, placeAt, goPlace, building, air, fly, goFly, turnPage, shelfOf, menu: () => ({ pose: menuPose, buttons: menuButtons }), openCard, place, rig, phys, inside, note, ar, vcon, hall, labelsSet, state: S, applyTheme, flyTo, orbit, wb, wbShow, wbPick, wbPress, wbRay2d, wbTreeRows, wbPulled, WB, SDF, sdfSlot, circ, circLines, circFocus, focus, focusOnPart, focusOut, partFind, commandBar, lab, legendUi2, legendRows, neuronAsk, ROLE, vcon, vconTexture, vrRooms, emb, embNeighbours, embAnalogy, embDirection, embSteer, embSelect, embCompare, embAlign, embProjection, lassoPick, tk, tkType, ask, visitTyping, shot, samplerLocal, world, worldMap, openRoom, portalTargets, room, roomWalk, roomOverview, roomStages, roomKind, roomBox, visit, cloud, cloudFind, hall, hud, pick2d, choose, fit, camera2d, fxBench, alignMove, findFinders, markerCorners, radial2d, linkLines, saveRoom, loadRoom, roomJson, ar, shelve, phys, grabPart, holdPart, releasePart, goInside, elevator, rideToken, popOut, inside, orbit, selectRule, targets, scaleSel, silenceSel, intervene, flyTo, bench, S, visible, search, commands, panelNodes, undo, redo, isolateSelected, showAll, pinRun, runPrompt };
  hudInit(); roomInit(); worldInit(); embInit(); detailInit(); focusInit(); circInit(); wbInit(); labelsInit();
  boot();
})();
