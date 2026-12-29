  // ------------------------------------------------------------------------------------------
  // Actions (catalog), prompt runs, search, bookmarks, layouts.

  function call(name, args) {
    S.pendingCalls++;
    send({ t: 'call', id: 'c' + Date.now() + Math.random().toString(16).slice(2, 6), name, args: args || {} });
    if (!S.session) toast(T('Sent') + ': ' + name.replace(/^view\./, ''));
  }
  function promptAction() {
    const a = (S.state.actions || []).find((x) => /\.run$/.test(x.name) && (x.params || []).some((p) => p.name === 'prompt'));
    return a || null;
  }
  function runPrompt(text) {
    if (rich.kind === 'life') { S.menuOpen = false; S.vtab = 'quick'; lifeRun(lifeNow(), { sequence: String(text || '').toUpperCase().replace(/[^ACGTU]/g, '').slice(0, 600) || undefined }); return; }
    if (S.session && S.source === 'Tokenization space') { S.menuOpen = false; S.vtab = 'quick'; S.play = true; tokSay(text); return; }
    const a = promptAction();
    S.lastPrompt = text; S.play = true;
    if (S.session && S.menuOpen) { S.menuOpen = false; S.vtab = 'quick'; }   // to see it happen
    if (!a && S.state.view === 'Live network' && viewAction('run')) { call(viewAction('run').name, { text }); return; }
    if (text) store.set('modeldive.prompt', text);
    if (!a) {
      // Auto-switch to Live Galaxy and run the prompt so Run works from Overview / 3-D World too!
      openRoom('Live');
      S.menuStatus = { text: T('Starting the live run…'), at: performance.now() };
      S.menuDirty = true;
      setTimeout(() => call('view.live.run', text ? { prompt: text } : {}), 180);
      return;
    }
    call(a.name, text ? { prompt: text } : {});
  }
  function search(q) {
    q = q.trim().toLowerCase();
    if (!q) return [];
    const out = [];
    for (const n of S.nodes.values()) {
      if (n.k === 'star') continue;
      const hay = ((n.l || '') + ' ' + n.id + ' ' + (n.d || '')).toLowerCase();
      if (hay.includes(q)) out.push(n);
      if (out.length >= 40) break;
    }
    return out;
  }
  function focusOn(n) {
    choose({ node: n });
    if (!S.session) flyTo(n.p, Math.max(0.12, Math.min(orbit.dist, n.k === 'head' || n.k === 'stream' ? 0.25 : 0.7)));
  }
  const saved = (k) => { try { return JSON.parse(store.get(k) || '[]'); } catch (_) { return []; } };
  function addBookmark() {
    const n = S.nodes.get(S.selected);
    if (!n) { toast(T('Choose something first')); return; }
    const list = saved('modeldive.bookmarks');
    list.unshift({ name: (n.l || n.id) + ' · ' + (S.title || '').slice(0, 30), id: n.id, t: n.t || {}, family: S.family });
    store.set('modeldive.bookmarks', JSON.stringify(list.slice(0, 50)));
    toast(T('Bookmarked')); panelsUi(); S.menuDirty = true;
  }
  function openBookmark(b) {
    const n = S.nodes.get(b.id);
    if (n) focusOn(n); else if (b.t && Object.keys(b.t).length) send({ t: 'select', id: 'bm' + Date.now(), ...b.t });
  }
  function saveLayout() {
    const list = saved('modeldive.layouts');
    list.unshift({ name: T('Layout') + ' ' + new Date().toLocaleTimeString(), view: viewState(), place: { ...place, pos: [...place.pos] }, orbit: { ...orbit, target: [...orbit.target] } });
    store.set('modeldive.layouts', JSON.stringify(list.slice(0, 20)));
    toast(T('Layout saved')); panelsUi(); S.menuDirty = true;
  }
  function openLayout(l) {
    if (!l || typeof l !== 'object') return;
    change(() => setViewState(l.view));
    const vec3 = (a) => Array.isArray(a) && a.length === 3 && a.every((v) => typeof v === 'number' && Number.isFinite(v)) ? [a[0], a[1], a[2]] : null;
    const fin = (v) => typeof v === 'number' && Number.isFinite(v);
    if (l.place && typeof l.place === 'object') {
      const pos = vec3(l.place.pos);
      if (pos) place.pos = pos;
      if (fin(l.place.yaw)) place.yaw = l.place.yaw;
      if (fin(l.place.scale) && l.place.scale > 0) place.scale = l.place.scale;
    }
    if (l.orbit && typeof l.orbit === 'object') {
      if (fin(l.orbit.yaw)) orbit.yaw = l.orbit.yaw;
      if (fin(l.orbit.pitch)) orbit.pitch = l.orbit.pitch;
      if (fin(l.orbit.dist) && l.orbit.dist > 0) orbit.dist = l.orbit.dist;
      const target = vec3(l.orbit.target);
      if (target) orbit.target = target;
      const fly = vec3(l.orbit.fly);
      if (fly) orbit.fly = fly;
    }
  }

  // The commands every menu shows (2-D side panel, VR wrist/radial menu).
  const COMFORT = ['Seated mode', 'Comfort vignette', 'Left-handed', 'Lock', 'Unlock', 'Passthrough', 'Re-align', 'Forget reference', 'Size:', 'Quality', 'Layout', 'Flow', 'Stop spin', 'Auto-spin'];
  function commands() {
    return [
      ['Undo', undo, S.undo.length > 0], ['Redo', redo, S.redo.length > 0],
      ['Isolate', isolateSelected, !!S.selected], ['Hide', hideSelected, !!S.selected], ['Show all', showAll, true],
      ['Expand / collapse', toggleCollapse, true], ['Detail: ' + S.detail, cycleDetail, true],
      ['Bookmark', addBookmark, !!S.selected], ['Save layout', saveLayout, true],
      [S.pinned ? 'Compare off' : 'Pin run A', pinRun, true],
      ['◀ token', () => stepToken(-1), !!S.timeline], ['token ▶', () => stepToken(1), !!S.timeline],
      ['Run again', () => runPrompt(S.lastPrompt), !!promptAction()],
      ['Bigger', () => scaleSel(1.5), targets().length > 0], ['Smaller', () => scaleSel(1 / 1.5), targets().length > 0],
      ['Hide selection', hideSel, targets().length > 0], ['Isolate selection', isolateSel, targets().length > 0], ['Clear selection', clearSel, S.multi.size > 0],
      ['Silence (re-run)', silenceSel, targets().some((n) => n.k === 'head' || n.k === 'layer' || (n.k === 'field' && /^F/.test(n.id)))],
      ['Clear interventions', () => intervene({ clear: true }), true],
      ['Colour: ' + S.colourBy, cycleColour, !!optionsAction()],
      ['Gradient (backward)', () => viewCall('gradient', {}), !!viewAction('gradient')],
      ['Head ×0.5 (re-run)', () => steerSel(0.5), targets().some((n) => n.k === 'head')], ['Head ×2 (re-run)', () => steerSel(2), targets().some((n) => n.k === 'head')],
      ['Neuron +10 (re-run)', () => steerSel(10), targets().some((n) => n.k === 'neuron')], ['Neuron −10 (re-run)', () => steerSel(-10), targets().some((n) => n.k === 'neuron')],
      ['Go inside', () => goInside(S.state.layer != null ? S.state.layer : 0), true], ['Layer up', () => elevator(1), inside.on], ['Layer down', () => elevator(-1), inside.on],
      ['Ride the token', rideToken, true], ['Overview', popOut, true],
      ['Layout: ' + (hall.flat ? 'tower' : 'hall'), () => { hall.flat = !hall.flat; store.set('modeldive.flat', hall.flat ? '1' : '0'); hall.fitKey = ''; S.dirty = true; if (hall.flat) { hallLayout(); fit(); } }, S.source === 'Live'],
      ['Wall panels: ' + (hall.wall ? 'on' : 'off'), () => { hall.wall = !hall.wall; S.dirty = true; }, hall.on && !S.session], ['Flow: ' + (hall.flow ? 'on' : 'off'), () => { hall.flow = !hall.flow; S.dirty = true; }, true],
      ['Place on a surface', startPlacing, !!S.session], ['Size: desk', () => preset('desk'), !!S.session], ['Size: room', () => preset('room'), !!S.session], ['Size: walk-in', () => preset('walk'), !!S.session],
      [S.spin ? 'Stop spin' : 'Auto-spin', () => { S.spin = !S.spin; S.menuDirty = true; }, !!S.session],
      [ar.lockModel ? 'Unlock model' : 'Lock model', toggleLockModel, !!S.session], [ar.lockMe ? 'Unlock me' : 'Lock me', () => { ar.lockMe = !ar.lockMe; S.menuDirty = true; }, !!S.session],
      ['Passthrough: ' + Math.round((1 - ar.dim) * 100) + '%', () => { ar.dim = ar.dim >= 0.9 ? 0 : Math.round((ar.dim + 0.3) * 10) / 10; S.menuDirty = true; }, S.mode === 'immersive-ar'],
      ['Re-align: touch two points', () => startAlign('touch'), S.mode === 'immersive-ar'], ['Re-align: room marker', () => startAlign('marker'), S.mode === 'immersive-ar' && ar.camera],
      ['Forget reference points', () => { ar.align.saved = null; S.menuDirty = true; }, !!ar.align.saved],
      ['Link to another model', startLink, !!S.selected], ['Clear links', () => { S.links = []; saveLinks(); S.dirty = true; }, S.links.length > 0],
      ['Add to shelf', shelve, S.nodes.size > 0], ['Shelf off/on', () => { for (const it of S.shelf) it.on = !it.on; S.dirty = true; }, S.shelf.length > 0], ['Clear shelf', () => { S.shelf = []; S.dirty = true; }, S.shelf.length > 0],
      ['Seated mode', () => { S.seated = !S.seated; place.pos[1] += S.seated ? -0.45 : 0.45; }, !!S.session],
      ['Comfort vignette', () => { comfort.on = !comfort.on; store.set('modeldive.comfort', comfort.on ? 'on' : 'off'); toast(T('Comfort vignette') + ': ' + T(comfort.on ? 'on' : 'off')); }, true],
      ['Left-handed: ' + (S.lefty ? 'on' : 'off'), () => { S.lefty = !S.lefty; store.set('modeldive.lefty', S.lefty ? '1' : '0'); S.menuDirty = true; }, true],
      ['Theme: ' + (S.lightTheme ? 'light' : 'dark'), () => { try { localStorage.setItem('modeldive.theme', S.lightTheme ? 'dark' : 'light'); } catch (_) {} applyTheme(); }, true],
      ['Quality: ' + (S.quality === 'fast' ? 'fast' : 'high'), () => { S.quality = S.quality === 'fast' ? 'high' : 'fast'; S.menuDirty = true; }, !S.session],
    ];
  }

