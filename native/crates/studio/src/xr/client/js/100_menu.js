  // ------------------------------------------------------------------------------------------
  // VR menu: a panel on the left wrist (controllers) or in front of the viewer (hands, gaze),
  // opened with the menu / Y / B button or by pinching while looking at the left palm area.
  // Pointing at a button and pressing select runs it. Tabs: tools, actions, inspect, saved.

  const mcanvas = document.createElement('canvas'); mcanvas.width = 1024; mcanvas.height = 768;
  const mctx = mcanvas.getContext('2d');
  const menuTex = gl.createTexture();
  let menuButtons = [];
  let menuPose = null; // {c, u, v} in world space
  function runLiveInVR() {
    const prompt = S.lastPrompt || 'Explain step by step how a transformer neural network processes words, routes information through attention heads, and predicts the next token.';
    S.lastPrompt = prompt;
    if (S.state.view !== 'Live') openRoom('Live');
    let tries = 0;
    const fire = () => {
      if (S.state.view === 'Live' || tries >= 12) {
        call('view.live.run', { prompt });
        S.menuStatus = { text: '● ' + T('The live model is writing: look up'), at: performance.now() };
        S.menuDirty = true;
      } else {
        tries++;
        setTimeout(fire, 180);
      }
    };
    setTimeout(fire, S.state.view === 'Live' ? 30 : 220);
  }
  // How the open model takes its input, and the page to change it on.
  function inputKind() {
    if (S.source === 'Tokenization space' || rich.kind === 'life') return 'keys';
    if (S.state.view === 'Live' && promptAction()) return S.family === 'vlm' ? 'draw' : 'keys';
    if (!netView() || !viewAction('run')) return null; const n = S.nodes.get('I0'); if (S.nodes.has('I1') || n && !n.v) return 'keys'; if (!n || !n.g) return 'draw';
    return n.g[0] >= 8 && n.g[1] >= 8 ? 'draw' : n.g[0] === 1 && n.v.length <= 64 ? 'nums' : null;
  }
  function openInput() {
    const k = inputKind(); if (!k) { runHere(); return; }
    if (k === 'keys') { const said = [...S.nodes.values()].filter((n) => n.k === 'token' && n.c === '#96beff').map((n) => n.l || '').join(''); S.typed = netView() ? net.words : S.lastPrompt || asked(said) || ''; }
    if (k === 'nums') S.nums = [...S.nodes.get('I0').v];
    S.vtab = k; S.toolPage = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true;
  }
  const ink = { v: new Float32Array(28 * 28), src: null, at: 0, last: null, used: false };
  function inkAt(px, py) {
    const x = (px - 24) / 560 * 28, y = (py - 110) / 560 * 28; if (x < 0 || y < 0 || x > 28 || y > 28) return false;
    const from = ink.last || [x, y], n = Math.max(1, Math.ceil(Math.hypot(x - from[0], y - from[1]) * 2)); ink.last = [x, y]; ink.used = true;
    for (let i = 0; i <= n; i++) { const a = from[0] + (x - from[0]) * i / n, b = from[1] + (y - from[1]) * i / n; for (let r = Math.max(0, Math.floor(b - 3)); r < Math.min(28, b + 3); r++) for (let c = Math.max(0, Math.floor(a - 3)); c < Math.min(28, a + 3); c++) ink.v[r * 28 + c] = Math.max(ink.v[r * 28 + c], Math.max(0, Math.min(1, 2.1 - Math.hypot(c + 0.5 - a, r + 0.5 - b)))); }
    S.menuDirty = true; return true;
  }
  function askInput(args) { const a = viewAction('run'); if (!a) return; S.play = true; ask(a.name, args, (r, err) => { if (err) toast(err, 5000); S.menuDirty = true; }); }
  const answers = () => { const L = []; for (let i = 0; i < 5; i++) { const n = S.nodes.get('K' + i); if (n) L.push([String(n.l || '').replace(/\s*\d+%$/, ''), (n.v || [0])[0]]); } return L; };
  function paintInput(c, W, H, tab) {
    const L = answers(), dim = S.lightTheme ? '#475569' : '#a9bbd2', fg = S.lightTheme ? '#0f172a' : '#f4f8ff';
    const press = (r, text, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.5)' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; c.beginPath(); c.roundRect(...r, 14); c.fill(); c.fillStyle = fg; c.font = '700 28px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 12); c.textAlign = 'left'; menuButtons.push({ r, f, label: text }); };
    if (tab === 'draw') {
      c.fillStyle = '#05080f'; c.fillRect(20, 106, 568, 568); const u = 20; const g = !ink.used && S.nodes.get('I0'), G = g && g.g && g.v && g.g[0] === g.g[1] ? g.g[0] : 0, top = G ? g.v.reduce((a, b) => Math.max(a, b), 1e-9) : 1;
      if (G) { const q = 560 / G; for (let i = 0; i < G * G; i++) { const v = Math.max(0, g.v[i] / top); if (v > 0.04) { c.fillStyle = 'rgba(255,240,205,' + v + ')'; c.fillRect(24 + (i % G) * q, 110 + Math.floor(i / G) * q, q + 0.5, q + 0.5); } } }
      else for (let i = 0; i < 784; i++) if (ink.v[i] > 0.03) { c.fillStyle = 'rgba(255,240,205,' + ink.v[i] + ')'; c.fillRect(24 + (i % 28) * u, 110 + Math.floor(i / 28) * u, u + 0.5, u + 0.5); }
      c.strokeStyle = '#7de3ff'; c.lineWidth = 3; c.strokeRect(20, 106, 568, 568); c.fillStyle = dim; c.font = '500 23px system-ui, sans-serif'; c.fillText(T('Draw with the beam; let go and it runs'), 24, 698, 560);
      for (let k = 0; k < 10; k++) press([612 + (k % 5) * 78, 106 + Math.floor(k / 5) * 74, 70, 66], String(k), () => { ink.v.fill(0); ink.used = false; askInput({ digit: k }); return String(k); });
      press([612, 258, 184, 62], '⌫ ' + T('Clear'), () => { ink.v.fill(0); ink.used = true; return T('Clear'); }); press([806, 258, 184, 62], '✕ ' + T('Close'), () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; });
    } else {
      const v = S.nums || [], per = 7, pages = Math.max(1, Math.ceil(v.length / per)); S.toolPage = (S.toolPage || 0) % pages; const m = v.reduce((a, q) => Math.max(a, Math.abs(q)), 1) / 5;
      const go = (i, d) => () => { S.nums[i] = +(S.nums[i] + d).toFixed(4); askInput({ input: S.nums.join(',') }); return ' '; };
      v.slice(S.toolPage * per, (S.toolPage + 1) * per).forEach((q, j) => { const i = S.toolPage * per + j, y = 108 + j * 72; press([24, y, 80, 62], '−', go(i, -m)); c.fillStyle = fg; c.font = '600 30px system-ui, sans-serif'; c.fillText('#' + (i + 1) + '   ' + q.toFixed(3), 124, y + 32, 340); press([500, y, 80, 62], '+', go(i, m)); });
      if (pages > 1) press([24, 624, 556, 60], T('Next') + ' ⟶ ' + (S.toolPage + 1) + ' / ' + pages, () => { S.toolPage++; return ' '; }); press([806, 106, 184, 62], '✕ ' + T('Close'), () => { S.menuOpen = false; S.vtab = 'quick'; return ' '; });
    }
    const y0 = 372; c.fillStyle = '#ffd479'; c.font = '800 34px system-ui, sans-serif'; c.fillText(T('Answer'), 612, y0); if (S.state.busy) { c.fillStyle = '#7de3a0'; c.fillText('●', 960, y0); }
    if (S.family === 'vlm') { c.fillStyle = fg; c.font = '600 28px system-ui, sans-serif'; const said = String((S.nodes.get('P.text') || {}).d || S.nodes.get('P.text') && S.nodes.get('P.text').l || ''); c.fillText(said.slice(0, 90), 612, y0 + 50, 380); }
    L.forEach(([name, p], i) => { const y = y0 + 34 + i * 54; c.fillStyle = S.lightTheme ? '#e2e8f0' : 'rgba(120,150,200,0.18)'; c.beginPath(); c.roundRect(612, y, 378, 46, 10); c.fill(); c.fillStyle = i ? 'rgba(110,150,215,0.75)' : '#e0a21c'; c.beginPath(); c.roundRect(612, y, Math.max(12, 378 * p), 46, 10); c.fill(); c.fillStyle = i ? fg : '#fff'; c.font = (i ? '600 26px' : '800 32px') + ' system-ui, sans-serif'; c.fillText(name, 626, y + 24, 250); c.textAlign = 'right'; c.fillText(Math.round(p * 100) + '%', 980, y + 24); c.textAlign = 'left'; });
  }
  function openLang() { S.vtab = 'lang'; S.toolPage = 0; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  // The page's words. The language changes while you are in it: here, or in the app's window.
  async function loadWords(code) {
    if (code && code === S.lang) return; if (code) S.lang = code;
    try {
      const r = await fetch('/strings.json', { cache: 'no-store' });
      if (r.ok) { const j = await r.json(); S.strings = j.strings || {}; S.langs = j.languages || []; S.lang = j.lang || 'en'; document.documentElement.dir = j.dir || 'ltr'; document.documentElement.lang = S.lang; }
    } catch (_) {}
    for (const el of document.querySelectorAll('[data-t]')) el.textContent = T(el.dataset.t);
    for (const e of document.querySelectorAll('[data-ph]')) e.placeholder = T(e.dataset.ph);
    for (const e of document.querySelectorAll('[aria-label]')) { e.dataset.al = e.dataset.al || e.getAttribute('aria-label'); e.setAttribute('aria-label', T(e.dataset.al)); }
    if (!code) return;
    picks.list = {}; learn.key = ''; dock.key = ''; labels.key = ''; S.labelsDirty = true; S.menuDirty = true; S.dirty = true; panelsUi();
  }
  const menuTabs = () => [...(S.session && !inLobby() ? [['tab:home', '⌂ ' + T('Home')]] : []), ['tab:quick', '☰ ' + T('Menu')], ['tab:rooms', '◎ ' + T('World map')], ['tab:ask', '✦ ' + T('Ask')], ['tab:keys', '⌨ ' + T('Keyboard')], ['tab:tools', '⚒ ' + T('Tools')]];
  function menuItems() {
    const tab = S.vtab || 'quick';
    const items = tab === 'part' ? [] : menuTabs();
    const body = [];
    if (tab === 'quick') {
      const liveBusy = !!(S.state && S.state.busy);
      const onOff = (name, on) => T(name) + ': ' + T(on ? 'on' : 'off');
      if (S.session && worldOf(S.state.view) !== 'Live') body.push([() => { S.menuOpen = false; runHere(); return T('Run'); }, '↻ ' + T('Run'), true]); else body.push([() => { if (liveBusy) { call('view.live.stop', {}); return T('Stopping the live run…'); } runLiveInVR(); return T('Starting the live run…'); }, liveBusy ? '⏹ ' + T('Stop live run') : '▶ ' + T('Run live prompt'), true]);
      body.push([() => { if (inside.on) { S.menuOpen = false; popOut(); return T('Overview'); } S.menuOpen = false; goDive(); return T('Go in'); }, inside.on ? '⟵ ' + T('Step out') : '≋ ' + T('Go in'), !inLobby()]);
      body.push([() => { S.menuOpen = false; goFly(); return T('Dive'); }, flying() ? '■ ' + T('Stop') : '➤ ' + T('Dive'), !inLobby()]);
      body.push([() => { S.play = !S.play; S.playAt = performance.now(); if (!S.play && liveBusy) stepToken(-1); return T(S.play ? 'Resume' : 'Pause'); }, S.play ? '⏸ ' + T('Pause') : '▶ ' + T('Resume'), hall.on || !!stepper()]);
      body.push([() => { S.play = false; stepToken(-1); return '⏮ ' + T('token'); }, '⏮ ' + T(stepper() ? 'step' : 'token'), hall.on || !!stepper()]);
      body.push([() => { S.play = false; stepToken(1); return '⏭ ' + T('token'); }, '⏭ ' + T(stepper() ? 'step' : 'token'), hall.on || !!stepper()]);
      if (S.family === 'dataset' && viewAction('edit')) {
        const table = !S.nodes.has('isl0'), turn = table ? T('Show as a map') : T('Show as a table');
        body.splice(2, 3, [() => { editRows('undo', []); return T('Undo'); }, '↶ ' + T('Undo'), true], ...(viewAction('arrange') ? [[() => { viewCall('arrange', { how: table ? 'map' : 'table' }); return turn; }, (table ? '◎ ' : '▤ ') + turn, true]] : []),
          ...[['label', 'Labels'], ['cluster', 'Clusters']].map(([by, name]) => [() => { viewCall('color', { by }); return T(name); }, '◐ ' + T(name), true]));
      }
      body.push([() => { recenterXR(); return T('Recentered in front of you'); }, '⌖ ' + T('Recenter'), true]);
      if (viewAction('equations')) body.push([() => { openMaths(); return ' '; }, '∑ ' + T('Equations'), true]);
      body.push([() => { openLearn(); return ' '; }, '✦ ' + T('Why?'), true]);
      body.push([() => { S.vtab = 'keys'; return T('Keyboard'); }, '⌨ ' + T('Prompt'), true]);
      body.push([() => { openLang(); return ' '; }, '🌐 ' + T('Language'), true]);
      body.push([() => { toggleLockModel(); return ar.lockModel ? T('Model locked in the room') : T('Model unlocked'); }, ar.lockModel ? '🔓 ' + T('Unlock model') : '🔒 ' + T('Lock model'), true]);
      body.push([() => { vcon.on = !vcon.on; store.set('modeldive.vcon', vcon.on ? '1' : '0'); if (vcon.on) vcon.pose = null; S.dirty = true; return onOff('Console', vcon.on); }, (vcon.on ? '◉ ' : '○ ') + onOff('Console', vcon.on), true]);
      body.push([() => { labelsSet(S.labelMode === 'off' ? 'all' : 'off'); return onOff('Labels', S.labelMode !== 'off'); }, '✦ ' + onOff('Labels', S.labelMode !== 'off'), true]);
      body.push([() => { if (S.session) S.session.end(); return T('Leaving VR / AR'); }, '✕ ' + T('Exit VR / AR'), !!S.session]);
    }
    if (tab === 'part') {
      const n = S.nodes.get(S.cardOf), t = (n && n.t) || {}, l = t.layer, can = !!viewAction('intervene'), close = () => { S.menuOpen = false; S.vtab = 'quick'; };
      const mine = n && S.edits.some((e) => isPart(e, n)), F = n && /^F/.test(n.id), g = n && phys.get('g:' + n.id), moved = (g && g.torn) || (n && S.scale[n.id]), off = T('Switch it off and see how the answer changes');
      if (n && n.k === 'head') {
        body.push([() => { intervene({ layer: l, head: t.head, part: 'head' }); return T('Take out'); }, '⊘ ' + T('Take out'), can, off]);
        body.push([() => { intervene({ part: 'head_scale', layer: l, head: t.head, scale: 0.5 }); return '×0.5'; }, '×0.5', can, T('Half as strong')]);
        body.push([() => { intervene({ part: 'head_scale', layer: l, head: t.head, scale: 2 }); return '×2'; }, '×2', can, T('Twice as strong')]);
      } else if (mbPiece(n)) {
        const piece = mbPiece(n), out = n.a != null && n.a < 0.29;
        body.push([() => { close(); mbDo('piece', { piece, out: !out }); return T(out ? 'Put it back' : 'Take out'); }, (out ? '↺ ' : '⊘ ') + T(out ? 'Put it back' : 'Take out'), true, T('The original file never changes')]);
        body.push([() => { mbDo('piece', { piece, times: 0.5 }); return '×0.5'; }, '×0.5', !out, T('Half as strong')]);
        body.push([() => { mbDo('piece', { piece, times: 2 }); return '×2'; }, '×2', !out, T('Twice as strong')]);
        if (l != null) body.push([() => { mbDo('double', { piece }); return T('Double it'); }, '⧉ ' + T('Double it'), !out]);
        body.push([() => { close(); mbDo('try', {}); return T('Ask both'); }, '▶ ' + T('Ask both'), true, T('The model as it was and as it is now answer the same question')]);
        body.push([() => { mbDo('undo', {}); return T('Undo'); }, '↶ ' + T('Undo'), true, T('Bring back the last change')]);
        body.push([() => { mbDo('redo', {}); return T('Redo'); }, '↷ ' + T('Redo'), true]);
      } else if (dataPoint(n)) {
        body.push([() => { close(); editRows('drop', [t.unit]); return T('Take out'); }, '⊘ ' + T('Take out'), true, T('Leave this row out; the file is not touched')]);
        body.push([() => { editRows('undo', []); return T('Undo'); }, '↶ ' + T('Undo'), true, T('Bring back the last change')]);
      } else if (n && n.k === 'neuron' && t.unit != null) for (const k of [-10, 10]) body.push([() => { intervene({ part: 'neuron', layer: l, unit: t.unit, scale: k }); return (k > 0 ? '+' : '−') + '10'; }, (k > 0 ? '+' : '−') + '10', can, T('MLP neuron')]);
      else if (l != null && can) {
        body.push([() => { intervene({ layer: l, part: 'mlp' }); return T('Take out'); }, '⊘ ' + T('Take out') + ': ' + T('MLP neuron').replace(/ .*/, ''), can, off]);
        if (!F) body.push([() => { intervene({ layer: l, part: 'attention' }); return T('Take out'); }, '⊘ ' + T('Take out') + ': ' + T('Heads'), can, off]);
      }
      if (mine || moved) body.push([() => { if (g) g.torn = false; if (n) { delete S.scale[n.id]; offs.dirty = true; if (mine) putBack((e) => isPart(e, n)); } }, '↺ ' + T('Put it back'), true, T('Undo what you did to this part')]);
      if (n && netView() && l != null && !/^[IK]\d/.test(n.id)) {
        const u = t.unit != null ? { unit: t.unit } : {};
        for (const [k, name, hint] of [[0, '⊘ ' + T('Take out'), off], [0.5, '×0.5', T('Half as strong')], [2, '×2', T('Twice as strong')]]) body.push([() => { intervene({ layer: l, ...u, scale: k }); return name; }, name, can, hint]);
        if (t.unit != null) body.push([() => { intervene({ layer: l, scale: 0 }); return T('Take out'); }, '⊘ ' + T('layer'), can, off]);
      }
      if (n && netView() && /^I\d/.test(n.id)) body.push([() => { openInput(); return ' '; }, '✎ ' + T('Change what goes in'), !!inputKind(), T('Write your own words for the model')]);
      if (S.edits.length || S.nodes.has('P.compare')) body.push([() => { intervene({ clear: true }); for (const q of phys.values()) q.torn = false; }, '⟲ ' + T('Clear interventions'), true, T('Undo every change')]);
      if (inside.on) body.push([() => { close(); popOut(); }, '⟵ ' + T('Step out'), true]); else if (hall.on && l != null) body.push([() => { close(); goInside(l); }, '⟶ ' + T('Walk in'), true, T('Stand inside this layer')]);
      body.push([close, '✕ ' + T('Close'), true]); if (S.session && !inLobby()) body.push([() => goHome(), '⟵ ' + T('Home'), true]);
    }
    if (tab === 'pick') pickItems(body);
    if (tab === 'rooms') vrRooms(body);
    if (tab === 'tools') {
      for (const [k, l] of [['settings', 'Settings'], ['actions', 'Actions'], ['models', 'Models'], ['saved', 'Saved'], ['lang', 'Language']]) body.push([() => { S.vtab = k; S.toolPage = 0; return T(l); }, '▸ ' + T(l), true]);
      body.push([() => { startPlacing(); setTimeout(() => { S.menuOpen = false; S.menuDirty = true; }, 350); return T('Point at a floor or table and press select'); }, T('Place here'), true]);
      body.push([() => { store.set('modeldive.theme', S.lightTheme ? 'dark' : 'light'); applyTheme(); return T('Theme') + ': ' + T(S.lightTheme ? 'light' : 'dark'); }, S.lightTheme ? '◐ ' + T('Theme') + ': ' + T('dark') : '☀ ' + T('Theme') + ': ' + T('light'), true]);
    }
    // Every command is within reach: what can be done now, a page at a time; how it feels, on its own page.
    if (tab === 'tools' || tab === 'settings') {
      const own = (l) => COMFORT.some((s) => l.startsWith(s)), all = commands().filter(([l, , on]) => on && own(l) === (tab === 'settings')), per = tab === 'settings' ? 14 : 8, pages = Math.max(1, Math.ceil(all.length / per)); S.toolPage = (S.toolPage || 0) % pages;
      for (const [l, f, on] of all.slice(S.toolPage * per, (S.toolPage + 1) * per)) body.push([f, T(l.replace(/: .*/, '')) + (l.includes(': ') ? ': ' + T(l.split(': ')[1]) : ''), on]);
      if (pages > 1) body.push([() => { S.toolPage++; return ' '; }, T('Next') + ' ⟶  ' + (S.toolPage + 1) + ' / ' + pages, true]);
    }
    if (tab === 'actions') for (const a of (S.state.actions || []).filter((a) => !(a.params || []).some((p) => p.required && p.name !== 'prompt')).slice(0, 15)) body.push([() => call(a.name, a.name === (promptAction() || {}).name && S.lastPrompt ? { prompt: S.lastPrompt } : {}), a.label, true]);
    if (tab === 'models') {
      body.push([addLive, T('Add the open model'), !!S.state.model]);
      body.push([() => modelCall('run', S.lastPrompt ? { prompt: S.lastPrompt } : {}), T('Run all'), liveModels().length > 0]);
      for (const m of liveModels().slice(0, 4)) {
        body.push([() => modelCall('run', { id: m.id, ...(S.lastPrompt ? { prompt: S.lastPrompt } : {}) }), '▶ ' + modelLine(m).slice(0, 44), !/refused|failed/.test(m.status)]);
        body.push([() => modelCall('pause', { id: m.id, on: m.status !== 'paused' }), (m.status === 'paused' ? T('Resume') : T('Pause')) + ' · ' + m.name, /running|paused/.test(m.status)]);
        body.push([() => modelCall('unload', { id: m.id }), T('Unload') + ' · ' + m.name, true]);
      }
    }
    if (tab === 'only') {
      body.push([() => { onlyPart(null); return T('all'); }, (S.isolate ? '○ ' : '◉ ') + T('Show all'), true]);
      for (const [k, g] of partKinds()) body.push([() => { onlyPart(k); return g.name; }, (S.only === k && S.isolate ? '◉ ' : '○ ') + g.name + ' · ' + g.ids.length, true]);
    }
    if (tab === 'lang') {
      const all = S.langs || [], pages = Math.max(1, Math.ceil(all.length / 14)); S.toolPage = (S.toolPage || 0) % pages;
      for (const [code, name] of all.slice(S.toolPage * 14, S.toolPage * 14 + 14)) body.push([() => { ask('settings.set', { key: 'language', value: code }, (r, err) => { if (err) toast(err); else loadWords(code); }); return name; }, (code === S.lang ? '◉ ' : '○ ') + name, true]);
      if (pages > 1) body.push([() => { S.toolPage++; return ' '; }, T('Next') + ' ⟶  ' + (S.toolPage + 1) + ' / ' + pages, true]);
    }
    if (tab === 'saved') {
      for (const r of S.rooms.slice(0, 8)) body.push([() => { loadRoom(r.name); return TF('Opening {}', r.name); }, (r.name === S.room ? '◉ ' : '▣ ') + r.name, true]);
      body.push([() => { saveRoom(newRoomName()); return T('Saved') + ': ' + S.room; }, '＋ ' + T('Save room'), true]);
      for (const b of saved('modeldive.bookmarks').slice(0, 5)) body.push([() => openBookmark(b), '★ ' + b.name, true]);
      for (const l of saved('modeldive.layouts').slice(0, 5)) body.push([() => openLayout(l), '▦ ' + l.name, true]);
    }
    return { items, body, tab };
  }
  // The question answered again after a change: what it said before, and what it says now.
  function outcome() {
    const cmp = S.nodes.get('P.compare'); if (!cmp || !cmp.d) return null; const said = cmp.d.split(' · ');
    const find = (k) => { const l = said.find((x) => x.startsWith(T(k)) || x.startsWith(k)); return l ? l.replace(/^[^:：]*[:：]\s*/, '').trim() : ''; };
    return { was: find('before:'), is: find('after:') };
  }
  function paintChange(c, W, wrap, ink) {
    const y = 474, o = S.state.busy ? null : outcome(), x = 28, w = W - 56, mut = S.lightTheme ? '#475569' : '#a9bbd2';
    c.fillStyle = S.lightTheme ? 'rgba(201,106,0,0.10)' : 'rgba(255,176,64,0.12)'; c.beginPath(); c.roundRect(14, y, W - 28, 206, 18); c.fill();
    wrap(T('What changed'), '700 28px system-ui, sans-serif', S.lightTheme ? '#b35c00' : '#ffb040', x, y + 26, w, 30, 1);
    if (!o) { wrap(T('Running') + '…', '500 28px system-ui, sans-serif', ink, x, y + 76, w, 34, 1); return y - 6; }
    wrap(T('before:') + ' ' + o.was, '500 25px system-ui, sans-serif', mut, x, y + 64, w, 30, 2);
    if (o.was === o.is) wrap(T('Nothing changed'), '700 30px system-ui, sans-serif', ink, x, y + 140, w, 34, 1); else wrap(T('after:') + ' ' + o.is, '600 27px system-ui, sans-serif', S.lightTheme ? '#c2410c' : '#ff9d5c', x, y + 130, w, 32, 2);
    return y - 6;
  }
  // The card may be closed by the time the answer is there: it is said in a line as well.
  function tellChange() {
    if (!S.tell) return; if (S.state.busy) { S.tell.busy = true; return; } const o = outcome(); if (performance.now() - S.tell.at > 60000) { S.tell = null; return; }
    if (!o || !o.is || !S.tell.busy && performance.now() - S.tell.at < 2500) return; S.tell = null; S.menuDirty = true;
    if (!(S.menuOpen && S.vtab === 'part')) toast(T('What changed') + ': ' + (o.was === o.is ? T('Nothing changed') : '“' + o.is.slice(0, 90) + '”'), 7000);
  }
  function menuTexture() {
    if (!S.menuDirty && menuTexture.done) return menuTex;
    S.menuDirty = false; menuTexture.done = true; S.lastMenuPaint = performance.now();
    const c = mctx, W = 1024, H = 768;
    const rr = (x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
    c.save();
    c.setTransform(mcanvas.width / W, 0, 0, mcanvas.height / H, 0, 0);
    c.clearRect(0, 0, W, H);
    c.fillStyle = S.lightTheme ? 'rgba(246,248,250,0.98)' : 'rgba(20,32,54,0.985)'; rr(0, 0, W, H, 32); c.fill();
    c.strokeStyle = S.lightTheme ? 'rgba(15,23,42,0.14)' : 'rgba(86,204,255,0.95)'; c.lineWidth = 6; rr(2, 2, W - 4, H - 4, 30); c.stroke();
    // Words that mix Arabic with numbers and Latin names keep their order.
    c.direction = document.documentElement.dir === 'rtl' ? 'rtl' : 'ltr'; c.textAlign = 'left'; c.textBaseline = 'middle';
    menuButtons = [];
    const own = S.vtab === 'ask' ? paintAsk : S.vtab === 'page' ? paintPage : cardsOn() ? paintCards : null, board = S.vtab === 'learn' || S.vtab === 'maths', shelf = !!own || board || shelfOn(), { items, body, tab } = shelf ? { items: [], body: [], tab: 'pick' } : menuItems(); if (own) own(c, W, H, rr); else if (board) paintBoard(c, W, H, rr); else if (shelf) paintShelf(c, W, H, rr);
    const tabGap = 8, tabW = Math.floor((W - 40 - (items.length - 1) * tabGap) / items.length);
    items.forEach(([id, l], i) => {
      const x = 20 + i * (tabW + tabGap), r = [x, 20, tabW, 64];
      const active = tab === id.slice(4) || (id === 'tab:tools' && /actions|models|saved|settings|lang/.test(tab));
      const hovered = S.menuHover === menuButtons.length;
      c.fillStyle = active ? '#38bdf8' : hovered ? 'rgba(56,189,248,0.28)' : (S.lightTheme ? '#e2e8f0' : 'rgba(255,255,255,0.08)');
      rr(...r, 16); c.fill();
      if (hovered && !active) { c.strokeStyle = '#38bdf8'; c.lineWidth = 3; rr(...r, 16); c.stroke(); }
      c.fillStyle = active ? '#06101c' : (S.lightTheme ? '#0f172a' : '#e6edf3');
      c.font = (active ? '700 ' : '600 ') + '28px system-ui, sans-serif';
      c.fillText(String(l).slice(0, 18), x + 16, 52, tabW - 32);
      menuButtons.push({ r, id });
    });
    let cardTop = 112, cardFoot = 690;
    if (tab === 'part') {
      // What it is, what it is for, and everything known about it, in lines you can read.
      const n = S.nodes.get(S.cardOf), t = (n && n.t) || {}, wrap = (text, font, col, x, y, w, lh, most) => { c.font = font; c.fillStyle = col; let row = '', k = 0; for (const q of String(text).split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > w) { if (k + 1 >= most) { row += ' …'; break; } c.fillText(row, x, y + k++ * lh); row = q; } else row = row ? row + ' ' + q : q; } if (row) c.fillText(row, x, y + k++ * lh); return y + k * lh; };
      const what = n ? plainly(n) : '';
      const where = [t.layer != null ? T('layer') + ' ' + t.layer : '', t.head != null ? T('head') + ' ' + t.head : ''].filter(Boolean).join(' · '), facts = n ? String(n.d || '').split(/\n| · /).map((x) => x.trim()).filter((x) => x && x !== n.l && !/^(min|max|mean|σ|near zero|outlier|QK|OV|same token|hidden size|residual norm|KV cache)\b/.test(x) && x !== where && !partTitle(n).includes(x)) : [], ink = S.lightTheme ? '#0f172a' : '#f0f6fc', told = S.edits.length > 0 || S.nodes.has('P.compare'), chart = !told && n && n.v && n.v.length > 8 && n.k !== 'head' && rich.kind !== 'data';
      const tw = chart ? 620 : W - 56; let y = wrap(n ? (n.k === 'point' && n.d ? rowText(n.d) : partTitle(n)) : '', '700 38px system-ui, sans-serif', ink, 28, 44, tw, 44, 2); if (where && !partTitle(n).includes(where)) y = wrap(where, '600 24px system-ui, sans-serif', '#8ea3bd', 28, y - 4, tw, 30, 1);
      if (what) y = wrap(what, '500 27px system-ui, sans-serif', S.lightTheme ? '#1d4ed8' : '#8fd0ff', 28, y + 4, tw, 33, 2) + 4;
      if (n && n.k !== 'point' && !told) for (const f of facts.slice(0, 6)) { if (y > 262) break; c.fillStyle = '#5fd6a8'; c.beginPath(); c.arc(36, y + 1, 4.5, 0, TAU); c.fill(); y = wrap(f, '500 24px system-ui, sans-serif', S.lightTheme ? '#334155' : '#cdd8e6', 52, y, tw - 24, 29, 1); }
      if (chart) paintChart(c, n, 670, 26, 326, 230, false); cardTop = Math.max(chart ? 268 : 120, Math.min(300, y + 8)); if (told) cardFoot = paintChange(c, W, wrap, ink); c.textBaseline = 'middle'; c.textAlign = 'left';
    }
    if (tab === 'draw' || tab === 'nums') {
      paintInput(c, W, H, tab);
    } else if (tab === 'keys') {
      paintKeyboard(c, W, H);
    } else if (tab === 'inspect') {
      const n = S.nodes.get(S.selected);
      if (n) paintChart(c, n, 20, 110, W - 40, H - 170, true);
      else { c.fillStyle = '#8b949e'; c.font = '28px system-ui, sans-serif'; c.fillText(T('Point at a layer, head or token and press select'), 30, 300); }
    } else {
      body.slice(0, 15).forEach(([f, l, on, hint0], i) => {
        const hint = cardFoot < 690 ? '' : hint0;
        const col = i % 3, row = Math.floor(i / 3), big = tab === 'quick' || tab === 'part', rows = Math.ceil(Math.min(15, body.length) / 3), rh = Math.min(184, 566 / rows), r = tab === 'part' || (tab === 'pick' && body.some((x) => x[3])) ? (() => { const rn = Math.ceil(body.length / 2), ph = Math.min(118, (cardFoot - cardTop) / rn); return [20 + (i % 2) * 498, cardTop + Math.floor(i / 2) * ph, 486, ph - 12]; })() : big ? [20 + col * 332, 112 + row * rh, 316, rh - 16] : [20 + col * 332, 108 + row * 116, 316, 98];
        const idx = menuButtons.length;
        const primary = tab === 'quick' && i === 0;
        const flashed = S.menuFlash && S.menuFlash.i === idx && (performance.now() - S.menuFlash.at < 450);
        const hovered = on !== false && S.menuHover === idx;
        c.fillStyle = on === false ? 'rgba(255,255,255,0.03)' : flashed ? '#34d399' : primary ? (hovered ? '#7dd3fc' : '#38bdf8') : hovered ? 'rgba(56,189,248,0.42)' : (S.lightTheme ? '#ffffff' : 'rgba(120,170,235,0.20)');
        rr(...r, 18); c.fill();
        if (flashed) { c.strokeStyle = '#a7f3d0'; c.lineWidth = 4; rr(...r, 18); c.stroke(); }
        else if (hovered) { c.strokeStyle = '#7dd3fc'; c.lineWidth = 3.5; rr(...r, 18); c.stroke(); }
        else if (on !== false && !primary) { c.strokeStyle = 'rgba(150,195,245,0.55)'; c.lineWidth = 2.5; rr(...r, 18); c.stroke(); }
        c.fillStyle = on === false ? '#6e7681' : (primary || flashed) ? '#06101c' : (S.lightTheme ? '#0f172a' : '#f0f6fc');
        c.font = (primary || hovered || flashed ? '700 ' : '600 ') + (big ? '34px' : '26px') + ' system-ui, sans-serif';
        // A hint too long for one line takes two; squeezed into one it could not be read.
        const lines = []; if (hint) { c.font = '500 21px system-ui, sans-serif'; let row = ''; for (const q of String(hint).split(/\s+/)) { if (row && c.measureText(row + ' ' + q).width > r[2] - 32) { lines.push(row); row = q; } else row = row ? row + ' ' + q : q; } lines.push(row); if (lines.length > 2) { lines.length = 2; lines[1] += ' …'; } c.font = (hovered || flashed ? '700 ' : '600 ') + '27px system-ui, sans-serif'; }
        let name = String(l); if (hint) { while (name.length > 8 && c.measureText(name).width > r[2] - 32) name = name.slice(0, -2).trimEnd() + '…'; } else name = name.slice(0, 34);
        c.fillText(name, r[0] + 18, r[1] + r[3] * (lines.length > 1 ? 0.24 : hint ? 0.34 : 0.5), r[2] - 32);
        if (hint) { c.font = '500 21px system-ui, sans-serif'; c.fillStyle = flashed ? '#06101c' : S.lightTheme ? '#475569' : '#a9bbd2'; lines.forEach((q, k) => c.fillText(q, r[0] + 18, r[1] + r[3] * (lines.length > 1 ? 0.54 + k * 0.25 : 0.72), r[2] - 32)); }
        menuButtons.push({ r, f: on === false ? null : f, label: String(l) });
      });
      if (tab === 'actions' && S.results.length) { c.fillStyle = '#8b949e'; c.font = '22px system-ui, sans-serif'; c.fillText(S.results[0].name.replace(/^view\./, '') + ': ' + S.results[0].text.slice(0, 60), 24, H - 56); }
    }
    if (!shelf) { c.fillStyle = S.lightTheme ? 'rgba(15,23,42,0.35)' : 'rgba(150,195,245,0.6)'; rr(W / 2 - 90, H - 17, 180, 7, 4); c.fill(); }
    // Live animated progress / loading bar + status banner right inside the VR menu
    const isBusy = !!(S.pendingCalls > 0 || (S.state && S.state.busy) || !S.connected);
    const statusLive = S.menuStatus && (performance.now() - S.menuStatus.at < 3500);
    if (!shelf && (isBusy || statusLive)) {
      const bx = 20, by = H - 78, bw = W - 40, bh = 44;
      c.fillStyle = isBusy ? 'rgba(56,189,248,0.16)' : 'rgba(52,211,153,0.18)';
      rr(bx, by, bw, bh, 12); c.fill();
      const msg = isBusy
        ? (S.state && S.state.busy ? '● ' + TF('Thinking: {} tokens, {} layers', hall.ang.size, hall.layers) : (statusLive ? '⟳ ' + S.menuStatus.text : '⟳ ' + T('Loading…')))
        : '✓ ' + S.menuStatus.text;
      c.fillStyle = isBusy ? '#7dd3fc' : '#6ee7b7';
      c.font = '700 20px system-ui, sans-serif';
      c.fillText(msg, bx + 16, by + (isBusy ? 16 : 22), bw - 32);
      if (isBusy) {
        // Animated glowing progress bar track + gliding cyan-indigo indicator
        const tx = bx + 16, ty = by + 31, tw = bw - 32, th = 7;
        c.fillStyle = 'rgba(255,255,255,0.10)'; rr(tx, ty, tw, th, 4); c.fill();
        const prog = (performance.now() % 1400) / 1400;
        const barW = Math.max(tw * 0.28, (S.state && S.state.busy && hall.ang.size > 0) ? Math.min(tw, tw * (0.2 + (hall.ang.size % 64) / 64 * 0.8)) : tw * 0.32);
        const barX = tx + (tw - barW) * (0.5 - 0.5 * Math.cos(prog * TAU));
        const grad = c.createLinearGradient(barX, ty, barX + barW, ty);
        grad.addColorStop(0, '#38bdf8'); grad.addColorStop(1, '#818cf8');
        c.fillStyle = grad; rr(barX, ty, barW, th, 4); c.fill();
      }
    }
    c.restore();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, menuTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, mcanvas);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return menuTex;
  }
  // Round four: an in-VR keyboard (point and select each key) with preset prompts; Run sends
  // the typed prompt through the view's run action.
  const KEY_ROWS = ['1234567890', 'qwertyuiop', "asdfghjkl'", 'zxcvbnm,.?'];
  function typeKey(k) {
    if (k === 'space') S.typed += ' ';
    else if (k === 'back') S.typed = S.typed.slice(0, -1);
    else if (k === 'shift') S.shift = !S.shift;
    else if (k === 'clear') S.typed = '';
    else if (k === 'run') { if (S.vtab === 'ask') askNow(S.typed); else if (S.typed.trim()) runPrompt(S.typed.trim()); }
    else { S.typed += S.shift ? k.toUpperCase() : k; S.shift = false; }
    if (S.vtab === 'ask' && k !== 'run') asking.typed = S.typed; S.menuDirty = true;
  }
  function paintKeyboard(c, W, H) {
    const rr = (x, y, w, h, r) => { c.beginPath(); if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); };
    c.fillStyle = S.lightTheme ? '#ffffff' : 'rgba(6,12,22,0.92)'; rr(20, 102, W - 40, 56, 14); c.fill();
    c.strokeStyle = 'rgba(56,189,248,0.45)'; c.lineWidth = 2; rr(20, 102, W - 40, 56, 14); c.stroke();
    c.fillStyle = S.lightTheme ? '#1f2328' : '#f0f6fc'; c.font = '600 28px system-ui, sans-serif';
    c.fillText((S.typed || '').slice(-48) + '▏', 36, 130, W - 72);
    const kw = 88, kh = 54;
    const drawKey = (r, label, accent, fn) => {
      const idx = menuButtons.length;
      const flashed = S.menuFlash && S.menuFlash.i === idx && (performance.now() - S.menuFlash.at < 350);
      const hovered = S.menuHover === idx;
      c.fillStyle = flashed ? '#34d399' : accent ? (hovered ? '#7dd3fc' : '#38bdf8') : hovered ? 'rgba(56,189,248,0.32)' : 'rgba(255,255,255,0.09)';
      rr(...r, 12); c.fill();
      if (hovered || flashed) { c.strokeStyle = flashed ? '#a7f3d0' : '#7dd3fc'; c.lineWidth = 3; rr(...r, 12); c.stroke(); }
      c.fillStyle = (accent || flashed) ? '#06101c' : '#f0f6fc';
      c.font = (accent || hovered ? '700 ' : '600 ') + (label.length > 4 ? '21px' : '27px') + ' system-ui, sans-serif';
      c.fillText(label, r[0] + (label.length === 1 ? 34 : 14), r[1] + r[3] / 2, r[2] - 20);
      menuButtons.push({ r, f: fn, label });
    };
    KEY_ROWS.forEach((row, ri) => {
      [...row].forEach((ch, i) => {
        const r = [20 + ri * 24 + i * (kw + 4), 168 + ri * (kh + 6), kw, kh];
        drawKey(r, S.shift ? ch.toUpperCase() : ch, false, () => typeKey(ch));
      });
    });
    const y = 168 + 4 * (kh + 6);
    [['shift', '⇧', 112], ['space', T('space'), 356], ['back', '⌫', 112], ['clear', T('Clear'), 150], ['run', '▶ ' + T('Run'), 218]].forEach(([k, l, w], i, all) => {
      const x = 20 + all.slice(0, i).reduce((a, b) => a + b[2] + 6, 0), r = [x, y, w, kh];
      drawKey(r, l, k === 'run', () => typeKey(k));
    });
    if (S.vtab !== 'ask') (rich.kind === 'life' ? ['ATGGCTAGCAAGGGCGAGGAACTGTTCACC', 'ATGGTGCACCTGACTCCTGAGGAGAAGTCT', 'GCGCTATAAAAGGCGCCATGGCTAGCTAA', 'ATGCGTAGCGAATTCTTGCAACGGATCCTT'] : netView() ? ['what a wonderful day', 'the cat sat on the mat', 'good morning', 'I do not like this'] : S.source === 'Tokenization space' ? ['unbelievable tokenization', 'مرحبا بالعالم', 'x = 3.14159', 'The cat sat on the mat'] : PRESETS).slice(0, 4).forEach((p, i) => {
      const r = [20 + (i % 2) * 496, y + kh + 10 + Math.floor(i / 2) * 52, 488, 44];
      drawKey(r, '▶ ' + p.slice(0, 34), false, () => { S.typed = p; runPrompt(p); return T('Starting the live run…'); });
    });
  }
  function menuQuad() { return menuPose || { c: [0, 1.05, -1.12], u: [0.46, 0, 0], v: [0, 0.30, -0.17] }; }
  function placeMenu(frame) {
    // Pro VR cockpit dashboard: sits comfortably lower down and tilted 30° up toward your eyes
    // so the 3-D model stays completely unobstructed straight ahead while you point & click.
    if (!menuPose || !S.menuFixed) {
      const head = frame.getViewerPose(S.refSpace); if (!head) return;
      const hm = head.transform.matrix;
      const fw = [-hm[8], 0, -hm[10]], fl = len(fw) || 1;
      const fx = fw[0] / fl, fz = fw[2] / fl;
      const rx = -fz, rz = fx;
      const near = /hands/.test(S.inputs || ''), big = boardOn(), D = near ? 0.52 : big ? 1.05 : 0.95, W2 = near ? (big ? 0.3 : 0.25) : big ? 0.56 : 0.37;
      if (!big && menuAt.menu && S.lastHeadPose) { putMenu(menuAt.menu, W2); S.menuFixed = true; return; }
      const tilt = big ? 0.2 : 0.6;
      const st = Math.sin(tilt), ct = Math.cos(tilt);
      const c = [hm[12] + fx * D, Math.max(0.6, hm[13] - (near ? (big ? 0.2 : 0.26) : big ? 0.16 : 0.48)), hm[14] + fz * D];
      menuPose = {
        c,
        u: [rx * W2, 0, rz * W2],
        v: [fx * st * W2 * 0.75, ct * W2 * 0.75, fz * st * W2 * 0.75],
      };
      S.menuFixed = true;
    }
  }
  function pickMenu(o, d) {
    if (!S.menuOpen || !menuPose) return null;
    const q = menuPose;
    const nrm = [q.u[1] * q.v[2] - q.u[2] * q.v[1], q.u[2] * q.v[0] - q.u[0] * q.v[2], q.u[0] * q.v[1] - q.u[1] * q.v[0]];
    const den = dot(nrm, d); if (Math.abs(den) < 1e-9) return null;
    const t = dot(nrm, sub(q.c, o)) / den; if (t < 0) return null;
    const p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const rel = sub(p, q.c);
    const a = dot(rel, q.u) / dot(q.u, q.u), b = dot(rel, q.v) / dot(q.v, q.v);
    if (Math.abs(a) > 1 || Math.abs(b) > 1) return null;
    const px = (a + 1) / 2 * 1024, py = (1 - b) / 2 * 768;
    const i = menuButtons.findIndex((m) => px >= m.r[0] && px <= m.r[0] + m.r[2] && py >= m.r[1] && py <= m.r[1] + m.r[3]);
    return { menu: i, t, p, px, py };
  }
  function menuPress(i, src) {
    const now = performance.now();
    if (now - (S.lastMenuPressAt || 0) < 60) return;
    const m = menuButtons[i];
    if (!m) return;
    S.lastMenuPressAt = now;
    S.menuFlash = { i, at: now };
    if (src) haptic(src, 0.55);
    try {
      if (m.id === 'tab:home') homeAsk();
      else if (m.id) {
        S.vtab = m.id.slice(4); cards.page = 0; if (S.vtab === 'ask') openAsk();
        const tab = menuItems().items.find((x) => x[0] === m.id);
        S.menuStatus = { text: tab ? tab[1] : S.vtab, at: now };
      } else if (m.f) {
        const msg = m.f();
        S.menuStatus = { text: typeof msg === 'string' ? msg : (m.label || T('Done')), at: now };
      }
    } catch (err) {
      S.menuStatus = { text: T('Error') + ': ' + (err && err.message ? err.message : err), at: now };
    }
    S.menuDirty = true;
    setTimeout(() => { S.menuDirty = true; }, 480);
  }
  // A fingertip that goes through the menu's face presses what it touches.
  const pokes = new WeakMap();
  function pokeMenu(frame) {
    if (!S.menuOpen || !menuPose || !frame.getJointPose) return;
    for (const src of frame.session.inputSources) {
      const j = src.hand && src.hand.get('index-finger-tip'), p = j && frame.getJointPose(j, S.refSpace); if (!p) continue;
      const t = p.transform.position, n = norm(cross(menuPose.u, menuPose.v)), d = dot(n, sub([t.x, t.y, t.z], menuPose.c)), was = pokes.get(src);
      pokes.set(src, d);
      if (was == null || !(was > 0.004 && d <= 0.004 && d > -0.06)) continue;
      const hit = pickMenu([t.x + n[0] * 0.1, t.y + n[1] * 0.1, t.z + n[2] * 0.1], n.map((x) => -x));
      if (hit && hit.menu >= 0) menuPress(hit.menu, src);
    }
  }
  function toggleMenu() {
    const card = S.menuOpen && S.vtab === 'part'; S.menuOpen = card || !S.menuOpen; if (S.vtab === 'part') S.vtab = 'quick';
    S.menuFixed = false; menuPose = null; S.menuDirty = true;
  }
  // Where the menu and the card stand, from you: angle, height, distance. Moved by hand (the grip,
  // or the trigger on an empty spot of it), the next one opens in the same place.
  const menuAt = { part: null, menu: null }, menuKind = () => (S.vtab === 'part' ? 'part' : 'menu');
  let menuDrag = null; const swipe = { src: null, x: 0, at: 0 };
  function shelfPage(d) { if (cardsOn()) { cards.page = Math.max(0, Math.min(cards.pages - 1, cards.page + d)); S.menuDirty = true; return; } const list = (picks.ready ? picks.list.ready : picks.list.models) || [], pages = Math.max(1, Math.ceil(list.length / 9)); picks.page = Math.max(0, Math.min(pages - 1, picks.page + d)); S.menuDirty = true; }
  function putMenu(k, W2) {
    const h = S.lastHeadPose; if (!h) return; const f = turned(h.fw, -k.a), c = [h.p[0] + f[0] * k.d, h.p[1] + k.y, h.p[2] + f[2] * k.d];
    faceMenu(c, W2);
  }
  function faceMenu(c, W2) {
    const h = S.lastHeadPose, to = norm(sub(h.p, c)), u = norm(cross([0, 1, 0], to)), v = cross(to, u);
    menuPose = { c, u: u.map((x) => x * W2), v: v.map((x) => x * W2 * 0.75) };
  }
  function dragMenu(src, hit) {
    if (S.vtab === 'draw' && hit.px != null) { ink.last = null; if (!ink.used) ink.v.fill(0); if (inkAt(hit.px, hit.py)) { ink.src = src; return true; } }
    if ((shelfOn() || cardsOn()) && S.menuOpen) { swipe.src = src; swipe.x = hit.px; return true; }
    if (boardOn() || !menuPose) return false; menuDrag = { src, t: hit.t, off: sub(menuPose.c, hit.p) }; haptic(src, 0.3); return true; }
  function dragStep(frame) {
    const h = S.lastHeadPose; if (!h) return;
    if (wb.drag) { const q = rayOf(wb.drag.src, frame); if (q && wb.pose && wb.pose.c) { const at = [0, 1, 2].map((i) => q.o[i] + q.d[i] * wb.drag.t + wb.drag.off[i]); wb.pose.c = at; wb.pose.f = norm([h.p[0] - at[0], 0, h.p[2] - at[2]]); } else wb.drag = null; }
    if (!S.menuOpen) { menuDrag = null; ink.src = null; swipe.src = null; return; }
    if (ink.src) { const q = rayOf(ink.src, frame), p = q && pickMenu(q.o, q.d); if (p) inkAt(p.px, p.py); return; }
    if (swipe.src) { const q = rayOf(swipe.src, frame), p = q && pickMenu(q.o, q.d); if (p && Math.abs(p.px - swipe.x) > 150) { shelfPage(p.px < swipe.x ? 1 : -1); swipe.x = p.px; } return; }
    if (S.vtab === 'pick' || cardsOn()) for (const src of frame.session.inputSources) { const a = src.gamepad && src.gamepad.axes, x = a ? (Math.abs(a[2] || 0) > Math.abs(a[3] || 0) ? a[2] : a[3]) || 0 : 0, now = performance.now(); if (Math.abs(x) > 0.6 && now - swipe.at > 380) { swipe.at = now; if (shelfOn() || cardsOn()) shelfPage(Math.sign(x)); else { picks.page = Math.max(0, picks.page + Math.sign(x)); S.menuDirty = true; } haptic(src, 0.3); } }
    // Left far behind, it is no longer read; it only kept the console away.
    if (menuPose && !boardOn() && len(sub(menuPose.c, h.p)) > 3) { S.menuOpen = false; S.vtab = 'quick'; menuDrag = null; return; }
    const g = menuDrag, ray = g && rayOf(g.src, frame); if (!ray || !menuPose) return;
    const c = [0, 1, 2].map((i) => ray.o[i] + ray.d[i] * g.t + g.off[i]), d = sub(c, h.p), far = Math.hypot(d[0], d[2]); if (far < 0.25) return;
    faceMenu(c, len(menuPose.u)); S.menuFixed = true;
    menuAt[menuKind()] = { a: Math.atan2(d[0] * -h.fw[2] + d[2] * h.fw[0], d[0] * h.fw[0] + d[2] * h.fw[2]), y: d[1], d: far };
  }
  function dropMenu(src) {
    if (wb.drag && wb.drag.src === src) { wb.drag = null; return true; }
    if (ink.src === src) { ink.src = null; ink.last = null; askInput({ drawing: [...ink.v].map((v) => Math.round(v * 9)).join('') }); return true; }
    if (swipe.src === src) { swipe.src = null; return true; }
    if (!menuDrag || menuDrag.src !== src) return false; menuDrag = null; return true; }
  // The card of a part: what you can do to it, beside it, turned to you.
  function openCard(n, at) {
    const h = S.lastHeadPose; if (!h) return;
    // Below the eyes and to the side the part is not on, so the part stays in sight; or where you
    // moved the last one.
    const hands = /hands/.test(S.inputs || ''), d = sub(at, h.p), left = d[0] * -h.fw[2] + d[2] * h.fw[0] < 0 ? 1 : -1, was = menuAt.part;
    putMenu(was || { a: left * 0.4, y: hands ? -0.28 : -0.4, d: hands ? 0.56 : 0.95 }, hands ? 0.2 : 0.34); air.v = [0, 0, 0]; dive.v = [0, 0, 0];
    S.play = false; S.cardOf = n.id; S.vtab = 'part'; S.menuOpen = true; S.menuFixed = true; S.menuDirty = true; S.menuHover = -1;
  }

