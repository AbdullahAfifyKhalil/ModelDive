  // ------------------------------------------------------------------------------------------
  // Connection

  function send(m) {
    if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(m));
  }

  function deviceName() {
    const ua = navigator.userAgent;
    // Apple Vision Pro says it is a Mac; a Mac has no touch and its Safari no headset.
    const vision = navigator.xr && navigator.maxTouchPoints > 0 && /Macintosh/.test(ua) && /Safari/.test(ua) && !/Chrome|Chromium|Edg/.test(ua);
    const known = [[vision ? /./ : /visionOS|Apple Vision/i, 'Apple Vision Pro'], [/Quest 3S/i, 'Meta Quest 3S'], [/Quest 3/i, 'Meta Quest 3'], [/Quest Pro/i, 'Meta Quest Pro'], [/Quest 2/i, 'Meta Quest 2'], [/OculusBrowser|Quest/i, 'Meta Quest'], [/Pico/i, 'Pico'], [/Vive|Wave/i, 'HTC VIVE'], [/Magic ?Leap/i, 'Magic Leap'], [/Android XR|Moohan/i, 'Android XR'], [/iPhone/i, 'iPhone'], [/iPad/i, 'iPad'], [/Android/i, 'Android'], [/Mac OS X/i, 'Mac browser'], [/Windows/i, 'Windows browser'], [/Linux/i, 'Linux browser']];
    for (const [re, name] of known) if (re.test(ua)) return name;
    return 'Browser';
  }

  function showPairing(show) {
    $('pairing').hidden = !show;
    document.body.classList.toggle('pairing-mode', !!show);
    if (show) setTimeout(() => { try { $('code').focus(); } catch (_) {} }, 50);
  }

  let pairBusy = false;
  async function pair(body) {
    if (pairBusy) return;
    const e = $('pair-error');
    e.hidden = true;
    if (body && body.code !== undefined) {
      const clean = String(body.code).replace(/\D/g, '').slice(0, 6);
      $('code').value = clean;
      if (clean.length !== 6) {
        e.textContent = T('Enter all digits of the code shown in ModelDive (Headset view).');
        e.hidden = false;
        showPairing(true);
        return;
      }
      body = { ...body, code: clean };
    }
    pairBusy = true;
    $('pair').disabled = true;
    try {
      const r = await fetch('/pair', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, name: deviceName() }) });
      const j = await r.json();
      if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
      authToken = j.token;
      tokenStore.set(j.token);
      showPairing(false);
      toast(T('Paired') + ': ' + j.device);
      connect();
    } catch (err) {
      e.textContent = T('Pairing failed') + ': ' + err.message;
      e.hidden = false;
      showPairing(true);
      $('code').value = '';
    } finally {
      setTimeout(() => { pairBusy = false; $('pair').disabled = false; }, 1200);
    }
  }

  function connect() {
    if (!authToken) { showPairing(true); setStatus(T('Not paired'), 'bad'); return; }
    // One connection at a time: a retry still waiting, or an older socket, must not open a second.
    clearTimeout(S.retryAt);
    if (S.ws && S.ws.readyState < 2) { S.ws.onclose = S.ws.onmessage = null; try { S.ws.close(); } catch (_) {} }
    setStatus(T('Connecting…'));
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
    S.ws = ws;
    ws.onopen = () => send({ t: 'hello', token: authToken, have: S.seq, epoch: S.epoch || '', agent: navigator.userAgent, mode: S.mode, caps: S.caps });
    S.heard = performance.now();
    ws.onmessage = (ev) => { if (S.ws !== ws) return; S.heard = performance.now(); let m; try { m = JSON.parse(ev.data); } catch (_) { return; } handle(m); };
    ws.onclose = () => {
      if (S.ws !== ws) return;   // a newer connection took over
      if (S.connected && S.session) toast(T('Reconnecting…'));
      S.connected = false;
      showLink();
      if (!authToken) return;
      setStatus(T('Reconnecting…'), 'bad');
      S.retryAt = setTimeout(connect, S.retry);
      S.retry = Math.min(S.retry * 2, 10000);
    };
  }

  // Wi-Fi goes away without saying so (the headset sleeps, or you walk to another room): silence
  // for twelve seconds counts as gone, and coming back connects at once.
  function again() { if (!authToken) return; const old = S.ws; S.retry = 500; if (old) { old.onclose = null; old.onmessage = null; try { old.close(); } catch (_) {} } S.connected = false; connect(); }
  setInterval(() => { if (S.connected && document.visibilityState !== 'hidden' && performance.now() - (S.heard || 0) > 12000) again(); }, 3000);
  for (const [t, e] of [[window, 'online'], [document, 'visibilitychange']]) t.addEventListener(e, () => { if (authToken && document.visibilityState !== 'hidden' && !S.connected && S.ws && S.ws.readyState !== 0) again(); });

  function applyNodes(list, map) { for (const j of list || []) { if (j.k === 'portal' && j.b && !j.x) { j.x = doorFrame(j.b); if (j.a === undefined || j.a > 0.3) j.a = 0.3; } map.set(j.id, j); } }

  function handle(m) {
    if (m.seq != null && m.t !== 'full' && S.seq && m.seq <= S.seq) return;   // had it already
    if (m.seq != null && m.t !== 'full' && m.seq !== S.seq + 1 && S.seq) {
      // A gap: ask for everything again (ordered stream).
      send({ t: 'resync' });
      return;
    }
    switch (m.t) {
      case 'welcome':
        // A visit starts clean: a saved room, with its edits, opens only when it is asked for.
        setTimeout(() => send({ t: 'rooms' }), 300);
        // Left open while the app was updated: this page is an old one.
        if (m.page) { if (!S.page) S.page = m.page; else if (S.page !== m.page) { if (!S.session) { location.reload(); return; } S.stale = true; toast(T('ModelDive was updated: leave VR and enter again'), 12000); } }
        if (m.epoch !== S.epoch) { S.epoch = m.epoch; S.seq = 0; }   // the app was started again: its numbers are new
        // The brain of the entrance is made while the page is still flat: in the headset it would stop the picture.
        if (!brain) setTimeout(() => { if (!brain) try { brain = mind(); } catch (_) {} }, 400);
        S.connected = true; S.retry = 1000; S.me = m.peer; S.link = linkLabel(m.link);
        setStatus(T('Connected') + ' · ' + m.server, 'ok');
        showLink();
        break;
      case 'full':
        keepExhibit(m.scene && m.scene.source); S.nodes = new Map(); S.edges = new Map();
        loadScene(m.scene); S.state = m.state || {}; S.peers = m.peers || [];
        stateChanged();
        break;
      case 'scene':
        keepExhibit(m.scene && m.scene.source); S.nodes = new Map(); S.edges = new Map(); loadScene(m.scene);
        break;
      case 'delta': {
        const d = m.d || {};
        if (d.source !== undefined) keepExhibit(d.source);
        for (const id of d.del || []) S.nodes.delete(id);
        applyNodes(d.upd, S.nodes); applyNodes(d.add, S.nodes);
        for (const id of d.edel || []) S.edges.delete(id);
        applyNodes(d.eset, S.edges);
        if (d.source !== undefined) { S.source = d.source; S.title = d.title; S.timeline = d.timeline || null; S.family = d.family || ''; S.style = d.style || ''; legendUi(); arrived(); }
        if (S.selected && S.nodes.get(S.selected) && !$('info').hidden) describe(S.nodes.get(S.selected));
        S.dirty = true;
        break;
      }
      case 'state': {
        const prevView = S.state && S.state.view;
        const prevBusy = !!(S.state && S.state.busy);
        const mk = JSON.stringify((m.state && m.state.models) || []);
        S.state = m.state || {};
        if (S.state.lang && S.lang && S.state.lang !== S.lang) loadWords(S.state.lang);
        stateChanged();
        if (S.state.view && S.state.view !== prevView) {
          S.menuStatus = { text: TF('Opened {}', roomLabel(S.state.view)), at: performance.now() };
          S.menuDirty = true;
        } else if (!!S.state.busy !== prevBusy) {
          S.menuDirty = true;
        }
        // Live models changed (status, tok/s, text): refresh the Models tab and the VR menu.
        if (mk !== S.modelsKey) { S.modelsKey = mk; S.menuDirty = true; if ((S.tab || 'tools') === 'models' && !(document.activeElement && /INPUT|TEXTAREA/.test(document.activeElement.tagName))) panelsUi(); }
        break;
      }
      case 'peers':
        S.peers = m.peers || [];
        break;
      case 'ping':
        send({ t: 'pong', ts: m.ts });
        break;
      case 'rtt':
        S.rtt = m.ms; showLink();
        break;
      case 'ticket': {
        if (typeof m.url !== 'string' || !m.url.startsWith('/scene.usdz')) break;
        const a = $('quicklook');
        a.href = m.url;
        a.click();
        break;
      }
      case 'result':
        if (askDone(m)) break;
        S.pendingCalls = Math.max(0, S.pendingCalls - 1);
        if (!m.ok && m.error) {
          const em = (m.error.error && m.error.error.message) || m.error.message || m.error.code || 'blocked';
          toast(T('The app said no') + ': ' + em);
          S.menuStatus = { text: T('Error') + ': ' + em, at: performance.now() };
          S.menuDirty = true;
        } else if (m.ok && m.result && S.session && m.name !== 'workspace.set') {
          const sm = summary(m.result);
          if (sm) { S.menuStatus = { text: sm.slice(0, 64), at: performance.now() }; S.menuDirty = true; }
        }
        if (m.name && !/^workspace\.set$|^views\.open$/.test(m.name)) {
          S.results.unshift({ name: m.name, ok: m.ok, text: m.ok ? summary(m.result) : (m.error && ((m.error.error && m.error.error.message) || m.error.message || m.error.code)) || '' });
          S.results = S.results.slice(0, 20);
          panelsUi(); S.menuDirty = true;
        }
        break;
      case 'rooms':
        S.rooms = m.rooms || [];
        if (m.room && (m.op === 'room_load' || m.op === 'room_undo')) { applyRoom(m.room); S.roomOf = roomPlace(m.room); roomKey = JSON.stringify(roomJson()); }
        if (!m.ok && m.error) toast(T('The app said no') + ': ' + m.error);
        panelsUi(); S.menuDirty = true;
        break;
      case 'bye':
        if (m.reason === 'unpaired') { authToken = null; tokenStore.del(); $('pairing').hidden = false; setStatus(T('Not paired'), 'bad'); }
        if (m.message) toast(m.message);
        break;
    }
    if (m.seq != null) S.seq = m.seq;
  }

  function loadScene(sc) {
    sc = sc || {};
    applyNodes(sc.nodes, S.nodes); applyNodes(sc.edges, S.edges);
    S.source = sc.source || ''; S.title = sc.title || ''; S.timeline = sc.timeline || null; S.family = sc.family || ''; S.style = sc.style || '';
    S.dirty = true; legendUi();
    arrived();
  }
  // Another scene stands here now, sent whole or as a change of the one before: take the place in
  // it that belongs to it. (A world that came as a change kept the size of the room before it.)
  function arrived() {
    S.scenes = (S.scenes || 0) + 1;
    hallLayout();
    const rk = S.source + '|' + S.family + '|' + S.style;
    if (S.mode === '2d' && !hall.on && rk !== room.fitKey) { room.fitKey = rk; inside.on = false; fit(); if (world.arrive) { room.kind = roomKind(); roomWalk(null); } }
    // A voice or a painter is not run unasked: say which button builds its world.
    if (S.session && S.source === '3-D world' && S.style !== 'world' && rk !== world.key) setTimeout(() => { if (S.session && !inLobby() && S.source === '3-D world' && S.style !== 'world' && !S.state.busy) toast(T('Build the world') + ': ↻ ' + T('Run'), 9000); }, 2500);
    // In a headset: through a portal you arrive standing in the next room.
    // The 3-D world is a way to walk: one stands at its entrance (on a table, in passthrough).
    if (S.session && rk !== world.key && (world.arrive || (S.mode === 'immersive-vr' && roomKind() === 'world')) && !hall.on) { room.kind = roomKind(); if (room.kind) roomWalk(null); }
    if (rk !== world.key) { world.key = rk; world.arrive = false; S.selected = null; S.hover = null; $('info').hidden = true; }
  }

  function stateChanged() {
    const st = S.state;
    if (st.labels && st.labels !== S.labelMode) labelsSet(st.labels, true);
    // The app's selection is the selection: light the node that stands for it.
    // The part the user chose here stays chosen while it still agrees with the app's selection;
    // otherwise the most specific part that does (a head before a stream joint before a layer).
    let found = null, best = -1;
    const agrees = (t) => (t.layer == null || t.layer === st.layer) && (t.head == null || t.head === st.head) && (t.token == null || t.token === st.token) && (t.unit == null || t.unit === st.unit);
    const mine = S.nodes.get(S.selected);
    if (mine && mine.t && Object.keys(mine.t).length && agrees(mine.t)) found = mine;
    else for (const n of S.nodes.values()) {
      const t = n.t;
      if (!t || !agrees(t)) continue;
      const score = (t.head != null ? 4 : 0) + (t.unit != null ? 4 : 0) + (t.token != null ? 2 : 0) + (t.layer != null ? 1 : 0);
      if (score >= best) { best = score; found = n; }
    }
    if (found && found.id !== S.selected) { S.selected = found.id; if (!$('info').hidden) describe(found); labels.key = ''; S.labelsDirty = true; }
    const sel = $('views');
    const list = st.views || [];
    if (list.length) {
      const key = list.join('|');
      if (sel.dataset.key !== key) {
        sel.dataset.key = key;
        sel.innerHTML = '';
        list.forEach((v, i) => { const o = document.createElement('option'); o.value = v; o.textContent = (st.view_labels && st.view_labels[i]) || T(v); sel.appendChild(o); });
      }
      sel.value = st.view || '';
      sel.hidden = false;
      // The world map: the rooms of the one 3-D world — every view that builds its own scene
      // from real data (the core chain is the Live room; the others are its wings).
      const world = $('world');
      if (world && world.dataset.key !== key) {
        world.dataset.key = key; world.innerHTML = '';
        const head = document.createElement('option'); head.value = ''; head.textContent = '◎ ' + T('Room'); world.appendChild(head);
        for (const v of ROOMS) { const i = list.indexOf(v); if (i < 0) continue; const o = document.createElement('option'); o.value = v; o.textContent = (st.view_labels && st.view_labels[i]) || T(v); world.appendChild(o); }
        world.hidden = true;   // the World map button and the portals replaced this list
        world.onchange = () => { if (world.value) send({ t: 'open', id: 'room' + Date.now(), view: world.value }); };
      }
      if (world) world.value = ROOMS.includes(st.view) ? st.view : '';
    }
    document.title = (S.title || 'ModelDive') + ' · ModelDive';
    applyTheme();
    if (S.detail === 'chosen') S.dirty = true;
    panelsUi(); S.menuDirty = true;
  }

  function linkLabel(k) {
    return { wifi: 'Wi-Fi', ethernet: 'Ethernet', thunderbolt: 'Thunderbolt Bridge', cable: 'Direct cable', usb: 'USB cable', loopback: 'This computer' }[k] || 'Network';
  }

