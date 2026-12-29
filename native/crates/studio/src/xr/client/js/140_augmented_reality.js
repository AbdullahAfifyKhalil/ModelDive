  // ------------------------------------------------------------------------------------------
  // Augmented reality: place the model on a real surface (hit test + reticle), size presets,
  // lock it in the room (anchor, persistent where the browser allows, else saved placement),
  // lock yourself (no locomotion), passthrough dimming, light estimation, floor shadow.

  const ar = { placing: false, surfaces: null, pointer: null, reticle: null, anchor: null, lockModel: false, lockMe: false, dim: 0, floorY: 0, probe: null, features: [] };
  function placeKey() { return (S.state.model || 'none') + '::' + (S.state.view || S.source || 'default'); }
  function savePlacement() {
    if (inside.on && !ar.lockModel) return;   // where one stands inside is no place for the model
    const entry = { pos: [...place.pos], yaw: place.yaw, scale: place.scale, lock: ar.lockModel };
    try {
      const map = JSON.parse(store.get('modeldive.places') || '{}') || {};
      map[placeKey()] = entry;
      store.set('modeldive.places', JSON.stringify(map));
    } catch (_) {}
    store.set('modeldive.place', JSON.stringify(entry));
  }
  function loadPlacement() {
    const ok = (j) => j && Array.isArray(j.pos) && j.pos.length === 3 && j.pos.every(Number.isFinite) && Number.isFinite(j.yaw) && Number.isFinite(j.scale) && j.scale >= 0.05 && j.scale <= 40;
    try {
      const map = JSON.parse(store.get('modeldive.places') || '{}') || {};
      const specific = map[placeKey()];
      if (ok(specific)) {
        place.pos = [...specific.pos]; place.yaw = specific.yaw; place.scale = specific.scale; ar.lockModel = !!specific.lock; return true;
      }
      const j = JSON.parse(store.get('modeldive.place') || 'null');
      if (ok(j)) {
        place.pos = [...j.pos]; place.yaw = j.yaw; place.scale = j.scale; ar.lockModel = !!j.lock; return true;
      }
    } catch (_) {}
    return false;
  }
  function preset(kind) {
    if (ar.lockModel) { toast(T('The model is locked')); return; }
    inside.on = false;
    const r = Math.max(0.3, radius());
    if (kind === 'desk') place.scale = 0.35 / r;
    else if (kind === 'room') place.scale = 2.2 / r;
    else { goInside(0); return; }
    savePlacement(); S.menuDirty = true;
  }
  // Hold the model where it stands: an anchor the headset remembers between visits.
  async function anchorHere() {
    const f = S.frame; if (!S.session || !f || !f.createAnchor) return;
    try {
      const h = place.yaw / 2; ar.anchor = null;
      ar.anchor = await f.createAnchor(new XRRigidTransform({ x: place.pos[0], y: place.pos[1], z: place.pos[2] }, { x: 0, y: Math.sin(h), z: 0, w: Math.cos(h) }), S.refSpace);
      store.del('modeldive.anchor');
      if (ar.anchor.requestPersistentHandle) store.set('modeldive.anchor', await ar.anchor.requestPersistentHandle());
    } catch (_) { /* no anchors here: the saved placement holds it */ }
  }
  function anchorBack(handle, session) { if (handle && session && session.restorePersistentAnchor) return session.restorePersistentAnchor(handle).then((a) => { ar.anchor = a; ar.lockModel = true; return true; }).catch(() => false); return Promise.resolve(false); }
  async function toggleLockModel(frame) {
    ar.lockModel = !ar.lockModel; S.needPlace = false;
    if (ar.lockModel) await anchorHere();
    if (!ar.lockModel) { if (ar.anchor && ar.anchor.delete) ar.anchor.delete(); ar.anchor = null; }
    savePlacement(); S.menuDirty = true;
    toast(ar.lockModel ? T('Model locked in the room') : T('Model unlocked'));
  }
  // Saved rooms: the whole arrangement (placement, locks, dimming, shelf positions, anchor handle,
  // bookmarks, layouts, model, view) as a named room file in the app; autosaved 2 s after a
  // change; the last room loads by itself when this headset reconnects.
  S.rooms = []; S.room = '';
  // The model as seen from where you stand: a space opens the same way anywhere.
  function relPlace() { const h = S.lastHeadPose, a = Math.atan2(h.fw[0], h.fw[2]); return { pos: turned(sub(place.pos, [h.p[0], 0, h.p[2]]), -a), yaw: place.yaw - a }; }
  function placeRel(r) { const h = S.lastHeadPose; if (!h || !r || !Array.isArray(r.pos)) return; const a = Math.atan2(h.fw[0], h.fw[2]), p = turned(r.pos, a); place.pos = [h.p[0] + p[0], p[1], h.p[2] + p[2]]; place.yaw = r.yaw + a; }
  // The next free name: Room 1, Room 2, …
  function newRoomName() { let i = 1; const taken = new Set(S.rooms.map((r) => r.name)); while (taken.has(T('Room') + ' ' + i)) i++; return T('Room') + ' ' + i; }
  function roomJson() {
    alignTrack();
    return { place: { pos: place.pos, yaw: place.yaw, scale: place.scale }, lock_model: ar.lockModel, lock_me: ar.lockMe, dim: ar.dim, anchor: store.get('modeldive.anchor') || null, inside: inside.on ? inside.layer : null,
      shelf: S.shelf.map((it) => ({ key: it.key, title: it.title, off: it.off, scale: it.scale, on: it.on })), model: S.state.model || null, view: S.state.view || null,
      bookmarks: saved('modeldive.bookmarks'), layouts: saved('modeldive.layouts').slice(0, 5), mode: S.mode,
      // Round six: the file to pre-warm, every live model session (where it stands, whether it
      // was running and with which prompt), links between parts of different models, and the two
      // reference points (touched or read off the room marker) the placement is relative to.
      model_path: S.state.model_path || null,
      rel: S.session && S.lastHeadPose ? relPlace() : null, edits: S.edits, prompt: S.lastPrompt || null, console: vcon.on, selected: S.selected,
      sessions: liveModels().map((m) => ({ path: m.path, name: m.name, place: m.place, scale: m.scale, status: m.status, prompt: m.prompt })),
      links: S.links.slice(0, 64), align: ar.align.saved || null };
  }
  function applyRoom(r) {
    if (!r) return;
    if (r.place) { place.pos = r.place.pos; place.yaw = r.place.yaw; place.scale = r.place.scale; }
    ar.lockModel = !!r.lock_model; ar.lockMe = !!r.lock_me; ar.dim = r.dim || 0;
    if (r.anchor) store.set('modeldive.anchor', r.anchor);
    if (S.session) {
      blinkNow(); S.needPlace = false; S.placeUntil = 0; inside.on = false; inside.ride = null; rigMove([0, -rig.pos[1], 0]); vcon.pose = null; if (r.console != null) vcon.on = !!r.console;
      placeRel(r.rel); const lock = ar.lockModel;
      if (lock) anchorBack(r.anchor, S.session).then((ok) => { ar.lockModel = lock; if (!ok) ar.anchor = null; });
      if (r.inside != null) S.roomInside = r.inside;
    }
    if (r.prompt) { S.lastPrompt = r.prompt; store.set('modeldive.prompt', r.prompt); }
    if (r.selected) S.selected = r.selected;
    // Its edits, once its model and view are there.
    const edits = Array.isArray(r.edits) ? r.edits.filter((e) => e && e.layer != null) : [], sameEdits = JSON.stringify(edits) === JSON.stringify(S.edits);
    if (!sameEdits || S.roomInside != null) { let n = 0; const go = () => {
      if (S.room !== r.name || ++n > 60) return;
      if (!((!r.view || S.state.view === r.view) && (!r.model || S.state.model === r.model) && (sameEdits || viewAction('intervene')) && hall.on)) { setTimeout(go, 500); return; }
      if (!sameEdits && sendEdits([{ clear: true }, ...edits])) S.edits = edits;
      if (S.roomInside != null && S.session) { goInside(S.roomInside); S.roomInside = null; }
    }; setTimeout(go, 400); }
    if (r.bookmarks) store.set('modeldive.bookmarks', JSON.stringify(r.bookmarks));
    S.links = Array.isArray(r.links) ? r.links.filter((l) => l && l.a && l.b) : []; saveLinks();
    ar.align.saved = r.align || null;
    // No persistent anchor came back: ask to re-align (marker or two touched points).
    if (ar.align.saved && S.mode === 'immersive-ar' && !ar.anchor) setTimeout(() => { if (!ar.anchor) startAlign(ar.camera ? 'marker' : 'touch'); }, 1500);
    if (r.view && r.view !== S.state.view) send({ t: 'open', id: 'room' + Date.now(), view: r.view });
    savePlacement(); S.menuDirty = true; panelsUi();
    toast(T('Room') + ': ' + r.name);
  }
  function saveRoom(name) {
    name = name || S.room; if (!name) return;
    S.room = name; store.set('modeldive.room', name);
    const room = roomJson(); S.roomOf = roomPlace(room);
    send({ t: 'room_save', name, room });
  }
  function loadRoom(name) { S.room = name; store.set('modeldive.room', name); send({ t: 'room_load', name }); }
  // Saved by itself two seconds after a change, while you are in the place it was made of:
  // walking into another world must not turn a saved desk into that world.
  let roomTimer = null, roomKey = '';
  const roomPlace = (r) => (r.model || '') + '|' + (r.view || '');
  function autosaveRoom() {
    if (!S.room || roomTimer) return;
    const now = roomJson(); if (S.roomOf == null || roomPlace(now) !== S.roomOf || JSON.stringify(now) === roomKey) return;
    const name = S.room; roomTimer = setTimeout(() => { roomTimer = null; const r = roomJson(); if (S.room !== name || roomPlace(r) !== S.roomOf) return; roomKey = JSON.stringify(r); saveRoom(); }, 2000);
  }

