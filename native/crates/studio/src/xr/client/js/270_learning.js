  // Start here: the app's lessons, drawn by the app and shown on this board; the beam works the
  // sliders and the answers. The board also shows the running equations.
  const learn = { data: null, at: null, step: 0, t: 0, was: 0, play: true, hand: null, answer: -1, img: null, busy: false, page: 0, level: -1, chapter: -1, voice: null, said: '', last: 0, key: '', eq: { on: false, img: null, count: 0, step: 0, title: '' } }, PIC = [20, 98, 984, 600];
  const boardOn = () => shelfOn() || cardsOn() || S.vtab === 'learn' || S.vtab === 'maths' || S.vtab === 'ask' || S.vtab === 'page';
  function openBoard(tab) { S.vtab = tab; S.menuOpen = true; S.menuFixed = false; menuPose = null; S.menuDirty = true; }
  function shutBoard() { hush(); S.menuOpen = false; S.vtab = 'quick'; return ' '; }
  function openLearn() { fetchLessons(); syncLessons(); openBoard('learn'); if (learn.at) goStep(learn.step); else { learn.page = 0; learn.chapter = learn.level = -1; learn.project = null; } }
  // The window and the headset are one reader: what is done here is done there, and the other way round.
  const readIds = () => (store.get('modeldive.lessons') || '').split(',').filter(Boolean);
  function syncLessons(at) {
    if (!S.connected) return; const said = store.get('modeldive.lessonsTold') || '', mine = readIds().filter((i) => !said.split(',').includes(i)), args = {};
    if (mine.length) args.finished = mine.join(','); if (at) args.at = at;
    ask('learn.progress', args, (r, err) => { if (err || !r) return; const all = [...new Set([...readIds(), ...(r.done || [])])].join(','); store.set('modeldive.lessons', all); store.set('modeldive.lessonsTold', (r.done || []).join(',')); learn.place = r.at || ''; learn.projects = r.projects || []; S.menuDirty = true; });
  }
  // Projects are done with the app's own tools; the place in them is the same on both screens.
  function openProject(id) { learn.project = id; ask('learn.progress', { project: id }, (r, err) => { if (err || !r) return; learn.projects = r.projects || []; S.menuDirty = true; }); S.menuDirty = true; }
  // Where to go on: the place left last, on either screen; else the first lesson not done.
  function goOn() { const d = learn.data; if (!d) return null; const read = readIds(), [id, step] = (learn.place || '').split(':'), l = lessonOf(id); if (l && !read.includes(id)) return [l, Math.min(+step || 0, l.steps.length - 1)]; const from = l ? d.lessons.indexOf(l) : 0, n = d.lessons.slice(from).find((q) => !read.includes(q.id)) || d.lessons.find((q) => !read.includes(q.id)); return n ? [n, 0] : null; }
  function openMaths() { learn.eq = { on: true, img: null, count: 0, step: 0, title: '' }; openBoard('maths'); ask('learn.equations', { on: true }, eqTake); }
  async function fetchLessons() { if (learn.data) return; try { const r = await fetch('/lessons.json'); if (r.ok) learn.data = await r.json(); } catch (_) {} if (!learn.data) toast(T('Loading…')); S.menuDirty = true; }
  const lessonOf = (id) => learn.data && learn.data.lessons.find((l) => l.id === id);
  function hush() { learn.talking = false; try { if (window.speechSynthesis) speechSynthesis.cancel(); } catch (_) {} }
  function say(text) { hush(); if (!learn.play || !window.speechSynthesis || typeof SpeechSynthesisUtterance === 'undefined') return; try { const u = new SpeechSynthesisUtterance(text); u.lang = document.documentElement.lang || 'en'; u.rate = 0.98; learn.voice = u; learn.talking = true; speechSynthesis.speak(u); } catch (_) {} }
  function openLesson(id, step = 0) { const l = lessonOf(id); if (!l) return; learn.at = l; goStep(step); }
  function goStep(k) { const l = learn.at; learn.step = Math.max(0, Math.min(l.steps.length - 1, k)); learn.t = 0; learn.was = performance.now(); learn.hand = null; learn.answer = -1; learn.play = true; learn.key = ''; clearTimeout(learn.told); learn.told = setTimeout(() => { if (learn.at === l) syncLessons(l.id + ':' + learn.step); }, 1500); const s = l.steps[learn.step]; if (s.kind === 'scene') say(s.say); else hush(); S.menuDirty = true; }
  function doneLesson(id) { const d = readIds(); if (!d.includes(id)) store.set('modeldive.lessons', [...d, id].join(',')); syncLessons(); }
  // Is a trigger or a pinch held on the board? Then the beam is a hand on the picture.
  const boardHeld = () => !!learn.held;
  async function lessonFrame() {
    const l = learn.at, now = performance.now(); if (!l || learn.busy || now - learn.last < 66) return;
    const s = l.steps[learn.step], cur = S.menuCursor, on = cur && cur[0] >= PIC[0] && cur[0] <= PIC[0] + PIC[2] && cur[1] >= PIC[1] && cur[1] <= PIC[1] + PIC[3], work = s.kind === 'try' || s.kind === 'quiz', down = work && on && boardHeld();
    const q = new URLSearchParams({ id: l.id, step: learn.step, t: learn.t.toFixed(2) }); if (learn.hand) q.set('hand', learn.hand); if (learn.answer >= 0) q.set('answer', learn.answer);
    if (work && on) { q.set('x', ((cur[0] - PIC[0]) / PIC[2]).toFixed(4)); q.set('y', ((cur[1] - PIC[1]) / PIC[3]).toFixed(4)); if (down) q.set('down', '1'); }
    const key = q.toString(); if (key === learn.key) return; learn.key = key; learn.busy = true; learn.last = now;
    try {
      const r = await fetch('/lesson.png?' + key, { headers: { authorization: 'Bearer ' + authToken } });
      if (r.ok) { const im = await createImageBitmap(await r.blob()); if (learn.at === l) { if (learn.img && learn.img.close) learn.img.close(); learn.img = im; if (work && learn.step === +q.get('step')) { learn.hand = r.headers.get('x-hand') || learn.hand; const a = r.headers.get('x-answer'); if (a && +a !== learn.answer) { learn.answer = +a; if (S.primary) haptic(S.primary, 0.4); } } S.menuDirty = true; } }
    } catch (_) {} finally { learn.busy = false; }
  }
  function eqTake(r, err) {
    learn.eq.busy = false; if (err || !r) { learn.eq.err = err; S.menuDirty = true; return; } learn.eq.err = null; if (r.count && (!learn.eq.count || r.step !== learn.eq.step || !learn.eq.t0)) { learn.eq.t0 = performance.now(); learn.eq.done = false; } learn.eq.count = r.count; learn.eq.step = r.step; learn.eq.title = r.title || ''; S.menuDirty = true; if (!r.png) return;
    const b = Uint8Array.from(atob(r.png), (c) => c.charCodeAt(0)); createImageBitmap(new Blob([b], { type: 'image/png' })).then((im) => { if (learn.eq.img && learn.eq.img.close) learn.eq.img.close(); learn.eq.img = im; S.menuDirty = true; }).catch(() => {});
  }
  function boardTick() {
    if (learn.talking && (!S.menuOpen || S.vtab !== 'learn')) hush();   // however the board went away
    if (!S.menuOpen) return; const now = performance.now();
    if (S.vtab === 'maths') { const e = learn.eq, at = e.t0 ? Math.min(1, (now - e.t0) / 7000) : 0; if (!e.busy && now - (e.last || 0) > (e.done ? 900 : 90)) { e.busy = true; e.last = now; e.done = at >= 1 && !!e.count; ask('learn.equations', { at }, eqTake); } return; }
    if (S.vtab !== 'learn' || !learn.at) return; const s = learn.at.steps[learn.step], dt = Math.min(0.2, (now - learn.was) / 1000); learn.was = now; if (learn.play) learn.t += dt;
    if (s.kind === 'scene' && learn.play && learn.t > s.secs && !(window.speechSynthesis && speechSynthesis.speaking && learn.t < s.secs * 2)) { if (learn.step < learn.at.steps.length - 1) goStep(learn.step + 1); }
    lessonFrame();
  }
  function paintBoard(c, W, H, rr) {
    const light = S.lightTheme, ink = light ? '#0f172a' : '#f4f8ff', soft = light ? '#475569' : '#a9bdd6', rtl = document.documentElement.dir === 'rtl';
    const press = (r, text, f, main) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.55)' : main ? '#1d6fb8' : light ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = main || !light ? '#f4f8ff' : ink; c.font = '700 25px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 16); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: text }); };
    const title = (big, small) => { c.textAlign = 'left'; c.fillStyle = ink; c.font = '800 34px system-ui, sans-serif'; c.fillText(big, 218, small ? 38 : 53, 710); if (small) { c.fillStyle = soft; c.font = '500 21px system-ui, sans-serif'; c.fillText(small, 218, 74, 710); } };
    const loading = (text) => { c.fillStyle = soft; c.font = '600 28px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, W / 2, H / 2, W - 120); c.textAlign = 'left'; };
    press([W - 86, 22, 66, 62], '✕', shutBoard);
    if (S.vtab === 'maths') {
      const e = learn.eq; press([20, 22, 180, 62], '⟵ ' + T('Back'), shutBoard); title(T('Equations'), e.title ? e.step + ' / ' + e.count + ' · ' + e.title : T('What is being calculated now, with the real numbers'));
      if (e.img) { c.save(); rr(...PIC, 18); c.clip(); c.drawImage(e.img, ...PIC); c.restore(); } else loading(e.err ? String(e.err) : T('Run something first: its calculation appears here'));
      const go = (step) => { e.busy = true; ask('learn.equations', { step, at: 0 }, eqTake); }; press([20, 706, 240, 54], '⟵ ' + T('Previous'), () => go('back')); press([W / 2 - 130, 706, 260, 54], '↻ ' + T('Run'), () => { e.t0 = 0; e.done = false; runHere(); }); press([W - 260, 706, 240, 54], T('Next') + ' ⟶', () => go('next'), true); return;
    }
    const d = learn.data; if (!d) { press([20, 22, 180, 62], '⟵ ' + T('Back'), shutBoard); title(T('Start here')); loading(T('Loading…')); fetchLessons(); return; }
    const l = learn.at;
    if (l) {
      const s = l.steps[learn.step], last = learn.step === l.steps.length - 1, i = d.lessons.indexOf(l), next = d.lessons[i + 1];
      press([20, 22, 180, 62], '⟵ ' + T('Back'), () => { hush(); learn.at = null; }); title(l.title, d.chapters[l.chapter] + ' · ' + s.name);
      if (learn.img) { c.save(); rr(...PIC, 18); c.clip(); c.drawImage(learn.img, ...PIC); c.restore(); } else loading(T('Loading…'));
      press([20, 706, 210, 54], '⟵ ' + T('Previous'), () => goStep(learn.step - 1));
      // The room where this can be done by hand, with the thing it is about on the stand.
      if (last && l.world) press([240, 706, 200, 54], '▶ ' + T('Try it there'), () => { doneLesson(l.id); hush(); S.menuOpen = false; S.vtab = 'quick'; if (l.run) ask('view.algorithms.select', { id: l.run }); if (S.state.view !== viewOf(l.world)) openRoom(viewOf(l.world)); });
      if (s.kind === 'scene') press([240, 706, 180, 54], learn.play ? '❚❚ ' + T('Pause') : '▶ ' + T('Resume'), () => { learn.play = !learn.play; if (learn.play) say(s.say); else hush(); });
      l.steps.forEach((_, k) => { const n = l.steps.length, x = 610 - (n - 1) * 13 + k * 26; c.fillStyle = k === learn.step ? '#38d6e8' : k < learn.step ? '#2b7f96' : light ? '#cbd5e1' : 'rgba(150,180,220,0.35)'; c.beginPath(); c.arc(x, 733, k === learn.step ? 9 : 6, 0, TAU); c.fill(); });
      press([W - 270, 706, 250, 54], (last ? (next ? T('Next lesson') : T('Done')) : T('Next')) + ' ⟶', () => { if (!last) { goStep(learn.step + 1); return; } doneLesson(l.id); if (next) openLesson(next.id); else learn.at = null; }, true); return;
    }
    press([20, 22, 180, 62], '⟵ ' + T('Back'), () => { if (learn.project) learn.project = null; else if (learn.level === 99) learn.level = -1; else if (learn.chapter >= 0) learn.chapter = -1; else if (learn.level >= 0) learn.level = -1; else shutBoard(); });
    const read = readIds(), cols = ['#38d6e8', '#7db4ff', '#ffb454', '#5fd6a8', '#ff8fb1', '#c77dff'];
    const card = (r, big, small, col, done, f) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = light ? (hot ? '#dbeafe' : '#ffffff') : hot ? 'rgba(52,88,140,0.98)' : 'rgba(36,54,88,0.96)'; rr(...r, 18); c.fill(); c.strokeStyle = hot ? '#ffffff' : col; c.globalAlpha = hot ? 1 : 0.7; c.lineWidth = hot ? 5 : 2.5; rr(...r, 18); c.stroke(); c.globalAlpha = 1; c.textAlign = rtl ? 'right' : 'left'; const x = rtl ? r[0] + r[2] - 18 : r[0] + 18; c.fillStyle = ink; c.font = '700 25px system-ui, sans-serif'; const L = ['']; for (const q of String(big).split(/\s+/)) { const z = L[L.length - 1]; if (z && c.measureText(z + ' ' + q).width > r[2] - 36) L.push(q); else L[L.length - 1] = z ? z + ' ' + q : q; } if (L.length > 2) { L.length = 2; L[1] += ' …'; } L.forEach((q, k) => c.fillText(q, x, r[1] + 34 + k * 31, r[2] - 36)); c.fillStyle = done ? '#5fe3a1' : soft; c.font = '500 20px system-ui, sans-serif'; const two = L.length > 1 && r[3] < 112; if (two) { c.textAlign = rtl ? 'left' : 'right'; c.fillText(small, rtl ? r[0] + 16 : r[0] + r[2] - 16, r[1] + r[3] - 20, 90); } else c.fillText(small, x, r[1] + r[3] - 22, r[2] - 36); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: String(big) }); };
    if (learn.level === 99) {
      const all = learn.projects || [], p = all.find((q) => q.id === learn.project); title(p ? p.title : T('Projects'), p ? Math.min(p.step + 1, p.of) + ' / ' + p.of : '');
      if (!p) { all.forEach((q, k) => card([20 + (k % 3) * 332, 106 + Math.floor(k / 3) * 162, 320, 150], q.title, q.step >= q.of ? '✓ ' + T('Done') : q.step + ' / ' + q.of, cols[k % 6], q.step >= q.of, () => openProject(q.id))); return; }
      let y = 150; const para = (text, size, col, gap) => { c.font = size; c.fillStyle = col; c.textAlign = rtl ? 'right' : 'left'; const x = rtl ? W - 40 : 40; let line = ''; for (const w of String(text).split(/\s+/)) { if (line && c.measureText(line + ' ' + w).width > W - 80) { c.fillText(line, x, y); y += gap; line = w; } else line = line ? line + ' ' + w : w; } if (line) { c.fillText(line, x, y); y += gap; } c.textAlign = 'left'; };
      para(p.about, '500 25px system-ui, sans-serif', soft, 36); y += 34; para(p.step >= p.of ? '✓ ' + T('Done') : p.now, '700 34px system-ui, sans-serif', ink, 44); y += 10; para(p.how, '500 27px system-ui, sans-serif', ink, 40);
      if (p.world) press([W - 290, 706, 270, 54], '▶ ' + T('Take me there'), () => { hush(); S.menuOpen = false; S.vtab = 'quick'; if (S.state.view !== viewOf(p.world)) openRoom(viewOf(p.world)); }, true);
      return;
    }
    if (learn.chapter < 0) {
      title(T('Start here'), T('AI from zero, one small step at a time')); const why = (d.why[S.state.view] || []).map(lessonOf).filter(Boolean).slice(0, 3); let y = 104;
      // What this place rests on comes first, when it rests on something.
      if (why.length && !inLobby()) { c.fillStyle = soft; c.font = '600 21px system-ui, sans-serif'; c.fillText(T('The ideas behind what you see'), 24, 118, 700); why.forEach((q, k) => card([20 + k * 332, 134, 320, 100], q.title, T('Why?'), '#ffd479', false, () => openLesson(q.id))); y = 250; }
      const on = goOn(); if (on && learn.level < 0) { card([20, y, 984, 104], T('Go on') + ': ' + on[0].title, read.length + ' / ' + d.lessons.length, '#38d6e8', false, () => openLesson(on[0].id, on[1])); y += 116; }
      // The levels, then the chapters of the one chosen.
      const at = d.levels[learn.level], list = at ? at.chapters.map((k) => [d.chapters[k], [k], () => { learn.chapter = k; learn.page = 0; }]) : d.levels.map((l, k) => [(k + 1) + '. ' + l.name, l.chapters, () => { if (l.chapters.length > 1) learn.level = k; else { learn.chapter = l.chapters[0]; learn.page = 0; } }]);
      if (!at && (learn.projects || []).length) list.push([T('Projects'), null, () => { learn.level = 99; }]);
      const rows = Math.ceil(list.length / 3), h = Math.min(190, Math.floor((H - y - 16) / rows)); list.forEach(([name, chs, f], k) => { if (!chs) { const P = learn.projects, n = P.filter((q) => q.step >= q.of).length; card([20 + (k % 3) * 332, y + Math.floor(k / 3) * h, 320, h - 10], name, n + ' / ' + P.length, cols[k % 6], n === P.length, f); return; } const own = d.lessons.filter((q) => chs.includes(q.chapter)), n = own.filter((q) => read.includes(q.id)).length; card([20 + (k % 3) * 332, y + Math.floor(k / 3) * h, 320, h - 10], name, n + ' / ' + own.length, cols[k % 6], n === own.length, f); }); return;
    }
    const own = d.lessons.filter((q) => q.chapter === learn.chapter), per = 12, pages = Math.ceil(own.length / per); title(d.chapters[learn.chapter]); if (pages > 1) press([W - 290, 22, 194, 62], T('Next') + ' ' + (learn.page + 1) + '/' + pages, () => { learn.page = (learn.page + 1) % pages; });
    own.slice(learn.page * per, (learn.page + 1) * per).forEach((q, k) => card([20 + (k % 3) * 332, 106 + Math.floor(k / 3) * 162, 320, 150], q.title, read.includes(q.id) ? '✓ ' + T('Done') : String(k + 1 + learn.page * per), cols[learn.chapter % 6], read.includes(q.id), () => openLesson(q.id)));
  }
