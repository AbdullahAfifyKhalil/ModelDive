  // ------------------------------------------------------------------------------------------
  // Round eight: one connected world. Every view that builds a scene is a room; rooms are joined
  // by portals you can walk up to and choose (2-D click, controller trigger, pinch) and by the
  // world map (the M key, the Map button, the headset menu's Rooms tab). The spine is the path
  // of a prompt — the 3-D world (text → … → sampler → output in one walk), the tokenization
  // space, the embedding space, the model itself (Live), the logit space over the layers
  // (Thought timeline) — and the wings hang off it. Portals of the 3-D world come from the app
  // (`portal:<view>` nodes); in every other room the page stands them at the entrance
  // (`~portal:<view>`, local nodes the app never sees).

  const SPINE = ['3-D world', 'Tokenization space', 'Embedding space', 'Live', 'Thought timeline'];
  const WINGS = [
    ['Path of a prompt', SPINE],
    ['Inside the model', ['Model MRI', 'Neuron biographies', 'Concept search', 'Probes', 'Live network', 'See', 'Listen', 'Math', 'Agent lab']],
    ['Weights and the file', ['Mindbreaker', 'Tensors', 'Convert', 'Edit', 'Compare', 'Calibration', 'Fingerprint']],
    ['Training', ['Train', 'How it learns', 'Loss landscape', 'Time machine']],
    ['Data', ['Datasets 3-D', 'Data prep', 'Memorisation & privacy']],
    ['Runs', ['Recordings', 'Benchmark', 'Models']],
  ];
  const world = { open: false, key: '', arrive: false };
  const roomsHere = () => { const have = new Set(S.state.views || []); return WINGS.map(([w, list]) => [w, list.filter((v) => have.has(v))]).filter((x) => x[1].length); };
  const roomLabel = (v) => { const st = S.state, i = (st.views || []).indexOf(v); return (i >= 0 && st.view_labels && st.view_labels[i]) || T(v); };
  function openRoom(view, still = false) {
    if (!view) return; if (!still) S.trip = (S.trip || 0) + 1; if (S.session) S.play = true;
    if (inLobby()) { lobby.on = false; dock.c = null; dock.key = ''; }
    // A network's equations are those of its own run, worked out with its numbers.
    if (view === 'Math' && modelView() === 'Live network') { const t = S.trip, go = (n) => { if (t !== S.trip || n > 30) return; if (S.state.view === 'Live network' && viewAction('equations')) openMaths(); else setTimeout(() => go(n + 1), 300); }; if (S.state.view !== 'Live network') openRoom('Live network', true); go(0); return; }
    if (view === S.state.view) { walkIn(); return; }
    world.arrive = inside.on; S.feedbackFrom = performance.now(); S.going = { view, until: performance.now() + 4000 };
    send({ t: 'open', id: 'room' + Date.now(), view });
    toast('→ ' + roomLabel(view), 1500);
    // No 3-D scene comes for it: its page is shown, so that something is always there.
    const trip = S.trip; setTimeout(() => { if (S.session && trip === S.trip && S.state.view === view && S.state.own_scene === false && !inLobby() && !S.menuOpen) openPage(); }, 2600);
  }
  // The rooms next door: the spine's neighbours, then the rest of this room's wing, then the
  // heads of the other wings (so every room is at most two portals from any other).
  function portalTargets() {
    const here = S.state.view || S.source, wings = roomsHere(), out = [];
    const add = (v) => { if (v && v !== here && !out.includes(v) && (S.state.views || []).includes(v)) out.push(v); };
    const si = SPINE.indexOf(here);
    if (si >= 0) { add(SPINE[si + 1]); add(SPINE[si - 1]); } else { add('Live'); add('3-D world'); }
    for (const [, list] of wings) if (list.includes(here)) for (const v of list) add(v);
    for (const [, list] of wings) add(list[0]);
    return out.slice(0, 8);
  }
  // A door is a frame round a pane, not a slab: two posts, a lintel, a sill and a lit inner edge.
  function doorFrame([w, h, d]) {
    const t = w * 0.09, k = 0x9fb4d8, lit = 0xe8f0ff, at = (...v) => [...v.map((x) => Math.round(x * 1e4)), k], edge = (...v) => [...v.map((x) => Math.round(x * 1e4)), lit];
    return [...at(-w, 0, 0, t, h + t, d * 2.2), ...at(w, 0, 0, t, h + t, d * 2.2), ...at(0, h, 0, w, t, d * 2.2), ...at(0, -h, 0, w, t * 0.5, d * 3),
      ...edge(-w + t * 1.2, 0, d, t * 0.14, h, d), ...edge(w - t * 1.2, 0, d, t * 0.14, h, d), ...edge(0, h - t * 1.2, d, w - t, t * 0.14, d)];
  }
  function portalsLayout() {
    const kind = roomKind();
    if (!kind || kind === 'world' || !S.connected || S.portalsOff || dive.on || !inside.on) return;   // seen from outside they are slabs in front of the model
    const targets = portalTargets(); if (!targets.length) return;
    const P = pal(), hx = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
    const col = hx(P.kv || [0.3, 0.78, 0.66]), spine = hx(P.sel || [1, 0.8, 0.35]);
    targets.forEach((v, j) => {
      let p, b;
      if (kind === 'hall') {
        // On the ground outside the ring, either side of the gap you look in through.
        const a = Math.PI / 2 + (j % 2 ? 1 : -1) * (0.62 + 0.2 * Math.floor(j / 2));
        p = hallP(a, hall.R + 0.75, hall.Y(0) - 0.2 + 0.1); b = [0.055, 0.1, 0.006];
      } else {
        const s = roomStand(null), sc = s.sc, side = j % 2 ? 1 : -1, k = Math.floor(j / 2);
        // Behind where you come in, fanned out to both sides (turn round to leave).
        b = [0.3 / sc, 0.8 / sc, 0.012 / sc];
        p = [s.p[0] + side * (1.3 + 0.85 * k) / sc, s.p[1] + b[1], s.p[2] + (2.2 + 0.4 * k) / sc];
      }
      S.nodes.set('~portal:' + v, { id: '~portal:' + v, k: 'portal', p, b, s: b[1], c: SPINE.includes(v) ? spine : col, a: 0.22, l: '⇨ ' + roomLabel(v), d: T('Portal') + ' → ' + roomLabel(v), portal: v, local: true, x: doorFrame(b) });
    });
  }
  function portalOf(n) { return n.portal || (n.k === 'portal' && /^portal:/.test(n.id) ? n.id.replace(/^portal:(wing:)?/, '') : null); }
  // The map: every room there is, by wing; where you are; one click (or key) to go.
  function worldMap(show) {
    const m = $('wmap'); if (!m) return;
    world.open = show == null ? !world.open : show;
    m.hidden = !world.open; if (!world.open) return;
    m.textContent = '';
    const head = el('div', 'row'); head.appendChild(el('b', null, '◎ ' + T('World map'))); head.appendChild(el('span', 'grow'));
    const x = el('button', 'small', '✕'); x.setAttribute('aria-label', T('Close')); x.onclick = () => worldMap(false); head.appendChild(x); m.appendChild(head);
    const here = S.state.view;
    for (const [wing, list] of roomsHere()) {
      m.appendChild(el('h2', null, T(wing)));
      const row = el('div', 'wing');
      list.forEach((v, i) => {
        if (wing === WINGS[0][0] && i) row.appendChild(el('i', null, '→'));
        const b = el('button', v === here ? 'on' : '', roomLabel(v)); b.onclick = () => { openRoom(v); worldMap(false); };
        row.appendChild(b);
      });
      m.appendChild(row);
    }
    const first = m.querySelector('button.on') || m.querySelector('.wing button'); if (first) first.focus();
  }
  function worldInit() {
    for (const id of ['rd-mapb', 'dk-mapb', 'world-btn']) { const b = $(id); if (b) b.onclick = () => worldMap(); }
    addEventListener('keydown', (e) => { if (/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === 'm') worldMap(); else if (e.key === 'Escape' && world.open) worldMap(false); });
  }

  // Sampler landscape, live: the 3-D world's `g{r}` nodes carry the top logits and `s{r}` the
  // probabilities after the sampling rules. While a slider moves the page reshapes the
  // landscape itself on every input event (the same rule as the app: softmax(l / T), top-k,
  // top-p, renormalise) and tells the app a moment later, which then sends its own.
  function samplerLocal(o) {
    const L = []; for (let r = 0; ; r++) { const g = S.nodes.get('g' + r), s = S.nodes.get('s' + r); if (!g || !s) break; const m = (g.d || '').match(/-?\d+(?:\.\d+)?/g); if (!m || m.length < 2) return; L.push([+m[m.length - 2], s]); }
    if (!L.length) return;
    const t = Math.max(1e-3, o.temperature == null ? 1 : o.temperature), k = Math.round(o.top_k || 0), p = o.top_p == null ? 1 : o.top_p;
    let mx = -Infinity; for (const x of L) mx = Math.max(mx, x[0]);
    const q = L.map((x) => Math.exp((x[0] - mx) / t)); let sum = 0; for (const x of q) sum += x; for (let i = 0; i < q.length; i++) q[i] /= sum || 1;
    const order = q.map((_, i) => i).sort((a, b) => q[b] - q[a]), keep = new Uint8Array(q.length); let acc = 0, kept = 0;
    for (let r = 0; r < order.length; r++) { if ((k > 0 && r >= k) || (r > 0 && acc >= p)) break; keep[order[r]] = 1; acc += q[order[r]]; kept++; }
    const P = pal(), hx = (c) => '#' + c.map((x) => Math.round(Math.max(0, Math.min(1, x)) * 255).toString(16).padStart(2, '0')).join('');
    L.forEach(([, s], i) => {
      const v = keep[i] ? q[i] / (acc || 1) : 0, h = keep[i] ? (0.02 + 0.9 * Math.sqrt(v)) / 2 : 0.004;
      s.p = [s.p[0], h, s.p[2]]; s.b = [s.b[0], h, s.b[2]];
      s.c = keep[i] ? hx(mix3(P.prompt || [0.4, 0.6, 1], P.sel, Math.sqrt(v))) : hx(P.block || [0.4, 0.4, 0.45]);
      s.live = v;
    });
    S.dirty = true; S.samplerKept = kept;
    const m = $('rd-meta'); if (m) m.textContent = kept + ' / ' + L.length + ' ' + T('tokens') + ' · T ' + t.toFixed(2);
  }

  // A picture of the page as it is (the 3-D canvas and what lies over it), for the developer's
  // records: posted to `/dev/shot`, which exists only when the app was started with a folder
  // for them.
  async function shot(name, plain) {
    await new Promise((r) => requestAnimationFrame(r));
    const dpr = canvas.width / Math.max(1, canvas.clientWidth), w = Math.round(innerWidth * dpr), h = Math.round(innerHeight * dpr), out = document.createElement('canvas'); out.width = w; out.height = h;
    const g = out.getContext('2d'); g.fillStyle = getComputedStyle(document.body).backgroundColor; g.fillRect(0, 0, w, h); g.drawImage(canvas, 0, 0);
    let dom = false;
    if (!plain) try {
      const W = innerWidth, H = innerHeight, body = document.body.cloneNode(true);
      for (const x of body.querySelectorAll('script, #gl, #pairing')) x.remove();
      const live = [...document.body.querySelectorAll('canvas')].filter((c) => c.id !== 'gl'), copy = [...body.querySelectorAll('canvas')];
      copy.forEach((c, i) => { const im = document.createElement('img'), src = live[i]; im.setAttribute('src', src.width && src.height ? src.toDataURL() : ''); im.id = c.id; im.className = c.className; if (c.hidden) im.hidden = true; const r = src.getBoundingClientRect(); im.setAttribute('style', 'width:' + r.width + 'px;height:' + r.height + 'px'); c.replaceWith(im); });
      const li = [...document.body.querySelectorAll('input, select, textarea')], ci = [...body.querySelectorAll('input, select, textarea')];
      ci.forEach((c, i) => { const s = li[i]; if (c.tagName === 'INPUT') { c.setAttribute('value', s.value); if (s.checked) c.setAttribute('checked', ''); } else if (c.tagName === 'SELECT') { const sp = document.createElement('span'); sp.className = 'chip'; sp.textContent = s.selectedOptions[0] ? s.selectedOptions[0].textContent : ''; if (s.hidden) sp.hidden = true; c.replaceWith(sp); } });
      const css = [...document.querySelectorAll('style')].map((s) => s.textContent).join('\n').replace(/html, body \{/, '.shotroot {');
      const root = document.documentElement, xml = new XMLSerializer().serializeToString(body).replace(/^<body/, '<div').replace(/<\/body>$/, '</div>');
      const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="' + w + '" height="' + h + '" viewBox="0 0 ' + W + ' ' + H + '" class="' + root.className + '" data-theme="' + (root.dataset.theme || '') + '"><foreignObject width="' + W + '" height="' + H + '"><div xmlns="http://www.w3.org/1999/xhtml" class="shotroot" dir="' + (root.dir || 'ltr') + '" style="background:transparent;width:' + W + 'px;height:' + H + 'px;position:relative"><style>' + css.replace(/</g, '&lt;').replace(/&(?!lt;)/g, '&amp;') + '</style>' + xml + '</div></foreignObject></svg>';
      const im = new Image(); await new Promise((ok, no) => { im.onload = ok; im.onerror = no; im.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg); });
      g.drawImage(im, 0, 0, w, h); dom = true;
    } catch (e) { dom = String(e); }
    let blob;
    try { blob = await new Promise((r) => out.toBlob(r, 'image/jpeg', 0.93)); } catch (e) { const o2 = document.createElement('canvas'); o2.width = w; o2.height = h; o2.getContext('2d').drawImage(canvas, 0, 0); blob = await new Promise((r) => o2.toBlob(r, 'image/jpeg', 0.93)); dom = 'tainted'; }
    const r = await fetch('/dev/shot?name=' + encodeURIComponent(name), { method: 'POST', body: blob });
    return { status: r.status, size: [w, h], bytes: blob.size, dom };
  }

