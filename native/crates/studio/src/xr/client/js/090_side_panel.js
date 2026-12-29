  // ------------------------------------------------------------------------------------------
  // 2-D side panel (any browser; also the Quest browser's flat page).

  function panelsUi() {
    const box = $('menu-body');
    if (!box || $('menu').hidden) return;
    const tab = S.tab || 'tools';
    for (const b of document.querySelectorAll('#menu .tabs button')) b.classList.toggle('on', b.dataset.tab === tab);
    box.innerHTML = '';
    const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
    const btn = (label, fn, on) => { const b = el('button', 'small', T(label.replace(/: .*/, '')) + (label.includes(': ') ? ': ' + T(label.split(': ')[1]) : '')); b.disabled = on === false; b.onclick = fn; return b; };
    if (tab === 'tools') {
      const row = el('div', 'grid');
      for (const [l, f, on] of commands()) row.appendChild(btn(l, f, on));
      box.appendChild(row);
      box.appendChild(el('div', 'muted', T('Filter')));
      const kinds = [...new Set([...S.nodes.values()].map((n) => n.k))].sort();
      const fr = el('div', 'row');
      for (const k of kinds) {
        const lab = el('label', 'chk'); const c = el('input'); c.type = 'checkbox'; c.checked = S.kinds[k] !== false;
        c.onchange = () => change(() => { S.kinds[k] = c.checked; });
        lab.appendChild(c); lab.appendChild(document.createTextNode(' ' + T(k) + ' (' + [...S.nodes.values()].filter((n) => n.k === k).length + ')'));
        fr.appendChild(lab);
      }
      box.appendChild(fr);
      box.appendChild(el('div', 'muted', T('Scene') + ': ' + (S.family ? T(S.family) : '') + ' · ' + S.nodes.size + ' ' + T('nodes') + ' · ' + S.edges.size + ' ' + T('edges')));
    } else if (tab === 'find') {
      const q = el('input', 'wide'); q.placeholder = T('Search layers, heads, tokens…'); q.setAttribute('aria-label', T('Find')); q.value = S.query || '';
      const res = el('div', 'list');
      const fill = () => { S.query = q.value; res.innerHTML = ''; for (const n of search(q.value)) { const b = btn(n.l || n.id, () => focusOn(n)); b.title = n.d || ''; res.appendChild(b); } };
      q.oninput = fill; box.appendChild(q); box.appendChild(res); fill(); q.focus();
      box.appendChild(el('div', 'muted', T('Select by rule, e.g. kind:head layer:10-20 value<0.2')));
      const rq = el('input', 'wide'); rq.setAttribute('aria-label', T('Select by rule')); rq.value = S.rule || '';
      const rb = el('button', 'small', T('Select')); rb.onclick = () => { S.rule = rq.value; toast(selectRule(rq.value) + ' ' + T('selected')); panelsUi(); };
      box.appendChild(rq); box.appendChild(rb);
    } else if (tab === 'actions') {
      const pa = promptAction();
      if (pa) {
        const q = el('textarea', 'wide'); q.rows = 2; q.placeholder = T('Prompt'); q.setAttribute('aria-label', T('Prompt')); q.value = S.lastPrompt || '';
        const run = el('button', 'primary', T('Run')); run.id = 'run-prompt';
        run.onclick = () => runPrompt(q.value);
        box.appendChild(q); box.appendChild(run);
        const pr = el('div', 'row');
        for (const p of PRESETS) pr.appendChild(btn(p, () => { q.value = p; runPrompt(p); }));
        box.appendChild(pr);
      }
      box.appendChild(el('div', 'muted', T('Actions of this view (the app asks to confirm when needed)')));
      const list = el('div', 'list');
      for (const a of S.state.actions || []) {
        const b = btn(a.label, () => {
          const args = {};
          for (const p of a.params || []) {
            if (p.name === 'prompt' && pa) continue;
            const v = prompt(a.label + ' — ' + p.name + (p.required ? ' *' : ''), '');
            if (v == null) return;
            if (v === '') continue;
            args[p.name] = p.type === 'integer' ? parseInt(v, 10) : p.type === 'number' ? parseFloat(v) : p.type === 'boolean' ? v === 'true' || v === '1' : v;
          }
          call(a.name, args);
        });
        b.dataset.action = a.name;
        list.appendChild(b);
      }
      box.appendChild(list);
      if (S.results.length) {
        box.appendChild(el('div', 'muted', T('Results')));
        for (const r of S.results.slice(0, 8)) box.appendChild(el('div', 'result ' + (r.ok ? 'ok' : 'bad'), r.name.replace(/^view\./, '') + ': ' + r.text));
      }
    } else if (tab === 'control') {
      // Round four: steering sliders for the chosen part, a residual direction from words,
      // patching from another run, colour-by. Each change re-runs the model in the app.
      const n = S.nodes.get(S.selected), t = (n && n.t) || {};
      box.appendChild(el('div', 'muted', n ? (n.l || n.id) + ' · ' + T(n.k) : T('Choose a head, neuron or layer first')));
      const slider = (label, min, max, stepv, val, send) => {
        const row = el('div', 'row'); const lab = el('span', 'muted', T(label) + ': ' + val); const r = el('input'); r.type = 'range'; r.min = min; r.max = max; r.step = stepv; r.value = val; r.setAttribute('aria-label', T(label));
        r.oninput = () => { lab.textContent = T(label) + ': ' + r.value; }; r.onchange = () => send(parseFloat(r.value));
        row.appendChild(lab); row.appendChild(r); box.appendChild(row); return r;
      };
      if (n && n.k === 'head' && t.layer != null && t.head != null) slider('Head scale', 0, 3, 0.1, 1, (v) => intervene({ part: 'head_scale', layer: t.layer, head: t.head, scale: v }));
      if (n && (n.k === 'neuron' || (n.k === 'field' && t.unit != null)) && t.layer != null && t.unit != null) slider('Neuron add', -30, 30, 1, 0, (v) => intervene({ part: 'neuron', layer: t.layer, unit: t.unit, scale: v }));
      if (n && t.layer != null) {
        slider('Channel add', -20, 20, 1, 0, (v) => intervene({ part: 'channel', layer: t.layer, unit: t.unit || 0, scale: v }));
        box.appendChild(el('div', 'muted', T('Residual direction (words)') + ' · L' + t.layer));
        const tw = el('input', 'wide'); tw.placeholder = T('toward, e.g. Rome'); tw.setAttribute('aria-label', T('toward'));
        const aw = el('input', 'wide'); aw.placeholder = T('away from, e.g. Paris'); aw.setAttribute('aria-label', T('away from'));
        box.appendChild(tw); box.appendChild(aw);
        slider('Direction strength', 0, 40, 1, 8, (v) => intervene({ part: 'direction', layer: t.layer, toward: tw.value, away: aw.value, scale: v }));
        box.appendChild(el('div', 'muted', T('Patch from another run') + ' · L' + t.layer));
        const src = el('input', 'wide'); src.placeholder = T('The other prompt'); src.value = PRESETS[1]; src.setAttribute('aria-label', T('Patch from another run'));
        const pb = el('button', 'small', T('Patch and re-run')); pb.onclick = () => intervene({ part: 'patch', layer: t.layer, source: src.value });
        box.appendChild(src); box.appendChild(pb);
      }
      const cr = el('div', 'row');
      for (const c of COLOUR_BY) { const b = btn('Colour: ' + c, () => { S.colourBy = c; viewCall('options', { colour: c }); panelsUi(); }); b.classList.toggle('on', S.colourBy === c); cr.appendChild(b); }
      box.appendChild(el('div', 'muted', T('Colour by'))); box.appendChild(cr);
      const rr = el('div', 'row'); rr.appendChild(btn('Gradient (backward)', () => viewCall('gradient', {}), !!viewAction('gradient'))); rr.appendChild(btn('Clear interventions', () => intervene({ clear: true }))); box.appendChild(rr);
    } else if (tab === 'models') {
      box.appendChild(el('div', 'muted', T('Live models: each runs on its own; the app checks memory first')));
      const top = el('div', 'row');
      top.appendChild(btn('Add the open model', addLive, !!S.state.model));
      const q = el('input', 'wide'); q.placeholder = T('The same prompt for every model'); q.setAttribute('aria-label', T('Prompt')); q.value = S.lastPrompt || '';
      top.appendChild(btn('Run all', () => { S.lastPrompt = q.value; modelCall('run', q.value ? { prompt: q.value } : {}); }, liveModels().length > 0));
      top.appendChild(btn('Stop all', () => modelCall('stop', {}), liveModels().length > 0));
      box.appendChild(q); box.appendChild(top);
      for (const m of liveModels()) {
        const card = el('div', 'card'); card.dataset.model = m.id;
        card.appendChild(el('div', '', modelLine(m)));
        if (m.reason) card.appendChild(el('div', 'muted', m.reason));
        if (m.text) card.appendChild(el('div', 'muted', m.text.slice(-200)));
        const own = el('input', 'wide'); own.placeholder = T("This model's prompt"); own.setAttribute('aria-label', T("This model's prompt"));
        const r = el('div', 'row');
        r.appendChild(btn('Run', () => modelCall('run', { id: m.id, ...(own.value ? { prompt: own.value } : S.lastPrompt ? { prompt: S.lastPrompt } : {}) }), !/refused|failed/.test(m.status)));
        r.appendChild(btn(m.status === 'paused' ? 'Resume' : 'Pause', () => modelCall('pause', { id: m.id, on: m.status !== 'paused' }), /running|paused/.test(m.status)));
        r.appendChild(btn('◀', () => moveLive(m, -0.5))); r.appendChild(btn('▶', () => moveLive(m, 0.5)));
        r.appendChild(btn('Unload', () => modelCall('unload', { id: m.id })));
        card.appendChild(own); card.appendChild(r); box.appendChild(card);
      }
      if (!liveModels().length) box.appendChild(el('div', 'muted', T('No extra models yet')));
    } else if (tab === 'saved') {
      box.appendChild(el('div', 'muted', T('Rooms') + (S.room ? ' · ' + T('now') + ': ' + S.room : '')));
      const rn = el('input', 'wide'); rn.setAttribute('aria-label', T('Room name')); rn.placeholder = T('Room name'); rn.value = S.room || '';
      const sv = el('button', 'small', T('Save room')); sv.onclick = () => saveRoom(rn.value.trim());
      box.appendChild(rn); box.appendChild(sv);
      // The room's marker to print or show on a screen: lay it flat where the model stands.
      const mk = el('button', 'small', T('Room marker')); mk.onclick = () => { const n = rn.value.trim() || S.room; if (!n) { toast(T('Room name')); return; } window.open('/marker.svg?room=' + encodeURIComponent(n), '_blank'); };
      box.appendChild(mk);
      if (ar.align.saved) box.appendChild(el('div', 'muted', T('Reference points saved with the room')));
      if (S.links.length) box.appendChild(el('div', 'muted', T('Links') + ': ' + S.links.map((l) => l.a + ' ↔ ' + l.b).slice(0, 6).join(', ')));
      for (const r of S.rooms) {
        const row = el('div', 'row');
        row.appendChild(btn('▣ ' + r.name, () => loadRoom(r.name)));
        row.appendChild(btn(T('Undo'), () => send({ t: 'room_undo', name: r.name })));
        row.appendChild(btn(T('Delete'), () => { if (confirm(T('Delete') + ' ' + r.name + '?')) send({ t: 'room_delete', name: r.name }); }));
        box.appendChild(row);
      }
      box.appendChild(el('div', 'muted', T('Bookmarks')));
      for (const b of saved('modeldive.bookmarks')) box.appendChild(btn(b.name, () => openBookmark(b)));
      box.appendChild(el('div', 'muted', T('Layouts')));
      for (const l of saved('modeldive.layouts')) box.appendChild(btn(l.name, () => openLayout(l)));
    }
  }

