  // The assistant, asked from inside: about the part you chose, or the place you stand in.
  const asking = { turns: [], busy: false, err: '', wait: false, at: 0, from: 0, typed: '', look: '' };
  function openAsk() { S.askKeys = false; openTab('ask'); }
  function seenNow() {
    const n = S.nodes.get(focus.stack.length ? focus.stack[focus.stack.length - 1].id : S.selected || S.cardOf), [a, b] = placeSay();
    return [a + ': ' + b, inside.on && hall.on ? 'Standing inside layer ' + inside.layer : '', n ? 'Chosen part: ' + partTitle(n) + '. ' + (plainly(n) || '') + ' ' + String(n.d || '').slice(0, 500) : ''].filter(Boolean).join('\n');
  }
  function askNow(q) {
    q = String(q || '').trim(); if (!q || asking.busy) return; asking.err = ''; asking.busy = true; asking.wait = false; asking.typed = ''; S.askKeys = false; asking.q = q; asking.a = ''; S.menuDirty = true;
    ask('learn.ask', { question: q, seen: seenNow() }, (r, err) => { if (err) { asking.busy = false; asking.err = err; S.menuDirty = true; return; } asking.at = performance.now(); setTimeout(askLook, 600); });
  }
  function askLook() {
    if (!asking.busy) return;
    ask('assistant.state', {}, (r, err) => {
      if (err || !r) { asking.busy = false; asking.err = err || ''; S.menuDirty = true; return; }
      const turns = r.turns || []; let from = -1; turns.forEach((x, i) => { if (x.role === 'user') from = i; }); asking.a = turns.slice(from + 1).filter((x) => x.role === 'assistant' && x.text).map((x) => x.text).join('\n\n').replace(/[*_`#]+/g, '').trim();
      asking.wait = (r.confirm || []).length > 0; asking.err = r.look === 'NeedsSetup' ? T('Set up the assistant once in the ModelDive window') : r.error || ''; asking.busy = !!r.busy || asking.wait; asking.page = 0; S.menuDirty = true; if (asking.busy && !(asking.err && !r.busy)) setTimeout(askLook, 700);
    }, true);
  }
  function paintAsk(c, W, H, rr) {
    const ink = S.lightTheme ? '#0f172a' : '#f4f8ff', soft = S.lightTheme ? '#475569' : '#b7c9e0', t = performance.now() / 1000; topBar(c, W, rr, ink);
    const press = (r, text, f, main) => { const hot = S.menuHover === menuButtons.length; c.fillStyle = hot ? 'rgba(56,189,248,0.55)' : main ? '#7c5cd6' : S.lightTheme ? '#e2e8f0' : 'rgba(120,170,235,0.22)'; rr(...r, 16); c.fill(); c.fillStyle = main ? '#ffffff' : ink; c.font = '600 25px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(text, r[0] + r[2] / 2, r[1] + r[3] / 2 + 1, r[2] - 20); c.textAlign = 'left'; menuButtons.push({ r, f: () => { f(); return ' '; }, label: text }); };
    if (S.askKeys) { S.typed = asking.typed; paintKeyboard(c, W, H); return; }
    const n = S.nodes.get(focus.stack.length ? focus.stack[focus.stack.length - 1].id : S.selected || S.cardOf); c.fillStyle = soft; c.font = '500 24px system-ui, sans-serif'; c.fillText(T('About') + ': ' + (n ? partTitle(n) : placeSay()[0] || T('World map')), 24, 112, 976);
    c.fillStyle = S.lightTheme ? '#eef3fa' : 'rgba(8,14,28,0.72)'; rr(20, 136, W - 40, 390, 20); c.fill();
    if (!asking.q) { motion(c, 'ask', 332, 170, 360, 125, t); c.fillStyle = ink; c.font = '700 32px system-ui, sans-serif'; c.textAlign = 'center'; c.fillText(T('Ask the assistant about what you see'), 512, 350, 940); c.fillStyle = soft; c.font = '500 24px system-ui, sans-serif'; c.fillText(T('It knows the place you are in and the part you chose'), 512, 396, 940); c.textAlign = 'left'; } else {
      c.fillStyle = '#c4a2ff'; c.font = '700 27px system-ui, sans-serif'; c.fillText(asking.q, 44, 168, W - 90); c.font = '500 26px system-ui, sans-serif'; const R = [], body = asking.err || asking.a || ''; for (const para of body.split('\n')) { let row = ''; for (const w of para.split(/\s+/)) { if (row && c.measureText(row + ' ' + w).width > W - 96) { R.push(row); row = w; } else row = row ? row + ' ' + w : w; } if (row) R.push(row); }
      const per = 9, pages = Math.max(1, Math.ceil(R.length / per)); asking.page = Math.min(asking.page || 0, pages - 1); c.fillStyle = asking.err ? '#ff9d8a' : ink; R.slice(asking.page * per, asking.page * per + per).forEach((l, i) => c.fillText(l, 44, 212 + i * 34, W - 88));
      if (asking.busy) { c.fillStyle = '#ffd479'; c.font = '600 24px system-ui, sans-serif'; c.fillText(asking.wait ? T('It asks for your OK in the ModelDive window') : T('Thinking') + '.'.repeat(1 + Math.floor(t * 2) % 3), 44, R.length ? 508 : 220, W - 90); }
      if (pages > 1) { press([W - 260, 540, 70, 48], '◀', () => { asking.page = Math.max(0, asking.page - 1); }); press([W - 90, 540, 70, 48], '▶', () => { asking.page = Math.min(pages - 1, asking.page + 1); }); c.fillStyle = ink; c.textAlign = 'center'; c.fillText((asking.page + 1) + ' / ' + pages, W - 140, 565, 90); c.textAlign = 'left'; }
    }
    [T('What am I looking at?'), T('What does this part do?'), T('Why is the answer this one?'), T('Explain it as if I were new to this')].forEach((q, i) => press([20 + (i % 2) * 496, 600 + Math.floor(i / 2) * 56, 488, 48], q, () => askNow(q))); press([20, 712, 984, 44], '⌨ ' + T('Write your own question'), () => { S.askKeys = true; asking.typed = ''; }, true);
  }
