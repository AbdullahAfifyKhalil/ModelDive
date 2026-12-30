  // ------------------------------------------------------------------------------------------
  // Picking: a world ray against nodes (spheres inflated for easy aiming) and the timeline.

  // The parts that can be pointed at, each with a ball round it, and the room they fill: worked
  // out when the scene is drawn anew, not in every frame for each hand. (In a world of sixteen
  // thousand parts that took most of the frame.)
  const near = { key: '', n: [], ball: new Float32Array(0), box: null };
  function shownParts() {
    const key = S.rebuilds + '|' + S.nodes.size + '|' + (S.scenes || 0) + '|' + inside.on + '|' + room.kind + '|' + hall.on + '|' + !!hall.wall + '|' + !!S.session + !!S.charts;
    if (key === near.key) return near;
    near.key = key; near.box = null; near.n = [];
    for (const n of S.nodes.values()) if (n.p && visible(n)) near.n.push(n);
    if (near.ball.length < near.n.length * 4) near.ball = new Float32Array(near.n.length * 4 + 1024);
    let i = 0; for (const n of near.n) { near.ball[i++] = n.p[0]; near.ball[i++] = n.p[1]; near.ball[i++] = n.p[2]; near.ball[i++] = n.ring ? n.ring[1] : n.b ? Math.hypot(n.b[0], n.b[1], n.b[2]) : (n.s || 0) * 1.6; }
    return near;
  }
  // A beam in a hand shakes by a degree or so: with nothing right on it, the part nearest to it
  // within this angle is meant.
  const AIM = 0.026;
  const aimable = (n) => !n.ring && (n.k !== 'star' || !!n.t) && !/^(cloud|dots|label|rope|merge)$/.test(n.k);
  function pick(origin, dir) {
    if (inLobby()) return null;
    const inv = M.invert(modelMatrix());
    const from = M.point(inv, origin);
    const d = M.dir(inv, dir);
    const dl = len(d);
    const dn = [d[0] / dl, d[1] / dl, d[2] / dl];
    let best = null, bestT = Infinity, solidOne = null, solidT = Infinity, ground = null, groundT = Infinity, close = null, closeBy = AIM, closeT = 0;
    const minR = 0.02 / modelScale();
    const all = shownParts(), ball = all.ball, [dx, dy, dz] = dn, moved = new Map();
    for (const g of phys.values()) if (len(g.x) > 1e-4) for (const id of g.ids) moved.set(id, sub(from, g.x));
    for (let i = 0, j = 0; i < all.n.length; i++, j += 4) {
      const o = moved.size && moved.get(all.n[i].id) || from, [ox, oy, oz] = o;
      const ex = ball[j] - ox, ey = ball[j + 1] - oy, ez = ball[j + 2] - oz, r0 = Math.max(ball[j + 3], minR) * 1.001 + 1e-4, on = ex * dx + ey * dy + ez * dz;
      off = ex * ex + ey * ey + ez * ez - on * on;
      if (on < -r0) continue;
      if (off > r0 * r0) {
        if (on > 0 && !best) { const lean = (Math.sqrt(off) - r0) / on; if (lean < closeBy && aimable(all.n[i])) { closeBy = lean; close = all.n[i].id; closeT = on; } }
        continue;
      }
      const n = S.nodes.get(all.n[i].id); if (!n) continue;   // as it is now; it may have changed since
      let t;
      if (n.ring) {
        // A ring is thin: from the side its face is a line. Its edge, inside and out, has a height.
        t = Infinity; const f = (n.p[1] - o[1]) / dn[1], rr = Math.hypot(o[0] + dn[0] * f, o[2] + dn[2] * f); if (f > 0 && rr >= n.ring[0] && rr <= n.ring[1]) t = f;
        const A = dn[0] * dn[0] + dn[2] * dn[2], B = o[0] * dn[0] + o[2] * dn[2], D = B * B - A * (o[0] * o[0] + o[2] * o[2] - n.ring[1] * n.ring[1]);
        if (A > 1e-9 && D > 0) for (const w of [(-B - Math.sqrt(D)) / A, (-B + Math.sqrt(D)) / A]) if (w > 0 && w < t && Math.abs(o[1] + dn[1] * w - n.p[1]) < Math.max(hall.on ? hall.step * 0.3 : 0.01, AIM * 0.5 * w)) t = w;
        if (t === Infinity) continue;
      } else if (n.b) {
        let t0 = -Infinity, t1 = Infinity;
        for (let k = 0; k < 3; k++) {
          const lo = n.p[k] - n.b[k], hi = n.p[k] + n.b[k];
          if (Math.abs(dn[k]) < 1e-9) { if (o[k] < lo || o[k] > hi) { t0 = Infinity; break; } continue; }
          let a = (lo - o[k]) / dn[k], b = (hi - o[k]) / dn[k];
          if (a > b) [a, b] = [b, a];
          t0 = Math.max(t0, a); t1 = Math.min(t1, b);
        }
        if (t0 > t1 || t1 < 0) continue;
        t = Math.max(t0, 0);
      } else {
        if (n.k === 'star' && !n.t) continue;
        const r = Math.max(n.s * 1.6, minR);
        const oc = sub(o, n.p);
        const b = dot(oc, dn), c = dot(oc, oc) - r * r;
        const disc = b * b - c;
        if (disc < 0) continue;
        t = -b - Math.sqrt(disc);
        if (t < 0) continue;
      }
      if (t < bestT) { bestT = t; best = n; }
      if (n.k === 'terrain' && t < groundT) { groundT = t; ground = n; }
      if (t < solidT && !(n.a < 0.5)) { solidT = t; solidOne = n; }
    }
    // Through glass, what stands behind it is meant.
    if (best && best.a < 0.5 && solidOne) { best = solidOne; bestT = solidT; }
    // So it is through a haze of points: the weights at the bottom could not be reached from outside.
    if (best && ground && /^(field|rope)$/.test(best.k)) { best = ground; bestT = groundT; }
    if (!best && close) { best = S.nodes.get(close) || null; bestT = closeT; }
    // An atom, or the ball round it, is asked about as the amino acid it belongs to.
    if (best && /^(atom|attention|surface|mutation)$/.test(best.k) && S.nodes.has('ca0')) best = residueOf(best);
    const tl = timelineBar();
    if (tl && Math.abs(dn[2]) > 1e-6) {
      const t = (tl.z - from[2]) / dn[2];
      if (t > 0 && t < bestT) {
        const x = from[0] + dn[0] * t, y = from[1] + dn[1] * t;
        if (x >= tl.x0 - 0.02 && x <= tl.x1 + 0.02 && Math.abs(y - tl.y) < 0.04) return { timeline: Math.round(Math.min(1, Math.max(0, (x - tl.x0) / (tl.x1 - tl.x0))) * (S.timeline.count - 1)), t };
      }
    }
    return best ? { node: best, t: bestT } : null;
  }

  function describe(n) {
    if (!n) return;
    if ($('steer')) $('steer').hidden = true;
    const t = n.t || {};
    const bits = [];
    if (t.layer != null) bits.push(T('layer') + ' ' + t.layer);
    if (t.head != null) bits.push(T('head') + ' ' + t.head);
    if (t.token != null) bits.push(T('token') + ' ' + t.token);
    if (t.unit != null) bits.push(T('unit') + ' ' + t.unit);
    $('info').hidden = false;
    $('info-title').textContent = partTitle(n); selActions(S.nodes.get(S.selected) || n); hud.dirty = true;
    $('info-text').textContent = bits.join(' · ') + (n.d ? '\n' + n.d : '');
    const cv = $('info-chart');
    if (n.v && n.v.length && n.k !== 'head') { cv.hidden = false; paintChart(cv.getContext('2d'), n, 0, 0, cv.width, cv.height, false); } else cv.hidden = true;
    const a = S.pinned && S.pinned.nodes.get(n.id);
    $('info-compare').hidden = !a;
    if (a) $('info-compare').textContent = T('Run A') + ': ' + (a.l || '') + (a.d ? ' · ' + a.d : '');
  }

  function choose(hit, quiet, add) {
    if (!hit) return;
    if (hit.menu != null) { menuPress(hit.menu); return; }
    if (add && hit.node) { change(() => { if (S.multi.has(hit.node.id)) S.multi.delete(hit.node.id); else S.multi.add(hit.node.id); }); return; }
    if (hit.timeline != null) { send({ t: 'select', token: hit.timeline }); return; }
    const n = hit.node;
    if (S.linking && finishLink(n.id)) return;
    if (portalOf(n)) { openRoom(portalOf(n)); return; }
    S.selected = n.id;
    // Linked parts of other models light up with it.
    const partners = linkedTo(n.id); if (partners.length) { S.multi = new Set(partners); S.dirty = true; }
    describe(n);
    neuronAsk(n);
    labels.key = '';
    rebuildLabels();
    if (!quiet && S.style === 'points' && n.k === 'point' && n.t && n.t.unit != null) { send({ t: 'select', id: 'sel' + Date.now(), row: n.t.unit }); if (viewAction('focus')) viewCall('focus', { row: n.t.unit }); }
    else if (!quiet && n.t && Object.keys(n.t).length) send({ t: 'select', id: 'sel' + Date.now(), ...n.t });
    if (!quiet && mbPiece(n) && viewAction('select')) mbDo('select', { piece: mbPiece(n) });
    panelsUi();
  }

