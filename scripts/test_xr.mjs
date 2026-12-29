// Checks the headset page's surface finder (native/crates/studio/src/xr/client/js, the block
// between <surface-finder> marks) on a mock WebXR session. No packages: node scripts/test_xr.mjs
import { readFileSync, readdirSync } from 'node:fs';
import assert from 'node:assert/strict';

const dir = new URL('../native/crates/studio/src/xr/client/js/', import.meta.url);
const js = readdirSync(dir).filter((f) => f.endsWith('.js')).sort().map((f) => readFileSync(new URL(f, dir), 'utf8')).join('');
const block = js.split('// <surface-finder>')[1]?.split('// </surface-finder>')[0];
assert.ok(block, 'the surface-finder block is in the page script');
const surfaceFinder = new Function(block.slice(block.indexOf('\n')) + '\nreturn surfaceFinder;')();

const settle = () => new Promise((r) => setTimeout(r, 0));
const pointer = (name, mode = 'tracked-pointer') => ({ targetRayMode: mode, targetRaySpace: name });
// A session whose hit-test sources know their space; `refuse` names spaces that cannot hit-test.
function mock({ refuse = [] } = {}) {
  const live = new Set(), asked = [];
  return {
    live, asked,
    names: () => [...live].map((h) => h.space).sort(),
    requestReferenceSpace: async (t) => t,
    requestHitTestSource: async ({ space }) => {
      asked.push(space);
      if (refuse.includes(space)) throw new Error('no hit test here');
      const h = { space, cancel() { assert.ok(live.delete(h), space + ' was cancelled twice'); } };
      live.add(h);
      return h;
    },
  };
}
// A frame where the named spaces meet a surface at x.
const frame = (hits) => ({ getHitTestResults: (h) => (h.space in hits ? [{ getPose: () => ({ transform: { position: { x: hits[h.space], y: 0, z: 0 } } }) }] : []) });
const tests = {
  async 'follows each hand, not the head'() {
    const s = mock(), f = surfaceFinder(s), left = pointer('left'), right = pointer('right');
    f.update([left, right]); await settle(); f.update([left, right]);
    assert.deepEqual(s.names(), ['left', 'right']);
    f.read(frame({ left: 1, right: 2, viewer: 9 }), null);
    assert.equal(f.at(right).pos[0], 2);
    assert.equal(f.at(left).pos[0], 1);
    assert.equal(s.asked.length, 2);
  },
  async 'a miss clears the last hit and does not borrow the other hand'() {
    const s = mock(), f = surfaceFinder(s), left = pointer('left'), right = pointer('right');
    f.update([left, right]); await settle();
    f.read(frame({ left: 1, right: 2 }), null);
    f.read(frame({ left: 1 }), null);
    assert.equal(f.at(right), null);
    assert.equal(f.at(null).pos[0], 1);
    f.read(frame({}), null);
    assert.equal(f.at(null), null);
  },
  async 'uses the viewer without a tracked pointer, and drops it when one comes'() {
    const s = mock(), f = surfaceFinder(s), tap = pointer('tap', 'screen'), hand = pointer('hand');
    f.update([tap]); await settle();
    assert.deepEqual(s.names(), ['viewer']);
    f.read(frame({ viewer: 5 }), null);
    assert.equal(f.at(tap).pos[0], 5);
    f.update([hand]); await settle();
    assert.deepEqual(s.names(), ['hand']);
    f.update([]); await settle();
    assert.deepEqual(s.names(), ['viewer']);
  },
  async 'falls back to the viewer when no pointer can hit-test'() {
    const s = mock({ refuse: ['hand'] }), f = surfaceFinder(s), hand = pointer('hand');
    f.update([hand]); await settle(); f.update([hand]); await settle();
    assert.deepEqual(s.names(), ['viewer']);
    for (let i = 0; i < 5; i++) { f.update([hand]); await settle(); }
    assert.deepEqual(s.asked, ['hand', 'viewer'], 'a refusal is not asked again every frame');
  },
  async 'close cancels everything, also a source that arrives late'() {
    const s = mock(), f = surfaceFinder(s);
    f.update([pointer('left')]); await settle();
    f.update([pointer('late')]);
    f.close(); await settle();
    assert.deepEqual(s.names(), []);
    f.update([pointer('after')]); await settle();
    assert.deepEqual(s.names(), []);
    assert.equal(f.size, 0);
  },
};
for (const [name, run] of Object.entries(tests)) { await run(); console.log('ok  ' + name); }
// The session's end and a finished placement both let go of the sources.
assert.match(js, /addEventListener\('end', \(\) => \{[^\n]*endSurfaces\(\)/);
