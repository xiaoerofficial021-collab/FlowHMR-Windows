import assert from 'node:assert/strict';
import { test } from 'node:test';
import { makeEdit } from '../tools/web/static/js/finger-detail.js';

function fixture() {
  let current = 0;
  const bones = Array.from({length:52}, () => ({
    quaternion: {toArray: () => [Math.sin(.1*current), 0, 0, Math.cos(.1*current)]},
  }));
  const rig = { sourceToTarget: bones.map((_, i) => i), apply(f) { current = f; return true; } };
  const actor = {meta: {shot_ids: [0,0,0,0,1,1]}};
  return {mesh: {skeleton: {bones}}, motion: {frames:6}, rig, actor};
}

const options = {side:0, digit:0, segment:1, start:1, end:2, fade:3, weight:1};
const api = {visible: () => true};

test('interpolate only inside the same shot using two untouched endpoints', () => {
  const entry = fixture();
  const edit = makeEdit(entry, api, {...options, kind:'bridge'});
  assert.equal(edit.fade, 0);
  assert.equal(edit.targets.length, 1);
  const [[joint, a, b]] = edit.targets;
  assert.equal(joint, 23);
  assert.deepEqual(a, [0,0,0,1]);
  assert.ok(Math.abs(b[0] - Math.sin(.3)) < 1e-9);
  assert.throws(() => makeEdit(entry, api, {...options, kind:'bridge', end:3}));
  assert.throws(() => makeEdit(entry, api, {...options, kind:'bridge', start:0}));
  assert.throws(() => makeEdit(entry, {visible:(_, f) => f !== 2}, {...options, kind:'bridge'}));
});

test('the two-link thumb does not claim the missing metacarpal', () => {
  const e = fixture();
  e.rig.sourceToTarget[34] = -1;
  const opt = {...options, digit:4, segment:-1, kind:'copy', sample:4};
  const result = makeEdit(e, api, opt);
  assert.deepEqual(result.targets.map(row => row[0]), [35,36]);
  assert.throws(() => makeEdit(e, api, {...opt,segment:0}));
  assert.throws(() => makeEdit(e, api, {...opt,sample:6}));
});

test('manual wrist rotation is bounded and independent of the other hand', () => {
  const e = fixture();
  const opt = {...options, side:1, digit:5, kind:'offset', axis:2, degrees:45};
  const [[joint,q]] = makeEdit(e, api, opt).targets;
  assert.equal(joint, 21);
  assert.ok(Math.abs(Math.hypot(...q)-1) < 1e-9 && q[2] > 0);
  assert.throws(() => makeEdit(e, api, {...opt,degrees:91}));
  assert.throws(() => makeEdit(e, api, {...opt,weight:0}));
  assert.throws(() => makeEdit(e, api, {...opt,start:3,end:1}));
});
