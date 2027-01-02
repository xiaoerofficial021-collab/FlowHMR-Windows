import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

const three = new URL("../tools/web/static/vendor/three/three.module.min.js", import.meta.url).href;
registerHooks({
  resolve(specifier, context, next) {
    return specifier === "three" ? { url: three, shortCircuit: true } : next(specifier, context);
  },
});
const { Group, Bone, Quaternion, Vector3 } = await import(three);
const { createPmxRetarget } = await import("../tools/web/static/js/pmx-retarget.js");

// A two-link PMX thumb is attached directly to the wrist. Only the omitted
// SMPL-H metacarpal rotates. Its movement must reach the first visible bone
// once, with no extra bend at the tip and no change to the wrist.
test("a two-link PMX thumb inherits the motion of its missing metacarpal once", () => {
  const names = ["hips","leftLeg","rightLeg","spine","leftKnee","rightKnee","spine1",
    "leftAnkle","rightAnkle","chest","leftToe","rightToe","neck","leftShoulder","rightShoulder",
    "head","leftArm","rightArm","leftElbow","rightElbow","左手首","右手首"];
  const parents = [-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19];
  const positions = [[0,1,0],[.1,.9,0],[-.1,.9,0],[0,1.1,0],[.1,.5,.02],[-.1,.5,.02],
    [0,1.25,0],[.1,.1,0],[-.1,.1,0],[0,1.4,0],[.1,.03,.1],[-.1,.03,.1],
    [0,1.52,0],[.1,1.45,0],[-.1,1.45,0],[0,1.65,0],[.2,1.45,0],[-.2,1.45,0],
    [.5,1.45,0],[-.5,1.45,0],[.8,1.45,0],[-.8,1.45,0]];
  for (const [side, sign] of [1,-1].entries()) {
    for (const [digit, name] of ["人指","中指","小指","薬指","親指"].entries()) {
      for (let part=0; part<3; part++) {
        const thumb = digit === 4;
        parents.push(part === 0 ? 20 + side : names.length - 1);
        positions.push([sign * ((thumb ? .83 : .9) + .03 * part), 1.45, [.03,0,-.03,-.015,.05][digit]]);
        names.push((side ? "右" : "左") + name + (thumb ? part : part + 1));
      }
    }
  }
  const mesh = new Group();
  const bones = [], skin = [], indices = [];
  mesh.skeleton = { bones:skin };
  for (const [j, name] of names.entries()) {
    if (j === 34 || j === 49) continue;
    const parent = j === 35 ? 20 : j === 50 ? 21 : parents[j];
    const index = indices[j] = bones.length;
    const node = new Bone();
    node.position.fromArray(positions[j]);
    if (parent >= 0) node.position.sub(new Vector3(...positions[parent]));
    (skin[indices[parent]] ?? mesh).add(node);
    skin.push(node);
    bones.push({ index, name, parent:indices[parent] ?? -1, pmx:{flags:4}, position:node.position.toArray(),
      worldPosition:positions[j], quaternion:[0,0,0,1], worldQuaternion:[0,0,0,1] });
  }
  const quaternions = new Float32Array(2*52*4);
  for (let i=3; i<quaternions.length; i+=4) quaternions[i]=1;
  const turn = new Quaternion().setFromAxisAngle(new Vector3(0,0,1), .51);
  for (const j of [34,35,36]) turn.toArray(quaternions, (52+j)*4);
  const joints = positions.concat(positions).flat();
  for (const j of [35,36]) {
    const base = new Vector3(...positions[34]);
    new Vector3(...positions[j]).sub(base).applyQuaternion(turn).add(base).toArray(joints, (52+j)*3);
  }
  const motion = { frames:2, rest:positions.flat(), joints, parents, quaternions, contacts:new Float32Array(8) };
  const solver = createPmxRetarget(mesh, { bones, unitScale:1 }, motion, {poseOffsets:{ikMode:"fk"}});
  assert.equal(solver.sourceToTarget[34], -1);
  assert.equal(solver.sourceToTarget[35], indices[35]);
  const pose = frame => {
    assert.ok(solver.apply(frame));
    return [20,35,36,50,51].map(j => skin[indices[j]].quaternion.clone());
  };
  const before = pose(0), after = pose(1);
  assert.ok(Math.abs(before[1].angleTo(after[1]) - .51) < 1e-6);
  for (const i of [0,2,3,4]) assert.ok(before[i].angleTo(after[i]) < 1e-6);
  pose(0).forEach((q,i) => assert.ok(before[i].angleTo(q) < 1e-6));

  // A correction should change one joint on one frame, exactly once, even
  // when the preview seeks repeatedly or the user undoes the edit.
  const saved = quaternions.slice();
  solver.handEdits.push({ kind:'offset', start:1, end:1, weight:1, fade:0,
    targets:[[35, new Quaternion().setFromAxisAngle(new Vector3(0,1,0), .2).toArray()]] });
  const changed = pose(1);
  assert.ok(Math.abs(after[1].angleTo(changed[1]) - .2) < 1e-6);
  for (const i of [0,2,3,4]) assert.ok(after[i].angleTo(changed[i]) < 1e-6);
  pose(0).forEach((q,i) => assert.ok(before[i].angleTo(q) < 1e-6));
  pose(1).forEach((q,i) => assert.ok(changed[i].angleTo(q) < 1e-6));
  solver.handEdits.pop();
  pose(1).forEach((q,i) => assert.ok(after[i].angleTo(q) < 1e-6));
  assert.deepEqual(quaternions, saved);
});
