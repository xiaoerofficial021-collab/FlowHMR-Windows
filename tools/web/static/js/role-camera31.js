// Collect the same sparse body measurements for PMX preview and paired
// exports. All returned coordinates use source metres, never PMX model units.
import { Vector3, Matrix4 } from 'three';

const anchors = [16,17,18,19,20,21,1,2,4,5,7,8];

export async function collectRole31(asset, mesh, rig, motion, signal) {
  signal?.throwIfAborted();
  const scale = rig?.cameraRig?.scale;
  if (asset?.kind !== 'pmx' || !Number.isFinite(scale) || scale <= 0 ||
      !motion?.imageFit31 || motion.frames < 6) return null;
  const map = rig.sourceToTarget, bones = mesh.skeleton.bones, rest = asset.rest.bones;
  if (![0,15,...anchors].every(i => bones[map[i]] && rest[map[i]])) return null;
  const head = map[15], root = bones[map[0]], landmark = new Vector3().fromArray(rest[head].worldPosition);
  const width = new Vector3().fromArray(rest[map[16]].worldPosition)
    .distanceTo(new Vector3().fromArray(rest[map[17]].worldPosition));
  if (!(width > .008)) return null;
  const left = rest.find(b => b.name==='左目'), right = rest.find(b => b.name==='右目');
  const eyes = left && right && new Vector3().fromArray(left.worldPosition)
    .lerp(new Vector3().fromArray(right.worldPosition), .5);
  if (eyes && eyes.distanceTo(landmark)<.85*width) landmark.copy(eyes);
  else landmark.y += .16 * width;
  landmark.applyMatrix4(new Matrix4().fromArray(rest[head].worldMatrix).invert());
  const target = new Vector3(), src = new Vector3(), pt = new Vector3();
  const read = () => pt.sub(target).multiplyScalar(1/scale).add(src).toArray().map(x=>Math.round(x*1e6)/1e6);
  const step = Math.max(1, Math.ceil(motion.frames / 360)), data = [];
  let yieldAt = performance.now()+16;
  for (let f=0; f<motion.frames; f+=step) {
    signal?.throwIfAborted();
    if (!rig.apply(f)) return null;
    mesh.updateMatrixWorld(true);
    target.setFromMatrixPosition(root.matrixWorld);
    src.fromArray(motion.joints,f*156);
    pt.copy(landmark).applyMatrix4(bones[head].matrixWorld);
    const row=[read()];
    for (const j of anchors) {
      pt.setFromMatrixPosition(bones[map[j]].matrixWorld);
      row.push(read());
    }
    if (row.some(x=>x.some(t=>!Number.isFinite(t)))) return null;
    data.push(row);
    if (performance.now() >= yieldAt) {
      await new Promise(resolve=>setTimeout(resolve,0));
      yieldAt=performance.now()+16;
    }
  }
  return { step, data };
}
