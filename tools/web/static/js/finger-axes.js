import { Vector3 } from "three";

// PMX tail offsets often point at a display handle. Estimate the direction of
// each terminal phalanx once from the rest mesh, without changing the asset.
// Filter distant costume geometry and fall back when binding is ambiguous.
export function fingertipAxes(mesh, map, bind, origin, rotation, scale) {
  const out = new Map();
  const {position,skinIndex,skinWeight} = mesh.geometry?.attributes ?? {};
  if (!position || !skinIndex || !skinWeight || !skinWeight.getComponent ||
      position.count !== skinIndex.count || position.count !== skinWeight.count) return out;
  const groups = new Map();
  for (const base of [22,37]) for (let digit=0;digit<4;digit++) {
    const joint = base+3*digit+2;
    const bone = map[joint], prev = map[joint-1];
    if (!(bone>=0 && prev>=0 && bind[bone] && bind[prev]) || groups.has(bone)) continue;
    const axis = bind[bone].clone().sub(bind[prev]);
    const length = axis.length();
    if (!(length>1e-5)) continue;
    groups.set(bone,{axis:axis.normalize(),length,points:[]});
  }
  const point = new Vector3();
  for (let i=0;i<position.count;i++) for (let j=0;j<4;j++) {
    const bone = skinIndex.getComponent(i,j);
    const data = groups.get(bone);
    if (!data || !(skinWeight.getComponent(i,j) >= .60)) continue;
    point.fromBufferAttribute(position,i).multiplyScalar(scale).applyQuaternion(rotation)
      .add(origin).sub(bind[bone]);
    const reach = point.dot(data.axis);
    if (reach > 0 && reach < 1.80*data.length &&
        point.lengthSq()-reach*reach < .60*data.length*data.length) {
      data.points.push({reach,d:point.clone()});
    }
    break;
  }
  for (const [bone,{axis,length,points}] of groups) {
    if (points.length < 24) continue;
    points.sort((a,b)=>b.reach-a.reach);
    // Fade by depth instead of taking a fixed number of vertices from a
    // potentially asymmetric nail edge. Reject a lone protruding vertex.
    const top = Math.max(6,Math.round(.12*points.length));
    if (points[0].reach - points[5].reach > .16*length) continue;
    const centroid = new Vector3(), next = new Vector3();
    let weight = 0;
    for(const p of points){
      const distance = (points[0].reach-p.reach)/length;
      if (distance>.22) break;
      const w = Math.exp(-distance/.024);
      centroid.addScaledVector(p.d,w);
      weight += w;
    }
    if (weight<3.2) continue;
    for(let i=0;i<top;i++) next.add(points[i+top].d);
    centroid.multiplyScalar(1/weight);
    next.multiplyScalar(1/top);
    // Reject a stray cluster, a remote accessory or an unreliable skin axis.
    if (centroid.dot(axis) < .36*length || next.dot(axis) < .23*length ||
        centroid.length() > 1.72*length || centroid.angleTo(axis) > .44 ||
        centroid.angleTo(next) > .24) continue;
    out.set(bone,centroid);
  }
  return out;
}
