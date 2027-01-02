// Paired fingertip contacts for a PMX body. Only the observed 2-D landmarks
// decide whether a heart gesture exists. Keep this deterministic under seeks.
import { Matrix3, Quaternion, Vector3 } from "three";

const smooth31=x=>{ x=Math.min(1,Math.max(0,x)); return x*x*(3-2*x); };
const clamp31=(x,a,b)=>Math.max(a,Math.min(b,x));

// Input order is anatomical left, right. Each block stores wrist, thumb,
// index, middle, ring, little, in original-frame pixels. A palm is measured
// from the wrist to the base of the index, independently of video resolution.
function measure31(g,f) {
  const x=g.xy, b=f*84, c=b+42;
  if (g.measured && !(g.measured[2*f]>.5 && g.measured[2*f+1]>.5)) return null;
  if (g.reliability && !(Math.min(g.reliability[2*f],g.reliability[2*f+1])>.06)) return null;
  const gap=(i,j)=>Math.hypot(x[i]-x[j],x[i+1]-x[j+1]);
  const p0=gap(b,b+10), p1=gap(c,c+10), m=.5*(p0+p1);
  if (!(Math.min(p0,p1)>5 && Math.min(p0,p1)>.45*Math.max(p0,p1))) return null;
  const span=gap(b,c), d=span/m;
  if (!(d>1.55 && d<7.7)) return null;
  const u=(x[b]-x[c])/span/m, v=(x[b+1]-x[c+1])/span/m;
  const along=(i,j)=>(x[i]-x[j])*u+(x[i+1]-x[j+1])*v;
  const up=(i,j)=>(x[i]-x[j])*v-(x[i+1]-x[j+1])*u;
  const height=.5*(up(b+16,b+8)+up(c+16,c+8));
  const sign=height<0?-1:1;
  const arch=i=>sign*up(i+12,i+16);
  const facing=Math.min(along(b,b+16),along(c+16,c),along(b,b+8),along(c+8,c));
  const open=.5*(along(b+16,c+16)+along(b+8,c+8));
  const spread=Number.isFinite(open) && open>-.24 && open<6
    ? {clearance:clamp31(open*.75,0,1.26),confidence:smooth31((facing+.16)/.95)}
    : null;
  // A crossing or closed fist is not a heart. Require two distinct clusters,
  // both index arches above the tips, and both hands pointing inward.
  if (!(d<4.8 && Math.abs(height)>.38 && Math.abs(height)<1.48 &&
        arch(b)>.024 && arch(c)>.024 && arch(b)+arch(c)>.23 &&
        sign*up(b+12,b)>.30 && sign*up(c+12,c)>.30 &&
        along(b,b+16)>.48 && along(c+16,c)>.48 && facing>.45 &&
        along(b+12,b+16)>.025 && along(c+16,c+12)>.025 &&
        Math.abs(along(b+16,b+8)+along(c+16,c+8))<.94)) return spread;
  const thumb=gap(b+8,c+8)/m, index=gap(b+16,c+16)/m;
  if (!(thumb<1.15 && index<1.15)) return spread;
  return {...spread,height:Math.abs(height),tight:thumb<.30 && index<.29,
          near:thumb<.56 && index<.56,quality:Math.max(0,1-.72*Math.max(index,thumb))};
}

function contacts31(motion) {
  const n=motion.frames, g=motion.guide31;
  const weight=new Float32Array(n), heights=new Float32Array(n);
  const spread=new Float32Array(n), clearance=new Float32Array(n);
  const screenAxis=new Float32Array(2*n), sample=new Int32Array(n);
  if (!g?.xy || g.xy.length!==n*84 || (g.measured && g.measured.length!==2*n) ||
      (g.reliability && g.reliability.length!==2*n) || (g.cut && g.cut.length!==n))
    return {weight,heights,spread,clearance,screenAxis,sample};
  // A transition hold duplicates one pose, so it cannot count as another
  // confirmation. Reuse the same correction and camera basis on every copy.
  const frames=[];
  const held=i=>{
    if(g.cut?.[i])return g.cut[i]===2;
    const q=motion.quaternions;
    if(q?.length!==208*n)return false;
    for(let j=i*208;j<(i+1)*208;j++)if(q[j]!==q[j-208])return false;
    return true;
  };
  for(let i=0;i<n;i++){
    sample[i]=i>0 && held(i) ? sample[i-1] : i;
    if(sample[i]===i)frames.push(i);
  }
  const obs=frames.map(i=>measure31(g,i));
  // Require repeated dual contact. Bridge at most two missing measurements
  // between confirmations. The envelope also fades through approach/release
  // without mixing either gestures or smoothing windows across a camera cut.
  for (let start=0,end=0;start<frames.length;start=end) {
    end=start+1;
    while(end<frames.length && !(g.cut?.[frames[end]]>.5))end++;
    const hits=[];
    for(let f=start;f<end;f++) if (obs[f]?.tight) hits.push(f);
    for (let a=0,b=0;a<hits.length;a=b) {
      b=a+1;
      while(b<hits.length && hits[b]-hits[b-1]<=3) b++;
      if (b-a<3 || b-a<.48*(hits[b-1]-hits[a]+1)) continue;
      const lo=hits[a], hi=hits[b-1];
      for(let f=Math.max(start,lo-8); f<=Math.min(end-1,hi+6); f++) {
        const w=Math.min(smooth31((f-lo+5)/6),smooth31((hi-f+4)/6));
        // During approach and release the video may still show two separate
        // hands. Use only an outward screen-space bound, never pull tips
        // together from that evidence alone.
        let strength=0,space=0;
        if(w<1 && obs[f]){
          for(let k=Math.max(start,f-1);k<=Math.min(end-1,f+1);k++) {
            const t=(k===f ? .6 : .2)*(obs[k]?.confidence??0);
            strength+=t;
            space+=t*(obs[k]?.clearance??0);
          }
        }
        const edge=strength*Math.min(smooth31((f-lo+9)/5),smooth31((hi-f+7)/4));
        const active=Math.max(w,.02*edge);
        const frame=frames[f];
        if(active<=weight[frame])continue;
        spread[frame]=edge;
        clearance[frame]=strength>0 ? space/strength : 0;
        weight[frame]=active;
        // Reject isolated wrist-line noise in the image before fitting
        // the roll of the joined hands. The unit vectors also avoid any
        // wraparound when the source is mirrored or rotated.
        let sx=0,sy=0;
        for(let k=Math.max(start,f-3);k<=Math.min(end-1,f+3);k++){
          if(!obs[k]?.confidence)continue;
          const i=frames[k]*84, x=g.xy[i]-g.xy[i+42],y=g.xy[i+1]-g.xy[i+43];
          const t=obs[k].confidence*(4-Math.abs(f-k))/Math.hypot(x,y);
          sx+=x*t; sy+=y*t;
        }
        screenAxis[2*frame]=sx;
        screenAxis[2*frame+1]=sy;
        if(!w)continue;
        let sum=0,den=0;
        for(let k=Math.max(lo,f-5);k<=Math.min(hi,f+5);k++) {
          if(!obs[k]?.near)continue;
          const t=obs[k].quality*(6-Math.abs(k-f));
          den+=t; sum+=t*obs[k].height;
        }
        if (!den)continue;
        heights[frame]=clamp31(sum/den,.49,1.15);
      }
    }
  }
  for(let i=0;i<n;i++)weight[i]=weight[sample[i]];
  return {weight,heights,spread,clearance,screenAxis,sample};
}

export function contactWeights31(motion) { return contacts31(motion).weight; }

export function makePair31(ctx) {
  const contact=contacts31(ctx.motion);
  if(!contact.weight.some(w=>w>0))return null;
  return buildPair31(ctx,contact);
}

const V31=()=>new Vector3(), Q31=()=>new Quaternion();
const delta31=(a,b)=>V31().subVectors(a,b);
function axes31(q,rotation) {
  const theta=rotation.length();
  return theta<1e-8 ? q.identity() : q.setFromAxisAngle(rotation.clone().divideScalar(theta),theta);
}

// A bone tail is often just a display handle. Measure the distal pad from
// confidently skinned vertices inside a terminal-phalanx-sized cylinder.
// This only runs for clips that have an observed paired contact.
function pads31({mesh,map,bindPosition:bp,bindRotation:br,meshPosition,meshRotation,scale,handReference}) {
  const pads=new Map();
  for(const j of [24,36,39,51]) {
    const i=map[j], axis=delta31(bp[i],bp[map[j-1]]), length=axis.length();
    if (!(length>1e-5))return null;
    const nominal=handReference.tailDirection(i);
    const valid=nominal && nominal.length()>.4*length && nominal.length()<1.7*length &&
                axis.angleTo(nominal)<.65;
    const inv=br[i].clone().invert();
    const tip=(valid?nominal.clone():axis.clone().multiplyScalar(.92)).applyQuaternion(inv);
    pads.set(i,{axis:axis.normalize(),length,inv,tip,vertices:[]});
  }
  const {position,skinIndex,skinWeight}=mesh.geometry?.attributes??{};
  if (!position||!skinIndex?.getComponent||!skinWeight?.getComponent||
      position.count!==skinIndex.count||position.count!==skinWeight.count) return pads;
  const p=V31();
  for(let id=0;id<position.count;id++)for(let k=0;k<4;k++) {
    const i=skinIndex.getComponent(id,k), a=pads.get(i);
    if(!a || !(skinWeight.getComponent(id,k)>=.62))continue;
    p.fromBufferAttribute(position,id).multiplyScalar(scale).applyQuaternion(meshRotation)
      .add(meshPosition).sub(bp[i]);
    const reach=p.dot(a.axis), r2=p.lengthSq()-reach*reach;
    if(reach>.21*a.length&&reach<1.76*a.length&&r2<.58*a.length*a.length)
      a.vertices.push({p:p.clone().applyQuaternion(a.inv),reach});
    break;
  }
  for(const a of pads.values()){
    const v=a.vertices;
    v.sort((i,j)=>j.reach-i.reach);
    if(v.length<18 || v[0].reach-v[4].reach>.16*a.length ||
       v[4].reach<.42*a.length || v[4].reach>1.65*a.length) {a.vertices=[];continue;}
    a.vertices=v.filter(t=>t.reach>.44*v[3].reach);
  }
  return pads;
}

// Evaluate pad support towards its partner, with a distal bias so a palm
// cannot satisfy this constraint merely by grazing the side of a finger.
function sensor31(pad,q,inward) {
  if(!pad.vertices.length)return pad.tip.clone();
  const d=inward.clone().applyQuaternion(q.clone().invert());
  let high=-Infinity;
  for(const v of pad.vertices)high=Math.max(high,v.p.dot(d)+.31*v.reach);
  const point=V31(); let sum=0;
  for(const v of pad.vertices){
    const u=(v.p.dot(d)+.31*v.reach-high)/pad.length;
    if(u<-.17)continue;
    const w=Math.exp(u/.021);
    point.addScaledVector(v.p,w); sum+=w;
  }
  return sum>0?point.divideScalar(sum):pad.tip.clone();
}

// Parameterise each side by wrist swing, one shared MCP flexion about
// the knuckle line, and thumb opposition. This initial contact solve leaves
// PIP and DIP alone. The later silhouette fit can flex each hinge separately.
function hand31(ctx,pads,s,axis) {
  const {map,worldPosition:p,worldRotation:q}=ctx;
  const base=22+s*15, wr=map[20+s], i=map[base], t=map[base+12];
  const palm=p[i].distanceTo(p[wr]);
  const inward=axis.clone().multiplyScalar(s===0?-1:1);
  const index=map[base+2], thumb=map[base+14];
  const hinge=delta31(p[i],p[map[base+6]]);
  const shaft=delta31(p[map[base+1]],p[i]).normalize();
  hinge.addScaledVector(shaft,-hinge.dot(shaft));
  if(!(hinge.length()>.15*palm&&palm>1e-4))return null;
  hinge.normalize();
  const w=V31(),t0=V31(), qw=Q31(), qi=Q31(), qt=Q31();
  const origI=delta31(p[i],p[wr]),origT=delta31(p[t],p[wr]);
  const offI=V31(),offT=V31(),di=V31(),dt=V31(),sep=V31(),centre=V31();
  let angle=0;
  const fk=()=>{
    di.copy(offI).applyQuaternion(qi); dt.copy(offT).applyQuaternion(qt);
    sep.subVectors(origI,origT).add(di).sub(dt);
    centre.copy(origI).add(origT).add(di).add(dt).multiplyScalar(.5).applyQuaternion(qw).add(p[wr]);
  };
  const refresh=()=>{
    for(const [b,root,target,local] of [[index,i,offI,qi],[thumb,t,offT,qt]]){
      const rot=qw.clone().multiply(local).multiply(q[b]);
      target.copy(sensor31(pads.get(b),rot,inward)).applyQuaternion(q[b]).add(p[b]).sub(p[root]);
    }
    fk();
  };
  refresh();
  const relative=()=>sep.clone().applyQuaternion(qw);
  const partial=(amount)=>{
    const wristTurn=Q31().slerp(qw,amount);
    const tip=(off,turn,base)=>off.clone().applyQuaternion(Q31().slerp(turn,amount))
      .add(base).applyQuaternion(wristTurn).add(p[wr]);
    return [tip(offI,qi,origI),tip(offT,qt,origT)];
  };
  // Small damped least-squares solve of J*J^T (3x3). Angular limits are
  // absolute with respect to the original sampled pose, never cumulative.
  const normal=new Matrix3(), e=V31(), a=V31();
  const solve=(target,iterations)=>{
    const wrist=.22**2, flex=.31**2, thumb=.34**2;
    for(let k=0;k<iterations;k++) {
      e.copy(target).applyQuaternion(qw.clone().invert()).sub(sep);
      if(e.lengthSq()<.000045*palm*palm)break;
      a.crossVectors(hinge,di);
      const J=normal.elements;
      normal.set(0,0,0,0,0,0,0,0,0);
      const diag=wrist*sep.lengthSq()+thumb*dt.lengthSq()+(.17*palm)**2;
      for(let i=0;i<3;i++)for(let j=0;j<3;j++){
        J[i*3+j]=(i===j?diag:0)-
            wrist*sep.getComponent(i)*sep.getComponent(j)-
            thumb*dt.getComponent(i)*dt.getComponent(j)+flex*a.getComponent(i)*a.getComponent(j);
      }
      e.applyMatrix3(normal.invert()).multiplyScalar(.84);
      angle=clamp31(angle+flex*a.dot(e),-.36,.36);
      w.addScaledVector(a.crossVectors(sep,e),wrist).clampLength(0,.28);
      t0.addScaledVector(a.crossVectors(dt,e),-thumb).clampLength(0,.52);
      axes31(qw,w);axes31(qt,t0);qi.setFromAxisAngle(hinge,angle);
      fk();
    }
  };
  const turn=(changes,amount,tilt)=>{
    const wristTurn=Q31().slerp(qw,amount).premultiply(tilt);
    changes.set(wr,wristTurn.clone().multiply(q[wr]));
    changes.set(t,wristTurn.clone().multiply(Q31().slerp(qt,amount)).multiply(q[t]));
    for(const offset of [0,3,6,9]) {
      const bone=map[base+offset];
      if(bone>=0) changes.set(bone,wristTurn.clone().multiply(Q31().setFromAxisAngle(hinge,angle*amount)).multiply(q[bone]));
    }
  };
  return {s,wr,palm,refresh,relative,solve,centre,turn,partial};
}

// Solve a wrist translation with fixed upper/lower arm lengths, keeping
// the old elbow pole. Reorient the wrist in world coordinates afterwards.
function place31(ctx,s,move,changes) {
  const {worldPosition:p,worldRotation:q,map}=ctx;
  const i=map[16+s],j=map[18+s],k=map[20+s];
  const u=delta31(p[j],p[i]), v=delta31(p[k],p[j]);
  const goal=delta31(p[k],p[i]).add(move);
  const a=u.length(),b=v.length(),d=goal.length();
  if(!(a>1e-5&&b>1e-5&&d>Math.abs(a-b)+1e-5))return false;
  const r=Math.min(d,(a+b)*.9999), along=(a*a-b*b+r*r)/(2*r);
  const axis=goal.divideScalar(d),pole=u.clone().addScaledVector(axis,-u.dot(axis));
  if(!(pole.lengthSq()>.0005*a*a))return false;
  const elbow=pole.normalize().multiplyScalar(Math.sqrt(Math.max(0,a*a-along*along))).addScaledVector(axis,along);
  const forearm=axis.multiplyScalar(r).sub(elbow);
  for(const [bone,old,next] of [[i,u,elbow],[j,v,forearm]]) {
    const rot=Q31().setFromUnitVectors(old.normalize(),next.normalize());
    if(!(rot.w>Math.cos(.74/2)))return false;
    changes.set(bone,rot.multiply(q[bone]));
  }
  return true;
}

// Apply only after BOTH sides solved. Keep authored FK rotations and PMX
// grant deltas separate, just as the common preview/VMD path does.
export function commit31(ctx,changes) {
  const {order,parents,localWithEdit,scale,worldPosition:p,worldRotation:q,localRotation:local,
    grants,appendRotation,bindRotation,bones,sourceForBone}=ctx;
  const touched=new Set();
  for(const i of order) {
    const parent=parents[i],driver=grants[i],desired=changes.get(i);
    if(!desired && !touched.has(parent) && !touched.has(driver)) continue;
    const parentQ=parent>=0?q[parent]:ctx.meshRotation;
    const parentP=parent>=0?p[parent]:ctx.meshPosition;
    if(driver>=0 && touched.has(driver)) {
      const append=appendRotation[i], unmapped=sourceForBone[i]<0;
      if(unmapped)local[i].multiply(append.clone().invert());
      const basis=bindRotation[i].clone().invert().multiply(bindRotation[driver]);
      const delta=basis.clone().multiply(Q31().fromArray(bones[driver].quaternion).invert())
        .multiply(local[driver]).multiply(basis.invert()).normalize();
      const ratio=bones[i].pmx.grant.ratio;
      append.identity().slerp(delta,ratio).normalize();
      if(unmapped)local[i].multiply(append).normalize();
    }
    if(desired)local[i].copy(parentQ).invert().multiply(desired).normalize();
    q[i].multiplyQuaternions(parentQ,local[i]).normalize();
    localWithEdit(i,p[i]).multiplyScalar(scale).applyQuaternion(parentQ).add(parentP);
    touched.add(i);
  }
}

// Return the observed wrist-to-wrist screen direction in rig coordinates.
// Projecting onto the full 3-D wrist vector can hide intersecting fingers
// when one hand lies closer to the camera than the other.
function screen31(g,f,axis,screenAxis) {
  if(!g.P || !g.lens)return axis;
  const k=f*4,t=f*12;
  const dx=screenAxis[2*f],dy=screenAxis[2*f+1];
  const [fx,fy,cx,cy]=g.lens.subarray(k,k+4);
  if(!(fx>1 && fy>1 && Math.hypot(dx,dy)>1))return null;
  const z=V31().fromArray(g.P,t+8);
  const side=V31().fromArray(g.P,t).addScaledVector(z,-cx).multiplyScalar(dx/fx);
  side.addScaledVector(V31().fromArray(g.P,t+4).addScaledVector(z,-cy),dy/fy).normalize();
  return side.dot(axis)>.52 ? side : null;
}

// A contact point alone does not specify the finger arch. Refit the actual
// phalanges against each side's own image landmarks after contact IK. All
// mid/distal corrections are scalar flexions about the current hinge normal.
function archGuide31(g,frame,contact) {
  if(!g.P||!g.lens)return null;
  const j=4*frame,t=12*frame;
  const [fx,fy,cx,cy]=g.lens.subarray(j,j+4);
  if(!(fx>1&&fy>1))return null;
  const z=V31().fromArray(g.P,t+8);
  const x=V31().fromArray(g.P,t).addScaledVector(z,-cx).divideScalar(fx);
  const y=V31().fromArray(g.P,t+4).addScaledVector(z,-cy).divideScalar(fy);
  if(![x,y,z].every(a=>Math.abs(a.lengthSq()-1)<.025))return null;
  const xy=new Float64Array(84),a=g.xy;
  let total=0;
  for(const sign of [-1,1]){
    for(let d=sign<0?0:1;d<=5;d++){
      const f=frame+sign*d;
      if(f<0||f>=contact.weight.length||d&&g.cut?.[sign<0?f+1:f]===1)break;
      if(contact.sample[f]!==f||!measure31(g,f)?.near)continue;
      const b=f*84,c=b+42;
      const span=Math.hypot(a[b]-a[c],a[b+1]-a[c+1]);
      const u=.5*(a[b]+a[c]),v=.5*(a[b+1]+a[c+1]);
      const w=Math.exp(-.14*d*d);
      let good=true;
      for(let k=0;k<84;k+=2)if(!(Math.hypot(a[b+k]-u,a[b+k+1]-v)<1.25*span)){good=false;break;}
      if(!good)continue;
      for(let k=0;k<84;k+=2){
        xy[k]+=w*(a[b+k]-u)/span;
        xy[k+1]+=w*(a[b+k+1]-v)/span;
      }
      total+=w;
    }
  }
  if(total<.25)return null;
  for(let k=0;k<84;k++)xy[k]/=total;
  return {x,y,z,xy};
}

// Solve the regularized least-squares normal equations by Cholesky factorization.
function factor31(H,g,n) {
  for(let i=0;i<n;i++){
    const r=i*n;
    for(let j=0;j<=i;j++){
      let v=H[r+j];
      for(let k=0;k<j;k++)v-=H[r+k]*H[j*n+k];
      if(j===i){
        if(!(v>1e-12))return false;
        H[r+j]=Math.sqrt(v);
      }else H[r+j]=v/H[j*n+j];
    }
    for(let k=0;k<i;k++)g[i]-=H[r+k]*g[k];
    g[i]/=H[r+i];
  }
  for(let i=n-1;i>=0;i--){
    for(let k=i+1;k<n;k++)g[i]-=H[k*n+i]*g[k];
    g[i]/=H[i*n+i];
  }
  return true;
}

// Saturated angles consume part of the available tip displacement; solve
// the remaining variables again instead of clipping an unconstrained step.
function boundedStep31(H,rhs,controls,A,b,lock) {
  const n=controls.length;
  lock.fill(NaN);
  for(let pass=0;pass<=n;pass++){
    A.set(H);b.set(rhs);
    for(let i=0;i<n;i++){
      if(!Number.isFinite(lock[i]))continue;
      for(let j=0;j<n;j++){
        const k=Math.max(i,j)*n+Math.min(i,j);
        if(!Number.isFinite(lock[j]))b[j]-=A[k]*lock[i];
        A[k]=0;
      }
      A[i*n+i]=1;
      b[i]=lock[i];
    }
    if(!factor31(A,b,n))return false;
    let worst=0,hit=-1,target=0;
    for(let k=0;k<n;k++){
      if(Number.isFinite(lock[k]))continue;
      const c=controls[k],next=c.value+b[k],limit=clamp31(next,c.lo,c.hi);
      const excess=Math.abs(next-limit)/c.sigma;
      if(excess>worst){worst=excess;hit=k;target=limit-c.value;}
    }
    if(hit<0)return true;
    lock[hit]=target;
  }
  return false;
}

function fitArch31(ctx,pads,s,guide,width,axis,amount,changes) {
  const {map,worldPosition:p,worldRotation:q,bindRotation:br,handReference:ref}=ctx;
  const {x,y,z,xy}=guide;
  const wr=map[20+s],base=22+s*15;
  const bone=[wr],rest=[V31()],inward=axis.clone().multiplyScalar(s===0?-1:1);
  for(const digit of [4,0,1,3,2]){
    const b=base+3*digit;
    if(!(map[b]>=0&&map[b+1]>=0&&map[b+2]>=0&&ref.descends(map[b],wr)&&
         ref.descends(map[b+1],map[b])&&ref.descends(map[b+2],map[b+1])))return false;
    for(let j=b;j<=b+2;j++){
      bone.push(map[j]);
      rest.push(delta31(p[map[j]],p[wr]));
    }
    const i=map[b+2],pad=pads.get(i);
    let tip;
    // A contact sensor moves around the pad when the finger rolls. Its
    // location must not define the flexion axis of the terminal phalanx.
    if(pad)tip=pad.tip.clone();
    else {
      const shaft=delta31(ctx.bindPosition[i],ctx.bindPosition[map[b+1]]);
      tip=ref.tailDirection(i);
      if(!tip||!(tip.length()>.35*shaft.length()&&tip.length()<1.75*shaft.length()&&tip.angleTo(shaft)<.55))
        tip=shaft.multiplyScalar(.92);
      tip.applyQuaternion(br[i].clone().invert());
    }
    rest.push(tip.applyQuaternion(q[i]).add(rest[rest.length-1]));
    bone.push(-1);
  }
  const anchors={};
  for(const k of [4,8]){
    const i=bone[k-1],pad=pads.get(i);
    anchors[k]=sensor31(pad,q[i],inward).applyQuaternion(q[i]).add(rest[k-1]);
  }
  anchors[4].addScaledVector(inward,-.0018*width);
  const controls=[],byJoint=rest.map(()=>[]);
  function add(j,end,axis,sigma,lo,hi=-lo,move=false){
    if(!(axis.lengthSq()>1e-10))return;
    const c={j,end,axis:axis.clone().normalize(),world:V31(),sigma,lo,hi,move,value:0};
    controls.push(c);byJoint[j].push(c);
  }
  for(const a of [x,y,z])add(0,20,a,.034,-.07,.07,true);
  for(const a of [x,y,z])add(0,20,a,.08,-.175);
  const knuckle=delta31(rest[5],rest[17]).normalize();
  for(const k of [1,5,9,13,17]){
    const u=delta31(rest[k+1],rest[k]).normalize();
    const v=delta31(rest[k+2],rest[k+1]).normalize();
    const w=delta31(rest[k+3],rest[k+2]).normalize();
    const a=u.clone().cross(v),b=v.clone().cross(w);
    const pip=u.angleTo(v),dip=v.angleTo(w);
    if(k===1){
      for(const h of [x,y,z])add(k,k+3,h,.08,-.17);
      if(pip>.07)add(k+1,k+3,a,.175,-Math.min(.35,pip+.015),.05);
      if(dip>.10)add(k+2,k+3,b,.115,-.18,.04);
    }else{
      const flex=knuckle.clone().addScaledVector(u,-knuckle.dot(u)).normalize();
      add(k,k+3,flex,.235,-.39);
      add(k,k+3,flex.clone().cross(u),.052,-.09);
      if(pip>.10&&Math.abs(a.clone().normalize().dot(flex))>.64)
        add(k+1,k+3,a,.15,Math.max(-.26,.04-pip),Math.max(0,Math.min(.26,1.82-pip)));
      if(dip>.09&&Math.abs(b.clone().normalize().dot(flex))>.6)
        add(k+2,k+3,b,.105,Math.max(-.185,.035-dip),Math.max(0,Math.min(.185,1.27-dip)));
    }
  }
  const n=controls.length,H=new Float64Array(n*n),rhs=new Float64Array(n);
  const A=H.slice(),step=rhs.slice(),lock=rhs.slice();
  const chain=rest.map(()=>Q31()),pose=rest.map(()=>V31());
  const parent=rest.map((_,k)=>k%4===1?0:k-1);
  const qstep=Q31(),d=V31();
  const fk=()=>{
    for(let k=0;k<21;k++){
      const par=parent[k];
      if(k===0){chain[k].identity();pose[k].set(0,0,0);}
      else{
        if(k===4||k===8){
          const i=bone[par],rot=chain[par].clone().multiply(q[i]);
          pose[k].copy(sensor31(pads.get(i),rot,inward)).applyQuaternion(rot).add(pose[par]);
        }else pose[k].subVectors(rest[k],rest[par]).applyQuaternion(chain[par]).add(pose[par]);
        chain[k].copy(chain[par]);
      }
      for(const c of byJoint[k]){
        if(c.move){pose[k].addScaledVector(c.axis,width*c.value);continue;}
        c.world.copy(c.axis).applyQuaternion(chain[k]);
        chain[k].multiply(qstep.setFromAxisAngle(c.axis,c.value));
      }
    }
  };
  const side=s*42,mid=delta31(p[wr],p[map[21-s]]).multiplyScalar(.5);
  const target=rest.map((_,i)=>[xy[side+i*2]*width-mid.dot(x),xy[side+i*2+1]*width-mid.dot(y)]);
  const J=rest.map(()=>controls.map(()=>V31()));
  const grad=new Float64Array(n);
  const submit=(error,scale)=>{
    for(let k=0;k<n;k++){
      const val=grad[k];
      if(!val)continue;
      const m=val*scale;
      rhs[k]+=m*error;
      for(let l=0;l<=k;l++)H[k*n+l]+=m*grad[l];
    }
  };
  const row=(i,j,dir,goal,exposure)=>{
    const error=goal-pose[i].dot(dir)+(j<0?0:pose[j].dot(dir));
    for(let k=0;k<n;k++)grad[k]=J[i][k].dot(dir)-(j<0?0:J[j][k].dot(dir));
    submit(error,1/(width*exposure)**2);
  };
  // Match the turn of the two visible segments independently of focal
  // length and projected bone length. Near edge-on segments carry less
  // angular information and must not drive a large correction.
  const bend=(i,sigma)=>{
    let e=0,trust=1;
    grad.fill(0);
    for(const j of [i,i+1]){
      const a=pose[j].dot(x)-pose[j-1].dot(x),b=pose[j].dot(y)-pose[j-1].dot(y);
      const u=target[j][0]-target[j-1][0],v=target[j][1]-target[j-1][1];
      const len=Math.min(Math.hypot(a,b),Math.hypot(u,v))/width;
      if(!(len>.025))return;
      trust=Math.min(trust,smooth31((len-.025)/.035));
      const sign=j===i?-1:1;
      const d=Math.atan2(a*v-b*u,a*u+b*v);
      e+=sign*d;
      const normal=y.clone().multiplyScalar(a).addScaledVector(x,-b).multiplyScalar(sign/(a*a+b*b));
      for(let k=0;k<n;k++)grad[k]+=J[j][k].dot(normal)-J[j-1][k].dot(normal);
    }
    submit(clamp31(Math.atan2(Math.sin(e),Math.cos(e)),-.4,.4),trust/(sigma*sigma));
  };
  for(let pass=0;pass<6;pass++){
    fk();H.fill(0);
    for(let k=0;k<n;k++){
      const c=controls[k],prior=1/c.sigma**2;
      H[k*n+k]=prior+1;
      rhs[k]=-c.value*prior;
      if(c.move)for(let i=0;i<=20;i++)J[i][k].copy(c.axis).multiplyScalar(width);
      else for(let i=c.j+1;i<=c.end;i++)J[i][k].crossVectors(c.world,d.subVectors(pose[i],pose[c.j]));
    }
    for(let i=0;i<21;i++){
      const k=parent[i];
      for(const [dir,index] of [[x,0],[y,1]]){
        row(i,-1,dir,target[i][index],i===0 ? .014 : i<=8 ? .018 : .020);
        if(i>=18)row(i,i-4,dir,.80*(target[i][index]-target[i-4][index]),.017);
      }
      if(k>0){
        const dx=target[i][0]-target[k][0],dy=target[i][1]-target[k][1];
        if(Math.hypot(dx,dy)>.025*width){
          const normal=x.clone().multiplyScalar(dy).addScaledVector(y,-dx).normalize();
          row(i,k,normal,0,i<=4 ? .011 : i<=8 ? .008 : .015);
        }
      }
    }
    bend(2,.16);bend(3,.15);
    for(const i of [6,7,10,11,14,15,18,19])bend(i,i<=7 ? .034 : .125);
    // Preserve the order and lateral clearance of neighbouring digits,
    // including when their visible silhouettes overlap. Only the MCP can
    // provide splay; the two interphalangeal joints remain pure hinges.
    for(const k of [5,9,13]){
      const across=delta31(pose[k+4],pose[k]),gap=across.length();
      across.normalize();
      for(let m=1;m<=3;m++){
        const i=k+m,l=i+4,base=gap*(m===1 ? .99 : m===2 ? .89 : .77);
        const actual=pose[l].dot(across)-pose[i].dot(across);
        const free=Math.max(0,actual-base);
        row(l,i,across,base+free,.0034+free/width);
      }
    }
    for(const i of [4,8])for(const dir of [x,y,z])row(i,-1,dir,anchors[i].dot(dir)+guide.shift[i].dot(dir),.0015);
    if(!boundedStep31(H,rhs,controls,A,step,lock))return false;
    for(let k=0;k<n;k++){
      const c=controls[k];
      c.value=clamp31(c.value+.84*step[k],c.lo,c.hi);
    }
  }
  for(const c of controls)c.value*=amount;
  fk();
  if([4,8].some(i=>!(pose[i].distanceTo(anchors[i].clone().addScaledVector(guide.shift[i],amount))<.025*width)))return false;
  if(!place31(ctx,s,pose[0],changes))return false;
  for(let i=0;i<21;i++)if(bone[i]>=0)changes.set(bone[i],chain[i].clone().multiply(q[bone[i]]).normalize());
  return true;
}

function refineArches31(ctx,pads,frame,contact,weight) {
  const guide=archGuide31(ctx.motion.guide31,frame,contact);
  if(!guide)return;
  const {map,worldPosition:p}=ctx;
  const axis=delta31(p[map[20]],p[map[21]]);
  const width=Math.hypot(axis.dot(guide.x),axis.dot(guide.y));
  if(!(width>.6*axis.length()&&width>1e-4))return;
  axis.normalize();
  const {x,y,xy}=guide;
  guide.shift={};
  for(const i of [4,8]){
    const centre=V31();
    for(const s of [0,1]){
      const j=map[(i===4?36:24)+s*15],q=ctx.worldRotation[j];
      const pad=sensor31(pads.get(j),q,axis.clone().multiplyScalar(s===0?-1:1));
      centre.add(pad.applyQuaternion(q).add(p[j]).sub(p[map[20+s]]));
    }
    centre.multiplyScalar(.5);
    const dx=.5*width*(xy[i*2]+xy[i*2+42])-centre.dot(x);
    const dy=.5*width*(xy[i*2+1]+xy[i*2+43])-centre.dot(y);
    guide.shift[i]=x.clone().multiplyScalar(dx).addScaledVector(y,dy)
      .clampLength(0,.086*width).multiplyScalar(.8);
  }
  const changes=new Map();
  for(const s of [0,1])if(!fitArch31(ctx,pads,s,guide,width,axis,weight,changes))return;
  commit31(ctx,changes);
}

// Find the signed travel along the wrist line that makes the two distal
// convex supports meet. Maximise their separating-plane gap over normals
// n=axis+a*u+b*v. Since dot(n,axis)=1 the answer is already a translation.
function padGap31(ctx,pads,j,axis,u,v) {
  const {map,worldPosition:p,worldRotation:q}=ctx;
  const ends=[];
  for(const s of [0,1]){
    const b=map[j+s*15],points=pads.get(b).vertices;
    if(!points.length)return null;
    ends.push(points.map(t=>t.p.clone().applyQuaternion(q[b]).add(p[b])));
  }
  const n=V31();
  const gap=(a,b)=>{
    n.copy(axis).addScaledVector(u,a).addScaledVector(v,b);
    let l=Infinity,r=-Infinity;
    for(const point of ends[0])l=Math.min(l,point.dot(n));
    for(const point of ends[1])r=Math.max(r,point.dot(n));
    return l-r;
  };
  let a=0,b=0,g=gap(0,0);
  for(let step=.65;step>.004;step*=.5){
    const x=a,y=b;
    for(const i of [-step,0,step])for(const k of [-step,0,step]){
      if(i===0&&k===0)continue;
      const candidate=gap(x+i,y+k);
      if(candidate>g){g=candidate;a=x+i;b=y+k;}
    }
  }
  return g;
}

// Close the last submillimetre seam by moving each hand as a rigid unit.
// An equal and opposite small turn accounts for the two different pads.
function touch31(ctx,pads,amount) {
  const {map,worldPosition:p,worldRotation:q}=ctx;
  const axis=delta31(p[map[20]],p[map[21]]),span=axis.length();
  if(!(span>1e-4))return;
  axis.normalize();
  const centres=[24,36].map(j=>{
    const c=V31();
    for(const s of [0,1]){
      const i=map[j+s*15];
      const pad=sensor31(pads.get(i),q[i],axis.clone().multiplyScalar(s===0?-1:1));
      c.add(pad.applyQuaternion(q[i]).add(p[i]));
    }
    return c.multiplyScalar(.5);
  });
  const u=delta31(centres[0],centres[1]);
  u.addScaledVector(axis,-u.dot(axis));
  const height=u.length();
  if(!(height>.12*span))return;
  const normal=u.normalize().clone().cross(axis);
  const di=padGap31(ctx,pads,24,axis,u,normal),dt=padGap31(ctx,pads,36,axis,u,normal);
  if(di==null||dt==null||Math.max(Math.abs(di),Math.abs(dt))>.035*span)return;
  const pivot=centres[0].lerp(centres[1],.5);
  const drift=(.00055*span-.5*(di+dt))*.5;
  const tilt=clamp31(.5*(dt-di)/height,-.04,.04);
  const changes=new Map();
  for(const s of [0,1]){
    const wr=map[20+s],w=s===0?amount:-amount;
    const rot=Q31().setFromAxisAngle(normal,tilt*w);
    const shift=delta31(p[wr],pivot).applyQuaternion(rot).add(pivot).sub(p[wr]).addScaledVector(axis,w*drift);
    if(!place31(ctx,s,shift,changes))return;
    changes.set(wr,rot.multiply(q[wr]));
  }
  commit31(ctx,changes);
}

function buildPair31(ctx,contact) {
  const {map,handReference:ref,worldPosition:p}=ctx;
  const required=[0,16,17,18,19,20,21];
  for(const base of [22,37])required.push(base,base+1,base+2,base+6,base+12,base+13,base+14);
  if(!ref?.descends || required.some(j=>!(map[j]>=0)) ||
     new Set(required.map(j=>map[j])).size!==required.length)return null;
  for(const s of [0,1]){
    const b=22+s*15, w=20+s;
    const desc=(i,j)=>ref.descends(map[i],map[j]);
    if(!desc(w,w-2)||!desc(w-2,w-4)||!desc(b,w)||!desc(b+6,w)||!desc(b+12,w)||
       !desc(b+1,b)||!desc(b+2,b+1)||!desc(b+13,b+12)||!desc(b+14,b+13))return null;
  }
  const pads=pads31(ctx);
  if(!pads)return null;
  return function pair31(frame) {
    frame=contact.sample[frame];
    if(!(contact.weight[frame]>0))return false;
    const axis=delta31(p[map[20]],p[map[21]]);
    const span=axis.length();
    if(!(span>1e-4))return false;
    axis.normalize();
    const hands=[hand31(ctx,pads,0,axis),hand31(ctx,pads,1,axis)];
    if(!hands[0]||!hands[1])return false;
    const [l,r]=hands, size=.5*(l.palm+r.palm);
    const common=l.relative().lerp(r.relative(),.5);
    const vertical=p[map[16]].clone().lerp(p[map[17]],.5).sub(p[map[0]]);
    vertical.addScaledVector(axis,-vertical.dot(axis)).normalize();
    if(!(span>1.1*size && span<6.8*size))return false;
    const closing=contact.heights[frame]>0 && span<5.8*size && vertical.lengthSq()>.5 &&
         common.dot(vertical)>-.12*size && l.centre.distanceTo(r.centre)<2.5*size;
    const weight=closing ? smooth31(contact.weight[frame]) : 0;
    const offset=V31();
    if(weight>0){
      const target=vertical.clone().multiplyScalar(.82).addScaledVector(common,.30/size);
      target.addScaledVector(axis,-target.dot(axis)).normalize().multiplyScalar(size*1.06*contact.heights[frame]);
      // First approach the measured opening, then alternate projection onto
      // both hands' feasible sets. Relax the opening before exceeding a limit.
      for(const h of hands) {h.solve(target,3);h.refresh();}
      for(let i=0;i<6;i++) {
        const between=l.relative().lerp(r.relative(),.5);
        for(const h of hands){h.solve(between,2);h.refresh();}
      }
      offset.subVectors(r.centre,l.centre).multiplyScalar(.5).addScaledVector(axis,.005*size)
        .clampLength(0,.95*size).multiplyScalar(weight);
    }
    const guide=ctx.motion.guide31, x=screen31(guide,frame,axis,contact.screenAxis);
    if(x && contact.spread[frame]>0 && weight<1){
      const left=l.partial(weight),right=r.partial(weight);
      const span=i=>left[i].sub(right[i]).dot(x);
      const gap=Math.min(span(0),span(1))+2*offset.dot(x);
      const target=contact.clearance[frame]*size*(1-weight*weight);
      const correction=.5*Math.max(0,target-gap)*contact.spread[frame];
      offset.addScaledVector(x,correction).clampLength(0,.95*size);
    }
    if(weight<=0 && offset.lengthSq()<1e-12)return false;
    // A common camera-axis rotation about the wrist midpoint aligns the
    // gesture with the image while exactly preserving both tip contacts.
    const tilt=Q31();
    if(x && weight>0 && guide.P && guide.lens){
      const z=V31().fromArray(guide.P,frame*12+8).normalize();
      const half=axis.clone().multiplyScalar(.5*span).add(offset);
      const angle=Math.atan2(z.dot(half.clone().cross(x)),half.dot(x));
      const limit=Math.max(0,(.95*size-offset.length())/Math.max(1e-6,half.length()));
      const roll=clamp31(angle,-.20,.20)*weight*.68;
      tilt.setFromAxisAngle(z,clamp31(roll,-limit,limit));
      offset.sub(half).add(half.applyQuaternion(tilt));
    }
    const changes=new Map();
    if(!place31(ctx,0,offset,changes)||!place31(ctx,1,offset.negate(),changes))return false;
    for(const h of hands)h.turn(changes,weight,tilt);
    commit31(ctx,changes);
    if(weight>0)refineArches31(ctx,pads,frame,contact,weight);
    if(weight>.80)touch31(ctx,pads,smooth31((weight-.80)/.2));
    return true;
  };
}
