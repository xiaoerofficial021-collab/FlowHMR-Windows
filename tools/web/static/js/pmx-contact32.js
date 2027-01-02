// Skeleton-only separation, after retargeting. Projection overlap alone
// is not a collision. Do not inflate the bones to the width of clothing.
import {Vector3,Quaternion} from 'three';
import {commit31} from './pmx-pair31.js';
const v=()=>new Vector3(),quat=()=>new Quaternion();
const sub=(a,b)=>v().subVectors(a,b);
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));

// Closest points on two finite bone segments, including near-parallel pairs.
function distance(a,b,u,c,d,w,r){
  u.subVectors(b,a);w.subVectors(d,c);r.subVectors(a,c);
  const A=u.lengthSq(),B=u.dot(w),C=w.lengthSq(),D=u.dot(r),E=w.dot(r);
  if(A<1e-12||C<1e-12)return Infinity;
  let t=clamp((B*E-C*D)/Math.max(1e-18,A*C-B*B),0,1);
  const h=clamp((B*t+E)/C,0,1);
  t=clamp((B*h-D)/A,0,1);
  return r.addScaledVector(u,t).addScaledVector(w,-h).length();
}

// Swing the bend plane with the shoulder-to-wrist ray. Both segment
// lengths and the original wrist and finger orientations stay fixed.
function elbow(a,b,c,move,unit){
  const u=sub(b,a),w=sub(c,b),old=sub(c,a),goal=old.clone().add(move);
  const L=u.length(),M=w.length(),len=goal.length();
  if(!(len>Math.abs(L-M)+1e-5&&len<L+M-1e-5))return null;
  const n=goal.normalize(),e=old.normalize(),pole=u.clone().addScaledVector(e,-u.dot(e));
  if(pole.lengthSq()<1e-7*unit*unit)return null;
  const h=(len*len+L*L-M*M)/(2*len);
  pole.normalize().applyQuaternion(quat().setFromUnitVectors(e,n));
  const result=pole.multiplyScalar(Math.sqrt(Math.max(0,L*L-h*h))).addScaledVector(n,h).add(a);
  return result.distanceTo(b)<.037*unit?result:null;
}

export function makeContact32(ctx,contact){
  const {map,motion,worldPosition:p,worldRotation:q,bindPosition:bp}=ctx;
  if(![16,17,18,19,20,21].every(i=>map[i]>=0&&bp[map[i]]))return null;
  const n=motion.frames,g=motion.guide31;
  const unit=(bp[map[16]].distanceTo(bp[map[18]])+bp[map[18]].distanceTo(bp[map[20]]))/.44;
  if(!(unit>.01))return null;
  const mask=new Float32Array(n),raw=new Array(n),plan=new Array(n);
  const links=[[],[]],points=Array.from({length:52},v),u=v(),w=v(),r=v();
  for(let s=0;s<2;s++){
    const add=(a,b,width)=>{if(map[a]>=0&&map[b]>=0)links[s].push([a,b,width]);};
    add(16+s,18+s,.010);add(18+s,20+s,.010);
    for(let i=22+15*s;i<37+15*s;i+=3){
      add(20+s,i,.0055);add(i,i+1,.0025);add(i+1,i+2,.0025);
    }
  }
  const sample=new Int32Array(n);
  for(let i=0;i<n;i++){
    let held=i>0 && g?.cut?.[i]===2;
    if(i>0 && !g?.cut?.[i] && motion.quaternions){
      const a=motion.quaternions;
      held=true;
      for(let j=0;j<208;j++)if(a[i*208+j]!==a[(i-1)*208+j]){held=false;break;}
    }
    sample[i]=held?sample[i-1]:i;
  }
  const direction=f=>{
    const axis=g?.P?v().fromArray(g.P,f*12+8).negate():v();
    if(!(axis.lengthSq()>.25))axis.set(0,0,1).applyQuaternion(q[map[9]]||q[map[6]]||ctx.meshRotation);
    return axis.normalize();
  };
  function gap(){
    const far=points[20].distanceTo(points[21])>.194*unit;
    let d=Infinity;
    for(const [a,b,A] of links[0])for(const [c,e,B] of links[1]){
      if(far&&a>=20&&c>=20)continue;
      const g=distance(points[a],points[b],u,points[c],points[e],w,r)/unit-A-B;
      if(g<d)d=g;
    }
    return d;
  }
  function trial(axis,d,commit){
    const changes=commit?new Map():null;
    for(let s=0;s<2;s++){
      const a=map[16+s],b=map[18+s],c=map[20+s],move=axis.clone().multiplyScalar((1-2*s)*d*unit);
      const e=elbow(p[a],p[b],p[c],move,unit);
      if(!e)return false;
      const target=points[20+s].copy(p[c]).add(move);
      if(commit){
        changes.set(a,quat().setFromUnitVectors(sub(p[b],p[a]).normalize(),sub(e,p[a]).normalize()).multiply(q[a]));
        changes.set(b,quat().setFromUnitVectors(sub(p[c],p[b]).normalize(),sub(target,e).normalize()).multiply(q[b]));
        changes.set(c,q[c].clone());
      }else{
        points[18+s].copy(e);
        for(let i=22+15*s;i<37+15*s;i++)if(map[i]>=0)points[i].copy(p[map[i]]).add(move);
      }
    }
    if(commit)commit31(ctx,changes);
    return true;
  }
  function inspect(f,pose){
    if(raw[f])return raw[f];
    const scores=raw[f]=[0,0];
    if(contact?.[f]>.1)return scores;
    pose(f,false);
    for(let j=16;j<52;j++)if(map[j]>=0)points[j].copy(p[map[j]]);
    const original=gap();
    if(!(original<-.0006))return scores;
    const axis=direction(f);
    for(let s=0;s<2;s++){
      let best=Infinity;
      for(let k=1;k<=13;k++){
        const d=k*.0025;
        if(!trial(axis,d*(1-2*s),false))continue;
        const clearance=gap();
        best=Math.min(best,d+9*Math.max(0,.003-clearance));
        if(clearance>=.003)break;
      }
      scores[s]=Math.min(.11,best);
    }
    return scores;
  }
  // Plans are requested by frame, not playback order. Use the same
  // look-ahead for random seeks, normal playback and sparse/dense export.
  function prepare(frame,pose){
    const k=sample[frame];
    if(plan[k]!==undefined)return;
    let lo=k,hi=k;
    while(lo>0&&lo>k-12&&g?.cut?.[lo]!==1)lo--;
    while(hi+1<n&&hi<k+12&&g?.cut?.[hi+1]!==1)hi++;
    for(let j=lo;j<=hi;j++)inspect(sample[j],pose);
    const directed=[];
    for(let f=Math.max(lo,k-6);f<=Math.min(hi,k+6);f++){
      const t=raw[sample[f]];
      if(!t[0]&&!t[1]){directed[f]=0;continue;}
      let cost=0;
      for(let j=Math.max(lo,f-6);j<=Math.min(hi,f+6);j++){
        const a=raw[sample[j]];
        cost+=(a[0]**2-a[1]**2)*Math.exp(-.10*(j-f)**2);
      }
      directed[f]=cost<=0?Math.min(.0325,t[0]):-Math.min(.0325,t[1]);
    }
    let sum=0,total=0;
    for(let i=-4;i<=4;i++){
      const weight=Math.exp(-.255*i*i);
      let a=0,b=0;
      for(let j=-2;j<=2;j++){
        const d=directed[clamp(k+i+j,lo,hi)];
        a=Math.max(a,d);b=Math.min(b,d);
      }
      sum+=(a+b)*weight;total+=weight;
    }
    plan[k]=clamp(1.07*sum/total,-.0325,.0325)*clamp(1-(contact?.[k]||0)*2,0,1);
  }
  function apply(frame){
    const i=sample[frame],d=plan[i];
    if(Math.abs(d)>.0001 && trial(direction(i),d,true))mask[frame]=1;
  }
  function reset(){mask.fill(0);raw.fill(undefined);plan.fill(undefined);}
  return {prepare,apply,reset,mask};
}
