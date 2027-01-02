import {Vector3,Quaternion} from 'three';
import {commit31} from './pmx-pair31.js';

const V31=()=>new Vector3(), Q31=()=>new Quaternion();
const delta31=(a,b)=>V31().subVectors(a,b);
const clamp31=(x,a,b)=>Math.min(b,Math.max(a,x));
const smooth31=x=>{x=clamp31(x,0,1);return x*x*(3-2*x);};

// Adapt only the three trailing knuckles where adjacent posed finger
// segments crowd each other. Preserve thumb, index, phalangeal flexion
// and confirmed dual contacts.
function clearance31(ctx,frame,confidence,near,accepted) {
  const {map,worldPosition:p,worldRotation:q,bindRotation,handReference:ref}=ctx;
  if(![20,21,22,28,37,43].every(j=>map[j]>=0&&p[map[j]]))return false;
  const palm=.5*(p[map[20]].distanceTo(p[map[22]])+p[map[21]].distanceTo(p[map[37]]));
  let apart=smooth31((p[map[20]].distanceTo(p[map[21]])/palm-1.6)/.93);
  if(!(apart>0))return false;
  // Crossed hands may have distant wrists yet interleaved fingers. Don't
  // move a digit into the other palm to fix a same-hand collision.
  let nearest=palm*palm;
  for(let a=22;a<37;a++)for(let b=37;b<52;b++){
    if(map[a]>=0&&map[b]>=0)nearest=Math.min(nearest,p[map[a]].distanceToSquared(p[map[b]]));
  }
  apart*=smooth31((Math.sqrt(nearest)/palm-.35)/.30);
  if(!(apart>0))return false;
  const changes=new Map();
  for(let s=0;s<2;s++){
    const amount=confidence[frame*2+s]*apart;
    if(!(amount>.001))continue;
    const first=22+15*s;
    const across=delta31(p[map[first+6]],p[map[first]]).normalize();
    const fingers=[];
    for(const offset of [0,3,9,6]){
      const b=first+offset,i=map[b],j=map[b+1],k=map[b+2];
      if(!(i>=0&&j>=0&&k>=0&&ref.descends(i,map[20+s])&&ref.descends(j,i)&&ref.descends(k,j)))break;
      const axis=delta31(p[j],p[i]).normalize().cross(across);
      if(axis.lengthSq()<.36)break;
      const shaft=delta31(ctx.bindPosition[k],ctx.bindPosition[j]);
      let tip=ref.tailDirection(k);
      if(!tip||!(tip.length()>.35*shaft.length()&&tip.length()<1.75*shaft.length()&&tip.angleTo(shaft)<.55))
        tip=shaft.multiplyScalar(.92);
      tip.applyQuaternion(bindRotation[k].clone().invert()).applyQuaternion(q[k]).add(p[k]);
      fingers.push({bone:i,axis:axis.normalize(),pts:[p[i],p[j],p[k],tip],angle:0});
    }
    if(fingers.length!==4)continue;
    const constraints=[];
    for(let pair=0;pair<3;pair++){
      const left=fingers[pair],right=fingers[pair+1];
      const base=left.pts[0].distanceTo(right.pts[0]);
      if(!(base>1e-5))continue;
      // Project each joint onto its neighbour's segments, in both directions.
      // The target tapers towards the tips and scales with the PMX hand.
      for(const [a,b] of [[left,right],[right,left]])for(let m=1;m<=3;m++){
        const pa=a.pts[m],pb=V31();
        let nearest=Infinity,t=0;
        for(let k=0;k<3;k++){
          const v=delta31(b.pts[k+1],b.pts[k]);
          const u=clamp31(delta31(pa,b.pts[k]).dot(v)/Math.max(1e-10,v.lengthSq()),0,1);
          const point=v.multiplyScalar(u).add(b.pts[k]),gap=point.distanceTo(pa);
          if(gap<nearest){nearest=gap;t=k+u;pb.copy(point);}
        }
        if(!(nearest>.08*base&&nearest<1.65*base))continue;
        const order=delta31(b.pts[0],a.pts[0]).divideScalar(base);
        const dir=delta31(pb,pa).divideScalar(nearest).lerp(order,.75).normalize();
        const radius=h=>(pair===0 ? .94 : .805)-.092*Math.max(0,h-1);
        const need=.5*base*(radius(m)+radius(t))-nearest;
        const leverage=(digit,point)=>digit===fingers[0]?0:
          delta31(point,digit.pts[0]).cross(dir).dot(digit.axis);
        const da=-leverage(a,pa),db=leverage(b,pb);
        const norm=da*da+db*db+.15*base*base;
        constraints.push({a,b,da,db,norm,need});
      }
    }
    for(let pass=0;pass<5;pass++)for(const {a,b,da,db,norm,need} of constraints){
      const miss=need-da*a.angle-db*b.angle;
      if(miss<=0)continue;
      a.angle=clamp31(a.angle+da*miss/norm,-.10,.10);
      b.angle=clamp31(b.angle+db*miss/norm,-.10,.10);
    }
    for(const {bone,axis,angle} of fingers){
      if(Math.abs(angle*amount)<1e-6)continue;
      const limit=.041+.059*near[frame];
      changes.set(bone,Q31().setFromAxisAngle(axis,clamp31(angle,-limit,limit)*amount).multiply(q[bone]));
    }
  }
  if(!changes.size||!ctx.fingerContact31)return false;
  const original=new Map();
  let mask=0;
  for(const [i] of changes){
    original.set(i,q[i].clone());
    mask|=ctx.sourceForBone[i]<37?1:2;
  }
  const check=()=>ctx.fingerContact31(p,q,mask);
  // The stock detector counts the ten unique digit pairs per hand in
  // PMX map order. Columns 0, 5 and 7 are the three adjacent long fingers.
  const before=check();
  for(let s=0;s<2;s++)if(mask&(1<<s)){
    if([0,5,7].some(j=>before[s*10+j]>0))continue;
    for(const [i] of changes)if((ctx.sourceForBone[i]<37?0:1)===s)changes.delete(i);
    mask&=~(1<<s);
  }
  if(!changes.size)return false;
  commit31(ctx,changes);
  const after=check(),undo=new Map();
  for(let s=0;s<2;s++)if(mask&(1<<s)){
    const start=10*s;
    let better=false,worse=false;
    for(let j=start;j<start+10;j++){
      if(after[j]>before[j])worse=true;
      if(after[j]<before[j])better=true;
    }
    // A proposed change must reduce an intersection without increasing
    // the count for any other pair on this hand.
    if(!worse&&better)continue;
    for(const [i] of changes)if((ctx.sourceForBone[i]<37?0:1)===s){
      undo.set(i,original.get(i));
      changes.delete(i);
    }
  }
  if(undo.size)commit31(ctx,undo);
  for(const [i] of changes)accepted.push([i,original.get(i).invert().multiply(q[i]).normalize()]);
  return changes.size>0;
}

export function makeClearance31(ctx,contact) {
  const {motion:m,mesh}=ctx,g=m.guide31,n=m.frames;
  if(contact?.length!==n||!m.imageFit31||!m.pairFit31||!m.naturalFingers||!g?.xy||!g.measured||!g.reliability||
      ctx.manual||ctx.handEdits?.length||!ctx.handReference?.descends||!mesh?.geometry?.attributes?.skinWeight)return null;
  if(g.xy.length!==n*84||g.measured.length!==2*n||g.reliability.length!==2*n)return null;
  const sample=new Int32Array(n),cache=new Array(n);
  const held=i=>{
    if(g.cut?.[i])return g.cut[i]===2;
    const q=m.quaternions;
    if(q?.length!==n*208)return false;
    for(let j=i*208;j<(i+1)*208;j++)if(q[j]!==q[j-208])return false;
    return true;
  };
  for(let f=0;f<n;f++)sample[f]=f>0&&held(f)?sample[f-1]:f;
  const conf=new Float32Array(2*n),raw=new Float32Array(2*n),near=new Float32Array(n);
  for(let i=0;i<2*n;i++){
    if(!(g.measured[i]>.5&&g.reliability[i]>.045))continue;
    const k=i*42,w=Math.hypot(g.xy[k]-g.xy[k+10],g.xy[k+1]-g.xy[k+11]);
    if(!(w>5&&Number.isFinite(w)))continue;
    let ok=true;
    for(let j=0;j<42;j++)if(!Number.isFinite(g.xy[k+j])){ok=false;break;}
    if(ok)raw[i]=smooth31((g.reliability[i]-.045)/.24);
  }
  for(let f=0;f<n;f++)for(let s=0;s<2;s++){
    const i=2*f+s;
    if(!raw[i])continue;
    let strength=raw[i],total=1,fade=1;
    near[f]=smooth31(contact[f]/.015);
    for(const dir of [-1,1])for(let d=1;d<=3;d++){
      const k=f+d*dir;
      if(k<0||k>=n||g.cut?.[dir<0?k+1:k]===1)break;
      const w=1-.25*d;
      strength+=raw[k*2+s]*w;total+=w;
      fade=Math.min(fade,raw[k*2+s]+.32*d);
    }
    conf[i]=Math.min(raw[i],strength/total,fade)*(1-smooth31((contact[f]-.25)/.5));
  }
  if(!conf.some(x=>x>0))return null;
  // The first visit checks the actual skinned triangles before and after
  // a candidate. Revisiting the same pose only reapplies the accepted local
  // deltas. Never cache the avatar's world transform or edit an authored hand.
  return frame=>{
    if(ctx.manualFinger31||ctx.handEdits?.length||!ctx.fingerContact31)return false;
    const f=sample[frame];
    if(!(conf[2*f]>.001||conf[2*f+1]>.001))return false;
    const existing=cache[f];
    if(!existing)return clearance31(ctx,f,conf,near,cache[f]=[]);
    if(!existing.length)return false;
    const changes=new Map();
    for(const [i,delta] of existing)changes.set(i,ctx.worldRotation[i].clone().multiply(delta));
    commit31(ctx,changes);
    return true;
  };
}
