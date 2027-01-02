// Screen-space arm IK on the posed target rig. PMX shoulder spacing, the
// distance to the eyes, and the limb lengths can all differ from SMPL-H.
// Solve segment directions only; never scale bones or move the actor root.
import {Vector3,Quaternion} from 'three';
import {commit31} from './pmx-pair31.js';
const v3=()=>new Vector3(), sub=(a,b)=>v3().subVectors(a,b);
const bounded=(x,lo=0,hi=1)=>Math.min(hi,Math.max(lo,x));
const ramp=x=>{x=bounded(x);return x*x*(3-2*x);};
const length2=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const mix=(a,b,t)=>[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t];
const center=(a,b)=>a&&b?mix(a,b,.5):null;
const rot=(from,to)=>new Quaternion().setFromUnitVectors(from.clone().normalize(),to.clone().normalize());

function sampleGuide(g,i) {
  const k=i*4,b=i*210,t=i*12;
  const [fx,fy,cx,cy]=g.lens.subarray(k,k+4);
  if(!(fx>1 && fy>1 && cx>0 && cy>0))return null;
  const point=j=>g.body[b+j*3+2]>.5?[g.body[b+j*3],g.body[b+j*3+1]]:null;
  const shoulders=[point(5),point(6)],shoulder=center(...shoulders);
  if(!shoulder)return null;
  const eyes=center(point(1),point(2)),hips=center(point(9),point(10));
  const width=length2(...shoulders);
  if(!(width>Math.max(14,.05*cx)))return null;
  const z=v3().fromArray(g.P,t+8);
  if(Math.abs(z.lengthSq()-1)>.02)return null;
  const x=v3().fromArray(g.P,t).addScaledVector(z,-cx).divideScalar(fx);
  const y=v3().fromArray(g.P,t+4).addScaledVector(z,-cy).divideScalar(fy);
  if(Math.abs(x.lengthSq()-1)>.02||Math.abs(y.lengthSq()-1)>.02)return null;
  const arms=[0,1].map(side=>{
    const f=i*2+side,a=f*42,elbow=point(7+side);
    let wrist=point(side?41:62);
    if(!wrist)return null;
    const fine=[g.xy[a],g.xy[a+1]],reliable=g.measured[f]>.5 && length2(fine,wrist)<.26*width;
    // A fine observation is useful when the source forearm and hand agree.
    const strength=reliable?ramp((g.reliability[f]-.04)/.52):0;
    wrist=mix(wrist,fine,.76*strength);
    const distance=length2(wrist,shoulders[side])/width;
    const ok=elbow&&length2(elbow,wrist)<1.65*width&&length2(elbow,shoulders[side])<1.65*width;
    const confidence=(.68+.32*strength)*ramp((2.35-distance)/.7);
    if(!confidence)return null;
    const fingers=strength?[5,8,9,12,17,4,13,16,20].map(j=>[g.xy[a+2*j]-fine[0],g.xy[a+2*j+1]-fine[1]]):null;
    return {elbow:ok?elbow:null,wrist,confidence,strength,fingers,
            close:eyes?ramp((1.14-length2(wrist,eyes)/width)/.45):0};
  });
  const across=[(shoulders[0][0]-shoulders[1][0])/width,(shoulders[0][1]-shoulders[1][1])/width];
  return {arms,x,y,z,fx,fy,cx,cy,width,shoulder,eyes,hips,across};
}

// Symmetric in time: sorting the timeline, seeking, and exporting are identical.
// Within a shot suppress an isolated observation spike, not a sustained move.
function measurements(motion) {
  const g=motion.guide31,n=motion.frames;
  const rows=Array.from({length:n},(_,i)=>sampleGuide(g,i));
  const pairEvidence=new Float32Array(n);
  let start=0;
  while(start<n) {
    let end=start+1;
    while(end<n&&!g.cut[end])end++;
    for(let i=start;i<end;i++){
      const r=rows[i];
      if(!r)continue;
      for(const s of [0,1]){
        const p=r.arms[s];if(!p)continue;
        const tick=(f)=>rows[f]?.arms[s];
        const left=i>start?tick(i-1):null, right=i+1<end?tick(i+1):null;
        const delta=(a,b)=>length2(a,b)/r.width;
        if(left&&right && delta(left.wrist,right.wrist)<.25 &&
           delta(p.wrist,center(left.wrist,right.wrist))>.25) p.outlier=true;
        if(left&&right && left.elbow&&right.elbow&&p.elbow &&
           delta(left.elbow,right.elbow)<.24&&delta(p.elbow,center(left.elbow,right.elbow))>.24)p.badElbow=true;
        let total=0,sum=0,vx=0,vy=0,ex=0,ey=0,sw=0,se=0;
        const offsets=Array.from({length:9},()=>[0,0]);
        let support=0;
        for(let f=Math.max(start,i-3);f<Math.min(end,i+4);f++){
          const q=tick(f),w=Math.exp(-.30*(i-f)**2);
          total+=w;
          if(!q)continue;
          sum+=w*q.confidence;
          const ww=w*q.confidence*Math.exp(-4*delta(p.wrist,q.wrist)**2);
          vx+=ww*q.wrist[0];vy+=ww*q.wrist[1];sw+=ww;
          if(q.fingers){
            const reliable=w*q.strength*Math.exp(-1.1*delta(p.wrist,q.wrist)**2);
            for(let j=0;j<offsets.length;j++){
              offsets[j][0]+=reliable*q.fingers[j][0];
              offsets[j][1]+=reliable*q.fingers[j][1];
            }
            support+=reliable;
          }
          if(p.elbow&&q.elbow){
            const we=w*Math.exp(-5*delta(p.elbow,q.elbow)**2);
            ex+=we*q.elbow[0];ey+=we*q.elbow[1];se+=we;
          }
        }
        p.target=p.outlier?center(left.wrist,right.wrist):[vx/sw,vy/sw];
        if(support>.05){
          p.palm=offsets.map(d=>[d[0]/support,d[1]/support]);
          p.fine=bounded(support/total*1.25);
        }
        p.bend=p.badElbow?center(left.elbow,right.elbow):se?[ex/se,ey/se]:null;
        p.weight=bounded(sum/total)*ramp(Math.min(1,sum/(total*.56)));
        if(i>start&&!left)p.weight*=.55;
        if(i+1<end&&!right)p.weight*=.55;
      }
      const [a,b]=r.arms;
      if(a&&b)pairEvidence[i]=Math.min(1,1.18*Math.min(a.weight,b.weight));
    }
    start=end;
  }
  return {rows,pairEvidence};
}

// Contact has its own 3-D solver. Ramp out independent finger targets before
// the two hands meet, and restore them as the fingertips move apart.
function handover(motion,contact){
  const out=new Float32Array(motion.frames);
  if(!contact)return out;
  for(let i=0;i<contact.length;i++){
    if(!contact[i])continue;
    for(const direction of [-1,1])for(let d=0;d<10;d++){
      const f=i+direction*d;
      if(f<0||f>=contact.length||(d&&motion.guide31.cut[direction<0?f+1:f]))break;
      out[f]=Math.max(out[f],contact[i]*ramp((10-d)/6));
    }
  }
  return out;
}

// Solve a small damped symmetric system in the two tangent directions of
// each rigid arm segment. The regularizer favours the original depth and
// elbow pole, including when a wrist nearly overlaps a shoulder.
function solve4(a,b){
  for(let k=0;k<4;k++){
    const inv=1/a[k*4+k];
    for(let j=k;j<4;j++)a[k*4+j]*=inv;
    b[k]*=inv;
    for(let j=0;j<4;j++)if(j!==k){
      const w=a[j*4+k];
      for(let h=k;h<4;h++)a[j*4+h]-=w*a[k*4+h];
      b[j]-=w*b[k];
    }
  }
}
function basis(d){
  const e=Math.abs(d.x)<.7?v3().set(1,0,0):v3().set(0,1,0);
  e.cross(d).normalize();
  return [e,v3().crossVectors(d,e).normalize()];
}
function converge(base,u0,v0,goalW,goalE,X,Y,Z,focus){
  const u=u0.clone(),v=v0.clone(),a=u.length(),b=v.length();
  if(!(a>.012&&b>.012))return null;
  const H=new Float64Array(16),g=new Float64Array(4);
  // Distances are in the local PMX world frame. Each projected equation
  // carries one screen coordinate and a first-order perspective term.
  function add(d,t,L,count,weight){
    const row=L.map((q,i)=>i<count?d.dot(q):0);
    const r=d.dot(t);
    for(let i=0;i<count;i++){
      g[i]+=weight*r*row[i];
      for(let j=0;j<count;j++)H[i*4+j]+=weight*row[i]*row[j];
    }
  }
  for(let iter=0;iter<5;iter++){
    const L=[...basis(u),...basis(v)];
    H.fill(0);g.fill(0);
    const elbow=base.clone().add(u), wrist=elbow.clone().add(v);
    const re=goalE&&sub(goalE,elbow),rw=sub(goalW,wrist);
    for(const d of [X,Y]){
      if(re)add(d,re,L,2,.44-.18*focus);
      add(d,rw,L,4,1.42+.66*focus);
    }
    const du=sub(u0,u),dv=sub(v0,v);
    // The same screen point admits an elbow on either side of the image
    // plane. Penalise deviations from both measured segment depths, in
    // particular when a hand moves past the centre of the chest.
    add(Z,du.clone().add(dv),L,4,.54);
    add(Z,du,L,2,.18);
    for(let k=0;k<4;k++){
      const reg=k<2?.125:.105;
      g[k]+=reg*(k<2?du:dv).dot(L[k]);
      H[5*k]+=reg+.032;
    }
    solve4(H,g);
    for(let k=0;k<2;k++){
      const d=k?v:u,ref=k?v0:u0,length=k?b:a;
      const step=L[k*2].multiplyScalar(g[k*2]).addScaledVector(L[k*2+1],g[k*2+1]);
      d.add(step.clampLength(0,.20*length)).setLength(length);
      const angle=ref.angleTo(d),limit=k?.72:.61;
      if(angle>limit)d.lerp(ref,1-limit/angle).setLength(length);
    }
  }
  return {u,v};
}

export function makeArm31(ctx,contact){
  const {motion,map,worldPosition:p,worldRotation:q,bindPosition:bind,bindRotation:bindQ,bones,handReference}=ctx;
  if(!motion.guide31||![15,16,17,18,19,20,21].every(j=>p[map[j]]))return null;
  for(const s of [0,1])if(!handReference.descends(map[20+s],map[18+s])||!handReference.descends(map[18+s],map[16+s]))return null;
  const {rows,pairEvidence}=measurements(motion);
  const paired=handover(motion,contact);
  for(let i=0;i<paired.length;i++)pairEvidence[i]*=1-.73*paired[i];
  const eyes=['左目','右目'].map(name=>bones.findIndex(b=>b.name===name));
  const head=map[15],span=bind[map[16]].distanceTo(bind[map[17]]);
  if(!(span>.03))return null;
  const eyeRef=eyes.every(i=>i>=0)?bind[eyes[0]].clone().lerp(bind[eyes[1]],.5):null;
  const eyeLocal=eyeRef&&eyeRef.distanceTo(bind[head])<span*.86?sub(eyeRef,bind[head]).applyQuaternion(bindQ[head].clone().invert()):null;
  const palmRefs=[0,1].map(side=>{
    const base=22+side*15,wr=map[20+side];
    const refs=[];
    for(const [j,weight,tip] of [[0,.82],[2,1.35,true],[3,.60],[5,.5,true],[6,.45],[14,.28,true],[9,.32],[11,.30,true],[8,.28,true]]){
      const id=map[base+j];
      if(!p[id]||!handReference.descends(id,wr))return null;
      let end=null;
      if(tip){
        if(!bind[map[base+j-1]])return null;
        const axis=sub(bind[id],bind[map[base+j-1]]),len=axis.length();
        const tail=handReference.tailDirection(id);
        end=(tail&&tail.length()<1.9*len&&tail.length()>.35*len&&tail.angleTo(axis)<.85?
             tail.clone():axis.multiplyScalar(.87)).applyQuaternion(bindQ[id].clone().invert());
      }
      refs.push({id,weight,end});
    }
    return refs;
  });
  // Match the projected palm and index as well as the wrist. A constrained wrist
  // rotation updates the hand direction while preserving all local
  // finger angles. Exclude unreliable foreshortened observations.
  function palmFit(side,r,a,wrist,depth,amount){
    const refs=palmRefs[side],turn=new Quaternion(),move=v3();
    if(!refs||!a.palm||amount<1e-4)return {turn,move};
    const {x,y,z,fx,fy,cx,cy}=r;
    const X=x.clone().addScaledVector(z,(cx-a.target[0])/fx);
    const Y=y.clone().addScaledVector(z,(cy-a.target[1])/fy);
    const dots=[];
    let den=0,cross=0,dot=0;
    for(let k=0;k<refs.length;k++){
      const {id,weight,end}=refs[k],d=sub(p[id],wrist);
      if(end)d.add(end.clone().applyQuaternion(q[id]));
      const len=d.length();
      if(!(len>.065*span&&len<1.32*span))continue;
      const [u,v]=a.palm[k],fac=depth+d.dot(z);
      const dx=u*fac/fx,dy=v*fac/fy;
      const sx=X.dot(d),sy=Y.dot(d);
      const src=Math.hypot(dx,dy),dst=Math.hypot(sx,sy);
      if(src>len*1.7 || dst<1e-6 || src<1e-6)continue;
      const w=weight*ramp((Math.min(src,dst)/len-.1)/.35);
      if(k<6){
        cross+=w*(sx*dy-sy*dx);
        dot+=w*(sx*dx+sy*dy);
        den+=w*src*dst;
      }
      dots.push({d,w,dx,dy,u:u/fx,v:v/fy,k});
    }
    if(den<.015*span*span)return {turn,move};
    const strength=amount*a.fine*ramp((dot/den+.26)/.65);
    const angle=bounded(Math.atan2(cross,dot+.11*den),-.46,.46);
    turn.setFromAxisAngle(z,angle*.91*strength);
    // Estimate the remaining out-of-plane swing using several observed
    // metacarpals and fingertips. The fourth unknown absorbs a mismatch
    // in hand size, so the wrist needn't bend to simulate shorter fingers.
    const planar=turn.clone();
    let residual=0;
    for(const h of dots){
      const p=h.d.clone().applyQuaternion(planar);
      residual+=h.w*((h.dx-X.dot(p))**2+(h.dy-Y.dot(p))**2);
    }
    const support=ramp((dots.length-3)/4)*ramp((Math.sqrt(residual/den)-.085)/.20);
    if(strength*support>1e-3){
      const H=new Float64Array(16),b=new Float64Array(4),u=v3(),r=v3(),rot=new Quaternion(),j=v3();
      const stiffness31=0.11*den,scaleCost=0.28*den,twistCost=0.16*den;
      let resize=0;
      const row=(axis,p,target,w)=>{
        j.crossVectors(p,axis);
        const J=[j.x,j.y,j.z,-target];
        const diff=(1+resize)*target-axis.dot(p);
        for(let i=0;i<4;i++){
          b[i]+=w*J[i]*diff;
          for(let k=0;k<4;k++)H[4*i+k]+=w*J[i]*J[k];
        }
      };
      for(let it=0;it<4;it++){
        H.fill(0);
        for(let i=0;i<3;i++){
          H[i*5]=stiffness31;
          b[i]=-stiffness31*u.getComponent(i);
          for(let k=0;k<3;k++)H[4*i+k]+=twistCost*z.getComponent(i)*z.getComponent(k);
          b[i]-=twistCost*z.getComponent(i)*u.dot(z);
        }
        H[15]=scaleCost;b[3]=-scaleCost*resize;
        for(const h of dots){
          r.copy(h.d).applyQuaternion(planar).applyQuaternion(rot);
          const w=h.w*(h.k>=6?1.25:1);
          row(X.clone().addScaledVector(z,-h.u),r,h.u*depth,w);
          row(Y.clone().addScaledVector(z,-h.v),r,h.v*depth,w);
        }
        solve4(H,b);
        if(!b.every(Number.isFinite))break;
        u.x+=.76*b[0];u.y+=.76*b[1];u.z+=.76*b[2];
        u.clampLength(0,0.47);
        resize=bounded(resize+.76*b[3],-.21,.26);
        const a=u.length();
        if(a<1e-6){rot.identity();break;}
        rot.setFromAxisAngle(r.copy(u).divideScalar(a),a);
      }
      const swing=new Quaternion().slerp(rot,0.96*strength*support);
      turn.premultiply(swing).normalize();
    }

    const finger=dots.find(t=>t.k===1&&t.w>.05);
    const tip=finger?.d.clone().applyQuaternion(turn);
    let total=0;
    for(const {d,w,dx,dy,k} of dots){
      if(k>=6)continue;
      const e=d.clone().applyQuaternion(planar).lerp(d.applyQuaternion(turn),0.1);
      move.addScaledVector(x,w*(dx-X.dot(e))).addScaledVector(y,w*(dy-Y.dot(e)));
      total+=w;
    }
    move.multiplyScalar(strength/Math.max(1,total)).clampLength(0,.23*span);
    return {turn,move,tip};
  }
  const n=motion.frames;
  const cuts=motion.guide31.cut;
  const sample=new Int32Array(n);
  for(let i=0;i<n;i++){
    const held=i>0 && (cuts[i]===2 || (!cuts[i] && stationary(i)));
    sample[i]=held?sample[i-1]:i;
    if(held)pairEvidence[i]=pairEvidence[sample[i]];
  }
  function stationary(i){
    const a=motion.quaternions;
    if(!a)return false;
    const start=i*208;
    for(let k=start;k<start+208;k++)if(a[k]!==a[k-208])return false;
    return true;
  }
  // Cache small WORLD rotation corrections, never cache the pose itself.
  // Filter just this optional correction to leave the real motion and the
  // separately-solved fingertip contact intact. The symmetric window means
  // playback, random seeks and a VMD bake all evaluate exactly the same way.
  const solved=new Uint8Array(n),deltas=new Float32Array(n*18);
  function solve(frame){
    const write=(j,d)=>{
      const k=frame*18+(j-16)*3;
      const h=Math.hypot(d.x,d.y,d.z);
      const len=h<1e-9?2:2*Math.atan2(h,d.w)/h;
      deltas[k]=len*d.x;deltas[k+1]=len*d.y;deltas[k+2]=len*d.z;
    };
    const r=rows[frame];
    if(!r)return;
    const mid=p[map[16]].clone().lerp(p[map[17]],.5);
    const eye=eyeLocal?eyeLocal.clone().applyQuaternion(q[head]).add(p[head]):null;
    const hip=p[map[0]];
    const {x,y,z,fx,fy,cx,cy,width,shoulder}=r;
    const fp=.5*(fx+fy);
    const screenLength=d=>Math.hypot(d.dot(x),d.dot(y));
    const shoulderSize=screenLength(sub(p[map[16]],p[map[17]]));
    if(shoulderSize<span*.28)return;
    const face=eye&&r.eyes;
    const torso=hip&&r.hips;
    const gaze=face?sub(eye,mid):null;
    const basisWidth=width/shoulderSize;
    let scale=basisWidth,weight=.55;
    if(torso){
      const h=face?eye:mid,obs=face?r.eyes:shoulder;
      const bodyScale=length2(obs,r.hips)/Math.max(span*.45,screenLength(sub(h,hip)));
      const quality=ramp((screenLength(sub(h,hip))/span-.52)/.65);
      scale=scale+(bounded(bodyScale,.60*basisWidth,1.50*basisWidth)-scale)*.76*quality;
      weight=.86;
    }else if(face){
      const faceScale=length2(r.eyes,shoulder)/Math.max(span*.25,screenLength(gaze));
      scale=.52*scale+.48*bounded(faceScale,.6*basisWidth,1.42*basisWidth);
      weight=.78;
    }
    if(!(scale>1&&Number.isFinite(scale)))return;
    // Soft scale agreement between the character's shoulders and torso.
    // A wide neck or a stylised head should not compress both hands inward.
    const depth=fp/scale*(1+.105*weight);
    const ray=(pixel)=>[(pixel[0]-cx)/fx,(pixel[1]-cy)/fy];
    const principal=ray(shoulder);
    function projectAnchor(anchor,obs){
      const vec=sub(anchor,mid),v=ray(obs);
      return [v[0]*(depth+z.dot(vec))-x.dot(vec),v[1]*(depth+z.dot(vec))-y.dot(vec)];
    }
    const sh=principal.map(u=>u*depth);
    const near=face?projectAnchor(eye,r.eyes):sh;
    const far=torso?projectAnchor(hip,r.hips):sh;
    const neutral=mix(mix(sh,far,.17),near,.29);
    for(const side of [0,1]){
      const a=r.arms[side];if(!a||a.weight<.02)continue;
      const is=map[16+side],ie=map[18+side],iw=map[20+side],base=p[is],elbow=p[ie],wrist=p[iw];
      const upper=sub(elbow,base),lower=sub(wrist,elbow),len=upper.length()+lower.length();
      const focus=face?a.close:0;
      const targetOrigin=mix(neutral,near,.78*focus);
      const along=(pixel,src,origin)=>{
        const d=sub(src,mid),t=ray(pixel),at=depth+d.dot(z);
        if(at<depth*.27)return src.clone();
        const delta=x.clone().multiplyScalar(t[0]*at-origin[0]-d.dot(x))
                      .addScaledVector(y,t[1]*at-origin[1]-d.dot(y));
        return src.clone().add(delta.clampLength(0,len*.29));
      };
      const targetW=along(a.target,wrist,targetOrigin);
      const targetE=a.bend?along(a.bend,elbow,neutral):null;
      const partner=r.arms[1-side];
      if(partner){
        const other=p[map[21-side]],opposite=along(partner.target,other,mix(neutral,near,face ? .78*partner.close : 0));
        const diff=sub(targetW,opposite);
        const dist0=(depth+.28*z.dot(sub(wrist,mid))+.28*z.dot(sub(other,mid)));
        const scaleX=Math.max(shoulderSize/width,dist0/fx);
        const scaleY=Math.max(shoulderSize/width,dist0/fy);
        const amount=.5*pairEvidence[frame]*(1-paired[frame]);
        targetW.addScaledVector(x,amount*((a.target[0]-partner.target[0])*scaleX-diff.dot(x)));
        targetW.addScaledVector(y,amount*((a.target[1]-partner.target[1])*scaleY-diff.dot(y)));
      }
      const wristDepth=depth+sub(wrist,mid).dot(z);
      const palm=palmFit(side,r,a,wrist,wristDepth,(1-paired[frame])*weight);
      targetW.addScaledVector(palm.move,.62+.2*focus);
      if(paired[frame])targetW.lerp(wrist,.68*paired[frame]);
      // Transfer the image-space gap between an observed hand and the eyes
      // in shoulder units. With foreshortened shoulders or large yaw the
      // perspective constraint remains the dominant cue. The paired solve
      // may change hand separation, so only adjust its shared height here.
      if(face){
        const facing=ramp((shoulderSize/span-.55)/.34);
        const clear=ramp((1.53-length2(a.target,r.eyes)/width)/.64);
        // A hand alongside the face can be reaching forward independently.
        // Rely more on the face when the wrist lies within the face width.
        const lateral=Math.abs((a.target[0]-r.eyes[0])*r.across[0]+(a.target[1]-r.eyes[1])*r.across[1])/width;
        const centred=.23+.77*ramp((.71-lateral)/.47);
        const trust=facing*Math.max(paired[frame],centred*clear*(.62+.38*(a.fine||0)));
        const residual=(a.target[1]-r.eyes[1])*shoulderSize/width-y.dot(sub(targetW,eye));
        targetW.addScaledVector(y,bounded(residual,-.29*span,.29*span)*.66*trust);
        // Near the face, give the visible index tip a vote in the arm
        // target. This also compensates for a longer hand on the avatar.
        if(palm.tip && a.palm && paired[frame]<1){
          const marker=[a.target[0]+a.palm[1][0],a.target[1]+a.palm[1][1]];
          const nearTip=ramp((1.12-length2(marker,r.eyes)/width)/.55);
          const amount=0.87*nearTip*a.fine*(1-paired[frame])*facing*(.33+.67*centred);
          const pt=targetW.clone().add(palm.tip);
          // A hand held out toward the lens appears larger than a
          // shoulder-plane landmark. Soften the depth adjustment by 10%.
          const local=(marker[1]-r.eyes[1])*shoulderSize/width*.90-y.dot(sub(pt,eye));
          targetW.addScaledVector(y,bounded(local,-.14*span,.14*span)*amount);
        }
      }
      const goal=ray(a.target);
      const X=x.clone().addScaledVector(z,-goal[0]),Y=y.clone().addScaledVector(z,-goal[1]);
      const result=converge(base,upper,lower,targetW,targetE,X,Y,z,focus);
      if(!result)continue;
      const {u,v}=result;
      const confidence=bounded(a.weight*weight*(1+.2*focus));
      const step=(before,after,j)=>{
        const rotation=rot(before,after);
        const delta=new Quaternion().slerp(rotation,confidence);
        write(j,delta);
      };
      step(upper,u,16+side);step(lower,v,18+side);
      write(20+side,palm.turn);
    }
  }
  let lo,hi;
  function prepare(frame,pose){
    const k=sample[frame];
    lo=hi=k;
    while(lo>0 && lo>k-5 && !cuts[lo])lo--;
    while(hi+1<n && hi<k+5 && !cuts[hi+1])hi++;
    for(let i=lo;i<=hi;i++){
      const f=sample[i];
      if(solved[f])continue;
      if(rows[f]){
        pose(f);
        solve(f);
      }
      solved[f]=1;
    }
  }
  function apply(frame){
    const k=sample[frame];
    if(!rows[k])return;
    const changes=new Map(),vec=v3(),part=v3();
    for(let j=16;j<22;j++){
      vec.set(0,0,0);
      const spread=j>=20?.138:.235;
      let total=0;
      for(let i=lo;i<=hi;i++){
        const w=Math.exp(-spread*(i-k)**2);
        part.fromArray(deltas,sample[i]*18+(j-16)*3);
        vec.addScaledVector(part,w);
        total+=w;
      }
      const m=vec.length();
      const delta=m<1e-10?new Quaternion():new Quaternion().setFromAxisAngle(vec.divideScalar(m),m/total);
      changes.set(map[j],delta.multiply(q[map[j]]).normalize());
    }
    if(changes.size)commit31(ctx,changes);
  }
  return {apply,prepare,pairEvidence,reset:()=>{solved.fill(0);deltas.fill(0);}};
}
