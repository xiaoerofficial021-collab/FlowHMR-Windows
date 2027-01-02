// FlowHMR Detail 2.5 panel. All state is scoped to a single target PMX rig.
const names = ['食指','中指','小指','无名指','拇指'];
const memory = new WeakMap();
function need(ok,why){if(!ok)throw new Error(why);}
function selection(entry,side,digit,segment){
  const ids=[];
  const wanted=digit===-1?[0,1,2,3,4]:[digit];
  const sides=side===2?[0,1]:[side];
  if(digit===5){
    const joints=sides.map(s=>20+s);
    need(joints.every(j=>Number.isInteger(entry.rig.sourceToTarget[j])&&entry.rig.sourceToTarget[j]>=0),'请先绑定角色手腕。');
    return joints;
  }
  for(const s of sides)for(const d of wanted){
    const part=segment===-1?[0,1,2]:[segment];
    const js=part.map(k=>22+15*s+3*d+k);
    const mapped=js.filter(j=>Number.isInteger(entry.rig.sourceToTarget[j])&&entry.rig.sourceToTarget[j]>=0);
    need(mapped.length===js.length || (d===4 && segment===-1 && mapped.length===2),
      (s?'右':'左')+names[d]+'映射不完整，请先检查角色的骨骼映射。');
    ids.push(...mapped);
  }
  return ids;
}
function snapshot(e,f,ids,api) {
  need(api.visible(e,f),'样本帧的人物不可见，请另选一帧。');
  need(e.rig.apply(f),'无法求解样本姿态。');
  return ids.map(j=>{
    const q=e.mesh.skeleton.bones[e.rig.sourceToTarget[j]].quaternion.toArray();
    need(q.every(Number.isFinite)&&Math.hypot(...q)>.99,'样本旋转异常。');
    return q;
  });
}
// Manual open-hand preset. This operates on the local motion of one digit,
// using its PMX rest axis (standard MMD Z for standalone VMD). Limits are
// editing heuristics for open gestures, not a classifier or anatomy model.
function openPalm(qs,right,normal=[0,0,1]) {
  const rad=Math.PI/180,axis=normal.map(x=>right?x:-x);
  const rows=qs.map(q=>{
    const n=Math.hypot(...q.slice(0,3));
    const k=n<1e-9?0:(q[3]<0?-1:1)*2*Math.atan2(n,Math.abs(q[3]))/(n*rad);
    return q.slice(0,3).map(v=>v*k);
  });
  const bend=rows.map(v=>v.reduce((s,x,i)=>s+x*axis[i],0));
  // Back off for clearly curled digits that may be intentional in a mixed pose.
  const folded=bend.reduce((s,v)=>s+Math.max(0,v),0);
  const t=Math.max(0,Math.min(1,(folded-60)/50)),mix=1-t*t*(3-2*t);
  if(mix<1e-6)return qs;
  // Smooth knee: preserve small movement and gradually cap large components.
  function limit(x,cap){
    const pivot=.40*cap;
    return x<=pivot?x:pivot+(cap-pivot)*Math.tanh((x-pivot)/(cap-pivot));
  }
  let changed=false;
  const out=rows.map((v,j)=>{
    const residual=v.map((x,i)=>x-bend[j]*axis[i]),d=Math.hypot(...residual);
    const ratio=d<1e-9?1:limit(d,[7,2.2,1.6][j])/d;
    const flex=limit(Math.max(0,bend[j]),[15,13,8][j]);
    const target=v.map((x,i)=>x+mix*(axis[i]*flex+residual[i]*ratio-x));
    if(!target.some((x,i)=>Math.abs(v[i]-x)>1e-6))return qs[j];
    changed=true;
    const n=Math.hypot(...target),half=n*rad/2,k=n<1e-9?0:Math.sin(half)/n;
    const q=[...target.map(x=>x*k),Math.cos(half)];
    return qs[j][3]<0?q.map(x=>-x):q;
  });
  return changed?out:qs;
}

// Direction-aware manual fist correction, one chain at a time. The user
// chooses a fist interval. The values form a soft editing preset, not
// anatomical measurements. Coordinates are XYZW; PMX's ±Z is shared by VMD.
function closeGrip(qs,right,normal=[0,0,1]) {
  const side=right?1:-1,rad=Math.PI/180,axis=normal.map(t=>t*side);
  const clamp=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
  const ease=x=>{const t=clamp(x,0,1);return t*t*(3-2*t);};
  const vector=q=>{
    const l=Math.hypot(q[0],q[1],q[2]);
    const factor=l<1e-8?0:(q[3]<0?-1:1)*2*Math.atan2(l,Math.abs(q[3]))/(l*rad);
    return q.slice(0,3).map(x=>x*factor);
  };
  const v=qs.map(vector),z=v.map(r=>r.reduce((s,p,i)=>s+p*axis[i],0));
  // Leave neutral fingers alone, even when all four fingers were selected.
  const sum=v.reduce((s,r)=>s+Math.hypot(...r),0),mix=ease((sum-38)/82);
  if(mix<=.000001)return qs;
  // Keep movement within the chosen pose. A reversed component cannot flip
  // the direction of the target and a twisted tip cannot set the hinge.
  const safe=(u,k)=>u<0 ? Math.min(-u,k) : u;
  const a=safe(z[0],60), b=safe(z[1],74), c=safe(z[2],39);
  const base=54+9*Math.tanh((a-56)/21);
  const mid=67+9*Math.tanh((b-66)/21);
  const tip=34+7*Math.tanh((.45*c+.55*.58*mid-37)/15);
  const targets=[base,mid,Math.min(173-base-mid,tip)];
  return v.map((r,k)=>{
    const off=r.map((x,i)=>x-z[k]*axis[i]);
    const damp=Math.min([.16,.085,.045][k],[5,3,1.8][k]/Math.max(.01,Math.hypot(...off)));
    const t=r.map((x,i)=>x+mix*(targets[k]*axis[i]+damp*off[i]-x));
    const len=Math.hypot(...t),half=len*rad/2,scale=len>1e-8?Math.sin(half)/len:0;
    const q=[...t.map(x=>x*scale),Math.cos(half)];
    return qs[k][3]<0?q.map(x=>-x):q;
  });
}

// Infer the transverse axis from this PMX's relaxed finger bones, not the
// current hand orientation. Standard PMX bones have identity rest rotations.
function gripAxis(e,first){
  const side=first>=37?37:22;
  const bone=j=>e.asset?.rest?.bones?.[e.rig.sourceToTarget[j]];
  const a=bone(side),b=bone(side+6),base=bone(first),end=bone(first+2);
  if(!a||!b||!base||!end)return [0,0,1];
  const delta=(from,to)=>to.worldPosition.map((v,i)=>v-from.worldPosition[i]);
  const norm=u=>{const len=Math.hypot(...u);need(len>1e-7,'指骨间距过小，无法推算屈曲方向。');return u.map(x=>x/len);};
  const across=delta(a,b),long=norm(delta(base,end));
  const dot=across.reduce((sum,x,i)=>sum+x*long[i],0);
  const axis=norm(across.map((x,i)=>x-long[i]*dot));
  need(Math.abs(axis[2])>.60,'当前 PMX 手掌静止方向不常见，请改用借帧方式。');
  for(let j=first;j<first+3;j++){
    const q=bone(j)?.worldQuaternion;
    if(q)need(Math.hypot(q[0],q[1],q[2])<.02,'当前指骨带静止旋转，请改用借帧方式。');
  }
  return axis[2]<0?axis.map(x=>-x):axis;
}
// Only for a user-confirmed palms-forward gesture. Build the palm plane
// from knuckle bases, so curled fingertips do not dictate wrist direction.
// Work in world space and conjugate the swing into the wrist's parent frame.
function wristForward(e,id){
  const node=j=>e.mesh.skeleton.bones[e.rig.sourceToTarget[j]];
  const wrist=node(id),base=id===20?22:37;
  const point=j=>{
    const b=node(j);
    need(b,'缺少腕骨、指根或上身映射，请改用手腕局部旋转。');
    return b.getWorldPosition(b.position.clone());
  };
  const unit=v=>{
    need(Number.isFinite(v.lengthSq())&&v.lengthSq()>1e-12,'掌面或肩线方向不明确，请改用手腕局部旋转。');
    return v.normalize();
  };
  const cross=(a,b)=>{
    const n=unit(a).cross(unit(b));
    need(n.lengthSq()>.025,'指根或肩部方向不明确，请检查映射。');
    return unit(n);
  };
  need(wrist?.parent,'未找到手腕的父骨。');
  // Upper-arm pivots are near the shoulder sockets. Hip pivots are
  // preferable to the root bone, which can be a ground controller.
  const L=point(16),R=point(17);
  const up=L.clone().add(R).sub(point(1)).sub(point(2));
  const front=cross(L.sub(R),up);
  for(const j of [base,base+6]){
    let p=node(j);
    while(p&&p!==wrist)p=p.parent;
    need(p===wrist,'指根未绑定到当前腕骨，请检查 PMX 重定向。');
  }
  const a=point(base),b=point(base+6),along=a.clone().add(b).multiplyScalar(.5).sub(point(id));
  const palm=cross(along,b.sub(a)).multiplyScalar(id===21?1:-1);
  const dot=Math.max(-1,Math.min(1,palm.dot(front))),angle=Math.acos(dot);
  const rad=Math.PI/180;
  // No arbitrary 180-degree flip when a hand faces the opposite direction.
  need(angle<145*rad,'掌心方向相反或已翻面。请缩短区间或改用“仅手腕”局部旋转。');
  if(angle<.05*rad)return null;
  const axis=palm.clone().cross(front).normalize();
  const parent=wrist.parent.getWorldQuaternion(wrist.quaternion.clone());
  axis.applyQuaternion(parent.invert()).normalize();
  const turn=wrist.quaternion.clone().setFromAxisAngle(axis,Math.min(angle,55*rad));
  return turn.multiply(wrist.quaternion).normalize().toArray();
}

// PMX inspection uses the static bind skeleton and final, parent-local quaternions.
// No camera, pose template, neighbouring frame or animated world transform.
// SMPL order for the four knuckle limits: index, middle, little, ring.
const ranges={
  wide:{name:'宽容',flex:95,ext:90,radial:40,ulnar:50,curl:[105,125,100],back:[45,25,25],spread:[32,22,38,25],lateral:[0,12,10]},
  standard:{name:'常规',flex:85,ext:80,radial:30,ulnar:40,curl:[100,115,90],back:[35,20,15],spread:[25,18,32,22],lateral:[0,8,6]}
};
function rangeText(p,digit,segment){
  if(digit===5)return '掌屈 '+p.flex+'°，背伸 '+p.ext+'°，桡偏 '+p.radial+'°，尺偏 '+p.ulnar+'°。';
  return (segment===-1?[0,1,2]:[segment]).map(k=>{
    const spread=k?p.lateral[k]+'°':digit===-1?'食、中、无名、小指分别 '+[0,1,3,2].map(i=>p.spread[i]+'°').join('、'):p.spread[digit]+'°';
    return ['指根','中节','末节'][k]+'屈 '+p.curl[k]+'°，伸 '+p.back[k]+'°，侧偏 '+spread+'。';
  }).join(' ');
}
function rangeBasis(e,j,p){
  const wrist=j<22,s=wrist?j-20:Number(j>=37),base=22+15*s,w=20+s;
  const k=wrist?0:(j-base)%3,d=wrist?0:Math.floor((j-base)/3);
  const map=e.rig.sourceToTarget,rest=e.asset?.rest?.bones;
  const node=e.mesh.skeleton.bones[map[j]];
  const fail='当前 PMX 的手骨映射或静止轴不适合范围检查。';
  const bone=i=>{
    const b=rest?.[map[i]];
    need(b&&b.worldPosition?.length===3&&b.worldPosition.every(Number.isFinite),fail);
    return b;
  };
  const point=i=>node.position.clone().fromArray(bone(i).worldPosition);
  const linked=(child,parent)=>{
    let b=bone(child);
    for(let i=0;i<16&&b;i++){
      if(b.parent===map[parent])return;
      b=rest[b.parent];
    }
    need(false,fail);
  };
  const unit=a=>{need(a.lengthSq()>1e-12,fail);return a.normalize();};
  need(node&&Array.from(map).filter(x=>x===map[j]).length===1,fail);
  for(const q of [bone(j).quaternion,bone(j).worldQuaternion]){
    need(q?.length===4&&Math.hypot(...q.slice(0,3))<1e-4&&Math.abs(Math.abs(q[3])-1)<1e-4,fail);
  }
  for(const i of [base,base+3,base+6])linked(i,w);
  linked(j,wrist?18+s:(k?j-1:w));
  if(!wrist&&k<2)linked(j+1,j);
  const along=unit(point(base+3).sub(point(w)));
  const across=unit(point(base).sub(point(base+6)));
  need(Math.abs(along.dot(across))<.65,fail);
  const n=unit(across.clone().cross(along)).multiplyScalar(s?1:-1);
  const u=unit(wrist?point(w).sub(point(18+s)):k===2?point(j).sub(point(j-1)):point(j+1).sub(point(j)));
  need(u.dot(along)>.65&&Math.abs(u.dot(n))<.65,fail);
  const h=unit(u.clone().cross(n)),v=h.clone().cross(u);
  const sign=Math.sign(h.dot(across));
  need(Math.abs(h.dot(across))>.5,fail);
  const label=(s?'右':'左')+(wrist?'手腕':names[d]+['指根','中节','末节'][k]);
  const deg=Math.PI/180,clamp=(a,lo,hi)=>Math.max(lo,Math.min(hi,a));
  const rot=(axis,a)=>node.quaternion.clone().setFromAxisAngle(axis,a*deg);
  return raw=>{
    const q=node.quaternion.clone().fromArray(raw).normalize();
    const dir=u.clone().applyQuaternion(wrist?q.clone().invert():q);
    const y=(wrist?-1:1)*dir.dot(v),x=dir.dot(u);
    const b=Math.hypot(y,x)<1e-7?0:Math.atan2(y,x)/deg;
    const l=Math.asin(clamp((wrist?-1:1)*dir.dot(h),-1,1))/deg;
    const cap=k?p.lateral[k]:p.spread[d];
    const limitB=wrist?clamp(b,-p.ext,p.flex):clamp(b,-p.back[k],p.curl[k]);
    const limitL=wrist?sign*clamp(sign*l,-p.ulnar,p.radial):clamp(l,-cap,cap);
    const bend=Math.abs(limitB-b)>1e-4?limitB:b;
    const side=Math.abs(limitL-l)>1e-4?limitL:l;
    const over=Math.max(Math.abs(bend-b),Math.abs(side-l));
    let target=null;
    if(over>1e-4){
      // Preserve axial twist exactly. Wrist twist precedes swing; digit twist follows it.
      const delta=rot(v,l-side);
      const fixed=wrist?q.multiply(rot(h,-b)).multiply(delta).multiply(rot(h,bend)):
        rot(h,bend).multiply(delta).multiply(rot(h,-b)).multiply(q);
      target=fixed.normalize().toArray();
    }
    const desc=label+' '+(b<0?'伸':'屈')+Math.abs(b).toFixed(1)+'° '+
      (wrist?(sign*l<0?'尺偏':'桡偏'):'侧偏')+Math.abs(l).toFixed(1)+'°';
    return {target,over,desc};
  };
}

export function inspectRange(e,api,{side,digit,segment=-1,start,end,profile='wide'}){
  need(['wide','standard'].includes(profile),'请选择关节范围。');
  const preset=ranges[profile];
  need([0,1,2].includes(side)&&[-1,0,1,2,3,5].includes(digit)&&[-1,0,1,2].includes(segment),'请选择四指、单指或手腕。');
  need(Number.isInteger(start)&&Number.isInteger(end)&&start>=0&&start<=end&&end<e.motion.frames,'请核对起止帧。');
  const ids=(digit===-1?[0,1,2,3]:[digit]).flatMap(d=>selection(e,side,d,segment));
  const checks=ids.map(j=>rangeBasis(e,j,preset)),tracks=ids.map(j=>[j,[]]);
  const wrists=[];
  let peak=null,count=0,frames=0;
  try{
    for(let f=start;f<=end;f++){
      const rows=snapshot(e,f,ids,api);
      let changed=false;
      for(let i=0;i<ids.length;i++){
        const result=checks[i](rows[i]);
        if(start===end&&digit===5)wrists.push(result.desc+(result.target?'（越界）':''));
        if(!peak||result.over>peak.over)peak={...result,frame:f+1};
        tracks[i][1].push(result.target);
        if(result.target){count++;changed=true;}
      }
      if(changed)frames++;
    }
  }finally{api.redraw(e);}
  const targets=tracks.filter(t=>t[1].some(Boolean));
  const edit=count?{kind:'grip',start,end,weight:1,fade:0,targets}:null;
  const message=preset.name+' · '+(start===end?
    '第 '+(start+1)+' 帧，'+(count?count+' 处越界。':'未发现越界。')+
      (wrists.length?wrists.join('。'):(count?'最大越界为':'示例为')+peak.desc)+'。':
    '第 '+(start+1)+'–'+(end+1)+' 帧，'+(count?frames+' 帧共 '+count+' 处越界。最大越界':'未发现越界。示例')+
      '第 '+peak.frame+' 帧，'+peak.desc+'。');
  return {edit,count,frames,message};
}

export function makeEdit(e,api,o){
  if(o.kind==='rom')return inspectRange(e,api,o).edit;
  const {side,digit,segment,kind,start,end,weight,fade,sample,axis,degrees}=o;
  const n=e.motion.frames;
  const inside=f=>Number.isInteger(f)&&f>=0&&f<n;
  need(inside(start)&&inside(end)&&start<=end,'请核对起止帧，单帧修补时两者填同一帧。');
  need(Number.isInteger(fade)&&fade>=0&&fade<=90 && weight>0 && weight<=1,'渐变应为 0–90 帧，强度为 1–100%。');
  need([0,1,2].includes(side)&&[-1,0,1,2,3,4,5].includes(digit)&&[-1,0,1,2].includes(segment),'请选择手指。');
  need(kind!=='front'||digit===5,'掌心朝前只调整手腕。');
  const chain=kind==='grip'||kind==='palm';
  if(chain)need(segment===-1&&digit<4,'防反折只支持食指至小指的完整三节。');
  const ids=chain&&digit===-1?[0,1,2,3].flatMap(d=>selection(e,side,d,-1)):selection(e,side,digit,segment);
  for(let f=start;f<=end;f++) need(api.visible(e,f),'区间跨过角色不可见帧，请分段处理。');
  let targets;
  if(kind==='front'){
    const shots=e.actor.meta?.shot_ids;
    targets=ids.map(j=>[j,[]]);
    let changed=false;
    for(let f=start;f<=end;f++){
      if(shots)need(shots[f]===shots[start],'请按镜头分段修正。');
      const raw=snapshot(e,f,ids,api);
      e.mesh.updateMatrixWorld(true);
      ids.forEach((id,i)=>{
        const q=wristForward(e,id);
        if(q)changed=true;
        targets[i][1].push(q||raw[i]);
      });
    }
    need(changed,'当前掌心已朝向角色正前方，未改动。');
  }else if(chain){
    const shots=e.actor.meta?.shot_ids;
    const axes=ids.filter((_,k)=>k%3===0).map(j=>gripAxis(e,j));
    targets=ids.map(j=>[j,[]]);
    let changed=false;
    for(let f=start;f<=end;f++){
      if(shots)need(shots[f]===shots[start],'指节纠偏请按镜头分段。');
      const rows=snapshot(e,f,ids,api);
      for(let k=0;k<ids.length;k+=3){
        const raw=rows.slice(k,k+3),fixed=(kind==='palm'?openPalm:closeGrip)(raw,ids[k]>=37,axes[k/3]);
        if(raw!==fixed)changed=true;
        for(let j=0;j<3;j++)targets[k+j][1].push(fixed[j]);
      }
    }
    need(changed,'所选指节没有匹配的偏折，未写入。请核对侧别、手势和区间。');
  }else if(kind==='copy'){
    need(inside(sample),'请选择有效样本帧。');
    const ref=snapshot(e,sample,ids,api);
    targets=ids.map((j,k)=>[j,ref[k]]);
  }else if(kind==='bridge'){
    need(inside(start-1)&&inside(end+1),'前后插值需要区间前后各有一帧。');
    const shots=e.actor.meta?.shot_ids;
    if(shots) for(let f=start;f<=end+1;f++) need(shots[f]===shots[start-1],'请勿跨镜头插值。');
    const a=snapshot(e,start-1,ids,api), b=snapshot(e,end+1,ids,api);
    targets=ids.map((j,k)=>[j,a[k],b[k]]);
  }else{
    need(kind==='offset'&&[0,1,2].includes(axis)&&Math.abs(degrees)<=90&&degrees!==0,'请选择局部轴，输入 −90 至 90 度的非零角度。');
    const r=degrees*Math.PI/360,q=[0,0,0,Math.cos(r)]; q[axis]=Math.sin(r);
    targets=ids.map(j=>[j,q.slice()]);
  }
  // v2.2 uses 'grip' as its on-disk and runtime type for already-solved
  // per-frame targets. No solver reruns on draft load, preview or export.
  return {kind:(kind==='palm'||kind==='front')?'grip':kind,start,end,weight,fade:Math.min(fade,Math.floor((end-start)/2)),targets};
}
function validEdit(e,o){
  const int=Number.isInteger;
  const quat=q=>Array.isArray(q)&&q.length===4&&q.every(Number.isFinite)&&Math.abs(Math.hypot(...q)-1)<.002;
  const valid=t=>Array.isArray(t)&&int(t[0])&&t[0]>=20&&t[0]<=51&&e.rig.sourceToTarget[t[0]]>=0&&
    (o.kind==='grip'?((t[0]===20||t[0]===21||(t[0]-22)%15<12)&&t.length===2&&Array.isArray(t[1])&&t[1].length===o.end-o.start+1&&t[1].some(quat)&&t[1].every(q=>q===null||quat(q))):
      quat(t[1])&&(o.kind==='bridge'?(t.length===3&&quat(t[2])):t.length===2));
  return o && int(o.start)&&int(o.end)&&o.start>=0&&o.start<=o.end&&o.end<e.motion.frames&&
    int(o.fade)&&o.fade>=0&&o.fade<=90&&Number.isFinite(o.weight)&&o.weight>0&&o.weight<=1&&
    ['copy','bridge','offset','grip'].includes(o.kind)&&Array.isArray(o.targets)&&o.targets.length>0&&
    o.targets.length<=30&&o.targets.every(valid)&&new Set(o.targets.map(t=>t[0])).size===o.targets.length;
}
function key(e) {
  return 'flowhmr-detail-2:'+JSON.stringify([e.actor.id,e.libraryId||e.asset.poseStorageKey||e.asset.name,
    e.motion.frames,e.rig.sourceToTarget.slice(22,52)]);
}
const markup=`
<style>
:host {all:initial; position:fixed;z-index:2200;color-scheme:dark;display:block;width:min(324px,calc(100vw - 18px));font:13px/1.45 "Microsoft YaHei UI","Segoe UI",sans-serif;color:#f3f6fc;font-variant-numeric:tabular-nums}
:host([hidden]),[hidden]{display:none!important}*{box-sizing:border-box}
section{border-radius:14px;background:#1b2230;border:1px solid #435065;box-shadow:0 12px 52px #05091d55;overflow:hidden}
header,.pair,.trio,.time,.line,.triple{display:flex;align-items:center;gap:7px}
header{padding:11px 13px;cursor:move;background:#252e40;touch-action:none;user-select:none}
header strong{font-size:15px;flex:1}header span{font-size:11px;letter-spacing:1px;color:#83e2d5}
main{max-height:calc(100vh - 89px);overflow:auto;padding:13px}
p,small{display:block;margin:0;color:#bdc8da;font-size:12px;overflow-wrap:anywhere}
button,select,input{font:inherit;color:inherit;border:1px solid #414e65;background:#273346;border-radius:6px;height:31px;padding:3px 7px;min-width:0}
input[type=number]{width:100%;background:#131b27;font-size:13px}
button,select{cursor:pointer}button:hover:not(:disabled){background:#364760;border-color:#8298b2}button:disabled{opacity:.38;cursor:default}
button:focus-visible,select:focus,input:focus{outline:2px solid #6edccb;outline-offset:1px}select{width:100%}
.time{margin:10px 0;padding-bottom:10px;border-bottom:1px solid #344054}
.time strong{flex:1;text-align:center;color:#8ae4d9;font-size:14px}
.time button{padding:3px 11px;font-weight:600}
.line{margin:8px 0}.line>label{width:57px;flex:none;color:#ccd5e4}.line>span{white-space:nowrap}
.pair>*,.trio>*,.triple>*{flex:1;min-width:0}
.trio{align-items:flex-start;margin:9px 0}.trio label{display:block;color:#c8d3e2;font-size:12px}.trio input{margin:4px 0}
.trio button{width:100%;font-size:12px;height:25px}
#apply{width:100%;height:36px;margin:8px 0;background:#77dbcb;color:#10292c;font-weight:700;border-color:transparent}
#apply:hover:not(:disabled){background:#9ce9dd}input[type=range]{width:100%;accent-color:#74dacd;margin:0;padding:0}
#note{margin-top:9px;min-height:34px;color:#90e4da}#note.bad{color:#ffbc9e}#actor{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#save,#load{font-size:12px}footer{margin-top:9px;padding-top:8px;border-top:1px solid #344054}
#close{width:27px;height:27px;font-size:18px;padding:0}
</style>
<section aria-label="手指修补"><header><strong>手指修补</strong><span>PMX · 2.5</span><button id="close" aria-label="关闭">×</button></header>
<main><p id="actor"></p>
<div id="work">
<div class="time"><button id="prev" aria-label="上一帧">‹</button><strong id="frame"></strong><button id="next" aria-label="下一帧">›</button><button id="one">只修此帧</button></div>
<div class="pair"><select id="side" aria-label="侧别"><option value="0">角色左手</option><option value="1">角色右手</option><option value="2">双手</option></select>
<select id="digit" aria-label="手指或手腕"><option value="0">食指</option><option value="1">中指</option><option value="3">无名指</option><option value="2">小指</option><option value="4">拇指</option><option value="-1">五指</option><option value="5">仅手腕</option></select></div>
<div class="line"><label for="segment">指节</label><select id="segment"><option value="-1">全部指节</option><option value="0">靠近手掌</option><option value="1">中间关节</option><option value="2">靠近指尖</option></select></div>
<div class="line"><label for="kind">修补方式</label><select id="kind"><option value="rom">关节范围检查</option><option value="copy">借用一帧手势</option><option value="bridge">用前后帧补间</option><option value="offset">调整局部旋转</option><option value="grip">手动 · 握拳防反折</option><option value="palm">手动 · 张手防反折</option><option value="front">手动 · 掌心朝前（手腕）</option></select></div>
<div id="rotate" class="pair" hidden><select id="axis" aria-label="局部旋转轴"><option value="0">局部 X 轴</option><option value="1">局部 Y 轴</option><option value="2">局部 Z 轴</option></select><input type="number" id="degrees" min="-90" max="90" value="5" step="1" aria-label="角度"></div>
<div id="rangeBox" hidden>
<div class="line"><label for="profile">关节范围</label><select id="profile"><option value="wide" selected>宽容</option><option value="standard">常规</option></select></div>
<p id="limits" style="color:#8ae4d9;margin:4px 0"></p>
</div>
<p id="help"></p>
<div class="trio">
<label id="sampleBox">样本帧<input id="sample" type="number" min="1"><button data-pin="sample">取当前</button></label>
<label>起始帧<input id="start" type="number" min="1"><button data-pin="start">取当前</button></label>
<label>结束帧<input id="end" type="number" min="1"><button data-pin="end">取当前</button></label>
</div>
<div class="line"><label for="fade">边缘渐变</label><input type="number" id="fade" min="0" max="90" value="1"><span>帧</span></div>
<div class="line"><label for="power">强度</label><input id="power" type="range" min="1" max="100" value="100"><span id="pct">100%</span></div>
<button id="inspect" style="width:100%" hidden>检查所选帧（不修改）</button>
<button id="apply">修补并预览</button>
<div class="triple"><button id="undo">撤销</button><button id="redo">重做</button><button id="go">定位区间</button></div>
<p role="status" id="note"></p>
<div class="pair"><button id="save">保存草稿</button><button id="load">读取草稿</button></div>
<footer><small>按角色动作帧计数，从 1 开始。请导出「当前 PMX」VMD。切换任务或角色前请保存草稿。</small></footer>
</div>
</main></section>`;
export function mountFingers(api){
  const anchor=document.getElementById('resultInfo');
  const toggle=document.createElement('button');
  toggle.type='button';toggle.id='flowFingerToggle';toggle.textContent='手指修补';
  toggle.className='btn-secondary small';toggle.style.cssText='white-space:nowrap;flex:none';
  toggle.title='在当前 PMX 上修补手指和手腕';toggle.setAttribute('aria-expanded','false');
  anchor.before(toggle);
  // Use the viewport's available width, including when its sidebars are resized.
  // Wrap the export group before it can cover the PMX tools.
  const toolbar=anchor.closest?.('.viewport-header');
  if(toolbar){
    toolbar.classList.add('flow-finger-toolbar');
    const layout=document.createElement('style');
    layout.textContent=`
      .viewport-header.flow-finger-toolbar{flex-wrap:wrap;gap:4px 6px}
      .flow-finger-toolbar .viewport-menus{flex:1 0 auto;flex-wrap:wrap;max-width:100%;gap:4px}
      .flow-finger-toolbar .viewport-menus .result-info{width:0;flex:1 1 0;margin-left:0}
      .flow-finger-toolbar :is(#previewCharacter,#retargetCurrent,#flowFingerToggle){height:25px;padding:3px 6px;border-radius:3px}
      .flow-finger-toolbar #flowFingerToggle{font-size:11px}
      .viewport-header.flow-finger-toolbar .downloads{flex-wrap:wrap;max-width:100%;gap:4px}
    `;
    document.head.append(layout);
  }
  const host=document.createElement('div');host.id='flowFingerEditor';host.hidden=true;
  const root=host.attachShadow({mode:'open'});root.innerHTML=markup;
  const g=id=>root.getElementById(id);
  document.body.append(host);
  let bound=null,timer=null,drag=null;
  function say(s,err=false){g('note').textContent=s;g('note').classList.toggle('bad',err);}
  function coords(x,y){host.style.left=Math.max(6,Math.min(x,innerWidth-host.offsetWidth-7))+'px';host.style.top=Math.max(6,Math.min(y,innerHeight-host.offsetHeight-7))+'px';}
  function adjust(){if(!host.hidden)coords(host.offsetLeft,host.offsetTop);}
  const header=root.querySelector('header');
  header.onpointerdown=ev=>{if(ev.target.closest('button'))return;drag=[ev.clientX-host.offsetLeft,ev.clientY-host.offsetTop];header.setPointerCapture(ev.pointerId);};
  header.onpointermove=ev=>{if(drag)coords(ev.clientX-drag[0],ev.clientY-drag[1]);};
  header.onlostpointercapture=()=>{drag=null;};window.addEventListener('resize',adjust);
  function close(){host.hidden=true;clearInterval(timer);timer=null;bound=null;toggle.setAttribute('aria-expanded','false');}
  function sync(){
    const e=api.entry();
    g('work').hidden=!e;
    if(!e){g('actor').textContent='请打开动作任务，应用 PMX 角色并切回角色预览。';bound=null;return;}
    const f=api.current(e), n=e.motion.frames;
    const ok=f>=0&&f<n&&api.visible(e,f);
    const edits=e.rig.handEdits;
    if(bound!==e){
      bound=e;
      if(!memory.has(e))memory.set(e,{redo:[]});
      for(const field of ['sample','start','end']){
        g(field).max=n;g(field).value=ok?f+1:1;
      }
      say('选择手指或手腕，再选修补方式和区间。');
      adjust();
    }
    g('frame').textContent=ok?(f+1)+' / '+n:'未入镜';
    g('actor').textContent=(e.actor.number!=null?'人物 '+e.actor.number+' · ':'')+e.asset.name+'　已修 '+edits.length+' 处';
    g('undo').disabled=!edits.length;g('redo').disabled=!memory.get(e).redo.length;
    g('inspect').disabled=g('apply').disabled=api.busy();g('one').disabled=!ok;
    g('save').disabled=!edits.length;
  }
  toggle.onclick=()=>{
    if(!host.hidden)return close();
    host.hidden=false;toggle.setAttribute('aria-expanded','true');api.pause();sync();
    const view=document.getElementById('viewer').getBoundingClientRect();
    coords(view.right-host.offsetWidth-10,view.top+8);timer=setInterval(sync,180);
  };
  g('close').onclick=close;
  function run(fn){
    try{
      const e=api.entry();need(e&&e===bound,'角色已切换，请确认当前模型后重试。');
      need(!api.busy(),'请等当前计算或骨骼编辑结束。');
      api.pause();fn(e,e.rig.handEdits,memory.get(e));sync();adjust();
    }catch(err){say(err.message,true);}
  }
  const val=id=>g(id).valueAsNumber;
  const idNum=id=>Number(g(id).value);
  function here(e){
    const f=api.current(e);
    need(f>=0&&f<e.motion.frames&&api.visible(e,f),'请定位至该角色可见的帧。');
    return f+1;
  }
  for(const b of root.querySelectorAll('[data-pin]'))b.onclick=()=>run(e=>{g(b.dataset.pin).value=here(e);});
  g('one').onclick=()=>run(e=>{g('start').value=g('end').value=here(e);});
  for(const [id,d] of [['prev',-1],['next',1]]) g(id).onclick=()=>run(e=>api.seek(e,Math.min(e.motion.frames-1,Math.max(0,api.current(e)+d))));
  let lastKind='copy', savedDigit='0', lastPower='100', lastFade='1';
  function chooseTarget(){
    const k=g('kind').value,wrist=g('digit').value==='5';
    const fingers=k==='grip'||k==='palm',front=k==='front';
    g('digit').disabled=front;
    g('digit').querySelector('[value="5"]').disabled=fingers;
    g('segment').disabled=fingers||wrist;
    if(wrist)g('segment').value='-1';
    g('segment').parentElement.hidden=wrist;
    g('rangeBox').hidden=k!=='rom';
    if(k==='rom'){
      g('limits').textContent=rangeText(ranges[g('profile').value],idNum('digit'),idNum('segment'));
      g('help').textContent='按 PMX 静止骨架估算局部角度。先检查所选帧，再按需修正越界分量。保留扭转，不改拇指。';
    }
    else if(wrist)g('help').textContent={
      front:'只转手腕，让掌心朝角色胸口的正前方。先试 60%。手腕位置和指节角度不变。',
      copy:'只借用样本帧的腕骨局部旋转。手指随手掌移动，不改各指弯曲。',
      bridge:'仅用前后帧连接手腕旋转。适合短暂翻腕或跳动。',
      offset:'只转腕骨。先试 5°，方向反了就撤销并改成 −5°。'
    }[k]||'';
    adjust();
  }
  g('digit').onchange=()=>{g('kind').onchange(true);};
  g('profile').onchange=g('segment').onchange=()=>{
    chooseTarget();
    if(g('kind').value==='rom')say('范围已更新，请重新检查所选帧。');
  };
  g('kind').onchange=(targetOnly)=>{
    const k=g('kind').value,grip=k==='grip'||k==='palm';
    if(lastKind!=='front'&&k==='front'){
      savedDigit=g('digit').value;lastPower=g('power').value;lastFade=g('fade').value;
      g('digit').value='5';g('power').value=60;g('fade').value=5;
    }else if(lastKind==='front'&&k!=='front'){
      g('digit').value=savedDigit;g('power').value=lastPower;g('fade').value=lastFade;
    }
    g('pct').textContent=g('power').value+'%';
    lastKind=k;
    if(grip){
      g('segment').value='-1';
      if(Number(g('digit').value)>=4)g('digit').value='2';
      if(targetOnly!==true)g('fade').value=8;
    }
    const scan=k==='rom';
    if(scan&&g('digit').value==='4')g('digit').value='0';
    g('inspect').hidden=!scan;
    g('power').parentElement.hidden=g('fade').parentElement.hidden=scan;
    g('apply').textContent=scan?'只修越界':'修补并预览';
    g('segment').disabled=grip;
    g('digit').querySelector('[value="4"]').disabled=grip||scan;
    g('digit').querySelector('[value="-1"]').textContent=grip||scan?'四指（不含拇指）':'五指';
    g('sampleBox').hidden=k!=='copy';g('rotate').hidden=k!=='offset';
    g('help').textContent={palm:'选手指伸展的片段，压低反弯和侧扭。先试 80% 和渐变 8 帧。拇指和手腕不变。',grip:'只选确认握拳的区间。三节一起纠偏，保留拇指与手腕。两端建议渐变 6–10 帧。',copy:'取动作正确的一帧，只借用所选指节。',bridge:'用起始帧前一帧和结束帧后一帧连接动作。',offset:'角度按每个选中指节叠加。建议先试 ±5°。'}[k];
    chooseTarget();
  };
  g('kind').onchange();
  g('power').oninput=()=>{g('pct').textContent=g('power').value+'%';};
  const middle=(a,b)=>Math.floor((a+b)/2);
  g('go').onclick=()=>run(e=>{
    const a=val('start'),b=val('end');
    need(Number.isInteger(a)&&Number.isInteger(b)&&a>=1&&a<=b&&b<=e.motion.frames,'请核对帧范围。');
    api.seek(e,middle(a,b)-1);
  });
  const rangeOptions=()=>({side:idNum('side'),digit:idNum('digit'),segment:idNum('segment'),start:val('start')-1,end:val('end')-1,profile:g('profile').value});
  g('inspect').onclick=()=>run(e=>say('仅检查。'+inspectRange(e,api,rangeOptions()).message));
  g('apply').onclick=()=>run((e,edits,mem)=>{
    need(edits.length<300,'已到 300 处上限，请先导出。');
    try{
      if(g('kind').value==='rom'){
        const r=inspectRange(e,api,rangeOptions());
        if(!r.edit){say(r.message+'未修改。');return;}
        edits.push(r.edit);mem.redo=[];
        say('已修正，可撤销。修正前'+r.message);
        return;
      }
      const o=makeEdit(e,api,{side:idNum('side'),digit:idNum('digit'),segment:idNum('segment'),kind:g('kind').value,
        start:val('start')-1,end:val('end')-1,sample:val('sample')-1,weight:val('power')/100,fade:val('fade'),
        axis:idNum('axis'),degrees:val('degrees')});
      edits.push(o);mem.redo=[];
      api.seek(e,middle(o.start,o.end));
      say('已修补第 '+(o.start+1)+'–'+(o.end+1)+' 帧，共 '+o.targets.length+' 个关节。可撤销对照。');
    }finally{api.redraw(e);}
  });
  g('undo').onclick=()=>run((e,edits,m)=>{if(edits.length){m.redo.push(edits.pop());api.redraw(e);say('已撤销上一步。');}});
  g('redo').onclick=()=>run((e,edits,m)=>{if(m.redo.length){edits.push(m.redo.pop());api.redraw(e);say('已重做。');}});
  g('save').onclick=()=>run((e,edits)=>{
    localStorage.setItem(key(e),JSON.stringify(edits));say('草稿已保存在本机，按任务和模型区分。');
  });
  g('load').onclick=()=>run((e,edits,m)=>{
    const raw=localStorage.getItem(key(e));need(raw,'没有匹配当前任务及角色的草稿。');
    const data=JSON.parse(raw);
    need(Array.isArray(data)&&data.length>0&&data.length<=300&&data.every(o=>validEdit(e,o)),'草稿无效或骨架映射不匹配。');
    if(edits.length&&!window.confirm('用已保存的草稿替换当前面板修改？'))return;
    edits.splice(0,edits.length,...data);m.redo=[];api.redraw(e);say('已读取本机草稿。');
  });
  root.addEventListener('keydown',ev=>{
    ev.stopPropagation();
    if(ev.key==='Escape')close();
    if(ev.ctrlKey&&!ev.altKey&&ev.key.toLowerCase()==='z'&&!['INPUT','SELECT'].includes(ev.target.tagName)){
      ev.preventDefault();g(ev.shiftKey?'redo':'undo').click();
    }
  });
  return {close};
}
