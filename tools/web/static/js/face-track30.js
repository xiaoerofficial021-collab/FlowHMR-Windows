// Eyelids, facial movements and eye rotations occupy disjoint channels.
// Frame numbers within each track refer to that actor, not the parent scene.
import {vmdMorphName30,canWriteVmdBoneName} from './pmx-vmd.js';
export const parts30=['eyelids','expression'];
const names={
  eyelids:'eyeBlinkLeft eyeBlinkRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight'.split(' '),
  expression:('browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight '+
    'jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight '+
    'mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight '+
    'mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft '+
    'mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight').split(' ')
};
const active=new Map(),empty=Object.freeze({}),plans=new WeakMap(),previous=new WeakMap();
const numeric=x=>Number.isFinite(x)&&x>=0&&x<=1;
export const faceData30=id=>active.get(id)??empty;
export const hasFace30=id=>active.has(id);
export function clearFaces30(){active.clear();}
function check(t,part){
  if(!t||t.part!==part||!Number.isSafeInteger(t.frames)||t.frames<1||!Number.isSafeInteger(t.first)||t.first<0||t.fps!==30||
     !(t.count>0&&t.count<=t.frames)||!Array.isArray(t.names)||t.names.join(' ')!==names[part].join(' ')||
     ![t.values,t.confidence,t.marks,t.method].every(a=>Array.isArray(a)&&a.length===t.frames)||
     !t.confidence.every(numeric)||!t.values.every(a=>Array.isArray(a)&&a.length===t.names.length&&a.every(numeric))||
     !t.marks.every(a=>!a||(Array.isArray(a)&&a.length===(part==='expression'?18:12)&&
       a.every(p=>p===null||(Array.isArray(p)&&p.length===2&&p.every(Number.isFinite)))))){
    throw new Error('面部轨道与动作不匹配，请重试');
  }
}
export function assignFace30(id,data){
  const before=faceData30(id),next={};
  for(const p of parts30)if(data?.[p]){
    const t=data[p];
    if(t!==before[p])check(t,p);
    next[p]=t;
  }
  if(next.eyelids&&next.expression&&(next.eyelids.first!==next.expression.first||next.eyelids.frames!==next.expression.frames))
    throw new Error('眼部和表情轨道的时间范围不一致');
  if(parts30.every(p=>next[p]===before[p]))return false;
  if(Object.keys(next).length)active.set(id,next);else active.delete(id);
  return true;
}
function token(n){return n.normalize('NFKC').split(/[:|]/).at(-1).toLowerCase().replace(/[\s_.\-]/gu,'');}
const generic=[
  'まばたき','ウィンク２','ｳｨﾝｸ２右','笑い','びっくり','あ','い','う','え','お','口角上げ','口角下げ',
  '上','下','困る','怒り','ぷくー'
];
const virtual={morphTargetDictionary:Object.fromEntries(generic.map((n,i)=>[n,i])),morphTargetInfluences:generic.map(()=>0)};
function compile(root){
  const groups={eyelids:[],expression:[]};
  const inspect=node=>{
    const d=node.morphTargetDictionary,weights=node.morphTargetInfluences;
    if(!d||!weights)return;
    const slots=new Map(),owned=new Set();
    for(const [name,index] of Object.entries(d)){
      if(!Number.isInteger(index)||index<0||index>=weights.length)continue;
      const key=token(name);
      slots.set(key,slots.has(key)?null:{name,index});
    }
    function add(part,key,aliases){
      for(const alias of aliases){
        const target=slots.get(token(alias));
        if(target&&!owned.has(target.index)){
          groups[part].push({...target,node,key});
          owned.add(target.index);
          return true;
        }
      }
      return false;
    }
    const lid=(k,...aliases)=>add('eyelids',k,aliases);
    const face=(k,...aliases)=>add('expression',k,aliases);
    // Prefer independent native blend shapes, otherwise partition a common
    // blink into a shared weight and the remaining side's unilateral wink.
    const native=new Set();
    for(const part of parts30)for(const name of names[part]){
      const short=name.replace(/Left$/,'_L').replace(/Right$/,'_R');
      if(add(part,name,[name,short]))native.add(name);
    }
    if(!native.has('eyeBlinkLeft')&&!native.has('eyeBlinkRight')){
      const left=lid('winkL','ウィンク２','ウインク２','ウィンク','ウインク','左ウィンク','左目閉じ','blinkLeft','blink_L','Fcl_EYE_Close_L');
      const right=lid('winkR','ｳｨﾝｸ２右','ウィンク右２','ウインク２右','ウィンク右','ウインク右','右ウィンク','右目閉じ','blinkRight','blink_R','Fcl_EYE_Close_R');
      const both=lid(left&&right?'jointBlink':'sharedBlink','まばたき','瞬き','両目閉じ','blink','eyesClose','eyeClose','Fcl_EYE_Close');
      for(const t of groups.eyelids)if(t.node===node&&(t.key==='winkL'||t.key==='winkR')){
        if(!both)t.key=t.key==='winkL'?'eyeBlinkLeft':'eyeBlinkRight';
        else if(!left||!right)t.key='unused';
      }
    }
    if(!native.has('eyeSquintLeft')&&!native.has('eyeSquintRight'))
      lid('softEyes','笑い','細目','目細め','Fcl_EYE_Joy');
    if(!native.has('eyeWideLeft')&&!native.has('eyeWideRight'))
      lid('wideEyes','びっくり','見開き','目見開き','eyesWide','Fcl_EYE_Surprised');
    if(!native.has('jawOpen')){
      face('aa','あ','口あ','Fcl_MTH_A','vrc.v_aa','viseme_aa','aa');
      face('ih','い','口い','Fcl_MTH_I','vrc.v_ih','viseme_I','ih');
      face('ou','う','口う','Fcl_MTH_U','vrc.v_ou','viseme_U','ou');
      face('ee','え','口え','Fcl_MTH_E','vrc.v_e','viseme_E','ee');
      face('oh','お','口お','Fcl_MTH_O','vrc.v_oh','viseme_O','oh');
    }
    if(!native.has('mouthSmileLeft')&&!native.has('mouthSmileRight'))
      face('smile','口角上げ','にやり','にっこり','mouthSmile','Fcl_MTH_Joy','smile');
    if(!native.has('mouthFrownLeft')&&!native.has('mouthFrownRight'))
      face('frown','口角下げ','口角下','への字','mouthFrown','Fcl_MTH_Sorrow');
    if(!native.has('cheekPuff'))face('puff','ぷくー','ぷくぅ','頬膨らみ','頬ふくらみ','膨れっ面','Fcl_MTH_Puff');
    if(![...native].some(k=>k.startsWith('brow'))){
      face('raised','上','眉上','眉上げ','眉毛上','Fcl_BRW_Surprised');
      face('lowered','下','眉下','眉下げ','真面目','眉毛下');
      face('inner','困る','困り','困り眉','Fcl_BRW_Sorrow');
      face('knit','怒り','怒り眉','Fcl_BRW_Angry');
    }
  };
  if(root.traverse)root.traverse(inspect);else inspect(root);
  for(const p of parts30)groups[p]=groups[p].filter(t=>t.key!=='unused');
  return groups;
}
function bindings(root){
  if(!root)root=virtual;
  if(!plans.has(root))plans.set(root,compile(root));
  return plans.get(root);
}
export function bindings30(root){
  const plan=bindings(root);
  return {eyelids:plan.eyelids.length,expression:plan.expression.length};
}
const cap=x=>Math.min(1,Math.max(0,x));
function converted(t,i){
  const v=t.values[i],x=Object.create(null);
  t.names.forEach((k,j)=>x[k]=v[j]);
  if(t.part==='eyelids'){
    const l=x.eyeBlinkLeft,r=x.eyeBlinkRight;
    const both=Math.min(l,r),strong=Math.max(l,r);
    x.jointBlink=both;x.sharedBlink=(l+r)/2;
    x.winkL=l-both;x.winkR=r-both;
    x.softEyes=.28*Math.min(x.eyeSquintLeft,x.eyeSquintRight)*(1-strong);
    x.wideEyes=.5*(x.eyeWideLeft+x.eyeWideRight)*(1-strong)*(1-x.softEyes);
    return x;
  }
  // A convex mixture of actual mouth poses, with a separate, reduced corner
  // offset. No speech recognition or phoneme timing is inferred from sound.
  const open=cap(x.jawOpen*(1-.77*x.mouthClose));
  const round=cap(.93*x.mouthPucker+.88*x.mouthFunnel);
  const smile=.5*(x.mouthSmileLeft+x.mouthSmileRight);
  const frown=.5*(x.mouthFrownLeft+x.mouthFrownRight);
  const spread=cap(.52*(x.mouthStretchLeft+x.mouthStretchRight)+.63*smile);
  const broad=open*(1-round),small=1-open;
  x.aa=broad*(1-.62*spread);
  x.ee=.62*broad*spread;
  x.oh=round*open*(.48+.52*open);
  x.ou=round*(open*.52+.17)*small;
  x.ih=.32*spread*small*(1-round)*Math.min(1,open*6);
  x.smile=smile*(1-.55*open)*(1-.6*round);
  x.frown=frown*(1-.40*open);
  x.puff=x.cheekPuff*small;
  const up=.5*(x.browOuterUpLeft+x.browOuterUpRight);
  const down=.5*(x.browDownLeft+x.browDownRight);
  x.raised=cap(.74*up+.26*x.browInnerUp)*(1-down);
  x.lowered=down*.45;
  x.inner=cap(x.browInnerUp-up*.72)*.67*(1-down);
  x.knit=.48*down*(1-x.browInnerUp);
  return x;
}
export function applyFace30(root,data,frame){
  if(!root||(!previous.has(root)&&!data?.eyelids&&!data?.expression))return;
  const plan=bindings(root),last=previous.get(root)??new Map();
  for(const part of parts30){
    if(!plan[part].length)continue;
    const t=data?.[part];
    if(!t||!Number.isFinite(frame)||frame<0||frame>=t.frames){
      for(const slot of plan[part])if(last.has(slot)){
        slot.node.morphTargetInfluences[slot.index]=last.get(slot);
        last.delete(slot);
      }
      continue;
    }
    const i=Math.floor(frame),j=Math.min(i+1,t.frames-1),alpha=frame-i;
    const a=converted(t,i),b=alpha&&i!==j?converted(t,j):a;
    for(const slot of plan[part]){
      const {node,index,key}=slot;
      if(!last.has(slot))last.set(slot,node.morphTargetInfluences[index]);
      node.morphTargetInfluences[index]=cap(a[key]+(b[key]-a[key])*alpha);
    }
  }
  if(last.size)previous.set(root,last);else previous.delete(root);
}
export function csv30(t){
  check(t,t.part);
  const rows=[['frame_30fps','source_frame_30fps','time_s','observed','confidence','method',...t.names].join(',')];
  t.values.forEach((v,i)=>rows.push([i,t.first+i,(i/30).toFixed(6),t.marks[i]?1:0,t.confidence[i],
    ['none','landmarks','contours','combined'][t.method[i]],...v].join(',')));
  return rows.join('\r\n')+'\r\n';
}
export function appendFace30(bytes,data,model,start,frames){
  if(!data?.eyelids&&!data?.expression)return bytes;
  if(!Number.isSafeInteger(start)||start<0||!Number.isSafeInteger(frames)||frames<1||start+frames>0xffffffff)
    throw Error('面部动作的帧范围无效');
  const base=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  const at=54+111*base.getUint32(50,true);
  if(at+20>bytes.length||base.getUint32(at,true)!==0)throw Error('无法在已有表情的 VMD 上追加面部轨道');
  const plan=bindings(model);
  const writers=[],taken=new Set();
  let count=0;
  for(const p of parts30){
    const t=data[p];
    if(!t)continue;
    check(t,p);
    if(t.frames!==frames)throw new Error('表情与人物动作长度不一致，请重试');
    const tracks=[];
    for(const {key,name} of plan[p]){
      if(taken.has(name)||!canWriteVmdBoneName(name))continue;
      taken.add(name);
      tracks.push({key,name:vmdMorphName30(name),values:new Float32Array(frames),peak:0});
    }
    if(!tracks.length)continue;
    if(frames*tracks.length>15000000)throw Error('表情关键帧过多，请分段导出');
    for(let f=0;f<frames;f++){
      const pose=converted(t,f);
      for(const w of tracks){
        w.values[f]=cap(pose[w.key]);w.peak=Math.max(w.peak,w.values[f]);
      }
    }
    const moving=tracks.filter(w=>w.peak>0);
    for(const w of (moving.length?moving:tracks.slice(0,1))){
      count++;
      for(let f=1;f<frames;f++)if(f===frames-1||w.values[f]!==w.values[f-1]||w.values[f]!==w.values[f+1])count++;
      writers.push(w);
    }
  }
  if(!count)return bytes;
  const output=new Uint8Array(bytes.length+23*count),dv=new DataView(output.buffer);
  output.set(bytes.subarray(0,at));
  dv.setUint32(at,count,true);
  let dest=at+4;
  for(const w of writers){
    for(let f=0;f<frames;f++){
      if(f>0&&f<frames-1&&w.values[f]===w.values[f-1]&&w.values[f]===w.values[f+1])continue;
      output.set(w.name,dest);
      dv.setUint32(dest+15,start+f,true);
      dv.setFloat32(dest+19,w.values[f],true);
      dest+=23;
    }
  }
  // Preserve existing camera, lighting, shadow, visibility and IK bytes.
  output.set(bytes.subarray(at+4),dest);
  return output;
}
export function morphVmd30(t,{mesh=null,start=0}={}){
  const bytes=new Uint8Array(74);
  bytes.set(new TextEncoder().encode('Vocaloid Motion Data 0002'));
  bytes.set(new TextEncoder().encode('FlowHMR Face'),30);
  let out=appendFace30(bytes,{[t.part]:t},mesh,start,t.frames);
  if(out===bytes&&mesh)out=appendFace30(bytes,{[t.part]:t},null,start,t.frames);
  if(out===bytes)throw Error('未找到可输出的变形通道');
  return out;
}
export function drawFaceMarks30(ctx,id,source,unit){
  const data=faceData30(id);
  for(const part of parts30){
    const track=data[part],points=track?.marks[source-track?.first];
    if(!points)continue;
    const eyes=part==='eyelids';
    const paths=eyes?[[0,6,true],[6,12,true]]:[[0,8,true],[8,13,false],[13,18,false]];
    ctx.save();
    ctx.lineCap=ctx.lineJoin='round';
    for(const [i,end,closed] of paths){
      const q=points.slice(i,end);
      if(!q.every(p=>p&&p.every(Number.isFinite)))continue;
      ctx.beginPath();ctx.moveTo(...q[0]);
      q.slice(1).forEach(p=>ctx.lineTo(...p));
      if(closed)ctx.closePath();
      ctx.lineWidth=2.8*unit;ctx.strokeStyle='rgba(10,22,36,.8)';ctx.stroke();
      ctx.lineWidth=1.5*unit;ctx.strokeStyle=eyes?'#81deff':'#ffba88';ctx.stroke();
    }
    ctx.restore();
  }
}
