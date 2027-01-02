// Shared state belongs to one actor, never to the selected character or camera.
import { Quaternion, Vector3 } from 'three';
const tracks=new Map();
export function drawEyePoints29(ctx,id,sourceFrame,unit){
  const t=tracks.get(id)?.track;
  if(!t)return;
  const observed=t.points[sourceFrame-t.first];
  if(!observed)return;
  ctx.save();
  for(const point of observed){
    if(!point||!point.every(Number.isFinite))continue;
    const [x,y]=point;
    ctx.beginPath();ctx.arc(x,y,7*unit,0,Math.PI*2);
    ctx.strokeStyle='rgba(8,25,39,.9)';ctx.lineWidth=3.8*unit;ctx.stroke();
    ctx.strokeStyle='#66ffe5';ctx.lineWidth=2.1*unit;ctx.stroke();
    ctx.beginPath();ctx.arc(x,y,1.95*unit,0,Math.PI*2);ctx.fillStyle='#c8fff7';ctx.fill();
  }
  ctx.restore();
}
export function eyeSlot29(id) {
  if(!tracks.has(id))tracks.set(id,{track:null,revision:0});
  return tracks.get(id);
}
export function clearEyeSlots29(){
  for(const slot of tracks.values()){slot.track=null;slot.revision++;}
  tracks.clear();
}
export function assignEye29(id,track) {
  if(track && (!Number.isSafeInteger(track.frames)||track.frames<1||track.fps!==30||
    !Number.isInteger(track.first)||track.first<0||!track.count||
    !Array.isArray(track.angles)||track.angles.length!==track.frames||
    !track.angles.every(pair=>Array.isArray(pair)&&pair.length===2&&pair.every(Number.isFinite)&&
      Math.abs(pair[0])<=26.01&&Math.abs(pair[1])<=18.01)||
    !Array.isArray(track.points)||track.points.length!==track.frames))throw new Error('眼球轨道与原片不匹配');
  const slot=eyeSlot29(id);
  if(slot.track===track || (slot.track && track && slot.track.key === track.key))return false;
  slot.track=track;slot.revision++;
  return true;
}
export function activeEye29(motion){
  const t=motion?.eyes29?.track;
  return t?.frames===motion?.frames && t?.count>0 && t.angles?.length===motion.frames ? t : null;
}
function token(value){
  return (value||'').normalize('NFKC').toLowerCase().split(':').pop().replace(/^mixamorig\d*/,'').replace(/[\s._\-]/g,'');
}
function classify(b){
  const n=token(b.userData?.vrmHumanoidBone||b.userData?.originalName||b.name);
  if(['両目','両眼','両瞳','botheyes','eyes','双眼'].includes(n))return 'both';
  if(['左目','左眼','lefteye','eyeleft','leyeball','eyel','leye','eyeballl','jbipleye','facialleye'].includes(n))return 'left';
  if(['右目','右眼','righteye','eyeright','reyeball','eyer','reye','eyeballr','jbipreye','facialreye'].includes(n))return 'right';
  return null;
}
function unique(bones,which,map){
  const hits=[];
  bones.forEach((b,i)=>{if(classify(b)===which)hits.push(i);});
  return hits.length===1 && !map.includes(hits[0])?hits[0]:-1;
}
export function pmxEyeIndices29(bones,map,grants){
  const shared=unique(bones,'both',map);
  const left=unique(bones,'left',map),right=unique(bones,'right',map);
  const pair=[left,right];
  if(shared>=0 && pair.every(i=>i<0 || bones[i].parent===shared ||
    (grants[i]===shared && (bones[i].pmx?.grant?.ratio??1)>.05)))return [shared];
  if(left>=0 && right>=0 && grants[left]!==right && grants[right]!==left)return pair;
  return [];
}
export function rigEyeIndices29(bones,map){
  const left=unique(bones,'left',map),right=unique(bones,'right',map);
  return left>=0&&right>=0?[left,right]:[];
}
const rad=Math.PI/180,up=new Vector3(0,1,0),rightAxis=new Vector3(1,0,0);
function direction(angles,q,z,axis=rightAxis){
  q.setFromAxisAngle(up,angles[0]*rad);
  return q.multiply(z.setFromAxisAngle(axis,-angles[1]*rad)).normalize();
}
export function eyeDriver29(motion,indices,worldRotation,lateral){
  const axis=lateral.clone().setY(0).normalize();
  // Standard MMD rigs use world X, even if their bind shoulders are slightly asymmetric.
  if(Math.abs(axis.z)<.06)axis.set(Math.sign(axis.x)||1,0,0);
  const basis=new Map();
  for(const i of indices){
    const rot=worldRotation[i];
    if(rot)basis.set(i,[rot.clone().invert(),rot.clone()]);
  }
  const rot=new Quaternion(),tmp=new Quaternion(),local=new Quaternion();
  return {
    sample(f){
      const t=activeEye29(motion);
      if(!t || !t.angles[f] || !basis.size)return false;
      direction(t.angles[f],rot,tmp,axis);return true;
    },
    apply(i,q){
      const b=basis.get(i);
      if(b)q.multiply(local.copy(b[0]).multiply(rot).multiply(b[1])).normalize();
    }
  };
}
export function eyeCsv29(t){
  const rows=['frame_30fps,source_frame_30fps,time_s,yaw_right_deg,pitch_up_deg,confidence,observed,right_x,right_y,left_x,left_y'];
  t.angles.forEach(([yaw,pitch],i)=>{
    const points=t.points[i];
    rows.push([i,t.first+i,(i/30).toFixed(6),yaw,pitch,t.confidence[i],points?1:0,
      ...(points?.[0]??['','']),...(points?.[1]??['',''])].join(','));
  });
  return rows.join('\r\n')+'\r\n';
}
export async function eyeVmd29(t,options={}){
  const {encodePmxVmd}=await import('./pmx-vmd.js');
  const bones=[{name:'両目',index:0}];
  const q=new Quaternion(),z=new Quaternion();
  const vmd={tracks:bones,ikNames:[],rootBoneIndex:-1,sample(f,qs,ts){
    direction(t.angles[f],q,z).toArray(qs);ts.fill(0);return true;
  }};
  const out=await encodePmxVmd({solver:{vmd},rest:{bones},frameCount:t.frames,fps:30,
    startFrame:options.start??0,modelName:'FlowHMR Eyes',signal:options.signal});
  // A gaze-only layer must not reset visibility or IK on the body track.
  const end=54+111*t.frames+20;
  const bytes=out.slice(0,end);
  new DataView(bytes.buffer).setUint32(end-4,0,true);
  return bytes;
}
