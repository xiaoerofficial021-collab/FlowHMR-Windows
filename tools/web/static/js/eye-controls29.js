import { $, show, safeStem, downloadBlob } from './utils.js';
import { assignEye29, eyeSlot29, clearEyeSlots29, eyeVmd29, eyeCsv29 } from './eye-track29.js';
import { eyeStatus29, setEyes29 } from './api.js';
import { zipSync } from '../vendor/three/fbx/libs/fflate.module.js';

export function initEyeControls29(bind, remember) {
  const toggle=bind('eyeTracking29'), button=$('eyeTracking29');
  const status=$('eyeStatus29'), tools=$('eyeTools29'), retry=$('eyeRetry29');
  const busy=$('eyeProgress29'), overlay=$('eyeOverlay29');
  const links=[$('saveEyeVmd29'),$('saveEyeCsv29')];
  let job=null,version=0,timer=0,ready=[],lastFrame=[],busySaving=false;
  try {overlay.checked=localStorage.getItem('flowhmr-iris-marks')!=='off';} catch {overlay.checked=true;}
  function notify(){
    window.dispatchEvent(new CustomEvent('flowhmr:eyes29'));
  }
  function setBusy(value) {
    if ((button.getAttribute('aria-busy')==='true')===value)return;
    if(value)button.setAttribute('aria-busy','true');
    else button.removeAttribute('aria-busy');
    window.dispatchEvent(new Event('flowhmr:eyes29-busy'));
  }
  function clear(){
    ++version;
    clearTimeout(timer);timer=0;ready=[];lastFrame=[];
    busySaving=false;button.disabled=false;setBusy(false);
    show(busy,false);show(retry,false);show(tools,false);
    status.textContent='';show(status,false);
    $('eyeFrame29').textContent='';
    for(const link of links)link.disabled=false;
    $('eye29').classList.toggle('active29',toggle.get());
  }
  function message(text,issue=false){
    show(status,!!text);status.textContent=text||'';
    status.classList.toggle('issue29',issue);
  }
  function frameStatus(){
    const person=ready.find(p=>lastFrame.some(f=>f.id===p.id && f.frame>=0 && f.frame<p.track.frames));
    const t=person?.track;
    const f=lastFrame.find(f=>f.id===person?.id)?.frame;
    if(!t||!Number.isInteger(f)||!t.angles[f])return;
    const [yaw,pitch]=t.angles[f];
    const dir=(v,a,b)=>Math.abs(v)<.5?'':(v<0?a:b)+Math.abs(v).toFixed(1)+'°';
    const type=t.points[f]?'识别':'未测到';
    const direction=[dir(yaw,'左','右'),dir(pitch,'下','上')].filter(Boolean).join('  ') || '居中';
    $('eyeFrame29').textContent=type+' · '+direction;
    $('eyeDot29').style.transform='translate('+Math.round(yaw*.56)+'px,'+Math.round(-pitch*.45)+'px)';
    $('eyeMeter29').classList.toggle('inferred29',!t.points[f]);
  }
  window.addEventListener('flowhmr:eye-frame29',e=>{lastFrame=e.detail;frameStatus();});
  window.addEventListener('flowhmr:eyes29-model',e=>{
    if(!ready.length)return;
    const matching=e.detail.filter(actor=>ready.some(x=>x.id===actor.id));
    const missing=matching.some(actor=>actor.model&&!actor.drivers);
    const noModel=matching.length>0 && matching.every(actor=>!actor.model);
    const hint=missing?'当前角色没有可用眼骨，可单独导出视线。':
      noModel?'选择带眼骨的角色可预览眼球动作。':'';
    $('eyeRigHint29').textContent=hint;
    show('eyeRigHint29',!!hint);
  });
  function drop(){
    let changed=false;
    for(const p of job?.scene?.people??(job?[job]:[])){
      if(assignEye29(p.id,null))changed=true;
    }
    if(changed)notify();
  }
  async function sync(command) {
    const current=job;
    if(!current || current.status!=='done')return;
    clearTimeout(timer);
    const seq=++version;
    const valid=()=>seq===version&&job===current;
    busySaving=typeof command==='boolean';
    button.disabled=busySaving;
    const desired=toggle.get();
    if(desired && !button.hasAttribute('aria-busy')){
      setBusy(true);show(busy,true);busy.removeAttribute('value');message('正在读取眼球轨道…');
    }
    show(retry,false);
    try{
      const state=busySaving?await setEyes29(current.id,command):await eyeStatus29(current.id);
      if(!valid())return;
      button.disabled=false;busySaving=false;
      toggle.set(state.enabled);
      $('eye29').classList.toggle('active29',toggle.get());
      if(!state.enabled){drop();clear();return;}
      if(state.busy){
        const rows=state.people;
        const value=Math.round(rows.reduce((s,p)=>s+(p.progress??(p.status==='ready'?100:0)),0)/rows.length);
        busy.value=value;
        setBusy(true);
        const label=rows.find(p=>p.status==='running')?.message || '等待眼球追踪';
        message(label+(rows.length>1?' · '+rows.length+' 人':''));
        timer=setTimeout(()=>sync(),520);return;
      }
      show(busy,false);
      const failures=state.people.filter(p=>p.status==='unavailable');
      ready=state.people.filter(p=>p.status==='ready' && p.track);
      const count=ready.reduce((n,p)=>n+p.track.count,0);
      const frames=ready.reduce((n,p)=>n+p.track.frames,0);
      for(const person of state.people)assignEye29(person.id,person.track??null);
      show(retry,!!failures.length);show(tools,!!ready.length);
      const msg=state.people.find(p=>p.message)?.message;
      if(!ready.length)message(msg||'没有清晰的眼部画面，眼球保持默认朝向',true);
      else {
        const prefix=state.people.length>1?('已识别 '+ready.length+' / '+state.people.length+' 人 · '):'';
        message(prefix+'识别到眼球 '+count+' / '+frames+' 帧'+(failures.length?'，部分未完成':''));
      }
      setBusy(false);notify();frameStatus();
    }catch(err){
      if(!valid())return;
      button.disabled=false;busySaving=false;setBusy(false);
      show(busy,false);
      message(err.message||'眼球追踪暂时不可用',true);
      show(retry,true);
    }
  }
  async function exportTrack(kind){
    if(!ready.length||!job)return;
    const seq=version;
    const ext=kind==='vmd'?'vmd':'csv',stem=safeStem(job.filename)+'_眼球';
    const folder=Object.create(null);
    for(const link of links)link.disabled=true;
    try{
      for(const [i,person] of ready.entries()){
        const group=job.scene?.people;
        const index=group?.findIndex(a=>a.id===person.id)??-1;
        const name=stem+(group?.length>1?'_P'+(index>=0?index+1:i+1):'')+'.'+ext;
        folder[name]=kind==='vmd'?await eyeVmd29(person.track,{start:group?.length>1?person.track.first:0}):
          new TextEncoder().encode('\uFEFF'+eyeCsv29(person.track));
      }
      if(seq!==version)return;
      const names=Object.keys(folder);
      if(names.length===1)downloadBlob(new Blob([folder[names[0]]],{type:kind==='csv'?'text/csv;charset=utf-8':'application/octet-stream'}),names[0]);
      else downloadBlob(new Blob([zipSync(folder,{level:1})],{type:'application/zip'}),stem+'_'+ext+'.zip');
    }catch(e){if(seq===version)message(e.message||'视线导出失败',true);}
    finally{if(seq===version)for(const link of links)link.disabled=false;}
  }
  function optionChanged(){
    $('eye29').classList.toggle('active29',toggle.get());
    if(job?.status==='done'){
      if(!toggle.get()){drop();clear();}
      void sync(toggle.get());
    } else if(toggle.get())message('动作生成后自动分析视线。');
    else clear();
  }
  button.addEventListener('click',()=>{remember();optionChanged();});
  overlay.addEventListener('change',()=>{
    try{localStorage.setItem('flowhmr-iris-marks',overlay.checked?'on':'off');}catch{}
    window.dispatchEvent(new Event('flowhmr:eye-overlay29'));
  });
  retry.addEventListener('click',()=>sync(toggle.get()));
  links[0].addEventListener('click',()=>exportTrack('vmd'));
  links[1].addEventListener('click',()=>exportTrack('csv'));
  return {
    get:toggle.get,
    apply(p){toggle.set(p.eye_tracking===true);$('eye29').classList.toggle('active29',toggle.get());},
    reset(){if(job?.status==='done')optionChanged();else if(!job)clear();},
    attach(next){
      if(next && next.id===job?.id && next.status===job?.status)return;
      if(!next || next.id!==job?.id){clearEyeSlots29();}
      job=next;clear();
      if(!job)return;
      toggle.set(!!job.params?.eye_tracking);
      $('eye29').classList.toggle('active29',toggle.get());
      if(job.status==='done'){
        if(toggle.get())void sync();
      }else if(!['failed','cancelled'].includes(job.status)){
        button.disabled=true;
        if(toggle.get())message('动作生成后自动分析视线。');
      }
    }
  };
}
