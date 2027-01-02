import {$,show,safeStem,downloadBlob} from './utils.js';
import {faceStatus30,setFace30} from './api.js';
import {parts30,assignFace30,faceData30,clearFaces30,morphVmd30,csv30,bindings30} from './face-track30.js';
import {zipSync} from '../vendor/three/fbx/libs/fflate.module.js';

export function initFaceControls30(bind,remember){
  const box=$('faces30'),progress=$('faceProgress30'),retry=$('faceRetry30'),overlay=$('faceOverlay30');
  const groups=parts30.map((part,j)=>{
    const id=j?'expression':'eyelid',title=j?'Expression':'Eyelid';
    return {part,id,label:j?'表情':'眼部动作',param:id+'_tracking',switch:bind(id+'Tracking30'),
      button:$(id+'Tracking30'),status:$(id+'Status30'),tools:$(id+'Tools30'),readout:$(id+'Readout30'),
      vmd:$('save'+title+'Vmd30'),csv:$('save'+title+'Csv30')};
  });
  let job=null,seq=0,timer=0,last=[],ids=[],post=Promise.resolve(),anyReady=false;
  try{overlay.checked=localStorage.getItem('flowhmr-face-marks')!=='off';}catch{}
  const read=()=>Object.fromEntries(groups.map(g=>[g.param,g.switch.get()]));
  const notify=()=>window.dispatchEvent(new Event('flowhmr:face30'));
  const enabled=()=>groups.some(g=>g.switch.get());
  function busy(on){
    if(box.getAttribute('aria-busy')===String(on))return;
    box.setAttribute('aria-busy',String(on));
    window.dispatchEvent(new Event('flowhmr:face30-busy'));
  }
  function message(g,text='',issue=false){
    g.status.textContent=text;show(g.status,!!text);
    g.status.classList.toggle('issue29',issue);
    $(g.id+'Part30').classList.toggle('active29',g.switch.get());
  }
  function clearGroup(g){
    message(g);show(g.tools,false);g.readout.textContent='';
    g.csv.disabled=g.vmd.disabled=false;
  }
  function detach(){
    ++seq;clearTimeout(timer);timer=0;last=[];ids=[];anyReady=false;
    clearFaces30();busy(false);show(progress,false);show(retry,false);show('faceInfo30',false);
    for(const g of groups){g.button.disabled=false;clearGroup(g);}
  }
  function refresh(){
    if(!anyReady)return;
    const missing=new Set();
    let withModel=false;
    for(const g of groups){
      const actors=last.filter(a=>faceData30(a.id)[g.part]);
      const actor=actors.find(a=>a.visible&&a.frame>=0&&a.frame<faceData30(a.id)[g.part].frames);
      for(const a of actors){
        if(a.mesh)withModel=true;
        if(a.mesh&&!bindings30(a.mesh)[g.part])missing.add(g.label);
      }
      if(!actor){g.readout.textContent='';continue;}
      const t=faceData30(actor.id)[g.part],f=actor.frame;
      if(!t?.values[f])continue;
      const pc=k=>Math.round(t.values[f][t.names.indexOf(k)]*100)+'%';
      const prefix=(actors.length>1?'P'+(actor.person??1)+' · ':'')+(t.marks[f]?'':'补帧 · ');
      g.readout.textContent=prefix+(g.part==='eyelids'?
        '闭合  左 '+pc('eyeBlinkLeft')+'  右 '+pc('eyeBlinkRight'):
        '张口 '+pc('jawOpen')+'  ·  提眉 '+pc('browInnerUp'));
    }
    const text=missing.size?'当前角色缺少可识别的'+[...missing].join('、')+'变形，可单独导出。':
      last.length&&!withModel?'选择带面部变形的角色可预览，也可单独导出。':'';
    $('faceHint30').textContent=text;show('faceHint30',!!text);
  }
  window.addEventListener('flowhmr:face30-frame',e=>{last=e.detail;refresh();});
  function localSwitches(){
    // Remove disabled groups immediately, including on a paused frame. Keep
    // the other group's track in place until its own option changes.
    let changed=false;
    for(const id of ids){
      const next={...faceData30(id)};
      for(const g of groups)if(!g.switch.get())delete next[g.part];
      if(assignFace30(id,next))changed=true;
    }
    for(const g of groups)if(!g.switch.get())clearGroup(g);
    anyReady=groups.some(g=>ids.some(id=>!!faceData30(id)[g.part]));
    show('faceMarkRow30',anyReady);
    show('faceInfo30',anyReady);
    if(changed)notify();
  }
  function present(data){
    ids=data.people.map(p=>p.id);
    for(const g of groups)g.switch.set(!!data.enabled[g.part]);
    const pending=data.busy;
    show(retry,false);show(progress,pending);
    if(pending){
      busy(true);
      const stats=[];
      for(const g of groups){
        if(!g.switch.get()){clearGroup(g);continue;}
        const rows=data.people.map(p=>p.states[g.part]);
        stats.push(...rows.map(r=>r.progress??0));
        const task=rows.find(r=>r.status==='running')??rows.find(r=>r.status==='queued');
        if(task)message(g,task.message);
        else if(g.tools.classList.contains('hidden'))message(g,'正在读取轨道…');
      }
      progress.value=stats.reduce((a,b)=>a+b,0)/Math.max(1,stats.length);
      show('faceInfo30',true);return;
    }
    for(const p of data.people)assignFace30(p.id,p.tracks);
    let failed=false;anyReady=false;
    for(const g of groups){
      if(!g.switch.get()){clearGroup(g);continue;}
      const tracks=data.people.map(p=>p.tracks[g.part]).filter(Boolean);
      const failure=data.people.map(p=>p.states[g.part]).find(s=>s.status==='unavailable');
      if(failure)failed=true;
      show(g.tools,!!tracks.length);
      if(tracks.length){
        anyReady=true;
        const measured=tracks.reduce((v,t)=>v+t.count,0),frames=tracks.reduce((v,t)=>v+t.frames,0);
        const persons=ids.length>1?(tracks.length+' / '+ids.length+' 人 · '):'';
        message(g,persons+'识别 '+measured+' / '+frames+' 帧'+(failure?'，部分未完成':''),!!failure);
      }else message(g,failure?.message??data.people[0].states[g.part].message??'未识别到可用的面部动作',true);
    }
    show('faceInfo30',anyReady||failed);show('faceMarkRow30',anyReady);
    show(retry,failed);busy(false);notify();refresh();
  }
  async function sync(update){
    const current=job;
    if(current?.status!=='done')return;
    const ticket=++seq,valid=()=>seq===ticket&&job===current;
    clearTimeout(timer);timer=0;
    if(update!==undefined||!box.hasAttribute('data-read')){
      box.setAttribute('data-read','1');
      busy(true);
      show(retry,false);
      if(enabled()){
        show('faceInfo30',true);show(progress,true);progress.removeAttribute('value');
        for(const g of groups)if(g.switch.get()&&g.tools.classList.contains('hidden'))message(g,'准备识别…');
      }
    }
    try{
      // Serialize setting writes. Ignore late responses after a job switch.
      let task;
      if(update!==undefined){
        task=post.then(()=>setFace30(current.id,update));
        post=task.catch(()=>{});
      }else task=post.then(()=>faceStatus30(current.id));
      const data=await task;
      if(!valid())return;
      present(data);
      if(data.busy)timer=setTimeout(()=>sync(),460);
      else box.removeAttribute('data-read');
    }catch(e){
      if(!valid())return;
      box.removeAttribute('data-read');busy(false);show(progress,false);show(retry,true);show('faceInfo30',true);
      const targets=groups.filter(g=>g.switch.get());
      for(const g of (targets.length?targets:[groups[0]]))message(g,e.message||'面部动作未完成，请重试',true);
    }
  }
  function changed(){
    localSwitches();
    if(job?.status==='done'){void sync(read());return;}
    for(const g of groups)message(g,g.switch.get()?'生成动作后自动识别。':'');
  }
  async function save(g,csv){
    if(!job||!g.switch.get())return;
    const current=job,folder=Object.create(null),ext=csv?'csv':'vmd';
    const stem=safeStem(job.filename)+'_'+g.label;
    g.vmd.disabled=g.csv.disabled=true;
    try{
      const people=job.scene?.people;
      for(const [index,id] of ids.entries()){
        const t=faceData30(id)[g.part];
        if(!t)continue;
        const actor=last.find(a=>a.id===id);
        const number=people?.find(p=>p.id===id)?.person??(index+1);
        const file=stem+(ids.length>1?'_P'+number:'')+'.'+ext;
        const mesh=actor?.pmx?actor.mesh:null;
        folder[file]=csv?new TextEncoder().encode('\uFEFF'+csv30(t)):morphVmd30(t,{mesh,start:ids.length>1?t.first:0});
      }
      const names=Object.keys(folder);
      if(!names.length||current!==job)return;
      if(names.length===1)downloadBlob(new Blob([folder[names[0]]],{type:csv?'text/csv;charset=utf-8':'application/octet-stream'}),names[0]);
      else downloadBlob(new Blob([zipSync(folder,{level:1})],{type:'application/zip'}),stem+'_'+ext+'.zip');
    }catch(e){message(g,e.message||'导出未完成',true);}
    finally{g.vmd.disabled=g.csv.disabled=false;}
  }
  for(const g of groups){
    g.button.addEventListener('click',()=>{remember();changed();});
    g.vmd.addEventListener('click',()=>save(g,false));
    g.csv.addEventListener('click',()=>save(g,true));
  }
  retry.addEventListener('click',()=>sync(read()));
  overlay.addEventListener('change',()=>{
    try{localStorage.setItem('flowhmr-face-marks',overlay.checked?'on':'off');}catch{}
    window.dispatchEvent(new Event('flowhmr:face-overlay30'));
  });
  function apply(p){
    for(const g of groups){
      g.switch.set(p?.[g.param]===true);
      $(g.id+'Part30').classList.toggle('active29',g.switch.get());
    }
  }
  return {read,apply,reset:changed,attach(next){
    if(next&&next.id===job?.id&&next.status===job?.status)return;
    detach();job=next;box.removeAttribute('data-read');
    if(!job)return;
    apply(job.params);
    if(job.status==='done'){
      if(enabled())void sync();
    }else if(!['failed','cancelled'].includes(job.status)){
      for(const g of groups){
        g.button.disabled=true;
        if(g.switch.get())message(g,'生成动作后自动识别。');
      }
    }
  }};
}
