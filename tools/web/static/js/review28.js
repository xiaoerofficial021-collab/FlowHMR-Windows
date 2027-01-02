import { message as msg, setText, t } from "./i18n.js";
import { $, show } from './utils.js';
import * as api from './api.js';

const colors={red:'#ef5350',orange:'#fb923c',yellow:'#f2cd48',blue:'#459cf4'};
const labels={red:'capture.jump',orange:'capture.joints',yellow:'capture.weak',blue:'capture.adjust'};
export function initReview28({actors,character,state,jump,frameLabel,redraw,enable,sourceBody}) {
  const track=$('reviewTrack28'), toggle=$('toggleBefore28'), picker=$('markerList28'), mode=$('skeletonMode28');
  const filter=$('reviewFilter28'), label=$('here28'), info=$('compareState28'), toolbar=$('reviewTools28');
  const back=$('markerPrev28'), next=$('markerNext28');
  let controller=null, compare=null, total=0, markers=[], shown=[], active=false, canCompare=false;
  let wanted=localStorage.getItem('flowhmr-skeleton-mode28')==='target'?'target':'source';
  let focus=null;
  const before=new Map();
  const personLabel = item => item.person === '' ? '' : t('capture.person',{n:item.person})+' · ';
  function description(item) {
    const segment=item.start===item.end?String(frameLabel(item.frame)):frameLabel(item.start)+'–'+frameLabel(item.end);
    return t('capture.frame',{range:segment})+' · '+personLabel(item)+item.side+' · '+item.label;
  }
  function syncMode(){
    const mapped=actors().some(actor=>actor.character)&&!sourceBody();
    mode.disabled=!mapped;
    mode.value=mapped?wanted:'source';
    mode.title=mapped?t("capture.overlay"):t("capture.need_rig");
    $('skeletonOverlayLabel').title=mode.title;
    mode.classList.toggle('target28',mode.value==='target');
  }
  function update(){
    const busy=!!compare;
    toggle.disabled=!canCompare||busy;
    setText(toggle, busy?msg("capture.loading"):active?msg("capture.after"):msg("capture.before"));
    toggle.setAttribute('aria-pressed',String(active));
    show(info,active||busy);
    setText(info, busy?msg("capture.loading_before"):msg("capture.compare"));
    const current=focus&&focus.frame===state.frame?focus:
      shown.find(x=>x.frame===state.frame)??shown.find(x=>state.frame>=x.start&&state.frame<=x.end);
    label.textContent=current?personLabel(current)+current.side+' · '+current.label:'';
    label.style.borderColor=current?colors[current.kind]:'transparent';
    label.title=current?description(current):'';
    picker.selectedIndex=current?shown.indexOf(current)+1:0;
  }
  function paint(){
    const w=track.clientWidth,h=track.clientHeight;
    if (!w||!h)return;
    const ratio=Math.min(devicePixelRatio||1,2);
    track.width=Math.round(w*ratio);track.height=Math.round(h*ratio);
    const ctx=track.getContext('2d');ctx.scale(ratio,ratio);
    if (total<1)return;
    const x=t=>t*(w-1)/Math.max(1,total-1);
    for (const item of shown){
      const y={red:0,orange:2,yellow:4,blue:6}[item.kind];
      ctx.fillStyle=colors[item.kind];
      ctx.globalAlpha=.44;
      ctx.fillRect(x(item.start),y,Math.max(1,x(item.end)-x(item.start)),3);
    }
    ctx.globalAlpha=1;
    for (const kind of ['blue','yellow','orange','red']){
      ctx.fillStyle=colors[kind];
      const y={red:0,orange:1,yellow:2,blue:3}[kind];
      for (const item of shown)if (item.kind===kind)ctx.fillRect(Math.round(x(item.frame))-1,y,3,h-y-1);
    }
  }
  function populate(){
    shown=markers.filter(m=>filter.value==='all'||filter.value===m.kind);
    const options=[new Option(shown.length?t('capture.count',{n:shown.length}):t("capture.empty"),'')];
    for (const [i,m] of shown.entries()){
      const opt=new Option(description(m),String(i));opt.style.color=colors[m.kind];opt.style.backgroundColor='#272b30';
      options.push(opt);
    }
    picker.replaceChildren(...options);
    picker.disabled=back.disabled=next.disabled=!shown.length;
    show(track,!!shown.length);paint();update();
  }
  function seek(item){
    if(!item)return;
    focus=item;jump(item.frame);update();
  }
  function find(event){
    if(!shown.length||!total)return null;
    const r=track.getBoundingClientRect();
    const frame=(event.clientX-r.left)/r.width*(total-1);
    let best=null,error=Infinity;
    for(const item of shown){
      const d=Math.abs(frame-item.frame);
      if(d<error){best=item;error=d;}
    }
    return error*r.width/Math.max(1,total-1)<=9?best:null;
  }
  track.onpointermove=e=>{
    const m=find(e);track.title=m?description(m):t("capture.seek");
    track.style.cursor=m?'pointer':'ew-resize';
  };
  track.onpointerdown=e=>{
    if(e.button!==0||total<1)return;
    e.preventDefault();e.stopPropagation();
    const item=find(e);
    if(item)seek(item);
    else {
      const r=track.getBoundingClientRect();
      jump(Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*(total-1)));
    }
  };
  filter.onchange=populate;
  window.addEventListener('flowhmr:languagechange', () => { syncMode(); populate(); });
  picker.onchange=()=>{if(picker.value!=='')seek(shown[Number(picker.value)]);};
  back.onclick=()=>seek([...shown].reverse().find(x=>x.frame<state.frame)??shown.at(-1));
  next.onclick=()=>seek(shown.find(x=>x.frame>state.frame)??shown[0]);
  mode.onchange=()=>{wanted=mode.value;localStorage.setItem('flowhmr-skeleton-mode28',wanted);enable();redraw();};
  new ResizeObserver(paint).observe(track);

  function clearBefore(){
    active=false;compare?.abort();compare=null;
    for(const [actor,saved] of before){
      if(saved.entry)character.disposeCompare(saved.entry);
      if(actor.character?.mesh)actor.character.mesh.visible=saved.visible;
    }
    before.clear();update();
  }
  function invalidate(){
    if(active||compare||before.size)clearBefore();
  }
  function reset(){
    controller?.abort();controller=null;
    total=0;markers=[];shown=[];canCompare=false;focus=null;
    clearBefore();show(track,false);show(toolbar,false);show(toggle,false);
    label.textContent='';show(label,false);
  }
  async function load(){
    reset();
    if (!state.meta||!actors().length)return;
    total=state.meta.num_frames;
    const list=actors().slice();
    const task=controller=new AbortController();
    try{
      const reports=await Promise.all(list.map(a=>api.review28(a.id,task.signal)));
      if(task!==controller)return;
      canCompare=reports.every((r,i)=>!!r.comparison&&r.frames===list[i].meta.num_frames);
      markers=reports.flatMap((r,i)=>{
        const offset=(list[i].meta.track_start||0)-(state.meta.track_start||0);
        const person=list.length>1?(list[i].number??(i+1)):'';
        return (r.markers||[]).map(m=>({...m,person,frame:m.frame+offset,start:m.start+offset,end:m.end+offset}));
      }).filter(m=>m.kind in colors&&m.frame>=0&&m.frame<total).sort((a,b)=>a.frame-b.frame);
      for(const [k,name] of Object.entries(labels)){
        const opt=filter.querySelector('[value="'+k+'"]');
        setText(opt, () => t(name)+' '+markers.filter(m=>m.kind===k).length);
      }
      filter.value='all';show(toolbar,!!markers.length||canCompare);
      show(toggle,canCompare);show(label,!!markers.length);populate();
    }catch(error){if(!task.signal.aborted)console.warn('Motion review',error);}
  }
  async function toggleComparison(){
    if(compare||!canCompare||$('retargetDialog').open)return;
    if(active){active=false;redraw();update();return;}
    if(before.size && [...before.entries()].some(([a,s])=>a.character!==s.owner || s.sourceBody!==sourceBody()))clearBefore();
    if(before.size){active=true;redraw();update();return;}
    const task=compare=new AbortController();
    const signal=task.signal;
    update();
    try{
      for(const a of actors().slice()){
        const owner=a.character, src=sourceBody();
        const motion=await api.getCharacterMotion(a.id,signal,true);
        if(motion.frames!==a.meta.num_frames)throw new Error('对照帧数不一致');
        const saved={motion,owner,sourceBody:src,visible:a.character?.mesh.visible??true};
        if (owner&&!src) {
          saved.entry=await character.createCompare(a,motion,signal);
        } else {
          saved.verts=new Uint16Array(await api.beforeVertices28(a.id,signal,state.bodyVariant||'source'));
          if (saved.verts.length!==a.verts.length)throw new Error('对照蒙皮不完整');
        }
        if(signal.aborted||a.character!==owner||src!==sourceBody()){
          if(saved.entry)character.disposeCompare(saved.entry);
          throw new Error('预览角色已切换');
        }
        if(saved.entry){saved.entry.mesh.visible=false;a.group.add(saved.entry.mesh);}
        before.set(a,saved);
      }
      active=true;
    } catch(error){
      if (!signal.aborted){
        clearBefore();show(info,true);setText(info, error.message);
        setTimeout(()=>{if(!active&&!compare)show(info,false);},4800);
      }
    } finally {
      if (compare===task){compare=null;redraw();update();}
    }
  }
  toggle.onclick=toggleComparison;
  new MutationObserver(()=>{if($('retargetDialog').open && (active||compare)){invalidate();redraw();}}).observe(
    $('retargetDialog'),{attributes:true,attributeFilter:['open']});
  return {load,reset,update,syncMode,invalidate,populate,
    get target(){return mode.value==='target';},
    get active(){return active;},
    current(actor){return active?before.get(actor):null;},
    visibility(actor,visible,source){
      const data=before.get(actor);
      if (data?.entry)data.entry.mesh.visible=active&&visible&&!source;
      return !active||!data?.entry;
    }};
}
