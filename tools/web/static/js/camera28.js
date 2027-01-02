import { $, el, show, downloadFile } from './utils.js';
import * as api from './api.js';

const settings=new Map();
const details=$('cameraDialog28'), manage=$('cameraManage28'), description=$('cameraSummary28');
const message=$('cameraMessage28'), nameField=$('cameraBase28'), viewFields=$('cameraViews28');
let selected='', activeKey='', publication='', loading=0, saving=false;
const inputs=new Map();

export function namesFor(id,base) {
  const stored=settings.get(id);
  const name=(base??stored?.name??'camera').trim()||'camera';
  const views=Object.fromEntries(Object.entries(stored?.views??{}).filter(([v,k])=>
    k && k!==stored?.name+'_'+v && k!==stored?.name));
  return {name,views};
}
function showSummary(id,info){
  if (selected!==id)return;
  const count=Object.keys(info.views||{}).length;
  description.textContent=info.shots?info.shots+' 段 · '+count+' 个候选机位'+
    (info.ready?' · 已独立保存':''):info.error||'';
  description.title=info.error||'相同机位根据背景、位置和视角推测。编号不代表真实设备身份。';
  manage.textContent=info.ready?'相机文件 · 重命名':'单独保存相机';
  manage.disabled=false;
}
export function syncFiles28(session,ready) {
  const id=session?.id||'', key=id+'|'+(session?.status?.revision??'')+'|'+!!ready;
  const next=session?.files28?.sha256||session?.files28?.status||'';
  if (key===activeKey && (publication===next||saving))return;
  const refresh=key===activeKey;
  publication=next;
  activeKey=key;selected=id;
  const version=++loading;
  manage.dataset.job=id;
  show('cameraFileRow28',!!ready);
  if (details.open&&!refresh)details.close();
  description.textContent='';manage.disabled=true;
  if (!ready||!id)return;
  manage.textContent='读取机位…';
  api.tracks28(id,session.controller.signal).then(info=>{
    if(version!==loading)return;
    settings.set(id,info);showSummary(id,info);
    const editor=$('cameraName28');
    if (info.ready&&editor.dataset.job===id&&!editor.dataset.source)editor.value=info.name;
    if (refresh && details.open) {
      show('renameFiles28', !!info.ready && !!info.sha256);
      message.textContent=info.ready?'相机文件已保存。可继续编辑名称。':info.error||'';
    }
    if (info.ready&&$('exportName28')?.dataset.job===id&&!$('exportName28').dataset.edited)$('exportName28').value=info.name;
  }).catch(error=>{
    if(version===loading)showSummary(id,{error:error.message});
  });
}
function showDialog(){
  const info=settings.get(selected)||{};
  nameField.value=info.name||'camera';viewFields.replaceChildren();inputs.clear();
  if ((info.shots||0)>1)for (const [id,value] of Object.entries(info.views||{})) {
    const label=el('label','name28'), input=el('input','input');
    label.append(el('span',null,'机位 '+id),input);
    input.placeholder='默认跟随总轨名称';input.maxLength=44;input.autocomplete='off';
    input.value=(value===info.name+'_'+id?'':value)||'';
    input.setAttribute('aria-label','机位 '+id+' 文件名');
    viewFields.append(label);inputs.set(id,input);
  }
  $('cameraAbout28').textContent=info.shots?info.shots+' 个镜头段，'+Object.keys(info.views).length+' 个候选机位。分段保留原来的时间偏移。':'与原始人物动作对齐。';
  $('download28').disabled=!info.ready;
  message.textContent=info.ready?'已保存到当前任务的 camera / standalone / '+info.folder:
      info.error||'保存后可单独下载相机压缩包。';
  if (info.warnings?.length)message.textContent+=' · '+info.warnings.join(' ');
  $('saveNames28').disabled=false;
  show('renameFiles28', !!info.ready && !!info.sha256);
  $('saveNames28').textContent=info.ready?'另存为':'保存';
  if (!details.open)details.showModal();
  nameField.focus();nameField.select();
}
manage.onclick=showDialog;
$('closeCamera28').onclick=()=>details.close();
details.oncancel=e=>{if(saving)e.preventDefault();};
details.oninput=()=>{$('download28').disabled=true;message.textContent=settings.get(selected)?.ready?
    '重命名会备份原文件。另存为可同时保留两套文件。':'将按填写的名称单独保存相机。';};
$('download28').onclick=()=>{
  const info=settings.get(selected);
  if (info?.ready)downloadFile('/api/jobs/'+encodeURIComponent(selected)+'/camera/tracks28?download=1',info.name+'.zip');
};
$('cameraForm28').onsubmit=async e=>{
  e.preventDefault();if (saving||!selected)return;
  const id=selected, version=++loading;
  const name=nameField.value.trim()||'camera';
  const views=Object.fromEntries([...inputs].filter(([,v])=>v.value.trim()).map(([k,v])=>[k,v.value.trim()]));
  const rename=e.submitter?.id==='renameFiles28';
  const fields=[nameField,...inputs.values(),$('saveNames28'),$('renameFiles28'),$('closeCamera28')];
  saving=true;fields.forEach(x=>x.disabled=true);
  $('download28').disabled=true;message.textContent='正在生成独立相机文件…';
  try {
    const info=await api.saveTracks28(id,{name,views,rename});
    if (selected!==id||version!==loading)return;
    settings.set(id,info);showSummary(id,info);
    message.textContent='已保存到当前任务的 camera / standalone / '+info.folder+' · '+info.formats.map(x=>x.toUpperCase()).join('、');
    if (info.warnings?.length)message.textContent+=' · '+info.warnings.join(' ');
    $('download28').disabled=false;
    nameField.value=info.name;
    show('renameFiles28',!!info.sha256);
    $('saveNames28').textContent='另存为';
    window.dispatchEvent(new CustomEvent('flowhmr:namedcamera28',{detail:{id,name}}));
  } catch(error){message.textContent=error.message;}
  finally {saving=false;fields.forEach(x=>x.disabled=false);}
};
