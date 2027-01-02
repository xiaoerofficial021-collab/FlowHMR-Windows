import { message as m, setAttr, setText } from "./i18n.js";
import { $, el, show } from './utils.js';

const options = [
  ['image_fit31',m("capture.align"),m("capture.align_help")],
  ['contact32',m("capture.contact"),m("capture.contact_help")],
  ['gesture_guard',m("capture.gesture"),m("capture.gesture_help")],
  ['finger_art',m("capture.joints"),m("capture.joint_help")],
  ['wrist_balance',m("capture.wrist"),m("capture.wrist_help")],
  ['head_balance',m("capture.head_motion"),m("capture.head_motion_help")],
];

export function initCapture28(bind, save) {
  const mode=$('optStyle28'), video=$('previewVideo'), surface=$('areaSurface28'), box=$('areaBox28');
  const pick=$('pickArea28'), clear=$('clearArea28'), caption=$('areaText28');
  const automatic=bind('autoCamera28'), output=$('cameraName28'), list=$('motionOptions28');
  const controls=new Map();
  let area=null, start=null, editing=false;
  const clamp=v=>Math.min(1,Math.max(0,v));
  for (const [key,title,tip] of options) {
    const row=el('div','setting-row'), label=el('div','setting-label',title), b=el('button','toggle');
    setAttr(row,'title',tip);
    b.id='motion28_'+key;b.type='button';b.role='switch';setAttr(b,'aria-label',title);
    b.setAttribute('aria-checked',String(key !== 'contact32'));setAttr(b,'title',tip);b.append(el('span','toggle-knob'));
    row.append(label,b);list.append(row);controls.set(key,bind(b.id));
    b.addEventListener('click',()=>{sync();save();});
  }
  function syncHands31(){
    const info=$('alignmentHint31');
    if(!info)return;
    const hand=$('optHamer');
    const enabled=hand && !hand.disabled && hand.getAttribute('aria-checked')==='true';
    setText(info, !controls.get('image_fit31').get()?
      m("capture.align_off"):
      !enabled || !controls.get('finger_art').get()?
      m("capture.need_hands"):
      $('optHamerStride').value!=='1'?
      m("capture.stride"):
      m("capture.aligned"));
  }
  $('optHamerStride').addEventListener('change',syncHands31);
  function paint(rect=area) {
    const stage=$('previewBox').getBoundingClientRect(), r=video.getBoundingClientRect();
    const k=Math.min(r.width/video.videoWidth,r.height/video.videoHeight);
    const w=video.videoWidth*k,h=video.videoHeight*k;
    show(surface,!!w && !!h && (editing || (!!rect && mode.value!=='live')));
    if (!w || !h) return;
    Object.assign(surface.style,{width:w+'px',height:h+'px',left:(r.left-stage.left+(r.width-w)/2)+'px',
      top:(r.top-stage.top+(r.height-h)/2)+'px'});
    surface.classList.toggle('selecting',editing);
    show(box,!!rect);
    if (rect) Object.assign(box.style,{left:100*rect[0]+'%',top:100*rect[1]+'%',
      width:100*(rect[2]-rect[0])+'%',height:100*(rect[3]-rect[1])+'%'});
  }
  function sync() {
    const stylized=mode.value!=='live';
    show('styleOptions28',stylized);
    show('cameraNameRow28',automatic.get());
    $('detailState28').textContent=[...controls.values()].filter(x=>x.get()).length+' / '+controls.size;
    syncHands31();
    setText(pick, editing?m("capture.cancel_pick"):area?m("capture.repick"):m("capture.pick"));
    pick.disabled=!video.videoWidth;clear.disabled=!area&&!editing;
    pick.setAttribute('aria-pressed',String(editing));
    setText(caption, editing?m("capture.drag"):
      area?m("capture.region"):
      mode.value==='anime'?m("capture.anime_auto"):m("capture.game_auto"));
    paint();
  }
  function stop(){editing=false;start=null;sync();}
  function point(e){
    const b=surface.getBoundingClientRect();
    return [clamp((e.clientX-b.left)/b.width),clamp((e.clientY-b.top)/b.height)];
  }
  function rect(e){
    const [x,y]=point(e),[a,b]=start;
    return [Math.min(x,a),Math.min(y,b),Math.max(x,a),Math.max(y,b)].map(v=>Math.round(v*1e6)/1e6);
  }
  pick.onclick=()=>{editing=!editing;start=null;if (editing) video.pause();sync();};
  clear.onclick=()=>{area=null;stop();save();};
  surface.onpointerdown=e=>{
    if (!editing||e.button!==0)return;
    e.preventDefault();e.stopPropagation();surface.setPointerCapture(e.pointerId);start=point(e);paint(null);
  };
  surface.onpointermove=e=>{if(start)paint(rect(e));};
  surface.onpointerup=e=>{
    if (!start)return;
    const r=rect(e);start=null;
    if (r[2]-r[0]<.075||r[3]-r[1]<.12) {paint();setText(caption, m("capture.small"));return;}
    area=r;stop();save();
  };
  surface.onpointercancel=stop;
  document.addEventListener('keydown',e=>{if (editing&&e.key==='Escape'){e.preventDefault();stop();}});
  new ResizeObserver(()=>paint()).observe(video);
  video.addEventListener('loadedmetadata',sync);video.addEventListener('emptied',stop);
  mode.onchange=()=>{if(mode.value==='live')area=null;stop();save();};
  $('autoCamera28').addEventListener('click',()=>{sync();save();});
  output.addEventListener('input',()=>{output.dataset.source='user';});
  output.addEventListener('change',save);
  window.addEventListener('flowhmr:namedcamera28',e=>{
    if(e.detail.id===output.dataset.job){output.value=e.detail.name;output.dataset.source='saved';}
  });
  return {
    syncHands31,
    apply(p){
      mode.value=['anime','game'].includes(p.capture_style)?p.capture_style:'live';
      area=null;
      if (p.capture_area && mode.value!=='live') {
        try {
          const a=typeof p.capture_area==='string'?JSON.parse(p.capture_area):p.capture_area;
          if (Array.isArray(a)&&a.length===4&&a.every(Number.isFinite))area=a;
        } catch {area=null;}
      }
      automatic.set(!!p.auto_camera_export);
      output.value=p.camera_name28||'camera';
      for(const [key,toggle] of controls)toggle.set(p[key] ?? (key !== 'contact32'));
      stop();
    },
    read(){
      return {capture_style:mode.value,capture_area:area&&mode.value!=='live'?JSON.stringify(area):'',
        auto_camera_export:automatic.get(),camera_name28:automatic.get()?(output.value.trim()||'camera'):'camera',
        ...Object.fromEntries(Array.from(controls,([key,v])=>[key,v.get()]))};
    },
    resetArea(){area=null;output.value='camera';delete output.dataset.job;delete output.dataset.source;stop();}
  };
}
