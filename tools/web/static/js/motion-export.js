import {faceData30,hasFace30,appendFace30,bindings30} from './face-track30.js';
import { eyeSlot29,activeEye29 } from './eye-track29.js';
// Modified by FlowHMR Detail 2.2 for windows-v0.5.1. See LICENSE.
import { $, downloadBlob, downloadFile, el, personColor, safeStem, show } from "./utils.js";
import { appError, message as m, setText } from "./i18n.js";
import * as api from "./api.js";
import { Vector3 } from 'three';
import { animatedCameraTransform, pelvisCameraTransform } from './paired-camera.js';
import { collectRole31 } from './role-camera31.js';
import { scenePlacement, placementAnchors } from './frame-sample.js';
import { cameraAvailable, cameraStatusMessage, cameraStatusForJob } from './camera-messages.js';
import { unzipSync, zipSync } from '../vendor/three/fbx/libs/fflate.module.js';
import { bakeTargetMotion, reduceTargetMotion, TARGET_KEYFRAME_DEFAULTS } from './target-keyframes.js';

const FORMAT_STORAGE = "flowhmr-export-format";
const SKIN_STORAGE = "flowhmr-fbx-with-skin";
const KEYFRAME_STORAGE = "flowhmr-export-optimize-keyframes";
const POSE_STORAGE = "flowhmr-fbx-first-pose";
const CAMERA_FORMATS = ['flowhmr', 'vmd', 'npz'];

// An empty parameter object reuses a saved reduction (including custom tolerances).
// For old jobs it starts the same background work as the timeline command.
async function sourceKeyframes(id, signal) {
  signal.throwIfAborted();
  let summary = await api.reduceKeyframes(id, {}, signal);
  const deadline = Date.now() + 120000;
  while (summary.status === "running" && Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 400));
    signal.throwIfAborted();
    summary = await api.getReducedKeyframes(id, signal);
  }
  signal.throwIfAborted();
  if (!summary.available) throw appError("keyframes.failed");
  return summary;
}

// Keep the preview cache intact, including when exporting dense motion.
async function exportActor(actor, optimize, signal) {
  if (!optimize) return { ...actor, keyframeCache: null };
  if (actor.keyframeCache || actor.motion.frames < 3) return actor;
  const isCurrent = () => !signal.aborted;
  signal.throwIfAborted();
  // Check the exporter's sample budget before allocating the reduction buffers.
  const rig = actor.asset.getRig(actor.mesh);
  const joints = (rig.manualBones ?? rig.bones).length;
  if (actor.motion.frames * joints * 7 > 16_000_000) throw appError("retarget.export_limit");
  const data = await bakeTargetMotion(actor, { isCurrent });
  try {
    const { framesByNode } = await reduceTargetMotion(data, TARGET_KEYFRAME_DEFAULTS, { isCurrent });
    signal.throwIfAborted();
    return { ...actor, keyframeCache: { nodes: data.nodes, framesByNode } };
  } finally {
    data.dispose();
  }
}

export function initMotionExport(getBodyVariant, viewer, namesFor) {
  const dialog = $("fbxExportDialog"), button = $("dlFbx"), menu = $("menuFbx");
  const format = $("motionExportFormat"), confirm = $("fbxConfirm");
  const skin = $("fbxWithSkin"), pose = $("fbxFirstPose"), peopleField = $("fbxPeople");
  const error = $("motionExportError"), openCharacters = $("fbxChooseCharacter");
  const mixamoRig = $("mixamoRig"), mixamoCharacter = $("mixamoRigCharacter");
  const vmdTarget = $("vmdTarget"), characterOption = $("vmdTargetCharacter");
  const chooseCharacter = $("vmdChooseCharacter");
  const includeCamera = $('includeCamera');
  $('exportName28').oninput=()=>{$('exportName28').dataset.edited='1';};
  const optimizeKeyframes = $('optimizeKeyframes');
  const formats = [...format.options];
  const currentFbxOption = formats.find(({ value }) => value === "retarget_fbx");
  let preferred = localStorage.getItem(FORMAT_STORAGE);
  if (preferred === "mixamo_iclone") preferred = "mixamo";
  let result = null, pending = null, entries = [], multiPeople = [], single = false;
  let pairedExport = false, formatChanged = false;

  skin.checked = localStorage.getItem(SKIN_STORAGE) === "on";
  optimizeKeyframes.checked = localStorage.getItem(KEYFRAME_STORAGE) !== "off";
  const savedPose = localStorage.getItem(POSE_STORAGE);
  pose.value = ["t", "a"].includes(savedPose) ? savedPose : "none";

  const selected = () => entries.filter(({ input }) => input.checked).map(({ input }) => input.value);
  const targets = () => viewer.getPmxActors(selected());
  const retargeted = () => viewer.getRetargetActors(selected());
  const fbxActor = (profile) => viewer.getFbxActor(selected(), profile);
  function selectMode(next, person) {
    if (next === single) return;
    if (next) multiPeople = selected();
    const keep = next ? [person ?? multiPeople[0] ?? entries[0]?.input.value] : multiPeople;
    for (const { input } of entries) {
      input.checked = false;
      input.type = next ? "radio" : "checkbox";
      if (next) input.name = "fbx-export-person"; else input.removeAttribute("name");
      input.checked = keep.includes(input.value);
    }
    single = next;
  }
  function selectAppliedRetargetFbx() {
    if (currentFbxOption.disabled) return false;
    const people = selected();
    const choices = people.length > 1 ? people.map(person => [person]) : [people];
    const eligible = choices.filter((choice) => {
      const actor = viewer.getFbxActor(choice, "retarget_fbx");
      return !!actor?.poseOffsets?.retarget && !actor.retargetTrial;
    });
    const focused = String(viewer.focusedPerson);
    const choice = eligible.find(([person]) => person === focused) ?? (eligible.length === 1 ? eligible[0] : null);
    if (!choice) return false;
    selectMode(true, choice[0]);
    format.value = "retarget_fbx";
    return true;
  }
  function showError(value = "") {
    setText(error, value);
    show(error, !!value);
  }
  function sync() {
    const glb = formats.find(({value})=>value==="retarget_glb");
    glb.disabled = !result || !retargeted().length;
    for (const option of formats) {
      option.hidden = (pairedExport && !CAMERA_FORMATS.includes(option.value)) || (option === glb && glb.disabled);
    }
    if (glb.disabled && format.value==="retarget_glb") format.value="flowhmr";
    const profile = format.value;
    const mixamo = profile === "mixamo", metahuman = profile === "metahuman";
    const currentFbx = profile === "retarget_fbx";
    const singlePerson = currentFbx || metahuman || profile === "maya_adv";
    selectMode(singlePerson);
    const actor = mixamo || metahuman || currentFbx ? fbxActor(profile) : null;
    const useActor = actor && (!mixamo || mixamoRig.value !== "generic");
    show("mixamoRigOptions", mixamo && !!actor);
    if (mixamo && actor) setText(mixamoCharacter, m("export.fbx_target", { name: actor.asset.name }));
    show(openCharacters, (metahuman || currentFbx) && !actor);
    show("standardFbxOptions", profile === "flowhmr" || mixamo || (currentFbx && !!actor));
    show("fbxReferenceOptions", profile === "flowhmr" || (mixamo && !useActor));
    setText($("fbxSkinHint"), m(useActor ? "export.fbx_target_skin" : "export.skin_hint"));
    show("vmdOptions", profile === "vmd");
    const roles = targets();
    const cameraSupported = CAMERA_FORMATS.includes(profile);
    show("exportKeyframeOptions", profile !== "npz");
    optimizeKeyframes.disabled = !!pending || profile === "npz";
    show('pairedCameraOptions', cameraSupported);
    includeCamera.disabled = !!pending || !result;
    if (!cameraSupported) includeCamera.checked = false;
    show('exportNameRow28',cameraSupported && includeCamera.checked);
    $('exportName28').disabled=!!pending;
    if (!pending) setText($('pairedCameraHint'), m(result?.cameraAvailable ? 'export.camera_ready' : 'export.camera_missing'));
    characterOption.disabled = characterOption.hidden = !roles.length;
    if (roles.length) setText(characterOption, roles.length === 1
      ? m("export.vmd_character", { name: roles[0].asset.name }) : m("export.vmd_characters"));
    else vmdTarget.value = "generic";
    let hint = profile;
    if (profile === "vmd") hint = vmdTarget.value === "target" ? "vmd_target" : "vmd_generic";
    if (mixamo) hint = useActor ? "mixamo_target" : "mixamo";
    if (metahuman && !actor) hint = "metahuman_required";
    if (currentFbx && !actor) hint = "retarget_fbx_required";
    setText($("motionExportHint"), profile === "retarget_glb" ? m("retarget.glb_hint") :
      hint ? m(`export.${hint}_hint`, { name: actor?.asset.name }) : "");
    if (viewer.getVmdActors(selected()).some(a=>a.handEdits?.length)) {
      const edited = profile==="vmd" && vmdTarget.value==="target";
      setText($("motionExportHint"), edited
        ? "已包含手指修补。修过的角色按逐帧 VMD 导出，请用同一 PMX 导入。"
        : "此格式不含手指修补。要保留修补，请选 MMD VMD 和当前 PMX 角色。");
      if (edited && roles.every(a=>a.handEdits?.length)) show("exportKeyframeOptions", false);
    }
    const faceBusy=$('faces30').getAttribute('aria-busy')==='true';
    const faceHint=$('faceExportHint30');
    const faceActors=result?viewer.getVmdActors(selected()).filter(a=>hasFace30(a.id)):[];
    show(faceHint,faceBusy||!!faceActors.length);
    if(faceBusy)faceHint.textContent='正在识别面部动作，完成后可导出带眼部或表情的 VMD。';
    else if(faceActors.length){
      const target=profile==='vmd'&&vmdTarget.value==='target';
      const parts=['eyelids','expression'].filter(k=>faceActors.some(a=>faceData30(a.id)[k]));
      const selectedParts=parts.map(k=>k==='eyelids'?'眼部动作':'表情').join('、');
      const missing=target&&faceActors.some(a=>parts.some(k=>faceData30(a.id)[k]&&
          (!a.asset?.mesh||!bindings30(a.asset.mesh)[k])));
      faceHint.textContent=profile!=='vmd'?'此格式未写入面部变形。可选 MMD VMD，或在动作生成面板单独导出。':
        missing?'部分模型缺少对应变形，当前角色仅写入可用通道。也可选通用 VMD 或单独导出。':
        '包含'+selectedParts+'。'+(target?'按当前 PMX 的变形名称写入。':'使用常见 MMD 变形名称。');
    }
    const eyeActors=result?viewer.getVmdActors(selected()).filter(a=>eyeSlot29(a.id).track):[];
    const eyeHint=$('eyeExportHint29');
    const eyeBusy=$('eyeTracking29').getAttribute('aria-busy')==='true';
    show(eyeHint,eyeActors.length>0||eyeBusy);
    if(eyeBusy)eyeHint.textContent='眼球追踪正在进行。完成后可导出带视线的动作。';
    else if(eyeActors.length) {
      const targetEyes=profile==='vmd'&&vmdTarget.value==='target';
      const missing=targetEyes&&eyeActors.some(a=>!a.eyeIndices29?.length);
      eyeHint.textContent=profile==='vmd'?(missing?'部分角色缺少可用的眼骨。可选通用 VMD 或单独保存眼球 VMD。':
        '包含眼球轨道。'+(targetEyes?'请使用同一 PMX 角色。':'通用 VMD 使用「両目」骨骼。')):
        (useActor||profile==='retarget_glb'||metahuman)?
          '重定向到带兼容眼骨的角色可保留视线。也可单独导出眼球 VMD 或 CSV。':
          '此格式没有独立眼骨。请选择 MMD VMD，或在「眼球追踪」下单独导出视线。';
    }
    setText($("exportPeopleLabel"), m(singlePerson ? "export.select_person" : "export.select_people"));
    const busy = !!pending;
    format.disabled = peopleField.disabled = vmdTarget.disabled = chooseCharacter.disabled =
      mixamoRig.disabled = openCharacters.disabled = skin.disabled = pose.disabled = busy;
    const waitForEyes=eyeBusy && (profile==="vmd" || profile==="retarget_glb" || metahuman || !!useActor);
    confirm.disabled = !result || !profile || busy || waitForEyes || (faceBusy&&profile==="vmd") || (pairedExport && !includeCamera.checked) || (entries.length > 0 && !selected().length)
      || ((metahuman || currentFbx) && !actor);
    setText(confirm, m(busy ? "export.preparing" : "common.export"));
  }
  for(const name of ["flowhmr:eyes29","flowhmr:eyes29-busy","flowhmr:face30","flowhmr:face30-busy"]){
    window.addEventListener(name,()=>{if(dialog.open)sync();});
  }
  function setPeople(scene) {
    single = false;
    entries = (scene?.people ?? []).map(({ person, id }) => {
      const label = el("label", "fbx-export-person");
      const input = el("input");
      const dot = el("span", "person-dot");
      dot.style.background = personColor(person - 1);
      input.type = "checkbox";
      input.value = person;
      input.checked = true;
      label.append(input, dot, el("span", "", m("person.number", { number: person })));
      return { label, input, id };
    });
    multiPeople = selected();
    $("fbxPeopleList").replaceChildren(...entries.map(({ label }) => label));
    show(peopleField, !!entries.length);
  }
  function setButtons(enabled) {
    button.disabled = menu.disabled = !enabled;
    show(button, enabled);
  }
  function saveExport(blob, filename) {
    dialog.close("export");
    downloadBlob(blob, filename);
  }

  function open(withCamera = false) {
    if (!result || dialog.open) return;
    if (pairedExport) includeCamera.checked = false;
    pairedExport = withCamera;
    formatChanged = false;
    dialog.returnValue = "";
    showError();
    vmdTarget.value = targets().length ? "target" : "generic";
    mixamoRig.value = "target";
    $('exportName28').dataset.job=result.id;
    delete $('exportName28').dataset.edited;
    $('exportName28').value=namesFor(result.id).name;
    if ($('exportName28').value==='camera')$('exportName28').value=result.cameraName28;
    if (withCamera || result.autoCamera) {
      const paired = formats.filter((option) => !option.disabled && CAMERA_FORMATS.includes(option.value));
      format.value = (paired.find((option) => option.value === preferred) ?? paired[0])?.value ?? "";
      includeCamera.checked = true;
    } else if (!selectAppliedRetargetFbx()) {
      const actor = currentFbxOption.disabled ? null : fbxActor("retarget_fbx");
      const currentReady = actor && !actor.retargetTrial;
      if (currentReady && (!preferred || preferred === "retarget_glb")) format.value = "retarget_fbx";
      else if (preferred === "retarget_glb" && retargeted().length) format.value = preferred;
      else {
        const available = formats.filter(option => !option.disabled && (option !== currentFbxOption || currentReady));
        format.value = (available.find(option => option.value === preferred) ?? available[0])?.value ?? "";
      }
    }
    sync();
    dialog.showModal();
  }
  button.onclick = () => open();
  $('sourceCameraExportPair').onclick = () => open(true);
  menu.onclick = () => button.click();
  peopleField.addEventListener("change", sync);
  includeCamera.addEventListener('change', sync);
  optimizeKeyframes.addEventListener('change', () => {
    localStorage.setItem(KEYFRAME_STORAGE, optimizeKeyframes.checked ? "on" : "off");
    showError();
  });
  vmdTarget.addEventListener("change", sync);
  mixamoRig.addEventListener("change", () => { showError(); sync(); });
  openCharacters.onclick = () => {
    dialog.close("character");
    viewer.openCharacter(selected()[0]);
  };
  chooseCharacter.onclick = () => {
    dialog.close("character");
    viewer.openCharacter();
  };
  window.addEventListener("flowhmr:characterchange", () => {
    if (!dialog.open || pending) return;
    if (!pairedExport && !formatChanged && !includeCamera.checked) selectAppliedRetargetFbx();
    vmdTarget.value = targets().length ? "target" : "generic";
    sync();
  });
  format.addEventListener("change", () => {
    formatChanged = true;
    showError();
    sync();
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
    pending?.abort();
    pending = null;
    sync();
  });
  dialog.querySelector("form").addEventListener("submit", async (event) => {
    if (event.submitter !== confirm) return;
    event.preventDefault();
    if (!result || confirm.disabled || pending) return;
    const { id } = result;
    const profile = format.value;
    const optimize = profile !== "npz" && optimizeKeyframes.checked;
    const people = selected();
    preferred = profile;
    localStorage.setItem(FORMAT_STORAGE, profile);
    const targetVmd = profile === "vmd" && vmdTarget.value === "target";
    const vmdActors = profile === "vmd" ? viewer.getVmdActors(people) : [];
    const correctedVmd = !targetVmd && vmdActors.some((member) => member.poseOffsets || eyeSlot29(member.id).track || hasFace30(member.id));
    const actor = profile === "retarget_fbx" || profile === "metahuman" || (profile === "mixamo" && mixamoRig.value !== "generic")
      ? fbxActor(profile) : null;
    if ((profile === "metahuman" || profile === "retarget_fbx") && !actor) { sync(); return; }
    const operation = pending = new AbortController();
    const { signal } = operation;
    showError();
    sync();
    try {
      if (optimize && !actor && profile !== "retarget_glb" && !targetVmd && !correctedVmd) {
        // Scene members have independent reductions, regardless of the parent job's flag.
        const ids = entries.length ? entries.filter(e => e.input.checked).map(e => e.id ?? id)
          : result.hasKeyframes ? [] : [id];
        for (const sourceId of new Set(ids)) await sourceKeyframes(sourceId, signal);
        if (pending !== operation || result?.id !== id || !dialog.open) return;
        if (!entries.length) result.hasKeyframes = true;
      }
      if (includeCamera.checked) {
        await api.prepareCamera(id, operation.signal, (status) => {
          if (dialog.open) setText($('pairedCameraHint'), cameraStatusMessage(status));
        });
        result.cameraAvailable = true;
        let files, transform = { scale: 1, translation: [0, 0, 0] };
        if (targetVmd || correctedVmd) {
          const target = await makeVmd(vmdActors, result.filename, targetVmd, signal, { withCamera: true, optimize });
          files = target.files;
          transform = target.cameraTransform ?? transform;
        } else {
          const url = profile === 'npz' ? api.npzUrl(id) : profile === 'vmd' ? api.motionUrl(id, 'vmd', people, optimize)
            : api.fbxUrl(id, skin.checked, getBodyVariant(), people, pose.value, 'flowhmr', optimize);
          const motion = await api.getMotionDownload(url, operation.signal);
          files = motion.type?.startsWith('application/zip')
            ? Object.entries(unzipSync(motion.bytes)).map(([name, bytes]) => ({ name, bytes }))
            : [{ name: `motion.${profile === 'flowhmr' ? 'fbx' : profile}`, bytes: motion.bytes }];
        }
        const cameraZip = new Uint8Array(await api.exportCamera(id, profile === 'flowhmr' ? 'fbx' : profile, transform, operation.signal,namesFor(id,$('exportName28').value)));
        files.push(...Object.entries(unzipSync(cameraZip)).map(([name, bytes]) => ({ name, bytes })));
        if (pending !== operation || result?.id !== id || !dialog.open) return;
        const stem = safeStem(result.filename);
        const entries = Object.create(null);
        const usedPaths28 = new Set();
        for (const { name, bytes } of files) {
          if (!name || /[/\\\x00-\x1f]/.test(name) || Object.hasOwn(entries, name)) throw new Error('Invalid or duplicate paired export filename');
          const key28 = name.normalize('NFC').toUpperCase();
          if(usedPaths28.has(key28)) throw new Error('相机和动作出现同名文件，请换一个相机名称');
          usedPaths28.add(key28);
          entries[name] = bytes;
        }
        saveExport(new Blob([zipSync(entries, { level: 1 })], { type: 'application/zip' }), `${stem}_motion_camera.zip`);
        return;
      }
      if (profile === 'npz') {
        dialog.close('export');
        downloadFile(api.npzUrl(id));
        return;
      }
      if (profile === "vrma" || (profile === "vmd" && !targetVmd && !correctedVmd)) {
        dialog.close("export");
        downloadFile(api.motionUrl(id, profile, people, optimize));
        return;
      }
      if (!actor && profile !== "vmd" && profile !== "retarget_glb") {
        const advancedSkeleton = profile === "maya_adv";
        if (!advancedSkeleton) {
          localStorage.setItem(SKIN_STORAGE, skin.checked ? "on" : "off");
          localStorage.setItem(POSE_STORAGE, pose.value);
        }
        dialog.close("export");
        downloadFile(api.fbxUrl(id, !advancedSkeleton && skin.checked, getBodyVariant(), people,
          advancedSkeleton ? "t" : pose.value, profile, optimize));
        return;
      }
      let exported;
      if (profile==="retarget_glb") {
        const { bakeRetargetGlb }=await import("./retarget-export.js");
        const stem=(result.filename||"FlowHMR").replace(/\.[^.]+$/,"").replace(/[<>:"/\\|?*\x00-\x1f]/g,"_").slice(0,100);
        const actors = [];
        for (const member of retargeted()) actors.push(await exportActor(member, optimize, signal));
        exported = await bakeRetargetGlb(actors, stem, signal);
      } else if (profile === "vmd") {
        exported = await makeVmd(vmdActors, result.filename, targetVmd, signal, { optimize });
      } else {
        const { bakeTargetFbx } = await import("./retarget-fbx.js");
        const baked = await bakeTargetFbx(await exportActor(actor, optimize, signal), signal, profile);
        const offersSkin = profile === "mixamo" || profile === "retarget_fbx";
        const withSkin = offersSkin && skin.checked;
        if (offersSkin) localStorage.setItem(SKIN_STORAGE, withSkin ? "on" : "off");
        exported = await api.exportTargetFbx(id, people, profile, actor, baked, withSkin, operation.signal);
      }
      if (pending !== operation || result?.id !== id || !dialog.open) return;
      saveExport(exported.blob, exported.filename);
    } catch (cause) {
      if (!operation.signal.aborted && dialog.open) {
        showError(profile === "vmd" ? m("export.pmx_vmd_failed", { detail: cause }) : cause);
      }
    } finally {
      if (pending === operation) {
        pending = null;
        sync();
      }
    }
  });

  return {
    setResult(id, job) {
      result = { id, filename: job.filename, cameraAvailable: cameraAvailable(cameraStatusForJob(job)),
        autoCamera:!!job.params?.auto_camera_export,cameraName28:job.camera_files28?.name||job.params?.camera_name28||"camera",
      hasKeyframes: !!job.has_keyframes };
      includeCamera.checked = false;
      const availableByFormat = { vmd: !!job.has_vmd, vrma: !!job.has_vrma, npz: !!job.has_vmd };
      for (const option of formats) option.disabled = !(availableByFormat[option.value] ?? job.has_fbx);
      const available = formats.filter((option) => !option.disabled && option.value!=="retarget_glb");
      format.value = available[0]?.value ?? "";
      setPeople(job.scene);
      setButtons(!!available.length);
      sync();
    },
    updateCameraStatus(job) {
      if (result?.id !== job.id) return;
      result.hasKeyframes = !!job.has_keyframes;
      const available = cameraAvailable(cameraStatusForJob(job));
      if (result.cameraAvailable === available) return;
      result.cameraAvailable = available;
      sync();
    },
    clear() {
      pending?.abort();
      pending = null;
      result = null;
      if (dialog.open) dialog.close("cancel");
      setPeople(null);
      setButtons(false);
      sync();
    },
  };
}

// Source metadata uses absolute half-open ranges. A standalone VMD starts
// at zero, while a scene keeps each actor on the original video timeline.
function vmdVisibility(ranges, sourceStart, frameCount, exportStart) {
  if (ranges == null) return null;
  const visible = [];
  for (const [a, b] of [...ranges].sort((left, right) => left[0] - right[0])) {
    const start = exportStart + Math.max(0, a - sourceStart);
    const end = exportStart + Math.min(frameCount, b - sourceStart);
    if (end <= start) continue;
    const last = visible.at(-1);
    if (last && start <= last[1]) last[1] = Math.max(last[1], end);
    else visible.push([start, end]);
  }
  return visible;
}

// Read the mask after sampling: the rig may fill it lazily.
// sparsifyVmd already retains both neighbours on shoulder-to-fingertip tracks.
function armContactFrames32(solver, frames) {
  const pair = solver.contact31, correction = solver.clearance32;
  if (correction?.length !== frames) return pair ?? null;
  if (pair?.length !== frames) return correction;
  const combined = new Float32Array(frames);
  for (let i = 0; i < frames; i++) combined[i] = pair[i] > 0 || correction[i] > 0 ? 1 : 0;
  return combined;
}

export async function makeVmd(actors, filename, target, signal, { withCamera = false, optimize = true } = {}) {
  if (!actors.length) throw appError("export.vmd_character_unavailable");
  const [solverModule, { encodePmxVmd, packPmxVmdZip, sparsifyVmd }] = await Promise.all([
    target ? import("./pmx-retarget.js") : import("./generic-vmd.js"), import("./pmx-vmd.js"),
  ]);
  const stem = safeStem(filename);
  const files = [];
  let cameraTransform = null;
  for (const actor of actors) {
    signal.throwIfAborted();
    const { asset } = actor;
    const original29=actor.motion ?? await api.getCharacterMotion(actor.id, signal);
    const motion = {...original29,eyes29:{track:activeEye29(original29),revision:0}};
    const clone = target ? asset.clone() : null;
    let solver;
    try {
      solver = target ? solverModule.createPmxRetarget(clone, asset.rest, motion, { poseOffsets: actor.poseOffsets, handEdits: actor.handEdits })
        : solverModule.genericVmdRig(motion, actor.poseOffsets);
      const rig = solver.cameraRig;
      const sceneTrack = actor.sceneTrack ?? { yaw: actor.yaw, offset: actor.offset };
      const sourceStart = actor.cameraStart ?? actor.start;
      const placement = frame => scenePlacement(sceneTrack, sourceStart + frame);
      const visibleRanges = vmdVisibility(sceneTrack.visible_ranges, sourceStart, motion.frames, actor.start);
      let onSample;
      if (withCamera && !files.length && rig) {
        const samples = [], pelvis = new Vector3();
        cameraTransform = animatedCameraTransform(rig.scale, sourceStart, samples);
        onSample = (frame) => {
          rig.sampledPelvis(pelvis);
          samples.push(pelvisCameraTransform(rig.scale, motion, frame, pelvis.toArray(), placement(frame)).translation);
        };
      }
      const bytes = await encodePmxVmd({
        solver, rest: target ? asset.rest : solver.rest, modelName: target ? asset.name : "FlowHMR",
        frameCount: motion.frames, fps: actor.fps, startFrame: actor.start, sceneEndFrame: actor.sceneEnd,
        placement, visibleRanges, signal, onSample,
      });
      if (cameraTransform && target && actors.length===1 && actor.sceneEnd==null && motion.imageFit31) {
        const spec = await collectRole31(asset, clone, solver, motion, signal);
        if (spec) cameraTransform.pmx_frame31 = spec;
      }
      let encoded = bytes;
      const anchors = placementAnchors(sceneTrack, sourceStart, motion.frames);
      if (optimize && target && !actor.handEdits?.length) {
        encoded = await sparsifyVmd(bytes, {
          anchors,
          params: actor.keyframeParams ?? TARGET_KEYFRAME_DEFAULTS,
          sourceToTarget: solver.sourceToTarget,
          denseBones:solver.eyeIndices29??[],
          pairedContact31: armContactFrames32(solver, motion.frames),
          trackBones: solver.vmd.tracks.map((track) => track.index),
          footControls: solver.vmd.footControlIndices ?? [],
          boneParents: asset.rest.bones.map((bone) => bone.parent),
          rootBoneIndex: solver.vmd.rootBoneIndex,
          contacts: motion.contacts,
          lowerFrames: actor.lowerFrames,
          unitScale: asset.rest.unitScale,
          signal,
        });
      } else if (!target && optimize && actor.id) {
        const source = await sourceKeyframes(actor.id, signal);
        const explicitTrackFrames = solver.vmd.tracks.map((track) => {
          if (track.index === solver.vmd.rootBoneIndex || !Number.isInteger(track.sourceJoint) || track.sourceJoint < 0) {
            return source.root_keyframes;
          }
          return source.bone_keyframes[track.sourceJoint];
        });
        encoded = await sparsifyVmd(bytes, { params: source.params ?? TARGET_KEYFRAME_DEFAULTS,
          denseBones:solver.eyeIndices29??[],trackBones:solver.vmd.tracks.map(t=>t.index),
          explicitTrackFrames, anchors, signal });
      }
      encoded=appendFace30(encoded,actor.face30??faceData30(actor.id),target?clone:null,actor.start,motion.frames);
      const tag = actor.person == null ? "" : `_person${actor.person}`;
      files.push({ name: `${stem}${tag}_${target ? "pmx" : "vmd"}.vmd`, bytes: encoded });
    } finally {
      if (clone) asset.releaseClone(clone);
      else solver?.dispose();
    }
  }
  return { files, cameraTransform, ...(files.length === 1
    ? { blob: new Blob([files[0].bytes], { type: "application/octet-stream" }), filename: files[0].name }
    : { blob: packPmxVmdZip(files), filename: `${stem}${target ? "_pmx" : ""}_vmd.zip` }) };
}
