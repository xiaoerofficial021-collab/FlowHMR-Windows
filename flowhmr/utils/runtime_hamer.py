# Modified by FlowHMR Detail 2.5 for windows-v0.5.1. See LICENSE.
"""Run optional HaMeR finger refinement with FlowHMR's own environment and models."""

from collections import deque
from importlib.util import find_spec
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Thread
import json
import os
import re
import subprocess
import sys
import time

from flowhmr.hamer_setup import runtime_installed
from flowhmr.model_files import HAMER_FILES, MANO_FILES, file_present, resolve_model


MISSING_HAMER = "HaMeR 手指精修缺少运行环境或模型，请在右上角「模型」查看。"
PROGRESS_PREFIX = "@@HAMER@@"
HAMER_STRIDES = (1, 2, 3, 4)
HAMER_ISSUES = {
    "hamer_gpu_required": "手指精修需要 GPU 推理环境。",
    "hamer_runtime_missing": "请先在「运行环境」中下载并启用 GPU 推理环境。",
    "hamer_code_missing": "缺少 HaMeR 推理组件。请在「模型」中下载。",
    "hamer_mano_missing": "缺少 MANO v1.2。请从 MANO 官网下载「Models & Code（mano_v1_2.zip）」并导入。",
    "hamer_mano_invalid": "MANO_RIGHT.pkl 不完整或不是原版 MANO v1.2。请用 MANO 官网「Models & Code（mano_v1_2.zip）」中的原文件替换。",
}


def _mano_v12_issue(path):
    """Check the official hand file's container without unpickling it on UI polls."""
    try:
        if not path.is_file():
            return "hamer_mano_missing"
        with path.open("rb") as stream:
            # Reject truncated downloads, renamed ZIPs and the much larger SMPL-H
            # body files. The worker checks the actual MANO array shapes.
            if not (1 << 20) <= os.fstat(stream.fileno()).st_size <= (16 << 20):
                return "hamer_mano_invalid"
            prefix = stream.read(64)
            stream.seek(-1, os.SEEK_END)
            if not prefix.startswith(b"\x80\x02}") or b"numpy" not in prefix or stream.read(1) != b".":
                return "hamer_mano_invalid"
    except FileNotFoundError:
        return "hamer_mano_missing"
    except OSError:
        return "hamer_mano_invalid"
    return None


def hamer_model_details(device):
    paths = tuple(map(resolve_model, HAMER_FILES))
    if str(device).split(":", 1)[0] != "cuda":
        issue = "hamer_gpu_required"
    elif find_spec("torch") is None:
        issue = "hamer_runtime_missing"
    elif not runtime_installed() or any(find_spec(name) is None for name in ("timm", "einops", "yacs", "scipy", "cv2")):
        issue = "hamer_code_missing"
    else:
        issue = _mano_v12_issue(resolve_model(MANO_FILES[1]))
    return paths, issue, HAMER_ISSUES.get(issue)


def hamer_model_status(device):
    paths, _, message = hamer_model_details(device)
    return paths, message


def hamer_available(device):
    paths, issue = hamer_model_status(device)
    return issue is None and all(map(file_present, paths))


def load_hand_boxes(path, frames):
    import numpy as np

    try:
        boxes = np.load(path, allow_pickle=False)
        if isinstance(boxes, np.lib.npyio.NpzFile):
            boxes.close()
        elif boxes.shape == (frames, 2, 4) and boxes.dtype == np.float32:
            return boxes
    except (OSError, ValueError, EOFError):
        pass
    return None


def merge_fingers(output, rotations, valid):
    """Overlay only the 15 local finger joints of each hand; keep both wrists."""
    import numpy as np
    import torch

    pose = output["rot6d"]
    frames = pose.shape[1]
    if pose.shape != (1, frames, 52, 6):
        raise ValueError("HaMeR expects one SMPL-H motion with 52 joints")
    if (rotations.shape != (frames, 2, 15, 3, 3) or rotations.dtype != np.float32
            or valid.shape != (frames, 2) or valid.dtype != np.bool_
            or not np.isfinite(rotations).all()
            or not np.allclose(rotations.swapaxes(-1, -2) @ rotations, np.eye(3), atol=2e-4)
            or np.any(np.linalg.det(rotations) < .999)):
        raise ValueError("HaMeR returned invalid finger rotations")
    if not valid.any():
        return output

    result = dict(output)
    result["rot6d"] = pose.clone()
    for side, offset in enumerate((22, 37)):
        mask = torch.from_numpy(valid[:, side]).to(device=pose.device)
        # FlowHMR's 6D representation stores the first two matrix columns.
        hand = rotations[valid[:, side], side, :, :, :2].reshape(-1, 15, 6)
        result["rot6d"][0, mask, offset:offset + 15] = torch.from_numpy(hand).to(pose)
    result["body_rot6d"] = result["rot6d"][:, :, 1:]
    result.pop("local_joints_positions", None)  # Derived from the old finger rotations.
    return result


def _worker_failure(returncode, tail):
    # A native crash can leave an unrelated library warning as the last line.
    code = f"0x{returncode:08X}" if returncode >= 0x80000000 else str(returncode)
    cause = next((line for line in reversed(tail)
                  if re.match(r"^(?:[\w.]*(?:Error|Exception)|Fatal Python error|Windows fatal exception)(?::|$)", line)), None)
    detail = cause[:800] if cause else "请查看 logs/web.stdout.log 中的 [hamer] worker error 记录。"
    return f"HaMeR 手指精修失败（子进程退出码 {code}）：{detail}"


def refine_fingers(video_path, hand_boxes_path, start_frame, output, *, device,
                   stride=1, cancel_check=None, on_progress=None, detail_strength=15., detail_preset="auto", ranges=(), visible=None, evidence=None,
                   body_model=None, rom_wrist=False, rom_flex=False, rom_side=False, rom_wide=True, gesture_guard=True):
    import numpy as np
    import torch

    from flowhmr.runtime_environments import RUNTIME
    from flowhmr.runtime_rocm import uses_shared_memory
    from flowhmr.utils.sam_batch import MIB, require_shared_ram

    if type(stride) is not int or stride not in HAMER_STRIDES:
        raise ValueError("HaMeR 采样间隔须为 1、2、3 或 4 帧。")
    model_paths, issue = hamer_model_status(device)
    if issue:
        raise RuntimeError(issue)
    if not all(map(file_present, model_paths)):
        raise RuntimeError(MISSING_HAMER)
    device = torch.device(device)
    with torch.cuda.device(device):
        gpu = torch.cuda.current_device()
        torch.cuda.empty_cache()
    if uses_shared_memory(torch, device):
        require_shared_ram(2 * model_paths[0].stat().st_size + 512 * MIB)
    video = Path(video_path).resolve()
    worker = Path(__file__).with_name("runtime_hamer_worker.py")
    frames = output["rot6d"].shape[1]
    boxes = load_hand_boxes(hand_boxes_path, frames)
    if boxes is None:
        raise ValueError("HaMeR 手框与待精修的动作帧数不一致。")

    started = time.monotonic()
    print(f"  [hamer] sample every {stride} frame(s), {frames} frames from {start_frame}; keep FlowHMR body/trajectory")
    with TemporaryDirectory(prefix="hamer-", dir=video.parent) as temp:
        target = Path(temp) / "fingers.npz"
        swaps28 = np.zeros(frames,bool)
        if gesture_guard and detail_preset != "off" and detail_strength > 0:
            from flowhmr.utils.motion_detail28 import track_hands
            boxes, swaps28 = track_hands(boxes,ranges,visible,evidence)
            if swaps28.any():
                hand_boxes_path = Path(temp) / "swap_boxes.npy"
                np.save(hand_boxes_path, boxes, allow_pickle=False)
        if detail_preset != "off":
            from flowhmr.utils.fine_hands import correct_detours
            boxes, corrected = correct_detours(boxes, ranges, visible)
            if corrected:
                hand_boxes_path = Path(temp) / "detail_boxes.npy"
                np.save(hand_boxes_path, boxes, allow_pickle=False)
                print(f"  [hand-detail] 重新裁剪左右手框疑似单帧对调 {corrected} 帧", flush=True)
        guided = False
        # Landmark guidance is an optional component. Multi-scale HaMeR works without it.
        if (stride == 1 and detail_preset != "off" and np.isfinite(boxes).all(-1).any()
                and Path(__file__).with_name("guide_runner.py").is_file()
                and Path(__file__).with_name("detail_mp.zip").is_file()):
            from flowhmr.utils.guide_runner import run_aux
            staging = target.with_name("suggestions.npz")
            guided = run_aux(video,hand_boxes_path,start_frame,frames,staging,on_progress,cancel_check)
            if guided:
                from flowhmr.utils.fine_hands import prepare_guidance
                prepare_guidance(staging,target.with_name("verified-guidance.npz"),ranges,visible)
                from flowhmr.multishot.preview_keypoints import save_hand_evidence
                with np.load(staging, allow_pickle=False) as points_file:
                    save_hand_evidence(video, start_frame, points_file.get("hand_xy"), evidence)
            elif on_progress is not None:
                on_progress(0,frames,"关键点复核不可用，继续 HaMeR 多尺度精修")
        command = [sys.executable, "-I", "-B", "-X", "utf8", "-u", str(worker), str(video),
                   str(Path(hand_boxes_path).resolve()), str(start_frame), str(gpu), str(target), str(stride)]
        if RUNTIME.active is not None:
            command.append(RUNTIME.active)  # Keep the parent's GPU runtime in the isolated interpreter.
        events = Queue()
        tail = deque(maxlen=24)
        with subprocess.Popen(command, cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            def read_output():
                try:
                    for line in child.stdout:
                        if line.startswith(PROGRESS_PREFIX):
                            events.put(json.loads(line[len(PROGRESS_PREFIX):]))
                        else:
                            tail.append(line.rstrip())
                finally:
                    events.put(None)

            reader = Thread(target=read_output, daemon=True)
            reader.start()
            try:
                while True:
                    if cancel_check is not None:
                        cancel_check()
                    try:
                        event = events.get(timeout=.2)
                    except Empty:
                        continue
                    if event is None:
                        break
                    if on_progress is not None:
                        f = event["frame"]
                        if guided:
                            f = int(frames*.43 + .57*f) if f<frames else frames
                        on_progress(f, frames, event["message"])
                returncode = child.wait()
                if returncode != 0:
                    detail = "\n".join(tail)[-4000:]
                    print(f"  [hamer] worker error: exit={returncode}\n{detail}", flush=True)
                    raise RuntimeError(_worker_failure(returncode, tail))
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
                reader.join()

        with np.load(target, allow_pickle=False) as payload:
            rotations, valid, sampled = payload["rotations"], payload["valid"], payload["sampled"]
            quality, width, height = payload["quality"], float(payload["width"]), float(payload["height"])
        if sampled.shape != (frames, 2) or sampled.dtype != np.bool_:
            raise ValueError("HaMeR returned invalid sampling data")
        from flowhmr.utils.fine_hands import in_context
        base = output["rot6d"][0, :, 22:52].detach().float().cpu().numpy().reshape(frames,2,15,6)
        measured = valid & sampled
        rotations, valid, reliability = in_context(base,boxes,rotations,valid,sampled,quality,
                                                     (width,height),detail_strength,detail_preset,
                                                     ranges,visible,evidence)
        print(f"  [hand-detail] 左右手实测帧 {measured.sum(0).tolist()}，"
              f"手框低可信帧 {(reliability<.4).sum(0).tolist()}，"
              f"整手保留原动作帧 {(~valid).sum(0).tolist()}", flush=True)
        if cancel_check is not None:
            cancel_check()
        from flowhmr.utils.hand_stability import repair_fingers
        guide = None
        if guided and detail_strength > 0 and detail_preset != "off":
            with np.load(target.with_name("verified-guidance.npz"), allow_pickle=False) as source:
                guide = dict(source)
        rotations, repair = repair_fingers(
            base, rotations, valid, boxes, detail_strength, detail_preset, ranges, guide)
        print(f"  [hand-repair] {repair}", flush=True)
        sampled = measured
        try:
            np.savez_compressed(video.with_name("input_seed_motion28_context.npz"),first=int(start_frame),
                boxes=boxes,valid=valid,measured=measured,reliability=reliability,swap=swaps28,
                **{k:v for k,v in (guide or {}).items() if k in ("confidence","distal_confidence")})
        except OSError as exc:
            print(f"  [motion-2.8] 手势依据未写入 {exc}",flush=True)
        result = merge_fingers(output, rotations, valid)
        extras = {}
        if rom_wrist or rom_flex or rom_side:
            if cancel_check: cancel_check()
            from flowhmr.utils.fine_hands import refine_detail
            try:
                result, extras = refine_detail(result, body_model, visible,
                    rom_wrist, rom_flex, rom_side, rom_wide)
                print(f"  [hand-rom] {extras['preset']} 左右腕调整帧数 {extras['wrist']}，"
                      f"四指屈伸调整节次 {extras['flex']}，侧弯调整节次 {extras['side']}，"
                      f"跳过骨骼 {extras['skipped']}，跳过无效旋转 {extras['invalid']}", flush=True)
            except (TypeError, KeyError, ValueError, IndexError, AttributeError, ArithmeticError,
                    RuntimeError, OSError, np.linalg.LinAlgError) as error:
                extras = {'status': 'skipped', 'reason': str(error)[:180]}
                print("  [hand-rom] 范围检查未完成，保留识别结果。"+str(error)[:180],flush=True)
            if cancel_check: cancel_check()
    report = {"transient_repair": repair, "detail25": extras, "frames": frames, "left": int(valid[:, 0].sum()), "right": int(valid[:, 1].sum()),
              "stride": stride, "sampled_left": int(sampled[:, 0].sum()), "sampled_right": int(sampled[:, 1].sum()),
              "seconds": round(time.monotonic() - started, 2)}
    print(f"  [hamer] sampled L={report['sampled_left']}, R={report['sampled_right']}; "
          f"covered L={report['left']}/{frames}, R={report['right']}/{frames}; {report['seconds']:.2f}s")
    return result, report, {"rotations": rotations, "valid": valid, "sampled": sampled}
