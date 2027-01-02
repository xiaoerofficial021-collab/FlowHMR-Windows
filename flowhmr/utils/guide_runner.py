"""Start a separate, cancellable CPU pass. The worker never loads PyTorch."""

import hashlib
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

PACKAGE = "d954eb27d6aea1bc31039d3be646cb038a8b8e6f05f35bdbfec6bca0ff6b1658"


def run_aux(video, boxes, start, frames, dest, callback=None, cancel=None):
    root = Path(__file__).resolve().parent
    archive = root / "detail_mp.zip"
    if sys.platform != "win32" or sys.version_info[:2] != (3, 10):
        print("  [hand-detail] 附加关键点识别需要 Windows 版 Python 3.10，沿用多尺度精修。", flush=True)
        return False
    if cancel:
        cancel()
    try:
        with tempfile.TemporaryDirectory(prefix="fhd-") as d:
            if hashlib.sha256(archive.read_bytes()).hexdigest() != PACKAGE:
                raise ValueError("组件校验失败")
            with zipfile.ZipFile(archive) as z:
                z.extractall(d)
            return execute(root, d, video, boxes, start, frames, dest, callback, cancel)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print("  [hand-detail] 关键点组件不可用，沿用多尺度精修。" + str(exc), flush=True)
        return False


def execute(root, lib, video, boxes, start, frames, dest, callback, cancel):
    import numpy as np

    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        "-u",
        str(root / "detail_guide.py"),
        str(lib),
        str(Path(video).resolve()),
        str(Path(boxes).resolve()),
        str(start),
        str(Path(dest).resolve()),
    ]
    queue = Queue()
    if callback:
        callback(0, frames, "正在交叉检查手指关键点")
    with subprocess.Popen(
        cmd,
        cwd=lib,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:

        def lines():
            try:
                for line in child.stdout:
                    queue.put(line.strip())
            finally:
                queue.put(None)

        reader = threading.Thread(target=lines, daemon=True)
        reader.start()
        tail = []
        tick = time.monotonic()
        try:
            while True:
                if cancel:
                    cancel()
                try:
                    line = queue.get(timeout=0.25)
                except Empty:
                    if time.monotonic() - tick > 150:
                        raise ValueError("关键点进程连续 150 秒没有进度")
                    continue
                if line is None:
                    break
                if line.startswith("FRAME ") and line[6:].isdigit():
                    tick = time.monotonic()
                    t = int(line[6:])
                    if callback:
                        callback(int(0.43 * t), frames, f"交叉检查手指关键点 · {t}/{frames}")
                else:
                    tail = (tail + [line])[-3:]
            if child.wait() != 0:
                raise ValueError(" ".join(tail)[-300:] or "关键点进程已退出")
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            reader.join()
    with np.load(dest, allow_pickle=False) as result:
        angles, confidence = result["angles"], result["confidence"]
        if angles.shape != (frames, 2, 4) or confidence.shape != angles.shape:
            raise ValueError("附加观测帧数不一致")
        if "distal" in result:
            d, c = result["distal"], result["distal_confidence"]
            if d.shape != (frames, 2, 5) or c.shape != d.shape:
                raise ValueError("末节观测帧数不一致")
        used = int(((confidence >= 0.52) & np.isfinite(angles)).sum())
    print(f"  [hand-detail] 关键点复核取得 {used} 个可用指节观测", flush=True)
    return True
