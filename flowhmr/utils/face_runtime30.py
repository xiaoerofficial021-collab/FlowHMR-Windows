"""Independent local eyelid / expression tracks on the application's actor timeline."""

from pathlib import Path
from queue import Queue, Empty
import sys, os, tempfile, subprocess, threading, time, zipfile, hashlib
import numpy as np
from flowhmr.utils import eye_runtime29 as alignment

if __package__:
    from .face_signal30 import CHANNELS, PARTS
else:
    from face_signal30 import CHANNELS, PARTS

HERE = Path(__file__).resolve().parent
FACE_DIGEST = "b21f028b75348f7e7dcbc5a68e9719a7fd8d0f4d9f715a848f99afc4cddb7925"
CACHE = {part: "face_" + part + "30.npz" for part in PARTS}
VERSION = "face-30.1"


def key(folder, job, part):
    return hashlib.sha256((VERSION + part + alignment._key(folder, job)).encode()).hexdigest()


def _payload(part, signature, start, n, vals, xy, conf, methods):
    names = CHANNELS[PARTS.index(part)]
    if (
        n < 1
        or start < 0
        or vals.shape != (n, len(names))
        or xy.shape != (n, 12 if part == "eyelids" else 18, 2)
        or conf.shape != (n,)
        or methods.shape != (n,)
        or not np.isfinite(vals).all()
        or not np.isfinite(conf).all()
        or np.any((vals < 0) | (vals > 1))
        or np.any((conf < 0) | (conf > 1))
        or not np.isin(methods, [0, 1, 2, 3]).all()
    ):
        raise ValueError("面部动作的帧数或通道有误")
    keep = (conf >= 0.18) & (methods > 0)
    valid = np.isfinite(xy).all(axis=2)
    if np.any(keep & (valid.sum(axis=1) < 4)) or np.any((xy[valid] < 0) | (xy[valid] > 65536)):
        raise ValueError("面部动作的定位点有误")
    points = np.round(xy.astype(float), 1).tolist()
    for i, row in enumerate(points):
        if not keep[i]:
            points[i] = None
        elif not valid[i].all():
            for j in np.flatnonzero(~valid[i]):
                row[j] = None
    return dict(
        part=part,
        key=signature,
        first=int(start),
        frames=n,
        fps=30,
        count=int(keep.sum()),
        names=list(names),
        values=np.round(vals.astype(float), 4).tolist(),
        marks=points,
        confidence=np.round(conf.astype(float), 3).tolist(),
        method=methods.astype(int).tolist(),
    )


def _run(cmd, tmp, n, progress):
    with subprocess.Popen(
        cmd,
        cwd=tmp,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as proc:
        events = Queue()

        def read():
            try:
                for line in proc.stdout:
                    events.put(line.strip())
            finally:
                events.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        ping = time.monotonic()
        done = 0
        tail = []
        try:
            while True:
                progress(done, n)
                try:
                    item = events.get(timeout=0.23)
                except Empty:
                    if time.monotonic() - ping > 150:
                        raise ValueError("面部识别超时，请重试")
                    continue
                if item is None:
                    break
                if item.startswith("FACE ") and item[5:].isdigit():
                    ping = time.monotonic()
                    done = min(n, int(item[5:]))
                else:
                    tail = (tail + [item])[-4:]
            if proc.wait() != 0:
                print("[face-capture]", " ".join(tail)[-440:], flush=True)
                raise ValueError("面部识别未完成，请检查原片和识别组件")
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            reader.join()
    progress(n, n)


def analyze(directory, job, parts, progress=lambda i, n: None):
    if not parts:
        return {}
    from flowhmr.utils import guide_runner

    if any(k not in PARTS for k in parts):
        raise ValueError("不支持的面部动作")
    n = int(job["num_frames"])
    progress(0, n)
    if sys.version_info[:2] != (3, 10) or sys.platform != "win32":
        raise ValueError("请使用本机 FlowHMR 的 Windows Python 3.10 环境")
    video, first, guide, ranges = alignment._inputs(directory, job, lambda: progress(0, n))
    signatures = {p: key(directory, job, p) for p in parts}
    with tempfile.TemporaryDirectory(prefix="flow-face30-") as folder:
        tmp = Path(folder)
        for path, digest in [
            (Path(guide_runner.__file__).with_name("detail_mp.zip"), guide_runner.PACKAGE),
            (HERE / "face30.zip", FACE_DIGEST),
        ]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("面部识别组件校验失败")
            with zipfile.ZipFile(path) as z:
                z.extractall(tmp)
        source = tmp / "input.npz"
        dest = tmp / "tracks.npz"
        np.savez(
            source,
            first=first,
            guide=guide,
            ranges=ranges,
            style=job["params"].get("capture_style", "live"),
            requested=[k in parts for k in PARTS],
        )
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-u",
            "-X",
            "utf8",
            str(HERE / "face_worker30.py"),
            str(tmp),
            str(video.resolve()),
            str(source),
            str(dest),
            str(Path(alignment.__file__).parent),
        ]
        _run(cmd, tmp, n, progress)
        result = {}
        with np.load(dest, allow_pickle=False) as z:
            for p in parts:
                if key(directory, job, p) != signatures[p]:
                    raise ValueError("原片已变化，请重试")
                result[p] = _payload(
                    p, signatures[p], first, n, z[p], z[p + "_marks"], z[p + "_confidence"], z[p + "_methods"]
                )
        return result


def save(directory, job, part, track):
    dest = Path(directory)
    if track["part"] != part or key(dest, job, part) != track["key"]:
        raise ValueError("面部动作与原片不匹配")
    points = np.full((track["frames"], 12 if part == "eyelids" else 18, 2), np.nan, "f")
    for i, row in enumerate(track["marks"]):
        if row:
            for j, pt in enumerate(row):
                if pt is not None:
                    points[i, j] = pt
    with tempfile.TemporaryDirectory(dir=dest, prefix="face-write-") as tmp:
        f = Path(tmp) / CACHE[part]
        np.savez_compressed(
            f,
            key=track["key"],
            first=track["first"],
            values=np.asarray(track["values"], "f"),
            marks=points,
            confidence=np.asarray(track["confidence"], "f"),
            method=np.asarray(track["method"], "u1"),
        )
        os.replace(f, dest / CACHE[part])


def cached(directory, job, part):
    try:
        path = Path(directory) / CACHE[part]
        if not path.is_file():
            return
        with np.load(path, allow_pickle=False) as z:
            signature = key(directory, job, part)
            if str(z["key"]) != signature:
                return
            first = int(z["first"])
            if job.get("track_range") and first != job["track_range"][0]:
                return
            return _payload(
                part,
                signature,
                first,
                int(job["num_frames"]),
                z["values"],
                z["marks"],
                z["confidence"],
                z["method"],
            )
    except (
        TypeError,
        KeyError,
        ValueError,
        OverflowError,
        IndexError,
        OSError,
        EOFError,
        zipfile.BadZipFile,
    ):
        return None
