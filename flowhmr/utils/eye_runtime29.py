"""Optional, cancellable, on-device eye pass on FlowHMR's 30 fps video."""

from pathlib import Path
from queue import Empty, Queue
import hashlib, json, os, subprocess, sys, tempfile, threading, time, zipfile
import numpy as np

if __package__:
    from .gaze29 import smooth, fuse_mono
else:
    from gaze29 import smooth, fuse_mono

HERE = Path(__file__).resolve().parent
IRIS_HASH = "d535a2098ec27b2f4784da7720af858f2938346feb66ab00195012f6dfeb1209"
CACHE = "eye_track29.npz"
VERSION = 1


def _paths(directory, job):
    data = Path(directory) / "input"
    name = (
        "input_sam3d_feat"
        + ("_static" if job["params"].get("static_camera") else "")
        + ".pt.observations.npz"
    )
    return (data / "input_30fps.mp4", data / "input_bbox.npz", data / name, Path(directory) / "motion.npz")


def _key(directory, job):
    style = job["params"].get("capture_style", "live")
    parts = [VERSION, style, job.get("num_frames"), job.get("track_range")]
    for path in _paths(directory, job):
        s = path.stat()
        parts.append((path.name, s.st_size, s.st_mtime_ns))
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _inputs(directory, job, check):
    try:
        from flowhmr.multishot import shot_map28
    except ImportError:
        shot_map28 = None
    from flowhmr.multishot.motion_condition import observed_motion_frames
    from flowhmr.multishot.timeline import validity

    video, bbox, obs, motion = _paths(directory, job)
    if not video.is_file():
        raise ValueError("缺少动捕时的原片，请重新生成动作")
    if not obs.is_file() or not bbox.is_file():
        raise ValueError("缺少人物头部定位数据，请重新生成动作")
    n = int(job["num_frames"])
    with np.load(bbox, allow_pickle=False) as b:
        first, last = map(int, b["start_end"])
        if (
            n < 1
            or first < 0
            or last - first + 1 != n
            or (job.get("track_range") and list(job["track_range"]) != [first, last])
        ):
            raise ValueError("原片与动作的帧范围不一致")
        cuts = [int(a) - first for a in b["shot_ranges"][:, 0]] if "shot_ranges" in b else []
        available = np.ones(n, bool)
        if "observed_frames" in b:
            _, available = observed_motion_frames(b["observed_frames"], first, n)
    with np.load(motion, allow_pickle=False) as z:
        if len(z["poses"]) != n:
            raise ValueError("动作帧数不一致")
        available &= validity(z.get("valid_frames"), n)
    with np.load(obs, allow_pickle=False) as z:
        p, K = z["points"], z["K"]
        if (
            p.shape != (n, 70, 3)
            or K.shape != (n, 3, 3)
            or not np.array_equal(z.get("source_frames"), np.arange(first, last + 1))
        ):
            raise ValueError("头部数据与原片未对齐，请重新生成动作")
        camera = p[:, [2, 1]].astype(float) @ K.transpose(0, 2, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            guide = camera[:, :, :2] / camera[:, :, 2:3]
        guide[(camera[:, :, 2] <= 0.05).any(axis=1)] = np.nan
    check()
    if shot_map28 is not None:
        info = shot_map28.cached(directory, first, n, check, save=False)
        ranges = shot_map28.ranges(info, available, cuts)
    else:
        # Before the optional camera cut map is installed, still respect
        # observed gaps and the original detector's shot boundaries.
        edges = sorted({0, n, *[c for c in cuts if 0 < c < n]})
        ranges = []
        for a, b in zip(edges, edges[1:]):
            runs = np.flatnonzero(np.diff(np.r_[False, available[a:b], False])).reshape(-1, 2)
            ranges.extend((int(x + a), int(y + a)) for x, y in runs)
    eligible = np.zeros(n, bool)
    for a, b in ranges:
        eligible[a:b] = True
    guide[~eligible] = np.nan
    return video, first, guide, ranges


def _worker(tmp, video, first, guide, style, progress):
    from flowhmr.utils import guide_runner

    if sys.version_info[:2] != (3, 10) or sys.platform != "win32":
        raise ValueError("眼球追踪需要本机的 Windows Python 3.10 运行环境")
    for path, digest in [
        (Path(guide_runner.__file__).with_name("detail_mp.zip"), guide_runner.PACKAGE),
        (HERE / "iris29.zip", IRIS_HASH),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("眼球识别组件校验失败，请检查安装")
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp)
    n = len(guide)
    source = tmp / "input.npz"
    out = tmp / "output.npz"
    np.savez(source, guide=guide, style=style, first=first)
    cmd = [
        sys.executable,
        "-B",
        "-I",
        "-X",
        "utf8",
        "-u",
        str(HERE / "eye_worker29.py"),
        str(tmp),
        str(video.resolve()),
        str(source),
        str(out),
    ]
    with subprocess.Popen(
        cmd,
        cwd=tmp,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as child:
        queue = Queue()

        def read():
            try:
                for line in child.stdout:
                    queue.put(line.strip())
            finally:
                queue.put(None)

        t = threading.Thread(target=read, daemon=True)
        t.start()
        last = time.monotonic()
        tail = []
        done = 0
        try:
            while True:
                progress(done, n)
                try:
                    item = queue.get(timeout=0.25)
                except Empty:
                    if time.monotonic() - last > 130:
                        raise ValueError("眼球识别进程长时间没有响应")
                    continue
                if item is None:
                    break
                if item.startswith("EYE ") and item[4:].isdigit():
                    done = min(n, int(item[4:]))
                    last = time.monotonic()
                else:
                    tail = (tail + [item])[-3:]
            if child.wait() != 0:
                print("[eye-tracking]", " ".join(tail)[-360:], flush=True)
                raise ValueError("眼球识别进程未完成，请检查原片和识别组件")
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
            t.join()
    progress(n, n)
    with np.load(out, allow_pickle=False) as z:
        raw, uv, method = z["raw"], z["points"], z["method"]
        if raw.shape != (n, 3) or uv.shape != (n, 2, 2) or method.shape != (n,):
            raise ValueError("识别帧数和动作不一致")
        return raw.astype(float), uv, method, z["bias"]


def _result(key, first, angles, uv, confidence, method):
    n = len(angles)
    if (
        angles.shape != (n, 2)
        or uv.shape != (n, 2, 2)
        or confidence.shape != (n,)
        or method.shape != (n,)
        or not np.isfinite(angles).all()
        or not np.isfinite(confidence).all()
        or (abs(angles) > [26.001, 18.001]).any()
        or np.any((confidence < 0) | (confidence > 1))
    ):
        raise ValueError("视线数据格式有误")
    points = []
    for p, c in zip(uv, confidence):
        if c < 0.19 or not np.isfinite(p).all(axis=1).any():
            points.append(None)
        else:
            points.append([q.astype(float).round(2).tolist() if np.isfinite(q).all() else None for q in p])
    return dict(
        key=key,
        first=int(first),
        frames=n,
        fps=30,
        count=sum(p is not None for p in points),
        angles=angles.astype(float).round(4).tolist(),
        points=points,
        confidence=confidence.astype(float).round(3).tolist(),
        method=method.astype(int).tolist(),
    )


def analyze(directory, job, progress=lambda i, n: None):
    n = int(job["num_frames"])
    style = job["params"].get("capture_style", "live")
    check = lambda: progress(0, n)
    check()
    video, first, guide, ranges = _inputs(directory, job, check)
    key = _key(directory, job)
    check()
    with tempfile.TemporaryDirectory(prefix="flow-eye-") as folder:
        raw, uv, method, bias = _worker(Path(folder), video, first, guide, style, progress)
    raw = fuse_mono(raw, method, uv, bias, ranges)
    # Remove only small, consistent crop-specific biases. Keep deliberate gaze
    # in the same direction, even for a whole clip. Do not fit across a cut.
    for a, b in ranges:
        r = raw[a:b]
        good = r[:, 2] >= 0.25
        if good.sum() >= 10:
            middle = np.median(r[good, :2], axis=0)
            r[:, :2] -= np.clip(middle, [-3.0, -4.0], [3.0, 4.0])
    valid = np.isfinite(raw).all(1) & (raw[:, 2] >= 0.19)
    # Exclude isolated detections from both statistics and source overlays.
    if n > 2:
        for a, b in ranges:
            ok = valid[a:b].copy()
            if b - a > 2:
                valid[a:b] &= np.r_[False, ok[:-1]] | np.r_[ok[1:], False]
    raw[~valid] = 0.0
    method[~valid] = 0
    uv[~valid] = np.nan
    angles = smooth(raw, ranges)
    if key != _key(directory, job):
        raise ValueError("原片已变化，请重新追踪")
    return _result(key, first, angles, uv, raw[:, 2], method)


def save(directory, job, payload):
    directory = Path(directory)
    if _key(directory, job) != payload["key"]:
        raise ValueError("原片已变化，请重新追踪")
    points = np.full((payload["frames"], 2, 2), np.nan, "f")
    for i, row in enumerate(payload["points"]):
        if row is None:
            continue
        for side, p in enumerate(row):
            if p is not None:
                points[i, side] = p
    with tempfile.TemporaryDirectory(dir=directory, prefix="eye-stage-") as tmp:
        path = Path(tmp) / CACHE
        np.savez_compressed(
            path,
            key=payload["key"],
            first=payload["first"],
            angles=np.asarray(payload["angles"], "f"),
            points=points,
            confidence=np.asarray(payload["confidence"], "f"),
            method=np.asarray(payload["method"], "u1"),
        )
        os.replace(path, directory / CACHE)


def cached(directory, job):
    try:
        path = Path(directory) / CACHE
        if not path.is_file():
            return
        with np.load(path, allow_pickle=False) as z:
            key = _key(directory, job)
            if str(z["key"]) != key or len(z["angles"]) != job.get("num_frames"):
                return
            return _result(key, int(z["first"]), z["angles"], z["points"], z["confidence"], z["method"])
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        EOFError,
        OverflowError,
        zipfile.BadZipFile,
    ):
        return None
