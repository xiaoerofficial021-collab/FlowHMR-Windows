"""Shot and transition evidence on the normalized, *track relative* frame grid.

Keep small masked samples only in memory. Persist the cut map and anonymous
background similarity scores. Never save an extra crop of a person.
"""

from pathlib import Path
import os, tempfile
import cv2
import numpy as np

VERSION = 4


def intervals(mask):
    return [
        (int(a), int(b))
        for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)
    ]


def ranges(info, usable, extra=()):
    ok = np.asarray(usable, dtype=bool).copy()
    cuts = {0, len(ok)}
    if info is not None:
        ok &= ~info["blank"]
        cuts.update(map(int, info["cuts"]))
    cuts.update(int(x) for x in extra if 0 < x < len(ok))
    cuts = sorted(cuts)
    return [(a + i, a + j) for a, b in zip(cuts, cuts[1:]) for i, j in intervals(ok[a:b])]


def _masked(img, box, h, w):
    # Suppress letterbox, HUD and actor cells. No identity, skin or face features.
    plane = cv2.resize(img, (24, 16), interpolation=cv2.INTER_AREA)
    mask = np.ones((16, 24), bool)
    mask[[0, -1]] = False
    mask[:3, :5] = mask[:3, -5:] = mask[-3:, :5] = mask[-3:, -5:] = False
    if box is not None and np.isfinite(box).all() and (box[2:] > box[:2]).all():
        x, y, r, b = np.clip(box / np.array([w, h, w, h]), 0, 1) * [24, 16, 24, 16]
        if (r - x) * (b - y) > 16 * 24 * 0.69:
            # Full-frame, waist-up portrait. Limit candidates to persistent outer
            # edges and shoulders' background, never the central face/torso.
            mask[1:15, 5:19] = False
            mask[8:, 3:21] = False
            mask[1:3, :] = False
        else:
            mask[int(y) : int(np.ceil(b)), int(x) : int(np.ceil(r))] = False
    else:
        mask[2:15, 6:18] = False
    return plane, mask


def _match(x, y):
    # Correlation AND colour distance on an overlapping, textured background.
    common = x[1] & y[1]
    if common.sum() < 47:
        return 0.0
    a, b = x[0][common], y[0][common]
    da = a - a.mean(0)
    db = b - b.mean(0)
    if min(np.sqrt(np.mean(da**2)), np.sqrt(np.mean(db**2))) < 11.0:
        return 0.0
    corr = np.sum(da * db) / np.sqrt(np.sum(da * da) * np.sum(db * db))
    error = np.mean(np.abs(a - b))
    return float(
        np.clip((corr - 0.63) / 0.36, 0.0, 1.0) * 0.64 + 0.36 * np.clip((27.0 - error) / 23.0, 0.0, 1.0)
    )


def _view_pairs(samples, blank, cuts):
    # Bounded search for a recurrent background. Never combine tracks here.
    prototypes = []
    pairs = []
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        ids = np.flatnonzero(~blank[a:b]) + a
        prototype = None
        if len(ids) >= 5:
            take = ids[np.linspace(0, len(ids) - 1, min(9, len(ids))).astype(int)]
            masks = np.stack([samples[i][1] for i in take])
            images = np.stack([samples[i][0] for i in take]).astype(np.float32)
            anchor = np.median(images, axis=0)
            stable = (masks.mean(0) >= 0.7) & (np.median(abs(images - anchor), axis=0).mean(2) < 14.0)
            prototype = anchor, stable
            for prev in range(max(0, k - 80), k - 1):
                ref = prototypes[prev]
                if ref is not None:
                    score = _match(ref, prototype)
                    if score >= 0.71:
                        pairs.append((int(cuts[prev]), int(a), score))
        prototypes.append(prototype)
    return np.asarray(pairs, dtype=np.float64).reshape(-1, 3)


def scan(video, first, n, boxes=None, check=lambda: None, *, keep_matches=True):
    """Conservative cuts, paired flash suppression and dark/white gaps."""
    if n < 1 or first < 0:
        raise ValueError("Invalid shot range")
    cap = cv2.VideoCapture(str(video))
    flags = np.zeros(n, bool)
    changes = np.zeros(n)
    background = np.zeros(n)
    texture = np.zeros(n, bool)
    flash = np.zeros(n, bool)
    samples = []
    prev = old = prev_small = prev_mask = None
    try:
        if first and (
            not cap.set(cv2.CAP_PROP_POS_FRAMES, int(first))
            or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - first) > 0.5
        ):
            raise ValueError("无法定位切镜分析的起始帧")
        for i in range(n):
            check()
            success, frame = cap.read()
            if not success:
                raise ValueError("切镜分析视频不完整")
            h, w = frame.shape[:2]
            im = cv2.resize(frame, (144, 90), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[3:-3, 4:-4]
            sd = gray.std()
            texture[i] = sd >= 6.0
            center = gray[10:-12, 13:-14]
            flags[i] = (
                (sd < 6.0 and (gray.mean() < 21 or gray.mean() > 238))
                or (gray < 11).mean() > 0.985
                or ((center < 13).mean() > 0.945 and center.mean() < 8 and (gray < 17).mean() > 0.73)
                or ((center > 240).mean() > 0.93 and center.mean() > 246 and (gray > 225).mean() > 0.75)
            )
            if flags[i]:
                texture[i] = False
            box = boxes[i] if boxes is not None and len(boxes) == n else None
            plane, mask = _masked(im, box, h, w)
            if keep_matches:
                samples.append((plane, mask))
            if i:
                changes[i] = cv2.absdiff(im, prev).mean()
                common = mask & prev_mask
                background[i] = (
                    cv2.absdiff(plane, prev_small)[common].mean() if common.sum() >= 33 else changes[i]
                )
                if (
                    i >= 2
                    and min(changes[i - 1], changes[i]) >= 17
                    and cv2.absdiff(im, old).mean() < 0.37 * min(changes[i - 1], changes[i])
                ):
                    flash[i - 1 : i + 1] = True
            old, prev = prev, im
            prev_small, prev_mask = plane, mask
    finally:
        cap.release()
    cuts = {0, n}
    for i in np.flatnonzero((changes >= 16) & (background >= 11) & ~flash):
        if not texture[i - 1 : i + 1].all() or flags[i - 1 : i + 1].any():
            continue
        side = np.r_[0.0, 0.0, changes[max(0, i - 4) : i], changes[i + 1 : i + 5]]
        nearby = np.sort(side)
        activity = np.r_[0.0, background[max(0, i - 4) : i], background[i + 1 : i + 5]]
        if changes[i] >= max(1.48 * nearby[-1], 2.35 * nearby[-2]) and background[i] >= max(
            11.0, 2.6 * np.median(activity)
        ):
            cuts.add(int(i))
        elif background[i] > max(22.0, 4.0 * np.median(activity), 1.9 * np.max(activity)) and changes[
            i
        ] > 2.0 * np.median(side):
            cuts.add(int(i))
    for a, b in intervals(flags):
        if a > 0 and b < n:
            # A single blank flash is a gap in observation even if the shot resumes.
            if b - a > 1 or not flash[b]:
                cuts.add(b)
    cuts = np.asarray(sorted(cuts), dtype=np.int64)
    pairs = _view_pairs(samples, flags, cuts) if keep_matches else np.empty((0, 3))
    return dict(cuts=cuts, blank=flags, texture=texture, pairs=pairs)


def video_assets(root, n):
    root = Path(root)
    if (root / "scene.json").exists():
        root = root.parent
    video = root / "input/input_30fps.mp4"
    boxes = None
    try:
        with np.load(root / "input/input_bbox.npz", allow_pickle=False) as b:
            if b["bbox"].shape == (n, 4):
                boxes = b["bbox"]
    except (OSError, ValueError, KeyError):
        pass
    return video, boxes


def cached(root, first, n, check=lambda: None, *, save=True):
    root = Path(root)
    video, boxes = video_assets(root, n)
    if not video.exists():
        return None
    attr = video.stat()
    key = np.array([VERSION, attr.st_size, attr.st_mtime_ns, first, n], np.int64)
    path = root / "motion_review/shot_map.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as z:
                if (
                    np.array_equal(key, z["key"])
                    and z["blank"].shape == (n,)
                    and z["cuts"][[0, -1]].tolist() == [0, n]
                ):
                    return {k: z[k] for k in ("cuts", "blank", "texture", "pairs")}
        except Exception:
            pass
    info = scan(video, first, n, boxes, check)
    if save:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as stage:
            f = Path(stage) / path.name
            np.savez_compressed(f, key=key, **info)
            os.replace(f, path)
    return info


def recovery_shots(root, video, first, n, check):
    from .shot_detection import camera_shots

    try:
        info = cached(root, first, n, check)
    except (ValueError, OSError, cv2.error):
        info = None
    if info is None:
        return camera_shots(video, first, n, check)
    # Give the native solver all frames, even through a fade. No interpolation
    # across the edit. Export additionally invalidates unobservable blank frames.
    cuts = info["cuts"].tolist()
    return [dict(id=i, start=a, end=b) for i, (a, b) in enumerate(zip(cuts, cuts[1:]))], info["texture"]
