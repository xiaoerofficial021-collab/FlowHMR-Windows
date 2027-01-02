"""Confirm repeated *adjacent* shot backgrounds without merging shot geometry."""

from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from .background_refine31 import _mask
from .camera import project


def _score(left, right):
    A, ma, pts = left
    B, mb, _ = right
    if pts is None or len(pts) < 20:
        return
    h, w = A.shape
    q, s, e = cv2.calcOpticalFlowPyrLK(A, B, pts, None, winSize=(17, 17), maxLevel=2)
    if q is None:
        return
    back, t, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, winSize=(17, 17), maxLevel=2)
    ok = (
        s[:, 0].astype(bool)
        & t[:, 0].astype(bool)
        & (e[:, 0] < 16)
        & (np.linalg.norm(pts - back, axis=1) < 1.0)
        & (q >= 0).all(1)
        & (q < [w, h]).all(1)
    )
    idx = np.flatnonzero(ok)
    idx = idx[mb[q[idx, 1].astype(int), q[idx, 0].astype(int)] > 0]
    if len(idx) < 20:
        return
    p, q = pts[idx], q[idx]
    M, inl = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.5)
    if M is None:
        return
    keep = inl[:, 0].astype(bool)
    if keep.sum() < 20 or keep.mean() < 0.60:
        return
    p = p[keep]
    span = (np.percentile(p, 95, axis=0) - np.percentile(p, 5, axis=0)) / [w, h]
    if max(span) < 0.41 or np.prod(span) < 0.052:
        return
    z = np.linalg.norm(M[0, :2]) - 1
    theta = np.arctan2(M[1, 0], M[0, 0])
    pan = M @ np.array([w / 2, h / 2, 1]) - [w / 2, h / 2]
    if abs(z) > 0.065 or abs(theta) > 0.053 or np.linalg.norm(pan) > 0.085 * min(w, h):
        return
    common = (cv2.warpAffine(ma, M, (w, h)) > 128) & (mb > 0)
    if common.mean() < 0.065:
        return
    a = cv2.warpAffine(A, M, (w, h))[common].astype(float)
    b = B[common].astype(float)
    if min(a.std(), b.std()) < 16 or np.mean(abs(a - b)) > 17.5:
        return
    ncc = float(np.corrcoef(a, b)[0, 1])
    if ncc >= 0.78:
        return ncc


@lru_cache(maxsize=24)
def _scores(video, points_file, revision, first, n, pairs):
    # Cache only shot numbers and scores. A new source/observation file or a
    # changed valid frame range invalidates the entry.
    ids = np.unique([i for a, b, prev, take in pairs for i in prev + take])
    with np.load(points_file, allow_pickle=False) as d:
        if not np.array_equal(d["source_frames"], np.arange(n) + first):
            return ()
        points, k = d["points"][ids], d["K"][ids]
    if points.shape != (len(ids), 70, 3) or k.shape != (len(ids), 3, 3):
        return ()
    uv, _ = project(np.broadcast_to(np.eye(4), (len(ids), 4, 4)), k, points)
    cap = cv2.VideoCapture(str(video))
    samples = {}
    try:
        for i, xy in zip(ids, uv):
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(first + i)):
                continue
            ok, img = cap.read()
            if not ok:
                continue
            h, w = img.shape[:2]
            wh = np.maximum(1, np.rint(np.array([w, h]) * min(1.0, 600 / max(h, w))).astype(int))
            if min(wh) < 80:
                continue
            gray = cv2.cvtColor(cv2.resize(img, tuple(wh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            mask = _mask(*gray.shape, xy * wh / [w, h])
            pts = cv2.goodFeaturesToTrack(gray, 220, 0.003, 6, mask=mask)
            samples[i] = (gray, mask, pts[:, 0] if pts is not None else None)
    finally:
        cap.release()
    output = []
    for a, b, prev, take in pairs:
        matches = []
        for left in prev:
            for right in take:
                if left not in samples or right not in samples:
                    continue
                s = _score(samples[left], samples[right])
                if s is not None:
                    matches.append(s)
        # Require multiple distinct witnesses on both sides of the edit.
        if len(matches) >= 5 and np.median(matches) >= 0.82:
            output.append((a, b, float(np.median(matches))))
    return tuple(output)


def adjacent(root, cam, cuts, valid):
    """Only consider geometrically plausible neighbours; leave other labels intact."""
    if len(cuts) < 3:
        return {}
    pairs = []
    prev = None
    centers = cam.centers
    for a, b in zip(cuts, cuts[1:]):
        use = np.flatnonzero(valid[a:b]) + a
        if len(use) < 8:
            prev = None
            continue
        mid = use[len(use) // 2]
        selected = tuple(map(int, use[(np.array([0.23, 0.5, 0.78]) * (len(use) - 1)).astype(int)]))
        curr = (a, selected, cam.RT[mid, :3, :3], np.median(centers[use], axis=0), cam.K[mid, 1, 1])
        if prev is not None:
            deg = np.degrees(np.arccos(np.clip(((prev[2] * curr[2]).sum() - 1.0) * 0.5, -1.0, 1.0)))
            if (
                deg <= 16.0
                and np.linalg.norm(prev[3] - curr[3]) <= 0.68
                and abs(np.log(prev[4] / curr[4])) <= 0.18
            ):
                pairs.append((prev[0], a, prev[1], selected))
        prev = curr
    if not pairs or len(pairs) > 24:
        return {}
    try:
        src = Path(root) / "input"
        video = src / "input_30fps.mp4"
        paths = list(src.glob("*.observations.npz"))
        if len(paths) != 1:
            return {}
        revision = tuple(
            (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in (video, paths[0])
        )
        return {
            (a, b): s
            for a, b, s in _scores(video, paths[0], revision, cam.track_start, len(valid), tuple(pairs))
        }
    except (KeyError, ValueError, IndexError, TypeError, cv2.error, OSError, BadZipFile):
        return {}
