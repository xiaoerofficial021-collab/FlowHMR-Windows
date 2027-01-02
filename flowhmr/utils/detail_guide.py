# Modified by FlowHMR Detail 2.5 for windows-v0.5.1. See LICENSE.
"""Generic, local MediaPipe Hands cross-check for detected SAM hand boxes.

The caller runs the detector in a private CPU process. No character, video,
time windows, fixed frame rate or pose templates are used to infer fingers.
"""

from pathlib import Path
import sys
import numpy as np


def bend(p):
    """Unoriented PIP flexion in degrees. Order: index, middle, ring, little."""
    chain = p[5:].reshape(4, 4, 3)
    a = chain[:, 1] - chain[:, 0]
    b = chain[:, 2] - chain[:, 1]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))


def all_bends(p):
    """PIP x4, DIP x4 and thumb IP. No single-angle estimate of thumb opposition."""
    chain = p[5:].reshape(4, 4, 3)
    tri = np.concatenate((chain[:, 1:], p[None, 2:5]), axis=0)
    a, b = np.diff(tri, axis=1).transpose(1, 0, 2)
    distal = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a * b).sum(1)))
    return np.concatenate([bend(p), distal])


def candidates(detector, img, M, kind):
    import cv2

    ans = detector.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    scale = np.array([img.shape[1], img.shape[0], img.shape[1]])
    for pred, real in zip(ans.multi_hand_landmarks or (), ans.multi_hand_world_landmarks or ()):
        p = np.array([(v.x, v.y, v.z) for v in pred.landmark]) * scale
        w = np.array([(v.x, v.y, v.z) for v in real.landmark])
        if not (np.isfinite(p).all() and np.isfinite(w).all()):
            continue
        projected = all_bends(p)
        metric = all_bends(w)
        xy = p[:, :2] @ M[:, :2].T + M[:, 2]
        center = (xy.min(0) + xy.max(0)) * 0.5
        palm = xy[[0, 5, 9, 13, 17]].mean(0)
        up = xy[[5, 9, 13, 17]].mean(0) - xy[0]
        span = np.ptp(xy, axis=0).max()
        if span < 20 or np.linalg.norm(up) < max(6.0, 0.12 * span):
            continue
        yield (kind, xy, center, palm, span, up, 0.65 * metric + 0.35 * projected, abs(projected - metric))


def crop(img, model, center, side, angle, kind):
    import cv2

    # A single bounded affine warp avoids allocating a full-size border on partial boxes.
    dst = 352
    m = cv2.getRotationMatrix2D(tuple(center), angle, dst / side)
    m[:, 2] += dst * 0.5 - center
    patch = cv2.warpAffine(img, m, (dst, dst))
    return list(candidates(model, patch, cv2.invertAffineTransform(m), kind))


def match(rows, box, other, wh, limit=0.62):
    span = max(box[2:] - box[:2])
    center = 0.5 * (box[:2] + box[2:])
    best = {}
    for item in rows:
        kind, xy, c, palm, size, up, a, d = item
        if not 0.29 * span <= size <= 1.88 * span:
            continue
        dist = np.linalg.norm(0.56 * c + 0.44 * palm - center) / span
        if dist > limit:
            continue
        visible = ((xy >= 0) & (xy < wh)).all(1).mean()
        if visible < 0.82:
            continue
        if other is not None:
            r = max(other[2:] - other[:2])
            alt = np.linalg.norm(0.56 * c + 0.44 * palm - 0.5 * (other[2:] + other[:2])) / r
            if alt < dist + 0.10:
                continue
        if kind not in best or dist < best[kind][0]:
            best[kind] = (dist, item)
    return [x[1] for x in best.values()]


def consensus(rows, span, pixels=None):
    """One vote per scale. Never combine physically distinct palms in a crossing."""
    if not rows:
        return None
    palms = np.array([r[3] for r in rows])
    wrists = np.array([r[1][0] for r in rows])
    sep = lambda x: np.linalg.norm(x[None] - x[:, None], axis=2)
    D = (0.60 * sep(palms) + 0.4 * sep(wrists)) / span
    mask = D[(D < 0.26).sum(0).argmax()] < 0.26
    items = [r for r, ok in zip(rows, mask) if ok]
    if pixels is not None and len(items) >= 2:
        # Record the consensus of the same matched crops. This optional
        # preview channel must not influence the 3D hand estimates.
        points = np.stack([x[1] for x in items])
        centre = np.median(points, axis=0)
        agree = np.linalg.norm(points - centre, axis=2) <= max(3.0, 0.075 * span)
        if np.count_nonzero(agree.sum(0) >= 2) >= 17 and agree[:, 0].sum() >= 2:
            pixels[:] = centre
    bends = np.array([x[6] for x in items])
    m = np.median(bends, axis=0)
    dev = abs(bends - m)
    good = dev <= 19.0
    votes = good.sum(0)
    a = np.sum(good * bends, axis=0) / np.maximum(votes, 1)
    score = np.minimum(1, votes / 3.0) * (0.60 + 0.4 * good.mean(0))
    score /= 1 + (np.median(dev, axis=0) / 19.0) ** 2
    score /= 1 + (np.median([x[7] for x in items], axis=0) / 62.0) ** 2
    score *= np.where((votes < 2) | (a > 125), 0.0, 1.0)
    return a, score


def estimate(img, boxes, model, full, aligned=True, extended=False, pixels=None):
    import cv2

    height, width = img.shape[:2]
    wh = np.array([width, height])
    spans = np.max(boxes[:, 2:] - boxes[:, :2], axis=1)
    ok = np.isfinite(boxes).all(1) & ((boxes[:, 2:] - boxes[:, :2]).min(1) > 16) & (spans < max(wh) * 1.4)
    values = np.full((2, 9), np.nan, "f")
    conf = np.zeros((2, 9), "f")
    single = values.copy()

    def result():
        k = 9 if extended else 4
        return values[:, :k], conf[:, :k], single[:, :k]

    if not ok.any():
        return result()
    r = min(1.0, 1152.0 / max(wh))
    small = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else img
    wide = list(candidates(full, small, np.array([[1 / r, 0, 0], [0, 1 / r, 0]]), 0))
    for s in np.flatnonzero(ok):
        b = boxes[s].astype(float)
        other = boxes[1 - s] if ok[1 - s] else None
        c = (b[:2] + b[2:]) * 0.5
        span = spans[s]
        nearby = match(wide, b, other, wh)
        if nearby:
            single[s] = nearby[0][6]
        for label, factor in enumerate([1.60, 2.24], 1):
            nearby += match(crop(img, model, c, factor * span, 0.0, label), b, other, wh)
        if aligned and nearby:
            # Upright palm recovery uses current observations, not a gesture class.
            d = min(nearby, key=lambda x: np.linalg.norm(x[2] - c))
            deg = np.degrees(np.arctan2(d[5][1], d[5][0])) + 90.0
            center = 0.65 * d[2] + 0.35 * c
            nearby += match(crop(img, model, center, 1.93 * max(d[4], 0.72 * span), deg, 3), b, other, wh)
        xy_out = pixels[s] if pixels is not None else None
        a, q = consensus(nearby, span, xy_out) if nearby else (np.zeros(9), np.zeros(9))
        # A wrist box can drift down the forearm. For weak evidence, run a wider
        # search, then verify around the observed palm, never its screen side.
        # Keep earlier high-confidence joints and reject detached candidate clusters.
        if (q[:4] >= 0.52).sum() < 3 and span < 0.72 * min(wh):
            alt = match(crop(img, model, c, 2.96 * span, 0.0, 4), b, other, wh, 0.80)
            seeds = nearby or alt or match(wide, b, other, wh, 0.80)
            if seeds:
                seed = min(seeds, key=lambda x: np.linalg.norm(x[2] - c))
                center = seed[2]
                axis = np.degrees(np.arctan2(seed[5][1], seed[5][0])) + 90.0
                rescue = list(nearby) + alt
                for k, (scale, angle) in enumerate([(1.67, 0.0), (2.35, axis - 22.0)], 5):
                    extra = crop(img, model, center, scale * seed[4], angle, k)
                    rescue += match(extra, b, other, wh, 0.80)
                if rescue:
                    revised, trust = consensus(rescue, span, xy_out)
                    if np.linalg.norm(seed[2] - c) > 0.62 * span:
                        trust *= 0.78
                    choose = (q < 0.52) & (trust > q)
                    a = np.where(choose, revised, a)
                    q = np.where(choose, trust, q)
        conf[s] = q
        values[s] = np.where(q > 0, a, np.nan)
    return result()


def analyze(video, source, start, dest, progress=None):
    import cv2
    from mediapipe.python.solutions.hands import Hands

    cv2.setNumThreads(1)
    boxes = np.load(source, allow_pickle=False)
    n = len(boxes)
    if boxes.shape != (n, 2, 4) or start < 0 or n < 1:
        raise ValueError("invalid box stream")
    vals = np.full((n, 2, 9), np.nan, "f")
    score = np.zeros_like(vals)
    base = vals.copy()
    xy = np.full((n, 2, 21, 2), np.nan, dtype="f")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("video not available")
        if start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            for _ in range(start):
                if not cap.grab():
                    raise ValueError("invalid start")
        with (
            Hands(
                static_image_mode=True, model_complexity=1, max_num_hands=2, min_detection_confidence=0.32
            ) as local,
            Hands(
                static_image_mode=True, model_complexity=1, max_num_hands=2, min_detection_confidence=0.45
            ) as full,
        ):
            for t, frame in enumerate(boxes):
                ok, img = cap.read()
                if not ok:
                    raise ValueError("incomplete stream")
                vals[t], score[t], base[t] = estimate(img, frame, local, full, extended=True, pixels=xy[t])
                if progress is not None and (t % 8 == 0 or t == n - 1):
                    progress(t + 1)
        np.savez(
            dest,
            angles=vals[:, :, :4],
            confidence=score[:, :, :4],
            single=base[:, :, :4],
            distal=vals[:, :, 4:],
            distal_confidence=score[:, :, 4:],
            hand_xy=xy,
        )
    finally:
        cap.release()


if __name__ == "__main__":

    def publish(n):
        print("FRAME", n, flush=True)

    if len(sys.argv) != 6:
        raise SystemExit(2)
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    analyze(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], publish)
