"""Isolated local CPU pass. Output contains no face mesh, crops, or identity."""

import os, sys
from pathlib import Path
import numpy as np
import cv2

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
if __package__:
    from .gaze29 import measure
else:
    from gaze29 import measure

SIZE = 320


def crop_parameters(expected, width, height, scale=1.0):
    # The two MHR eye anchors are ordered from the actor's right to left.
    if expected.shape != (2, 2) or not np.isfinite(expected).all():
        return None
    axis = expected[1] - expected[0]
    length = np.linalg.norm(axis)
    if not 16 <= length <= 0.76 * max(width, height) or axis[0] < -0.08 * length:
        return None
    if not ((expected >= [1, 1]) & (expected < [width - 1, height - 1])).all():
        return None
    center = expected.mean(axis=0).astype(float)
    span = 90.0 * scale
    m = cv2.getRotationMatrix2D(tuple(center), np.degrees(np.arctan2(axis[1], axis[0])), span / length)
    m[:, 2] += [SIZE / 2.0, 135.0] - center
    return m, expected @ m[:, :2].T + m[:, 2]


def match_face(faces, expected):
    span = np.linalg.norm(expected[1] - expected[0])
    if not np.isfinite(span) or span < 12:
        return
    rows = []
    for p in faces:
        if p.shape != (478, 3):
            continue
        centers = p[[[33, 133], [362, 263]], :2].mean(1)
        if not np.isfinite(centers).all():
            continue
        errors = np.linalg.norm(centers - expected, axis=1) / span
        dist = np.linalg.norm(centers[1] - centers[0]) / span
        if errors.max() > 0.48 or not 0.57 < dist < 1.60:
            continue
        rows.append((errors.mean(), p))
    rows.sort(key=lambda row: row[0])
    if not rows or (len(rows) > 1 and rows[1][0] - rows[0][0] < 0.15):
        return
    error, p = rows[0]
    x, y, w = measure(p)
    if w < 0.19:
        return
    xy = p[[468, 473], :2].copy()
    for i, (a, b, up, lo) in enumerate([(33, 133, 159, 145), (362, 263, 386, 374)]):
        if np.linalg.norm(p[up, :2] - p[lo, :2]) < 0.115 * np.linalg.norm(p[a, :2] - p[b, :2]):
            xy[i] = np.nan
    return np.array([x, y, w * min(1.0, 1.28 - error * 1.6)]), xy


def _cel_eye(img, cx, span):
    # Pick an upper lash first, then search *under it* for the rounded darker
    # or coloured iris. This avoids interpreting eyebrows as horizontal pupils.
    cy = 135
    half = int(0.467 * span)
    v = int(0.41 * span)
    x0, y0 = int(cx - half), cy - v
    patch = img[y0 : cy + v, x0 : int(cx + half)]
    if patch.size == 0:
        return
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if np.percentile(gray, 90) - np.percentile(gray, 3) < 45:
        return
    dark = gray < min(137.0, np.percentile(gray, 84) - 57.0)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype("uint8"), 8)
    best = None
    for i, (x, y, w, h, N) in enumerate(stats[1:], 1):
        if not 0.33 * span < w < 0.89 * span or h < 0.055 * span or N < 0.011 * span * span:
            continue
        center = x + (w - 1) * 0.5
        if abs(center - half) > 0.24 * span or not 0.055 * span < y < 0.53 * span:
            continue
        yy, xx = np.where(labels == i)
        upper = np.full(w, len(patch))
        np.minimum.at(upper, xx - x, yy)
        top = float(np.median(upper[w // 3 : 2 * w // 3 + 1]))
        edge = float(np.median(np.r_[upper[: max(1, w // 8)], upper[-max(1, w // 8) :]]))
        if edge - top < 0.045 * w:
            continue
        bottom = min(len(patch), int(top + 0.76 * w))
        left, right = int(x + 0.075 * w), int(x + 0.925 * w) + 1
        start = int(top + 0.125 * w)
        if bottom - start < 0.26 * w:
            continue
        area = patch[start:bottom, left:right]
        lum = gray[start:bottom, left:right].astype(float)
        b, g, r = area.astype(float).transpose(2, 0, 1)
        # Require actual contrast inside the aperture. Saturated blue/green
        # (including shaded anime irises) are often brighter than the lashes.
        lumLimit = min(169.0, np.percentile(gray, 85) - 54)
        mask = (lum < lumLimit) | ((np.maximum(b, g) - r > 12) & (lum < 211))
        mask = (mask & (lum > 5)).astype(np.uint8)
        _, _, blob, centroids = cv2.connectedComponentsWithStats(mask, 8)
        for j, (bx, by, bw, bh, count) in enumerate(blob[1:], 1):
            if not (0.15 * w < bw < 0.79 * w and 0.19 * w < bh < 0.76 * w):
                continue
            if min(bh, bw) < 0.45 * max(bw, bh) or count < 0.042 * w * w or count < 0.44 * bw * bh:
                continue
            u, z = centroids[j] + [left, start]
            dx = (u - center) / w
            iris_y = (z - top) / w
            if abs(dx) > 0.29 or not 0.176 < iris_y < 0.545:
                continue
            score = abs(center - half) / span + abs(w / span - 0.57) * 0.6 + abs(iris_y - 0.33) * 0.4
            if best is None or score < best[0]:
                best = (score, dx, 0.33 - iris_y, u + x0, z + y0, w)
    return best


def colored_eyes(img, span):
    pair = [_cel_eye(img, 160 + sign * span * 0.5, span) for sign in [-1, 1]]
    if any(v is None for v in pair):
        return
    data = np.asarray(pair)
    if (
        abs(data[0, 1] - data[1, 1]) > 0.18
        or abs(data[0, 2] - data[1, 2]) > 0.13
        or data[:, 5].min() < 0.62 * data[:, 5].max()
    ):
        return
    if abs(data[0, 4] - data[1, 4]) > 0.22 * span:
        return
    x, y = data[:, 1:3].mean(0)
    return np.array([x * 89.0, y * 84.0, 0.46]), data[:, 3:5].copy()


def _apertures(patch, span):
    # A flat shaded closed lid is a single thin curve. A plausible open eye
    # has a broader shaded region or a connected lash and iris underneath.
    for side in [-1, 1]:
        x0, x1 = (
            (max(0, int(160 - 1.70 * span)), 152) if side < 0 else (168, min(SIZE, int(160 + 1.70 * span)))
        )
        y0, y1 = int(135 - 0.46 * span), int(135 + 0.77 * span)
        piece = patch[y0:y1, x0:x1]
        g = cv2.cvtColor(piece, cv2.COLOR_BGR2GRAY)
        threshold = np.clip(np.percentile(g, 82) - 67.0, 90.0, 142.0)
        _, _, stats, _ = cv2.connectedComponentsWithStats((g < threshold).astype("uint8"), 8)
        choices = []
        for x, y, w, h, area in stats[1:]:
            if (
                not 0.28 * span < w < 1.12 * span
                or not 0.13 * span < h < 0.82 * span
                or area < 0.077 * span * w
                or h > 0.96 * w
                or x <= 0
                or x + w >= x1 - x0
                or y <= 0
            ):
                continue
            cx = x0 + x + w * 0.5
            if abs(cx - (160 + side * 0.67 * span)) > 0.58 * span:
                continue
            choices.append((x0 + x, y0 + y, w, h, area))
        yield sorted(choices, key=lambda candidate: -candidate[-1])


def anime_support(patch, span):
    return [bool(x) for x in _apertures(patch, span)]


def highlight_eyes(patch, span, bias=None):
    # Some illustrated eyes have a light tinted pupil inside a much darker
    # iris. Require a compact patch of colour surrounded by the iris, with
    # a separately observed upper lid. Neither a skin pixel nor white glint
    # alone can act as a pupil.
    hits = []
    uv = np.full((2, 2), np.nan)
    for side, regions in enumerate(_apertures(patch, span)):
        found = []
        for x, y, w, h, area in regions:
            top = y + int(w * 0.085)
            roi = patch[top : y + int(w * 0.68), x : x + w]
            b, g, r = roi.astype(float).transpose(2, 0, 1)
            mask = ((b - r > 9) & (g - r > 3) & (g > 83) & (r < 237)).astype("uint8")
            cnt, _, stats, centers = cv2.connectedComponentsWithStats(mask, 8)
            for j, (bx, by, bw, bh, pixels) in enumerate(stats[1:], 1):
                if (
                    not 0.07 * w <= bw <= 0.49 * w
                    or not 0.055 * w <= bh <= 0.40 * w
                    or min(bw, bh) < 0.35 * max(bw, bh)
                    or pixels < max(10, 0.0035 * w * w)
                    or pixels < 0.43 * bw * bh
                ):
                    continue
                u, v = centers[j] + [x, top]
                dx = (u - x) / w - 0.5
                dy = (v - y) / w
                if abs(dx) > 0.275 or not 0.13 < dy < 0.57:
                    continue
                # The iris should be significantly darker to either side.
                row = roi[max(0, by) : by + bh]
                if not row.size:
                    continue
                mid = row[:, bx : bx + bw].mean()
                left = row[:, max(0, bx - int(0.15 * w)) : bx]
                right = row[:, bx + bw : bx + bw + int(0.15 * w)]
                if min(left.size, right.size) == 0 or mid - min(left.mean(), right.mean()) < 13:
                    continue
                found.append((pixels, dx, dy - 0.31 * (h / w - 0.46), u, v))
        if found:
            _, dx, dy, u, v = max(found)
            hits.append((dx, dy))
            uv[side] = [u, v]
    if not hits:
        return
    if len(hits) == 2 and np.any(np.ptp(hits, axis=0) > [0.42, 0.19]):
        return
    if len(hits) == 2 and bias is not None:
        bias[0] = (hits[0][0] - hits[1][0]) * 33.0
    dx, dy = np.mean(hits, axis=0)
    return np.array([dx * 66.0, (0.305 - dy) * 37.0, 0.72 if len(hits) == 2 else 0.38]), uv


def sample(frame, guide, detector, style, bias=None):
    h, w = frame.shape[:2]
    base = crop_parameters(guide, w, h)
    if base is None:
        return
    match = None
    fallback = None
    support = None
    for zoom in (1.0, 0.77):
        m, pred = base if zoom == 1.0 else crop_parameters(guide, w, h, zoom)
        patch = cv2.warpAffine(frame, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR)
        if patch.std() < 7:
            break
        if style != "live" and zoom == 1.0:
            result = colored_eyes(patch, 90.0)
            if style == "anime":
                highlight = highlight_eyes(patch, 90.0, bias)
                support = anime_support(patch, 90.0)
                if highlight is not None:
                    val, uv = highlight
                    return val, cv2.transform(uv[None], cv2.invertAffineTransform(m))[0], 3
                if result is None and not any(support):
                    return
            if result is not None:
                val, uv = result
                fallback = (val, cv2.transform(uv[None], cv2.invertAffineTransform(m))[0], 2)
        out = detector.process(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
        raw = [
            np.array([(a.x, a.y, a.z) for a in face.landmark]) * SIZE
            for face in out.multi_face_landmarks or ()
        ]
        candidate = match_face(raw, pred)
        if candidate:
            val, uv = candidate
            if support is not None:
                uv[~np.array(support)] = np.nan
                if not any(support):
                    break
                # The human landmark model is less certain on drawn eyes.
                val[:2] *= 0.68
                val[2] *= 0.72 if all(support) else 0.55
                if abs(val[0]) > 15 or abs(val[1]) > 11:
                    break
            if val[2] >= 0.19:
                pts = cv2.transform(uv[None], cv2.invertAffineTransform(m))[0]
                match = (val, pts, 1)
                break
        if raw:
            break
    if not match:
        return fallback
    if fallback:
        val, pts, method = match
        gap = np.linalg.norm(fallback[0][:2] - val[:2])
        if gap <= 11:
            val[:2] = 0.7 * val[:2] + 0.3 * fallback[0][:2]
        elif gap > 21:
            return
    return match


def run(video, source, dest):
    from mediapipe.python.solutions.face_mesh import FaceMesh

    cv2.setNumThreads(1)
    with np.load(source, allow_pickle=False) as z:
        first = int(z["first"])
        guide = z["guide"]
        style = str(z["style"])
    n = len(guide)
    valid = np.isfinite(guide).all((1, 2))
    angles = np.zeros((n, 3), "f")
    points = np.full((n, 2, 2), np.nan, "f")
    method = np.zeros(n, "u1")
    bias = np.full(n, np.nan, "f")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("原片无法解码")
        if first > 0 and (not cap.set(cv2.CAP_PROP_POS_FRAMES, first) or abs(cap.get(1) - first) > 0.5):
            cap.release()
            cap = cv2.VideoCapture(str(video))
            for _ in range(first):
                if not cap.grab():
                    raise ValueError("原片起点超出范围")
        with FaceMesh(
            static_image_mode=True, max_num_faces=2, refine_landmarks=True, min_detection_confidence=0.34
        ) as detector:
            for i in range(n):
                if not cap.grab():
                    raise ValueError("原片帧数不足")
                if valid[i]:
                    ok, frame = cap.retrieve()
                    if not ok:
                        raise ValueError("原片画面无法读取")
                    res = sample(frame, guide[i], detector, style, bias[i : i + 1])
                    if res is not None:
                        val, xy, kind = res
                        bad = np.any((xy < 0) | (xy >= [frame.shape[1], frame.shape[0]]), axis=1)
                        xy[bad] = np.nan
                        if np.any(np.isfinite(xy).all(1)):
                            angles[i] = val
                            points[i] = xy
                            method[i] = kind
                if i % 6 == 0 or i == n - 1:
                    print("EYE", i + 1, flush=True)
    finally:
        cap.release()
    np.savez(dest, raw=angles, points=points, method=method, bias=bias)


if __name__ == "__main__":
    run(*sys.argv[2:])
