"""Optional local stylised-source adapters. Never change original video, frame numbers or lens."""

from pathlib import Path
import json
import numpy as np

MODES = ("live", "game", "anime")


def area(value):
    """Optional normalized, fixed search area in the untrimmed source frame."""
    if value is None or isinstance(value, str) and value.strip() in ("", "null"):
        return None
    try:
        if isinstance(value, str):
            value = json.loads(value)
        if not isinstance(value, (tuple, list)) or len(value) != 4:
            raise ValueError()
        if not all(type(x) in (float, int) for x in value):
            raise ValueError()
        a, b, c, d = (float(x) for x in value)
        if 0 <= a < c <= 1 and 0 <= b < d <= 1 and c - a >= 0.075 and d - b >= 0.12:
            return [round(x, 6) for x in (a, b, c, d)]
    except (ValueError, TypeError, OverflowError, RecursionError):
        pass
    raise ValueError("角色区域不完整，请重新框选全身及动作范围。")


def _ink(bgr):
    """Use a silhouette only on a nearly uniform background and a dominant, tall component."""
    import cv2

    h, w = bgr.shape[:2]
    scale = min(1.0, 640.0 / max(h, w))
    b = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    nh, nw = b.shape[:2]
    border = np.concatenate(
        [b[:2].reshape(-1, 3), b[-2:].reshape(-1, 3), b[:, :2].reshape(-1, 3), b[:, -2:].reshape(-1, 3)]
    )
    bg = np.median(border, axis=0)
    if np.mean(np.linalg.norm(border - bg, axis=1) < 28.0) < 0.79:
        return None
    mask = (np.linalg.norm(b.astype("f") - bg.astype("f"), axis=2) > 36.0).astype("uint8")
    k = max(3, round(min(nh, nw) * 0.012)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    for x, y, dx, dy, size in stats[1:count]:
        if dy < 0.26 * nh or dx < 0.035 * nw or size < 0.017 * nw * nh or not 0.10 < dx / dy < 1.9:
            continue
        if (dx > 0.93 * nw and dy > 0.93 * nh) or size < 0.13 * dx * dy:
            continue
        out.append((size, [x * w / nw, y * h / nh, (x + dx) * w / nw, (y + dy) * h / nh]))
    out.sort(reverse=True)
    return np.asarray([[*b, 0.36] for _, b in out[:4]], np.float32) if out else None


def detect(detector, bgr, mode, roi, nms=0.30, *, nearby=None):
    """Return full-frame XYXY to ByteTrack. No left/right assignment by screen position."""
    import cv2

    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = np.rint(np.asarray(roi or (0, 0, 1, 1)) * [w, h, w, h]).astype(int)
    image = np.ascontiguousarray(bgr[y0:y1, x0:x1])
    ih, iw = image.shape[:2]
    if min(ih, iw) < 12:
        return None
    lo = 0.11 if mode == "anime" else 0.16

    def filtered(pred):
        if pred is None or not len(pred):
            return None
        a = np.array(pred, dtype="f", copy=True).reshape(-1, 5)
        bw, bh = (a[:, 2:4] - a[:, :2]).T
        keep = (bh > max(20.0, ih * 0.115)) & (bw > max(7.0, iw * 0.023)) & (bw < bh * 2.65) & (a[:, 4] >= lo)
        if roi is None and mode == "game":
            # Portrait icons in HUD corners are not dance candidates.
            corner = ((a[:, 2] < iw * 0.23) | (a[:, 0] > iw * 0.77)) & (
                (a[:, 3] < ih * 0.3) | (a[:, 1] > ih * 0.7)
            )
            keep &= ~corner
        return a[keep] if keep.any() else None

    def lookup(img):
        extra = []
        pred = detector.run_human_detection(
            img,
            det_cat_id=0,
            bbox_thr=lo,
            nms_thr=nms,
            default_to_full_image=False,
            **({"nearby": extra} if nearby is not None else {}),
        )
        return filtered(pred), filtered(extra)

    a, alternative = lookup(image)
    if a is None or a[:, 4].max() < 0.27:
        # A second view with local contrast and less texture. Its pixel geometry is unchanged.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        view = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(6, 6)).apply(gray)
        other, additional = lookup(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR))
        if other is not None and (a is None or other[:, 4].max() > a[:, 4].max()):
            a, alternative = other, additional
    if mode == "anime" and (a is None or a[:, 4].max() < 0.21):
        ink = _ink(image)
        if ink is not None:
            a, alternative = ink, None
    if a is None:
        if roi is None or float(image.std(axis=(0, 1)).max()) < 3:
            return None
        # User-provided search area doubles as a fixed crop if all detections drop.
        return np.array([[x0, y0, x1, y1, 0.29]], dtype="f")
    if nearby is not None and alternative is not None:
        alternative = alternative[alternative[:, 4] >= 0.25]
        shape = (alternative[:, 2:4] - alternative[:, :2]) * (
            [0.038, 0.032] if mode == "anime" else [0.021, 0.015]
        )
        alternative[:, :2] = np.maximum(0, alternative[:, :2] - shape)
        alternative[:, 2:4] = np.minimum([iw, ih], alternative[:, 2:4] + shape)
        alternative[:, :4] += [x0, y0, x0, y0]
        alternative[:, 4] = np.maximum(alternative[:, 4], 0.20 + 0.6 * alternative[:, 4])
        nearby.extend(alternative)
    pad = (a[:, 2:4] - a[:, :2]) * ([0.038, 0.032] if mode == "anime" else [0.021, 0.015])
    a[:, :2] = np.maximum(0, a[:, :2] - pad)
    a[:, 2:4] = np.minimum([iw, ih], a[:, 2:4] + pad)
    a[:, :4] += np.array([x0, y0, x0, y0])
    # Low detector scores are useful to continue a track. Keep the relative ranking.
    a[:, 4] = np.maximum(a[:, 4], 0.20 + 0.6 * a[:, 4])
    a = a[(a[:, 2] > a[:, 0] + 5) & (a[:, 3] > a[:, 1] + 12)]
    return a if len(a) else None


def hold_mask(video, first, boxes, check=None):
    """Compare successive decoded images inside the same union crop, never moving crop coordinates."""
    import cv2

    n = len(boxes)
    result = np.zeros(n, bool)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return result
        if first and not cap.set(cv2.CAP_PROP_POS_FRAMES, int(first)):
            return result
        prev = None
        for i in range(n):
            if check is not None and i % 16 == 0:
                check()
            ok, bgr = cap.read()
            if not ok:
                break
            v = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = v.shape
            if prev is not None and prev.shape == v.shape and np.isfinite(boxes[i - 1 : i + 1]).all():
                a = np.maximum(np.floor(boxes[i - 1 : i + 1, :2].min(0)).astype(int), 0)
                b = np.minimum(np.ceil(boxes[i - 1 : i + 1, 2:].max(0)).astype(int), [w, h])
                if np.min(b - a) >= 18:
                    crop = (slice(a[1], b[1]), slice(a[0], b[0]))
                    p, q = [cv2.resize(x[crop], (128, 160), interpolation=cv2.INTER_AREA) for x in (prev, v)]
                    err = cv2.absdiff(p, q)
                    # Reject slow intentional motion as well as fades and camera moves.
                    result[i] = (
                        err.mean() < 0.46
                        and (err > 10).mean() < 0.0016
                        and (err > 35).sum() < 4
                        and p.std() > 4
                    )
            prev = v
    finally:
        cap.release()
    return result


def freeze(motion, held, ranges):
    """Use one observed pose per cel exposure and preserve all original frame indices."""
    source = np.asarray(motion["poses"])
    n = len(source)
    ids = np.arange(n)
    for a, b in ranges:
        if b <= a:
            continue
        bounds = np.r_[a, np.flatnonzero(~np.asarray(held[a + 1 : b], bool)) + a + 1, b]
        for start, end in zip(bounds, bounds[1:]):
            if end - start > 1:
                ids[start:end] = (start + end - 1) // 2
    return {
        k: (
            v[ids].copy()
            if k in ("poses", "Rh", "trans", "foot_contacts") and np.ndim(v) > 0 and len(v) == n
            else v
        )
        for k, v in motion.items()
    }


def processor_for_style(processor, mode, roi):
    """Adapt only the detection pass for this job, keeping the original model and tracker.

    A shallow view shares parameters, model buffers and device configuration.
    Its detector keeps the concrete type for the optional nearby-person pass.
    Do not replace methods on the long-lived processor used by other requests.
    """
    if mode == "live":
        return processor
    if mode not in MODES:
        raise ValueError("Unsupported capture style")
    from copy import copy

    original = processor.detector
    local = copy(processor)
    local.detector = copy(original)

    def styled(frame, *, nms_thr=0.3, nearby=None, **kwargs):
        return detect(original, frame, mode, roi, nms_thr, nearby=nearby)

    local.detector.run_human_detection = styled
    return local
