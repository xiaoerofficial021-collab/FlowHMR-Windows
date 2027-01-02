"""FlowHMR 2.8 local shot-aware gesture, forearm and head pass, run after torso composition."""

import numpy as np

if __package__:
    from .pose_math28 import (
        angle,
        blur,
        ease,
        short_returns,
        unit,
        mat,
        vec,
        tr,
        turn,
        runs,
        mean_rotation,
        clip_vec,
    )
    from . import finger_fit28 as fit
else:
    from pose_math28 import (
        angle,
        blur,
        ease,
        short_returns,
        unit,
        mat,
        vec,
        tr,
        turn,
        runs,
        mean_rotation,
        clip_vec,
    )
    import finger_fit28 as fit

SWITCHES = ("gesture_guard", "finger_art", "wrist_balance", "head_balance")
PALM_IDS = ((62, 49, 53, 57, 61), (41, 28, 32, 36, 40))
_CAM = np.diag([1.0, -1.0, -1.0])


def project(points, K):
    a = np.asarray(points, dtype=float) @ tr(np.asarray(K, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return a[..., :2] / np.where(a[..., 2:] > 0.05, a[..., 2:], np.nan)


def track_hands(boxes, ranges, visible, evidence):
    """Repair short bilateral crop-ID permutations before running HaMeR.
    Require strong agreement with independently indexed 3D wrists and palm roots.
    Never infer left/right from screen order or follow one wrist through a cut.
    """
    n = len(boxes)
    flip = np.zeros(n, bool)
    if evidence is None or np.shape(evidence[0]) != (n, 70, 3):
        return boxes, flip
    obs = project(*evidence)[:, np.array(PALM_IDS)]
    anchor = 0.36 * obs[:, :, 0] + 0.64 * obs[:, :, 1:].mean(2)
    b = np.asarray(boxes, float)
    center = (b[..., :2] + b[..., 2:]) * 0.5
    width = b[..., 2:] - b[..., :2]
    size = np.maximum(1.0, width.max(-1))
    norm = lambda v: np.linalg.norm(v, axis=-1)
    dist = norm(center - anchor) / size
    other = norm(center - anchor[:, ::-1]) / size
    sep = norm(anchor[:, 0] - anchor[:, 1]) / size.max(-1)
    finite = np.isfinite(b).all((1, 2)) & np.isfinite(anchor).all((1, 2)) & (width.min((1, 2)) >= 13.0)
    if visible is not None:
        finite &= np.asarray(visible, bool)
    direct = (dist < 0.72).all(1) & finite
    mutual = finite & (sep > 0.84) & ((dist > 0.79) & (other < 0.48) & (other < dist * 0.46)).all(1)
    for a, b in ranges or [(0, n)]:
        for i, j in runs(mutual[a:b]) + a:
            if j - i > 12:
                continue
            if i <= a or j >= b or not (direct[i - 1] and direct[j]):
                continue
            # Require continuity with both endpoints or a clearly lower track cost.
            delta = norm(np.diff(center[i - 1 : j + 1], axis=0))
            alt = center[i - 1 : j + 1].copy()
            alt[1:-1] = alt[1:-1, ::-1].copy()
            step = norm(np.diff(alt, axis=0))
            expected = np.maximum(size[i - 1 : j], size[i : j + 1])
            if (step / expected).max() < 1.15 and step[[0, -1]].sum() < 0.66 * delta[[0, -1]].sum():
                flip[i:j] = True
    if not flip.any():
        return boxes, flip
    out = boxes.copy()
    out[flip] = boxes[flip, ::-1]
    return out, flip


def signals(ev, n):
    vis = np.asarray(ev.get("visible", np.ones(n, bool)), bool)
    valid = np.asarray(ev.get("valid", np.tile(vis[:, None], (1, 2))), bool)
    scores = np.asarray(ev.get("reliability", np.full((n, 2), 0.87)), float)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, 1.0)
    weak = np.zeros((n, 2), bool)
    boxes = ev.get("boxes")
    risk = np.zeros(n, bool)
    if boxes is not None and np.shape(boxes) == (n, 2, 4):
        good = np.isfinite(boxes).all(-1)
        b = np.where(good[..., None], boxes, 0.0).astype(float)
        size = b[..., 2:] - b[..., :2]
        good &= size.min(2) > 10.0
        center = (b[..., 2:] + b[..., :2]) * 0.5
        sep = np.linalg.norm(center[:, 0] - center[:, 1], axis=1)
        risk = good.all(1) & (sep < 0.66 * size.max((1, 2)))
        weak |= ~good
        scores[~good] *= 0.05
        # A pair of near-identical crops has no reliable independent identities.
        scores[risk] *= 0.53
    has = np.zeros((n, 2), bool)
    aux = ev.get("aux")
    if aux is not None and np.shape(aux) == (n, 2, 21, 2):
        has = np.isfinite(aux).all((2, 3))
    guide = ev.get("guide") or {}
    if "confidence" in guide:
        has |= np.sum(guide["confidence"] > 0.63, axis=-1) >= 2
    scores = np.where(has & valid, np.maximum(scores, 0.77), scores)
    # HaMeR's measured mask excludes deliberate stride interpolation. Use its
    # accepted valid mask, not measured, or every other frame becomes a false gap.
    scores[~valid] *= 0.08
    scores[~vis] = 0.0
    return scores, weak | ~valid | (scores < 0.215), risk


def _bridge(series, bad, confidence):
    out = series.copy()
    for a, b in runs(bad):
        if not a or b == len(bad) or b - a > 9:
            continue
        if min(confidence[a - 1], confidence[b]) < 0.38:
            continue
        # Bounded SLERP with no overshoot. Recovered measured endpoint is exact.
        t = (np.arange(a, b) - a + 1.0) / (b - a + 1.0)
        out[a:b] = turn(series[a - 1], series[b], t[:, None])
    return out


def _orient(x, y):
    a = unit(x)
    b = unit(y - np.sum(y * a, -1, keepdims=True) * a)
    c = np.cross(a, b)
    return np.stack([a, b, c], axis=-1)


def _palm(points, k):
    if points is None:
        return None, None
    p = points[:, list(PALM_IDS[k])] @ _CAM
    across = p[:, 1] - p[:, 4]
    along = p[:, 1:].mean(1) - p[:, 0]
    good = (
        (np.linalg.norm(across, axis=1) > 0.024)
        & (np.linalg.norm(along, axis=1) > 0.032)
        & np.isfinite(p).all((1, 2))
    )
    basis = _orient(along, across)
    return np.where(good[:, None, None], basis, np.eye(3)), good


def _twist(r, axis):
    v = vec(r)
    half = 0.5 * np.linalg.norm(v, axis=-1)
    return np.degrees(2 * np.arctan2(np.sin(half) * (unit(v) @ axis), np.cos(half)))


def wrist_pass(r, rest, points, side, score):
    """Factor forearm twist into the elbow. The wrist centre and total hand orientation are invariant."""
    w = 20 + side
    e = w - 2
    axis = unit(rest[w] - rest[e])
    if np.linalg.norm(axis) < 0.999:
        return
    cue, ok = _palm(points, side)
    if ok is not None:
        ok &= score > 0.30
    old = r[:, w].copy()
    motion = short_returns(old, 36.0, cue, ok)
    # Suppress small unsupported reversals, without attenuating a sustained turn.
    if len(motion) > 2:
        target = turn(motion[:-2], motion[2:], 0.5)
        resid = angle(target, motion[1:-1])
        span = angle(motion[:-2], motion[2:])
        wgt = (
            0.45
            * ease((resid - 1.2) / 6.0)
            * (1 - ease((span - 2.0) / 12.0))
            * (1 - ease((resid - 15.0) / 10.0))
        )
        if cue is not None:
            seen = ok[:-2] & ok[1:-1] & ok[2:]
            wgt[seen & (angle(cue[1:-1], turn(cue[:-2], cue[2:], 0.5)) > 7.0)] = 0.0
        motion[1:-1] = turn(motion[1:-1], target, wgt)
    shaft = _twist(r[:, e], axis)
    twist = _twist(motion, axis)
    share = np.sign(twist) * np.minimum(31.0, np.maximum(abs(twist) - 18.0, 0.0) * 0.56)
    # Fade before ambiguous half-turns. Never move more twist into an already twisted elbow.
    share *= 1.0 - ease((abs(twist) - 110.0) / 55.0)
    share = blur(share, 1.24)
    share = np.clip(share, np.minimum(-82.0 - shaft, 0.0), np.maximum(82.0 - shaft, 0.0))
    t = mat(np.radians(share)[:, None] * axis)
    r[:, e] = r[:, e] @ t
    r[:, w] = tr(t) @ motion


def _head_reference(points, visible):
    if points is None:
        return None, None
    # A rigid coordinate frame from existing MHR70 points. No mouth, gaze,
    # expression parameters, extra face model, recognition or identity storage.
    p = points[:, :5] @ _CAM
    size = np.linalg.norm(p[:, 3] - p[:, 4], axis=-1)
    x = unit(p[:, 3] - p[:, 4])
    z0 = 0.58 * p[:, 0] + 0.21 * (p[:, 1] + p[:, 2]) - 0.5 * (p[:, 3] + p[:, 4])
    y = np.cross(z0, x)
    good = visible & np.isfinite(p).all((1, 2)) & (points[:, :5, 2].min(1) > 0.05)
    good &= (
        (size > 0.068)
        & (size < 0.32)
        & (np.linalg.norm(y, axis=-1) > 0.039)
        & (np.linalg.norm(y, axis=-1) < 0.215)
    )
    good &= np.sum((p[:, 1] - p[:, 2]) * x, axis=-1) > 0.022
    basis = _orient(p[:, 3] - p[:, 4], y)
    return np.where(good[:, None, None], basis, np.eye(3)), good


def head_pass(r, points, visible, static):
    neck, head = r[:, 12], r[:, 15]
    spine = r[:, 0] @ r[:, 3] @ r[:, 6] @ r[:, 9]
    target = spine @ neck @ head
    cue, ok = _head_reference(points, visible)
    if not static:
        cue, ok = None, None
    fixed = short_returns(target, 18.0, cue, ok)
    if len(fixed) > 2:
        middle = turn(fixed[:-2], fixed[2:], 0.5)
        speed = angle(fixed[:-2], fixed[2:]) * 0.5
        residual = angle(fixed[1:-1], middle)
        # Zero-phase only at small reversal noise. Leave deliberate fast head accents.
        w = 0.57 * (1.0 - ease((speed - 1.4) / 4.2)) * (1.0 - ease((residual - 4.5) / 6.0))
        fixed[1:-1] = turn(fixed[1:-1], middle, w)
    if cue is not None and ok.sum() >= 7:
        # Calibrate out the actor's default face geometry and static camera extrinsics.
        # Track changes only, downweight frames with a sudden jump in facial landmarks.
        idx = np.flatnonzero(ok)
        estimate = vec(tr(fixed) @ cue)
        bias = np.median(estimate[idx], axis=0)
        delta = vec(tr(fixed) @ (cue @ mat(-bias)))
        continuity = np.zeros(len(ok))
        continuity[1:] = angle(cue[1:], cue[:-1])
        support = ok.astype(float) * (1.0 - ease((np.degrees(np.linalg.norm(delta, axis=1)) - 12.0) / 18.0))
        support *= 1.0 - ease((continuity - 7.0) / 16.0)
        coverage = blur(support, 1.45)
        residual = blur(delta * support[:, None], 1.45) / np.maximum(0.15, coverage[:, None])
        # No assumption that a high speed turn is noise.
        speed = np.r_[0.0, angle(fixed[1:], fixed[:-1])]
        mix = 0.30 * ease((coverage - 0.32) / 0.46) * (1.0 - ease((speed - 4.0) / 11.0))
        fixed = fixed @ mat(blur(clip_vec(residual * mix[:, None], 3.3), 1.45))
    total = tr(spine) @ fixed
    # Redistribute an excessive head/neck split while preserving corrected world heading.
    preferred = mat(clip_vec(vec(total) * 0.40, 33.0))
    offset = vec(tr(neck) @ preferred)
    delta = np.degrees(np.linalg.norm(offset, axis=1))
    strength = 0.18 + 0.32 * ease((delta - 6.0) / 19.0)
    adjusted = neck @ mat(clip_vec(blur(strength[:, None] * offset, 1.05), 11.0))
    r[:, 12] = adjusted
    r[:, 15] = tr(adjusted) @ total


def _evidence(ev, a, b):
    return {
        k: (v[a:b] if isinstance(v, np.ndarray) and k not in ("hw",) else v)
        for k, v in ev.items()
        if k != "guide"
    }


def refine(motion, rest, ev, ranges, options, check=None):
    raw = np.asarray(motion["poses"])
    pose = raw.reshape(-1, 52, 3)
    n = len(pose)
    rest = np.asarray(rest, float)[:52]
    if not np.isfinite(pose).all() or rest.shape != (52, 3) or not np.isfinite(rest).all():
        raise ValueError("Missing valid SMPL-H motion or rest skeleton")
    scores, weak, risk = signals(ev, n)
    visible = np.asarray(ev.get("visible", np.ones(n, bool)), bool)
    before = mat(np.asarray(pose, dtype=float))
    result = before.copy()
    applied = np.zeros(n, bool)
    log = {
        "weak": weak,
        "scores": scores,
        "overlap": risk,
        "swap": np.asarray(ev.get("swap", np.zeros(n, bool))),
        "blocked": np.ones(n, bool),
        "bridge": np.zeros((n, 2), bool),
    }
    for a, b in ranges:
        if b <= a:
            continue
        if a < 0 or b > n or applied[a:b].any():
            raise ValueError("Overlapping motion ranges")
        if check:
            check()
        applied[a:b] = True
        r = result[a:b]
        span = _evidence(ev, a, b)
        pts = span.get("points")
        if options.get("head_balance", True):
            head_pass(r, pts, visible[a:b], options.get("static_camera", False))
        for k in (0, 1):
            if check:
                check()
            s = slice(22 + 15 * k, 37 + 15 * k)
            score = scores[a:b, k]
            if options.get("gesture_guard", True):
                prev = r[:, s].copy()
                r[:, s] = _bridge(prev, weak[a:b, k], score)
                log["bridge"][a:b, k] = angle(prev, r[:, s]).max(1) > 0.1
            if options.get("wrist_balance", True):
                wrist_pass(r, rest, pts, k, score)
            if options.get("finger_art", True):
                guide = {
                    key: x[a:b, k]
                    for key, x in (ev.get("guide") or {}).items()
                    if np.ndim(x) == 3 and len(x) == n
                }
                fit.articulate(r, rest, k, score, guide, span, options)
            if options.get("natural_fingers", True) and (
                options.get("finger_art", True) or log["bridge"][a:b, k].any()
            ):
                fit.enforce_hinges(r, rest, k, options)
    log["blocked"] = ~applied
    change = angle(before, result)
    which = change > 0.0001
    if not np.isfinite(result).all():
        raise ValueError("Non-finite refined pose")
    output = pose.copy()
    if which.any():
        output[which] = vec(result[which]).astype(raw.dtype)
    log["delta"] = change
    return dict(motion, poses=output.reshape(raw.shape)), log
