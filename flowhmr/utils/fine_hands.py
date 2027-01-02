# Modified by FlowHMR Detail 2.5 for windows-v0.5.1. See LICENSE.
"""Optional finger refinement for FlowHMR-Windows 0.5.1, 30 Hz.
Input/output rotations are LOCAL. HaMeR writes the fingers. Optional ROM checks include the wrists.
All quality values are heuristics and are not detector probabilities.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def ramp(x):
    z = np.clip(x, 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def ang(a, b):
    return np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0.0, 1.0)))


def norm(q):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-10)


def mix(a, b, w):
    # nlerp on one hemisphere. Avoid sign flips when going through 180 degrees.
    n = np.where((a * b).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    w = np.asarray(w)[..., None]
    return norm(a * (1.0 - w) + b * (w * n))


def fuse_views(views):
    """Robust chordal average of independent crops, per joint. First crop is nominal."""
    views = np.asarray(views, dtype=np.float64)
    shape = views.shape
    if views.ndim != 5 or shape[2:] != (15, 3, 3) or len(views) not in (1, 3):
        raise ValueError("HaMeR crop shape")
    ok = np.isfinite(views).all(axis=(-2, -1))
    safe = np.where(ok[..., None, None], views, np.eye(3))
    ok &= (np.linalg.det(safe) > 0.5) & (np.abs(safe).max(axis=(-2, -1)) < 1.2)
    safe[~ok] = np.eye(3)
    qs = Rotation.from_matrix(safe.reshape(-1, 3, 3)).as_quat().reshape(shape[:3] + (4,))
    if len(views) == 1:
        return safe[0], ok[0].astype(np.float32)
    d = ang(qs[:, None], qs[None, :])
    # A single crop may include the other hand. Use the closest agreeing pair.
    pair = ok[:, None] & ok[None, :] & (~np.eye(3, dtype=bool))[:, :, None, None]
    nearest = np.min(np.where(pair, d, 360.0), axis=1)
    w = ok * (0.012 + 1 / (1 + (nearest / 16.0) ** 4)) * np.array([1.35, 1, 0.95])[:, None, None]
    ref = np.take_along_axis(qs, w.argmax(0)[None, ..., None], axis=0)[0]
    signed = np.where((qs * ref).sum(-1, keepdims=True) < 0, -qs, qs)
    q = norm((signed * w[..., None]).sum(0))
    q[~ok.any(0)] = [0, 0, 0, 1]
    quality = 1.0 - 0.96 * ramp((nearest.min(0) - 8.0) / 34.0)
    quality[ok.sum(0) == 1] = 0.40
    quality[~ok.any(0)] = 0.0
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(shape[1:]), quality.astype("f")


def split_at_shots(n, ranges):
    return sorted({0, n} | {int(x) for span in ranges for x in span if 0 < int(x) < n})


def correct_detours(boxes, ranges=(), visible=None):
    """Re-crop a one-frame bilateral ID permutation. Never sort by screen side.

    Require two consistent frames either side, separated tracks, size agreement,
    and a strong simultaneous match to the opposite track. No missing-box guesses.
    """
    n = len(boxes)
    edges = split_at_shots(n, ranges)
    out = boxes.copy()
    fixed = np.zeros(n, bool)
    for a, b in zip(edges, edges[1:]):
        if b - a < 5:
            continue
        B = np.asarray(boxes[a:b], float)
        ok = np.isfinite(B).all((1, 2))
        B = np.where(ok[:, None, None], B, 0.0)
        size = B[..., 2:] - B[..., :2]
        ok &= size.min((1, 2)) >= 18.0
        if np.shape(visible) == (n,):
            ok &= np.asarray(visible, bool)[a:b]
        length = lambda x: np.linalg.norm(x, axis=-1)
        c = (B[..., :2] + B[..., 2:]) * 0.5
        span = np.maximum(1.0, size.max(-1))
        ok &= length(c[:, 0] - c[:, 1]) > 1.30 * span.max(1)
        allow = np.logical_and.reduce([ok[j : j + len(B) - 4] for j in range(5)])
        midpoint = (c[1:-3] + c[3:-1]) * 0.5
        predicted = (size[1:-3] + size[3:-1]) * 0.5
        scale = np.maximum(1.0, predicted.max(-1))
        err = length(c[2:-2, ::-1] - midpoint) / scale
        direct = length(c[2:-2] - midpoint) / scale
        ratio = size[2:-2, ::-1] / np.maximum(1.0, predicted)
        plausible = (
            (err < 0.22)
            & (direct > 1.15)
            & (length(c[1:-3] - c[3:-1]) < 0.62 * scale)
            & (length(c[:-4] - c[1:-3]) < 0.48 * scale)
            & (length(c[3:-1] - c[4:]) < 0.48 * scale)
            & (ratio.min(2) > 0.72)
            & (ratio.max(2) < 1.36)
        )
        fixed[a + 2 : b - 2] = allow & plausible.all(1)
    out[fixed] = boxes[fixed, ::-1]
    return out, int(fixed.sum())


def box_score(boxes, width, height, preset):
    """Per-side resolution, clipping, possible crossing or one-frame tracking detour."""
    box = np.nan_to_num(np.asarray(boxes, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = box[..., :2], box[..., 2:]
    size = np.maximum(0.0, hi - lo)
    area = np.maximum(1.0, size.prod(-1))
    visible = np.maximum(0.0, np.minimum(hi, [width, height]) - np.maximum(lo, 0.0)).prod(-1) / area
    size_score = ramp((size.min(-1) - 6.0) / 24.0)
    score = ramp((visible - 0.22) / 0.58) * size_score
    if preset == "off":
        return score
    shared = np.maximum(0.0, hi.min(1) - lo.max(1)).prod(-1)
    overlap = shared / np.maximum(1.0, area.sum(1) - shared)
    cover = np.maximum(overlap[:, None], shared[:, None] / area)
    penalty = {"strong": 0.96, "standard": 0.72}.get(preset, 0.88)
    score *= 1 - penalty * ramp((cover - 0.18) / 0.63)
    cen = 0.5 * (lo + hi)
    if len(cen) > 2:

        def length(x):
            return np.linalg.norm(x, axis=-1)

        # No persistent handedness swaps: suppress a suspect detour instead.
        midpoint = 0.5 * (cen[:-2] + cen[2:])
        residual = length(cen[1:-1] - midpoint)
        span = np.maximum(12.0, 0.5 * (np.sqrt(area[:-2]) + np.sqrt(area[2:])))
        reverse = length(cen[1:-1, ::-1] - midpoint)
        continuity = length(cen[:-2] - cen[2:]) / span
        edge = (size[:-2].min(-1) > 5) & (size[2:].min(-1) > 5)
        detour = ramp((residual / span - 0.32) / 0.70) * (1 - ramp((continuity - 0.45) / 1.5))
        swap = (reverse < 0.40 * residual) & (residual > 0.60 * span) & (continuity < 1.25)
        score[1:-1] *= np.where(edge, 1.0 - np.maximum(detour * 0.85, swap * 0.96), 1.0)
    return np.clip(score, 0.0, 1.0)


def from6(x):
    """Interleaved first two columns, as in flowhmr/core/math/geometry.py."""
    cols = np.asarray(x, dtype=float).reshape(x.shape[:-1] + (3, 2))
    a = norm(cols[..., 0])
    b = norm(cols[..., 1] - a * (a * cols[..., 1]).sum(-1, keepdims=True))
    R = np.stack([a, b, np.cross(a, b)], axis=-1)
    if not np.all(np.linalg.det(R) > 0.99):
        raise ValueError("invalid original rotation")
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(x.shape[:-1] + (4,))


def temporal(q, quality, used, strength):
    """Isolated angular reversals are different from sustained fast articulation."""
    if len(q) < 3 or strength <= 0:
        return q.copy()
    limit = min(1.0, strength / 12.0)
    prev, cur, nxt = q[:-2], q[1:-1], q[2:]
    d1, d2, d3 = ang(prev, cur), ang(cur, nxt), ang(prev, nxt)
    support = (used[:-2] & used[1:-1] & used[2:])[:, None]
    trust = np.minimum(quality[:-2], quality[2:])
    # Prefer the high frequency observation on a coherent edge. A rapid return
    # to the previous pose with two agreeing neighbours is a likely spike.
    spike = ramp((np.minimum(d1, d2) - 18.0) / 23.0) * (1 - ramp((d3 - 5.0) / 14.0))
    small = 1 - ramp((np.maximum(d1, d2) - 3.0) / 12.0)
    noise = (0.62 * small + 0.035) * (1.0 - np.exp(-strength / 9.0))
    w = np.maximum(noise, spike * 0.96 * limit)
    w = np.maximum(w, (1.0 - quality[1:-1]) * 0.74 * limit * (1.0 - ramp(d3 / 32.0)))
    out = q.copy()
    out[1:-1] = mix(cur, mix(prev, nxt, 0.5), w * support * ramp(trust / 0.75))
    return out


def enhance(base6, rotations, valid, sampled, quality, strength, preset="auto", trust=None):
    """Return rotations and a frame mask for the existing merge_fingers.

    Skipped stride samples are reconstructed only INSIDE short continuously valid
    runs. Missing boxes, failed samples and unanchored edges keep the base action.
    """
    n = len(rotations)
    if (
        base6.shape != (n, 2, 15, 6)
        or rotations.shape != (n, 2, 15, 3, 3)
        or valid.shape != (n, 2)
        or sampled.shape != (n, 2)
        or quality.shape != (n, 2, 15)
    ):
        raise ValueError("fine_hands shape mismatch")
    result = np.broadcast_to(np.eye(3, dtype="f"), rotations.shape).copy()
    write = np.zeros((n, 2), bool)
    quality = np.clip(np.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    for side in range(2):
        observed = valid[:, side] & sampled[:, side]
        if not observed.any():
            continue
        native = from6(base6[:, side])
        q = native.copy()
        q[observed] = (
            Rotation.from_matrix(rotations[observed, side].reshape(-1, 3, 3)).as_quat().reshape(-1, 15, 4)
        )
        confidence = quality[:, side].copy()
        if preset == "strong":
            confidence **= 1.35
        q = temporal(q, confidence, observed, float(strength))
        # A held gesture may flicker in one or two weak crops. Bridge only
        # the affected joints if reliable observations on both sides agree.
        if strength > 0 and preset != "off":
            for gap in (2, 3):
                if n <= gap:
                    continue
                mask = np.logical_and.reduce([observed[j : j + n - gap] for j in range(gap + 1)])
                anchored = (confidence[:-gap] > 0.80) & (confidence[gap:] > 0.80)
                weak = np.logical_and.reduce([confidence[j : j + n - gap] < 0.36 for j in range(1, gap)])
                stable = ang(q[:-gap], q[gap:]) < 12.0
                t, j = np.where(anchored & weak & stable & mask[:, None])
                if trust is not None:
                    keep = np.logical_and.reduce([trust[t + k, side] > 0.10 for k in range(1, gap)])
                    t, j = t[keep], j[keep]
                for k in range(1, gap):
                    q[t + k, j] = mix(q[t, j], q[t + gap, j], k / gap)
                    confidence[t + k, j] = 0.74
        # Confidence-aware transitions around genuine gaps, not around stride skips.
        wt = confidence * observed[:, None]
        if n >= 2:
            wt[1:] *= np.where(~valid[:-1, side, None], 0.65, 1.0)
            wt[:-1] *= np.where(~valid[1:, side, None], 0.65, 1.0)
        ids = np.flatnonzero(observed)
        for gap in (2, 3, 4):
            left = ids[:-1][np.diff(ids) == gap]
            for k in range(1, gap):
                left = left[valid[left + k, side]]
            if not len(left):
                continue
            for k in range(1, gap):
                q[left + k] = mix(q[left], q[left + gap], k / gap)
                wt[left + k] = np.minimum(wt[left], wt[left + gap])
                if trust is not None:
                    wt[left + k] = np.minimum(wt[left + k], trust[left + k, side, None])
        wt[wt < 0.075] = 0.0
        chosen = valid[:, side] & (wt.max(1) > 0)
        if chosen.any():
            merged = mix(native[chosen], q[chosen], wt[chosen])
            result[chosen, side] = Rotation.from_quat(merged.reshape(-1, 4)).as_matrix().reshape(-1, 15, 3, 3)
            write[:, side] = chosen
    return result, write


def in_context(
    base,
    boxes,
    rotations,
    valid,
    sampled,
    quality,
    wh,
    strength,
    preset,
    ranges=(),
    visible=None,
    evidence=None,
):
    """Keep independently tracked shots separate, and check wrist/face consistency."""
    n = len(base)
    boundaries = split_at_shots(n, ranges)
    trust = np.ones((n, 2), float)
    for a, b in zip(boundaries, boundaries[1:]):
        trust[a:b] = box_score(boxes[a:b], *wh, preset)
    valid = valid.copy()
    if visible is not None and np.shape(visible) == (n,):
        valid &= np.asarray(visible, bool)[:, None]
    if evidence is not None and preset != "off":
        points, K = evidence
        if np.shape(points) == (n, 70, 3) and np.shape(K) in ((n, 3, 3), (3, 3)):
            # MHR70 left/right wrist, nose, ears. Disagreement only lowers
            # trust; this cannot assign hidden fingers to a different person.
            xyz = np.asarray(points, dtype=float)[:, [62, 41, 0, 3, 4]]
            K = np.broadcast_to(K, (n, 3, 3))
            with np.errstate(invalid="ignore", divide="ignore"):
                project = xyz @ K.swapaxes(1, 2)
                uv = project[..., :2] / project[..., 2:]
                good = (xyz[..., 2] > 0.05) & np.isfinite(uv).all(-1)
                cen = (boxes[..., :2] + boxes[..., 2:]) * 0.5
                span = np.maximum(1.0, np.max(boxes[..., 2:] - boxes[..., :2], axis=-1))
                dist = np.linalg.norm(uv[:, :2] - cen, axis=-1) / span
                other = np.linalg.norm(uv[:, :2][:, ::-1] - cen, axis=-1) / span
                mismatch = (
                    good[:, :2].all(1)[:, None] & (dist > 1.10) & (other < 0.55) & (other < dist * 0.46)
                )
                trust[mismatch] *= 0.10
                # Only when hand projects onto the face AND is *behind* it.
                # A visible hand held in front of the face gets no such penalty.
                head = np.linalg.norm(uv[:, 3] - uv[:, 4], axis=1)
                near = np.linalg.norm(cen - uv[:, 2:3], axis=-1) < np.maximum(
                    0.43 * head[:, None], 0.32 * span
                )
                behind = (xyz[:, :2, 2] - xyz[:, 2:3, 2]) > 0.15
                hidden = near & behind & good[:, 2:].all(1)[:, None] & good[:, :2]
                trust[hidden] *= 0.25
    output = rotations.copy()
    used = np.zeros_like(valid)
    for a, b in zip(boundaries, boundaries[1:]):
        output[a:b], used[a:b] = enhance(
            base[a:b],
            rotations[a:b],
            valid[a:b],
            sampled[a:b],
            quality[a:b] * trust[a:b, :, None],
            strength,
            preset,
            trust[a:b],
        )
    return output, used, trust


# PIP joints in HaMeR/SMPL-H order: index, middle, ring, little.
PIP = (1, 4, 10, 7)


def guided_views(views, rotations, quality, reference, confidence):
    """Use actual image measurements to arbitrate disagreement, not as global axes.
    Changes are limited to PIP joints, on an existing predicted bend axis.
    Rotation magnitudes and visual bend angles have different neutral zeros:
    leave a tolerance, downweight borderline evidence and cap the update.
    """
    views = np.asarray(views, dtype=float)
    corrected = rotations.copy()
    scores = quality.copy()
    if len(views) != 3:
        return corrected, scores
    valid = np.isfinite(views).all((-1, -2))
    clean = np.where(valid[..., None, None], views, np.eye(3))
    valid &= (np.linalg.det(clean) > 0.5) & (abs(clean).max((-1, -2)) < 1.2)
    for n, k in np.argwhere(np.isfinite(reference) & np.isfinite(confidence) & (confidence >= 0.52)):
        j = PIP[k]
        target = float(reference[n, k])
        strength = float(np.clip((confidence[n, k] - 0.46) / 0.40, 0.0, 1.0))
        if not 0 <= target <= 119 or valid[:, n, j].sum() < 2:
            continue
        current = Rotation.from_matrix(rotations[n, j]).as_rotvec()
        magnitude = np.rad2deg(np.linalg.norm(current))
        mismatch = abs(target - magnitude)
        if mismatch < 10 or magnitude > 145:
            continue
        opts = Rotation.from_matrix(clean[valid[:, n, j], n, j]).as_rotvec()
        lengths = np.rad2deg(np.linalg.norm(opts, axis=1))
        diff = abs(lengths - target)
        best = int(np.argmin(diff))
        aim = opts[best].copy()
        # Do not switch to a strongly opposed axis or strengthen a weak arbitrary direction.
        if np.dot(aim, current) < 0 and min(magnitude, lengths[best]) > 12:
            continue
        if diff[best] + 6 < mismatch and diff[best] < 24:
            # Respect the closest HaMeR crop. Dampen discontinuous changes of local axis.
            delta = (Rotation.from_rotvec(current).inv() * Rotation.from_rotvec(aim)).as_rotvec()
            turn = np.rad2deg(np.linalg.norm(delta))
            if turn > 100:
                continue
            mixin = strength * min(0.80, 32.0 / max(turn, 1.0))
            corrected[n, j] = (
                Rotation.from_rotvec(current) * Rotation.from_rotvec(delta * mixin)
            ).as_matrix()
            scores[n, j] = max(scores[n, j], 0.72 * strength)
        elif magnitude >= 8 and mismatch < 80 and strength > 0.38:
            # Scale the existing rotation along its own axis only. Never guess one from a fist label.
            correction = strength * np.clip((target - magnitude) * 0.32, -13.0, 13.0)
            corrected[n, j] = Rotation.from_rotvec(current * (1.0 + correction / magnitude)).as_matrix()
    return corrected, scores


# Additional observations: DIP in index/middle/ring/little order and thumb IP.
END = (2, 5, 11, 8, 14)


def supported_observations(a, q, ranges=(), minimum=0.52):
    """A single view or one isolated reading cannot overrule the primary tracker.
    No extrapolation into occlusion. Respect cuts, including scene-local starts.
    """
    a = np.asarray(a, dtype=float)
    q = np.asarray(q, dtype=float)
    valid = np.isfinite(a) & np.isfinite(q) & (q >= minimum) & (a >= 0) & (a <= 120)
    clean = np.where(valid, a, 0.0)
    den = valid.astype(float) * 2.0
    num = clean * 2.0
    supported = np.zeros_like(valid)
    edges = split_at_shots(len(a), ranges)
    for l, r in zip(edges, edges[1:]):
        if r - l < 2:
            continue
        left, right = slice(l, r - 1), slice(l + 1, r)
        gap = abs(clean[left] - clean[right])
        both = valid[left] & valid[right]
        w = both * ramp((27.0 - gap) / 18.0)
        for i, j in ((left, right), (right, left)):
            supported[i] |= both & (gap <= 24)
            den[i] += w
            num[i] += w * clean[j]
    return np.where(supported, num / np.maximum(den, 1.0), np.nan), np.where(supported, q, 0.0)


def prepare_guidance(source, dest, ranges, visible=None):
    with np.load(source, allow_pickle=False) as data:
        output = dict(data)
    for k, c, min_score in [("angles", "confidence", 0.52), ("distal", "distal_confidence", 0.65)]:
        if k not in output:
            continue
        score = output[c].copy()
        if visible is not None and np.shape(visible) == score.shape[:1]:
            score[~np.asarray(visible, bool)] = 0
        a, w = supported_observations(output[k], score, ranges, min_score)
        output[k] = a.astype("f")
        output[c] = w.astype("f")
    np.savez(dest, **output)


def guide_ends(views, rotations, quality, reference, confidence, tip, tip_conf):
    """Vote for native end-joint rotations and put a strict bound on the change.
    Thumb IP is a separate decision. Its base and opposition stay untouched.
    """
    if len(views) != 3:
        return rotations, quality
    views = np.asarray(views, dtype=float)
    corrected = rotations.copy()
    scores = quality.copy()
    for n, k in np.argwhere(np.isfinite(tip) & np.isfinite(tip_conf) & (tip_conf >= 0.65)):
        thumb = k == 4
        target = float(tip[n, k])
        if target > 100 or target < 0 or (thumb and tip_conf[n, k] < 0.82):
            continue
        if not thumb and not (np.isfinite(reference[n, k]) and confidence[n, k] >= 0.52):
            continue
        j = END[k]
        opts = views[:, n, j]
        opts = opts[np.isfinite(opts).all((-1, -2))]
        opts = opts[(np.linalg.det(opts) > 0.5) & (abs(opts).max((-1, -2)) < 1.2)]
        if len(opts) < 2 or quality[n, j] < 0.05:
            continue
        curr = Rotation.from_matrix(rotations[n, j])
        mag = np.rad2deg(curr.magnitude())
        if mag > 140 or abs(mag - target) < (18 if thumb else 11):
            continue
        # A visual bend is not the signed angle of the rig. Use same-axis
        # rotations only and leave a dead zone for small differences.
        rs = Rotation.from_matrix(opts)
        degrees = np.rad2deg(rs.magnitude())
        diff = abs(degrees - target)
        idx = int(np.argmin(diff))
        v, w = curr.as_rotvec(), rs[idx].as_rotvec()
        if np.dot(v, w) < 0 and min(mag, degrees[idx]) > 10:
            continue
        trust = ramp((tip_conf[n, k] - 0.56) / 0.38)
        if diff[idx] + 7 < abs(mag - target) and diff[idx] < 19:
            delta = (curr.inv() * rs[idx]).as_rotvec()
            turn = np.rad2deg(np.linalg.norm(delta))
            if turn > 70 or (thumb and turn > 32):
                continue
            blend = trust * min(0.62, (8.0 if thumb else 17.0) / max(1.0, turn))
            corrected[n, j] = (curr * Rotation.from_rotvec(delta * blend)).as_matrix()
        elif not thumb and mag >= 10 and abs(mag - target) < 86 and trust > 0.23:
            correction = trust * np.clip((target - mag) * 0.26, -10.0, 9.0)
            corrected[n, j] = Rotation.from_rotvec(v * (1.0 + correction / mag)).as_matrix()
    return corrected, scores


# Detail 2.5. Range checks on parent-relative rotations, after recognition.
# Degrees are animation tolerances, not clinical limits.
def _rom_unit(x):
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length < 1.0e-8:
        raise ValueError("骨骼方向无效")
    return x / length


def _rom_rot(axis, degrees):
    return Rotation.from_rotvec(np.radians(degrees)[:, None] * axis).as_matrix()


def _rom_check(R, u, palm, across, wrist, lo, hi, left, right):
    # u follows the forearm or phalanx. v points palmwards, h is the
    # flexion hinge. These axes move with the parent, not with the camera.
    h = _rom_unit(np.cross(u, palm))
    v = np.cross(h, u)
    if wrist:
        sign = np.sign(h @ across)
        if abs(h @ across) < 0.4:
            raise ValueError("无法区分尺偏和桡偏")
        if sign < 0:
            left, right = -right, -left
    # Wrist: R = roll(u) @ spread(-v) @ bend(h). Invert to factor out
    # roll before measuring wrist flexion/deviation. Digits: roll last.
    direction = (R.transpose(0, 2, 1) if wrist else R) @ u
    a = -1.0 if wrist else 1.0
    x, y = direction @ u, a * (direction @ v)
    b = np.degrees(np.arctan2(y, x))
    # At the pole the flexion component is unobservable.
    b[np.hypot(x, y) < 1.0e-7] = 0.0
    lat = np.degrees(np.arcsin(np.clip(a * (direction @ h), -1.0, 1.0)))
    bend = np.clip(b, lo, hi)
    side = np.clip(lat, left, right)
    # Do not touch a valid axis, including a floating-point boundary,
    # even when the other component of the same joint has to change.
    hitb = np.abs(bend - b) > 1.0e-4
    hits = np.abs(side - lat) > 1.0e-4
    bend[~hitb] = b[~hitb]
    side[~hits] = lat[~hits]
    ids = np.flatnonzero(hitb | hits)
    if not ids.size:
        return ids, None, 0, 0
    undo = _rom_rot(h, -b[ids])
    delta = _rom_rot(-v, side[ids] - lat[ids])
    redo = _rom_rot(h, bend[ids])
    corrected = R[ids] @ undo @ delta @ redo if wrist else redo @ delta @ undo @ R[ids]
    return ids, corrected, int(hitb.sum()), int(hits.sum())


def _rom_edits(raw, rest, visible, rom_wrist, rom_flex, rom_side, rom_wide, report):
    if rom_wide:
        wrist = (-90, 95, -50, 40)  # extension, flexion, ulnar, radial
        fb, fe = (105, 125, 100), (45, 25, 25)
        spread = ((32, 22, 38, 25), 12, 10)
    else:
        wrist = (-80, 85, -40, 30)
        fb, fe = (100, 115, 90), (35, 20, 15)
        spread = ((25, 18, 32, 22), 8, 6)
    edits = {}
    frames = np.flatnonzero(visible) if visible is not None else np.arange(len(raw))
    if not len(frames):
        return edits
    for s in range(2):
        base = 22 + 15 * s
        w = 20 + s
        try:
            along = _rom_unit(rest[base + 3] - rest[w])
            across = _rom_unit(rest[base] - rest[base + 6])
            if abs(along @ across) > 0.65:
                raise ValueError("掌面不可靠")
            palm = _rom_unit(np.cross(across, along)) * (1 if s else -1)
        except ValueError:
            report["skipped"][s] += int(rom_wrist) + 12 * int(rom_flex or rom_side)
            continue
        checks = []
        if rom_wrist:
            checks.append((w, rest[w] - rest[18 + s], wrist))
        if rom_flex or rom_side:
            # SMPL-H order: index, middle, little, ring, thumb. Do not
            # treat opposition of the thumb as lateral bending of a digit.
            for d in range(4):
                for k in range(3):
                    j = base + 3 * d + k
                    pivot = j if k < 2 else j - 1  # no fingertip joint in SMPL-H
                    cap = (spread[k] if k else spread[0][d]) if rom_side else 90
                    limits = (-fe[k], fb[k]) if rom_flex else (-180, 180)
                    checks.append((j, rest[pivot + 1] - rest[pivot], (*limits, -cap, cap)))
        for j, axis, limits in checks:
            try:
                u = _rom_unit(axis)
                if abs(u @ palm) > 0.7 or (j == w and u @ along < 0.50):
                    raise ValueError("手骨静止轴无法校准")
                cols = raw[frames, j].astype(float).reshape(-1, 3, 2)
                ok = np.isfinite(cols).all((1, 2))
                ok[ok] = np.linalg.norm(np.cross(cols[ok, :, 0], cols[ok, :, 1]), axis=-1) > 1.0e-7
                report["invalid"][s] += int((~ok).sum())
                if not ok.any():
                    continue
                valid_frames = frames[ok]
                R = Rotation.from_quat(from6(raw[valid_frames, j])).as_matrix()
                ids, fixed, bcount, scount = _rom_check(R, u, palm, across, j == w, *limits)
            except ValueError:
                report["skipped"][s] += 1
                continue
            if not len(ids):
                continue
            edits[j] = (valid_frames[ids], fixed)
            if j == w:
                report["wrist"][s] = len(ids)
            else:
                report["flex"][s] += bcount
                report["side"][s] += scount
    return edits


def refine_detail(output, body_model, visible, rom_wrist, rom_flex, rom_side, rom_wide=True):
    """Only project exceeded local angles. No target pose, wrist tracking,
    time averaging or transfer of a correction to either adjacent joint."""
    report = dict(
        wrist=[0, 0],
        flex=[0, 0],
        side=[0, 0],
        skipped=[0, 0],
        invalid=[0, 0],
        preset="wide" if rom_wide else "regular",
    )
    if not (rom_wrist or rom_flex or rom_side):
        return output, report
    pose = output["rot6d"]
    if pose.ndim != 4 or pose.shape[0] != 1 or pose.shape[2:] != (52, 6):
        raise ValueError("需要单人的 SMPL-H 动作")
    tensor = hasattr(pose, "detach")
    shape = output["shapes"].reshape(1, -1)
    if tensor:
        import torch

        with torch.no_grad():
            rest = (
                body_model.compute_j_shaped(shape.to(body_model.j_template))[0].detach().float().cpu().numpy()
            )
        raw = pose[0].detach().float().cpu().numpy()
    else:
        rest = body_model.compute_j_shaped(shape)[0]
        raw = pose[0]
    rest = np.asarray(rest, float)
    if rest.ndim != 2 or rest.shape[0] < 52 or rest.shape[1] != 3:
        raise ValueError("静止手骨不足 52 个关节")
    if visible is not None:
        if hasattr(visible, "detach"):
            visible = visible.detach().cpu().numpy()
        visible = np.asarray(visible, bool)
        if visible.shape != (len(raw),):
            raise ValueError("可见帧数量不符")
    edits = _rom_edits(raw, rest, visible, rom_wrist, rom_flex, rom_side, rom_wide, report)
    if not edits:
        return output, report
    # Scatter only the selected local rotations. No pose re-encoding for
    # other tracks, no transfer of positions, and no edits of hidden frames.
    updated = pose.clone() if tensor else pose.copy()
    for j, (ids, R) in edits.items():
        v = R[:, :, :2].reshape(-1, 6)
        if not np.isfinite(v).all():
            raise ValueError("无效旋转")
        if tensor:
            v = torch.as_tensor(v, device=pose.device, dtype=pose.dtype)
            ids = torch.as_tensor(ids, device=pose.device)
        updated[0, ids, j] = v
    result = dict(output, rot6d=updated, body_rot6d=updated[:, :, 1:])
    result.pop("local_joints_positions", None)
    return result, report
