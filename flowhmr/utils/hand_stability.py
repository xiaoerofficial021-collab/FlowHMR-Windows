"""Post-fusion finger transient repair for FlowHMR-Windows + Detail ROM 2.5.

The worker receives 30 Hz clips. Work only on LOCAL SMPL-H finger rotations,
per contiguous observed run and side. No position, wrist or body data is edited.
Angle thresholds below are animation heuristics in degrees, not joint limits.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from flowhmr.utils.fine_hands import END, PIP, ang, from6, mix, norm, ramp, split_at_shots


def _blur(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest", truncate=3.0)


def _read_guide(guide, n):
    # Only compare *changes* in observed finger bend. The angle on a 3D
    # phalanx has a different zero and cannot be copied onto the rig.
    if guide is None:
        return None
    bend = np.zeros((n, 2, 15))
    score = np.zeros_like(bend)
    for name, certainty, joints in (("angles", "confidence", PIP), ("distal", "distal_confidence", END)):
        if name not in guide or certainty not in guide:
            continue
        a, c = np.asarray(guide[name]), np.asarray(guide[certainty])
        if a.shape != (n, 2, len(joints)) or c.shape != a.shape:
            continue
        ok = np.isfinite(a) & np.isfinite(c) & (c >= 0.52) & (a >= 0.0) & (a <= 125.0)
        bend[:, :, joints] = np.where(ok, a, 0.0)
        score[:, :, joints] = np.where(ok, np.minimum(c, 1.0), 0.0)
    seen = np.max(score, axis=2) > 0
    if "single" in guide and np.shape(guide["single"]) == (n, 2, 4):
        seen |= np.isfinite(guide["single"]).all(-1)
    return bend, score, seen


def _excursions(q, reference, threshold):
    """Replace short unsupported returns. Score every proposal against the
    same input, keeping the best enclosing anchors per joint. A sustained
    step has different endpoints and is never a return.
    """
    n, joints = q.shape[:2]
    best = np.zeros((n, joints))
    replacement = q.copy()
    protected = np.zeros_like(best)
    for length in (1, 2, 3):
        gap = length + 1
        if n <= gap or (length == 3 and reference is None):
            continue
        start, stop = q[:-gap], q[gap:]
        separation = ang(start, stop)
        predicted = [mix(start, stop, k / gap) for k in range(1, gap)]
        distance = np.stack([ang(q[k : k + n - gap], expected) for k, expected in enumerate(predicted, 1)])
        excursion = distance.min(0)
        # The outer pair must agree more than either disagrees with the burst.
        returning = 1.0 - ramp((separation - 0.20 * excursion - 3.0) / np.maximum(5.0, 0.6 * excursion))
        amount = returning * ramp((excursion - 0.22 * separation - threshold) / 9.0)
        if reference is not None:
            bend, score, _ = reference
            support = np.minimum(score[:-gap], score[gap:])
            motion = np.zeros_like(support)
            for k in range(1, gap):
                support = np.minimum(support, score[k : k + n - gap])
                prior = bend[:-gap] + (bend[gap:] - bend[:-gap]) * (k / gap)
                motion = np.maximum(motion, abs(bend[k : k + n - gap] - prior))
            corroborated = (support > 0) & (motion > np.maximum(9.0, 0.38 * excursion))
            amount[corroborated] = 0.0
            if length == 3:
                # A three-frame pose can be deliberate. Require independent
                # evidence that the bend stayed nearly constant throughout.
                amount *= (support >= 0.60) & (motion < 9.0) & (excursion > 18.0)
            for k in range(1, gap):
                protected[k : k + n - gap] = np.maximum(
                    protected[k : k + n - gap], corroborated * returning * (excursion > 12.0)
                )
        for k, expected in enumerate(predicted, 1):
            span = slice(k, k + n - gap)
            better = amount > best[span]
            best[span][better] = amount[better]
            replacement[span][better] = expected[better]
    return mix(q, replacement, best * (1.0 - protected)), protected, best


def _reversals(q):
    # Excess angular distance over the direct arc. A fast rotation that
    # continues in the same direction has zero excess even when it stops.
    v = ang(q[:-1], q[1:])
    excess = np.maximum(0.0, 0.5 * (v[:-1] + v[1:] - ang(q[:-2], q[2:])))
    return np.pad(excess, ((1, 1), (0, 0)), mode="edge")


def _robust_center(q, sigma):
    # Quaternion signs are not unique. Align the temporal sequence before
    # averaging. Reweight large angular residuals to avoid smearing a blip.
    signed = q.copy()
    signs = np.where((signed[1:] * signed[:-1]).sum(-1, keepdims=True) < 0.0, -1.0, 1.0)
    signed[1:] *= np.cumprod(signs, axis=0)
    mean = _blur(signed, sigma)
    for _ in range(2):
        weight = 1.0 / (1.0 + (ang(norm(mean), q) / 17.0) ** 2)
        mean = _blur(signed * weight[..., None], sigma)
    return np.where(np.linalg.norm(mean, axis=-1, keepdims=True) > 1e-7, norm(mean), q)


def _connect_steps(q, native, reference, noise, level):
    """Treat a discontinuity on a noisy track differently from a real snap.

    Use adjacent visual *differences*, not absolute bend angles. Edges
    supported by the video or base motion interrupt the diffusion stencil.
    This also deals with several conflicting proposals in one short burst.
    """
    step = ang(q[:-1], q[1:])
    native_step = ang(native[:-1], native[1:])
    evidence = ramp((native_step - 3.0) / np.maximum(5.0, 0.48 * step))
    suspect = ramp((np.maximum(noise[:-1], noise[1:]) - 0.025) / 0.11)[:, None]
    if reference is not None:
        bend, score, _ = reference
        valid = np.minimum(score[1:], score[:-1]) > 0
        observed = np.where(valid, abs(np.diff(bend, axis=0)), 0.0)
        # Extension at a fingertip can accompany a well-supported bend in
        # the same digit. Keep separate fingers independent.
        same_digit = observed.reshape(-1, 5, 3).max(-1).repeat(3, axis=1)
        visual = np.maximum(observed, np.maximum(0.0, same_digit - 10.0) * 0.75)
        evidence = np.maximum(evidence, ramp((visual - 4.0) / np.maximum(11.0, 0.60 * step)))
        suspect = np.maximum(suspect, valid)
    risk = ramp((step * level - 6.0) / 13.0) * suspect * (1.0 - evidence)
    if not risk.any():
        return q
    edges = risk.copy()
    for i, weight in enumerate((0.94, 0.76, 0.49, 0.22), 1):
        edges[i:] = np.maximum(edges[i:], weight * risk[:-i])
        edges[:-i] = np.maximum(edges[:-i], weight * risk[i:])
    weight = (0.275 * edges * (1.0 - evidence))[..., None]
    # A real fast transition anchors BOTH ends. Do not funnel motion from
    # weaker neighbouring edges onto one preserved frame.
    support = evidence * ramp((step - 8.0) / 13.0)
    pins = np.pad(support, ((1, 1), (0, 0)))
    free = (1.0 - np.maximum(pins[:-1], pins[1:]))[..., None]
    for _ in range(6):
        signs = np.where((q[1:] * q[:-1]).sum(-1, keepdims=True) < 0.0, -1.0, 1.0)
        changes = weight * (signs * q[1:] - q[:-1])
        new = q.copy()
        new[:-1] += free[:-1] * changes
        new[1:] -= free[1:] * signs * changes
        q = norm(new)
    return q


def _span(q, native, reference, size, start_gap, end_gap, strength, preset):
    scale = {"strong": 1.25, "standard": 0.85}.get(preset, 1.0)
    power = min(1.0, strength / 9.0)
    level = scale * np.clip((strength / 10.0) ** 0.28, 0.6, 1.55)
    fixed, protected, spike = _excursions(q, reference, 6.0 / level)
    excess = _reversals(q)
    duplicate = _reversals(fixed)
    # Recurring reversals indicate an unreliable run. Localize any additional
    # temporal fit to these runs, separately for each phalanx.
    energy = _blur(ramp((duplicate * level - 1.5) / 10.0), 1.55)
    hand_noise = _blur(np.mean(ramp((excess - 1.0) / 10.0), axis=1), 2.25)
    blend = ramp((energy - 0.012) / 0.18)
    anchor = np.zeros(len(q))
    if reference is not None:
        seen = reference[2]
        # Absence alone does not invalidate a hand. A second source must
        # also be unstable over a useful-sized crop. Tiny or consistently
        # undetected hands can still have good HaMeR estimates.
        absence = 1.0 - _blur(seen.astype(float), 2.0)
        unstable = ramp((_blur(hand_noise, 3.0) * level - 0.025) / 0.14)
        resolution = _blur(ramp((size - 30.0) / 55.0), 1.5)
        anchor = _blur(absence**2 * unstable * resolution, 1.6)
    if np.any(blend):
        center = _robust_center(fixed, np.clip(1.43 * level, 1.0, 2.5))
        fixed = mix(fixed, center, blend * (1.0 - protected))
    fixed = _connect_steps(fixed, native, reference, hand_noise, level)
    # Stay on the native motion when observations are absent AND estimates
    # flicker. Fade to the base before an actual missing frame. Never write
    # into a gap, borrow from another shot or extrapolate the opposite hand.
    fade = np.ones(len(q))
    if start_gap:
        fade *= ramp((np.arange(len(q)) + 1.0) / 5.0)
    if end_gap:
        fade *= ramp((len(q) - np.arange(len(q))) / 5.0)
    refined = mix(native, fixed, fade[:, None] * (1.0 - anchor[:, None]))
    return mix(q, refined, power), int(((spike > 0.5) & (protected < 0.5)).sum()), int((anchor > 0.5).sum())


def repair_fingers(base, rotations, used, boxes, strength, preset, ranges=(), guidance=None):
    """Post-process fused per-hand measurements before the existing ROM pass.

    Input rotations (T, 2, 15, 3, 3). Fused output and the native 6D fallback
    are kept distinct. Entries not selected by 'used' stay untouched.
    """
    report = dict(
        version="2.6",
        status="off",
        bursts=[0, 0],
        fallback=[0, 0],
        changed=[0, 0],
        guide=guidance is not None,
    )
    n = len(rotations)
    if strength <= 0 or preset == "off" or n < 3:
        return rotations, report
    if (
        rotations.shape != (n, 2, 15, 3, 3)
        or base.shape != (n, 2, 15, 6)
        or used.shape != (n, 2)
        or boxes.shape != (n, 2, 4)
    ):
        raise ValueError("Hand transient repair needs aligned SMPL-H tracks")
    guide = _read_guide(guidance, n)
    result = rotations.copy()
    boundaries = split_at_shots(n, ranges)
    for side in range(2):
        for a, b in zip(boundaries, boundaries[1:]):
            edges = np.diff(np.r_[False, used[a:b, side], False].astype(np.int8))
            for first, last in np.flatnonzero(edges).reshape(-1, 2) + a:
                if last - first < 3 and first == a and last == b:
                    continue
                s = slice(first, last)
                values = rotations[s, side]
                q = Rotation.from_matrix(values.reshape(-1, 3, 3)).as_quat().reshape(-1, 15, 4)
                reference = None if guide is None else tuple(x[s, side] for x in guide)
                bounds = boxes[s, side]
                size = np.nan_to_num(np.min(bounds[:, 2:] - bounds[:, :2], axis=1), nan=0.0)
                native = from6(base[s, side])
                if last - first < 3:
                    # A brief reacquisition next to missing samples lacks a
                    # temporal neighbourhood. Do not snap into a new pose.
                    repaired = mix(q, native, min(1.0, strength / 9.0))
                    bursts, fallback = 0, len(q)
                else:
                    repaired, bursts, fallback = _span(
                        q, native, reference, size, first > a, last < b, strength, preset
                    )
                delta = ang(repaired, q)
                changed = delta > 0.0001
                if changed.any():
                    result[s, side][changed] = Rotation.from_quat(repaired[changed]).as_matrix()
                report["bursts"][side] += bursts
                report["fallback"][side] += fallback
                report["changed"][side] += int((delta.max(axis=1) > 1.0).sum())
    report["status"] = "applied"
    return result, report


def repair_native(output, strength, preset, ranges=(), visible=None):
    """Without HaMeR, only replace a gross, isolated one-frame excursion.

    Require two quiet frames on each side and a near return. Preserve the
    original tensors and all unrelated tracks, including cached geometry
    when nothing is changed.
    """
    report = dict(version="2.6", status="off", changed=[0, 0], guide=False)
    if strength <= 0 or preset == "off":
        return output, report
    pose = output["rot6d"]
    if pose.ndim != 4 or pose.shape[0] != 1 or tuple(pose.shape[2:]) != (52, 6):
        raise ValueError("Unexpected SMPL-H layout")
    n = pose.shape[1]
    report["status"] = "checked"
    if n < 5:
        return output, report
    if hasattr(visible, "detach"):
        visible = visible.detach().cpu().numpy()
    present = np.ones(n, bool) if visible is None else np.asarray(visible, bool)
    if present.shape != (n,):
        raise ValueError("Visibility and motion length differ")
    points = pose[0, :, 22:52]
    tensor = hasattr(pose, "detach")
    raw = points.detach().float().cpu().numpy() if tensor else points
    cuts = split_at_shots(n, ranges)
    threshold = {"strong": 20.0, "standard": 32.0}.get(preset, 26.0)
    updated = None
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 5:
            continue
        allowed = np.logical_and.reduce([present[a + k : b - 4 + k] for k in range(5)])
        if not allowed.any():
            continue
        # Some third-party body passes leave zero columns on missing tracks.
        # Use identity only for reading, excluding every five-frame window
        # touching a bad joint from both detection and writing.
        data = np.asarray(raw[a:b], dtype=float)
        columns = data.reshape(b - a, 30, 3, 2)
        valid = np.isfinite(columns).all(axis=(-2, -1))
        cross = np.cross(columns[..., 0], columns[..., 1])
        valid &= np.linalg.norm(cross, axis=-1) > 1.0e-7
        supported = np.logical_and.reduce([valid[k : b - a - 4 + k] for k in range(5)])
        q = from6(np.where(valid[..., None], data, np.eye(3)[:, :2].reshape(6)))
        v = ang(q[1:], q[:-1])
        rebound = np.minimum(v[1:-2], v[2:-1])
        quiet = np.maximum(v[:-3], v[3:]) < 9.0
        close = ang(q[1:-3], q[3:-1]) < 12.0
        t, j = np.nonzero(allowed[:, None] & supported & quiet & close & (rebound > threshold))
        if not t.size:
            continue
        t += 2
        target = mix(q[t - 1, j], q[t + 1, j], 0.5)
        clean = mix(q[t, j], target, min(1.0, strength / 9.0))
        values = Rotation.from_quat(clean).as_matrix()[:, :, :2].reshape(-1, 6)
        if updated is None:
            updated = pose.clone() if tensor else pose.copy()
        for side in range(2):
            report["changed"][side] += int(len(np.unique(t[j // 15 == side])))
        if tensor:
            import torch

            values = torch.as_tensor(values, device=pose.device, dtype=pose.dtype)
            t = torch.as_tensor(t, device=pose.device)
            j = torch.as_tensor(j, device=pose.device)
        updated[0, a + t, 22 + j] = values
    if updated is None:
        return output, report
    out = dict(output, rot6d=updated, body_rot6d=updated[:, :, 1:])
    out.pop("local_joints_positions", None)
    report["status"] = "applied"
    return out, report
