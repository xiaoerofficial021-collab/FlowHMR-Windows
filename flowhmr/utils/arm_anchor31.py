"""Refine SMPL-H arms against the selected person's measured image landmarks.

The torso registration here estimates the local image gauge of a *person*.
It does not infer motion of a physical camera. Never export it as a camera path.
All frame intervals are zero based and half open.
"""

from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from scipy.spatial.transform import Rotation

from .pose_math28 import blur, ease, mean_rotation, tr, unit, mat, vec, angle, clip_vec
from ..multishot import shot_map28
from ..multishot.timeline import intervals, validity
from ..multishot.wrist_alignment import motion_skeleton

_BAD = (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, BadZipFile, np.linalg.LinAlgError)
_SM = (16, 17, 18, 19, 20, 21)
_MH = (5, 6, 7, 8, 62, 41)


def _norm(v):
    return np.linalg.norm(v, axis=-1)


def _uv(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[..., :2] / np.maximum(p[..., 2:], 0.05)


def _project(P, q):
    return _uv(q @ tr(P[:, :, :3]) + P[:, None, :, 3])


def _lens(root, params, ev, first, n, body):
    """Do not silently reuse a different track's observations or calibration."""
    if (
        ev.get("points") is None
        or np.shape(ev.get("points")) != (n, 70, 3)
        or np.shape(ev.get("K")) != (n, 3, 3)
        or body is None
    ):
        return None
    suffix = "static" if params.get("static_camera") else "vggt"
    stem = "input_sam3d_feat" + ("_static" if suffix == "static" else "") + ".pt.observations.npz"
    with (
        np.load(root / "input" / stem, allow_pickle=False) as obs,
        np.load(root / "input" / ("input_" + suffix + "_camera.npz"), allow_pickle=False) as cm,
    ):
        if (
            not np.array_equal(cm["frame_range"], [first, first + n - 1])
            or not np.array_equal(obs["boxes"], body)
            or not np.array_equal(obs["source_frames"], np.arange(first, first + n))
            or not np.array_equal(cm["K"], ev["K"])
        ):
            return None
        hw = np.asarray(cm["image_size_hw"], int)
        if hw.shape != (2,) or min(hw) < 16:
            return None
        cuts = cm.get("shot_ranges")
        cuts = [] if cuts is None else (np.asarray(cuts)[:, 0] - first).tolist()
        return hw, cuts


def _evidence(root, job, motion, check):
    from .motion_review28 import evidence

    n = len(motion["poses"])
    params = job.get("params") or {}
    ev, body, first, cuts, usable = evidence(root, n, params)
    lens = _lens(root, params, ev, first, n, body)
    if lens is None:
        return None
    if job.get("num_frames") not in (None, n) or (
        job.get("track_range") is not None and not np.array_equal(job["track_range"], [first, first + n - 1])
    ):
        return None
    hw, more = lens
    usable &= validity(motion.get("valid_frames"), n)
    info = shot_map28.cached(root, first, n, check, save=False)
    blocks = shot_map28.ranges(info, usable, [*cuts, *more])
    # Retain a deliberately held transfer through a short blank. Its anchor
    # belongs to the preceding shot. Never sample any subsequent shot.
    if info is not None and params.get("wrist_balance", True):
        ev["hold31"] = [
            (a, b) for a, b in intervals(info["blank"]) if a and b - a <= 9 and usable[a - 1 : b].all()
        ]
    return ev, hw, blocks


def _pixels(points, K, visible, hw):
    n = len(points)
    pixel = points @ tr(K)
    xy = _uv(pixel)
    seen = (
        (pixel[..., 2] > 0.05)
        & np.isfinite(pixel).all(2)
        & (xy >= [0, 0]).all(2)
        & (xy < np.asarray(hw)[::-1]).all(2)
        & visible[:, None]
    )
    out = np.zeros((n, 70, 3), "f")
    out[seen, :2] = xy[seen, :2]
    out[:, :, 2] = seen
    return out


def observations31(directory, job):
    """Read source MHR70 coordinates in input_30fps.mp4 pixels, not UI pixels.
    [x,y,valid] per track frame. 0: nose, 1/2 eyes, 5/6 shoulders,
    7/8 elbows, 62/41 wrists (actor left/right), 9/10 hips.
    Validity only means on screen in an observed frame, not occlusion confidence.
    """
    root = Path(directory)
    try:
        with np.load(root / "motion.npz", allow_pickle=False) as data:
            motion = {k: data[k] for k in ("poses", "valid_frames") if k in data}
        pack = _evidence(root, job, motion, lambda: None)
        if pack is None:
            return None
        ev, hw, blocks = pack
        valid = np.zeros(len(motion["poses"]), bool)
        for a, b in blocks:
            valid[a:b] = True
        return _pixels(ev["points"], ev["K"], ev["visible"] & valid, hw)
    except _BAD:
        return None


def _axes(s, h):
    x = s[:, 0] - s[:, 1]
    y = s.mean(1) - h.mean(1)
    # The direction from hips to shoulders is a more stable vertical
    # than shoulder tilt on a shrug. Keep some measured shoulder roll.
    X = unit(x)
    Y = unit(y)
    Z = unit(np.cross(X, Y))
    X = unit(0.56 * X + 0.44 * np.cross(Y, Z))
    return np.stack([X, np.cross(Z, X), Z], 2)


def _setup(q, p, K, visible, hw, blocks):
    """Estimate a perspective world->source registration using only torso cues.
    Deliberately exclude arms from the registration. Otherwise a bad wrist
    can drag its own target and make the alignment error look artificially low.
    """
    n = len(q)
    P = np.zeros((n, 3, 4), float)
    A = q[:, [16, 17]].astype(float)
    B = q[:, [1, 2]].astype(float)
    C = p[:, [5, 6]].astype(float)
    D = p[:, [9, 10]].astype(float)
    ok = (
        visible
        & np.isfinite(np.concatenate([A, B, C, D], 1)).all((1, 2))
        & (C[:, :, 2] > 0.12).all(1)
        & (D[:, :, 2] > 0.12).all(1)
        & np.isfinite(K).all((1, 2))
        & (K[:, [0, 1], [0, 1]] > 1.0).all(1)
    )
    # Source joints measure the selected actor's shape, not SMPL limb lengths.
    for u, v in ((A, B), (C, D)):
        x = u[:, 0] - u[:, 1]
        y = u.mean(1) - v.mean(1)
        ok &= (
            (_norm(x) > 0.13)
            & (_norm(x) < 0.70)
            & (_norm(y) > 0.20)
            & (_norm(y) < 0.88)
            & (_norm(np.cross(unit(x), unit(y))) > 0.46)
        )
    safe = np.flatnonzero(ok)
    if len(safe) < 1:
        return P
    src = _axes(C[safe], D[safe])
    dst = _axes(A[safe], B[safe])
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    R[safe] = src @ tr(dst)
    for start, end in blocks:
        for lo, hi in intervals(ok[start:end]):
            ix = slice(start + lo, start + hi)
            a, b, c, d = A[ix], B[ix], C[ix], D[ix]
            rot = mean_rotation(R[ix], 1.65)
            tron = _norm(a.mean(1) - b.mean(1)) / _norm(c.mean(1) - d.mean(1))
            span = _norm(a[:, 0] - a[:, 1]) / _norm(c[:, 0] - c[:, 1])
            scale = blur(0.57 * tron + 0.43 * np.clip(span, 0.79 * tron, 1.30 * tron), 2.0)
            origin = 0.82 * a.mean(1) + 0.18 * b.mean(1)
            center = (0.82 * c.mean(1) + 0.18 * d.mean(1)) * scale[:, None]
            shift = center - (rot @ origin[..., None])[:, :, 0]
            pp = K[ix] @ np.concatenate([rot, shift[..., None]], axis=2)
            cal = _project(pp, a)
            meas = _uv(c @ tr(K[ix]))
            size = np.maximum(
                1.0,
                np.mean(K[ix][:, [0, 1], [0, 1]], 1)
                * _norm(a[:, 0] - a[:, 1])
                / np.maximum(center[:, 2], 0.1),
            )
            good = (
                (_norm(cal - meas).max(1) / size < 0.28)
                & (size > max(10.0, 0.025 * min(hw)))
                & (size < 3.4 * max(hw))
            )
            P[ix] = np.where(good[:, None, None], pp, 0.0)
    return P


def projector31(directory, job, model_path=None):
    """Nx3x4 K[R|t] for *local* torso-relative reprojection. Unusable frames = 0.
    Source is SMPL world FK (translation included), target is unscaled input pixels.
    """
    root = Path(directory)
    try:
        with np.load(root / "motion.npz", allow_pickle=False) as data:
            motion = dict(data)
        pack = _evidence(root, job, motion, lambda: None)
        if pack is None:
            return None
        ev, hw, blocks = pack
        if model_path is None:
            from ..core.bodymodels.body_variants import model_path as get_path

            model_path = get_path(job.get("body_reference") or "neutral")
        q, _, _ = motion_skeleton(motion, model_path)
        return _setup(q, ev["points"], ev["K"], ev["visible"], hw, blocks).astype("f")
    except _BAD:
        return None


def _head_anchor(path, motion, J, W):
    """Rigid eye midpoint. The two fixed topology vertices follow the head joint."""
    from ..core.bodymodels.smplh_data import load_smplh_data
    from .motion_review28 import rest_pose

    model = load_smplh_data(path)
    ids = [2800, 6260]
    shape = model["shapedirs"][ids]
    beta = np.asarray(motion["betas"]).ravel()[: shape.shape[2]]
    v = model["v_template"][ids] + shape[:, :, : len(beta)] @ beta
    offset = v.mean(0) - rest_pose(path, motion)[15]
    return J[:, 15] + W[:, 15] @ offset


def _targets(J, W, P, model_path, motion, ev, hw, blocks, aux):
    """Only corroborated, on-screen limbs can pull on the generated skeleton."""
    p = np.asarray(ev["points"], float)
    K = np.asarray(ev["K"], float)
    n = len(p)
    ok = P.any((1, 2))
    projected = _pixels(p, K, ok, hw)
    target = projected[:, [7, 8, 62, 41], :2].astype(float)
    seen = projected[:, [5, 6, 7, 8, 62, 41], 2] > 0
    q = J[:, [16, 17, 18, 19, 20, 21]].astype(float)
    pred = _project(P, q)
    depth = q @ P[:, 2, :3, None] + P[:, None, 2, 3, None]
    # Use *physical* shoulder width to define pixel budgets in side views too.
    span = np.maximum(1.0, _norm(q[:, 0] - q[:, 1]) * K[:, 0, 0] / np.maximum(depth[:, :2, 0].mean(1), 0.1))
    eye = projected[:, [1, 2], :2].mean(1)
    eye3 = _head_anchor(model_path, motion, J, W)
    eye_delta = _project(P, eye3[:, None])[:, 0] - eye
    has_eyes = (projected[:, [1, 2], 2] > 0).all(1)
    has_eyes &= (_norm(eye_delta) < 0.24 * span) & np.isfinite(eye_delta).all(1)
    eye_delta = np.where(has_eyes[:, None], eye_delta, 0.0)
    trust = np.zeros((n, 2), float)
    elbow_on = seen[:, 2:4]
    zcue = np.zeros((n, 4))
    conf = np.asarray(ev.get("reliability", np.ones((n, 2))), float)
    valid = np.asarray(ev.get("valid", np.ones((n, 2), bool)), bool)
    for side, (s, e, w) in enumerate(((5, 7, 62), (6, 8, 41))):
        b = target[:, side + 2]
        width = np.maximum(1.0, span)
        with np.errstate(invalid="ignore", divide="ignore"):
            # Match the displayed wrist when an independently fitted hand is nearby.
            drift = np.zeros(n)
            agrees = np.zeros(n, bool)
            if aux is not None:
                hand = np.asarray(aux[:, side], float)
                delta = hand[:, 0] - b
                reach = np.ptp(hand, axis=1).max(1)
                drift = _norm(delta) / width
                good = np.isfinite(hand).all(2) & (hand >= 0).all(2) & (hand < np.asarray(hw)[::-1]).all(2)
                agrees = (
                    good[:, 0]
                    & (good.sum(1) >= 15)
                    & (reach > 10)
                    & (reach < 0.9 * max(hw))
                    & (drift < 0.19)
                    & (_norm(delta) < 0.48 * reach)
                    & valid[:, side]
                )
                b += np.where(agrees[:, None], delta, 0.0) * 0.36
            b += eye_delta * 0.10
            arm = p[:, [s, e, w]]
            length = _norm(np.diff(arm, axis=1))
            scale = _norm(np.diff(q[:, [side, side + 2, side + 4]], axis=1)).sum(1) / np.maximum(
                0.1, length.sum(1)
            )
            zcue[:, [side, side + 2]] = np.nan_to_num((arm[:, 1:, 2] - arm[:, :1, 2]) * scale[:, None])
            delta = _norm(pred[:, 4 + side] - b) / width
            elbow = _norm(pred[:, 2 + side] - target[:, side]) / width
            ok_hand = (
                ok
                & seen[:, side]
                & seen[:, side + 4]
                & np.isfinite(arm).all((1, 2))
                & (length.min(1) > 0.10)
                & (length.max(1) < 0.48)
                & (arm[:, :, 2] > 0.1).all(1)
                & (depth[:, [side, side + 2, side + 4], 0] > 0.16).all(1)
                & (delta < 0.87)
                & (~elbow_on[:, side] | (elbow < 0.88))
            )
            quality = np.where(agrees, 1.0, np.where(valid[:, side], 0.91, 0.42))
            quality = np.where((drift > 0.26) & (~agrees), quality * 0.52, quality)
            quality = np.where((np.nan_to_num(conf[:, side]) < 0.20) & ~agrees, quality * 0.72, quality)
            quality *= np.where(elbow_on[:, side], 1.0, 0.79)
            quality *= 1.0 - 0.94 * ease((delta - 0.49) / 0.38)
            signal = np.maximum(delta, np.where(elbow_on[:, side], elbow * 0.69, 0.0))
            quality *= ease((signal - 0.014) / 0.052)
            trust[:, side] = np.where(ok_hand, quality, 0.0)
    # Simultaneously preserve the observed inter-wrist vector and distance
    # to the eyes. A large character head would otherwise change the apparent
    # reach even when the wrist lands at the correct absolute image pixel.
    anchor = target[:, 2:].copy()
    d0 = _norm(projected[:, [62, 41], :2] - eye[:, None])
    wt = (0.65 + 2.55 * (1.0 - ease((d0 / span[:, None] - 1.0) / 0.9))) * has_eyes[:, None]
    shoulder = 4.0 * np.minimum(trust[:, 0], trust[:, 1])
    pair = np.eye(4)
    pair = (pair[:2] - pair[2:]).T @ (pair[:2] - pair[2:])
    prior = np.eye(4) + shoulder[:, None, None] * pair
    J = np.zeros((n, 2, 4))
    for _ in range(3):
        v = target[:, 2:] - eye[:, None] - eye_delta[:, None]
        J[:, 0, :2] = unit(v[:, 0])
        J[:, 1, 2:] = unit(v[:, 1])
        gain = tr(J) * wt[:, None]
        rhs = prior @ (anchor - target[:, 2:]).reshape(n, 4, 1) + gain @ (d0 - _norm(v))[..., None]
        target[:, 2:] += np.linalg.solve(prior + gain @ J, rhs).reshape(n, 2, 2)
    # Reject abrupt unsupported returns and isolated low-confidence handoffs.
    for a, b in blocks:
        if b - a < 3:
            trust[a:b] = 0.0
            continue
        res = (target[a:b, 2:] - pred[a:b, 4:]) / span[a:b, None, None]
        for gap in (2, 3):
            if len(res) <= gap:
                continue
            good = (trust[a : b - gap] > 0.14) & (trust[a + gap : b] > 0.14)
            travel = _norm(res[gap:] - res[:-gap])
            bad = good.copy()
            for j in range(1, gap):
                d = _norm(res[j : len(res) - gap + j] - res[:-gap] - (res[gap:] - res[:-gap]) * (j / gap))
                bad &= d > np.maximum(0.22, 0.85 * travel)
            for j in range(1, gap):
                trust[a + j : b - gap + j][bad] = 0.0
    return target, zcue, trust, elbow_on, span


def _jac(d):
    # Jacobian of a point with respect to an infinitesimal rotation.
    x, y, z = d.T
    o = np.zeros_like(x)
    return np.stack([o, z, -y, -z, o, x, y, -x, o], 1).reshape(-1, 3, 3)


def _chain(first, u, v, change):
    M = mat(change)
    e = first + (M[:, 0] @ u[..., None])[:, :, 0]
    w = e + (M[:, 1] @ v[..., None])[:, :, 0]
    return np.stack([e, w], axis=1)


def _solve(q, P, target, zcue, elbow_on):
    """Damped two-link inverse kinematics. Only bone directions may change.
    Pixel residuals are converted to approximate metres for scale invariance.
    Depth rays and a small angular prior disambiguate nearly straight arms.
    Return the two incremental WORLD rotations, not absolute poses.
    """
    n = len(q)
    s, e, w = np.moveaxis(q, 1, 0)
    u, v = e - s, w - e
    f = _norm(P[:, 0, :3] - np.sum(P[:, 0, :3] * P[:, 2, :3], axis=1)[:, None] * P[:, 2, :3])
    start = (s * P[:, 2, :3]).sum(1) + P[:, 2, 3]
    camd = q[:, 1:] @ P[:, 2, :3, None]
    z0 = camd[:, :, 0] + P[:, None, 2, 3] - start[:, None]
    ztarget = start[:, None] + z0 + 0.58 * np.clip(zcue - z0, -0.17, 0.17)
    change = np.zeros((n, 2, 3))
    weight = np.ones((n, 2, 3))
    weight[:, 0, :2] = np.where(elbow_on[:, None], 0.82, 0.0)
    weight[:, 0, 2] = 0.17
    weight[:, 1, 2] = 0.24
    I = np.eye(6)
    # A modest Tikhonov prior on absolute swing and on the elbow difference.
    reg = I * 0.0029
    reg[:3, :3] += 0.0008 * I[:3, :3]
    reg[3:, 3:] += 0.0008 * I[:3, :3]
    reg[:3, 3:] = reg[3:, :3] = -0.0008 * I[:3, :3]
    for _ in range(6):
        pts = _chain(s, u, v, change)
        p = pts @ tr(P[:, :, :3]) + P[:, None, :, 3]
        uv = _uv(p)
        J = np.tile(P[:, None, :, :3], (1, 2, 1, 1))
        J[:, :, :2] = (J[:, :, :2] - uv[:, :, :, None] * P[:, None, None, 2, :3]) / f[:, None, None, None]
        residual = (target - uv) * np.maximum(p[:, :, 2:], 0.05) / f[:, None, None]
        residual = np.concatenate([residual, (ztarget - p[:, :, 2])[..., None]], axis=2)
        J *= weight[:, :, :, None]
        full = np.zeros((n, 6, 6))
        full[:, :, :3] = J.reshape(n, 6, 3) @ _jac(pts[:, 0] - s)
        full[:, 3:, 3:] = J[:, 1] @ _jac(pts[:, 1] - pts[:, 0])
        rhs = tr(full) @ (residual * weight).reshape(n, 6, 1) - reg @ change.reshape(n, 6, 1)
        step = np.linalg.solve(tr(full) @ full + reg, rhs).reshape(n, 2, 3)
        change = clip_vec(change + clip_vec(step, 9.0), 22.0)
    return change


def _taper(updates, active, parts):
    """Limit only the correction, never low-pass an actor's actual movement."""
    output = np.zeros_like(updates)
    for a, b in parts:
        for lo, hi in intervals(active[a:b]):
            i, j = lo + a, hi + a
            if j - i < 3:
                continue
            d = updates[i:j]
            fade = np.ones(j - i)
            if i > a:
                fade *= ease(np.arange(1, j - i + 1) / 4.0)
            if j < b:
                fade *= ease(np.arange(j - i, 0, -1) / 4.0)
            output[i:j] = blur(d, 1.50) * fade[:, None, None]
    return output


def _settle(q, P, target, span, delta, parts, elbow_on, held, active):
    """Check true FK against the untouched input and constrain extra impulses."""
    first, e, w = np.moveaxis(q, 1, 0)
    u, v = e - first, w - e
    old = _norm(_project(P, q[:, 1:]) - target)
    gain = np.ones(len(q))
    scale = np.where(elbow_on, 0.52, 0.0)
    inside = np.zeros(len(q), bool)
    connected = np.zeros(len(q) - 1, bool)
    for a, b in parts:
        if b - a > 2:
            inside[a + 1 : b - 1] = True
        connected[a : b - 1] = True
    holds = []
    if held is not None:
        for a, b in parts:
            for start, end in intervals(held[a + 1 : b]):
                i, j = a + start, a + end + 1
                holds.append((i, j))
                delta[i:j] = delta[(i + j - 1) // 2] if active[i:j].all() else 0.0
    for _ in range(12):
        change = delta * gain[:, None, None]
        pts = _chain(first, u, v, change)
        error = _norm(_project(P, pts) - target)
        bad = (
            (error[:, 1] ** 2 + scale * error[:, 0] ** 2 > old[:, 1] ** 2 + scale * old[:, 0] ** 2 + 0.01)
            | (error[:, 1] > old[:, 1] + 0.012 * span)
            | (elbow_on & (error[:, 0] > old[:, 0] + 0.019 * span))
        )
        gain[bad] *= 0.60
        # Do not transfer a one-frame detection glitch into either joint.
        offset = pts - q[:, 1:]
        accel = np.zeros(len(q))
        accel[1:-1] = _norm(np.diff(offset, n=2, axis=0)).max(1)
        ratio = np.minimum(1.0, 0.016 / np.maximum(accel, 0.0001))
        ratio[~inside] = 1.0
        drop = np.minimum(ratio, np.minimum(np.r_[1.0, ratio[:-1]], np.r_[ratio[1:], 1.0]))
        # Opposite swings of the two segments can cancel at the wrist while
        # the local elbow rotation jumps. Budget those increments separately
        # at the pipeline's 30 Hz, including fades to/from missing evidence.
        step = np.diff(change, axis=0)
        swing = np.maximum(_norm(step).max(1), _norm(step[:, 0] - step[:, 1]))
        bound = np.where(connected, np.minimum(1.0, np.radians(4.75) / np.maximum(swing, 1e-6)), 1.0)
        drop[:-1] = np.minimum(drop[:-1], bound)
        drop[1:] = np.minimum(drop[1:], bound)
        if not bad.any() and drop.min(initial=1.0) >= 1.0:
            break
        if (drop < 1.0).any():
            for a, b in parts:
                if np.min(drop[a:b], initial=1.0) < 1.0:
                    gain[a:b] *= blur(drop[a:b], 0.94)
        for i, j in holds:
            gain[i:j] = np.min(gain[i:j])
    gain[gain < 0.03] = 0.0
    return delta * gain[:, None, None]


def _elbow_twist(bones, M, mask, parts, held):
    """Transport the elbow's bend plane before redistributing local rotations.
    Swing-only IK can create artificial side bend. Twist around the new upper
    arm changes no joint location. A degenerating plane near full extension
    smoothly falls back to minimum swing.
    """
    u, v = bones[:, 0], bones[:, 1]
    before = np.cross(u, v)
    turned = (M @ bones[..., None])[..., 0]
    x = turned[:, 0]
    after = np.cross(x, turned[:, 1])
    previous = (M[:, 0] @ before[..., None])[:, :, 0]
    diff = np.arctan2((x * np.cross(previous, after)).sum(1), (previous * after).sum(1))
    support = ease((np.minimum(_norm(before), _norm(after)) - 0.25) / 0.38)
    # Any half-turn would be a discontinuous plane estimate.
    support *= 1.0 - ease((np.abs(diff) - 0.62) / 0.70)
    # The plane becomes uncertain close to a straight elbow. Filter only this
    # scalar roll, never the actual arm swing. Even a smooth wrist trajectory
    # can otherwise pick up a brief shoulder roll when support rises and falls.
    roll = np.zeros(len(mask))
    roll[mask] = support * np.clip(diff, -0.31, 0.31)
    for a, b in parts:
        for start, end in intervals(mask[a:b]):
            i, j = a + start, a + end
            if j - i < 3:
                roll[i:j] = 0.0
                continue
            value = blur(roll[i:j], 1.45)
            if i > a:
                value *= ease(np.arange(1, j - i + 1) / 3.0)
            if j < b:
                value *= ease(np.arange(j - i, 0, -1) / 3.0)
            if held is not None:
                for l, h in intervals(held[i + 1 : j]):
                    value[l : h + 1] = value[(l + h) // 2]
            roll[i:j] = value
    return mat(x * roll[mask, None])


def _refine(path, motion, ev, hw, blocks, check, aux=None, held=None):
    q, absolute, parents = motion_skeleton(motion, path)
    q = q.astype(float)
    P = _setup(q, ev["points"], ev["K"], ev["visible"], hw, blocks)
    n = len(q)
    raw = motion["poses"]
    result = raw.copy()
    mask = np.zeros((n, 2), bool)
    evidence, zcue, trust, seen, span = _targets(q, absolute, P, path, motion, ev, hw, blocks, aux)
    quality = []
    for side in (0, 1):
        check()
        ids = np.flatnonzero(trust[:, side] > 0.12)
        if not len(ids):
            continue
        a, b, c = 16 + side, 18 + side, 20 + side
        chain = q[:, [a, b, c]]
        target = evidence[:, [side, side + 2]]
        active = trust[:, side] > 0.12
        delta = np.zeros((n, 2, 3))
        for offset in range(0, len(ids), 2048):
            check()
            z = ids[offset : offset + 2048]
            delta[z] = _solve(chain[z], P[z], target[z], zcue[z][:, [side, side + 2]], seen[z, side])
        # Remove unobservable twist about each bone from the fitted directions.
        bones = unit(np.diff(chain, axis=1))
        turns = (mat(delta) @ bones[..., None])[..., 0]
        swing = np.cross(bones, turns)
        delta = unit(swing) * np.arctan2(_norm(swing), np.sum(bones * turns, axis=2))[..., None]
        delta = _taper(delta * trust[:, side, None, None], active, blocks)
        delta = _settle(chain, P, target, span, delta, blocks, seen[:, side], held, active)
        mask[:, side] = _norm(delta).max(1) > 1e-5
        ix = np.flatnonzero(mask[:, side])
        if not len(ix):
            continue
        arm = absolute[ix, a]
        forearm = absolute[ix, b]
        M = mat(delta[ix])
        upper = _elbow_twist(bones[ix], M, mask[:, side], blocks, held) @ M[:, 0] @ arm
        lower = M[:, 1] @ forearm
        result[ix, a] = vec(tr(absolute[ix, parents[a]]) @ upper)
        result[ix, b] = vec(tr(upper) @ lower)
        # Preserve the already fitted hand orientation exactly in world space.
        # Local finger curls and all non-arm rows are untouched.
        result[ix, c] = vec(tr(lower) @ absolute[ix, c])
        # Report against the unmodified image measurement rather than the
        # regularized target. This keeps the diagnostics interpretable.
        measured = _uv(ev["points"][ix][:, [_MH[2 + side], _MH[4 + side]]] @ tr(ev["K"][ix]))
        old = _norm(_project(P[ix], chain[ix, 1:]) - measured)
        updated = _chain(chain[ix, 0], chain[ix, 1] - chain[ix, 0], chain[ix, 2] - chain[ix, 1], delta[ix])
        new = _norm(_project(P[ix], updated) - measured)
        quality.append(np.column_stack([old[:, 1], new[:, 1]]))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite arm correction")
    report = {"status": "applied" if mask.any() else "unneeded", "adjusted_frames": mask.sum(0).tolist()}
    if quality:
        quality = np.concatenate(quality)
        report.update(
            before_median_px=round(float(np.median(quality[:, 0])), 3),
            after_median_px=round(float(np.median(quality[:, 1])), 3),
        )
    return dict(motion, poses=result), report, q[:, 18:22].astype("f") if mask.any() else None


def _fine(root, first, ev):
    if "aux" not in ev:
        return None
    from ..multishot.preview_keypoints import _read_aux

    return _read_aux(root, first, ev["points"], ev["K"])


def _prior(root, filename, n):
    """Retain the earliest original arm reference only if it matches this motion."""
    from .motion_review28 import _sha

    ref = root / "input/camera_arm_reference.npz"
    if not ref.is_file():
        return None
    try:
        with np.load(ref, allow_pickle=False) as z:
            if (
                str(z["motion_sha256"]) == _sha(filename)
                and z["joints"].shape == (n, 4, 3)
                and np.isfinite(z["joints"]).all()
            ):
                return z["joints"]
    except _BAD:
        pass
    return None


def realign31(directory, job, model_path, check=lambda: None):
    """Read-only upgrade of a *completed* task. Return motion, report, old arms.
    Caller stores the returned reference, bound to the hash of the published NPZ.
    The ground/root, face, finger motion and original job are never written here.
    """
    root = Path(directory)
    filename = root / "motion.npz"
    with np.load(filename, allow_pickle=False) as data:
        motion = dict(data)
    params = job.get("params") or {}
    if not params.get("image_fit31", True):
        return motion, {"status": "disabled"}, None
    check()
    try:
        pack = _evidence(root, job, motion, check)
        if pack is None:
            return motion, {"status": "unavailable"}, None
        ev, hw, blocks = pack
        n = len(motion["poses"])
        held = None
        if params.get("capture_style") == "anime":
            # Duplicate cels in an already finished clip were frozen as identical
            # motion by the previous pass. Do not introduce movement there.
            held = np.r_[False, (np.diff(motion["poses"], axis=0) == 0).all((1, 2))]
        with np.load(root / "input/input_bbox.npz", allow_pickle=False) as bbox:
            first = int(bbox["start_end"][0])
        aux = _fine(root, first, ev) if params.get("hamer") else None
        result, report, ref = _refine(model_path, motion, ev, hw, blocks, check, aux, held)
        if ref is not None:
            for a, b in ev.get("hold31", ()):
                raw = motion["poses"]
                if np.all(raw[a:b, 16:22] == raw[a - 1, 16:22]):
                    result["poses"][a:b, 16:22] = result["poses"][a - 1, 16:22]
            previous = _prior(root, filename, n)
            if previous is not None:
                ref = previous
        return result, report, ref
    except _BAD as exc:
        return motion, {"status": "unavailable", "reason": str(exc)[:160]}, None


def finish31(root, filename, motion, path, options, check, ev, first, body, blocks, held=None):
    """Apply exactly the same residual arm pass to newly generated sequences."""
    if not options.get("image_fit31", True):
        return motion, {"status": "disabled"}, None
    try:
        n = len(motion["poses"])
        lens = _lens(root, options, ev, first, n, body)
        if lens is None:
            return motion, {"status": "unavailable"}, None
        hw, cuts = lens
        pieces = []
        for a, b in blocks:
            inner = [a] + sorted(set(i for i in cuts if a < i < b)) + [b]
            pieces.extend(zip(inner, inner[1:]))
        aux = _fine(root, first, ev) if options.get("hamer") else None
        result, report, ref = _refine(path, motion, ev, hw, pieces, check, aux, held)
        if ref is not None:
            previous = _prior(root, filename, n)
            if previous is not None:
                ref = previous
        return result, report, ref
    except _BAD as exc:
        return motion, {"status": "unavailable", "reason": str(exc)[:160]}, None
