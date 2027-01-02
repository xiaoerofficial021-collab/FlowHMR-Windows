"""Source-level contact pass for opposing SMPL-H arms. Coordinates in metres.

Keep the original image registration, solve one coherent depth order per
contact episode and carry both hands rigidly with their respective wrists.
"""

from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .pose_math28 import runs, tr, unit, vec
from .arm_anchor31 import _setup, _evidence, _lens, _prior, _BAD
from ..multishot.wrist_alignment import _swing, motion_skeleton


def _norm(x):
    return np.linalg.norm(x, axis=-1)


# Evaluate opposing *bone segments*. No cloth, avatar bounds, skin or
# collision against the projected silhouette is used here.
def _links(s):
    items = [(16 + s, 18 + s, 0.010), (18 + s, 20 + s, 0.010)]
    for j in range(22 + 15 * s, 37 + 15 * s, 3):
        items += [(20 + s, j, 0.0055), (j, j + 1, 0.0025), (j + 1, j + 2, 0.0025)]
    return [np.array(v) for v in zip(*items)]


def _clearance(x):
    I, J, ri = _links(0)
    K, L, rj = _links(1)
    a = x[:, I, None]
    u = x[:, J, None] - a
    b = x[:, None, K]
    v = x[:, None, L] - b
    w = a - b

    def dot(a, b):
        return np.einsum("...i,...i->...", a, b)

    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    dx = np.clip((uv * vw - vv * uw) / np.maximum(uu * vv - uv * uv, 1e-18), 0.0, 1.0)
    dy = np.clip((vw + uv * dx) / np.maximum(vv, 1e-14), 0.0, 1.0)
    dx = np.clip((uv * dy - uw) / np.maximum(uu, 1e-14), 0.0, 1.0)
    gap = _norm(w + dx[..., None] * u - dy[..., None] * v)
    scale = np.clip((_norm(x[:, 18] - x[:, 16]) + _norm(x[:, 20] - x[:, 18])) / 0.54, 0.75, 1.3)
    r = ri[:, None] + rj[None, :]
    # Leave fingertip contact (heart, pinch, clasp) to the hand fitter.
    far = _norm(x[:, 20] - x[:, 21]) > 0.205 * scale
    gap[far, 2:, 2:] = np.inf
    return (gap / scale[:, None, None] - r).min((1, 2))


def _predict(x, rays, amount):
    """Predict both elbow poles plus rigid hands for a trial ray shift."""
    out = x.copy()
    ok = np.ones(len(x), bool)
    for s in (0, 1):
        a, b, c = 16 + s, 18 + s, 20 + s
        delta = rays[:, s] * amount[:, None] * (1.0 - 2 * s)
        u = x[:, b] - x[:, a]
        v = x[:, c] - x[:, b]
        L, M = _norm(u), _norm(v)
        d = u + v + delta
        k = unit(d)
        length = _norm(d)
        h = (length**2 + L**2 - M**2) / (2.0 * np.maximum(length, 1.0e-8))
        pole = np.cross(np.cross(u + v, u), u + v)
        ok &= (_norm(pole) > 1.0e-6) & (length > np.abs(L - M) + 0.0001) & (length < L + M - 0.0001)
        pole = (_swing(u + v, k) @ unit(pole)[..., None])[..., 0]
        U = k * h[:, None] + pole * np.sqrt(np.maximum(0.0, L**2 - h**2))[:, None]
        out[:, b] = x[:, a] + U
        ok &= _norm(U - u) < 0.038
        out[:, c] += delta
        out[:, 22 + 15 * s : 37 + 15 * s] += delta[:, None]
    return out, ok


def _depth(q, rays, check):
    out = np.zeros((len(q), 2))
    # Small matched ray shifts only. Keep the first valid solution on
    # each side so a paper-thin contact cannot force the arms far apart.
    tests = np.arange(1, 14) * 0.0025
    for lo in range(0, len(q), 96):
        check()
        x = q[lo : lo + 96]
        ix = np.flatnonzero(_clearance(x) < -0.0005) + lo
        if not len(ix):
            continue
        for s in (0, 1):
            costs = []
            for d in tests:
                y, ok = _predict(q[ix], rays[ix], np.full(len(ix), d * (1 - 2 * s)))
                score = _clearance(y)
                costs.append(np.where(ok, np.maximum(0.003 - score, 0.0) * 9 + d, 1.0))
            costs = np.stack(costs, 1)
            j = costs.argmin(1)
            out[ix, s] = tests[j] + np.minimum(0.08, costs[np.arange(len(ix)), j] - tests[j])
    return out


def _envelope(depth, blocks, held):
    x = np.zeros(len(depth))
    for a, b in blocks:
        ix = np.arange(a, b)
        if held is not None:
            ix = ix[(ix == a) | ~held[ix]]
        d = depth[ix]
        event = maximum_filter1d((d > 0).any(1), size=7)
        y = np.zeros(len(d))
        for i, j in runs(event):
            v = d[i:j]
            side = np.argmin(np.sum(v**2, axis=0) + np.max(v, axis=0) ** 2)
            y[i:j] = (1.0 - 2 * side) * np.minimum(0.0325, v[:, side])
        z = maximum_filter1d(np.abs(y), size=5)
        w = gaussian_filter1d(z, 1.4, mode="nearest", truncate=3.0)
        sign = np.sign(gaussian_filter1d(y, 2.0, mode="nearest", truncate=4.0))
        x[ix] = np.clip(1.06 * w, 0.0, 0.0325) * sign
        if held is not None:
            x[a:b] = x[ix[np.searchsorted(ix, np.arange(a, b), "right") - 1]]
    return x


def _ik(q, R, parents, angles, ix, s, delta):
    a, b, c = 16 + s, 18 + s, 20 + s
    u = q[ix, b] - q[ix, a]
    v = q[ix, c] - q[ix, b]
    L, M = _norm(u), _norm(v)
    d = u + v + delta
    k = unit(d)
    length = np.clip(_norm(d), np.abs(L - M) + 0.0001, L + M - 0.0001)
    h = (length**2 + L**2 - M**2) / (2.0 * length)
    pole = unit(np.cross(np.cross(u + v, u), u + v))
    pole = (_swing(u + v, k) @ pole[..., None])[..., 0]
    U = k * h[:, None] + pole * np.sqrt(np.maximum(0.0, L**2 - h**2))[:, None]
    V = k * length[:, None] - U
    upper = _swing(u, U) @ R[ix, a]
    lower = _swing(v, V) @ R[ix, b]
    angles[ix, a] = vec(tr(R[ix, parents[a]]) @ upper)
    angles[ix, b] = vec(tr(upper) @ lower)
    angles[ix, c] = vec(tr(lower) @ R[ix, c])


def refine32(motion, path, ev, hw, blocks, check=lambda: None, held=None):
    q, R, parents = motion_skeleton(motion, path)
    q = q.astype(float)
    normal = R[:, 9, :, 2].copy()
    rays = np.zeros((len(q), 2, 3), float)
    if hw is not None:
        P = _setup(q, ev["points"], ev["K"], ev["visible"], hw, blocks)
        good = (_norm(P[:, 2, :3]) > 0.5) & (np.abs(np.linalg.det(P[:, :, :3])) > 1.0)
        centers = -np.linalg.solve(P[good, :, :3], P[good, :, 3, None])[:, :, 0]
        rays[good] = unit(q[good, 20:22] - centers[:, None])
        # Pose-relative view axis; keep the sign coherent through brief loss.
        for a, b in blocks:
            keys = np.flatnonzero(good[a:b]) + a
            if len(keys):
                for s in (0, 1):
                    rays[a:b, s] = unit(
                        np.stack([np.interp(np.arange(a, b), keys, rays[keys, s, i]) for i in range(3)], 1)
                    )
                normal[a:b] = unit(rays[a:b].mean(1))
    missing = _norm(rays[:, 0]) < 0.5
    rays[missing] = normal[missing, None]
    depth = _depth(q, rays, check)
    amount = _envelope(depth, blocks, held)
    ix = np.flatnonzero(np.abs(amount) > 0.0001)
    # A straight or tightly folded arm may be unable to reach its ray
    # target. Keep the measured pose rather than stretching the bone.
    if len(ix):
        _, possible = _predict(q[ix], rays[ix], amount[ix])
        ix = ix[possible]
    report = dict(status="clear", contacts=int((depth.any(1)).sum()), changed=len(ix))
    if not len(ix):
        return motion, report, None
    angles = motion["poses"].copy()
    for s in (0, 1):
        _ik(q, R, parents, angles, ix, s, rays[ix, s] * amount[ix, None] * (1.0 - 2 * s))
    result = {**motion, "poses": angles}
    report.update(status="applied", peak_mm=round(float(np.max(np.abs(amount)) * 1000.0), 2))
    return result, report, q[:, 18:22].astype("f")


def realign32(directory, job, model_path, check=lambda: None):
    """Read-only pass for a completed motion. Caller publishes its own copy."""
    root = Path(directory)
    filename = root / "motion.npz"
    with np.load(filename, allow_pickle=False) as z:
        motion = dict(z)
    params = job.get("params") or {}
    if not params.get("contact32", True):
        return motion, {"status": "disabled"}, None
    from ..multishot.timeline import validity
    from ..multishot import shot_map28

    pack = _evidence(root, job, motion, check)
    n = len(motion["poses"])
    if pack is None:
        ev = {}
        hw = None
        blocks = shot_map28.ranges(None, validity(motion.get("valid_frames"), n), [])
    else:
        ev, hw, blocks = pack
    held = None
    if params.get("capture_style") == "anime":
        held = np.r_[False, (np.diff(motion["poses"], axis=0) == 0).all((1, 2))]
    result, report, ref = refine32(motion, model_path, ev, hw, blocks, check, held)
    if ref is not None:
        for a, b in ev.get("hold31", ()):
            if np.all(motion["poses"][a:b, 16:22] == motion["poses"][a - 1, 16:22]):
                result["poses"][a:b, 16:22] = result["poses"][a - 1, 16:22]
        prev = _prior(root, filename, n)
        if prev is not None:
            ref = prev
    return result, report, ref


def finish32(root, filename, motion, path, options, check, ev, first, body, blocks, held=None):
    if not options.get("contact32", True):
        return motion, {"status": "disabled"}, None
    n = len(motion["poses"])
    try:
        lens = _lens(root, options, ev, first, n, body)
    except _BAD:
        lens = None
    pieces = []
    hw, cuts = lens or (None, [])
    for a, b in blocks:
        bounds = [a] + sorted(set(i for i in cuts if a < i < b)) + [b]
        pieces.extend(zip(bounds, bounds[1:]))
    try:
        result, report, ref = refine32(motion, path, ev, hw, pieces, check, held)
    except _BAD as exc:
        return motion, {"status": "unavailable", "reason": str(exc)[:160]}, None
    if ref is not None:
        prev = _prior(root, filename, n)
        if prev is not None:
            ref = prev
    return result, report, ref
