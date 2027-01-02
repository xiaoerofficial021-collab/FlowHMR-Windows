"""Camera-side framing for single-character clips.

All corrections are relative to the *source* camera and source motion's metric
world.  A PMX sample is explicitly converted back to that world by the sender.
No world joints, character translations, cuts, visibility or hand keys are edited.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import project
from .fixed_camera_refinement import MH, SM, body_evidence

# Eye midpoint, two shoulders, both arms, hips, knees and ankles.  Wrists are
# held out; a wave or erroneous finger/arm track must not steer a camera.
_WEIGHT = np.array([4.0, 1.85, 1.85, 0.20, 0.20, 0.0, 0.0, 1.0, 1.0, 0.13, 0.13, 0.06, 0.06])
_ANCHOR = np.array([0, 1, 2, 7, 8])
_MAX_SAMPLES = 1200


def _observed(points, k, supported, hw):
    count = len(points)
    image, visible, _ = body_evidence(points, k, supported, hw)
    eyes, depth = project(np.broadcast_to(np.eye(4), (count, 4, 4)), k, points[:, 1:3])
    head = eyes.mean(axis=1)
    seen = supported & (depth > 0.05).all(1) & (head > 0).all(1) & (head < np.asarray(hw)[::-1]).all(1)
    return np.concatenate([head[:, None], image], 1), np.concatenate([seen[:, None], visible], 1)


def _shot_fit(xyz, k, target, seen, hw, *, subject=True):
    """Robust shot-constant optical transform with a disjoint validation fold."""
    train = np.arange(len(xyz)) % 3 != 1
    held = ~train
    short = float(min(hw))
    length = float(np.median(xyz[:, _ANCHOR, 2]))
    if not np.isfinite(length) or length < 0.1 or np.min(xyz[:, :, 2]) < 0.06:
        return None
    base = np.median(xyz[:, _ANCHOR], axis=(0, 1))
    limit = min(length * 0.39, 0.63 * float(np.min(xyz[:, :, 2]))) if subject else 0.14 * length
    limit = max(0.001, limit)
    tilt = np.deg2rad([12.0, 7.0, 8.0] if subject else [4.0, 3.0, 3.0])
    shift = np.array([0.24 * length, 0.32 * length, limit])
    limits = np.r_[shift, tilt]
    weight = _WEIGHT.copy()
    if not subject:
        weight[0] = 0.0
        weight[3:5] = 0.08
        weight[9:] = 0.50
    anchor = np.flatnonzero(weight >= 0.95)
    mask = seen & (weight > 0)[None, :]
    check = held[:, None] & mask
    test = check[:, anchor]
    if not np.any(test) or not mask[train].any():
        return None

    def pose(u):
        x = u * limits
        matrix = Rotation.from_rotvec(x[3:]).as_matrix()
        return matrix, base - matrix @ base + x[:3]

    def pixels(u):
        rot, offset = pose(u)
        z = xyz @ rot.T + offset
        p = np.einsum("tij,tkj->tki", k, z)
        return p[:, :, :2] / np.maximum(0.055, p[:, :, 2:]) - target

    scale = 540.0 / short
    sel = train[:, None] & mask
    penalty = np.sqrt(len(xyz)) * np.array([3.0, 3.0, 6.0, 7.0, 12.0, 8.0])
    normal = np.sqrt(weight)[None, :, None] * scale

    def objective(u):
        residual = pixels(u)
        return np.r_[(residual * normal)[sel].ravel(), u * penalty]

    start = np.zeros(6)
    sol = least_squares(
        objective,
        start,
        bounds=(-1.0, 1.0),
        loss="soft_l1",
        f_scale=10.0,
        ftol=5.0e-6,
        xtol=5.0e-6,
        max_nfev=30,
    )
    mat, trans = pose(sol.x)
    if np.min(xyz @ mat[2] + trans[2]) < 0.06:
        return None
    old, new = [np.linalg.norm(pixels(x), axis=2) for x in (start, sol.x)]
    before = old[:, anchor][test]
    after = new[:, anchor][test]
    if not np.isfinite(after).all():
        return None
    m0, m1 = np.median(before), np.median(after)
    p0, p1 = np.percentile(before, 90), np.percentile(after, 90)
    if (
        m1 > m0 - max(0.7 / scale, m0 * 0.025)
        or p1 > p0 * 1.08 + 1.8 / scale
        or np.median(new[mask]) >= np.median(old[mask])
    ):
        return None
    # Do not enlarge an already off-screen arm just to match the torso.
    wrists = seen[:, [5, 6]]
    if wrists.any():
        pred = (pixels(sol.x) + target)[:, [5, 6]]
        src = (pixels(start) + target)[:, [5, 6]]
        xy = np.asarray(hw)[::-1]
        lost = lambda q: np.mean((np.maximum(-q, q - xy) > 0.028 * short).any(2)[wrists])
        if lost(pred) > lost(src) + 0.12:
            return None
    return (
        mat,
        trans,
        dict(
            test_before_px=round(float(m0), 3),
            test_after_px=round(float(m1), 3),
            p90_before_px=round(float(p0), 3),
            p90_after_px=round(float(p1), 3),
            translation_m=trans.tolist(),
            rotation=mat.tolist(),
            rotation_degrees=np.rad2deg(sol.x[3:] * tilt).tolist(),
        ),
    )


def _samples(spec, count):
    step = spec.get("step") if isinstance(spec, dict) else None
    if type(step) is not int or step < 1 or step > count or (count + step - 1) // step > _MAX_SAMPLES:
        raise ValueError("角色机位采样范围无效")
    f = np.arange(0, count, step, dtype=int)
    data = np.asarray(spec.get("data"), dtype=float)
    if data.shape != (len(f), 13, 3) or not np.isfinite(data).all() or np.max(np.abs(data)) > 1.0e5:
        raise ValueError("角色机位需要完整的角色骨架")
    return f, data


def fit_actor(cam, points, k, spec, visible):
    """Fit sparse, source-normalized PMX samples. Decline unsupported shots."""
    count = len(cam.RT)
    f, data = _samples(spec, count)
    if points.shape != (count, 70, 3) or k.shape != (count, 3, 3) or np.shape(visible) != (count,):
        raise ValueError("角色机位需要完整骨架和原片观测")
    good = cam.camera_valid & np.asarray(visible, bool)
    target, seen = _observed(points[f], k[f], good[f], cam.image_size_hw)
    valid = good[f] & (seen[:, _ANCHOR].sum(1) >= 3)
    output = cam.RT.astype(np.float64, copy=True)
    rows = []
    for sid in np.unique(cam.shot_ids[cam.camera_valid]):
        sample = valid & (cam.shot_ids[f] == sid)
        row = dict(shot_id=int(sid), samples=int(sample.sum()), applied=False)
        rows.append(row)
        if sample.sum() < 6:
            continue
        rt = cam.RT[f[sample]]
        xyz = np.einsum("tij,tkj->tki", rt[:, :3, :3], data[sample]) + rt[:, None, :3, 3]
        fit = _shot_fit(xyz, cam.K[f[sample]], target[sample], seen[sample], cam.image_size_hw)
        if fit is None:
            continue
        rot, trans, report = fit
        ix = cam.camera_valid & (cam.shot_ids == sid)
        output[ix, :3, :] = rot @ cam.RT[ix, :3, :]
        output[ix, :3, 3] += trans
        row.update(report, applied=True)
    return replace(cam, RT=output), dict(
        method="pmx_torso_head_per_shot_rigid_31",
        shots=rows,
        modified_motion=False,
        measured_physical_camera=False,
    )


def fit_for_job(root, cam, source, spec):
    """Shared read-only endpoint and export path. No writes to task artifacts."""
    from .timeline import source_body_visibility

    root = Path(root)
    if (root / "scene.json").exists():
        raise ValueError("角色机位仅支持单人任务")
    n = len(cam.RT)
    _samples(spec, n)
    paths = list((root / "input").glob("*.observations.npz"))
    unchanged = (
        cam,
        dict(
            method="pmx_torso_head_per_shot_rigid_31",
            shots=[],
            modified_motion=False,
            measured_physical_camera=False,
            reason="missing_frame_aligned_observations",
        ),
    )
    if len(paths) != 1:
        return unchanged
    try:
        with np.load(paths[0], allow_pickle=False) as z:
            if not np.array_equal(z["source_frames"], np.arange(n) + cam.track_start):
                return unchanged
            p, k = z["points"], z["K"]
        if p.shape != (n, 70, 3) or k.shape != (n, 3, 3):
            return unchanged
        visible = np.asarray(source_body_visibility(cam, source), dtype=bool)
        observations = source.get("source", {}).get("observation_support", {}).get("ranges")
        if observations:
            keep = np.zeros(n, bool)
            for a, b in observations:
                keep[max(0, a - cam.track_start) : max(0, b - cam.track_start)] = True
            visible &= keep
        return fit_actor(cam, p, k, spec, visible)
    except (OSError, KeyError, ValueError, FloatingPointError, np.linalg.LinAlgError):
        return unchanged
