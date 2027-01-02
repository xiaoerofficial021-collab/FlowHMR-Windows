"""Conservative ankle pitch detail for FlowHMR-Windows 0.5.1, fixed shots at 30 fps.

Use the existing SAM 3D Body estimates; there is no separate foot model.
Each edit needs sustained, in-frame evidence. Never bridge detector gaps.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation


def _array(x):
    return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _length(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x / np.maximum(_length(x)[..., None], 1e-9)


def _angle(a, b):
    return np.rad2deg(np.arctan2(_length(np.cross(a, b)), (a * b).sum(axis=-1)))


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def _source(points, K, observed, hw, side):
    # MHR order: knee, ankle, first toe, fifth toe, heel.
    toe = 15 + 3 * side
    xyz = points[:, [11 + side, 13 + side, toe, toe + 1, toe + 2]].astype(float)
    ok = observed & np.isfinite(xyz).all(axis=(1, 2)) & (xyz[..., 2] > 0.05).all(axis=1)
    ok &= np.isfinite(K).all(axis=(1, 2)) & (K[:, 0, 0] > 0) & (K[:, 1, 1] > 0)
    xyz[~ok] = 0
    uvw = xyz @ np.where(ok[:, None, None], K, 0).swapaxes(1, 2)
    uv = uvw[..., :2] / np.maximum(uvw[..., 2:], 1e-8)
    ok &= ((uv > 2) & (uv < np.asarray(hw)[::-1] - 2)).all(axis=(1, 2))
    foot_px = _length(uv[:, 2:4].mean(axis=1) - uv[:, 4])
    ok &= (foot_px >= 14) & (_length(uv[:, 0] - uv[:, 1]) >= 18)
    up = xyz[:, 0] - xyz[:, 1]
    forward = xyz[:, 2:4].mean(axis=1) - xyz[:, 4]
    shin, span = _length(up), _length(forward)
    ok &= (shin > 1e-6) & (span > 0.22 * shin) & (span < 0.90 * shin)
    ok &= _length(xyz[:, 1] - xyz[:, 4]) < 0.8 * span
    ok &= _length(xyz[:, 2] - xyz[:, 3]) < 0.75 * span
    if ok.any():
        for lengths in (shin, span):
            reference = np.median(lengths[ok])
            ok &= (lengths >= 0.68 * reference) & (lengths <= 1.32 * reference)
            if not ok.any():
                break
    measured = _angle(up, forward)
    ok &= (measured >= 35) & (measured <= 162)
    # A jump in relative pitch or heading often denotes a mismatched foot.
    jump = ((np.abs(np.diff(measured)) > 24) | (_angle(forward[:-1], forward[1:]) > 45)) & ok[:-1] & ok[1:]
    ok[:-1] &= ~jump
    ok[1:] &= ~jump
    return measured, ok


def _detail(measured, predicted, valid, contacts):
    """Angles in degrees. Estimate the offset per visible run, using stance if available."""
    delta = np.zeros(len(measured))
    planted = contacts.min(axis=-1) >= 0.55
    for a, b in _runs(valid):
        if b - a < 9:
            continue
        stance = planted[a:b]
        if stance.all():
            continue
        raw = measured[a:b]
        smooth = gaussian_filter1d(median_filter(raw, size=3, mode="nearest"), 0.85, mode="nearest")
        residual = smooth - predicted[a:b]
        ref = stance if stance.sum() >= 5 else np.ones_like(stance)
        # Heel-to-forefoot (SAM) and ankle-to-toebase (SMPL-H) have different
        # anatomical zeroes. Only the extra motion from a shared baseline matters.
        err = residual - np.median(residual[ref])
        motion = smooth - np.median(smooth[ref])
        # Reject high-frequency jitter and never flatten stronger existing motion.
        noise = median_filter(np.abs(raw - smooth), size=5, mode="nearest")
        eligible = (
            ~stance
            & (noise < 3.5)
            & (np.abs(motion) > 3.0)
            & (np.abs(err) > 2.0)
            & (np.abs(err) < 45)
            & (err * motion > 0)
        )
        weight = np.where(contacts[a:b].max(axis=-1) >= 0.55, 0.35, 1.0)
        for sign in (-1, 1):
            for i, j in _runs(eligible & (sign * err > 0)):
                if j - i < 3:
                    continue
                # Fade the adjustment back to the untouched pose at each edge.
                edge = np.minimum(np.arange(1, j - i + 1), np.arange(j - i, 0, -1))
                fade = np.minimum(edge / 3.0, 1.0)
                extra = np.minimum(np.abs(err[i:j]), np.abs(motion[i:j])) - 2.0
                gain = np.minimum(0.50 * extra, 8.0) * weight[i:j]
                delta[a + i : a + j] = sign * fade * gaussian_filter1d(gain, 0.70, mode="nearest")
    return delta


def _refine(output, body_model, points, K, observed, hw):
    pose, contacts = output["rot6d"], output["foot_contacts"]
    n = pose.shape[1]
    if (
        n < 9
        or tuple(pose.shape) != (1, n, 52, 6)
        or tuple(contacts.shape) != (1, n, 4)
        or np.shape(points) != (n, 70, 3)
        or np.shape(observed) != (n,)
        or np.shape(K) not in ((3, 3), (n, 3, 3))
        or np.shape(hw) != (2,)
    ):
        raise ValueError("片段过短或观测与动作尺寸不匹配")
    K = np.broadcast_to(np.asarray(K, float), (n, 3, 3))
    observed = np.asarray(observed, bool)
    contacts = np.clip(_array(contacts)[0].astype(float), 0, 1)
    shape = output["shapes"].reshape(1, -1)
    tensor = hasattr(pose, "detach")
    if tensor:
        import torch

        with torch.no_grad():
            rest = _array(body_model.compute_j_shaped(shape.to(body_model.j_template)))[0]
    else:
        rest = np.asarray(body_model.compute_j_shaped(shape))[0]
    if rest.ndim != 2 or rest.shape[0] < 12 or rest.shape[1] != 3 or not np.isfinite(rest[:12]).all():
        raise ValueError("参考骨架不可用")
    angles = _array(pose[0, :, 7:9]).astype(float)
    edited = None
    stats = []
    for s, label in enumerate(("左", "右")):
        measured, ok = _source(np.asarray(points), K, observed, hw, s)
        fc = contacts[:, 2 * s : 2 * s + 2]
        ok &= np.isfinite(fc).all(1) & np.isfinite(angles[:, s]).all(1)
        # FlowHMR uses interleaved 3x2 matrix columns. Work entirely in the
        # knee's frame; root orientation and camera tilt cancel from the angle.
        pair = np.where(ok[:, None], angles[:, s], 0).reshape(n, 3, 2)
        x = _unit(pair[..., 0])
        z = _unit(np.cross(x, pair[..., 1]))
        R = np.stack((x, np.cross(z, x), z), axis=-1)
        up = _unit(rest[4 + s] - rest[7 + s])
        forward = R @ _unit(rest[10 + s] - rest[7 + s])
        axis = np.cross(up, forward)
        predicted = _angle(up, forward)
        ok &= (_length(axis) > 0.30) & (predicted > 30) & (predicted < 165)
        delta = _detail(measured, predicted, ok, fc)
        ids = np.flatnonzero(delta)
        stats.append(f"{label}脚有效 {ok.sum()}/{n}，调整 {len(ids)} 帧，最大 {np.abs(delta).max():.1f}°")
        if not len(ids):
            continue
        turn = Rotation.from_rotvec(_unit(axis[ids]) * np.deg2rad(delta[ids, None])).as_matrix()
        values = (turn @ R[ids])[..., :2].reshape(-1, 6)
        if edited is None:
            edited = pose.clone() if tensor else pose.copy()
        if tensor:
            ids = torch.as_tensor(ids, device=pose.device)
            values = torch.as_tensor(values, dtype=pose.dtype, device=pose.device)
        edited[0, ids, 7 + s] = values
    print("  [foot-signal] " + " / ".join(stats), flush=True)
    if edited is None:
        return output
    result = dict(output, rot6d=edited, body_rot6d=edited[:, :, 1:])
    result.pop("local_joints_positions", None)
    return result


def refine_feet(output, body_model, points, K, observed, hw):
    """Return a new motion only when usable evidence supports ankle changes."""
    try:
        return _refine(output, body_model, points, K, observed, hw)
    except (
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
        FloatingPointError,
    ) as exc:
        print(f"  [foot-signal] 保留原动作，脚踝修正不可用（{exc}）", flush=True)
        return output
