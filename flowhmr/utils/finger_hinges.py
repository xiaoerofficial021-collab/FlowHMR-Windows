"""Optional animation constraints for middle and distal finger joints.

Measure the actual incoming and outgoing shafts in the parent's local space.
ROM 2.5 constrained a bone's rotation about its own rest axes. The rest chain
itself is not straight. Factoring it out is essential to avoid a lateral kink.
Tolerances describe a stylised rig, not a clinical range of motion.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from flowhmr.utils.fine_hands import from6


def _unit(a):
    n = np.linalg.norm(a)
    if not np.isfinite(n) or n < 1.0e-7:
        raise ValueError("degenerate axis")
    return a / n


def _basis(direction, palm):
    u = _unit(direction)
    if abs(u @ palm) > 0.72:
        raise ValueError("uncertain finger plane")
    h = _unit(np.cross(u, palm))
    return np.column_stack((u, np.cross(h, u), h))


def _correct(m, incoming, outgoing, terminal, flex, side, wide):
    # Coordinates: +x along the preceding shaft, +y into the palm,
    # +z its hinge. No Euler extraction on wrist/world orientations.
    local = incoming.T @ m @ outgoing
    forward = local[:, :, 0]
    bend = np.degrees(np.arctan2(forward[:, 1], forward[:, 0]))
    sideways = np.degrees(np.arcsin(np.clip(forward[:, 2], -1.0, 1.0)))
    twist = np.degrees(np.arctan2(local[:, 2, 1], local[:, 2, 2]))
    values = np.stack((bend, -sideways, twist), axis=-1)
    target = values.copy()
    if side:
        # The MCP carries real finger spread and remains untouched. A large
        # PIP roll would swing the following DIP out of plane even at zero yaw.
        lat = (0.60 if terminal else 0.70) if wide else 0.40
        roll = (1.8 if terminal else 0.65) if wide else (0.9 if terminal else 0.40)
        target[:, 1] = np.clip(values[:, 1], -lat, lat)
        target[:, 2] = np.clip(values[:, 2], -roll, roll)
    if flex:
        limits = (
            ((-1.5, 86.0) if terminal else (-2.5, 112.0))
            if wide
            else ((-1.0, 81.0) if terminal else (-1.5, 108.0))
        )
        target[:, 0] = np.clip(bend, *limits)
    selected = np.max(np.abs(target - values), axis=1) > 1.0e-4
    ids = np.flatnonzero(selected)
    stats = (
        int((np.abs(target[:, 1] - values[:, 1]) > 1.0e-4).sum()),
        int((np.abs(target[:, 2] - values[:, 2]) > 1.0e-4).sum()),
        int((np.abs(target[:, 0] - values[:, 0]) > 1.0e-4).sum()),
    )
    corrected = None
    if len(ids):
        turn = Rotation.from_euler("ZYX", target[ids], degrees=True).as_matrix()
        corrected = incoming @ turn @ outgoing.T
    return ids, corrected, stats


def constrain_fingers(output, body_model, *, visible=None, enabled=True, side=True, flex=True, wide=True):
    """Adjust only 16 finger joints. Preserve manual edits made after generation."""
    report = dict(
        version="2.7",
        status="off",
        side=bool(side),
        flex=bool(flex),
        skipped=0,
        invalid=0,
        lateral=[0, 0],
        twist=[0, 0],
        bend=[0, 0],
        changed=[0, 0],
    )
    if not enabled or not (side or flex):
        return output, report
    pose = output["rot6d"]
    if pose.ndim != 4 or pose.shape[0] != 1 or tuple(pose.shape[2:]) != (52, 6):
        raise ValueError("Expected one SMPL-H motion")
    n = pose.shape[1]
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
    if hasattr(visible, "detach"):
        visible = visible.detach().cpu().numpy()
    valid = np.ones(n, bool) if visible is None else np.asarray(visible, bool)
    rest = np.asarray(rest, dtype=float)
    if valid.shape != (n,) or rest.ndim != 2 or rest.shape[0] < 52 or rest.shape[1] != 3:
        raise ValueError("Motion, rest skeleton and visibility mismatch")
    report["status"] = "checked"
    frames = np.flatnonzero(valid)
    if not len(frames):
        return output, report
    edited = None
    for hand in range(2):
        first, wrist = 22 + 15 * hand, 20 + hand
        try:
            along = _unit(rest[first + 3] - rest[wrist])
            across = _unit(rest[first] - rest[first + 6])
            if abs(along @ across) > 0.65:
                raise ValueError("uncertain palm normal")
            palm = _unit(np.cross(across, along)) * (1 if hand else -1)
        except ValueError:
            report["skipped"] += 8
            continue
        changed = np.zeros(n, bool)
        for digit in range(4):
            mcp = first + digit * 3
            try:
                a = _basis(rest[mcp + 1] - rest[mcp], palm)
                b = _basis(rest[mcp + 2] - rest[mcp + 1], palm)
                if a[:, 0] @ b[:, 0] < 0.50:
                    raise ValueError("ambiguous bind chain")
            except ValueError:
                report["skipped"] += 2
                continue
            # SMPL-H has no point beyond the terminal joint. The FBX and
            # PMX source convention extends the incoming shaft to the tip.
            for k, incoming in ((1, a), (2, b)):
                j = mcp + k
                cols = raw[frames, j].astype(float).reshape(-1, 3, 2)
                ok = np.isfinite(cols).all((1, 2))
                ok[ok] = np.linalg.norm(np.cross(cols[ok, :, 0], cols[ok, :, 1]), axis=1) > 1.0e-7
                report["invalid"] += int((~ok).sum())
                if not ok.any():
                    continue
                rows = frames[ok]
                try:
                    m = Rotation.from_quat(from6(raw[rows, j])).as_matrix()
                    ids, clean, stats = _correct(m, incoming, b, k == 2, flex, side, wide)
                except ValueError:
                    report["skipped"] += 1
                    continue
                if not len(ids):
                    continue
                for name, count in zip(("lateral", "twist", "bend"), stats):
                    report[name][hand] += count
                if edited is None:
                    edited = pose.clone() if tensor else pose.copy()
                rows = rows[ids]
                changed[rows] = True
                vals = clean[:, :, :2].reshape(-1, 6)
                if tensor:
                    vals = torch.as_tensor(vals, device=pose.device, dtype=pose.dtype)
                    rows = torch.as_tensor(rows, device=pose.device)
                edited[0, rows, j] = vals
        report["changed"][hand] = int(changed.sum())
    if report["skipped"] == 16:
        report["status"] = "skipped"
    if edited is None:
        return output, report
    report["status"] = "applied"
    out = dict(output, rot6d=edited, body_rot6d=edited[:, :, 1:])
    out.pop("local_joints_positions", None)
    return out, report
