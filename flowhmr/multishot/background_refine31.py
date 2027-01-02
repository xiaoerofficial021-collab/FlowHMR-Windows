"""Optical corrections from the background of a single video.

Assumptions: approximately distant scenery and a small residual camera motion.
Use disjoint temporal baselines for estimation and validation. Never infer camera
motion from body motion, never bridge cuts, and never change actor trajectories.
"""

from collections import deque
from dataclasses import replace

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from .camera import project
from .fixed_camera_refinement import body_evidence, SM


def _mask(h, w, xy):
    mask = np.zeros((h, w), np.uint8)
    # Screen recordings: top search/status, bottom captions and icons.
    portrait = h > 1.44 * w
    mask[
        round(h * (0.107 if portrait else 0.094)) : round(h * (0.72 if portrait else 0.77)),
        round(0.03 * w) : round(0.966 * w),
    ] = 255
    mask[round(0.46 * h) :, round(0.848 * w) :] = 0
    if not np.isfinite(xy[[1, 2, 5, 6, 9, 10]]).all():
        return mask * 0
    xy = np.clip(xy, -3 * max(h, w), 4 * max(h, w))
    shoulder = np.linalg.norm(xy[5] - xy[6])
    eyes = xy[1:3].mean(0)
    neck = xy[5:7].mean(0)
    rad = max(0.063 * min(h, w), 0.6 * shoulder, 2.7 * np.linalg.norm(xy[1] - xy[2]))
    profile = shoulder < 0.83 * np.linalg.norm(neck - eyes)
    if profile:
        rad = max(rad, 0.83 * np.linalg.norm(neck - eyes))
        # In profile the eyes are near the silhouette; the back of the head
        # and hair can fill the opposite half of the image.
        if np.isfinite(xy[3:5]).all():
            skull = xy[3:5].mean(0)
            cv2.line(
                mask,
                tuple(eyes.astype(int)),
                tuple((skull + (skull - eyes) * 1.25).astype(int)),
                0,
                int(1.92 * rad),
            )
        cv2.line(mask, tuple(neck.astype(int)), tuple(xy[9:11].mean(0).astype(int)), 0, int(1.72 * rad))
    pt = lambda j: tuple(np.rint(xy[j]).astype(int))
    cv2.circle(mask, tuple(np.rint(xy[1:3].mean(0)).astype(int)), int(rad), 0, -1)
    for a, b in [
        (5, 6),
        (5, 7),
        (7, 62),
        (6, 8),
        (8, 41),
        (9, 11),
        (10, 12),
        (11, 13),
        (12, 14),
        (5, 9),
        (6, 10),
    ]:
        if np.isfinite(xy[[a, b]]).all():
            cv2.line(mask, pt(a), pt(b), 0, int(max(15, 0.83 * rad)))
    cv2.fillConvexPoly(mask, cv2.convexHull(xy[[5, 6, 9, 10]].astype(np.int32)), 0)
    for j in (41, 62):
        if np.isfinite(xy[j]).all():
            cv2.circle(mask, pt(j), int(0.73 * rad), 0, -1)
    return mask


def _link(left, right, radius):
    """Estimate residual flow after the *existing* camera, in equivalent pixels."""
    A, _, pts, K0, rt0, depth = left
    B, mask, _, K1, rt1, _ = right
    if pts is None or len(pts) < 10:
        return
    H, W = B.shape
    q, a, e = cv2.calcOpticalFlowPyrLK(A, B, pts, None, winSize=(15, 15), maxLevel=3)
    if q is None:
        return
    back, b, _ = cv2.calcOpticalFlowPyrLK(B, A, q, None, winSize=(15, 15), maxLevel=3)
    good = (
        a[:, 0].astype(bool)
        & b[:, 0].astype(bool)
        & (e[:, 0] < 18.0)
        & (np.linalg.norm(back - pts, axis=1) < 1.25)
        & (q >= 0).all(1)
        & (q < [W, H]).all(1)
    )
    idx = np.flatnonzero(good)
    idx = idx[mask[q[idx, 1].astype(int), q[idx, 0].astype(int)] > 0]
    if len(idx) < 10:
        return
    p = pts[idx].astype(np.float64)
    q = q[idx].astype(np.float64)
    mat, inliers = cv2.estimateAffinePartial2D(p, q, ransacReprojThreshold=1.6, maxIters=250, confidence=0.99)
    if mat is None:
        return
    keep = inliers[:, 0].astype(bool)
    support = keep.sum()
    if support < 10 or support < 0.49 * len(idx):
        return
    p, q = p[keep], q[keep]
    # Distributed support matters more than a dense patch on hair or a badge.
    extent = (np.percentile(p, 95, 0) - np.percentile(p, 5, 0)) / [W, H]
    if max(extent) < 0.27 or np.prod(extent) < 0.032:
        return
    spread = np.linalg.norm(extent * [W, H]) / radius
    # Reproject rays through the old camera. A constant-depth proxy only
    # matters for translation; large existing parallax is left to VGGT.
    ray = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K0).T
    cam = (ray * depth - rt0[:3, 3]) @ rt0[:3, :3] @ rt1[:3, :3].T + rt1[:3, 3]
    if np.min(cam[:, 2]) < 0.08:
        return
    pix = cam @ K1.T
    pred = pix[:, :2] / pix[:, 2:]
    residual = q - pred
    fx, fy = K1[0, 0], K1[1, 1]
    x, y = (cam[:, :2] / cam[:, 2:]).T
    # Small yaw, pitch, roll and log focal changes about the principal point.
    X = np.stack([1 + x * x, x * y * fx / fy, -y * fx / radius, x * fx / radius], 1)
    Y = np.stack([x * y * fy / fx, 1 + y * y, x * fy / radius, y * fy / radius], 1)
    design = np.vstack([X, Y])
    rhs = residual.T.ravel()
    reg = max(0.0, 0.83 - spread) * 0.26 + 0.001
    u = np.linalg.solve(design.T @ design + np.diag([0.0, 0.0, reg, reg]) * support, design.T @ rhs)
    fit = np.linalg.norm((design @ u - rhs).reshape(2, -1), axis=0)
    if np.median(fit) > 1.1 or np.linalg.norm(u[:2]) > 0.20 * min(W, H) or np.max(abs(u[2:])) > 0.16 * radius:
        return
    weight = min(1.0, support / 38.0) * min(1.0, spread) * np.sqrt(support / len(idx))
    return u, max(0.06, weight)


def _solve(n, links):
    """Bounded-degree temporal graph with robust link weights; no drift integral."""
    a, b, y, weight = zip(*links)
    y = np.asarray(y)
    rows = np.repeat(np.arange(len(a)), 2)
    D = coo_matrix(
        (np.tile([-1.0, 1.0], len(a)), (rows, np.stack([a, b], axis=1).ravel())), shape=(len(a), n)
    ).tocsc()
    d2 = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    smooth = 0.14 * (d2.T @ d2) + diags(np.full(n, 0.0004), format="csc")
    w = np.asarray(weight)
    for _ in range(3):
        W = D.T @ diags(w)
        sol = spsolve((W @ D + smooth).tocsc(), W @ y)
        error = np.linalg.norm(D @ sol - y, axis=1)
        w = weight / np.maximum(1.0, error / 1.25)
    return sol - sol.mean(0)


def _propose(cam, idx, path, radius, ratio):
    rt = cam.RT[idx].astype(float, copy=True)
    k = cam.K[idx].astype(float, copy=True)
    x, y, roll, lens = path.T
    k[:, [0, 1], [0, 1]] *= np.exp(lens[:, None] / radius)
    angle = np.c_[-y / ratio[1] / k[:, 1, 1], x / ratio[0] / k[:, 0, 0], roll / radius]
    rt[:, :3, :] = Rotation.from_rotvec(angle).as_matrix() @ rt[:, :3, :]
    return rt, k


def _run(cam, ids, samples, images, uv, depth, target, visible, joints, check, output, report):
    row = dict(
        shot_id=int(cam.shot_ids[ids[0]]),
        start=int(ids[0]),
        frames=len(ids),
        applied=False,
        reason="insufficient_background",
    )
    report.append(row)
    radius = None
    history = deque(maxlen=30)
    train = []
    test = []
    for i, frame in enumerate(samples):
        check()
        j, gray = next(images)
        if j != frame or gray is None:
            raise ValueError("背景图像序列与动作不一致")
        H, W = gray.shape
        radius = 0.34 * max(W, H)
        ratio = np.array([W, H]) / np.asarray(cam.image_size_hw)[::-1]
        mask = _mask(H, W, uv[frame] * ratio)
        pts = cv2.goodFeaturesToTrack(gray, 220, 0.003, 6, mask=mask)
        K = cam.K[frame].astype(float, copy=True)
        K[:2] *= ratio[:, None]
        packet = (gray, mask, pts[:, 0] if pts is not None else None, K, cam.RT[frame], depth[frame])
        for span in (1, 3, 8, 17, 30):
            if span > i:
                continue
            link = _link(history[-span], packet, radius)
            if link is not None:
                (test if span in (3, 17) else train).append((i - span, i, *link))
        history.append(packet)
    n = len(samples)
    row.update(samples=n, links=len(train), validation_links=len(test))
    if len(train) < max(5, 0.7 * n) or len(test) < max(2, 0.31 * n):
        return
    nodes = np.unique(np.asarray([x[:2] for x in train]))
    if len(nodes) < 0.78 * n or np.diff(nodes).max() > 4:
        return
    sol = _solve(n, train)
    if not np.isfinite(sol).all():
        return
    # A recording can start with a thumbnail rapidly expanding into the
    # player. Do not turn that short UI transition into a large zoom or let
    # it invalidate all the subsequent motion in the shot.
    if n >= 35:
        for edge in (sol, sol[::-1]):
            if np.max(abs(np.diff(edge[:4, 3]))) > 0.041 * radius:
                peak = np.flatnonzero(abs(np.diff(edge[:7, 3])) > 0.011 * radius)
                end = 1 + int(peak[-1])
                edge[:end] = edge[end]
                row["terminal_transition_held"] = True
        sol -= sol.mean(0)
    # Check unseen optical baselines, never held-out hands.
    a, b, y, w = zip(*test)
    e0 = np.linalg.norm(y, axis=1)
    e1 = np.linalg.norm(sol[list(b)] - sol[list(a)] - y, axis=1)
    old, new = np.average(np.minimum(e0, 16), weights=w), np.average(np.minimum(e1, 16), weights=w)
    row.update(
        held_out_before_px=round(float(old), 3), held_out_after_px=round(float(new), 3), reference_hw=[H, W]
    )
    delta = np.ptp(sol, axis=0)
    if (
        old < 0.55
        or new > old * 0.66
        or (new > 2.0 and new > old * 0.47)
        or np.percentile(e1, 85) > np.percentile(e0, 85) + 0.3
        or np.max(delta[:2]) > 0.21 * min(W, H)
        or np.max(delta[2:]) > 0.18 * radius
        or np.max(np.linalg.norm(np.diff(sol, axis=0), axis=1)) > 0.045 * min(W, H)
    ):
        row["reason"] = "unconfirmed_or_static"
        return
    path = np.stack([np.interp(ids, samples, x) for x in sol.T], 1)
    rt, k = _propose(cam, ids, path, radius, ratio)
    # Verify torso reprojection to avoid doubling camera motion absorbed by
    # the body solver. This is a veto, not a fit to the body.
    trunk = np.isin(SM, [16, 17, 1, 2])
    ok = visible[ids] & trunk
    if not ok.any():
        return

    def err(RT, K):
        projected, d = project(RT, K, joints[ids][:, SM])
        e = np.where(d > 0.05, np.linalg.norm(projected - target[ids], axis=2), np.inf)
        return np.percentile(e[ok], [50, 90])

    before, after = err(cam.RT[ids], cam.K[ids]), err(rt, k)
    short = float(min(cam.image_size_hw))
    if not np.isfinite(after).all() or np.any(
        after > before + np.maximum([0.012 * short, 0.022 * short], before * 0.15)
    ):
        row["reason"] = "would_double_body_motion"
        return
    output[0][ids] = rt
    output[1][ids] = k
    row.update(
        applied=True,
        reason="verified_background_motion",
        pan_range_px=(delta[:2] / ratio).round(2).tolist(),
        roll_range_deg=round(float(np.rad2deg(delta[2] / radius)), 3),
        zoom_range_pct=round(float(np.expm1(delta[3] / radius) * 100), 3),
        torso_before_px=before.round(2).tolist(),
        torso_after_px=after.round(2).tolist(),
    )


def refine_background(cam, points, k, joints, eligible, frame_source, check=lambda: None):
    """frame_source(indices) yields (track-relative frame, gray image) in order."""
    report = dict(method="held_out_background_rays_31", runs=[], applied=False)
    target, visible, _ = body_evidence(points, k, eligible, cam.image_size_hw)
    uv, _ = project(np.broadcast_to(np.eye(4), (len(k), 4, 4)), k, points)
    _, z = project(cam.RT, cam.K, joints[:, [1, 2, 16, 17]])
    depth = np.median(z, axis=1)
    valid = cam.camera_valid & eligible & np.isfinite(depth) & (depth > 0.2)
    boundaries = np.flatnonzero(np.diff(valid) | (np.diff(cam.shot_ids) != 0)) + 1
    runs = []
    for ids in np.split(np.arange(len(k)), boundaries):
        if len(ids) < 18 or not valid[ids[0]]:
            continue
        d = np.median(depth[ids])
        if np.linalg.norm(np.ptp(cam.centers[ids], 0)) > 0.17 * d:
            continue
        step = min(3, max(1, (len(k) + 1799) // 1800))
        samples = np.unique(np.r_[ids[::step], ids[-1]])
        runs.append((ids, samples))
    if not runs:
        return cam, report
    output = (cam.RT.astype(float, copy=True), cam.K.astype(float, copy=True))
    images = iter(frame_source(np.concatenate([samples for _, samples in runs])))
    try:
        for ids, samples in runs:
            _run(cam, ids, samples, images, uv, depth, target, visible, joints, check, output, report["runs"])
    finally:
        if hasattr(images, "close"):
            images.close()
    report["applied"] = any(row["applied"] for row in report["runs"])
    if report["applied"]:
        return replace(cam, RT=output[0], K=output[1]), report
    return cam, report


def read_video(video, first, indices, check):
    cap = cv2.VideoCapture(str(video))
    try:
        cur = int(indices[0])
        if first + cur and not cap.set(cv2.CAP_PROP_POS_FRAMES, first + cur):
            raise ValueError("背景帧索引不可用")
        for f in indices:
            check()
            while cur < f:
                if not cap.grab():
                    raise ValueError("缺少原片帧")
                cur += 1
            ok, im = cap.read()
            if not ok:
                raise ValueError("缺少原片帧")
            cur += 1
            h, w = im.shape[:2]
            if max(h, w) > 600:
                size = tuple(np.rint(np.array([w, h]) * 600 / max(h, w)).astype(int))
                im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
            yield f, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
