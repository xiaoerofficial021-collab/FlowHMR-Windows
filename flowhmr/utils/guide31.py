"""Frame-aligned, local image measurements for the character solver.

The packet is deliberately separate from the public PMX motion stream.  It is
never used as a camera file.  Coordinates are unscaled source pixels and
measured flags refer to the actor's anatomical left/right in that order.
"""

from pathlib import Path
from zipfile import BadZipFile
import numpy as np


def enabled(job):
    return bool(job.get("status") == "done" and (job.get("params") or {}).get("image_fit31"))


def packet(directory, job):
    if not enabled(job):
        return None
    from .arm_anchor31 import observations31, projector31
    from ..multishot.preview_keypoints import _read_aux, _order

    root = Path(directory)
    n = int(job["num_frames"])
    if n < 1 or n > 108000:
        return None
    # Never start scene detection, inference or reconstruction during a seek.
    from ..multishot.shot_map28 import VERSION, video_assets

    params = job["params"]
    first = int((job.get("track_range") or (0,))[0])
    video = video_assets(root, n)[0].stat()
    with np.load(root / "motion_review/shot_map.npz", allow_pickle=False) as z:
        if not np.array_equal(z["key"], [VERSION, video.st_size, video.st_mtime_ns, first, n]):
            return None
        cuts = z["cuts"]
        blank = z["blank"].astype(bool)
    if blank.shape != (n,) or cuts.ndim != 1 or not len(cuts) or cuts[0] != 0 or cuts[-1] != n:
        return None
    obs = observations31(root, job)
    if obs is None or obs.shape != (n, 70, 3):
        return None
    proj = projector31(root, job)
    if proj is None or proj.shape != (n, 3, 4):
        return None
    raw = (
        root
        / "input"
        / ("input_sam3d_feat" + ("_static" if params.get("static_camera") else "") + ".pt.observations.npz")
    )
    with np.load(raw, allow_pickle=False) as z:
        k = z["K"]
        points = z["points"]
    lens = k[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    valid = (
        ~blank
        & (obs[:, :, 2] > 0).any(1)
        & np.isfinite(proj).all((1, 2))
        & (np.linalg.norm(proj[:, 2, :3], axis=1) > 0.95)
    )
    if not valid.any():
        return None
    cut = np.zeros(n, "f")
    boundaries = set(cuts.tolist()) | set((job.get("motion_detail28") or {}).get("cuts") or [])
    with np.load(root / "input/input_bbox.npz", allow_pickle=False) as z:
        if "shot_ranges" in z:
            boundaries.update(int(a) - first for a in z["shot_ranges"][:, 0])
    for i in boundaries:
        if isinstance(i, (int, np.integer)) and 0 <= i < n:
            cut[i] = 1
    cut[1:][valid[1:] != valid[:-1]] = 1
    # A transfer held at a cut must stay frozen even on the target rig.
    # Sentinels are discontinuities for the contact solver as well.
    if blank.any():
        with np.load(root / "motion.npz", allow_pickle=False) as z:
            poses = z["poses"]
            held = np.r_[False, (np.abs(np.diff(poses, axis=0)) < 1e-6).all((1, 2))]
        cut[blank & held] = 2
    obs[~valid] = 0
    proj[~valid] = 0
    aux = _read_aux(root, first, points, k) if params.get("hamer") else None
    context = root / "input/input_seed_motion28_context.npz"
    measured = np.zeros((n, 2), "f")
    reliability = np.zeros((n, 2), "f")
    if aux is not None and context.is_file():
        try:
            with np.load(context, allow_pickle=False) as z:
                if int(z["first"]) == first and all(
                    z[s].shape == (n, 2) for s in ("measured", "reliability", "valid")
                ):
                    measured[:] = z["measured"].astype(bool) & z["valid"].astype(bool)
                    reliability[:] = np.clip(z["reliability"], 0, 1)
        except (OSError, TypeError, ValueError, KeyError, EOFError, BadZipFile):
            pass
    xy = np.zeros((n, 2, 21, 2), "f")
    for s, wrist in enumerate((62, 41)):
        coarse = obs[:, _order(wrist)]
        xy[:, s] = coarse[:, :, :2]
        # No inferred/padded joint may trigger paired contact by itself.
        if aux is None:
            continue
        v = aux[:, s]
        with np.errstate(invalid="ignore"):
            span = np.ptp(v, axis=1).max(1)
            ok = (
                np.isfinite(v).all((1, 2))
                & valid
                & (coarse[:, 0, 2] > 0)
                & (span > 9.0)
                & (span < np.max(lens[:, 2:], axis=1) * 1.9)
                & (np.linalg.norm(v[:, 0] - coarse[:, 0, :2], axis=-1) < 0.48 * span)
            )
        xy[ok, s] = v[ok]
        measured[~ok, s] = 0
        reliability[~ok, s] = 0
    arrays = (xy, measured, reliability, cut, obs, proj, lens)
    return np.nan_to_num(
        np.concatenate([a.ravel() for a in arrays]).astype("<f4", copy=False),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).tobytes()
