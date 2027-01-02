"""Read visible MHR70 hand chains and rigid head landmarks for the source overlay.

The accepted camera and the existing observation support mask are authoritative.
The auxiliary points below are produced by the hand pass, never on preview.
"""

from pathlib import Path
from zipfile import BadZipFile
import numpy as np
from flowhmr.multishot.camera import project
from flowhmr.multishot.runtime import file_revision_digest, array_digest, save_npz

_CACHE = "input_seed_hand_preview.npz"
_HEAD = [0, 1, 2, 3, 4, 69]  # nose, eye/ear axes and neck; no facial expressions


def _order(wrist):
    # MHR numbers the joints from each tip inward. The hand viewer expects
    # a wrist followed by thumb, index, middle, ring and little (base to tip).
    return [wrist] + [wrist - 17 + 4 * f - k for f in range(5) for k in range(4)]


def _label(video, start, points, K):
    return dict(
        start=int(start),
        video=file_revision_digest(video),
        pose=array_digest(np.asarray(points, dtype="f")),
        lens=array_digest(np.asarray(K, dtype="f")),
    )


def save_hand_evidence(video, start, xy, evidence):
    if xy is None or evidence is None:
        return
    video = Path(video)
    points, K = evidence
    if np.shape(xy) != (len(points), 2, 21, 2) or video.name != "input_30fps.mp4":
        return
    try:
        save_npz(video.parent / _CACHE, xy=np.asarray(xy, dtype="f"), **_label(video, start, points, K))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print("  [hand-preview] using MHR points:", str(exc)[:150], flush=True)


def _read_aux(root, first, points, K):
    data = Path(root) / "input"
    source = data / _CACHE
    if not source.is_file():
        return None
    try:
        with np.load(source, allow_pickle=False) as raw:
            label = _label(data / "input_30fps.mp4", first, points, K)
            if not all(raw[k].item() == v for k, v in label.items()):
                return None
            xy = raw["xy"]
            if xy.shape == (len(points), 2, 21, 2) and xy.dtype.kind == "f":
                return xy
    except (OSError, BadZipFile, ValueError, KeyError, EOFError, TypeError, IndexError, OverflowError):
        pass
    return None


def _inside(xy, extent):
    return np.isfinite(xy).all(-1) & (xy >= 0).all(-1) & (xy < extent).all(-1)


def _pixels(xy, keep):
    # Python's JSON serializer does not accept NaN or Infinity. Round only
    # after applying the pixel bounds and depth tests.
    out = np.where(keep[..., None], xy, 0.0).astype(float).round(2).tolist()
    for frame, row in enumerate(out):
        if not keep[frame].any():
            out[frame] = None
        else:
            for j in np.flatnonzero(~keep[frame]):
                row[j] = None
    return out


def landmarks(root, first, points, K, hw, eligible):
    n = len(points)
    extent = np.asarray(hw)[::-1]
    order = _HEAD + _order(62) + _order(41)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        xy, depth = project(np.broadcast_to(np.eye(4), (n, 4, 4)), K, points[:, order])
        seen = _inside(xy, extent) & (depth > 0.05) & np.asarray(eligible, bool)[:, None]
        head = seen[:, :6].copy()
        head &= ((head[:, :5].sum(1) >= 2) & np.asarray(eligible, bool))[:, None]
        result = dict(head=_pixels(xy[:, :6], head))
        aux = _read_aux(root, first, points, K)
        for side, key in enumerate(("left", "right")):
            a = 6 + 21 * side
            hand = xy[:, a : a + 21].copy()
            mask = seen[:, a : a + 21].copy()
            if aux is not None:
                fine = aux[:, side].astype(float)
                ok = _inside(fine, extent)
                span = np.ptp(fine, axis=1).max(1)
                drift = np.linalg.norm(fine[:, 0] - hand[:, 0], axis=-1)
                match = (
                    mask[:, 0]
                    & ok[:, 0]
                    & (ok.sum(1) >= 15)
                    & (span > 10.0)
                    & (span < 0.9 * max(hw))
                    & (drift <= 0.48 * span)
                )
                hand[match], mask[match] = fine[match], ok[match]
            distance = np.linalg.norm(hand[:, 1:] - hand[:, :1], axis=-1)
            size = np.where(mask[:, 1:], distance, 0.0).max(1)
            good = mask[:, 0] & (mask.sum(1) >= 5) & (size >= 4.0) & (size < 0.95 * max(hw))
            result[key] = _pixels(hand, mask & good[:, None])
    return result
