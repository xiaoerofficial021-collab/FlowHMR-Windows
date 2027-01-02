"""Batched local rotations in right-handed SMPL-H coordinates (radians unless suffixed)."""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def tr(x):
    return np.swapaxes(x, -2, -1)


def vec(m):
    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_rotvec().reshape(m.shape[:-1])


def mat(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(v.shape[:-1] + (3, 3))


def angle(a, b):
    return np.degrees(np.arccos(np.clip(((a * b).sum((-2, -1)) - 1.0) * 0.5, -1.0, 1.0)))


def turn(a, b, t):
    return a @ mat(vec(tr(a) @ b) * np.asarray(t)[..., None])


def blur(x, s=1.25):
    return gaussian_filter1d(x, s, axis=0, mode="nearest", truncate=3.0)


def mean_rotation(r, s):
    # Chordal mean with hemisphere continuity. Local windows never cross edits.
    q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(r.shape[:-2] + (4,))
    sign = np.where((q[1:] * q[:-1]).sum(-1) < 0.0, -1.0, 1.0)
    q[1:] *= np.cumprod(sign, axis=0)[..., None]
    q1 = blur(q, s)
    q1 = np.where(np.linalg.norm(q1, axis=-1, keepdims=True) > 0.08, q1, q)
    return Rotation.from_quat(q1.reshape(-1, 4)).as_matrix().reshape(r.shape)


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype("i1"))).reshape(-1, 2)


def clip_vec(v, degrees):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.minimum(1.0, np.radians(np.asarray(degrees))[..., None] / np.maximum(norm, 1e-12))


def rotate(a, axis, deg):
    return mat(np.radians(deg)[..., None] * axis) @ a


def short_returns(r, minimum=24.0, observed=None, ok=None):
    """Isolated 1 or 2 frame returns. Do not cross a held, corroborated snap."""
    out = r.copy()
    for size in (1, 2):
        k = size + 1
        if len(r) <= k:
            continue
        left, right = r[:-k], r[k:]
        targets = [turn(left, right, j / k) for j in range(1, k)]
        errs = np.minimum.reduce([angle(t, r[j : j + len(t)]) for j, t in enumerate(targets, 1)])
        span = angle(left, right)
        take = (errs > minimum) & (span < np.minimum(24.0, errs * 0.40))
        if observed is not None:
            consistent = np.logical_and.reduce([ok[j : j + len(take)] for j in range(k + 1)])
            delta = np.maximum.reduce(
                [angle(observed[:-k], observed[j : j + len(take)]) for j in range(1, k)]
            )
            take &= ~(consistent & (delta > np.maximum(12.0, errs * 0.44)))
        for j, t in enumerate(targets, 1):
            out[j : j + len(take)][take] = t[take]
    return out
