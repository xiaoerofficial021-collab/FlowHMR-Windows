"""Head-relative binocular iris displacement. Degrees towards image right / up.
No expression scores, lid animation or identity embeddings are calculated.
"""

import numpy as np

# Outer/inner corners in image order, upper and lower eyelid, iris center.
EYES = ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))
ZERO = (0.0, 0.0, 0.0)
LIMITS = np.array([26.0, 18.0])


def measure(landmarks):
    p = np.asarray(landmarks, dtype=float)
    if p.shape != (478, 3):
        return ZERO
    values = []
    widths = []
    for a, b, t, d, k in EYES:
        eye = p[[a, b, t, d, k, k + 1, k + 2, k + 3, k + 4], :2]
        if not np.isfinite(eye).all():
            continue
        u = eye[1] - eye[0]
        width = np.linalg.norm(u)
        if width < 7:
            continue
        u /= width
        down = np.array([-u[1], u[0]])
        height = (eye[3] - eye[2]) @ down / width
        if not 0.115 < height < 0.74:
            continue
        iris = eye[4]
        radii = np.linalg.norm(eye[5:] - iris, axis=1) / width
        if radii.min() < 0.06 or radii.max() > 0.45 or radii.min() < 0.48 * radii.max():
            continue
        if np.linalg.norm(iris - eye[5:].mean(0)) > 0.10 * width:
            continue
        offset = iris - 0.5 * (eye[0] + eye[1])
        dx = offset @ u / width
        # Eye corners carry most of the vertical reference. Using a small
        # lid component avoids converting squints into a vertical gaze shift.
        dy = (0.78 * (offset @ down) + 0.22 * ((iris - 0.5 * (eye[2] + eye[3])) @ down)) / width
        if abs(dx) > 0.325 or abs(dy) > 0.235:
            continue
        if (iris - eye[2]) @ down < -0.06 * width or (eye[3] - iris) @ down < -0.06 * width:
            continue
        w = np.clip((height - 0.11) / 0.15, 0.1, 1) * np.clip(width / 25, 0.4, 1)
        values.append((dx, dy, w))
        widths.append(width)
    if not values:
        return ZERO
    value = np.array(values)
    if len(values) == 2:
        error = np.abs(value[0, :2] - value[1, :2])
        if error[0] > 0.24 or error[1] > 0.15 or min(widths) < 0.46 * max(widths):
            return ZERO
        weight = value[:, 2].mean() * np.clip(1.0 - 2.25 * max(error), 0.3, 1.0)
    else:
        weight = 0.52 * value[0, 2]
    x, y = np.average(value[:, :2], axis=0, weights=value[:, 2])
    # A perspective approximation in a head-attached eye frame. Both eyes
    # receive the same delta to avoid divergent gaze on a single bad eye.
    angles = np.rad2deg(np.arcsin(np.clip([x * 1.91, -y * 1.86], -0.8, 0.8)))
    return (*np.clip(angles, -LIMITS, LIMITS), float(weight))


def _runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)


def fuse_mono(raw, method, uv, asymmetry, segments):
    """When only one stylized eye is clear, subtract its recent inward bias."""
    output = raw.copy()
    seen = np.isfinite(uv).all(axis=2)
    for a, b in segments:
        kind = method[a:b] == 3
        ref = np.flatnonzero(kind & np.isfinite(asymmetry[a:b])) + a
        if not len(ref):
            continue
        ids = np.flatnonzero(kind & (seen[a:b].sum(1) == 1)) + a
        for i in ids:
            k = ref.searchsorted(i)
            near = ref[max(0, k - 3) : k + 3]
            near = near[abs(near - i) <= 12]
            if len(near):
                offset = np.median(asymmetry[near])
                output[i, 0] -= offset if seen[i, 0] else -offset
    return output


def smooth(observations, segments):
    """Finite-interval, two-sided filter on the application's 30 Hz grid."""
    raw = np.asarray(observations, float)
    output = np.zeros((len(raw), 2), dtype=np.float32)
    for start, end in segments:
        small = raw[start:end]
        ok = np.isfinite(small).all(axis=1) & (small[:, 2] >= 0.19)
        n = len(small)
        if not n or not ok.any():
            continue
        if n > 2:
            neighbor = np.r_[False, ok[:-1]] | np.r_[ok[1:], False]
            ok &= neighbor
        ids = np.flatnonzero(ok)
        if not len(ids):
            continue
        x = np.clip(small[ids, :2], -LIMITS, LIMITS)
        # Suppress isolated excursions only when the adjacent values agree.
        if len(x) > 2:
            for i, j, k in ((0, 1, 2), (-1, -2, -3)):
                if (
                    small[ids[i], 2] < 0.52
                    and abs(ids[i] - ids[k]) <= 3
                    and max(abs(x[j] - x[k])) < 7
                    and max(abs(x[i] - x[j])) > 6
                ):
                    x[i] = 0.5 * (x[j] + x[k])
            med = np.median(np.stack([x[:-2], x[1:-1], x[2:]]), axis=0)
            weak = (small[ids[1:-1], 2] < 0.63) & (ids[2:] - ids[:-2] <= 3)
            x[1:-1][weak] = med[weak]
            return_gap = np.max(abs(x[:-2] - x[2:]), axis=1)
            mid = (x[:-2] + x[2:]) * 0.5
            dev = np.max(abs(x[1:-1] - mid), axis=1)
            bad = (return_gap < 4.0) & (dev > 5.5) & (ids[2:] - ids[:-2] <= 3)
            x[1:-1][bad] = mid[bad]
        y = np.zeros((n, 2))
        weight = np.zeros(n)
        y[ids] = x
        weight[ids] = np.clip(small[ids, 2], 0.25, 1.0)
        for a, b in _runs(~ok):
            if a > 0 and b < n and b - a <= 6:
                y[a:b] = np.linspace(y[a - 1], y[b], b - a + 2)[1:-1]
                weight[a:b] = 0.55
            else:
                if a > 0:
                    length = min(13, b - a)
                    t = np.clip((np.arange(length) - 3.0) / 9.0, 0.0, 1.0)
                    y[a : a + length] = y[a - 1] * (1.0 - t * t * (3.0 - 2.0 * t))[:, None]
                if b < n and b - a <= 2 and a == 0:
                    y[:b] = y[b]
                weight[a:b] = 0.7
        # Local symmetric smoothing. Preserve quick, sustained changes in fixation.
        v = np.pad(y, ((2, 2), (0, 0)), mode="edge")
        weights = np.pad(weight, 2, mode="edge")
        filtered = np.zeros_like(y)
        den = np.zeros(n)
        for k, w in enumerate([1.0, 3.0, 4.0, 3.0, 1.0]):
            other = v[k : k + n]
            distance = np.linalg.norm(other - y, axis=1)
            gain = w * weights[k : k + n] / (1.0 + (distance / 6.0) ** 2)
            filtered += gain[:, None] * other
            den += gain
        filtered /= den[:, None]
        filtered *= np.clip(np.abs(filtered) / 0.85, 0.0, 1.0)
        for j in range(1, n):
            delta = filtered[j] - filtered[j - 1]
            scale = max(abs(delta[0]) / 12.0, abs(delta[1]) / 9.0)
            if scale > 1:
                filtered[j] = filtered[j - 1] + delta / scale
        output[start:end] = filtered
    return output
