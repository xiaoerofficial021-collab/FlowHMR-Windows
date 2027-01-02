"""Calibrate face deformation per actor/shot. No gaze, pose, or emotion labels."""

import numpy as np

LIDS = ("eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight")
FACE = tuple(
    """browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight jawForward jawLeft jawOpen jawRight
mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel
mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker
mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft
mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight
noseSneerLeft noseSneerRight""".split()
)
NAMES = LIDS + FACE
PARTS = ("eyelids", "expression")
OPTIONS = ("eyelid_tracking", "expression_tracking")
CHANNELS = (LIDS, FACE)


def clip(x):
    return np.clip(x, 0.0, 1.0)


def neutral(v, mask, default=0.0, limit=0.6, quantile=0.22):
    u = v[mask & np.isfinite(v)]
    if len(u) < 8:
        return default
    return float(np.clip(np.quantile(u, quantile), default, limit))


def adjust(x, aux, q, methods):
    cols = {k: x[:, j] for j, k in enumerate(NAMES)}
    lids = q[:, 0] >= 0.18
    # Eye height divided by width cancels crop scale. Do not use one eye's
    # height for the other. A wink and a brief blink should survive.
    for j, side in enumerate(("Left", "Right")):
        ear = aux[:, j]
        ok = lids & np.isfinite(ear)
        closed = cols["eyeBlink" + side]
        squint = cols["eyeSquint" + side]
        wide = cols["eyeWide" + side]
        shape = clip((closed - 0.042) * 1.26)
        base = neutral(ear, ok, 0.254, 0.49, 0.72)
        geom = clip((0.915 - ear / base) / 0.76)
        shape[ok] = np.maximum(shape[ok], geom[ok])
        # A drawn eyelash detection is already an aperture estimate.
        explicit = (methods[:, 0] >= 2) & ~np.isfinite(ear)
        shape[explicit] = closed[explicit]
        closed[:] = np.where(shape < 0.034, 0.0, shape)
        wide[:] = clip((wide - neutral(wide, lids, 0.055, 0.29) - 0.025) * 1.42)
        wide[ok] = np.maximum(wide[ok], 0.57 * clip((ear[ok] / base - 1.084) / 0.41))
        wide *= np.square(1.0 - closed)
        squint[:] = (
            clip((squint - neutral(squint, lids, 0.048, 0.23) - 0.018) * 1.22) * (1.0 - closed) * (1.0 - wide)
        )
    # In oblique drawings the far lash is shorter and often read as open
    # during an otherwise synchronized blink. Only couple its two edge frames.
    if len(x) > 2:
        common = (x[:, :2].min(axis=1) > 0.69) & lids
        pad = np.pad(common, 2)
        near = np.logical_or.reduce([pad[i : i + len(x)] for i in (0, 1, 3, 4)])
        edge = near & ~common & lids & (methods[:, 0] >= 2) & (x[:, :2].max(axis=1) < 0.76)
        mean = x[edge, :2].mean(axis=1)
        x[edge, :2] = x[edge, :2] * 0.29 + mean[:, None] * 0.71
    # Use visible lip opening instead of a guessed phoneme. Face models can
    # otherwise interpret a stylized, small *closed* mouth as a strong pucker.
    valid = q[:, 1] >= 0.18
    gap, width, corners = aux[:, 2:].T
    reliable = valid & np.isfinite(gap) & np.isfinite(width) & np.isfinite(corners)
    human = reliable & (methods[:, 1] == 1)
    animated = valid & (methods[:, 1] >= 2)
    for name in FACE:
        a = cols[name]
        if name.startswith("brow"):
            up = "Up" in name
            floor = neutral(a, valid, 0.026, 0.68 if up else 0.22)
            a[:] = clip((a - floor - 0.025) * (1.46 if up else 1.32))
            a[animated] *= 0.62
        elif name == "jawOpen":
            measurements = clip((gap - 0.019) * 2.93)
            net = clip((a - 0.021) * 1.38)
            a[human] = (0.71 * measurements + 0.29 * net)[human]
        elif name == "mouthPucker":
            centered = neutral(width, human, 0.52, 0.92, 0.56)
            a[human] *= (0.22 + 0.78 * clip(((centered - width) / centered - 0.015) / 0.145))[human]
        elif name.startswith(("mouthSmile", "mouthFrown")):
            k = clip((corners - 0.062) * 7.6) if "Smile" in name else clip((-corners - 0.019) * 8.1)
            a[human] = np.maximum(clip((a[human] - 0.016) * 1.24), k[human])
        else:
            a[:] = clip((a - 0.026) / 0.974)
    # Keep antagonists out of the same morph without suppressing asymmetry.
    for a, b in [
        ("jawLeft", "jawRight"),
        ("mouthLeft", "mouthRight"),
        ("mouthSmileLeft", "mouthFrownLeft"),
        ("mouthSmileRight", "mouthFrownRight"),
    ]:
        both = np.minimum(cols[a], cols[b])
        cols[a] -= both
        cols[b] -= both
    return clip(x)


def reliable_frames(scores):
    mask = np.isfinite(scores) & (scores >= 0.18)
    if len(mask) > 2:
        mask &= np.r_[False, mask[:-1]] | np.r_[mask[1:], False] | (scores >= 0.70)
    return mask


def smooth_span(a, quality, lids):
    y = np.zeros_like(a)
    good = reliable_frames(quality)
    y[good] = a[good]
    if not np.any(good):
        return y
    n = len(a)
    for i, j in np.flatnonzero(np.diff(np.r_[False, ~good, False].astype(np.int8))).reshape(-1, 2):
        if i and j < n and j - i <= (3 if lids else 4):
            y[i:j] = np.linspace(y[i - 1], y[j], j - i + 2)[1:-1]
        elif i:
            length = min(j - i, 8)
            t = clip((np.arange(length) - 1.0) / 6.0)
            y[i : i + length] = y[i - 1] * (1.0 - t * t * (3.0 - 2.0 * t))[:, None]
        if j < n and (j - i > 4 or not i):
            take = min(2, (j - i) // 2)
            if take:
                y[j - take : j] += y[j] * np.linspace(0.0, 0.7, take + 1)[1:, None]
    # Zero phase, separate responsiveness for lids, mouth and brows. Avoid
    # dampening one-frame blinks or lagging behind the source lip motion.
    p = np.pad(y, ((1, 1), (0, 0)), mode="edge")
    prev, nxt = p[:-2], p[2:]
    w = 0.23 if lids else 0.29
    gain = lambda z: w / (1.0 + np.square((z - y) / (0.26 if lids else 0.38)))
    l, r = gain(prev), gain(nxt)
    filtered = (y + prev * l + nxt * r) / (1.0 + l + r)
    if len(a) > 2:
        near = np.abs(prev - nxt) < 0.12
        weak = (quality < 0.55)[:, None] & (quality > 0.0)[:, None]
        peaks = np.abs(y - (prev + nxt) * 0.5) > (0.44 if lids else 0.33)
        # Suppress one-frame low quality spikes, never an observed strong closure.
        bad = near & weak & peaks
        # A single alternate detector result between two agreeing observations
        # can falsely widen the eyes or pop the mouth. Keep unilateral blinks.
        at = 2 if lids else 0
        bad[:, at:] |= (near & (np.abs(y - (prev + nxt) * 0.5) > 0.18))[:, at:]
        filtered[bad] = (0.5 * (prev + nxt))[bad]
    if lids:
        filtered[:, :2] = 0.85 * filtered[:, :2] + 0.075 * (prev[:, :2] + nxt[:, :2])
    if not lids:
        # Slow, small expression changes (especially partially covered eyebrows).
        slow = np.r_[0:8]
        t = np.pad(filtered[:, slow], ((1, 1), (0, 0)), mode="edge")
        filtered[:, slow] = 0.52 * t[1:-1] + 0.24 * (t[:-2] + t[2:])
    return np.where(filtered >= 0.019, clip(filtered), 0.0)


def filter_tracks(raw, aux, quality, methods, ranges):
    x = clip(np.nan_to_num(np.array(raw, dtype=float, copy=True), nan=0.0, posinf=0.0, neginf=0.0))
    out = np.zeros_like(x, dtype=np.float32)
    for a, b in ranges:
        if not 0 <= a < b <= len(x):
            continue
        values = adjust(x[a:b], aux[a:b], quality[a:b], methods[a:b])
        for group, part in enumerate((slice(0, 6), slice(6, None))):
            out[a:b, part] = smooth_span(values[:, part], quality[a:b, group], group == 0)
    return out
