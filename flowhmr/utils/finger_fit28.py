"""Local hand articulation. Soft joint and capsule proxies, not full clothing/mesh collision."""

import numpy as np
from flowhmr.utils.finger_hinges import _basis

if __package__:
    from .pose_math28 import unit, tr, mat, vec, angle, blur, rotate, turn, runs, ease
else:
    from pose_math28 import unit, tr, mat, vec, angle, blur, rotate, turn, runs, ease


def anatomy(rest, k):
    ids = np.array([22, 25, 31, 28, 34]) + 15 * k
    w = 20 + k
    long = unit(rest[ids[1]] - rest[w])
    across = unit(rest[ids[0]] - rest[ids[3]])
    palm = unit(np.cross(across, long)) * (1.0 if k else -1.0)
    lateral = unit(np.cross(long, palm))
    if lateral @ across < 0:
        lateral = -lateral
    scale = np.linalg.norm(rest[ids[1]] - rest[w])
    if not (0.035 < scale < 0.25) or abs(long @ across) > 0.65 or np.linalg.norm(palm) < 0.9:
        raise ValueError("Invalid hand rest basis")
    return ids, w, long, lateral, palm, scale


def chains(r, rest, k):
    ids, w, _, _, _, _ = anatomy(rest, k)
    a = rest[ids] - rest[w]
    m = r[:, ids]
    u = rest[ids + 1] - rest[ids]
    v = rest[ids + 2] - rest[ids + 1]
    b = a + (m @ u[None, :, :, None])[..., 0]
    n = m @ r[:, ids + 1]
    c = b + (n @ v[None, :, :, None])[..., 0]
    tip = (
        c
        + (n @ r[:, ids + 2] @ (v * np.array([0.82, 0.82, 0.78, 0.80, 0.77])[:, None])[None, :, :, None])[
            ..., 0
        ]
    )
    return np.stack([np.broadcast_to(a, b.shape), b, c, tip], axis=2)


def _cloud(p):
    """Samples from middle of first segment through the tip; bases excluded."""
    a, b, c, d = p.transpose(2, 0, 1, 3)
    return np.stack((0.55 * a + 0.45 * b, b, 0.5 * (b + c), c, 0.5 * (c + d), d), axis=2)


def _pairs(cloud, scale):
    a = cloud[:, :-1, :, None, :]
    b = cloud[:, 1:, None, :, :]
    dist = np.linalg.norm(a - b, axis=-1).min((2, 3))
    return np.maximum(0.0, scale * np.array([0.126, 0.121, 0.111]) - dist) / scale


def _penetration(p, rest, k):
    ids, w, u, v, palm, scale = anatomy(rest, k)
    tip = p[:, :4, 3] / scale
    x, y, z = tip @ u, tip @ v, tip @ palm
    # Deep intersection only. Contact at the palm surface is allowed.
    inside = np.minimum.reduce([x - 0.23, 0.84 - x, 0.315 - abs(y), 0.192 - z, 0.11 + z])
    return np.maximum(0, inside) * (p[:, :4, 1] @ palm > 0.06 * scale)


def collisions(r, rest, k):
    _, _, _, _, _, s = anatomy(rest, k)
    p = chains(r, rest, k)
    return _pairs(_cloud(p[:, :4]), s), _penetration(p, rest, k)


def _spread(r, rest, k, confidence):
    ids, w, along, across, palm, scale = anatomy(rest, k)
    ids = ids[:4]
    p = chains(r, rest, k)[:, :4]
    cloud = _cloud(p)
    home = p[:, :, 0]
    pressure = _pairs(cloud, scale)
    active = np.flatnonzero(pressure.max(1) > 0.008)
    if not len(active):
        return
    # Push away from the neighbouring finger in the palm plane. Assess the
    # whole hand, not pairs independently, so a fix does not displace a new neighbour.
    axis = palm * np.sign(np.cross(palm, along) @ across)
    base = r[:, ids].copy()
    weights = np.zeros((len(r), 4))
    for left in range(0, len(active), 512):
        f = active[left : left + 512]
        cost = (pressure[f] ** 2).sum(1)
        span = np.zeros((len(f), 4))
        origin = cloud[f] - home[f, :, None, :]
        # The cost can have two local minima at an actual crossing. Probe a
        # large separation first, then refine at successively smaller scales.
        for step in (9.0, 4.0, 2.0, 1.0):
            for idx in (0, 2, 1):
                for sign in (1.0, -1.0):
                    prop = span.copy()
                    prop[:, idx] += step * sign
                    prop[:, idx + 1] -= step * sign
                    prop = np.clip(prop, -9.0, 9.0)
                    x = mat(np.radians(prop)[..., None] * axis)
                    pts = home[f, :, None, :] + (origin @ tr(x))
                    gap = _pairs(pts, scale)
                    penalty = 1.8e-5 * (prop**2).sum(1) * (0.65 + 0.35 * confidence[f])
                    score = (gap**2).sum(1) + penalty
                    accept = score < cost - 1.0e-6
                    span[accept] = prop[accept]
                    cost[accept] = score[accept]
        weights[f] = span
    # Ease measured corrections. A static reference input gives a static solution.
    w = weights * 0.48 + blur(weights, 0.82) * 0.52
    update = mat(np.radians(w)[..., None] * axis)
    candidate = update @ base
    proposal = _pairs(home[:, :, None, :] + (cloud - home[:, :, None, :]) @ tr(update), scale)
    # Keep a per-frame objective guard after easing, especially on fast finger crossings.
    take = (proposal**2).sum(1) <= (pressure**2).sum(1) + 0.00005
    r[:, ids] = np.where(take[:, None, None, None], candidate, base)


def _uncurl_palm(r, rest, k, hinges):
    ids, *_ = anatomy(rest, k)
    ids = ids[:4]
    pressure = _penetration(chains(r, rest, k), rest, k)
    if not (pressure > 0.008).any():
        return
    changes = np.zeros_like(pressure)
    initial = r[:, ids + 1].copy()
    best = pressure.copy()
    for deg in (-3.0, -6.0, -10.0, -14.0):
        pick = -np.minimum(-deg, np.maximum(0, hinges[1] - 8.0))
        r[:, ids + 1] = rotate(initial, hinges[0], pick)
        after = _penetration(chains(r, rest, k), rest, k)
        take = (after + 0.0018 < best) & (pressure > 0.008)
        changes[take] = pick[take]
        best[take] = after[take]
    changes = 0.5 * (changes + blur(changes, 0.76))
    changes = np.maximum(changes, -np.maximum(0.0, hinges[1] - 8.0))
    r[:, ids + 1] = rotate(initial, hinges[0], changes)
    after = _penetration(chains(r, rest, k), rest, k)
    r[:, ids + 1] = np.where((after <= pressure + 0.001)[:, :, None, None], r[:, ids + 1], initial)


def _thumb(r, rest, k, ev):
    """Keep thumb opposition and pinches. Limit excessive IP swing and axial roll about its own shaft."""
    ids, w, u, v, palm, scale = anatomy(rest, k)
    thumb = ids[4]
    tip = chains(r, rest, k)[:, :, 3]
    close = np.linalg.norm(tip[:, 0] - tip[:, 4], axis=1) < 0.26 * scale
    if ev.get("aux") is not None:
        xy = ev["aux"][:, k]
        close |= np.linalg.norm(xy[:, 4] - xy[:, 8], axis=1) < 0.26 * np.linalg.norm(
            xy[:, 0] - xy[:, 9], axis=1
        )
    # A real pinch is a useful constraint. Never drive its base toward a neutral open thumb.
    for j, max_turn, max_axial in [(thumb + 1, 86.0, 51.0), (thumb + 2, 93.0, 24.0)]:
        axis = unit(rest[j] - rest[j - 1]) if j == thumb + 2 else unit(rest[j + 1] - rest[j])
        local = r[:, j]
        vector = vec(local)
        half = np.linalg.norm(vector, axis=-1) * 0.5
        roll = 2 * np.degrees(np.arctan2((unit(vector) @ axis) * np.sin(half), np.cos(half)))
        limit = max_axial + np.where(close, 10.0, 0.0)
        reduced = local @ mat(np.radians(roll.clip(-limit, limit) - roll)[:, None] * axis)
        s = vec(reduced)
        mag = np.degrees(np.linalg.norm(s, axis=-1))
        factor = np.minimum(1.0, max_turn / np.maximum(mag, 1e-8))
        take = (abs(roll) > limit) | (mag > max_turn)
        r[:, j] = np.where(take[:, None, None], mat(s * factor[:, None]), local)


def _relax(score):
    # Favour a quiet half-relaxed pose only during an extended absence. A
    # brief detection gap is handled by interpolation, not relaxation.
    weight = np.zeros(len(score))
    for a, b in runs(score < 0.20):
        if b - a < 12:
            continue
        u = np.minimum(np.arange(b - a) + 1, b - a - np.arange(b - a))
        weight[a:b] = 0.65 * ease((u - 1.0) / 7.0)
    return weight


def articulate(r, rest, k, confidence, guide, ev, options):
    try:
        ids, w, long, across, palm, scale = anatomy(rest, k)
        a = np.array([_basis(rest[j + 1] - rest[j], palm) for j in ids[:4]])
        b = np.array([_basis(rest[j + 2] - rest[j + 1], palm) for j in ids[:4]])
    except ValueError:
        return

    def bend(j, prior):
        t = tr(prior) @ r[:, ids[:4] + j] @ b
        return np.degrees(np.arctan2(t[..., 1, 0], t[..., 0, 0]))

    pip, dip = bend(1, a), bend(2, b)
    # Broad, soft band rather than forcing a constant DIP/PIP ratio.
    # Confidence in both individual joints protects independent posing.
    flex = not options.get("hamer", False) or options.get("rom_flex", True)
    side = not options.get("hamer", False) or options.get("rom_side", True)
    if flex:
        weight = np.broadcast_to((0.83 - 0.31 * confidence)[:, None], dip.shape).copy()
        if "distal_confidence" in guide and "confidence" in guide:
            trusted = np.minimum(guide["distal_confidence"][:, :4], guide["confidence"][:, :4])
            weight *= 1.0 - 0.87 * ease((np.nan_to_num(trusted) - 0.45) / 0.35)
        target = np.clip(
            dip, np.maximum(-1.5, 0.42 * pip - 14.0), np.minimum(85.0, 0.91 * np.maximum(pip, 0.0) + 23.0)
        )
        change = np.clip((target - dip) * weight, -17.0, 17.0)
        w = _relax(confidence)[:, None]
        # Open, unsupported rigid fingers relax slightly. Preserve sustained fists.
        relaxed = w * (1.0 - ease((abs(pip) - 5.0) / 22.0))
        pip_delta = (np.array([13.0, 17.0, 23.0, 28.0]) - pip) * relaxed
        change += (np.array([7.0, 10.0, 13.0, 16.0]) - dip - change) * relaxed
        j = ids[:4] + 1
        r[:, j] = rotate(r[:, j], a[:, :, 2], pip_delta)
        r[:, j + 1] = rotate(r[:, j + 1], b[:, :, 2], change)
        _uncurl_palm(r, rest, k, (a[:, :, 2], pip + pip_delta))
        _thumb(r, rest, k, ev)
    if side:
        _spread(r, rest, k, confidence)


def enforce_hinges(r, rest, k, options):
    """Project back to 2.7 after quaternion gap interpolation, preserving ROM choices."""
    from flowhmr.utils.finger_hinges import _correct

    enabled = lambda name: not options.get("hamer", False) or options.get("rom_" + name, True)
    try:
        ids, _, _, _, palm, _ = anatomy(rest, k)
    except ValueError:
        return
    for base in ids[:4]:
        try:
            a = _basis(rest[base + 1] - rest[base], palm)
            b = _basis(rest[base + 2] - rest[base + 1], palm)
        except ValueError:
            continue
        if a[:, 0] @ b[:, 0] < 0.5:
            continue
        for j, incoming in ((1, a), (2, b)):
            hit, clean, _ = _correct(
                r[:, base + j], incoming, b, j == 2, enabled("flex"), enabled("side"), enabled("wide")
            )
            if len(hit):
                r[hit, base + j] = clean
