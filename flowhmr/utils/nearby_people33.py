"""Recover overlapping two-person tracks from the existing detector pass.

The normal detector/ByteTrack result remains authoritative unless two independent
body observations recur. No positions are inferred from a split rectangle.
All features below are temporary, in the original source coordinate system.
"""

from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)
OVERLAP_NMS = 0.72
MIN_BODY_SCORE = 0.32
MAX_BLIND = 24


def _geometry(a, b):
    dims = np.stack([a[2:4] - a[:2], b[2:4] - b[:2]])
    areas = dims.prod(1)
    inter = np.maximum(0.0, np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])).prod()
    iou = float(inter / max(1.0, areas.sum() - inter))
    cover = float(inter / max(1.0, areas.min()))
    dx = float(abs((a[0] + a[2]) - (b[0] + b[2])) / max(1.0, dims[:, 0].sum()))
    return iou, cover, dx, float(dims[:, 1].min() / max(1.0, dims[:, 1].max()))


def _shirt(image, box):
    x1, y1, x2, y2 = box[:4]
    cx, h = 0.5 * (x1 + x2), y2 - y1
    radius = min(0.17 * (x2 - x1), 0.066 * h)
    # Sampling fixed-size patches avoids per-frame histograms of large crops.
    xs = np.linspace(cx - radius, cx + radius, 11).astype(int).clip(0, image.shape[1] - 1)
    ys = np.linspace(y1 + 0.185 * h, y1 + 0.355 * h, 13).astype(int).clip(0, image.shape[0] - 1)
    return np.median(image[ys[:, None], xs], axis=(0, 1)).astype(np.float32) / 255.0


def _feature(image, box):
    x1, y1, x2, y2, confidence = map(float, box)
    return np.array(
        [x1, y1, x2, y2, confidence, 0.5 * (x1 + x2), y2 - y1, x2 - x1, *_shirt(image, box)], np.float32
    )


def _pair_ok(a, b):
    iou, cover, dx, height_ratio = _geometry(a, b)
    # Near-concentric, nested or severely truncated candidates are often the
    # same person twice (e.g. a head or torso inside a full-body box).
    if not (0.285 <= iou <= OVERLAP_NMS + 0.015 and cover < 0.935 and height_ratio >= 0.52):
        return False
    return dx > 0.102 and min(a[4], b[4]) >= MIN_BODY_SCORE


def _witness(a, b):
    iou, cover, dx, height_ratio = _geometry(a, b)
    if min(a[4], b[4]) < 0.53 or max(a[4], b[4]) < 0.64 or height_ratio < 0.55:
        return False
    return cover < 0.89 and dx > 0.18 and iou < 0.68


class HeadCheck:
    """Check for two distinct head locations. Do not identify faces or retain landmarks."""

    def __init__(self):
        self.model = None
        self.disabled = False

    def centres(self, image, a, b):
        if self.disabled:
            return None
        try:
            if self.model is None:
                weights = (
                    Path(__file__).resolve().parents[2]
                    / "assets/person_reid/face_detection_yunet_2023mar.onnx"
                )
                self.model = cv2.FaceDetectorYN.create(
                    "onnx",
                    np.frombuffer(weights.read_bytes(), np.uint8),
                    np.empty(0, np.uint8),
                    (320, 320),
                    0.74,
                    0.3,
                    20,
                )
            x = max(0, int(min(a[0], b[0])))
            y = max(0, int(min(a[1], b[1]) - 0.06 * max(a[3] - a[1], b[3] - b[1])))
            u = min(image.shape[1], int(max(a[2], b[2])) + 1)
            v = min(image.shape[0], int(max(z[1] + 0.49 * (z[3] - z[1]) for z in (a, b))) + 1)
            if min(u - x, v - y) < 20:
                return None
            scale = min(2.0, 480 / max(u - x, v - y))
            patch = cv2.resize(image[y:v, x:u], None, fx=scale, fy=scale)
            self.model.setInputSize(patch.shape[1::-1])
            rows = self.model.detect(patch)[1]
        except (AttributeError, TypeError, cv2.error, OSError) as error:
            log.info("Optional head check unavailable: %s", error)
            self.disabled = True
            return None
        if rows is None or len(rows) < 2:
            return None
        rects = rows[:, :4] / scale
        centres = rects[:, :2] + rects[:, 2:4] * 0.5 + [x, y]

        def cost(box, i):
            h = box[3] - box[1]
            px, py = centres[i]
            if not (
                0.045 * h < rects[i, 3] < 0.38 * h
                and box[0] < px < box[2]
                and box[1] - 0.025 * h < py < box[1] + 0.37 * h
            ):
                return np.inf
            return abs(px - 0.5 * (box[0] + box[2])) / h + abs(py - box[1] - 0.107 * h) / h

        best = None
        for i in range(len(centres)):
            for j in range(len(centres)):
                if i == j or np.linalg.norm(centres[i] - centres[j]) < 0.66 * max(rects[i, 2], rects[j, 2]):
                    continue
                score = cost(a, i) + cost(b, j)
                if score < 0.46 and (best is None or score < best[0]):
                    best = (score, i, j)
        return None if best is None else centres[list(best[1:])].astype(np.float32)


@dataclass
class _Frame:
    bodies: tuple
    recovered: bool = False
    heads: bool = False
    crowded: bool = False


class NearbyPeople:
    """Store only measured boxes and a small colour descriptor, never video frames."""

    def __init__(self, start):
        self.start = start
        self.samples = []
        self.heads = HeadCheck()
        self.probes = 0

    def observe(self, image, normal, proposals):
        if normal is None or not len(normal):
            self.samples.append(_Frame(()))
            return
        if len(normal) > 2:
            self.samples.append(_Frame((), crowded=True))
            return
        a = normal[0]
        b = normal[1] if len(normal) > 1 else None
        recovered = heads = False
        if b is None and len(proposals):
            for extra in proposals:
                if extra[4] < MIN_BODY_SCORE:
                    break
                if _pair_ok(a, extra):
                    b = extra
                    recovered = True
                    if self.probes % 5 == 0:
                        heads = self.heads.centres(image, a, b) is not None
                    self.probes += 1
                    break
        pair = (a, b) if b is not None else (a,)
        self.samples.append(_Frame(tuple(_feature(image, box) for box in pair), recovered, heads))

    def resolve(self, result, check):
        """Solve one uninterrupted shot at a time. Leave other people untouched."""
        if not self.probes or not result.tracks:
            return False
        stop = self.start + len(self.samples)
        edges = {self.start, stop}
        for a, b in result.shots:
            edges.update((a, b))
        # Break at genuine detection outages, not single-person occlusions.
        last = self.start - 1
        for i, sample in enumerate(self.samples, self.start):
            if sample.bodies or sample.crowded:
                if i - last > MAX_BLIND:
                    edges.update((last + 1, i))
                last = i
        if stop - last > MAX_BLIND:
            edges.add(last + 1)
        cuts = sorted(edges)
        replacements = []
        for a, b in zip(cuts, cuts[1:]):
            check()
            window = self.samples[a - self.start : b - self.start]
            if not any(s.recovered for s in window):
                continue
            tracks = self._pair(window, check)
            if tracks:
                replacements.append((a, b, tracks))
        if not replacements:
            return False
        _replace_windows(result, replacements, self.start, self.samples)
        return True

    def _pair(self, frames, check):
        seen = [i for i, s in enumerate(frames) if len(s.bodies) == 2]
        gaps = [(a + 1, b) for a, b in zip(seen, seen[1:]) if b - a > MAX_BLIND]
        if not gaps:
            return self._interval(frames, check, False)
        # A second person can leave for a while. Solve the two sides separately.
        # Only the continuously visible actor may inherit an ID across the gap.
        # Require actual observations and matching forward/backward assignments.
        for left, right in gaps:
            check()
            last = None
            for i in range(left, right):
                if len(frames[i].bodies) != 1:
                    return None
                body = frames[i].bodies[0]
                if last is not None and _geometry(last, body)[0] < 0.37:
                    return None
                last = body
        traces = []
        previous = []
        for k, (lo, hi) in enumerate(zip([0] + [a for a, b in gaps], [b for a, b in gaps] + [len(frames)])):
            check()
            pair = self._interval(frames[lo:hi], check, True)
            if not pair:
                return None
            current = [{j + lo: row for j, row in t.items()} for t in pair]
            if k:
                shared = set(range(lo, gaps[k - 1][1]))
                back = next((t for t in previous if shared.issubset(t)), None)
                front = next((i for i, t in enumerate(current) if shared.issubset(t)), None)
                if front is None or back is None:
                    return None
                back.update(current[front])
                current[front] = back
                traces.append(current[1 - front])
            else:
                traces.extend(current)
            previous = current
        return traces

    def _interval(self, frames, check, adjacent):
        required = min(15, (len(frames) - 1) // 2 + 1)
        if len(frames) < 4 or sum(s.crowded for s in frames) > min(2, len(frames) // 12):
            return None
        strong = [i for i, s in enumerate(frames) if len(s.bodies) == 2 and _witness(*s.bodies)]
        extra = [i for i in strong if frames[i].recovered]
        if len(strong) < max(3, required // 2):
            return False
        separate = len(strong) - len(extra)
        # A clearly separated pair needs no recovered boxes on its own side of
        # a long absence. Otherwise reject isolated hypotheses.
        if not (adjacent and separate >= required) and not any(b - a <= 10 for a, b in zip(extra, extra[2:])):
            return False
        seen = [i for i, s in enumerate(frames) if len(s.bodies) == 2]
        if len(seen) < required:
            return False
        confirmations = sum(s.heads for s in frames)
        clean = sum(self._distinct(*frames[i].bodies) for i in extra)
        if separate < 3 and confirmations < min(2, 1 + (len(extra) > 6)) and clean < max(4, required // 2):
            return False
        check()

        def clarity(i):
            a, b = frames[i].bodies
            iou, _, dx, _ = _geometry(a, b)
            return min(a[4], b[4]) + 0.25 * min(1.0, dx) - iou + 0.25 * np.mean(abs(a[8:] - b[8:]))

        anchor = max(strong, key=clarity)
        tracks = _trace(frames, anchor, check)
        if min(map(len, tracks)) < required:
            return False
        print(
            f"  [nearby] two tracks, {len(extra)} corroborated overlaps, "
            f"{len(seen)}/{len(frames)} joint observations",
            flush=True,
        )
        return tracks

    @staticmethod
    def _distinct(a, b):
        # A back view or game character need not yield a face detection.
        return (
            min(a[4], b[4]) > 0.76
            and _geometry(a, b)[2] > 0.24
            and (np.mean(abs(a[8:] - b[8:])) > 0.105 or abs(a[1] - b[1]) > 0.047 * max(a[6], b[6]))
        )


def _replace_windows(result, replacements, start, samples):
    """Use absolute frame numbers. Every untouched part retains its own boxes."""
    from collections import Counter
    from .runtime_video_processing import TrackInfo

    claimed = np.zeros(len(samples), bool)
    for lo, hi, _ in replacements:
        # Isolated crowd observations are ambiguous. They remain with ByteTrack.
        claimed[lo - start : hi - start] = [not f.crowded for f in samples[lo - start : hi - start]]
    used = set()
    resolved = []
    ids = {}
    fresh = max(t.track_id for t in result.tracks) + 1

    def append(frames, boxes, preferred):
        nonlocal fresh
        tid = next((k for k in preferred if k is not None and k not in used), fresh)
        if tid == fresh:
            fresh += 1
        used.add(tid)
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1).mean()
        resolved.append(TrackInfo(tid, frames, boxes, len(frames), float(area)))

    for track in result.tracks:
        in_window = claimed[track.frames - start]
        if not in_window.any():
            resolved.append(track)
            used.add(track.track_id)
            continue
        for f, box in zip(track.frames[in_window], track.bboxes[in_window]):
            ids[(int(f), *map(float, box))] = track.track_id
        keep = np.flatnonzero(~in_window)
        if keep.size:
            # Never interpolate an untouched fragment over a repaired interval.
            for part in np.split(keep, np.flatnonzero(np.diff(keep) > 1) + 1):
                append(track.frames[part], track.bboxes[part], [track.track_id])

    for lo, _, pair in replacements:
        rows = []
        for trace in pair:
            local = sorted(trace)
            frames = np.asarray(local, dtype=np.int64) + lo
            boxes = np.asarray([trace[f][:4] for f in local], dtype=np.float32)
            votes = Counter(ids.get((int(f), *map(float, b))) for f, b in zip(frames, boxes))
            votes.pop(None, None)
            rows.append((frames, boxes, votes))
        # Give a shared old ByteTrack ID to the stronger of the two matches.
        for f, boxes, votes in sorted(rows, key=lambda r: max(r[2].values(), default=0), reverse=True):
            append(f, boxes, [k for k, _ in votes.most_common()])
    result.tracks = sorted(resolved, key=lambda t: t.track_id)


class _State:
    def __init__(self, row, index):
        self.row = row
        self.index = index
        self.velocity = 0.0
        self.colour = row[8:].copy()
        self.height = row[6]

    def cost(self, body, i):
        dt = abs(i - self.index)
        pos = self.row[5] + self.velocity * min(dt, 6)
        scale = max(self.height, 1.0)
        motion = (
            abs(body[5] - pos) + 1.4 * abs(body[1] - self.row[1]) + 0.6 * abs(body[3] - self.row[3])
        ) / scale
        colour = float(np.mean(abs(body[8:] - self.colour)))
        shape = abs(body[6] - self.height) / scale
        return motion / (1.0 + min(12, dt - 1) * 0.11) + 0.65 * shape + 0.32 * min(0.65, colour)

    def add(self, body, i, clear):
        diff = (body[5] - self.row[5]) / abs(i - self.index)
        self.velocity = 0.65 * self.velocity + 0.35 * np.clip(diff, -0.06 * self.height, 0.06 * self.height)
        if clear:
            self.colour = 0.90 * self.colour + 0.10 * body[8:]
            self.height = 0.92 * self.height + 0.08 * body[6]
        self.index = i
        self.row = body


def _trace(frames, anchor, check):
    """One-to-one associations in both directions from the clearest pair."""
    initial = frames[anchor].bodies
    tracks = [{anchor: row} for row in initial]
    for indices in (range(anchor + 1, len(frames)), range(anchor - 1, -1, -1)):
        states = [_State(row, anchor) for row in initial]
        for i in indices:
            if not i % 64:
                check()
            rows = frames[i].bodies
            if not rows:
                continue
            costs = [[s.cost(row, i) for s in states] for row in rows]
            if len(rows) == 2:
                swap = costs[0][0] + costs[1][1] > costs[0][1] + costs[1][0]
                order = (1, 0) if swap else (0, 1)
                clear = not frames[i].recovered and _geometry(*rows)[0] < 0.22
            else:
                order = (int(costs[0][1] < costs[0][0]),)
                clear = False
            for j, row in zip(order, rows):
                states[j].add(row, i, clear)
                tracks[j][i] = row
    return tracks


def separate_scale(box, extent, own, other, area, neighbour_area, enclosed, foreign):
    """Can an isolated person mask supply initial scale inside a shared crop?"""
    height = box[3] - box[1]
    if (
        height < 20
        or area < 64
        or neighbour_area < 64
        or enclosed < 0.82 * area
        or foreign > 0.72
        or area < 0.064 * (box[2] - box[0]) * height
        or max(abs(box[k] - extent[k]) for k in (1, 3)) > 0.135 * height
    ):
        return False
    return np.count_nonzero(own & other) < 0.12 * min(area, neighbour_area)


def first_scale(distinct, visible):
    """Only replace an uninitialised prefix. All later tracking stays causal."""
    ready = np.flatnonzero(visible)
    end = int(ready[0]) if len(ready) else len(visible)
    indices = np.flatnonzero(distinct[:end])
    for i in range(len(indices) - 2):
        if indices[i + 2] - indices[i] <= 7:
            return int(indices[i])
    return None


def preview_pair(candidates):
    """One clear, jointly observed frame for two otherwise ambiguous thumbnails."""
    if len(candidates) != 2 or [c["index"] for c in candidates] != [0, 1]:
        return None
    both, i, j = np.intersect1d(*(c["frames"] for c in candidates), return_indices=True)
    if len(both) < 3:
        return None
    a, b = [np.asarray(c["boxes"], dtype=float)[k, :4] for c, k in zip(candidates, (i, j))]
    w, h = (a[:, 2:] - a[:, :2]).T
    u, v = (b[:, 2:] - b[:, :2]).T
    inter = np.maximum(0, np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
    iou = inter / np.maximum(1, w * h + u * v - inter)
    if np.count_nonzero(iou > 0.24) < 3:
        return None
    dx = (a[:, 0] + a[:, 2] - b[:, 0] - b[:, 2]) * 0.5
    sep = np.abs(dx) / np.maximum(1, (h + v) * 0.5)
    scores = (
        np.minimum(sep, 0.56)
        - 0.7 * iou
        + 0.28 * np.minimum(h, v) / np.maximum(1, np.maximum(h, v))
        + 0.12 * np.minimum(h, v) / max(1, h.max(), v.max())
    )
    # Avoid isolated exceptionally wide boxes. The marker describes this frame
    # only, so a later exchange of sides cannot change the selection labels.
    scores = np.convolve(np.pad(scores, 2, mode="edge"), [0.1, 0.1, 0.6, 0.1, 0.1], mode="valid")
    valid = (sep > 0.075) & (np.minimum(w, u) > 6) & (np.minimum(h, v) > 15) & np.isfinite(scores)
    if not valid.any():
        return None
    k = int(np.argmax(np.where(valid, scores, -np.inf)))
    sides = ("left", "right") if dx[k] < 0 else ("right", "left")
    return int(both[k]), [(a[k], sides[0]), (b[k], sides[1])]


def preview_crop(frame, points, index):
    """Colour the chosen box in the thumbnail only. Never edit source frames."""
    boxes = np.asarray([p[0] for p in points])
    low, high = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    if high[0] - low[0] > 1.08 * (high[1] - low[1]):
        low, high = boxes[index, :2], boxes[index, 2:]
    centre = (low + high) * 0.5
    scale = min(130.0 / max(1.0, high[0] - low[0]), 174.0 / max(1.0, high[1] - low[1]))
    shift = np.array([72, 96]) - scale * centre
    transform = np.array([[scale, 0, shift[0]], [0, scale, shift[1]]])
    image = cv2.warpAffine(frame, transform, (144, 192), flags=cv2.INTER_LINEAR, borderValue=(32, 32, 32))
    first, last = np.rint(boxes[index].reshape(2, 2) * scale + shift).astype(int)
    result = cv2.convertScaleAbs(image, alpha=0.38)
    x, y = first
    u, v = last
    result[y:v, x:u] = image[y:v, x:u]
    colour = ((246, 130, 59), (11, 158, 245))[index]
    cv2.rectangle(result, (x, y), (u, v), (26, 26, 26), 7, cv2.LINE_AA)
    cv2.rectangle(result, (x, y), (u, v), colour, 4, cv2.LINE_AA)
    return result
