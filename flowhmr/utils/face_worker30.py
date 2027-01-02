"""Local, isolated Face Landmarker plus stylized aperture and mouth evidence."""

import sys
from pathlib import Path
import numpy as np
import cv2

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[5]).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
if __package__:
    from .face_signal30 import NAMES, clip
    from .eye_worker29 import _apertures, crop_parameters
else:
    from face_signal30 import NAMES, clip
    from eye_worker29 import _apertures, crop_parameters
INDEX = {k: i for i, k in enumerate(NAMES)}
LIDS = [[362, 385, 387, 263, 373, 380], [33, 160, 158, 133, 153, 144]]
LIPS = [61, 82, 13, 312, 291, 317, 14, 87]
BROWS = [336, 296, 334, 293, 300, 70, 63, 105, 66, 107]
MARKS = [*LIDS[0], *LIDS[1], *LIPS, *BROWS]


def choose_face(faces):
    # Match the requested body using both projected eye anchors. Reject a
    # competing face of similar cost, even if it has higher ML confidence.
    hits = []
    for i, p in enumerate(faces):
        if p.shape != (478, 3) or not np.isfinite(p).all():
            continue
        eyes = p[[[33, 133], [362, 263]], :2].mean(1)
        d = np.linalg.norm(eyes[1] - eyes[0]) / 90
        error = np.linalg.norm(eyes - [[115, 135], [205, 135]], axis=1) / 90
        if not 0.55 < d < 1.73 or error.max() > 0.47:
            continue
        if np.linalg.norm(p[291, :2] - p[61, :2]) < 14 or p[13, 1] < eyes[:, 1].mean() + 18:
            continue
        hits.append((error.mean(), i))
    hits.sort()
    if not hits or (len(hits) > 1 and hits[1][0] - hits[0][0] < 0.145):
        return None
    err, i = hits[0]
    return i, float(min(0.98, 1.15 - 1.56 * err))


def contour(b, x, y, slices):
    """Find top/bottom of the ink at regular positions along the stroke."""
    w = b.shape[1]
    ys, xx = np.nonzero(b)
    u = np.unique(xx)
    hi = np.full(w, b.shape[0], float)
    lo = np.zeros(w, float)
    np.minimum.at(hi, xx, ys)
    np.maximum.at(lo, xx, ys)
    a = np.linspace(0, w - 1, slices + 1)
    t = np.array(
        [
            np.median(hi[u[np.abs(u - v) <= max(2, w * 0.057)]])
            if (np.abs(u - v) <= max(2, w * 0.057)).any()
            else np.interp(v, u, hi[u])
            for v in a
        ]
    )
    d = np.array(
        [
            np.median(lo[u[np.abs(u - v) <= max(2, w * 0.057)]])
            if (np.abs(u - v) <= max(2, w * 0.057)).any()
            else np.interp(v, u, lo[u])
            for v in a
        ]
    )
    t[0] = 0.5 * (t[0] + d[0])
    t[-1] = 0.5 * (t[-1] + d[-1])
    points = np.array(list(zip(a + x, t + y)) + list(zip(a[-2:0:-1] + x, d[-2:0:-1] + y)), float)
    return points, float(np.median((lo - hi + 1)[u[(u > 0.2 * w) & (u < 0.8 * w)]]))


def drawn_eyes(patch):
    """A closed drawn eye needs positive evidence for a narrow lash curve.
    A covered or low-contrast eye is unobserved, never automatically closed.
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    out = []
    openings = list(_apertures(patch, 90.0))
    for side, (l, r) in enumerate(((16, 155), (165, 320))):
        g = gray[94:209, l:r]
        low, high = np.percentile(g, [5, 90])
        dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((23, 3), "u1"))
        ink = (dark > max(19.0, 0.47 * (high - low))) & (g < high - 24.0)
        _, lab, stats, centers = cv2.connectedComponentsWithStats(ink.astype("uint8"), 8)
        candidates = []
        for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
            cx, cy = centers[k] + [l, 94]
            if (
                not 31 <= w < 102
                or not 3 <= h <= 0.51 * w
                or area < w * 2.2
                or cy < 111
                or cy > 192
                or x == 0
                or x + w >= r - l
                or y == 0
                or y + h >= g.shape[0]
                or abs(cx - (105 + side * 110)) > 64
            ):
                continue
            x0, y0 = x + l, y + 94
            component = lab[y : y + h, x : x + w] == k
            marks, thick = contour(component, x0, y0, 3)
            area_under = gray[y0 - 1 : y0 + 41, x0 + int(w * 0.12) : x0 + int(w * 0.88)]
            cutoff = high - max(43.0, min(77.0, 0.41 * (high - low)))
            density = float((area_under < cutoff).sum(0).mean())
            # A closed lower arc tends to curve down in its middle. An upper
            # lash, hair line, or brow should not be mistaken for this arc.
            arc = (np.mean(marks[[1, 2, 4, 5], 1]) - np.mean(marks[[0, 3], 1])) / w
            if thick < 2.0 or density < 1.8 or thick > 0.42 * w:
                continue
            closed = density < 10.9 and thick < 12.8 and arc > -0.002
            # In profile the far lid is foreshortened, and part of the
            # region below it may be dark hair. Require a curved arc too.
            closed |= arc > 0.056 and thick < 0.21 * w and density < 0.25 * w
            closed |= arc > 0.147 and thick < 0.23 * w and density < 0.432 * w
            if closed and w > 38:
                blink = 1.0 if arc > 0.023 or density < 7.6 else 0.8
                quality = 0.71 if arc > 0.025 else 0.49
            elif density > 13.5 or thick >= 13.0 and density >= 11.0:
                blink = float(clip((17.7 - density) / 14.0))
                quality = 0.51
            else:
                continue
            score = quality + 0.0018 * w - 0.003 * abs(cy - 148) - 0.002 * abs(cx - (101 + side * 118))
            candidates.append((score + (0.22 if blink > 0.69 else 0), blink, quality, marks))
        for x, y, w, h, area in openings[side]:
            if y + h * 0.5 < 110 or h / w < 0.2 or h / w > 0.94:
                continue
            density = area / w
            if density < 8.5 or y > 175:
                continue
            # A filled eye shape normally outranks the thin-lash candidates.
            value = min(density / 17.0, (h / w) / 0.46)
            blink = float(np.clip((0.90 - value) * 0.94, 0.0, 0.57))
            if w > 68 and h / w < 0.33 and density < 11.0:
                blink = max(blink, 0.57)
            b = gray[y : y + h, x : x + w] < np.clip(high - 67.0, 90.0, 142.0)
            if not b.any():
                continue
            marks, _ = contour(b, x, y, 3)
            quality = 0.64 if density >= 13 else 0.47
            candidates.append((quality + 0.002 * w - 0.002 * abs(y + h * 0.5 - 145), blink, quality, marks))
        out.append(max(candidates, key=lambda f: f[0])[1:] if candidates else None)
    if all(p is not None for p in out):
        center = np.array([v[2].mean(0) for v in out])
        if abs(center[0, 1] - center[1, 1]) > 44 or not 69 < center[1, 0] - center[0, 0] < 206:
            return [None, None]
    return out[::-1]  # character left then character right


def drawn_lips(patch):
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    g = gray[187:317, 39:281]
    # A local vertical close preserves a slanted thin mouth in a three-quarter view.
    attr = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((27, 3), "u1"))
    ink = (attr > 14).astype("uint8")
    _, lab, stats, centers = cv2.connectedComponentsWithStats(ink, 8)
    cand = []
    for k, (x, y, w, h, area) in enumerate(stats[1:], 1):
        u, v = centers[k] + [39, 187]
        if (
            x <= 0
            or y <= 0
            or x + w >= g.shape[1]
            or y + h >= g.shape[0]
            or not 15 <= w <= 99
            or not 2 <= h <= 0.71 * w
            or area < 1.6 * w
            or not 200 < v < 301
            or abs(u - 160) > 78
        ):
            continue
        mask = lab[y : y + h, x : x + w] == k
        pts, thick = contour(mask, x + 39, y + 187, 4)
        contrast = np.percentile(attr[y : y + h, x : x + w][mask], 79)
        if contrast < 16 or not np.isfinite(thick):
            continue
        # Thickness, not just the bounding-box height, separates a tilted
        # smile from an open mouth. Bright teeth may split the interior.
        scale = np.clip((contrast - 22) / 80, 0.0, 1.0)
        jaw = float(clip((thick - 4.2) / max(w, 35) * 1.94) * (0.24 + 0.76 * scale))
        curve = (np.mean(pts[[2, 6], 1]) - np.mean(pts[[0, 4], 1])) / max(30, w)
        smile = float(np.clip((curve - 0.012) * 4.5, 0, 0.79))
        frown = float(np.clip((-curve - 0.019) * 4.3, 0, 0.65))
        q = 0.49 + 0.13 * scale
        rank = q - 0.004 * abs(u - 163) - 0.003 * abs(v - 238) - 0.004 * abs(w - 45)
        cand.append((rank, jaw, smile, frown, q, pts))
    return max(cand, key=lambda r: r[0])[1:] if cand else None


def mesh_values(p):
    dist = lambda a, b: np.linalg.norm(p[a, :2] - p[b, :2])
    ratios = [
        (0.66 * dist(t, d) + 0.17 * (dist(b, f) + dist(c, e))) / max(1, dist(a, g))
        for (a, b, c, g, e, f), t, d in zip(LIDS, [386, 159], [374, 145])
    ]
    width = dist(61, 291)
    span = np.linalg.norm(p[[33, 133], :2].mean(0) - p[[362, 263], :2].mean(0))
    u = (p[291, :2] - p[61, :2]) / max(1, width)
    down = np.array([-u[1], u[0]])
    middle = 0.5 * (p[13, :2] + p[14, :2] - p[61, :2] - p[291, :2])
    return np.array([*ratios, dist(13, 14) / width, width / span, (middle @ down) / width])


def extract(patch, faces, scores, style):
    row = np.zeros(len(NAMES))
    aux = np.full(5, np.nan)
    conf = np.zeros(2)
    kind = np.zeros(2, np.uint8)
    marks = np.full((30, 2), np.nan)
    hit = choose_face(faces)
    if hit:
        index, quality = hit
        p = faces[index]
        row[:] = [scores[index].get(k, 0.0) for k in NAMES]
        aux[:] = mesh_values(p)
        marks[:] = p[MARKS, :2]
        conf[:] = quality
        kind[:] = 1
        if not np.isfinite(aux[:2]).all() or max(aux[:2]) > 0.85:
            conf[0] = 0.0
        if not 0.21 < aux[3] < 1.42 or aux[2] > 1.1:
            conf[1] = 0.0
    if style == "anime" or (not hit and style == "game"):
        visible = drawn_eyes(patch)
        lips = drawn_lips(patch)
        seen = [r for r in visible if r]
        if seen and (lips or len(seen) == 2 or hit or seen[0][1] > 0.6):
            for j, r in enumerate(visible):
                if not r:
                    if len(seen) == 1 and not hit:
                        row[j] = seen[0][0]
                    continue
                blink, q, coords = r
                if blink >= 0.71 or (not hit or not conf[0]) or (blink <= 0.27 and row[j] > 0.4):
                    row[j] = blink
                    row[j + 2 : j + 6 : 2] = 0
                    aux[j] = np.nan
                elif hit:
                    row[j] = 0.42 * row[j] + 0.58 * blink
                marks[j * 6 : j * 6 + 6] = coords
            kind[0] = 3 if hit else 2
            conf[0] = max(conf[0] * 0.85, np.mean([r[1] for r in seen]) * (0.8 if len(seen) == 1 else 1.0))
        elif not hit:
            conf[0] = 0.0
        if lips and (seen or hit):
            jaw, smile, frown, q, coords = lips
            row[INDEX["jawForward"] :] = 0.0
            row[INDEX["jawOpen"]] = jaw
            for side in ("Left", "Right"):
                row[INDEX["mouthSmile" + side]] = smile
                row[INDEX["mouthFrown" + side]] = frown
            marks[12:20] = coords
            aux[2:] = np.nan
            conf[1] = q
            kind[1] = 3 if hit else 2
        elif hit:
            # Limit strong lip/brow priors caused by a tiny, stylized mouth.
            row[INDEX["mouthPucker"]] *= 0.27
            row[INDEX["jawOpen"]] = float(clip((aux[2] - 0.029) * 2.35)) if np.isfinite(aux[2]) else 0.0
            kind[1] = 3
            conf[1] *= 0.69
    return row, aux, conf, kind, marks


def run(tmp, video, source, out):
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarkerOptions, FaceLandmarker
    from mediapipe.tasks.python.core.base_options import BaseOptions
    from mediapipe.python import Image, ImageFormat
    from face_signal30 import filter_tracks, PARTS, reliable_frames

    with np.load(source, allow_pickle=False) as inp:
        first = int(inp["first"])
        guide = inp["guide"]
        style = str(inp["style"])
        ranges = inp["ranges"].astype(int)
        requested = inp["requested"].astype(bool)
    cv2.setNumThreads(1)
    n = len(guide)
    # The full mesh and disabled coefficients stay in process memory only.
    raw = np.zeros((n, len(NAMES)), np.float32)
    measurements = np.full((n, 5), np.nan, np.float32)
    confidence = np.zeros((n, 2), np.float32)
    methods = np.zeros((n, 2), np.uint8)
    marks = np.full((n, 30, 2), np.nan, np.float32)
    opts = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=(Path(tmp) / "face_landmarker.task").read_bytes()),
        num_faces=2,
        min_face_detection_confidence=0.30,
        min_face_presence_confidence=0.30,
        output_face_blendshapes=True,
    )
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("原片无法解码")
        if first and (not cap.set(cv2.CAP_PROP_POS_FRAMES, first) or abs(cap.get(1) - first) > 0.5):
            cap.release()
            cap = cv2.VideoCapture(str(video))
            for _ in range(first):
                if not cap.grab():
                    raise ValueError("原片起点超出范围")
        with FaceLandmarker.create_from_options(opts) as detector:
            for i, g in enumerate(guide):
                if not cap.grab():
                    raise ValueError("原片帧数不足")
                if i % 5 == 0:
                    print("FACE", i, flush=True)
                if not np.isfinite(g).all():
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError("原片画面无法读取")
                h, w = frame.shape[:2]
                region = crop_parameters(g, w, h)
                if region is None:
                    continue
                m, _ = region
                patch = cv2.warpAffine(frame, m, (320, 320))
                if patch.std() < 6.0:
                    continue
                mp = detector.detect(
                    Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
                )
                faces = [np.asarray([(a.x, a.y, a.z) for a in face]) * 320 for face in mp.face_landmarks]
                scores = [{f.category_name: f.score for f in row} for row in mp.face_blendshapes]
                if len(scores) != len(faces) or len(faces) > 1 and not choose_face(faces):
                    continue
                raw[i], measurements[i], confidence[i], methods[i], uv = extract(patch, faces, scores, style)
                coords = cv2.transform(uv[None], cv2.invertAffineTransform(m))[0]
                coords[np.any((coords < 0) | (coords >= [w, h]), axis=1)] = np.nan
                marks[i] = coords
                for part, sl in enumerate((slice(0, 12), slice(12, 20))):
                    if np.isfinite(coords[sl]).all(axis=1).sum() < 4:
                        confidence[i, part] = 0
    finally:
        cap.release()
    values = filter_tracks(raw, measurements, confidence, methods, ranges)
    output = {}
    for j, part in enumerate(PARTS):
        if not requested[j]:
            continue
        pick = slice(0, 6) if not j else slice(6, None)
        xy = marks[:, :12] if not j else marks[:, 12:]
        valid = np.zeros(n, bool)
        for a, b in ranges:
            valid[a:b] = reliable_frames(confidence[a:b, j])
        xy[~valid] = np.nan
        output[part] = values[:, pick]
        output[part + "_marks"] = xy
        output[part + "_confidence"] = np.where(valid, confidence[:, j], 0)
        output[part + "_methods"] = np.where(valid, methods[:, j], 0)
    np.savez(out, **output)
    print("FACE", n, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:5])
