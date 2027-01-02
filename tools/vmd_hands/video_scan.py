"""Independent CPU process for a single-person recording and an existing VMD."""

from pathlib import Path
import sys
import numpy as np


def estimate(body, wh):
    # MediaPipe Pose: 11/12 shoulders, 13/14 elbows, 15/16 wrists,
    # 17/18 pinky, 19/20 index, 21/22 thumb. Even slots are actor's right.
    norm = lambda v: np.linalg.norm(v, axis=-1)
    xy = body[:, :, :2].astype(float)
    shoulders = norm(xy[:, 11] - xy[:, 12])
    good = (body[:, 11:13, 3] > 0.45).all(-1) & np.isfinite(shoulders) & (shoulders > 20.0)
    scale = np.median(shoulders[good]) if good.any() else min(wh) * 0.38
    shoulder = np.where(good, np.clip(shoulders, 0.78 * scale, 1.30 * scale), scale)
    base = shoulder[:, None, None]
    wrist = xy[:, 15:17]
    forearm = wrist - xy[:, 13:15]
    elbow_ok = (body[:, 13:15, 3] > 0.4) & (norm(forearm) > 0.16 * shoulder[:, None])
    unit = forearm / np.maximum(norm(forearm)[..., None], 1.0)
    rays = np.stack([xy[:, 17:19], xy[:, 19:21], xy[:, 21:23]], axis=2) - wrist[:, :, None, :]
    visible = np.stack([body[:, 17:19, 3], body[:, 19:21, 3], body[:, 21:23, 3]], axis=2)
    mask = (visible > 0.25) & (norm(rays) < 0.60 * base) & np.isfinite(rays).all(-1)
    confidence = np.where(mask, visible, 0.0) * np.array([0.33, 0.49, 0.18])
    mass = confidence.sum(-1, keepdims=True)
    aim = (np.where(mask[..., None], rays, 0.0) * confidence[..., None]).sum(2) / np.maximum(mass, 0.001)
    fallback = (mass[..., 0] < 0.12) | (norm(aim) < 0.055 * shoulder[:, None])
    aim = np.where(fallback[..., None], 0.16 * base * unit, aim)
    center = wrist + 0.85 * aim
    # The body model's three hand proxies are usually proximal to the fingertips.
    reach = np.where(mask, norm(rays), 0.0).max(-1, keepdims=True)
    size = np.clip(1.68 * reach + 0.07 * base, 0.46 * base, 0.73 * base)
    size = np.where(fallback[..., None], 0.62 * base, size)
    lo = center - 0.5 * size
    hi = center + 0.5 * size
    fraction = np.maximum(0, np.minimum(hi, wh) - np.maximum(lo, 0.0)).prod(-1) / size[..., 0] ** 2
    ok = (body[:, 15:17, 3] > 0.40) & (~fallback | elbow_ok) & (fraction > 0.28)
    boxes = np.concatenate([lo, hi], axis=-1)
    ok &= np.isfinite(boxes).all(-1)
    boxes[~ok] = np.nan
    # Do not clip the visible portion; preserve the projected centre at the edge.
    return boxes.astype(np.float32)


def scan(video, dest):
    from mediapipe.python.solutions.pose import Pose
    from detail_guide import analyze
    import cv2

    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(video))
    poses = []
    pts = []
    scenes = []
    previous = None
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    try:
        if not cap.isOpened():
            raise ValueError("无法解码视频")
        if not (1 <= fps <= 240):
            raise ValueError("无法识别帧率")
        if count > 60000:
            raise ValueError("原片太长，请截成少于 60000 帧的短片")
        with Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=False,
            min_detection_confidence=0.35,
            min_tracking_confidence=0.45,
        ) as detector:
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                h, w = img.shape[:2]
                if poses and wh != (w, h):
                    raise ValueError("分辨率改变，请分段处理")
                wh = (w, h)
                pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) * 0.001)
                r = min(1.0, 1280 / max(wh))
                pic = (
                    cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
                    if r < 1
                    else img
                )
                stamp = cv2.resize(pic, (32, 32), interpolation=cv2.INTER_AREA).astype(float)
                if previous is not None and abs(stamp - previous).mean() > 39:
                    scenes.append(len(poses))
                previous = stamp
                p = detector.process(cv2.cvtColor(pic, cv2.COLOR_BGR2RGB))
                poses.append(
                    [[k.x * w, k.y * h, k.z * w, k.visibility] for k in p.pose_landmarks.landmark]
                    if p.pose_landmarks
                    else np.full((33, 4), np.nan)
                )
                if len(poses) % 60 == 0:
                    print(f"定位手腕 {len(poses)} / {count}", flush=True)
                if len(poses) > 60000:
                    raise ValueError("请将素材分段处理")
    finally:
        cap.release()
    if len(poses) < 12 or (count and len(poses) < count * 0.97):
        raise ValueError("视频过短或解码中断")
    pts = np.asarray(pts)
    if not np.isfinite(pts).all() or (np.diff(pts) <= 0).any():
        print("未读到完整时间戳，按标称帧率估计", flush=True)
        pts = np.arange(len(poses)) / fps
    pts -= pts[0]
    folder = Path(dest).parent
    source = folder / "boxes.npy"
    boxes = estimate(np.asarray(poses, dtype=np.float32), wh)
    np.save(source, boxes, allow_pickle=False)
    if not np.isfinite(boxes).any():
        raise ValueError("未发现清晰手腕，无法定位")

    def progress(i):
        if (i - 1) % 40 == 0 or i == len(poses):
            print(f"复核指节 {i} / {len(poses)}", flush=True)

    observations = folder / "obs.npz"
    analyze(video, source, 0, observations, progress)
    with np.load(observations, allow_pickle=False) as obs:
        np.savez(dest, ts=pts, scenes=np.array(scenes, dtype=int), **dict(obs))


if __name__ == "__main__":
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "flowhmr/utils"), sys.argv[1]]
    scan(sys.argv[2], sys.argv[3])
