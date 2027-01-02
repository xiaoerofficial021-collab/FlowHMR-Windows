"""Re-check an existing FlowHMR VMD from an independent single-person video.
All joint edits are local; infer offset and axes from this pair. No model files
or video frames are stored next to the user's input.
"""

from pathlib import Path
import hashlib, sys, tempfile, subprocess, zipfile, struct
from collections import defaultdict
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "flowhmr/utils")]
from check_motion import BONE, decode, identify, inspect_vmd, DIGITS

SIDES = "左右"
DIG = ("食指", "中指", "无名指", "小指")
LINEAR = bytes(8) + bytes([127] * 8)
FLOW_CURVE = b"".join(LINEAR[i:] + bytes(i) for i in range(4))
U32 = struct.Struct("<I")


def read_vmd(path):
    if path.stat().st_size > 160 * 1024 * 1024:
        raise ValueError("请分段处理 160 MB 以内的文件")
    b = path.read_bytes()
    if (
        not b.startswith(b"Vocaloid Motion Data 0002")
        or len(b) < 54
        or (decode(b[30:50]) != "FlowHMR" and b[101:165] != FLOW_CURVE)
    ):
        raise ValueError("仅支持 FlowHMR 直接导出的 VMD 2，请用原始导出文件")
    n = U32.unpack_from(b, 50)[0]
    if not (0 < n < 1_400_000 and len(b) >= 54 + n * 111):
        raise ValueError("骨骼键区异常")
    tracks = defaultdict(list)
    last = 0
    for pos in range(54, 54 + 111 * n, 111):
        name, t, *values = BONE.unpack_from(b, pos)
        last = max(last, t)
        k = identify(decode(name))
        if k and k[1] in DIGITS:
            if not np.isfinite(values).all() or abs(np.linalg.norm(values[3:]) - 1) > 0.01:
                raise ValueError("旋转或位移异常")
            tracks[k].append((t, pos))
    if not (29 <= last <= 18000) or len(tracks) < 6:
        raise ValueError("需要 1 秒到 10 分钟、含可识别手指的动作")
    inspect_vmd(path)
    dense = {}
    index = {}
    for key, rows in tracks.items():
        rows.sort()
        t, p = map(np.array, zip(*rows))
        if np.any(np.diff(t) <= 0):
            raise ValueError("存在同帧重键或重复映射，已停止")
        if len(t) < 3 or t[0] != 0 or t[-1] != last:
            continue
        if np.any(np.diff(t) > 1):
            for off in p[1:][np.diff(t) > 1]:
                ctrl = b[off + 47 : off + 63]
                if ctrl[:4] != ctrl[4:8] or ctrl[8:12] != ctrl[12:] or max(ctrl) > 127:
                    raise ValueError("存在非线性缺键区间，请导出逐帧版")
        q = np.array([struct.unpack_from("<4f", b, off + 31) for off in p])
        dense[key] = Slerp(t, Rotation.from_quat(q))(np.arange(last + 1)).as_rotvec(degrees=True)
        index[key] = (t, p)
    return b, dense, index, last + 1


def get_proxy(dense, n):
    # Signed Z assesses flexion only for a conventional left/right MMD rig.
    x = np.full((n, 2, 4), np.nan)
    for s, side in enumerate(SIDES):
        for i, f in enumerate(DIG):
            r = dense.get((side, f + "2"))
            if r is not None:
                x[:, s, i] = r[:, 2] * (-1 if s == 0 else 1)
    return x


def alignment(x, obs):
    """Compare each joint to itself, so standing left/right differences
    cannot create a spurious correlation. Refuse ambiguous near-repeats."""
    t, a, c = obs["ts"], obs["angles"], obs["confidence"]
    n = len(x)
    if (
        t.ndim != 1
        or len(t) < 12
        or not np.isfinite(t).all()
        or (np.diff(t) <= 0).any()
        or a.shape != c.shape
        or a.shape != (len(t), 2, 4)
    ):
        raise ValueError("时间戳或关节数据错误")
    margin = round(30 * float(t[-1])) - (n - 1)
    if not (-35 <= margin <= 150):
        raise ValueError("视频与动作时长差距太大，请使用导出时的同一片段和速度")

    def measure(ids, flip=False):
        ax = np.clip(ids, 0, len(t) - 1)
        y = a[ax]
        q = c[ax]
        if flip:
            y = y[:, ::-1]
            q = q[:, ::-1]
        valid = (
            np.isfinite(x)
            & np.isfinite(y)
            & (q >= 0.55)
            & (y >= 0)
            & (y <= 120)
            & ((ids >= 0) & (ids < len(t)))[:, None, None]
        )
        w = valid.sum(0)
        denom = np.maximum(1, w)
        X, Y = [np.where(valid, z - np.where(valid, z, 0.0).sum(0) / denom, 0.0) for z in (x, y)]
        xx = (X * X).sum(0)
        yy = (Y * Y).sum(0)
        ok = (w >= max(12, 0.08 * n)) & (xx > 9**2 * w) & (yy > 9**2 * w)
        coeff = (X * Y).sum(0) / np.sqrt(np.maximum(1.0, xx * yy))
        count = int(w[ok].sum())
        if count < max(65, n * 0.5) or ok.sum() < 3:
            return -2.0, count
        return float(np.average(coeff[ok], weights=w[ok])), count

    candidates = []
    for off in range(min(-15, margin - 10), max(16, margin + 16)):
        u = (np.arange(n) + off) / 30.0
        j = np.searchsorted(t, u).clip(1, len(t) - 1)
        j -= (u - t[j - 1]) <= (t[j] - u)
        j[u < t[0] - 0.017] = -1
        j[u > t[-1] + 0.017] = len(t)
        score, count = measure(j)
        candidates.append((score, count, off, j))
    best, num, shift, ids = max(candidates, key=lambda row: row[0])
    alt = max([s for s, _, i, _ in candidates if abs(i - shift) >= 8] + [-2.0])
    if best < 0.54 or best - alt < 0.055 or measure(ids, True)[0] > best + 0.02:
        raise ValueError("无法可靠确定动作对应关系。请检查是否同一人、同速、同镜像，或用 05 按帧修补")
    return shift, ids, best, num


def principal(r):
    val, vec = np.linalg.eigh(np.cov(r.T))
    return vec[:, -1], val[-1] / max(val.sum(), 0.001)


def bounded_delta(target, weight, scenes, rate):
    """Solve for the smallest smooth delta compatible with trusted targets.
    Observations separated by lost tracking or cuts are never linked. The
    correction ramps down inside valid spans and is zero elsewhere.
    """
    out = np.zeros_like(target)
    mask = (weight > 0.02) & np.isfinite(target)
    cuts = np.flatnonzero(mask[1:] != mask[:-1]) + 1
    for block in np.split(np.arange(len(mask)), np.union1d(cuts, np.asarray(scenes, dtype=int))):
        if len(block) < 2 or not mask[block[0]]:
            continue
        v = target[block].copy()
        w = weight[block]
        for _ in range(2):
            prev = np.r_[0, v[:-1]]
            nxt = np.r_[v[1:], 0]
            v = (target[block] * w + 0.49 * (prev + nxt)) / (1.0 + 0.98)
        for i in range(len(v)):
            p = v[i - 1] if i else 0.0
            v[i] = np.clip(v[i], p - rate, p + rate)
        for i in range(len(v) - 1, -1, -1):
            p = v[i + 1] if i + 1 < len(v) else 0.0
            v[i] = np.clip(v[i], p - rate, p + rate)
        out[block] = v
    return out


def refit(dense, n, obs, gain=1.0):
    from fine_hands import supported_observations, ramp

    if not (0.0 < gain <= 1.0):
        raise ValueError("强度超出范围")
    proxy = get_proxy(dense, n)
    shift, j, score, num = alignment(proxy, obs)
    scenes = np.searchsorted(j, np.asarray(obs["scenes"], dtype=int))
    ranges = [(int(i), int(i)) for i in scenes]
    idx = j.clip(0, len(obs["ts"]) - 1)
    good = (j >= 0) & (j < len(obs["ts"]))

    def series(a, b, threshold):
        vals = obs[a][idx]
        conf = obs[b][idx].copy()
        conf[~good] = 0
        return supported_observations(vals, conf, ranges, threshold)

    angles, trust = series("angles", "confidence", 0.52)
    ends, et = series("distal", "distal_confidence", 0.65)
    output = {}
    summary = []

    def apply(key, delta):
        if key not in dense:
            return
        # Smooth only the correction vector, with zero anchors at each
        # unsupported boundary. Do not smooth, resample or retime the body.
        orig = dense[key]
        limits = np.zeros(n, bool)
        limits[np.asarray(scenes, dtype=int).clip(0, n - 1)] = True
        region = np.cumsum(limits)
        vel = np.linalg.norm(np.diff(orig, axis=0), axis=1)
        gain_v = 1.0 - ramp((np.maximum(np.r_[0.0, vel], np.r_[vel, 0.0]) - 8.0) / 6.0)
        for _ in range(3):
            gain_v = np.minimum(gain_v, np.minimum(np.r_[1.0, gain_v[:-1]], np.r_[gain_v[1:], 1.0]) + 0.26)
        preferred = delta * gain * gain_v[:, None]
        # Projected least squares. Penalize angular acceleration within
        # a shot while never inventing a correction in a tracking gap.
        # The hinge and the sign of every allowed edit come from that track.
        vector = delta / np.maximum(1.0e-7, np.linalg.norm(delta, axis=1))[:, None]
        amount = np.linalg.norm(preferred, axis=1)
        cap = np.minimum(amount * 1.25, amount + 2.5 * gain)
        cap = np.minimum(cap, 32 * gain)
        turn = amount.copy()
        for _ in range(36):
            pose = orig + turn[:, None] * vector
            acc = pose[:-2] + pose[2:] - 2.0 * pose[1:-1]
            acc[region[:-2] != region[2:]] = 0
            grad = np.zeros_like(pose)
            grad[:-2] += acc
            grad[1:-1] -= 2.0 * acc
            grad[2:] += acc
            turn = np.clip(turn - 0.046 * (turn - amount + 2.15 * (grad * vector).sum(1)), 0, cap)
        delta = turn[:, None] * vector
        change = np.linalg.norm(delta, axis=1)
        if np.any(change > 0.05):
            output[key] = dense[key] + delta
            summary.append(("".join(key), int((change > 0.05).sum()), round(float(change.max()), 2)))

    for s, side in enumerate(SIDES):
        sign = -1 if s == 0 else 1
        for k, f in enumerate(DIG):
            mid = (side, f + "2")
            base = (side, f + "1")
            tip = (side, f + "3")
            if mid not in dense:
                continue
            axis, frac = principal(dense[mid])
            if frac < 0.68 or abs(axis[2]) < 0.76:
                continue
            axis *= np.sign(axis[2]) * sign
            a = angles[:, s, k]
            c = trust[:, s, k]
            h = proxy[:, s, k]
            use = np.isfinite(a)
            if (
                use.sum() < 10
                or np.std(h[use]) < 7
                or np.std(a[use]) < 7
                or np.corrcoef(a[use], h[use])[0, 1] < 0.36
            ):
                continue
            # Image-based neutral observations usually have a nonzero magnitude.
            # Adjust gently towards full extension only when the image supports it.
            goal = np.clip(a - 9 * (1 - ramp((a - 10) / 35)), 0, 102)
            err = goal - h
            drive = err * ramp((abs(err) - 2.0) / 9.0)
            conf = 0.55 + 0.45 * ramp((c - 0.52) / 0.36)
            conf[~use] = 0
            delta = bounded_delta(np.clip(0.85 * drive, -32, 32), conf, scenes, 4.6)
            apply(mid, delta[:, None] * axis)
            if base in dense:
                # Do not turn a claw into a fist. The base only receives a small
                # correction for over-extension when the same digit looks straight.
                r = dense[base]
                x = r[:, 2] * sign
                d = np.clip((-8 - x) * 0.72, 0, 10) * (1 - ramp((a - 12) / 16))
                adjust = bounded_delta(d, conf, scenes, 2.0)
                apply(base, adjust[:, None] * np.array([0.0, 0.0, sign]))
            if tip not in dense:
                continue
            r = dense[tip]
            vec, ratio = principal(r)
            if ratio < 0.54 or abs(vec[2]) < 0.60:
                continue
            vec *= sign * np.sign(vec[2])
            m = ends[:, s, k]
            w = et[:, s, k]
            target = np.clip(m - 6 * (1 - ramp((m - 6) / 16)), 0, 78)
            z = r[:, 2] * sign
            e = target - z
            # DIP may straighten independently of the PIP. Use its own image
            # evidence. Don't infer its angle as a fixed fraction of its neighbour.
            wt = np.where(use & np.isfinite(m), conf * ramp((w - 0.53) / 0.32), 0.0)
            d = bounded_delta(np.clip(0.68 * e * ramp((abs(e) - 4) / 12), -28, 21), wt, scenes, 3.8)
            # Suppress only unusually large lateral residuals around this
            # finger's own axis. Preserve its neutral offset and normal spread.
            perp = r - (r @ vec)[:, None] * vec
            residual = perp - np.median(perp, axis=0)
            size = np.linalg.norm(residual, axis=1)
            trim = bounded_delta(np.clip((size - 15) * 0.55, 0, 10), wt, scenes, 1.8)
            apply(tip, d[:, None] * vec - residual * (trim / np.maximum(size, 0.001))[:, None])
        # Learn polarity from the clip. A thumb may use different axes on
        # different rigs. Its first two joints never receive this correction.
        key = (side, "拇指2")
        if key in dense:
            r = dense[key]
            axis, ratio = principal(r)
            m = ends[:, s, 4]
            w = et[:, s, 4]
            ok = np.isfinite(m) & (w >= 0.8)
            z = r @ axis
            if ok.sum() < 24 or ratio < 0.62 or np.std(z[ok]) < 6 or np.std(m[ok]) < 6:
                continue
            corr = np.corrcoef(z[ok], m[ok])[0, 1]
            if abs(corr) < 0.65:
                continue
            axis *= np.sign(corr)
            z *= np.sign(corr)
            err = (m - np.median(m[ok])) - (z - np.median(z[ok]))
            d = bounded_delta(np.clip(err * 0.46, -9, 9), ok * w, scenes, 2.0)
            apply(key, d[:, None] * axis)
    if not output:
        raise ValueError("没有足够的连续可信数据或弯曲方向不符，已保留原动作")
    return output, dict(offset=shift, score=score, samples=num, summary=summary)


def encode(b, index, changes):
    raw = bytearray(b)
    extra = bytearray()
    n = U32.unpack_from(b, 50)[0]
    for key, new in changes.items():
        ts, offsets = index[key]
        quats = Rotation.from_rotvec(new, degrees=True).as_quat()
        if len(quats) != ts[-1] + 1 or not np.isfinite(quats).all():
            raise ValueError("修补结果异常")
        for frame, q in enumerate(quats):
            i = np.searchsorted(ts, frame)
            p = offsets[i]
            orig = struct.unpack_from("<4f", b, p + 31)
            if np.dot(orig, q) < 0:
                q = -q
            if ts[i] == frame:
                if np.linalg.norm(q - orig) > 1.0e-7:
                    struct.pack_into("<4f", raw, p + 31, *q)
            else:
                w = (frame - ts[i - 1]) / (ts[i] - ts[i - 1])
                left = struct.unpack_from("<3f", b, offsets[i - 1] + 19)
                right = struct.unpack_from("<3f", b, p + 19)
                pos = [x + w * (y - x) for x, y in zip(left, right)]
                extra += struct.pack("<15sI7f", b[p : p + 15], frame, *pos, *q) + b[p + 47 : p + 111]
    U32.pack_into(raw, 50, n + len(extra) // 111)
    # FlowHMR writes keys in chronological order. Keep that property even
    # for importers that do not sort each track. Original record order is stable.
    if extra:
        width = np.dtype([("name", "V15"), ("frame", "<u4"), ("rest", "V92")])
        first = np.frombuffer(raw, dtype=width, offset=54, count=n)
        merged = np.concatenate([first, np.frombuffer(extra, dtype=width)])
        if np.any(first["frame"][1:] < first["frame"][:-1]):
            raise ValueError("原动作关键帧未按时间排列，请使用原始导出文件")
        order = np.argsort(merged["frame"], kind="stable")
        return b"".join([raw[:54], merged[order].tobytes(), raw[54 + 111 * n :]])
    return bytes(raw)


def write_copy(path, payload):
    for i in range(1, 1000):
        out = path.with_name(path.stem + "_指节复核" + ("" if i == 1 else "_" + str(i)) + ".vmd")
        try:
            with out.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            continue
        return out
    raise ValueError("同名文件过多")


def main(paths):
    files = [Path(p).resolve() for p in paths]
    videos = [p for p in files if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")]
    motions = [p for p in files if p.suffix.lower() == ".vmd"]
    if len(paths) != 2 or len(motions) != 1 or len(videos) != 1 or not all(p.is_file() for p in files):
        raise ValueError("用法　python refit.py 单人原视频.mp4 动作.vmd")
    path = motions[0]
    b, dense, index, n = read_vmd(path)
    print("正在分析原视频。只处理指骨，保留原文件。")
    try:
        from guide_runner import PACKAGE
        from fine_hands import supported_observations
    except ImportError as exc:
        raise ValueError("视频复核需要手部精修模块及关键点运行组件，详见此目录的 README.md") from exc
    archive = HERE.parents[1] / "flowhmr/utils/detail_mp.zip"
    if not archive.is_file():
        raise ValueError("未找到手部组件，请运行 tools/detail_runtime/prepare.py --download。")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PACKAGE:
        raise ValueError("组件校验失败")
    if sys.version_info[:2] != (3, 10) or sys.platform != "win32":
        raise ValueError("需要原版 Windows 便携包运行环境")
    with tempfile.TemporaryDirectory(prefix="vmd-fix-") as d:
        with zipfile.ZipFile(archive) as z:
            z.extractall(d)
        result = Path(d) / "guide.npz"
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-u",
                "-X",
                "utf8",
                str(HERE / "video_scan.py"),
                d,
                str(videos[0]),
                str(result),
            ],
            cwd=d,
            check=True,
        )
        with np.load(result, allow_pickle=False) as obs:
            changes, stats = refit(dense, n, obs)
    print(
        "估计视频起点相对 VMD 为 %+d 帧（30 FPS），开合趋势相关系数 %.3f。"
        % (stats["offset"], stats["score"])
    )
    for name, count, amount in stats["summary"]:
        print(f"{name}　{count} 帧，最大调整约 {amount:.1f}°")
    dest = write_copy(path, encode(b, index, changes))
    print("已生成", dest, "\n请用原 PMX 检查指尖与手掌接触。")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception as err:
        print("已停止　" + str(err))
        sys.exit(1)
