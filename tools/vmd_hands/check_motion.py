# -*- coding: utf-8 -*-
"""FlowHMR v0.5.1 离线轨道检查。只读输入，报告以独占创建方式写到原文件旁。"""

from __future__ import annotations
from array import array
from collections import defaultdict
import heapq
import math
from pathlib import Path
import re
import struct
import sys
import unicodedata
import zipfile

MAX_FILE = 256 * 1024 * 1024
MAX_BONES = 2_000_000
MAX_PER_TRACK = 200_000
MAX_NAMES = 4096
MAX_TIMELINE = 200_000
MAX_NPZ_FRAMES = 120_000
BONE = struct.Struct("<15sI7f64x")
DISPLAY = struct.Struct("<IBI")
IK = struct.Struct("<20sB")
U32 = struct.Struct("<I")
SIDE = ("左", "右")
FINGERS = ("食指", "中指", "小指", "无名指", "拇指")  # SMPL-H joint order
FINGER_JP = ("人指", "中指", "小指", "薬指", "親指")
IK_ROLES = ("脚 IK", "脚尖 IK")
MAIN = ("脚踝", "前足／脚尖", *IK_ROLES, "手腕")
DIGITS = tuple(f + str(k) for f in FINGERS for k in ((0, 1, 2) if f == "拇指" else (1, 2, 3)))
ROLES = (*MAIN, *DIGITS)
ALIASES = {
    "脚踝": ("足首", "足首d", "脚踝", "踝", "ankle", "foot"),
    "前足／脚尖": ("つま先", "つまさき", "爪先", "足先", "足先ex", "脚尖", "toe", "toes", "toebase"),
    "脚 IK": ("足ik", "脚ik", "footik", "ikfoot", "ankleik"),
    "脚尖 IK": ("つま先ik", "つまさきik", "爪先ik", "足先ik", "脚尖ik", "toeik", "iktoe"),
    "手腕": ("手首", "手腕", "wrist", "hand"),
}
FINGER_OTHER = (
    ("人差指", "人差し指", "人指し指", "index"),
    ("middle",),
    ("little", "pinky"),
    ("藥指", "薬指", "ring"),
    ("母指", "thumb"),
)
for j, label in enumerate(FINGERS):
    for n in (0, 1, 2) if j == 4 else (1, 2, 3):
        ALIASES[label + str(n)] = tuple(x + str(n) for x in (label, FINGER_JP[j], *FINGER_OTHER[j]))
LOOKUP = {}
for side, english, short in zip(SIDE, ("left", "right"), ("l", "r")):
    for role, words in ALIASES.items():
        for word in words:
            for prefix in (side, english, short):
                LOOKUP[prefix + word] = LOOKUP[word + prefix] = (side, role)


def identify(name):
    normalized = unicodedata.normalize("NFKC", name).casefold()
    return LOOKUP.get(re.sub(r"[\s._:/-]+", "", normalized))


def decode(field):
    # Windows-31J covers Shift-JIS Japanese and its Windows extensions.
    raw = field.split(b"\0", 1)[0].decode("cp932", errors="replace")
    return "".join(c if c.isprintable() else "�" for c in raw).strip()


def angle(a, b):
    d = abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])
    return math.degrees(2.0 * math.acos(min(1.0, d)))


def analyze(samples, has_position):
    """输入为按帧排序、局部坐标下的 (帧, xyz 或 None, 单位 XYZW)。"""
    total = duplicates = adjacent = suspicious = 0
    deviation = travel = peak = peak_dist = 0.0
    worst = []
    prev = None
    for frame, pos, q in samples:
        if prev is None:
            first = frame
            p0, q0 = pos, q
        else:
            pf, pp, pq = prev
            if frame == pf:
                duplicates += 1
            if frame == pf + 1:
                adjacent += 1
                da = angle(q, pq)
                dx = math.dist(pp, pos) if has_position else 0.0
                peak = max(peak, da)
                peak_dist = max(peak_dist, dx)
                score = max(da / 45.0, dx / 1.25)
                if score > 1.0:
                    suspicious += 1
                    heapq.heappush(worst, (score, pf, frame, da, dx))
                    if len(worst) > 5:
                        heapq.heappop(worst)
        deviation = max(deviation, angle(q, q0))
        if has_position:
            travel = max(travel, math.dist(pos, p0))
        prev = (frame, pos, q)
        total += 1
    if not total:
        raise ValueError("轨道为空")
    changed = deviation > 0.1 or travel > 0.001
    status = "仅一键，无法判定变化" if total == 1 else "有变化" if changed else "近似恒定"
    stats = f"{status}，{total} 键，帧 {first}–{frame}，偏转 {deviation:.2f}°"
    if has_position:
        stats += f"，位移 {travel:.4f}"
    if adjacent:
        stats += f"，相邻最大 {peak:.2f}°" + (f" / {peak_dist:.4f}" if has_position else "")
    else:
        stats += "，无连续帧可查"
    if adjacent and frame - first > adjacent:
        stats += f"，仅检查 {adjacent} 对相邻帧"
    if duplicates:
        stats += f"，同帧重键 {duplicates} 个，需核对"
    if worst:

        def event(item):
            _, f1, f2, da, dx = item
            return f"{f1}→{f2} ({da:.1f}°" + (f" / {dx:.3f}" if has_position else "") + ")"

        stats += f"\n    疑似跳变 {suspicious} 处，按幅度列前 5 处　" + "，".join(
            map(event, sorted(worst, reverse=True))
        )
    return stats, changed, suspicious


def track_samples(flat):
    indices = range(0, len(flat), 8)
    if any(i and flat[i] < flat[i - 8] for i in indices):
        indices = sorted(indices, key=flat.__getitem__)
    for i in indices:
        yield int(flat[i]), flat[i + 1 : i + 4], flat[i + 4 : i + 8]


def timeline(keys, labels=("关", "开")):
    if not keys:
        return "未写入"
    # Sorting by frame is stable, so the last switch for the same frame wins.
    keys = sorted(dict(keys).items())
    states = [(f, value) for i, (f, value) in enumerate(keys) if not i or keys[i - 1][1] != value]
    result = "，".join(f"帧 {f} {labels[v]}" for f, v in states[:24])
    if len(states) > 24:
        result += f" … 共 {len(states)} 段，末段从帧 {states[-1][0]} {labels[states[-1][1]]}"
    return result


def summarize(tracks, is_vmd):
    lines, detail, jumps = [], [], 0
    for side in SIDE:
        detail.extend(["", f"【{side}侧轨道】"])
        fingers = active = 0
        for role in ROLES:
            group = tracks.get((side, role), [])
            if role in DIGITS:
                fingers += bool(group)
                active += any(row[2] for row in group)
            if not group:
                state = "不适用，NPZ 无 MMD 控制轨" if not is_vmd and role in IK_ROLES else "未匹配"
                detail.append(f"{side}{role}　{state}")
            for name, stats, changed, count in group:
                jumps += count
                detail.append(f"{side}{role} [{name}]　{stats}")
        lines.append(f"{side}手指　匹配 {fingers}/15 个标准指节，其中 {active} 个有变化")
    lines.append(f"合计发现 {jumps} 处疑似跳变（按轨道计，快动作和切镜也会触发）。")
    return lines + detail


def inspect_vmd(path):
    tracks = defaultdict(list)
    raw = defaultdict(lambda: array("d"))
    switches = defaultdict(list)
    display = []
    names, unknown = {}, []
    invalid = 0
    nonlinear = set()
    first, last = None, None
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        stream.seek(0)

        def read(n, field):
            data = stream.read(n)
            if len(data) != n:
                raise ValueError(f"VMD 文件截断，未读完{field}")
            return data

        def count(field, width, limit):
            n = U32.unpack(read(4, field))[0]
            if n > limit:
                raise ValueError(f"{field}数量 {n} 超出检查上限 {limit}")
            if n * width > size - stream.tell():
                raise ValueError(f"VMD 文件截断，{field}长度与记录数不符")
            return n

        magic = read(30, "文件头").split(b"\0", 1)[0].rstrip()
        if magic == b"Vocaloid Motion Data 0002":
            model_len = 20
        elif magic == b"Vocaloid Motion Data file":
            model_len = 10
        else:
            raise ValueError("未识别的 VMD 文件头")
        model = decode(read(model_len, "模型名"))
        n = count("骨骼关键帧", BONE.size, MAX_BONES)
        for _ in range(n):
            record = read(BONE.size, "骨骼关键帧")
            field, frame, x, y, z, i, j, k, w = BONE.unpack(record)
            if field not in names:
                if len(names) >= MAX_NAMES:
                    raise ValueError("VMD 骨名种类过多")
                name = decode(field)
                names[field] = name, identify(name)
                if not names[field][1] and len(unknown) < 30:
                    unknown.append(name or "空名")
            name, identifier = names[field]
            first = frame if first is None else min(frame, first)
            last = frame if last is None else max(frame, last)
            if not identifier:
                continue
            if identifier[1] in DIGITS:
                x1, y1, x2, y2 = record[50:63:4]
                if x1 != y1 or x2 != y2 or max(x1, x2) > 127:
                    nonlinear.add(name)
            norm = math.hypot(i, j, k, w)
            if not (math.isfinite(norm) and norm > 1e-8 and all(map(math.isfinite, (x, y, z)))):
                invalid += 1
                continue
            values = raw[name]
            if len(values) >= MAX_PER_TRACK * 8:
                raise ValueError(f"单轨超过 {MAX_PER_TRACK} 键")
            values.extend((frame, x, y, z, i / norm, j / norm, k / norm, w / norm))
        # Older writers end exactly on a section boundary. Never skip a partial field.
        for title, width in (("表情", 23), ("摄像机", 61), ("灯光", 28), ("阴影", 9)):
            if stream.tell() == size:
                break
            stream.seek(count(title, width, MAX_BONES) * width, 1)
        switch_count = 0
        if stream.tell() < size:
            for _ in range(count("显示帧", 9, MAX_TIMELINE)):
                frame, visible, n_ik = DISPLAY.unpack(read(9, "模型显示帧"))
                switch_count += n_ik
                if n_ik > MAX_NAMES or switch_count > MAX_TIMELINE or visible > 1:
                    raise ValueError("模型显隐值无效或 IK 开关数量超出上限")
                display.append((frame, visible))
                for _ in range(n_ik):
                    field, enabled = IK.unpack(read(21, "IK 开关"))
                    if enabled > 1:
                        raise ValueError(f"帧 {frame} 的 IK 开关值无效")
                    name = decode(field)
                    identifier = identify(name)
                    if identifier and identifier[1] in IK_ROLES:
                        if len(switches) >= MAX_NAMES and name not in switches:
                            raise ValueError("IK 名称过多")
                        switches[name].append((frame, enabled))
        trailing = size - stream.tell()
    for name, values in raw.items():
        tracks[identify(name)].append((name, *analyze(track_samples(values), True)))
    span = f"{first}–{last}" if n else "无"
    lines = [
        f"VMD　模型 {model or '未命名'}　骨骼键 {n}　帧范围 {span}",
        "位移采用 VMD 模型单位。只匹配常见骨名，兼容全半角和部分英文别名。",
        "未匹配不等于没有动作。骨名不同、FK 烘焙和 IK 控制方式都会影响结果。",
    ]
    if invalid:
        lines.append(f"警告　已跳过 {invalid} 个非有限数或零四元数的目标键，对应轨道统计不完整。")
    if trailing:
        lines.append(f"警告　显隐段后有 {trailing} 字节未解析。")
    lines.extend(["", "【模型显隐与脚部 IK 开关】", "模型　" + timeline(display, ("隐藏", "显示"))])
    for side in SIDE:
        for role in IK_ROLES:
            matching = [k for k in switches if identify(k) == (side, role)]
            if not matching:
                lines.append(f"{side}{role}　未写入开关，需核对导入器或模型默认状态")
            for name in matching:
                lines.append(f"{side}{role} [{name}]　" + timeline(switches[name]))
    lines += ["IK 开关与骨骼关键帧独立。若 IK 关闭，优先核查脚踝和前足 FK 轨道。", ""]
    lines += summarize(tracks, True)
    if any(identify(name)[1] in DIGITS for name in raw):
        lines += [
            "",
            "【指骨补充检查】",
            "线性插值时，每帧旋转步长为相邻两键的最短弧夹角除以间隔帧数。此项不计入上面的相邻原始键统计。",
        ]
        for name, values in raw.items():
            if identify(name)[1] not in DIGITS:
                continue
            prev = None
            peak = (-1.0, 0, 0)
            if name in nonlinear:
                lines.append(name + "　含非线性旋转曲线，跳过步长推算")
                continue
            for cur in track_samples(values):
                if prev is not None and prev[0] < cur[0]:
                    step = angle(cur[2], prev[2]) / (cur[0] - prev[0])
                    peak = max(peak, (step, prev[0], cur[0]))
                prev = cur
            if peak[0] >= 0:
                lines.append(f"{name}　最大旋转步长 {peak[0]:.2f}°/帧　两键 {peak[1]}–{peak[2]}")
    if unknown:
        lines += ["", "其他骨名（最多 30 个，含正常的躯干等轨道）", "、".join(unknown)]
    return lines


def inspect_npz(path):
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation
    except ImportError as exc:
        raise ValueError("NPZ 检查需要 NumPy 和 SciPy，请使用 FlowHMR 自带的 Python 运行") from exc

    # Validate the selected NPY headers before a caller-controlled shape can allocate memory.
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if len(entries) > 256 or sum(i.file_size for i in entries) > 512 * 1024 * 1024:
            raise ValueError("NPZ 条目过多或解压后超过 512 MiB")
        members = {i.filename: i for i in entries}
        if len(members) != len(entries) or "poses.npy" not in members:
            raise ValueError("NPZ 含重名条目或缺少 poses 数组")
        for key in ("poses", "foot_contacts", "mocap_framerate"):
            if key in members:
                raise ValueError(f"NPZ 内部名称有歧义，无法读取 {key}")
            info = members.get(key + ".npy")
            if info is None:
                continue
            with archive.open(info) as f:
                version = np.lib.format.read_magic(f)
                reader = {
                    (1, 0): np.lib.format.read_array_header_1_0,
                    (2, 0): np.lib.format.read_array_header_2_0,
                }.get(version)
                if reader is None:
                    raise ValueError(f"{key} 的 NPY 版本不受支持")
                shape, _, dtype = reader(f)
                if dtype.kind not in "fiub" or dtype.itemsize > 8 or any(n < 0 for n in shape):
                    raise ValueError(f"{key} 不是支持的实数数组")
                if math.prod(shape) * dtype.itemsize != info.file_size - f.tell():
                    raise ValueError(f"{key} 长度与形状不符")
                if key == "poses" and not (
                    shape and 0 < shape[0] <= MAX_NPZ_FRAMES and shape[1:] in ((156,), (52, 3))
                ):
                    raise ValueError(f"要求 poses 为 [N,156] 或 [N,52,3]，N 在 1 至 {MAX_NPZ_FRAMES} 之间")
                if key == "mocap_framerate" and math.prod(shape) != 1:
                    raise ValueError("帧率必须只有一个值")
                if key == "foot_contacts" and math.prod(shape) > MAX_NPZ_FRAMES * 6:
                    raise ValueError("接触数组过大")
    with np.load(path, allow_pickle=False) as motion:
        poses = motion["poses"].reshape(-1, 52, 3)
        n = len(poses)
        if not np.isfinite(poses).all():
            raise ValueError("poses 中含非有限数")
        fps = float(motion["mocap_framerate"].item()) if "mocap_framerate" in motion else None
        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("帧率无效")
        contacts = motion["foot_contacts"] if "foot_contacts" in motion else None
    rate = f"{fps:g} FPS" if fps else "未记录帧率"
    lines = [
        f"FlowHMR SMPL-H　{n} 帧，索引 0–{n - 1}，{rate}",
        "此处检查源动作局部旋转。NPZ 不包含 PMX 的 IK、模型显隐开关及控制骨。",
    ]
    if contacts is None:
        lines.append("未找到 foot_contacts，无法统计接触。")
    elif (
        contacts.shape != (n, 4)
        or not np.isfinite(contacts).all()
        or contacts.min() < 0
        or contacts.max() > 1
    ):
        lines.append("foot_contacts 不符合 N×4、数值 0–1 的预期，跳过接触统计。")
    else:
        lines += ["", "【接触信号】数值大于 0.75 的帧占比，仅供排查支撑阶段。"]
        for col, name in enumerate(("左脚跟", "左前足", "右脚跟", "右前足")):
            mask = contacts[:, col] > 0.75
            changes = np.flatnonzero(mask[1:] != mask[:-1]) + 1
            events = [(0, int(mask[0]))] + [(int(i), int(mask[i])) for i in changes]
            lines.append(f"{name}　{mask.mean():.1%}　" + timeline(events, ("低", "高")))
    tracks = defaultdict(list)
    for s, side in enumerate(SIDE):
        ids = [("脚踝", 7 + s), ("前足／脚尖", 10 + s), ("手腕", 20 + s)]
        ids += [(label, 22 + 15 * s + i) for i, label in enumerate(DIGITS)]
        for role, j in ids:
            q = Rotation.from_rotvec(poses[:, j, :].astype(np.float64)).as_quat()
            if not np.isfinite(q).all():
                raise ValueError(f"关节 {j} 旋转值超出计算范围")
            result = analyze(((i, None, v) for i, v in enumerate(q.tolist())), False)
            tracks[side, role].append((f"关节 {j}", *result))
    return lines + [""] + summarize(tracks, False)


def report(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError("找不到文件，请拖入文件而非文件夹")
    kind = path.suffix.lower()
    if kind not in (".vmd", ".npz"):
        raise ValueError("仅支持 VMD 或 FlowHMR 的 motion.npz")
    if path.stat().st_size > MAX_FILE:
        raise ValueError("输入超过 256 MiB，请使用较短片段")
    lines = inspect_vmd(path) if kind == ".vmd" else inspect_npz(path)
    return "\n".join(
        [
            "FlowHMR 手脚轨道检查",
            "输入文件　" + path.name,
            "本报告只看局部关键帧。轨道近似恒定，身体、父骨、约束或 IK 仍可能带动这个部位。",
            "偏转和位移均为相对首个有效键的最大值。变化阈值为 0.1° 或 0.001 VMD 单位。",
            "疑似跳变按连续帧旋转超过 45° 或位移超过 1.25 VMD 单位提示，稀疏指骨另见补充检查。",
            "帧号沿用文件本身。导入 Blender 后请加上实际导入偏移。",
            "",
        ]
        + lines
        + [""]
    )


def save(path, content):
    for i in range(10000):
        suffix = "" if not i else "_" + str(i + 1)
        out = path.with_name(path.name + "_手脚检查" + suffix + ".txt")
        try:
            with out.open("x", encoding="utf-8-sig") as stream:
                stream.write(content)
            return out
        except FileExistsError:
            continue
    raise OSError("报告文件重名过多")


def main(args):
    if not args:
        print(
            "用法　将一个或多个 .vmd 或 motion.npz 文件拖到检查脚本。\n"
            "也可运行 python check_motion.py 文件1.vmd 文件2.npz"
        )
        return 2
    failed = 0
    for arg in args:
        path = Path(arg)
        try:
            content = report(path)
        except Exception as exc:
            print(f"检查失败 [{path}] {type(exc).__name__}　{exc}")
            failed += 1
            continue
        try:
            target = save(path, content)
        except OSError as exc:
            print(f"报告保存失败 [{path}] {exc}\n{content}")
            failed += 1
            continue
        print(f"已生成　{target}")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
