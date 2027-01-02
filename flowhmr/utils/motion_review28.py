"""Offline motion review. Keep the source pass separate from every manual edit."""

import hashlib, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from flowhmr.multishot import shot_map28
from flowhmr.multishot.motion_condition import observed_motion_frames
from . import motion_detail28 as detail, finger_fit28 as fit, style_input28 as style
from .pose_math28 import mat, angle, turn, unit


def compare_stream(root, stream, meta):
    """Substitute the pre-pass FK in the existing viewer-only character packet."""
    root = Path(root)
    n = meta["frames"]
    data = np.frombuffer(stream, "<f4").copy()
    rest = data[:156].reshape(52, 3)
    positions = data[156 : 156 * (n + 1)].reshape(n, 52, 3)
    quats = data[156 * (n + 1) : 156 + 364 * n].reshape(n, 52, 4)
    with (
        np.load(root / "motion_review/before.npz", allow_pickle=False) as src,
        np.load(root / "motion.npz", allow_pickle=False) as dst,
    ):
        previous = src["poses"].reshape(n, 52, 3)
        positions[:, 0] += src["trans"].reshape(n, 3) - dst["trans"].reshape(n, 3)
        if "foot_contacts" in src and src["foot_contacts"].shape == (n, 4):
            data[156 + 364 * n : 156 + 368 * n] = np.clip(src["foot_contacts"], 0, 1).ravel()
    for a in range(0, n, 2048):
        b = min(n, a + 2048)
        rg = mat(previous[a:b])
        for j, parent in enumerate(meta["parents"][1:], 1):
            positions[a:b, j] = positions[a:b, parent] + rg[:, parent] @ (rest[j] - rest[parent])
            rg[:, j] = rg[:, parent] @ rg[:, j]
        quats[a:b] = Rotation.from_matrix(rg.reshape(-1, 3, 3)).as_quat().reshape(b - a, 52, 4)
    if not np.isfinite(data).all():
        raise ValueError("无有效对照动作")
    return data.tobytes()


def _events(r, ranges, threshold, limit):
    """Rapid local return relative to the flanking trajectory, or a huge rotation step."""
    n = len(r)
    score = np.zeros(n)
    for a, b in ranges:
        if b - a < 2:
            continue
        step = angle(r[a + 1 : b], r[a : b - 1]).reshape(b - a - 1, -1).max(1)
        score[a + 1 : b] = np.where(step >= limit, step, 0)
        for d in (2, 3):
            if b - a <= d:
                continue
            left, right = r[a : b - d], r[a + d : b]
            peak = np.minimum.reduce(
                [angle(r[a + i : b - d + i], turn(left, right, i / d)) for i in range(1, d)]
            )
            take = (peak > threshold) & (angle(left, right) < np.minimum(23.0, peak * 0.5))
            err = np.where(take, peak, 0.0).reshape(b - a - d, -1).max(1)
            score[a + 1 : b - d + 1] = np.maximum(score[a + 1 : b - d + 1], err)
    return score


def hold_transition(motion, blank, usable, options):
    """Do not play guessed fingers in a short black/white edit. Never look ahead."""
    joints = []
    if options.get("gesture_guard", True):
        joints.extend(range(22, 52))
    if options.get("wrist_balance", True):
        joints.extend((13, 14, 16, 17, 18, 19, 20, 21))
    if options.get("head_balance", True):
        joints.extend((12, 15))
    if not joints or not np.any(blank):
        return motion
    angles = motion["poses"].copy()
    for a, b in shot_map28.intervals(blank):
        if not a or b - a > 9 or not usable[a - 1 : b].all():
            continue
        angles[a:b, joints] = angles[a - 1, joints]
    return {**motion, "poses": angles}


def _strain(r, rest, k):
    ids, _, _, _, palm, _ = fit.anatomy(rest, k)
    bends = []
    for j in ids[:4]:
        a = fit._basis(rest[j + 1] - rest[j], palm)
        b = fit._basis(rest[j + 2] - rest[j + 1], palm)
        p = a.T @ r[:, j + 1] @ b
        d = b.T @ r[:, j + 2] @ b
        bend = lambda x: np.degrees(np.arctan2(x[:, 1, 0], x[:, 0, 0]))
        lat = lambda x: np.abs(np.degrees(np.arcsin(x[:, 2, 0].clip(-1.0, 1.0))))
        bends.extend(
            [
                lat(p) / 3,
                lat(d) / 3,
                (bend(d) - 0.91 * bend(p)) / 32.0,
                (0.42 * bend(p) - bend(d)) / 24.0,
                -bend(p) / 8.0,
                -bend(d) / 7.0,
            ]
        )
    return np.maximum.reduce(bends)


def summarize(before, after, rest, log, ranges, held=None, info=None):
    raw, fixed = [mat(p["poses"].reshape(-1, 52, 3)) for p in (before, after)]
    n = len(raw)
    markers = []
    blocked = log["blocked"]
    delta = angle(raw, fixed)

    def add(kind, side, label, score, threshold=1.0, segments=None):
        for a, b in segments if segments is not None else ranges:
            values = np.asarray(score[a:b], float)
            for i, j in shot_map28.intervals(values >= threshold):
                peak = i + int(np.argmax(values[i:j]))
                markers.append(
                    dict(
                        start=i + a,
                        end=j - 1 + a,
                        frame=peak + a,
                        kind=kind,
                        side=side,
                        label=label,
                        score=round(float(values[peak]), 2),
                    )
                )

    add("yellow", "全身", "缺少画面或连续观测", blocked, segments=[(0, n)])
    if info is not None:
        add("blue", "转场", "沿用前一帧姿势", info["blank"] & (delta.max(1) > 0.1), segments=[(0, n)])
    add("yellow", "双手", "手框重叠", log["overlap"])
    add("blue", "双手", "纠正左右手框", log["swap"])
    stats = []
    for k, hand in enumerate(["左手", "右手"]):
        w = 20 + k
        f = slice(22 + 15 * k, 37 + 15 * k)
        side = "左腕" if not k else "右腕"
        old = _events(raw[:, f], ranges, 15.0, 65.0)
        new = _events(fixed[:, f], ranges, 15.0, 65.0)
        arm = lambda r: r[:, 18 + k] @ r[:, w]
        wrist = lambda r: _events(arm(r), ranges, 24.0, 60.0)
        add("red", hand, "手指突跳风险", np.maximum(old, new))
        add("red", side, "手腕突转风险", np.maximum(wrist(raw), wrist(fixed)))
        add("yellow", hand, "遮挡或手部证据不足", log["weak"][:, k])
        add("blue", hand, "短遮挡补帧", log["bridge"][:, k])
        add("blue", hand, "指节调整", delta[:, f].max(1), 7.0)
        add("blue", side, "腕部与前臂调整", delta[:, w], 13.0)
        add("blue", hand, "对齐画面手臂", delta[:, [16 + k, 18 + k]].max(1), 18.0)
        cross = []
        palm = []
        strain = []
        for r in (raw, fixed):
            try:
                a, b = fit.collisions(r, rest, k)
                strain.append(_strain(r, rest, k))
            except ValueError:
                break
            cross.append(a)
            palm.append(b)
        if len(cross) == 2:
            add("orange", hand, "相邻手指重叠风险", np.maximum(*cross).max(1), 0.023)
            add("orange", hand, "指尖穿掌风险", np.maximum(*palm).max(1), 0.01)
            add("orange", hand, "指节弯曲异常风险", np.maximum(*strain))
        stats.append(
            dict(
                side=hand,
                bursts=[int((i > 0).sum()) for i in (old, new)],
                overlap=[int((i[~blocked] > 0.023).sum()) for i in cross],
                palm=[int((i[~blocked] > 0.01).sum()) for i in palm],
                bridge_frames=int(log["bridge"][:, k].sum()),
            )
        )

    def head(r):
        return r[:, 0] @ r[:, 3] @ r[:, 6] @ r[:, 9] @ r[:, 12] @ r[:, 15]

    head_errors = [_events(head(r), ranges, 18.0, 52.0) for r in (raw, fixed)]
    add("red", "头部", "头部突转风险", np.maximum(*head_errors))
    add("blue", "头颈", "头颈转动分配", delta[:, [12, 15]].max(1), 5.5)
    markers.sort(key=lambda item: (item["frame"], item["kind"], item["side"]))
    return dict(
        version="2.8",
        frames=n,
        markers=markers,
        counts={k: sum(m["kind"] == k for m in markers) for k in ("red", "orange", "yellow", "blue")},
        hands=stats,
        cuts=info["cuts"][1:-1].tolist() if info is not None else [],
        gaps=shot_map28.intervals(blocked),
        held=int(np.sum(held)) if held is not None else 0,
        changed_frames=int((delta.max(1) > 0.1).sum()),
        comparison="before_motion_detail28",
    )


def rest_pose(model_path, motion):
    from flowhmr.core.bodymodels.smplh_data import load_smplh_data

    model = load_smplh_data(model_path)
    shape = np.asarray(model["shapedirs"], dtype="f")
    betas = np.asarray(motion["betas"], dtype="f").reshape(-1)[: shape.shape[2]]
    vertices = np.asarray(model["v_template"], dtype="f") + shape[:, :, : len(betas)] @ betas
    return np.asarray(np.asarray(model["J_regressor"], dtype="f") @ vertices, float)[:52]


def evidence(root, n, params):
    f = root / "input"
    ev = {"visible": np.ones(n, bool), "guide": {}}
    usable = np.ones(n, bool)
    cuts = []
    first = 0
    body = None
    with np.load(f / "input_bbox.npz", allow_pickle=False) as d:
        first, end = map(int, d["start_end"])
        if end - first + 1 != n:
            raise ValueError("动作长度与原始帧不一致")
        if "observed_frames" in d:
            ev["visible"], usable = observed_motion_frames(d["observed_frames"], first, n)
        if "shot_ranges" in d:
            cuts = [int(c) - first for c in d["shot_ranges"][:, 0]]
        if d["bbox"].shape == (n, 4):
            body = d["bbox"]
    stem = "input_sam3d_feat" + ("_static" if params.get("static_camera") else "") + ".pt"
    p = f / (stem + ".observations.npz")
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            if (
                np.array_equal(z.get("source_frames"), np.arange(first, first + n))
                and np.shape(z.get("points")) == (n, 70, 3)
                and np.shape(z.get("K")) == (n, 3, 3)
            ):
                ev.update(points=z["points"], K=z["K"])
    p = f / "input_seed_motion28_context.npz"
    if p.exists() and params.get("hamer"):
        with np.load(p, allow_pickle=False) as z:
            if int(z["first"]) == first and z["valid"].shape == (n, 2):
                ev.update({k: z[k] for k in ["reliability", "valid", "measured", "boxes", "swap"]})
                ev["guide"] = {k: z[k] for k in ("confidence", "distal_confidence") if k in z}
    p = f / (stem + ".hands.npy")
    if p.is_file() and "boxes" not in ev:
        boxes = np.load(p, allow_pickle=False)
        if boxes.shape == (n, 2, 4):
            ev["boxes"] = boxes
    p = f / "input_seed_hand_preview.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            if np.shape(z.get("xy")) == (n, 2, 21, 2):
                ev["aux"] = z["xy"]
    return ev, body, first, cuts, usable


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _publish(pairs, stage):
    backups = []
    new = []
    try:
        for i, (src, dst) in enumerate(pairs):
            if dst.exists():
                backup = stage / ("previous_" + str(i) + dst.suffix)
                os.replace(dst, backup)
                backups.append((backup, dst))
            os.replace(src, dst)
            new.append(dst)
    except Exception:
        for dst in reversed(new):
            if dst.exists():
                dst.unlink()
        for backup, dst in reversed(backups):
            os.replace(backup, dst)
        raise


def finish(directory, result, smpl_model_path, params, check=lambda: None, *, arm28=None):
    from flowhmr.multishot.timeline import validity
    from .runtime_torso_optimization import save_composed_motion

    root = Path(directory)
    review = root / "motion_review"
    review.mkdir(exist_ok=True)
    filename = Path(result + ".npz")
    with np.load(filename, allow_pickle=False) as z:
        before = dict(z)
    n = len(before["poses"])
    rest = rest_pose(smpl_model_path, before)
    ev, body, first, cuts, usable = evidence(root, n, params)
    usable &= validity(before.get("valid_frames"), n)
    info = shot_map28.cached(root, first, n, check)
    blocks = shot_map28.ranges(info, usable, cuts)
    options = dict(params)
    if options.get("hand_smooth_preset") == "off" or not options.get("hand_smooth_strength", 10.0):
        options["gesture_guard"] = False
    check()
    base = before
    use_arms = bool(arm28 and options.get("wrist_balance", True) and arm28.get("mask") is not None)
    if use_arms:
        allow = np.zeros(n, bool)
        for a, b in blocks:
            allow[a:b] = True
        angles = before["poses"].copy()
        angles[allow, 16:20] = arm28["corrected"][allow, 16:20]
        base = {**before, "poses": angles}
    after, log = detail.refine(base, rest, ev, blocks, options, check)
    held = None
    if params.get("capture_style") == "anime" and body is not None:
        held = style.hold_mask(root / "input/input_30fps.mp4", first, body, check)
        after = style.freeze(after, held, blocks)
    if info is not None:
        after = hold_transition(after, info["blank"], usable, options)
    # Only the measured arm directions change. Keep the inspector's baseline,
    # optional linked-arm proposal, duplicate cels and original lens proof.
    from .arm_anchor31 import finish31

    after, fit31, reference31 = finish31(
        root, filename, after, smpl_model_path, options, check, ev, first, body, blocks, held
    )
    from .contact32 import finish32

    after, contact32, reference32 = finish32(
        root, filename, after, smpl_model_path, options, check, ev, first, body, blocks, held
    )
    if reference31 is None:
        reference31 = reference32
    if reference31 is not None and info is not None:
        after = hold_transition(after, info["blank"], usable, options)
    report = summarize(before, after, rest, log, blocks, held, info)
    report.update(
        first_frame=first,
        style=options.get("capture_style", "live"),
        flags={k: bool(options.get(k, True)) for k in detail.SWITCHES},
    )
    report["flags"]["image_fit31"] = bool(options.get("image_fit31", True))
    report["image_fit31"] = fit31
    report["flags"]["contact32"] = bool(options.get("contact32", True))
    report["contact32"] = contact32
    changed = any(not np.array_equal(before[k], after[k]) for k in ("poses", "trans"))
    check()
    with tempfile.TemporaryDirectory(dir=review, prefix="build-") as tmp:
        stage = Path(tmp)
        dest = stage / "motion"
        pairs = []
        if changed:
            has = save_composed_motion(after, str(dest), smpl_model_path)
            pairs.append((dest.with_suffix(".npz"), filename))
            prior = filename.with_suffix(".fbx")
            if has and dest.with_suffix(".fbx").is_file():
                pairs.append((dest.with_suffix(".fbx"), prior))
            elif prior.exists():
                raise ValueError("FBX 未同步，保持原始动作")
            oldhash = _sha(filename)
            newhash = _sha(dest.with_suffix(".npz"))
            ref = root / "input/camera_arm_reference.npz"
            if use_arms or reference31 is not None:
                original_arms = arm28["reference"] if use_arms else reference31
                np.savez(
                    stage / ref.name, joints=original_arms, motion_sha256=newhash, framed_before_wrists=True
                )
                pairs.append((stage / ref.name, ref))
            elif ref.is_file():
                with np.load(ref, allow_pickle=False) as z:
                    arms = dict(z)
                if str(arms.get("motion_sha256")) == oldhash and np.shape(arms.get("joints")) == (n, 4, 3):
                    arms["motion_sha256"] = newhash
                    np.savez(stage / ref.name, **arms)
                    pairs.append((stage / ref.name, ref))
            link = root / "input/linked/camera_inputs.json"
            if link.is_file():
                proof = json.loads(link.read_text(encoding="utf8"))
                if proof.get("motion_sha256") == oldhash and proof.get("sha256") == _sha(
                    link.with_suffix(".npz")
                ):
                    proof["motion_sha256"] = newhash
                    (stage / link.name).write_text(json.dumps(proof, ensure_ascii=False), encoding="utf8")
                    pairs.append((stage / link.name, link))
        np.savez_compressed(stage / "before.npz", **before)
        (stage / "review.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        pairs.extend((stage / x, review / x) for x in ("before.npz", "review.json"))
        check()
        _publish(pairs, stage)
    return dict(
        status="applied" if changed else "checked", **{k: v for k, v in report.items() if k != "markers"}
    )
