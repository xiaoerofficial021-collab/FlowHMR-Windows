"""Independent camera tracks and switching metadata for 30 fps FlowHMR exports."""

from dataclasses import replace
import csv, json, shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .shot_map28 import intervals


def letter(i):
    name = ""
    while i >= 0:
        name = chr(65 + i % 26) + name
        i = i // 26 - 1
    return name


def prepare(camera, info, source_start, *, reference=None, source31=None):
    """Retain all measured keys. Only group recurrent views corroborated by geometry."""
    n = len(camera.RT)
    valid = camera.camera_valid.copy()
    cuts = {0, n}
    native = camera.shot_ids
    seen = np.flatnonzero(native >= 0)
    if len(seen) > 1:
        cuts.update(seen[1:][np.diff(native[seen]) != 0].tolist())
    pairs = {}
    if info is not None and len(info["blank"]) == n:
        valid &= ~info["blank"]
        cuts.update(info["cuts"].tolist())
        pairs = {(int(a), int(b)): float(s) for a, b, s in info["pairs"]}
    cuts = sorted(cuts)
    groups = {}
    shots = []
    codes = []
    ids = np.zeros(n, np.int32)
    # Group in the source solution, before character scale and animated pelvis
    # corrections. Names and switch times must agree in FBX, NPZ and PMX VMD.
    geo = reference if reference is not None else camera
    adjacent = {}
    if source31 is not None:
        from .view_recurrence31 import adjacent as find_repeats

        adjacent = find_repeats(source31, geo, cuts, valid)
    centers = geo.centers
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        ids[a:b] = i
        keys = np.flatnonzero(valid[a:b]) + a
        at = keys[len(keys) // 2] if len(keys) else a
        center = np.median(centers[keys], axis=0) if len(keys) else None
        lens = float(geo.K[at, 1, 1])
        axis = geo.RT[at, :3, :3]
        best = 0.0
        view = None
        if len(keys) >= 4:
            for ref in range(i - 1, max(-1, i - 81), -1):
                prev = shots[ref]
                repeated = adjacent.get((prev["start"], a))
                if repeated is not None:
                    best = repeated
                    view = prev["view"]
                    break
                score = pairs.get((prev["start"], a), 0)
                if score < 0.71 or score <= best or prev["valid_frames"] < 4:
                    continue
                c, v, f = codes[ref]
                deg = np.degrees(np.arccos(np.clip(((axis * v).sum() - 1.0) * 0.5, -1.0, 1.0)))
                # Lens estimation can change after a cut, including optical zoom.
                # Strongly corroborated recurrent backgrounds tolerate a modest zoom.
                lens_limit = (
                    0.28 if score > 0.94 and deg < 10.0 and np.linalg.norm(center - c) < 0.42 else 0.18
                )
                if (
                    deg <= 13.0
                    and abs(np.log(lens / f)) <= lens_limit
                    and np.linalg.norm(center - c) <= 0.68
                    and (score >= 0.84 or (deg <= 7.0 and np.linalg.norm(center - c) <= 0.4))
                ):
                    best = score
                    view = prev["view"]
        if view is None:
            view = letter(len(groups))
        groups.setdefault(view, []).append(i + 1)
        codes.append((center, axis, lens))
        shots.append(
            dict(
                shot=i + 1,
                view=view,
                start=a,
                end=b,
                export_start=int(camera.track_start + a),
                export_end=int(camera.track_start + b),
                source_start=int(source_start + a),
                source_end=int(source_start + b),
                valid_frames=int(len(keys)),
                match_score=round(best, 3) if best else None,
                file=f"shot_{i + 1:03d}_{view}",
            )
        )
        if adjacent:
            shots[-1]["match_method"] = (
                "repeated_masked_background_31"
                if i and (cuts[i - 1], a) in adjacent
                else "recurring_view"
                if best
                else None
            )
    plan = dict(
        version=1,
        fps=int(camera.fps),
        num_frames=n,
        source_track_start=int(source_start),
        export_track_start=int(camera.track_start),
        frame_convention="zero_based_half_open",
        world="paired_motion_y_up_metres",
        orientation="opencv_camera_to_world_quaternion_xyzw",
        physical_camera_id_known=False,
        physical_calibration_guaranteed=False,
        method="native_shots_plus_image_cuts, conservative_background_and_pose_recurrence",
        gaps=[list(ab) for ab in intervals(~valid)],
        shots=shots,
        views=[dict(view=k, shots=v, file="camera_" + k) for k, v in groups.items()],
    )
    return replace(camera, camera_valid=valid, shot_ids=ids), plan


def write_tables(folder, cam, plan):
    folder = Path(folder)
    with (folder / "camera_switches.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(plan["shots"][0]))
        out.writeheader()
        out.writerows(plan["shots"])
    centers = cam.centers
    valid = cam.camera_valid
    q = np.zeros((len(valid), 4))
    if valid.any():
        q[valid] = Rotation.from_matrix(cam.RT[valid, :3, :3].transpose(0, 2, 1)).as_quat()
    for shot in plan["shots"]:
        a, b = shot["start"], shot["end"]
        for i, j in intervals(valid[a:b]):
            v = q[a + i : a + j]
            v[1:] *= np.cumprod(np.where((v[:-1] * v[1:]).sum(1) < 0, -1.0, 1.0))[:, None]
    with (folder / "camera_path.csv").open("w", encoding="utf-8-sig", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(
            [
                "export_frame",
                "source_frame",
                "seconds",
                "shot",
                "view",
                "valid",
                "x_m",
                "y_m",
                "z_m",
                "qx",
                "qy",
                "qz",
                "qw",
                "fx_px",
                "fy_px",
                "cx_px",
                "cy_px",
                "vfov_deg",
            ]
        )
        for t in range(len(valid)):
            s = plan["shots"][cam.shot_ids[t]]
            i = t + int(cam.track_start)
            key = [
                i,
                t + plan["source_track_start"],
                round(i / cam.fps, 7),
                s["shot"],
                s["view"],
                int(valid[t]),
            ]
            if valid[t]:
                K = cam.K[t]
                fov = np.degrees(2 * np.arctan(cam.image_size_hw[0] / (2 * K[1, 1])))
                row = (*centers[t], *q[t], K[0, 0], K[1, 1], K[0, 2], K[1, 2], fov)
                rows.writerow(key + [format(float(x), ".10g") for x in row])
            else:
                rows.writerow(key + [""] * 12)


def _slice(cam, start, end, active):
    keep = cam.camera_valid[start:end] & active
    return replace(
        cam,
        track_start=int(cam.track_start + start),
        RT=cam.RT[start:end],
        K=cam.K[start:end],
        camera_valid=keep,
        shot_ids=cam.shot_ids[start:end],
    )


def write_shot_files(folder, cam, plan, fmt, joints, visible):
    """All shots keep source timing. Missing frames never acquire transform keys."""
    folder = Path(folder)
    write_tables(folder, cam, plan)

    def save(stem, a, b, active):
        part = _slice(cam, a, b, active)
        part.save(folder / (stem + ".npz"))
        if not part.camera_valid.any():
            return
        if fmt == "fbx":
            from .camera_fbx import export_camera_fbx

            export_camera_fbx(part, folder / (stem + ".fbx"))
        if fmt == "vmd":
            from .camera_vmd import export_camera_vmd

            body = None if visible is None else np.asarray(visible, bool)[a:b]
            export_camera_vmd(
                part, np.asarray(joints)[a:b], folder / (stem + ".vmd"), source_body_visible=body
            )

    shots = plan["shots"]
    if len(shots) > 1:
        for s in shots:
            save(s["file"], s["start"], s["end"], True)
        for v in plan["views"]:
            which = v["shots"]
            first = shots[which[0] - 1]
            if len(which) == 1:
                for ext in {".npz", "." + fmt}:
                    src = folder / (first["file"] + ext)
                    if src.is_file():
                        shutil.copyfile(src, folder / (v["file"] + ext))
            else:
                a = first["start"]
                b = shots[which[-1] - 1]["end"]
                save(v["file"], a, b, np.isin(cam.shot_ids[a:b] + 1, which))
    else:
        shots[0]["file"] = plan["views"][0]["file"] = "camera"
        write_tables(folder, cam, plan)
    (folder / "camera_plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def frame_role(cam, joints, points, intrinsics, spec, visible):
    """A fixed, camera-local adjustment per shot for a single PMX. Never alter the paired camera."""
    from scipy.optimize import least_squares
    from .camera import project
    from .camera_vmd import approximate
    from .fixed_camera_refinement import SM, body_evidence

    n = len(cam.RT)
    step = spec.get("step") if isinstance(spec, dict) else None
    if type(step) is not int or step < 1 or step > n or (n + step - 1) // step > 2000:
        raise ValueError("角色构图采样范围无效")
    frames = np.arange(0, n, step, dtype=int)
    data = np.asarray(spec.get("data"), dtype=float)
    if (
        data.shape != (len(frames), 63, 3)
        or not np.isfinite(data).all()
        or np.max(np.abs(data)) > 1.0e5
        or points.ndim != 3
        or len(points) != n
        or points.shape[-1] != 3
        or points.shape[1] < 63
        or intrinsics.shape != (n, 3, 3)
        or np.shape(visible) != (n,)
    ):
        raise ValueError("构图需要完整的角色位置和原片观测")
    valid = cam.camera_valid & np.asarray(visible, bool)
    wanted, observed, _ = body_evidence(points, intrinsics, valid, cam.image_size_hw)
    head, depth = project(np.broadcast_to(np.eye(4), (n, 4, 4)), intrinsics, points[:, 1:3])
    center = head.mean(1)
    ok = (depth > 0.05).all(1) & (center > 0).all(1) & (center < cam.image_size_hw[::-1]).all(1) & valid
    targets = np.concatenate([center[:, None], wanted], 1)[frames]
    use = np.concatenate([ok[:, None], observed], 1)[frames] & np.isfinite(targets).all(2)
    source = np.r_[52, SM]
    probe = data[:, source]
    # Convert once to the VMD player's centred, integer, vertical FOV. All further
    # adjustments use the same projection as the actual exported file.
    rt, k, *_ = approximate(cam, joints, source_body_visible=np.asarray(visible, bool))
    work = rt.astype(np.float64, copy=True)

    def optical(obj):
        return np.einsum("tij,tkj->tki", rt[frames, :3, :3], obj) + rt[frames, None, :3, 3]

    body = optical(probe)
    hands = optical(np.concatenate([data[:, 20:52], data[:, 53:]], axis=1))
    size = max(0.3, min(cam.image_size_hw) / 576.0)
    limits = np.array([0.28, 0.30, 0.38, np.deg2rad(14.5)])
    weight = np.sqrt(
        np.array(
            [
                4.0
                if p == 52
                else 1.7
                if p in (20, 21)
                else 1.2
                if p in (16, 17)
                else 1.0
                if p in (18, 19)
                else 0.65
                for p in source
            ]
        )
    )
    old = []
    new = []
    shots = []
    for sid in np.unique(cam.shot_ids[cam.camera_valid]):
        mask = cam.camera_valid & (cam.shot_ids == sid)
        ix = np.flatnonzero(mask[frames] & (use.sum(1) >= 4))
        row = dict(shot=int(sid) + 1, applied=False, samples=len(ix))
        shots.append(row)
        if len(ix) < 9:
            continue
        observed_xyz = body[ix]
        gr = hands[ix]
        if min(observed_xyz[:, :, 2].min(), gr[:, :, 2].min()) < 0.1:
            continue
        fx = k[frames[ix]]
        selection = use[ix]
        train = np.arange(len(ix)) % 3 != 1
        hold = ~train
        train_mask = selection & train[:, None]
        held_mask = selection & hold[:, None]

        def turn(x):
            return Rotation.from_euler("z", x[3]).as_matrix()

        def residual(x):
            pos = observed_xyz @ turn(x).T + x[:3]
            q = np.einsum("tij,tkj->tki", fx, pos)
            return q[:, :, :2] / np.maximum(0.08, q[:, :, 2:]) - targets[ix]

        def objective(x):
            core = residual(x) * weight[None, :, None]
            h = gr[train] @ turn(x).T + x[:3]
            px = fx[train, 0, 2, None] + fx[train, 0, 0, None] * h[:, :, 0] / np.maximum(0.08, h[:, :, 2])
            edge = px - np.clip(px, 12.0 * size, cam.image_size_hw[1] - 12.0 * size)
            return np.r_[
                core[train_mask].ravel() / size,
                x[:3] * 1000.0,
                np.full(train.sum(), x[3] * 155.0),
                edge.ravel() * 3.5 / size,
            ]

        x = least_squares(
            objective, np.zeros(4), loss="soft_l1", f_scale=32.0, bounds=(-limits, limits), max_nfev=45
        ).x
        # One safe-area correction for the shot, never per-frame tracking of a moving wrist.
        xyz = gr @ turn(x).T + x[:3]
        if min(xyz[:, :, 2].min(), observed_xyz[:, :, 2].min() + x[2]) < 0.06:
            continue
        focal = fx[:, 0, 0, None]
        cx = fx[:, 0, 2, None]
        xmin = np.max((9 * size - cx) / focal * xyz[:, :, 2] - xyz[:, :, 0])
        xmax = np.min((cam.image_size_hw[1] - 9 * size - cx) / focal * xyz[:, :, 2] - xyz[:, :, 0])
        if xmin < xmax:
            x[0] += np.clip(np.clip(0.0, xmin, xmax), -0.04, 0.04)
            x[0] = np.clip(x[0], -limits[0], limits[0])
        before, after = (np.linalg.norm(residual(y), axis=2) for y in (np.zeros(4), x))
        med, p95 = np.percentile(before[held_mask], [50, 95])
        now, peak = np.percentile(after[held_mask], [50, 95])
        row.update(test_before_px=round(float(med), 2), test_candidate_px=round(float(now), 2))
        old.extend(before[selection])
        # Reject degenerate fits, marginal gains or changes that spoil a small set of frames.
        if (
            not np.isfinite(after[selection]).all()
            or now > med - max(1.2 * size, 0.03 * med)
            or peak > p95 * 1.10 + 4.0 * size
            or np.median(after[selection]) >= np.median(before[selection])
        ):
            new.extend(before[selection])
            continue
        trial = turn(x) @ rt[mask, :3, :]
        trial[:, :3, 3] += x[:3]
        z = np.einsum("ti,tki->tk", trial[:, 2, :3], joints[mask]) + trial[:, None, 2, 3]
        if np.min(z) < 0.05:
            new.extend(before[selection])
            continue
        work[mask, :3, :] = trial
        new.extend(after[selection])
        row.update(applied=True, roll_deg=float(np.rad2deg(x[3])), translation_m=x[:3].tolist())
    if not any(s["applied"] for s in shots):
        raise ValueError("原片有效观测不足或未能改善构图。请用常规 VMD 导出。")
    work[~cam.camera_valid] = cam.RT[~cam.camera_valid]
    k[~cam.camera_valid] = cam.K[~cam.camera_valid]
    return replace(cam, RT=work, K=k), dict(
        method="pmx_per_shot_fixed_roll_and_translation",
        samples=len(frames),
        median_before_px=float(np.median(old)),
        median_after_px=float(np.median(new)),
        shots=shots,
        measured_physical_camera=False,
    )


def write_short_hold(folder, plan):
    """Only fill short, bounded VMD gaps in an explicitly labelled extra track."""
    import struct
    from .camera_vmd import KEY

    folder = Path(folder)
    keys = (folder / "camera.vmd").read_bytes()
    n = struct.unpack_from("<I", keys, 58)[0]
    bank = {}
    for i in range(n):
        k = keys[62 + KEY.size * i : 62 + KEY.size * (i + 1)]
        bank[struct.unpack_from("<I", k)[0]] = k
    offset = plan["export_track_start"]
    for a, b in plan["gaps"]:
        if b - a > 9 or a + offset - 1 not in bank or b + offset not in bank:
            continue
        for i in range(a + offset, b + offset):
            bank[i] = struct.pack("<I", i) + bank[a + offset - 1][4:]
    if len(bank) > n:
        body = b"".join(bank[f] for f in sorted(bank))
        held = keys[:58] + struct.pack("<I", len(bank)) + body + keys[-12:]
        (folder / "camera_短空档保持.vmd").write_bytes(held)
    return len(bank) - n


def write_fit_note(folder, plan):
    folder = Path(folder)
    report = plan["character_framing"]
    added = write_short_hold(folder, plan)
    data = (folder / "READ_ME.txt").read_text("utf8")
    info = (
        "当前 PMX 角色的构图适配版\n"
        "这份相机按角色身高、头部和手的位置调整了构图。原始相机仍在任务中。请与同一 PMX 的动作配套使用。\n"
        "每个通过复核的镜头只采用一组固定的机位和倾角调整。未通过的镜头沿用普通 VMD 相机。\n"
        "本包的 NPZ 和 JSON 记录适配后的 VMD 视场角和机位。估计的完整原片内参请在普通相机导出中查看。\n"
        f"采样姿态对识别点的中位偏差从 {report['median_before_px']:.1f} 降至 {report['median_after_px']:.1f} 像素。"
        "这是模型估计间的比较，不能代表真实相机测量精度。\n"
    )
    if added:
        info += f"如播放器出现转场滑动，可改用后缀「短空档保持」的独立总轨，其中 {added} 帧沿用前一可见帧。\n"
    (folder / "READ_ME.txt").write_text(
        info
        + "\n"
        + data.replace(
            "camera.npz and camera.json retain full intrinsics and independent camera validity.",
            "camera.npz and camera.json contain the framing-adjusted camera.",
        ),
        encoding="utf8",
    )
