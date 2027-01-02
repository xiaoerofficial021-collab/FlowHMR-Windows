"""Named, standalone camera bundles. No actor motion payload or user-supplied path."""

import csv, hashlib, io, json, os, re, shutil, tempfile, threading, unicodedata, uuid, traceback
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from .shot_map28 import cached
from .camera_tracks28 import prepare

LOCK = threading.RLock()


def stem(text):
    if not isinstance(text, str):
        raise ValueError("请填写摄像机名称")
    text = unicodedata.normalize("NFC", text)
    if (
        not text
        or len(text.encode("utf-16-le")) > 88
        or text != text.strip()
        or text[-1] == "."
        or re.search(r'[\\/:*?"<>|\x00-\x1f\u202a-\u202e\u2066-\u2069]', text)
        or text[0] in ".=+-@"
        or re.match(
            r"(?i)^(?:CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]|CONIN\$|CONOUT\$|motion)\s*(?:\.|$)", text
        )
        or re.search(r"(?i)\.(zip|npz|csv|json|vmd|fbx|exe|lnk)$", text)
    ):
        raise ValueError("请使用 1–44 个合法文件名字符，去掉路径、扩展名和保留名称")
    return text


def names(value, plan):
    if value is None:
        value = {}
    if not isinstance(value, dict) or set(value) - {"name", "views"}:
        raise ValueError("摄像机文件名设置无效")
    prefix = stem(value.get("name") or "camera")
    labels = value.get("views") or {}
    if not isinstance(labels, dict):
        raise ValueError("分机位名称无效")
    ids = {v["view"] for v in plan["views"]}
    if set(labels) - ids:
        raise ValueError("机位已更新，请重新打开摄像机面板")
    multi = len(plan["shots"]) > 1
    mapping = {
        k: stem(labels[k]) if labels.get(k) else (prefix + "_" + k if multi else prefix) for k in sorted(ids)
    }
    expected = list(mapping.values()) + ([prefix] if multi else [])
    if len(set(s.casefold() for s in expected)) != len(expected):
        raise ValueError("请给总轨和每个机位使用不同的名称")
    return prefix, mapping


def rename_bundle(stream, options, previous="camera"):
    """Remap only server-generated camera items. Preserve all frame indices and binary bytes."""
    with ZipFile(stream, "r") as z:
        plan = json.loads(z.read(previous + "_plan.json"))
        prefix, labels = names(options, plan)
        rename = {previous + k: prefix + k for k in ("", "_switches", "_path", "_plan")}
        if previous + "_短空档保持.vmd" in z.namelist():
            rename[previous + "_短空档保持"] = prefix + "_短空档保持"
        for view in plan["views"]:
            label = labels[view["view"]]
            if view["file"] != previous:
                rename[view["file"]] = label
            view["name"] = label
            view["file"] = rename[view["file"]]
        for shot in plan["shots"]:
            label = labels[shot["view"]]
            if shot["file"] != previous:
                rename[shot["file"]] = f"shot_{shot['shot']:03d}_" + (
                    label if label != prefix + "_" + shot["view"] else shot["view"]
                )
            shot["file"] = rename[shot["file"]]
            shot["view_name"] = label
        if len(set(k.casefold() for k in rename.values())) < len(rename):
            raise ValueError("文件名与分镜或切换表重复")
        plan["name"] = prefix
        buf = io.BytesIO()
        used = set()
        with ZipFile(buf, "w", ZIP_DEFLATED, compresslevel=2) as out:
            for old in z.namelist():
                leaf = Path(old)
                new = rename.get(leaf.stem, leaf.stem) + leaf.suffix
                if leaf.name != old or Path(new).name != new or new.casefold() in used:
                    raise ValueError("重复或无效的摄像机文件名")
                used.add(new.casefold())
                data = z.read(old)
                if old == previous + "_plan.json":
                    data = json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
                if old == previous + "_path.csv":
                    r = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
                    s = io.StringIO(newline="")
                    columns = list(r.fieldnames)
                    if "view_name" not in columns:
                        columns.append("view_name")
                    w = csv.DictWriter(s, fieldnames=columns)
                    w.writeheader()
                    for row in r:
                        w.writerow({**row, "view_name": labels[row["view"]]})
                    data = s.getvalue().encode("utf-8-sig")
                if old == previous + "_switches.csv":
                    stream = io.StringIO(newline="")
                    writer = csv.DictWriter(stream, fieldnames=list(plan["shots"][0]))
                    writer.writeheader()
                    writer.writerows(plan["shots"])
                    data = stream.getvalue().encode("utf-8-sig")
                if old == "READ_ME.txt":
                    data = re.sub(
                        re.escape(previous) + r"\.(npz|fbx|vmd|json)",
                        lambda m: prefix + "." + m[1],
                        data.decode(),
                    ).encode("utf8")
                out.writestr(new, data)
    buf.seek(0)
    return buf


def publish(root, buf, name, *, preferred=None):
    """Publish a complete set by directory rename; preserve every earlier user export."""
    name = stem(name)
    parent = Path(root) / "camera/standalone"
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("相机路径无效")
    tmp = Path(tempfile.mkdtemp(prefix="stage-", dir=parent))
    try:
        with ZipFile(buf, "r") as z:
            for key in z.namelist():
                if Path(key).name != key or Path(key).suffix.lower() not in {
                    ".npz",
                    ".vmd",
                    ".fbx",
                    ".json",
                    ".txt",
                    ".csv",
                }:
                    raise ValueError("无效的摄像机输出文件")
                if key.lower().startswith("motion."):
                    raise ValueError("不允许向相机目录写入人物动作")
                with (tmp / key).open("xb") as f:
                    f.write(z.read(key))
        with (tmp / (name + ".zip")).open("xb") as f:
            f.write(buf.getvalue())
        folder = preferred or name
        if folder != name and not re.fullmatch(re.escape(name) + r"_[0-9a-f]{8}", folder):
            raise ValueError("相机目录无效")
        if (parent / folder).exists():
            folder = name + "_" + uuid.uuid4().hex[:8]
        tmp.rename(parent / folder)
        return folder
    finally:
        if tmp.exists() and tmp.parent == parent and tmp.name.startswith("stage-"):
            shutil.rmtree(tmp, ignore_errors=True)


def export_all(root, paired, joints, options):
    from .exports import camera_bundle

    # NPZ is the exact track. FBX and integer-FOV VMD are optional import conveniences.
    payload = {}
    problems = []
    for kind in ("npz", "fbx", "vmd"):
        try:
            stream = camera_bundle(root, kind, joints if kind == "vmd" else None, paired=paired)
            with ZipFile(stream) as z:
                for key in z.namelist():
                    if key == "export-report.json":
                        payload["export-" + kind + ".json"] = z.read(key)
                    elif key not in payload:
                        payload[key] = z.read(key)
        except Exception as exc:
            if kind == "npz":
                raise
            problems.append(kind.upper() + " 导出失败，" + str(exc)[:180])
    plan = json.loads(payload["camera_plan.json"])
    if problems:
        payload["warnings.txt"] = "\n".join(problems).encode("utf-8-sig")
    name, views = names(options, plan)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        for k, v in payload.items():
            z.writestr(k, v)
    named = rename_bundle(buf, options)
    folder = publish(root, named, name)
    return dict(
        status="ready",
        folder=folder,
        name=name,
        views=views,
        shots=len(plan["shots"]),
        sha256=hashlib.sha256(named.getvalue()).hexdigest(),
        valid_frames=sum(s["valid_frames"] for s in plan["shots"]),
        frames=plan["num_frames"],
        warnings=problems,
        formats=[frm for frm in ["npz", "fbx", "vmd"] if "camera." + frm in payload],
    )


def current(root, revision, details):
    if (
        not isinstance(details, dict)
        or details.get("revision") != revision
        or details.get("status") != "ready"
    ):
        return None
    folder = details.get("folder", "")
    if not folder or folder != Path(folder).name or folder in (".", ".."):
        return None
    path = Path(root) / "camera/standalone" / folder / (stem(details.get("name")) + ".zip")
    parent = (Path(root) / "camera/standalone").resolve()
    if not parent.is_relative_to(Path(root).resolve()) or path.resolve().parent.parent != parent:
        return None
    return path if path.is_file() and not path.is_symlink() else None


def rename_current(root, prev, options):
    """Rename a managed set without re-estimating or rewriting animation keys.

    Protect all edited/extra files. Archive the previous original for recovery.
    The downloaded copies outside the job are never touched.
    """
    path = current(root, prev.get("revision"), prev)
    if not path:
        raise ValueError("请先单独保存相机")
    managed = path.parent
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != prev.get("sha256"):
        raise ValueError("当前文件已变化，请用另存为保留改动")
    with ZipFile(io.BytesIO(raw)) as z:
        prefix, labels = names(options, json.loads(z.read(prev["name"] + "_plan.json")))
        if set(p.name for p in managed.iterdir()) != set(z.namelist()) | {path.name}:
            raise ValueError("相机目录有其他文件，请使用另存为")
        for entry in z.namelist():
            file = managed / entry
            if file.is_symlink() or not file.is_file() or file.read_bytes() != z.read(entry):
                raise ValueError("相机文件已被编辑，请使用另存为")
    target = managed if prefix == prev["name"] else managed.parent / prefix
    if target != managed and target.exists():
        raise ValueError("该名称已有文件，请换一个名称")
    buf = rename_bundle(io.BytesIO(raw), options, prev["name"])
    history = Path(root) / "camera/history28"
    history.mkdir(exist_ok=True)
    if not history.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("存档路径无效")
    backup = history / uuid.uuid4().hex[:12]
    managed.rename(backup)
    try:
        folder = publish(root, buf, prefix, preferred=target.name)
    except BaseException:
        backup.rename(managed)
        raise
    return dict(
        prev,
        name=prefix,
        views=labels,
        folder=folder,
        archive=backup.name,
        sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
    )


def save(job_id, tasks, get_job, update_job, load_joints, options=None, *, automatic=False):
    from .runtime import load_paired_result
    from .tasks import camera_revision

    with LOCK:
        job = get_job(job_id)
        if automatic and not job["params"].get("auto_camera_export"):
            return
        directory = tasks.root(job_id)
        status = tasks.status(job_id)
        if automatic and status["camera_state"] != "ready":
            update_job(
                job_id,
                camera_files28=dict(
                    status=status["camera_state"], reason=status.get("error") or status["message"]
                ),
            )
            return
        if status["camera_state"] != "ready" or not status["available"]:
            raise ValueError("请先完成摄像机分析")
        paired = load_paired_result(directory)
        revision = camera_revision(paired[1])
        prev = job.get("camera_files28") or {}
        rename_only = False
        if automatic:
            options = {"name": prev.get("name") or job["params"].get("camera_name28") or "camera"}
        elif options is None:
            options = {}
        else:
            options = dict(options)
            rename_only = options.pop("rename", False) is True
        cam = paired[0]
        _, plan = prepare(
            cam,
            cached(directory, cam.track_start, len(cam.RT)),
            cam.track_start,
            source31=directory if "camera_refinement31" in paired[1] else None,
        )
        prefix, views = names(options, plan)
        if (
            prev.get("sha256")
            and current(directory, revision, prev)
            and prev["name"] == options.get("name", "camera")
            and prev.get("views") == views
        ):
            return prev
        if rename_only:
            if not current(directory, revision, prev):
                raise ValueError("相机已重新计算，请先另存")
            with tasks.lock:
                if tasks.status(job_id)["revision"] != revision:
                    raise ValueError("相机已更新，请重新读取")
                result = rename_current(directory, prev, options)
                try:
                    update_job(job_id, camera_files28=result)
                except BaseException:
                    base = Path(directory) / "camera"
                    (base / "standalone" / result["folder"]).rename(base / "history28" / uuid.uuid4().hex)
                    (base / "history28" / result["archive"]).rename(base / "standalone" / prev["folder"])
                    raise
                return result
        try:
            joints = load_joints(job_id, directory)
        except Exception:
            traceback.print_exc()
            joints = None
        result = export_all(directory, paired, joints, options)
        result["revision"] = revision
        if tasks.status(job_id)["revision"] != revision:
            raise ValueError("摄像机已更新，请重新保存")
        update_job(job_id, camera_files28=result)
        return result


def metadata(job_id, tasks, get_job):
    job = get_job(job_id)
    details = job.get("camera_files28") or {}
    status = tasks.status(job_id)
    name = details.get("name") or job["params"].get("camera_name28") or "camera"
    if not status["available"]:
        return dict(name=name, ready=False, state=status["camera_state"], error=status.get("error"))
    directory = tasks.root(job_id)
    if current(directory, status["revision"], details):
        return dict(details, ready=True, state=status["camera_state"])
    from .runtime import load_paired_result

    camera, _ = load_paired_result(directory)
    info = cached(directory, camera.track_start, len(camera.RT))
    _, plan = prepare(camera, info, camera.track_start)
    return dict(
        ready=False,
        state=status["camera_state"],
        name=name,
        shots=len(plan["shots"]),
        views={v["view"]: "" for v in plan["views"]},
        error=details.get("reason"),
    )


def register(app, tasks, get_job, update_job, load_joints):
    from flask import jsonify, request, send_file, abort

    @app.get("/api/jobs/<job_id>/camera/tracks28")
    def files28(job_id):
        try:
            if request.args.get("download") == "1":
                details = get_job(job_id).get("camera_files28") or {}
                path = current(tasks.root(job_id), tasks.status(job_id)["revision"], details)
                if not path:
                    abort(404)
                return send_file(
                    path,
                    as_attachment=True,
                    mimetype="application/zip",
                    download_name=path.name,
                    conditional=True,
                )
            return jsonify(metadata(job_id, tasks, get_job))
        except (ValueError, OSError, KeyError) as exc:
            return jsonify(error=str(exc)), 422

    @app.post("/api/jobs/<job_id>/camera/tracks28")
    def save_files28(job_id):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="相机名称无效"), 400
        try:
            info = save(job_id, tasks, get_job, update_job, load_joints, body)
            return jsonify({**info, "ready": True})
        except (ValueError, OSError, TypeError, KeyError) as exc:
            return jsonify(error=str(exc)), 422
