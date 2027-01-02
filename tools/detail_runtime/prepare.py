"""Rebuild three pinned Windows runtime archives without pip or a system install."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
DOWNLOADS = {
    "mp": (
        "https://files.pythonhosted.org/packages/de/88/aa7fd24beb9d47283fdc271032c749be795c0cfe98eee13f624d6e1b15f4/mediapipe-0.10.21-cp310-cp310-win_amd64.whl",
        50965067,
        "05cf8b57130c723f12ecb8273fea79038e86775925659cdfe61674627b9da65e",
    ),
    "pb": (
        "https://files.pythonhosted.org/packages/79/84/c700d6c3f3be770495b08a1c035e330497a31420e4a39a24c22c02cefc6c/protobuf-4.25.6-cp310-abi3-win_amd64.whl",
        413443,
        "b8f837bfb77513fe0e2f263250f423217a173b6d85135be4d81e96a4653bcd3c",
    ),
    "face": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        3758596,
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
}
ARCHIVES = {
    "detail_mp.zip": "d954eb27d6aea1bc31039d3be646cb038a8b8e6f05f35bdbfec6bca0ff6b1658",
    "iris29.zip": "d535a2098ec27b2f4784da7720af858f2938346feb66ab00195012f6dfeb1209",
    "face30.zip": "b21f028b75348f7e7dcbc5a68e9719a7fd8d0f4d9f715a848f99afc4cddb7925",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(buf)
    return h.hexdigest()


def fetch(key, folder, offline=False):
    url, size, digest = DOWNLOADS[key]
    dest = folder / url.rsplit("/", 1)[1]
    if dest.is_symlink():
        raise ValueError(f"输入不能是符号链接 {dest.name}")
    if dest.exists():
        if dest.is_file() and dest.stat().st_size == size and sha(dest) == digest:
            return dest
        raise ValueError(f"文件校验失败，已保留原文件。请核对 {dest.name}")
    if offline:
        raise ValueError(f"未找到 {dest.name}。可按 README 里的离线方法准备文件。")
    print(f"下载并验证 {dest.name} ({size / 1048576:.1f} MiB)", flush=True)
    request = urllib.request.Request(
        url, headers={"Accept-Encoding": "identity", "User-Agent": "FlowHMR-Windows/landmarks"}
    )
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp) / "download"
        with urllib.request.urlopen(request, timeout=60) as remote, part.open("xb") as target:
            if remote.status != 200 or urllib.parse.urlsplit(remote.geturl()).scheme != "https":
                raise ValueError(f"响应不完整，请使用手动下载方式 {url}")
            while target.tell() < size:
                piece = remote.read(min(1024 * 1024, size - target.tell()))
                if not piece:
                    break
                target.write(piece)
            if remote.read(1) or target.tell() != size:
                raise ValueError(f"下载长度不匹配 {dest.name}")
        if sha(part) != digest:
            raise ValueError(f"下载内容校验失败 {dest.name}")
        if dest.exists():
            raise ValueError(f"下载目标已被其他进程写入 {dest.name}")
        part.rename(dest)
    return dest


RECIPE = "56236122833ccf28074dea0d2b2410e86fa5c70ffb6aa81be9d4c4b8404ac649"


def rebuild(inputs, output):
    """Read just the named members. Neither wheel is imported or installed."""
    recipe = HERE / "recipe.json"
    # Git for Windows may check out the text inputs with CRLF.
    if hashlib.sha256(recipe.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != RECIPE:
        raise ValueError("组件清单有变化，请使用原始发行文件。")
    files = json.loads(recipe.read_text("utf8"))
    if set(files) != set(ARCHIVES):
        raise ValueError("组件清单不完整。")
    with zipfile.ZipFile(inputs["mp"]) as mp, zipfile.ZipFile(inputs["pb"]) as pb:
        wheels = {"mp": mp, "pb": pb}
        for name, rows in files.items():
            if output[name].is_file():
                if sha(output[name]) != ARCHIVES[name]:
                    raise ValueError(f"已有的 {name} 与清单不符，未覆盖。")
                continue
            target = output[name]
            print(f"准备 {name}", flush=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
                staged = Path(scratch) / name
                with zipfile.ZipFile(staged, "w") as dest:
                    for row in rows:
                        dest_name, key = row[:2]
                        src = row[2] if len(row) > 2 else dest_name
                        if key == "file":
                            part = HERE / src
                            if not part.resolve().is_relative_to(HERE):
                                raise ValueError("组件描述文件路径错误。")
                            data = part.read_bytes().replace(b"\r\n", b"\n")
                            # Preserve the trailing blank line in the upstream OpenCV license.
                            if src == "OpenCV-3.4.10.txt":
                                data = data.rstrip(b"\n") + b"\n\n"
                        elif key == "face":
                            data = inputs["face"].read_bytes()
                        else:
                            data = wheels[key].read(src)
                        info = zipfile.ZipInfo(
                            dest_name, (2025 if name == "detail_mp.zip" else 1980, 1, 1, 0, 0, 0)
                        )
                        info.create_system = 0
                        dest.writestr(
                            info,
                            data,
                            compress_type=zipfile.ZIP_DEFLATED,
                            compresslevel=6 if name == "iris29.zip" else 7,
                        )
                if sha(staged) != ARCHIVES[name]:
                    raise ValueError(
                        f"{name} 与发行版不一致。请使用 0.5.1 便携版自带的 Windows Python 3.10。"
                    )
                if target.exists():
                    raise ValueError(f"目标在准备期间已被写入 {name}")
                staged.rename(target)


def prepare(directory, *, offline=False, inputs=None):
    if directory.resolve() != directory.absolute() or directory.is_symlink():
        raise ValueError("组件目录不支持路径重定向。")
    directory.mkdir(exist_ok=True)
    names = {name: directory / name for name in ARCHIVES}
    ready = True
    for name, target in names.items():
        if target.is_symlink() or target.resolve() != target.absolute():
            raise ValueError(f"组件路径异常 {name}")
        if target.exists():
            if not target.is_file() or sha(target) != ARCHIVES[name]:
                raise ValueError(f"已有不同的 {name}，请移到别处后再试。")
        else:
            ready = False
    if not ready:
        with tempfile.TemporaryDirectory(dir=directory) as td:
            folder = Path(inputs) if inputs else Path(td)
            blobs = {key: fetch(key, folder, offline=offline) for key in DOWNLOADS}
            rebuild(blobs, names)
    print("三份运行组件校验通过。")
    return names


def main():
    cli = argparse.ArgumentParser(description="准备可选下载的手部、眼球与表情组件")
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="从 PyPI 和 Google 下载固定版本")
    group.add_argument("--from-dir", type=Path, help="从本机两份 wheel 和一份 .task 文件构建，不联网")
    args = cli.parse_args()
    prepare(HERE.parents[1] / "flowhmr" / "utils", offline=not args.download, inputs=args.from_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(f"组件准备未完成，请检查输出目录。{error}")
