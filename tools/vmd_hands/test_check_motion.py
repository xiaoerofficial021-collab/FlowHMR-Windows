# -*- coding: utf-8 -*-
"""Offline, self-contained test fixtures. Run with python -I -B -X utf8 tests/test_check_motion.py."""

import contextlib
import importlib.util
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np


SCRIPT = Path(__file__).resolve().parent / "check_motion.py"
spec = importlib.util.spec_from_file_location("check_motion", SCRIPT)
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def bone(name, frame, xyz=(0, 0, 0), q=(0, 0, 0, 1)):
    return struct.pack("<15sI7f64x", name.encode("shift_jis"), frame, *xyz, *q)


def vmd(keys, displays=(), include_properties=True):
    buf = struct.pack("<30s20sI", b"Vocaloid Motion Data 0002", "検査".encode("cp932"), len(keys))
    buf += b"".join(keys)
    if include_properties:
        for stride in (23, 61, 28, 9):
            buf += struct.pack("<I", 1) + bytes(stride)
        buf += struct.pack("<I", len(displays))
        for frame, visible, switches in displays:
            buf += struct.pack("<IBI", frame, visible, len(switches))
            for name, on in switches:
                buf += struct.pack("<20sB", name.encode("cp932"), on)
    return buf


class TestMotionCheck(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.base = Path(self.folder.name)
        self.p = self.base / "测试 1.VMD"
        self.n = self.base / "motion.npz"

    def test_aliases_switches_and_reordered_keys(self):
        self.p.write_bytes(
            vmd(
                [
                    bone("左足ＩＫ", 4, xyz=(2, 0, 0)),
                    bone("左足ＩＫ", 3),
                    bone("左つま先IK", 3),
                    bone("右足首D", 3),
                    bone("右足先EX", 3),
                    bone("左手首", 3),
                    bone("左親指０", 3),
                    bone("右人指１", 3),
                    bone("右薬指3", 3),
                ],
                [(0, 0, [("左足IK", 0)]), (3, 1, [("左足IK", 1), ("右つま先ＩＫ", 0)])],
            )
        )
        txt = check.report(self.p)
        for wanted in (
            "模型　帧 0 隐藏，帧 3 显示",
            "左脚 IK [左足IK]　帧 0 关，帧 3 开",
            "右脚尖 IK [右つま先ＩＫ]　帧 3 关",
            "左脚 IK [左足ＩＫ]　有变化",
            "3→4",
            "右脚踝 [右足首D]",
            "右前足／脚尖 [右足先EX]",
            "左手腕 [左手首]",
            "左拇指0 [左親指０]",
            "右食指1 [右人指１]",
            "右无名指3 [右薬指3]",
            "右手指　匹配 2/15",
            "合计发现 1 处",
        ):
            self.assertIn(wanted, txt)

    def test_sign_sparse_and_huge_frame_number(self):
        self.p.write_bytes(
            vmd(
                [
                    bone("左人指１", 0),
                    bone("左人指１", 1, q=(0, 0, 0, -1)),
                    bone("右足首", 3),
                    bone("右足首", 2**32 - 1, q=(1, 0, 0, 0)),
                ],
                include_properties=False,
            )
        )
        txt = check.report(self.p)
        self.assertIn("左食指1 [左人指１]　近似恒定", txt)
        self.assertIn("右脚踝 [右足首]　有变化", txt)
        self.assertIn("无连续帧可查", txt)
        self.assertIn("合计发现 0 处", txt)

    def test_nonfinite_duplicates(self):
        self.p.write_bytes(
            vmd(
                [
                    bone("左足首", 1),
                    bone("左足首", 1),
                    bone("左足首", 2, q=(0, 0, 0, 0)),
                    bone("左足首", 3, xyz=(float("nan"), 0, 0)),
                ]
            )
        )
        txt = check.report(self.p)
        self.assertIn("已跳过 2 个", txt)
        self.assertIn("同帧重键 1 个", txt)

    def test_cutoffs_and_counts(self):
        data = vmd([bone("左足首", 10)], [(0, 1, [("右足IK", 0)])])
        for size in (3, 52, 110, 168, len(data) - 2):
            self.p.write_bytes(data[:size])
            with self.assertRaises(ValueError):
                check.report(self.p)
        self.p.write_bytes(data[:50] + struct.pack("<I", 2**32 - 1))
        with self.assertRaisesRegex(ValueError, "上限"):
            check.report(self.p)
        self.p.write_bytes(data)
        with patch.object(check, "MAX_FILE", 4), self.assertRaisesRegex(ValueError, "256 MiB"):
            check.report(self.p)

    def test_smplh_mapping_and_contact_counts(self):
        x = np.zeros((3, 52, 3), dtype=np.float32)
        x[1:, 7, 0] = math.pi / 2
        x[1:, 36, 1] = 0.5
        x[1:, 43, 0] = 0.1
        x[1:, 51, 0] = 0.1
        for shape in ((3, 52, 3), (3, 156)):
            np.savez_compressed(
                self.n,
                poses=x.reshape(shape),
                mocap_framerate=30,
                foot_contacts=np.array([[0, 1, 0, 0], [1, 1, 0, 0], [0, 1, 0, 0]]),
            )
            txt = check.report(self.n)
            for wanted in (
                "左脚踝 [关节 7]　有变化",
                "左拇指2 [关节 36]　有变化",
                "右小指1 [关节 43]　有变化",
                "右拇指2 [关节 51]　有变化",
                "左脚跟　33.3%",
                "左前足　100.0%",
                "合计发现 1 处",
                "0→1",
                "不适用，NPZ 无 MMD 控制轨",
            ):
                self.assertIn(wanted, txt)

    def test_malformed_npz(self):
        for a in [np.zeros((1, 24, 3)), np.full((1, 156), np.nan), np.array([None], dtype=object)]:
            np.savez(self.n, poses=a)
            with self.assertRaises(ValueError):
                check.report(self.n)
        stream = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            stream, dict(descr="<f8", shape=(2**34, 156), fortran_order=False)
        )
        with zipfile.ZipFile(self.n, "w") as z:
            z.writestr("poses.npy", stream.getvalue())
        with self.assertRaisesRegex(ValueError, "长度与形状不符"):
            check.report(self.n)

    def test_cli_multiple_and_no_clobber(self):
        self.p.write_bytes(vmd([bone("左足首", 1)]))
        np.savez(self.n, poses=np.zeros((2, 156)))
        originals = [p.read_bytes() for p in [self.p, self.n]]
        for _ in range(2):
            result = subprocess.run(
                [sys.executable, "-I", "-B", "-X", "utf8", str(SCRIPT), str(self.p), str(self.n)],
                capture_output=True,
                encoding="utf-8",
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list(self.base.glob("*.txt"))), 4)
        self.assertEqual(originals, [p.read_bytes() for p in [self.p, self.n]])
        for f in self.base.glob("*.txt"):
            self.assertTrue(f.read_text("utf-8-sig").startswith("FlowHMR 手脚轨道检查"))

    def test_bad_file_and_output_failure(self):
        self.p.write_bytes(vmd([bone("左足首", 1)]))
        buf = io.StringIO()
        with (
            patch.object(check, "save", side_effect=PermissionError("read only")),
            contextlib.redirect_stdout(buf),
        ):
            status = check.main([str(self.n), str(self.p)])
        self.assertEqual(status, 1)
        self.assertIn("检查失败", buf.getvalue())
        self.assertIn("报告保存失败", buf.getvalue())
        self.assertIn("左脚踝 [左足首]", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
