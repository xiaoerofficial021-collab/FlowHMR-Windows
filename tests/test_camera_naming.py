import tempfile, unittest, json, sys, csv, io
from pathlib import Path
from zipfile import ZipFile
from test_camera_tracks import cameras, ct
from flowhmr.multishot import camera_files28 as cf


class Naming(unittest.TestCase):
    def bundle(self):
        cam, plan = ct.prepare(cameras(), None, 7)
        buf = io.BytesIO()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ct.write_shot_files(root, cam, plan, "npz", None, None)
            cam.save(root / "camera.npz")
            with ZipFile(buf, "w") as z:
                for item in root.iterdir():
                    z.write(item, item.name)
                z.writestr("camera.vmd", b"camera-only")
                z.writestr("camera.json", "{}")
                z.writestr("READ_ME.txt", "camera.vmd")
        return buf

    def test_rename(self):
        named = cf.rename_bundle(self.bundle(), {"name": "舞台全程", "views": {"A": "正面", "B": "侧面"}})
        with ZipFile(named) as z:
            self.assertIn("正面.npz", z.namelist())
            self.assertIn("舞台全程.vmd", z.namelist())
            plan = json.loads(z.read("舞台全程_plan.json"))
            self.assertEqual(plan["shots"][1]["file"], "shot_002_侧面")
            self.assertIn("shot_002_侧面.npz", z.namelist())
            self.assertIn("舞台全程.vmd", z.read("READ_ME.txt").decode())
            self.assertIn("侧面", z.read("舞台全程_switches.csv").decode())
            self.assertEqual(z.read("舞台全程.vmd"), b"camera-only")

    def test_reject_reserved(self):
        for x in (
            "../video",
            "C:\\TEMP\\name",
            "test.",
            "prn",
            "COM1.txt",
            "camera.zip",
            "*.vmd",
            "NUL",
            "x\x00",
            "motion",
            "camera.vmd",
            "+cmd",
            "CON ",
            "0" * 61,
        ):
            with self.subTest(name=x), self.assertRaises(ValueError):
                cf.stem(x)

    def test_case_collision(self):
        with self.assertRaises(ValueError):
            cf.rename_bundle(self.bundle(), {"name": "总相机", "views": {"A": "Main", "B": "MAIN"}})
        with self.assertRaises(ValueError):
            cf.rename_bundle(self.bundle(), {"name": "总相机", "views": {"A": "总相机"}})

    def test_persist_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            buf = self.bundle()
            a = cf.publish(root, buf, "舞台")
            b = cf.publish(root, buf, "舞台")
            self.assertNotEqual(a, b)
            for folder in [a, b]:
                self.assertTrue((root / "camera" / "standalone" / folder / "舞台.zip").exists())
                self.assertTrue((root / "camera" / "standalone" / folder / "camera.vmd").exists())

    def test_rename_saved_in_place_and_protect_manual_edits(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            old = cf.rename_bundle(self.bundle(), {"name": "旧相机", "views": {"A": "甲"}})
            folder = cf.publish(root, old, "旧相机")
            prev = dict(
                name="旧相机",
                status="ready",
                revision="a",
                folder=folder,
                sha256=hashlib.sha256(old.getvalue()).hexdigest(),
            )
            new = cf.rename_current(root, prev, {"name": "总轨", "views": {"A": "主机", "B": "活动机位"}})
            a = root / "camera/standalone"
            self.assertFalse((a / "旧相机").exists())
            self.assertTrue((a / "总轨/主机.npz").exists())
            self.assertEqual((a / "总轨/总轨.vmd").read_bytes(), b"camera-only")
            with ZipFile(cf.current(root, "a", new)) as z:
                self.assertIn("活动机位", z.read("总轨_path.csv").decode())
                self.assertIn("主机", z.read("总轨_switches.csv").decode())
            (a / "总轨/总轨.vmd").write_bytes(b"manual")
            with self.assertRaises(ValueError):
                cf.rename_current(root, new, {"name": "再次改名"})
            self.assertEqual((a / "总轨/总轨.vmd").read_bytes(), b"manual")

    def test_rename_duplicated_folder_view_only(self):
        import hashlib

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            buf = self.bundle()
            cf.publish(root, buf, "camera")
            name = cf.publish(root, buf, "camera")
            prev = dict(
                name="camera",
                status="ready",
                revision="x",
                folder=name,
                sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
            )
            new = cf.rename_current(root, prev, dict(name="camera", views={"A": "前方"}))
            self.assertEqual(new["folder"], name)
            self.assertTrue(
                (root / "camera/standalone" / name / "前方.vmd").exists()
                or (root / "camera/standalone" / name / "前方.npz").exists()
            )
            self.assertEqual((root / "camera/standalone/camera/camera.zip").read_bytes(), buf.getvalue())


if __name__ == "__main__":
    unittest.main()
