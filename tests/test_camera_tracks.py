"""Independent, original multi-camera test. Inspect exact export key times."""

import csv, unittest, struct, json, tempfile
from pathlib import Path
import numpy as np, cv2
from scipy.spatial.transform import Rotation
from flowhmr.multishot.camera import Camera
from flowhmr.multishot import shot_map28 as sm, camera_tracks28 as ct


def stage(video, ids=None, pan=False):
    ids = ids if ids is not None else [0] * 17 + [1] * 19 + [0] * 21
    rng = np.random.default_rng(633)
    walls = [
        cv2.resize(rng.integers(10, 235, (15, 28, 3), dtype="u1"), (672, 240), interpolation=cv2.INTER_LINEAR)
        for i in (0, 1, 2)
    ]
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (400, 240))
    for i, cam in enumerate(ids):
        x = i * 4 if pan else 15
        im = walls[cam][:, x : x + 400].copy()
        # Independent moving foreground plus a small HUD.
        w = round(np.sin(i / 5) * 35)
        cv2.rectangle(im, (162 + w, 46), (233 + w, 222), (188, 88 + (i % 3) * 18, 45), -1)
        cv2.circle(im, (197 + w, 37), 26, (65, 190, 216), -1)
        cv2.rectangle(im, (8, 5), (70, 12), (0, 160, 250), -1)
        if cam < 0:
            im[:] = 0
            cv2.rectangle(im, (8, 5), (230, 12), (0, 160, 250), -1)
            cv2.rectangle(im, (376, 80), (396, 200), (80, 110, 230), -1)
        writer.write(im)
    writer.release()
    return np.tile([120, 10, 280, 230], (len(ids), 1))


def cameras(index=None, lost=(), offset=0):
    ids = np.array(index if index is not None else [0] * 17 + [1] * 19 + [2] * 21)
    n = len(ids)
    valid = np.ones(n, bool)
    valid[list(lost)] = False
    rt = np.tile(np.eye(4), (n, 1, 1))
    rt[:, :3, :3] = Rotation.from_euler("y", np.where(ids == 1, 0.47, 0.0)).as_matrix()
    rt[:, 2, 3] = 3.4
    rt[:, 0, 3] = 0.01 * np.cos(np.arange(n) / 5)
    return Camera(
        rt,
        np.tile([[480.0, 0.0, 200.0], [0, 480.0, 120.0], [0, 0, 1.0]], (n, 1, 1)),
        valid,
        ids,
        np.array([240, 400]),
        offset,
    )


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.v = self.d / "stage.mp4"

    def scan(self, ids=None, pan=False):
        b = stage(self.v, ids, pan)
        return sm.scan(self.v, 0, len(b), b)

    def test_cut_grouping(self):
        info = self.scan()
        self.assertEqual(info["cuts"].tolist(), [0, 17, 36, 57])
        out, plan = ct.prepare(cameras([0] * 57), info, 28)
        self.assertEqual([s["view"] for s in plan["shots"]], ["A", "B", "A"])
        self.assertEqual([s["source_start"] for s in plan["shots"]], [28, 45, 64])
        self.assertEqual(np.unique(out.shot_ids).size, 3)
        self.assertFalse(plan["physical_camera_id_known"])

    def test_no_cut_pan(self):
        info = self.scan([0] * 57, True)
        self.assertEqual(info["cuts"].tolist(), [0, 57])

    def test_transition(self):
        ids = [0] * 14 + [-1] * 3 + [1] * 15
        info = self.scan(ids)
        self.assertEqual(sm.ranges(info, np.ones(len(ids), bool)), [(0, 14), (17, 32)])
        out, plan = ct.prepare(cameras([0] * len(ids)), info, 2)
        np.testing.assert_array_equal(out.camera_valid, np.array(ids) >= 0)
        self.assertEqual(len(plan["shots"]), 2)
        self.assertEqual(plan["gaps"], [[14, 17]])

    def test_no_guess_on_missing_or_geometry_conflict(self):
        cam = cameras()
        out, plan = ct.prepare(cam, None, 7)
        self.assertEqual([s["view"] for s in plan["shots"]], ["A", "B", "C"])
        info = self.scan()
        cam.K[36:, 1, 1] *= 1.22
        _, plan = ct.prepare(
            cam.transformed(3.0, np.where((np.arange(57) >= 36)[:, None], np.ones((57, 3)), 0.0)),
            info,
            7,
            reference=cam,
        )
        self.assertEqual([s["view"] for s in plan["shots"]], ["A", "B", "A"])
        cam.RT[36:, 0, 3] = 4.0
        out, plan = ct.prepare(cam, info, 7)
        self.assertEqual([s["view"] for s in plan["shots"]], ["A", "B", "C"])

    def test_invalid_and_fbx_vmd(self):
        info = self.scan()
        cam = cameras(lost=(4, 17, 18, 19), offset=8)
        out, plan = ct.prepare(cam, info, 13)
        joints = np.zeros((57, 52, 3))
        for fmt in ("fbx", "vmd"):
            ct.write_shot_files(self.d, out, plan, fmt, joints, np.ones(57, bool))
        with (self.d / "camera_path.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 57)
        self.assertEqual(rows[4]["x_m"], "")
        self.assertEqual(rows[4]["valid"], "0")
        self.assertEqual(rows[20]["source_frame"], "33")
        self.assertEqual(rows[0]["export_frame"], "8")
        self.assertEqual(int(rows[17]["shot"]), 2)
        self.assertTrue((self.d / "camera_switches.csv").is_file())
        shot = Camera.load(self.d / "shot_002_B.npz")
        self.assertEqual(shot.track_start, 25)
        self.assertEqual(len(shot.RT), 19)
        self.assertTrue((self.d / "shot_002_B.fbx").stat().st_size > 1000)
        raw = (self.d / "shot_002_B.vmd").read_bytes()
        self.assertEqual(struct.unpack_from("<III", raw, 50), (0, 0, 16))
        self.assertEqual(struct.unpack_from("<I", raw, 62)[0], 28)
        raw = (self.d / "camera_A.vmd").read_bytes()
        self.assertEqual(struct.unpack_from("<III", raw, 50), (0, 0, 37))
        self.assertTrue((self.d / "camera_B.fbx").is_file())
        self.assertFalse(any(x.stem.startswith("motion") for x in self.d.iterdir()))
        for i, r in enumerate(rows):
            if r["valid"] == "0":
                continue
            q = [float(r[x]) for x in ("qx", "qy", "qz", "qw")]
            np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), cam.RT[i, :3, :3].T, atol=1e-6)
            np.testing.assert_allclose(
                [float(r[x]) for x in ("x_m", "y_m", "z_m")], cam.centers[i], atol=1.0e-6
            )

    def test_disabled_shot(self):
        out, plan = ct.prepare(cameras(lost=range(17, 36)), None, 9)
        ct.write_shot_files(self.d, out, plan, "npz", None, None)
        self.assertEqual(plan["shots"][1]["valid_frames"], 0)
        self.assertFalse((self.d / "shot_002_B.fbx").exists())

    def test_range_mask(self):
        info = self.scan()
        good = np.ones(57, bool)
        good[8:11] = False
        self.assertEqual(sm.ranges(info, good), [(0, 8), (11, 17), (17, 36), (36, 57)])


if __name__ == "__main__":
    unittest.main()
