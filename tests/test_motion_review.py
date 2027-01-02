from importlib.util import find_spec
import unittest
import tempfile
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

if find_spec("flowhmr.utils.motion_detail28") is None or find_spec("flowhmr.multishot.shot_map28") is None:
    raise unittest.SkipTest("Motion review needs the shared pose and shot modules.")
from test_motion_detail import fixture, m
from flowhmr.utils import motion_review28 as rv


class Markers(unittest.TestCase):
    def test_fade_does_not_invent_a_pose_or_blend_across_a_cut(self):
        p, r, e = fixture()
        p["poses"][8:10, 20:, 1] = 1.9
        p["poses"][10:, 20:, 2] = 1.3
        before = p["poses"].copy()
        blank = np.zeros(32, bool)
        blank[8:10] = True
        out = rv.hold_transition(p, blank, np.ones(32, bool), {})
        np.testing.assert_array_equal(out["poses"][8:10, 20:], np.zeros_like(out["poses"][8:10, 20:]))
        np.testing.assert_array_equal(out["poses"][10:], before[10:])
        np.testing.assert_array_equal(out["poses"][:, :12], before[:, :12])
        np.testing.assert_array_equal(p["poses"], before)
        disabled = rv.hold_transition(p, blank, np.ones(32, bool), dict.fromkeys(m.SWITCHES, False))
        np.testing.assert_array_equal(disabled["poses"], before)

    def test_red_blue_gap_no_cross_cut(self):
        p, r, e = fixture()
        p["poses"][4, 38, 1] = 1.0
        p["poses"][9:, 20, 0] = 1.2
        e["visible"][22:25] = False
        s = [(0, 9), (9, 22), (25, len(p["poses"]))]
        z, log = m.refine(p, r, e, s, {})
        result = rv.summarize(p, z, r, log, s)
        tags = result["markers"]
        self.assertTrue(any(x["frame"] == 4 and x["kind"] == "red" and x["side"] == "右手" for x in tags))
        self.assertTrue(any(x["kind"] == "blue" for x in tags))
        self.assertTrue(any(x["kind"] == "yellow" and x["start"] == 22 and x["end"] == 24 for x in tags))
        self.assertFalse(any(x["frame"] == 9 and x["kind"] == "red" for x in tags))

    def test_orange(self):
        p, r, e = fixture()
        p["poses"][11:17, 24, 2] = -0.98
        z, log = m.refine(p, r, e, [(0, 32)], {})
        tags = rv.summarize(p, z, r, log, [(0, 32)])["markers"]
        self.assertTrue(any(x["kind"] == "orange" and x["side"] == "左手" for x in tags))
        self.assertTrue(all(0 <= x["start"] <= x["frame"] <= x["end"] < 32 for x in tags))

    def test_disabled(self):
        p, r, e = fixture()
        z, log = m.refine(p, r, e, [(0, 32)], dict.fromkeys(m.SWITCHES, False))
        self.assertFalse(any(x["kind"] == "blue" for x in rv.summarize(p, z, r, log, [(0, 32)])["markers"]))

    def test_compare_fk(self):
        p, r, e = fixture(3)
        p["poses"][1, 20, 2] = 0.43
        p["trans"][2] = [0.7, 0.0, 0.21]
        parents = [-1] + [0] * 51
        parents[22] = 20
        n = 3
        base = np.zeros(156 + n * (156 + 208 + 8), "<f4")
        base[:156] = r.ravel()
        base[-n * 8 :] = 0.42
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "motion_review").mkdir()
            np.savez(root / "motion_review/before.npz", **p)
            np.savez(root / "motion.npz", trans=np.zeros_like(p["trans"]))
            data = rv.compare_stream(root, base.tobytes(), dict(frames=n, parents=parents))
        v = np.frombuffer(data, "<f4")
        q = v[624:1248].reshape(n, 52, 4)
        xyz = v[156:624].reshape(n, 52, 3)
        np.testing.assert_allclose(Rotation.from_quat(q[1, 22]).as_rotvec(), [0, 0, 0.43], atol=1e-6)
        np.testing.assert_allclose(
            xyz[1, 22], r[20] + Rotation.from_rotvec([0, 0, 0.43]).apply(r[22] - r[20]), atol=1e-6
        )
        np.testing.assert_allclose(xyz[2, 0], p["trans"][2])
        np.testing.assert_array_equal(v[-24:], base[-24:])


if __name__ == "__main__":
    unittest.main()
