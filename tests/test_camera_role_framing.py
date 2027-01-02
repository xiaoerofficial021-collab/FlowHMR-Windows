"""Test camera-only framing fit on a synthetic skeleton. No model or video needed."""

from flowhmr.multishot import camera_tracks28 as ct
import numpy as np, unittest
from flowhmr.multishot.camera import Camera, project
from flowhmr.multishot.fixed_camera_refinement import MH, SM


def scene(n=72):
    # +Z optical axis. The character is below and to the right of the measured torso.
    rt = np.tile(np.eye(4), (n, 1, 1))
    rt[:, 2, 3] = 2.5
    rt[:, 0, 3] = np.linspace(0, 0.015, n)
    k = np.tile([[600.0, 0.0, 240.0], [0, 600.0, 430.0], [0.0, 0.0, 1.0]], (n, 1, 1))
    ids = np.arange(n) // (n // 2)
    ok = np.ones(n, dtype=bool)
    ok[n // 2 - 1] = False
    cam = Camera(rt, k, ok, ids, np.array([860, 480]), 0)
    j = np.random.default_rng(15).uniform(-0.1, 0.1, (n, 52, 3))
    t = np.arange(n) * 0.25
    actor = np.zeros((n, 63, 3))
    for b, x, y in (
        (52, 0, -0.6),
        (16, 0.19, -0.41),
        (17, -0.19, -0.41),
        (18, 0.32, -0.14),
        (19, -0.32, -0.14),
        (20, 0.46, -0.38),
        (21, -0.39, -0.32),
        (1, 0.085, 0.08),
        (2, -0.085, 0.08),
        (4, 0.09, 0.42),
        (5, -0.09, 0.42),
        (7, 0.105, 0.7),
        (8, -0.10, 0.7),
    ):
        actor[:, b, :2] = [x, y]
    actor[:, 20, 1] += 0.066 * np.cos(t)
    actor[:, 21, 1] += 0.06 * np.sin(t)
    actor[:, 22:37] = actor[:, 20:21]
    actor[:, 37:52] = actor[:, 21:22]
    actor[:, 53:58] = actor[:, 20:21]
    actor[:, 58:] = actor[:, 21:22]
    target = actor.copy()
    target[ids == 0, :, :2] += [-0.04, -0.115]
    target[ids == 1, :, :2] += [0.075, -0.08]
    truth = target + rt[:, None, :3, 3]
    points = np.ones((n, 70, 3))
    points[:, MH] = truth[:, SM]
    points[:, 1] = points[:, 2] = truth[:, 52]
    return cam, j, actor, points, k


class Framing(unittest.TestCase):
    def test_per_shot_rigid(self):
        cam, j, actor, p, k = scene()
        original = cam.RT.copy()
        out, stats = ct.frame_role(cam, j, p, k, {"step": 1, "data": actor.tolist()}, cam.camera_valid)
        self.assertTrue(np.array_equal(cam.RT, original))
        self.assertTrue(np.array_equal(cam.camera_valid, out.camera_valid))
        self.assertTrue(np.array_equal(cam.shot_ids, out.shot_ids))
        self.assertEqual(len(stats["shots"]), 2)
        self.assertTrue(all(x["applied"] for x in stats["shots"]))
        self.assertLess(stats["median_after_px"], 0.3 * stats["median_before_px"])
        from flowhmr.multishot.camera_vmd import approximate

        vmd = approximate(cam, j)[0]
        for s in (0, 1):
            ids = (cam.shot_ids == s) & cam.camera_valid
            delta = out.RT[ids] @ np.linalg.inv(vmd[ids])
            self.assertLess(np.ptp(delta, axis=0).max(), 1e-5)
        np.testing.assert_allclose(out.RT[~cam.camera_valid], original[~cam.camera_valid])

    def test_decline_bad_evidence(self):
        cam, j, actor, p, k = scene()
        p[:, :, :2] = 1.0e5
        with self.assertRaises(ValueError):
            ct.frame_role(cam, j, p, k, {"step": 1, "data": actor}, cam.camera_valid)

    def test_missing_and_malformed(self):
        cam, j, a, p, k = scene()
        for data in (
            {},
            {"step": 0, "data": a},
            {"step": 1, "data": a[:35]},
            {"step": 1, "data": a * float("nan")},
            {"step": 1, "data": a[:, :, :2]},
            {"step": 2, "data": a},
        ):
            with self.assertRaises(ValueError):
                ct.frame_role(cam, j, p, k, data, cam.camera_valid)

    def test_sampling_limits(self):
        cam, j, actor, p, k = scene(120)
        out, stats = ct.frame_role(cam, j, p, k, {"step": 2, "data": actor[::2]}, cam.camera_valid)
        self.assertLess(stats["median_after_px"], stats["median_before_px"])
        self.assertEqual(len(out.RT), 120)

    def test_bad_shot_not_propagated(self):
        cam, j, actor, p, k = scene()
        p[37:, :, :2] = 1.0e5
        out, stats = ct.frame_role(cam, j, p, k, {"step": 1, "data": actor}, cam.camera_valid)
        self.assertTrue(stats["shots"][0]["applied"])
        self.assertFalse(stats["shots"][1]["applied"])
        np.testing.assert_allclose(out.RT[36:, :, :3], cam.RT[36:, :, :3])


if __name__ == "__main__":
    unittest.main()
