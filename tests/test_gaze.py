"""The eye signal is local to the head, binocular, and bounded within a cut."""

import unittest
import numpy as np
from flowhmr.utils import gaze29 as gaze


def mesh(dx=0.0, dy=0.0, openness=0.36, roll=0.0, spacing=100.0):
    # Radius 9, width 40, interocular distance 100; no project-specific clips.
    p = np.zeros((478, 3))
    for cx, (a, b, t, d, k) in zip(
        (150, 150 + spacing), ((33, 133, 159, 145, 468), (362, 263, 386, 374, 473))
    ):
        p[[a, b], :2] = [[cx - 20, 180], [cx + 20, 180]]
        p[[t, d], :2] = [[cx, 180 - openness * 20], [cx, 180 + openness * 20]]
        p[k, :2] = [cx + dx, 180 + dy]
        p[k + 1 : k + 5, :2] = p[k, :2] + np.array([[9, 0], [0, -9], [-9, 0], [0, 9]])
    p[1, :2] = [200, 222]
    p[168, :2] = [200, 175]
    c, s = np.cos(roll), np.sin(roll)
    p[:, :2] = (p[:, :2] - [200, 180]) @ np.array([[c, s], [-s, c]]) + [200, 180]
    return p


class EyeSignal(unittest.TestCase):
    def test_iris_motion_relative_to_corners_and_roll(self):
        for roll in [0.0, 0.45, -0.68]:
            x, y, confidence = gaze.measure(mesh(5, -3, roll=roll))
            self.assertGreater(x, 7)
            self.assertGreater(y, 3)
            self.assertGreater(confidence, 0.45)
            x, y, _ = gaze.measure(mesh(-6, 3, roll=roll))
            self.assertLess(x, -9)
            self.assertLess(y, -3)
        self.assertLess(np.linalg.norm(gaze.measure(mesh())[:2]), 1)

    def test_no_gaze_from_closed_missing_or_conflicting_eyes(self):
        for a in [mesh(openness=0.05), np.full((478, 3), np.nan), np.zeros((478, 3)), mesh(17, 8)]:
            self.assertEqual(gaze.measure(a)[2], 0.0)
        a = mesh(-7)
        a[473:478, 0] += 14
        self.assertEqual(gaze.measure(a)[2], 0.0)
        a = mesh(4)
        a[468:473] = np.nan
        x, _, w = gaze.measure(a)
        self.assertTrue(0 < w < 0.7)
        self.assertGreater(x, 3.0)

    def test_noise_and_return_spike_do_not_become_twitch(self):
        obs = np.repeat([[7.0, 3.0, 0.92]], 30, axis=0)
        obs[::2, 0] += 1.4
        obs[12, :2] = [-23.0, -14.0]
        result = gaze.smooth(obs, [(0, 30)])
        self.assertLess(np.ptp(result[3:-3, 0]), 1.0)
        self.assertGreater(result[:, 0].min(), 6.0)
        self.assertTrue(np.all(np.isfinite(result)))

    def test_a_real_saccade_is_not_removed(self):
        obs = np.repeat([[0.0, 0.0, 1.0]], 20, axis=0)
        obs[9:, 0] = 18
        a = gaze.smooth(obs, [(0, 20)])
        self.assertLess(a[6, 0], 0.5)
        self.assertGreater(a[11, 0], 16.0)
        self.assertLessEqual(abs(np.diff(a[:, 0])).max(), 12.01)

    def test_short_blink_holds_long_gap_relaxes_and_resets_at_cuts(self):
        obs = np.repeat([[15.0, -6.0, 0.99]], 60, axis=0)
        obs[8:12] = 0
        obs[19:44] = 0
        obs[44:] = [-12.0, 8.0, 1.0]
        a = gaze.smooth(obs, [(0, 40), (42, 60)])
        self.assertGreater(a[8:12, 0].min(), 13.0)
        self.assertLess(np.max(abs(a[33:42])), 0.01)
        self.assertLess(a[47, 0], -11.0)
        obs[30:] = [-19.0, 5.0, 0.9]
        obs[15:30] = [20.0, -1.0, 0.95]
        a = gaze.smooth(obs, [(0, 30), (30, 60)])
        self.assertGreater(a[29, 0], 18)
        self.assertLess(a[30, 0], -18)

    def test_invalid_stays_neutral_and_limits(self):
        obs = np.ones((20, 3))
        obs[:10, :2] = np.nan
        obs[10:, :2] = [80.0, 60.0]
        z = gaze.smooth(obs, [(0, 10), (10, 20)])
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(np.max(abs(z[:10])), 0)
        self.assertLessEqual(abs(z[:, 0]).max(), 26.0)
        self.assertLessEqual(abs(z[:, 1]).max(), 18.0)
        self.assertEqual(gaze.smooth(np.zeros((1, 3)), [(0, 1)]).tolist(), [[0.0, 0.0]])

    def test_isolated_false_detection_stays_neutral(self):
        obs = np.zeros((22, 3))
        obs[10] = [20, -12, 0.7]
        self.assertEqual(abs(gaze.smooth(obs, [(0, 22)])).max(), 0)

    def test_crop_edge_outlier_does_not_make_a_first_frame_twitch(self):
        obs = np.repeat([[1.0, 2.0, 0.8]], 12, axis=0)
        obs[0] = [18, -4, 0.32]
        obs[-1] = [-13.0, 4.0, 0.33]
        self.assertLess(abs(np.diff(gaze.smooth(obs, [(0, 12)]), axis=0)).max(), 1.0)
        obs[:3] = [[12.0, 6.0, 0.32], [-7.0, 4.0, 0.49], [-2.0, 5.0, 0.58]]
        self.assertLess(abs(np.diff(gaze.smooth(obs, [(0, 12)]), axis=0)).max(), 5.0)

    def test_one_hidden_iris_keeps_the_binocular_center_in_its_shot(self):
        self.assertTrue(hasattr(gaze, "fuse_mono"))
        # Symmetric eye highlights normally sit seven degrees inward.
        obs = np.repeat([[2.0, 0.0, 0.8]], 15, axis=0)
        obs[4:7, 0] = 9.0
        obs[8:10, 0] = -5.0
        asym = np.full(15, 7.0)
        asym[4:7] = np.nan
        asym[8:] = np.nan
        uv = np.zeros((15, 2, 2))
        uv[4:7, 1] = np.nan
        uv[8:10, 0] = np.nan
        uv[10:, 1] = np.nan
        result = gaze.fuse_mono(obs, np.repeat(3, 15), uv, asym, [(0, 10), (10, 15)])
        np.testing.assert_allclose(result[:, 0], 2.0, atol=0.001)


if __name__ == "__main__":
    unittest.main()
