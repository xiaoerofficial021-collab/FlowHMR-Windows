"""Regressions for the post-fusion pass."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation as R
from flowhmr.utils.hand_stability import repair_fingers, repair_native


def rx(x):
    return R.from_euler("x", np.asarray(x), degrees=True).as_matrix()


def fixture(n):
    return dict(
        base=np.tile(np.eye(3)[:, :2].flatten(), (n, 2, 15, 1)).astype("f"),
        rotations=np.tile(np.eye(3), (n, 2, 15, 1, 1)).astype("f"),
        used=np.ones((n, 2), bool),
        strength=10.0,
        preset="auto",
        boxes=np.tile(np.array([[10, 0, 150, 140], [380, 40, 520, 180]], float), (n, 1, 1)),
        guidance=None,
    )


def simulate(data):
    return repair_fingers(**data)[0]


def rotation_degrees(rot):
    return np.rad2deg(np.arctan2(rot[..., 2, 1], rot[..., 1, 1]))


def guide(n):
    return dict(
        angles=np.zeros((n, 2, 4)),
        confidence=np.ones((n, 2, 4)),
        single=np.full((n, 2, 4), np.nan),
        distal_confidence=np.zeros((n, 2, 5)),
    )


class HandRepair(unittest.TestCase):
    def setUp(self):
        self.data = fixture(37)
        self.a = self.data["rotations"]

    def run_one(self):
        return rotation_degrees(simulate(self.data)[:, 1, 1])

    def test_mid_sized_single_rebound(self):
        self.a[19, 1, 1] = rx(16)
        self.assertLess(np.max(abs(self.run_one())), 2.5)

    def test_two_frame_false_fist(self):
        self.a[18:20, 1, 1] = rx([78, 81])
        self.assertLess(np.max(abs(self.run_one())), 4.0)

    def test_wrong_three_frame_bend_despite_consistent_box(self):
        guide0 = guide(len(self.a))
        guide0["angles"][:, :, 0] = 23
        self.data["guidance"] = guide0
        self.a[:, 1, 1] = rx(22)
        self.a[18:21, 1, 1] = rx([80, 79, 65])
        self.assertLess(np.max(abs(self.run_one() - 22)), 9.0)

    def test_agreeing_visual_bend(self):
        g = guide(len(self.a))
        g["angles"][18:20, 1, 0] = [65, 70]
        self.data["guidance"] = g
        self.a[18:20, 1, 1] = rx([68, 72])
        self.assertGreater(min(self.run_one()[18:20]), 60.0)

    def test_real_three_frame_hold(self):
        self.a[17:20, 1, 1] = rx(70)
        y = self.run_one()
        self.assertGreater(min(y[17:20]), 68)
        self.assertLess(max(abs(y[16]), abs(y[20])), 2.0)

    def test_rapid_open_and_close(self):
        original = np.interp(np.arange(len(self.a)), [0, 9, 13, 23, 28, 36], [5, 5, 85, 85, 10, 10])
        self.a[:, 1, 1] = rx(original)
        np.testing.assert_allclose(self.run_one(), original, atol=0.5)

    def test_unconfirmed_finger_tip_step(self):
        g = guide(len(self.a))
        g["distal"] = np.full((len(self.a), 2, 5), 19.0)
        g["distal_confidence"][:] = 0.92
        self.data["guidance"] = g
        self.a[17:23, 1, 2] = rx([46, 44, 36, 25, 18, 11])
        x = rotation_degrees(simulate(self.data)[:, 1, 2])
        self.assertLess(np.max(abs(np.diff(x))), 13.0)

    def test_confirmed_rapid_open(self):
        g = guide(len(self.a))
        g["angles"][:17, 1, 0] = 95.0
        g["angles"][17:, 1, 0] = 14.0
        self.data["guidance"] = g
        self.a[:17, 1, 1] = rx(91)
        self.a[17:, 1, 1] = rx(15)
        self.assertGreater(self.run_one()[16] - self.run_one()[17], 70.0)

    def test_isolated_reacquisition(self):
        self.data["used"][:, 1] = False
        self.data["used"][15:17, 1] = True
        self.a[15:17, 1, 1] = rx(80.0)
        self.assertLess(np.max(abs(self.run_one())), 5.0)

    def test_ambiguous_extremities_of_otherwise_clean_shots(self):
        self.data["ranges"] = [(0, 5), (5, 6), (6, 8), (8, 37)]
        self.a[5:8, 1, 1] = rx(44.0)
        np.testing.assert_allclose(self.run_one()[5:8], 44.0, atol=0.001)

    def test_retains_a_small_gesture(self):
        angles = np.linspace(0.0, 2 * np.pi, len(self.a))
        bend = 25 + 9 * np.cos(angles)
        self.a[:, 1, 1] = rx(bend)
        np.testing.assert_allclose(self.run_one(), bend, atol=0.25)

    def test_long_unseen_hand_with_unstable_crops(self):
        g = guide(len(self.a))
        g["confidence"][4:31, 1] = 0.0
        g["angles"][4:31, 1] = np.nan
        self.data["guidance"] = g
        self.a[5:31, 1] = rx(np.tile([38, 76], 13))[:, None]
        self.data["base"][:, 1] = rx(18)[:, :2].reshape(-1)
        y = self.run_one()
        self.assertLess(np.ptp(y[10:26]), 3.0)
        self.assertLess(abs(np.median(y[10:26]) - 18), 6.0)

    def test_missing_detector_alone_cannot_erase_a_real_pose(self):
        g = guide(len(self.a))
        g["confidence"][:] = 0.0
        g["angles"][:] = np.nan
        self.data["guidance"] = g
        self.a[:, 1, 1] = rx(61)
        np.testing.assert_allclose(self.run_one(), 61, atol=0.002)

    def test_cut_isolation(self):
        self.a[18:, 1, 1] = rx(91)
        self.a[17, 1, 1] = rx(39)
        self.data["ranges"] = [(0, 18), (18, 37)]
        y = self.run_one()
        np.testing.assert_allclose(y[18:], 91, atol=0.002)
        self.a[18:, 1, 1] = rx(-120)
        np.testing.assert_array_equal(self.run_one()[:18], y[:18])

    def test_lost_hand_not_overwritten(self):
        self.a[:, 1, 1] = rx(65)
        self.data["used"][13:20, 1] = False
        self.a[13:20, 1] = np.eye(3)
        self.assertTrue(np.array_equal(simulate(self.data)[13:20, 1], self.a[13:20, 1]))
        self.assertLess(np.max(np.abs(np.diff(self.run_one()))), 24)

    def test_alpha_changes_after_merge(self):
        from flowhmr.utils.fine_hands import in_context

        self.a[:, 1, 1] = rx(72)
        q = np.ones(self.a.shape[:-2])
        q[6:33:2, 1, 1] = 0.48
        fused, used, _ = in_context(
            self.data["base"],
            self.data["boxes"],
            self.a,
            self.data["used"],
            self.data["used"],
            q,
            (640, 480),
            10,
            "auto",
        )
        self.data.update(rotations=fused, used=used)
        self.assertLess(np.max(abs(np.diff(self.run_one()[9:29]))), 4)

    def test_quaternion_antipodes(self):
        self.a[:, 1, 1] = rx(np.linspace(162, 198, len(self.a)))
        self.a[18, 1, 1] = rx(135)
        angle = np.rad2deg(np.unwrap(np.radians(self.run_one())))
        self.assertLess(np.max(abs(np.diff(angle))), 4.0)

    def test_off_is_exact(self):
        self.a[12:14, 1, 1] = rx(80)
        for p, s in [("auto", 0.0), ("off", 30.0)]:
            self.data.update(strength=s, preset=p)
            np.testing.assert_array_equal(simulate(self.data), self.a)

    def test_scalar_and_short_shots(self):
        for n in [0, 1, 2]:
            d = fixture(n)
            np.testing.assert_array_equal(simulate(d), d["rotations"])

    def test_no_bleeding_to_other_side_or_stationary_finger(self):
        self.a[:, 0] = rx(33)
        self.a[:, 1, 8] = rx(17.0)
        self.a[7:9, 1, 1] = rx(84.0)
        snapshot = self.a.copy()
        out = simulate(self.data)
        np.testing.assert_array_equal(self.a, snapshot)
        np.testing.assert_array_equal(out[:, 0], snapshot[:, 0])
        np.testing.assert_array_equal(out[:, 1, 8], snapshot[:, 1, 8])
        self.assertEqual(out.dtype, self.a.dtype)
        np.testing.assert_allclose(np.linalg.det(out), 1.0, atol=2e-6)

    def test_no_drift_across_many_different_poses(self):
        self.a[:, 1, 1] = rx(
            [
                0,
                0,
                0,
                0,
                34,
                35,
                36,
                34,
                35,
                35,
                35,
                35,
                35,
                35,
                35,
                35,
                35,
                35,
                35,
                61,
                63,
                62,
                63,
                61,
                62,
                64,
                62,
                63,
                63,
                62,
                62,
                62,
                62,
                62,
                62,
                62,
                62,
            ]
        )
        y = self.run_one()
        self.assertLess(np.max(abs(y[7:17] - 35)), 2.0)
        self.assertLess(np.max(abs(y[21:] - 62)), 3.0)


class NativeMotion(unittest.TestCase):
    def setUp(self):
        pose = np.tile(np.eye(3)[:, :2].reshape(-1), (1, 25, 52, 1)).astype("f")
        pose[0, 9, 40] = rx(70)[:, :2].reshape(-1)
        pose[0, 9, 21] = rx(70)[:, :2].reshape(-1)
        pose[0, 16:, 24] = rx(60)[:, :2].reshape(-1)
        self.motion = dict(
            rot6d=pose,
            body_rot6d=pose[:, :, 1:],
            trans=np.zeros((1, 25, 3)),
            local_joints_positions=np.ones((1, 25, 52, 3)),
        )

    def call(self, **kwargs):
        return repair_native(self.motion, **dict(dict(strength=10, preset="auto"), **kwargs))[0]

    def test_native_return_only_changes_the_bad_digit(self):
        old = self.motion["rot6d"].copy()
        got = self.call()
        self.assertLess(np.linalg.norm(got["rot6d"][0, 9, 40] - old[0, 8, 40]), 0.05)
        np.testing.assert_array_equal(self.motion["rot6d"], old)
        old[0, 9, 40] = got["rot6d"][0, 9, 40]
        np.testing.assert_array_equal(got["rot6d"], old)
        self.assertNotIn("local_joints_positions", got)
        np.testing.assert_array_equal(got["body_rot6d"], old[:, :, 1:])
        np.testing.assert_array_equal(got["trans"], self.motion["trans"])

    def test_native_visibility_cuts_and_disable(self):
        for args in (
            dict(ranges=[(0, 10), (10, 25)]),
            dict(visible=np.arange(25) != 9),
            dict(visible=np.arange(25) != 10),
            dict(preset="off"),
            dict(strength=0),
        ):
            self.assertIs(self.call(**args), self.motion)

    def test_native_ignores_small_reversals_and_preserves_holds(self):
        pose = self.motion["rot6d"]
        pose[0, 9, 40] = rx(15)[:, :2].reshape(-1)
        pose[0, 3:6, 45] = rx(86)[:, :2].reshape(-1)
        self.assertIs(self.call(), self.motion)

    def test_native_degenerate_joint_cannot_derail_the_track(self):
        self.motion["rot6d"][0, 3, 25] = 0.0
        got = self.call()
        np.testing.assert_array_equal(got["rot6d"][0, 3, 25], np.zeros(6))
        np.testing.assert_allclose(got["rot6d"][0, 9, 40], got["rot6d"][0, 8, 40], atol=1e-6)

    def test_native_input_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        self.motion = {k: torch.from_numpy(v) for k, v in self.motion.items()}
        old = self.motion["rot6d"].clone()
        got = self.call(visible=torch.ones(25, dtype=torch.bool))
        torch.testing.assert_close(old, self.motion["rot6d"])
        old[0, 9, 40] = old[0, 8, 40]
        torch.testing.assert_close(got["rot6d"], old)


if __name__ == "__main__":
    unittest.main()
