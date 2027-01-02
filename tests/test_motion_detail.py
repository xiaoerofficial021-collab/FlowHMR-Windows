"""Offline numerical regressions for 2.8. No local user data needed."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from flowhmr.utils import motion_detail28 as m, finger_fit28 as fit


def fixture(n=32):
    # Equal mirrored reference chains with a palm, thumb, two forearms and 16 hinges.
    rest = np.zeros((52, 3), float)
    rest[12] = [0, 1.43, 0]
    rest[15] = [0, 1.58, 0.05]
    for k, sign in enumerate([1, -1]):
        w = 20 + k
        rest[w] = [sign * 0.69, 1.30, 0]
        rest[w - 2] = [sign * 0.42, 1.30, 0]
        for d, z in enumerate([0.022, 0, -0.044, -0.022]):
            j = 22 + 15 * k + 3 * d
            for i, x in enumerate([0.107, 0.144, 0.169]):
                rest[j + i] = rest[w] + [sign * x, 0, z]
        j = 34 + 15 * k
        for i in range(3):
            rest[j + i] = rest[w] + [sign * (0.04 + 0.023 * i), -0.018, 0.028 + 0.021 * i]
    motion = dict(
        poses=np.zeros((n, 52, 3), dtype=np.float32),
        trans=np.zeros((n, 3), dtype="f"),
        betas=np.zeros((1, 16), dtype="f"),
    )
    ev = dict(
        visible=np.ones(n, bool),
        valid=np.ones((n, 2), bool),
        measured=np.ones((n, 2), bool),
        reliability=np.ones((n, 2)),
        boxes=np.tile([[15, 15, 95, 95], [235, 15, 315, 95]], (n, 1, 1)),
        hw=np.array([360, 360]),
    )
    return motion, rest, ev


def rx(x):
    return Rot.from_euler("x", x, degrees=True).as_matrix()


def rz(x):
    return Rot.from_euler("z", x, degrees=True).as_matrix()


def rotations(p):
    return Rot.from_rotvec(p["poses"].reshape(-1, 3)).as_matrix().reshape(-1, 52, 3, 3)


def angles(p, j):
    return np.degrees(np.linalg.norm(p["poses"][:, j], axis=-1))


def run(data, rest, ev, enable, ranges=None):
    options = {k: k in enable for k in m.SWITCHES}
    return m.refine(data, rest, ev, ranges or [(0, len(data["poses"]))], options)


class Tracking(unittest.TestCase):
    def test_swap_only_with_bilateral_evidence(self):
        p, r, e = fixture()
        b = e["boxes"].astype(float)
        n = len(b)
        xyz = np.ones((n, 70, 3))
        xyz[:, :, 1] = 55
        xyz[:, 42:63, 0] = 55
        xyz[:, 21:42, 0] = 275
        b[8:12] = b[8:12, ::-1].copy()
        repaired, det = m.track_hands(b, [(0, n)], e["visible"], (xyz, np.eye(3)))
        np.testing.assert_array_equal(repaired, e["boxes"])
        np.testing.assert_array_equal(np.flatnonzero(det), [8, 9, 10, 11])
        self.assertNotEqual(b[9, 0, 0], repaired[9, 0, 0])

    def test_natural_crossing_and_missing(self):
        _, _, e = fixture()
        b = e["boxes"].astype(float)
        n = len(b)
        d = np.linspace(0, 226, n)
        b[:, 0, ::2] += d[:, None]
        b[:, 1, ::2] -= d[:, None]
        xyz = np.ones((n, 70, 3))
        xyz[:, :, 1] = 55
        xyz[:, 42:63, 0] = 55 + d[:, None]
        xyz[:, 21:42, 0] = 275 - d[:, None]
        b[2, 0] = np.nan
        got, f = m.track_hands(b, [(0, n)], e["visible"], (xyz, np.eye(3)))
        np.testing.assert_equal(got, b)
        self.assertFalse(f.any())

    def test_interpolate_one_side(self):
        p, r, e = fixture()
        e["valid"][8:13, 0] = False
        e["measured"][8:13, 0] = False
        p["poses"][:, 23, 2] = np.deg2rad(-30.0)
        p["poses"][8:13, 23, 2] = -1.7
        original = p["poses"].copy()
        fixed, log = run(p, r, e, {"gesture_guard"})
        np.testing.assert_allclose(angles(fixed, 23)[8:13], 30.0, atol=0.01)
        np.testing.assert_array_equal(p["poses"], original)
        np.testing.assert_array_equal(fixed["poses"][:, 37:], original[:, 37:])

    def test_no_bridge_over_edit(self):
        p, r, e = fixture()
        e["valid"][10:14, 0] = False
        e["measured"][10:14, 0] = False
        p["poses"][12:, 23, 2] = np.deg2rad(-82.0)
        fixed, _ = run(p, r, e, {"gesture_guard"}, [(0, 12), (12, 32)])
        np.testing.assert_array_equal(fixed["poses"], p["poses"])

    def test_fast_intended_press_kept(self):
        p, r, e = fixture()
        p["poses"][14:18, 38, 2] = np.deg2rad(79.0)
        p["poses"][8, 38, 2] = np.deg2rad(45.0)
        fixed, _ = run(p, r, e, {"gesture_guard"})
        np.testing.assert_array_equal(p["poses"], fixed["poses"])

    def test_protected_gap(self):
        p, r, e = fixture()
        e["visible"][4:22] = False
        p["poses"][4:22, 23, 2] = -0.52
        p["poses"][4:22, 20, 0] = 1.2
        fixed, _ = run(p, r, e, set(m.SWITCHES), [(0, 4), (22, 32)])
        np.testing.assert_array_equal(fixed["poses"][4:22], p["poses"][4:22])

    def test_off(self):
        p, r, e = fixture()
        p["poses"][:] = np.random.default_rng(8).normal(size=p["poses"].shape) * 0.6
        fixed, _ = run(p, r, e, set())
        np.testing.assert_array_equal(p["poses"], fixed["poses"])

    def test_velocity_aware_reentry(self):
        p, r, e = fixture()
        p["poses"][14:, 23, 2] = np.deg2rad(-72.0)
        e["valid"][10:14, 0] = False
        fixed, _ = run(p, r, e, {"gesture_guard"})
        self.assertLess(abs(np.diff(angles(fixed, 23))).max(), 22.0)
        self.assertAlmostEqual(angles(fixed, 23)[18], 72.0, places=3)

    def test_no_stride_alias(self):
        p, r, e = fixture()
        e["measured"][1::2] = False
        p["poses"][:, 24, 2] = np.linspace(0, -1.2, 32)
        f, _ = run(p, r, e, {"gesture_guard"})
        np.testing.assert_array_equal(p["poses"], f["poses"])


class HeadWrist(unittest.TestCase):
    def test_forearm_twist_preserves_hand(self):
        p, r, e = fixture()
        p["poses"][:, 18, 2] = -0.7
        p["poses"][:, 20, 0] = np.deg2rad(71)
        result, _ = run(p, r, e, {"wrist_balance"})
        a, b = rotations(p), rotations(result)
        self.assertLess(angles(result, 20).max(), 62.0)
        np.testing.assert_allclose(a[:, 18] @ a[:, 20], b[:, 18] @ b[:, 20], atol=2.0e-6)
        np.testing.assert_allclose(a[:, 18] @ (r[20] - r[18]), b[:, 18] @ (r[20] - r[18]), atol=1e-6)

    def test_flip_and_sustained_turn(self):
        p, r, e = fixture()
        p["poses"][11, 21, 2] = np.deg2rad(122)
        p["poses"][16:, 21, 2] = np.deg2rad(58)
        result, _ = run(p, r, e, {"wrist_balance"})
        self.assertLess(angles(result, 21)[11], 8)
        self.assertGreater(angles(result, 21)[16], 55)

    def test_neck_transfer_preserves_static_world_orientation(self):
        p, r, e = fixture()
        p["poses"][:, 15, 1] = np.deg2rad(53)
        fixed, _ = run(p, r, e, {"head_balance"})
        a, b = rotations(p), rotations(fixed)
        self.assertGreater(angles(fixed, 12).min(), 4.0)
        np.testing.assert_allclose(a[:, 12] @ a[:, 15], b[:, 12] @ b[:, 15], atol=1e-6)

    def test_accent_and_spike(self):
        p, r, e = fixture()
        p["poses"][:, 15, 1] = np.deg2rad(np.r_[np.full(13, 3.0), np.full(19, 43.0)])
        p["poses"][6, 15, 1] = -1.8
        out, _ = run(p, r, e, {"head_balance"})
        z = rotations(out)
        angle = Rot.from_matrix(z[:, 12] @ z[:, 15]).as_rotvec(degrees=True)[:, 1]
        self.assertLess(abs(angle[6] - 3), 5.0)
        self.assertGreater(angle[13], 38.0)

    def test_rapid_whole_head_turn_not_wrapped(self):
        p, r, e = fixture()
        p["poses"][:, 0, 1] = np.deg2rad(np.linspace(164, 193, 32))
        p["poses"][:, 15, 1] = 0.25
        out, _ = run(p, r, e, {"head_balance"})
        np.testing.assert_equal(out["poses"][:, 0], p["poses"][:, 0])
        self.assertLess(abs(np.diff(out["poses"][:, 12, 1])).max(), 1.0e-4)

    def test_subframe_no_crash(self):
        for n in (1, 2, 3, 8):
            p, r, e = fixture(n)
            fixed, log = run(p, r, e, set(m.SWITCHES))
            self.assertTrue(np.isfinite(fixed["poses"]).all())
            self.assertEqual(fixed["poses"].shape, p["poses"].shape)


class Anatomy(unittest.TestCase):
    def test_discordant_tip_follows_parent(self):
        p, r, e = fixture()
        p["poses"][:, 23, 2] = -1.68
        p["poses"][:, 24, 2] = -0.015
        p["poses"][:, 38, 2] = 0.75
        p["poses"][:, 39, 2] = 0.48
        out, _ = run(p, r, e, {"finger_art"})
        self.assertGreater(angles(out, 24).min(), 8.0)
        np.testing.assert_array_equal(out["poses"][:, 38:40], p["poses"][:, 38:40])

    def test_thumb_opposition_and_ip(self):
        p, r, e = fixture()
        p["poses"][:, 34, 0] = 0.45
        p["poses"][:, 36, 2] = 2.15
        out, _ = run(p, r, e, {"finger_art"})
        self.assertLess(angles(out, 36).max(), 100.0)
        np.testing.assert_array_equal(out["poses"][:, 34], p["poses"][:, 34])

    def test_adjacent_crossing(self):
        p, r, e = fixture()
        p["poses"][:, 22, 1] = 0.21
        p["poses"][:, 25, 1] = -0.20
        out, _ = run(p, r, e, {"finger_art"})
        old = fit.collisions(rotations(p), r, 0)[0]
        new = fit.collisions(rotations(out), r, 0)[0]
        self.assertGreater(old.sum(), 0.0)
        self.assertLess(new.sum(), old.sum() * 0.7)

    def test_relax_unseen_only(self):
        p, r, e = fixture(60)
        e["valid"][8:49, 0] = False
        e["measured"][8:49, 0] = False
        out, _ = run(p, r, e, {"finger_art"})
        self.assertGreater(angles(out, 23)[28], 4.0)
        np.testing.assert_array_equal(out["poses"][:, 37:], p["poses"][:, 37:])
        np.testing.assert_array_equal(p["poses"][:6], out["poses"][:6])


if __name__ == "__main__":
    unittest.main()
