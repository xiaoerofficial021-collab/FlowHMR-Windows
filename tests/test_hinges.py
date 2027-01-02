"""Synthetic regression tests for the two distal hinges, runnable in the portable app."""

import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from flowhmr.utils.finger_hinges import constrain_fingers


def fixture(n=7):
    rest = np.zeros((52, 3))
    for side, sign in enumerate([1, -1]):
        wrist = np.array([sign * 1.0, 0.0, 0.0])
        rest[20 + side] = wrist
        for d, offset in enumerate([0.022, 0.0, -0.04, -0.02, 0.04]):
            j = 22 + side * 15 + d * 3
            for k in range(3):
                rest[j + k] = wrist + [sign * (0.1 + k * 0.034), 0.0, offset]
    raw = np.tile(np.eye(3)[:, :2].reshape(-1), (n, 52, 1)).astype(np.float32)
    return raw, rest


def put(raw, j, b=0.0, s=0.0, r=0.0, f=slice(None)):
    # Local frame u along the proximal shaft, v into the palm, h=u x v.
    a = 1 if j < 37 else -1
    basis = np.diag([a, -1.0, -a])
    m = (
        basis
        @ Rotation.from_euler(
            "ZYX", np.stack(np.broadcast_arrays(b, -np.asarray(s), r), axis=-1), degrees=True
        ).as_matrix()
        @ basis.T
    )
    raw[f, j] = m[..., :2].reshape(*m.shape[:-2], 6)


def read(raw, j):
    sign = 1 if j < 37 else -1
    basis = np.diag([sign, -1.0, -sign])
    cols = raw[:, j].reshape(-1, 3, 2)
    m = np.stack([cols[..., 0], cols[..., 1], np.cross(cols[..., 0], cols[..., 1])], axis=-1)
    return Rotation.from_matrix(basis @ m @ basis.T).as_euler("ZYX", degrees=True) * np.array([1, -1, 1])


class Rig:
    def __init__(self, rest):
        self.rest = rest

    def compute_j_shaped(self, shape):
        return self.rest[None]


def out(raw):
    return dict(
        rot6d=raw[None], shapes=np.ones((1, 16)), trans=np.zeros((1, len(raw), 3)), local_joints_positions=1
    )


def run(raw, rest, **kwargs):
    y, stats = constrain_fingers(out(raw), Rig(rest), **kwargs)
    return y["rot6d"][0], stats


class HingeTests(unittest.TestCase):
    def test_two_lateral_kinks(self):
        raw, rest = fixture()
        for j in (23, 24, 38, 39, 26, 27, 32, 33, 44, 45, 47, 48):
            put(raw, j, 41, (-1) ** j * 17, (-1) ** j * 30)
        clean, report = run(raw, rest)
        for j in (23, 24, 38, 39, 26, 27, 32, 33, 44, 45, 47, 48):
            b, l, t = read(clean, j).T
            self.assertLess(abs(l).max(), 1.0)
            self.assertLess(abs(t).max(), 2.1)
            np.testing.assert_allclose(b, 41, atol=1e-4)
        self.assertEqual(report["status"], "applied")

    def test_real_curl_and_fast_open(self):
        raw, rest = fixture()
        for j in (23, 24, 38, 39):
            put(raw, j, [4, 7, 18, 74, 68, 4, 17])
        clean, _ = run(raw, rest)
        np.testing.assert_array_equal(raw, clean)

    def test_double_backbend(self):
        raw, rest = fixture()
        put(raw, 23, 5, 7, 21)
        put(raw, 24, -22, 9, -17)
        fixed, _ = run(raw, rest)
        self.assertGreater(read(fixed, 24)[0, 0], -2.1)
        self.assertAlmostEqual(read(fixed, 23)[0, 0], 5, places=4)

    def test_knuckle_spread_wrist_thumb_and_body(self):
        raw, rest = fixture()
        for j in range(52):
            put(raw, j, -17, 19, -14)
        original = raw.copy()
        clean, _ = run(raw, rest)
        changed = set(np.where(np.any(clean != original, axis=(0, 2)))[0])
        self.assertEqual(changed, {j + k for j in (22, 25, 28, 31, 37, 40, 43, 46) for k in (1, 2)})
        np.testing.assert_array_equal(raw, original)

    def test_missing_and_invalid_pose_kept(self):
        raw, rest = fixture()
        put(raw, 23, 30, 15, 21)
        raw[3, 23] = 0
        mask = np.arange(7) != 2
        clean, _ = run(raw, rest, visible=mask)
        np.testing.assert_array_equal(raw[2:4], clean[2:4])
        self.assertLess(abs(read(clean[:2], 23)[0, 1]), 1.0)

    def test_degenerate_hand_or_digit(self):
        raw, rest = fixture()
        put(raw, 23, 42, 11, 19)
        put(raw, 38, 35, -16, 22)
        rest[23] = rest[22]
        clean, r = run(raw, rest)
        np.testing.assert_array_equal(raw[:, :37], clean[:, :37])
        self.assertLess(abs(read(clean, 38)[0, 1]), 1)
        self.assertGreater(r["skipped"], 0)

    def test_switches(self):
        raw, rest = fixture()
        put(raw, 23, -24, 12, 17)
        fixed, _ = run(raw, rest, side=False)
        np.testing.assert_allclose(read(fixed, 23)[0, 1:], [12, 17], atol=1e-4)
        fixed, _ = run(raw, rest, flex=False)
        self.assertAlmostEqual(read(fixed, 23)[0, 0], -24, places=4)
        fixed, _ = run(raw, rest, enabled=False)
        np.testing.assert_array_equal(fixed, raw)
        fixed, _ = run(raw, rest, flex=False, side=False)
        np.testing.assert_array_equal(fixed, raw)

    def test_independent_and_idempotent(self):
        raw, rest = fixture()
        put(raw, 23, 36, 16, 21, f=4)
        put(raw, 24, 37, -13, 7, f=4)
        first, _ = run(raw, rest)
        second, _ = run(first, rest)
        np.testing.assert_allclose(first, second, atol=2e-6)
        np.testing.assert_array_equal(first[:4], raw[:4])
        np.testing.assert_array_equal(first[5:], raw[5:])

    def test_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        raw, rest = fixture()
        put(raw, 23, 35, 11, 22)
        expect, _ = run(raw, rest)
        model = Rig(torch.tensor(rest.copy()))
        model.j_template = model.rest
        payload = {k: torch.as_tensor(v) for k, v in out(raw.copy()).items()}
        fixed, report = constrain_fingers(payload, model, visible=torch.ones(len(raw), dtype=torch.bool))
        self.assertNotIn("local_joints_positions", fixed)
        torch.testing.assert_close(torch.tensor(expect), fixed["rot6d"][0])
        torch.testing.assert_close(torch.tensor(raw), payload["rot6d"][0])
        torch.testing.assert_close(fixed["body_rot6d"], fixed["rot6d"][:, :, 1:])
        self.assertIs(fixed["trans"], payload["trans"])


if __name__ == "__main__":
    unittest.main()
