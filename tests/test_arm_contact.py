"""Numerical arm constraints. No avatars, video files or model weights."""

from importlib.util import find_spec
import unittest
import numpy as np

if find_spec("flowhmr.utils.pose_math28") is None or find_spec("flowhmr.multishot.shot_map28") is None:
    raise unittest.SkipTest("The source-space solver uses the shared pose and shot modules.")
from flowhmr.utils import contact32 as contact


def pose():
    frames = np.zeros((1, 52, 3))
    for side, sign in enumerate((-1, 1)):
        frames[:, 16 + side] = [sign * 0.20, 0.60, 0]
        frames[:, 18 + side] = [sign * 0.21, 0.37, 0.10]
        frames[:, 20 + side] = [sign * 0.05, 0.51, 0.22]
        frames[:, 22 + 15 * side : 37 + 15 * side] = frames[:, 20 + side : 21 + side]
    return frames


class ContactTests(unittest.TestCase):
    def test_disabled_is_an_exact_noop(self):
        motion = {"poses": pose()}
        result, report, ref = contact.finish32(
            None, None, motion, None, {"contact32": False}, None, None, 0, None, []
        )
        self.assertIs(result, motion)
        self.assertEqual(report["status"], "disabled")
        self.assertIsNone(ref)

    def test_projected_crossing_is_not_a_3d_collision(self):
        frames = pose()
        self.assertGreater(contact._clearance(frames)[0], 0)
        frames[:, 20:22] = frames[:, [21, 20]]
        self.assertLess(contact._clearance(frames)[0], 0)
        frames[:, [17, 19, 21], 2] += 0.12
        frames[:, 37:, 2] += 0.12
        self.assertGreater(contact._clearance(frames)[0], 0)

    def test_trial_preserves_arm_lengths_and_does_not_curl_fingers(self):
        source = pose()
        rays = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]])
        changed, valid = contact._predict(source, rays, np.array([0.008]))
        self.assertTrue(valid.all())
        for s in (0, 1):
            for start in (16 + s, 18 + s):

                def length(x):
                    return np.linalg.norm(x[:, start] - x[:, start + 2], axis=1)

                np.testing.assert_allclose(length(source), length(changed), atol=1e-8)
            f = slice(22 + 15 * s, 37 + 15 * s)
            w = slice(20 + s, 21 + s)
            np.testing.assert_allclose(source[:, f] - source[:, w], changed[:, f] - changed[:, w], atol=1e-9)

    def test_contact_envelope_is_bounded_and_does_not_cross_a_cut(self):
        shifts = np.zeros((36, 2))
        shifts[11:18] = [0.04, 0.08]
        held = np.zeros(36, bool)
        held[13:16] = True
        out = contact._envelope(shifts, [(0, 18), (18, 36)], held)
        self.assertGreater(out.max(), 0)
        self.assertLessEqual(np.max(abs(out)), 0.0325)
        np.testing.assert_array_equal(out[13:16], np.repeat(out[12], 3))
        np.testing.assert_array_equal(out[18:], 0.0)
