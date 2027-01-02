"""Behavior of the two independent 30 Hz deformation tracks."""

import unittest
import numpy as np
from flowhmr.utils import face_signal30 as fs


class ExpressionMotion(unittest.TestCase):
    def setUp(self):
        self.n = 42
        self.raw = np.zeros((self.n, len(fs.NAMES)))
        self.aux = np.full((self.n, 5), np.nan)
        self.q = np.ones((self.n, 2))
        self.method = np.ones((self.n, 2), int)

    def solve(self, cuts=None):
        result = fs.filter_tracks(self.raw, self.aux, self.q, self.method, cuts or [(0, self.n)])
        self.assertEqual(result.shape, self.raw.shape)
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result >= 0).all() and (result <= 1).all())
        return {k: result[:, j] for j, k in enumerate(fs.NAMES)}

    def set(self, key, v):
        self.raw[:, fs.NAMES.index(key)] = v

    def test_disjoint_and_no_gaze(self):
        self.assertEqual(
            set(fs.LIDS), {f"eye{s}{d}" for s in ("Blink", "Squint", "Wide") for d in ("Left", "Right")}
        )
        self.assertEqual(len(fs.FACE), 37)
        self.assertFalse(set(fs.LIDS) & set(fs.FACE))
        self.assertTrue(all(not n.startswith("eye") for n in fs.FACE))
        self.assertEqual(set(fs.NAMES), set(fs.LIDS + fs.FACE))

    def test_real_short_blink_wink_and_wide_are_not_smoothed_away(self):
        self.aux[:, :2] = 0.32
        self.aux[7:9, 0] = 0.025
        self.aux[18:20, :2] = 0.026
        self.aux[24:27] = [0.43, 0.43, np.nan, np.nan, np.nan]
        self.set("eyeWideLeft", np.where((np.arange(self.n) > 22) & (np.arange(self.n) < 28), 0.92, 0.02))
        y = self.solve()
        self.assertGreater(y["eyeBlinkLeft"][7], 0.83)
        self.assertLess(y["eyeBlinkRight"][7], 0.04)
        self.assertGreater(y["eyeBlinkRight"][19], 0.87)
        self.assertLess(y["eyeBlinkLeft"][22], 0.08)
        self.assertGreater(y["eyeWideLeft"][25], 0.69)
        self.assertTrue(all(not y[k].any() for k in fs.FACE))

    def test_gap_return_and_hard_cut(self):
        self.set("eyeBlinkLeft", 1.0)
        self.set("jawOpen", 0.7)
        self.q[5:7] = 0
        self.q[12:31] = 0
        self.raw[31:] = 0
        y = self.solve([(0, 29), (31, 42)])
        self.assertGreater(y["eyeBlinkLeft"][6], 0.92)
        self.assertGreater(y["jawOpen"][6], 0.50)
        self.assertFalse(y["jawOpen"][24:].any())
        self.assertFalse(y["eyeBlinkLeft"][24:].any())
        self.raw[:] = 0
        self.q[:] = 1
        self.raw[:15, fs.NAMES.index("eyeBlinkLeft")] = 1.0
        y = self.solve([(0, 15), (15, 42)])
        self.assertGreater(y["eyeBlinkLeft"][14], 0.96)
        self.assertEqual(y["eyeBlinkLeft"][15], 0)

    def test_measured_mouth_and_smile_brow_calibration(self):
        self.aux[0:9, 2:] = [0.012, 0.64, 0.028]
        self.aux[9:20, 2:] = [0.27, 0.77, 0.139]
        self.aux[20:32, 2:] = [0.09, 0.55, 0.027]
        self.aux[32:, 2:] = [0.025, 0.63, -0.09]
        self.set("mouthPucker", np.where(np.arange(self.n) < 30, 0.8, 0.0))
        self.set("browInnerUp", np.where((np.arange(self.n) >= 11) & (np.arange(self.n) <= 19), 0.97, 0.71))
        y = self.solve()
        self.assertLess(y["jawOpen"][5], 0.03)
        self.assertGreater(y["jawOpen"][13], 0.52)
        self.assertGreater(y["mouthSmileLeft"][15], 0.32)
        self.assertGreater(y["mouthFrownLeft"][35], 0.25)
        self.assertGreater(y["mouthPucker"][25], y["mouthPucker"][14] + 0.25)
        self.assertLess(y["browInnerUp"][5], 0.24)
        self.assertGreater(y["browInnerUp"][15] - y["browInnerUp"][5], 0.2)
        self.assertTrue(all(not y[k].any() for k in fs.LIDS))

    def test_disjoint_validity_no_opening_on_spurious_sample(self):
        self.set("eyeBlinkRight", 0.84)
        self.set("eyeWideRight", 1.0)
        self.set("jawOpen", 0.91)
        self.q[:, 0] = 0
        self.q[13, 0] = 0.21
        self.q[20:, 0] = 0.8
        self.q[20:, 1] = 0
        self.raw[30, 0] = float("nan")
        y = self.solve()
        self.assertEqual(y["eyeBlinkRight"][13], 0)
        self.assertLess(y["eyeWideRight"][36], 0.055)
        self.assertGreater(y["jawOpen"][5], 0.7)
        self.assertLess(y["jawOpen"][36], 0.01)

    def test_squint_and_expressive_brow_do_not_cross_talk(self):
        self.set("eyeSquintLeft", 0.75)
        self.set("browDownRight", 0.81)
        self.set("cheekPuff", 0.8)
        y = self.solve()
        self.assertGreater(y["eyeSquintLeft"][8], 0.42)
        self.assertGreater(y["browDownRight"][8], 0.45)
        self.assertGreater(y["cheekPuff"][8], 0.45)
        self.assertFalse(y["eyeBlinkRight"].any())
        self.assertFalse(y["jawOpen"].any())

    def test_classifier_first_appearing_one_frame_cannot_pop_wide(self):
        self.method[:] = 2
        self.method[14] = 3
        self.q[14, :] = 0.64
        self.raw[14, fs.NAMES.index("eyeWideLeft")] = 0.85
        self.raw[14, fs.NAMES.index("browInnerUp")] = 0.64
        self.raw[14, fs.NAMES.index("jawOpen")] = 0.51
        self.raw[23, fs.NAMES.index("eyeBlinkLeft")] = 1.0
        self.raw[28:32, fs.NAMES.index("jawOpen")] = 0.84
        y = self.solve()
        self.assertLess(y["eyeWideLeft"][14], 0.1)
        self.assertLess(y["browInnerUp"][14], 0.11)
        self.assertLess(y["jawOpen"][14], 0.10)
        self.assertGreater(y["eyeBlinkLeft"][23], 0.77)
        self.assertGreater(y["jawOpen"][29], 0.69)

    def test_lids_starting_a_double_blink_follow_together_not_a_false_wink(self):
        self.raw[12:14, 0] = 0.59
        self.raw[14:18, :2] = 1.0
        self.raw[18:19, 0] = 0.47
        self.method[:, 0] = 2
        y = self.solve()
        self.assertLess(abs(y["eyeBlinkLeft"][13] - y["eyeBlinkRight"][13]), 0.25)
        self.assertLess(abs(y["eyeBlinkLeft"][18] - y["eyeBlinkRight"][18]), 0.25)


if __name__ == "__main__":
    unittest.main()
