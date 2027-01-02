"""Public synthetic tests. Run in the FlowHMR Python environment."""

import sys, struct, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
if not all(
    (HERE.parents[1] / "flowhmr/utils" / name).is_file() for name in ("fine_hands.py", "detail_guide.py")
):
    raise unittest.SkipTest("The video-guided tests require fine_hands.py and detail_guide.py.")
sys.path.insert(0, str(HERE))
from refit import read_vmd, encode, alignment, refit, bounded_delta, write_copy, get_proxy, LINEAR
from detail_guide import all_bends
from fine_hands import supported_observations, guide_ends, END, fuse_views


def synthetic():
    n = 121
    t = np.arange(n)
    dense = {}
    rng = np.random.default_rng(315)
    for s, side in enumerate("左右"):
        for f in ("食指", "中指", "无名指", "小指"):
            curl = np.interp(t, t[::8], rng.uniform(4, 84, 16))
            for j, w in enumerate([0.7, 1.0, 0.5]):
                r = np.zeros((n, 3))
                r[:, 2] = curl * w * (2 * s - 1)
                dense[side, f + str(j + 1)] = r
    p = get_proxy(dense, n)
    a = np.pad(p + 16, ((4, 0), (0, 0), (0, 0)), constant_values=np.nan)
    tip = np.pad(a * 0.6, ((0, 0), (0, 0), (0, 1)), constant_values=np.nan)
    return (
        n,
        dense,
        dict(
            ts=np.arange(n + 4) / 30,
            angles=a,
            confidence=np.ones_like(a),
            distal=tip,
            distal_confidence=np.ones_like(tip),
            scenes=np.array([], int),
        ),
    )


def fixture(nonlinear=False):
    records = []
    for k in [0, 15, 30]:
        for name in ["頭", "右腕", "左人指２", "左中指２", "左薬指２", "左小指２", "右人指２", "右中指２"]:
            q = Rotation.from_euler("z", k * 2, degrees=True).as_quat()
            ctrl = (b"\1" + LINEAR[1:]) if nonlinear else LINEAR
            records.append(
                struct.pack("<15sI7f", name.encode("cp932"), k, k, 0.1, 0.2, *q) + ctrl + bytes(48)
            )
    return (
        struct.pack("<30s20sI", b"Vocaloid Motion Data 0002", b"FlowHMR", len(records))
        + b"".join(records)
        + bytes(20)
    )


class RefitTest(unittest.TestCase):
    def test_hole_cut_and_spike(self):
        a = np.array([6, 7, 66, 7, 7, 98, 98, 80, 82, 85.0])
        w = np.ones(10)
        w[6:8] = 0
        b, c = supported_observations(a, w, [(0, 5)])
        self.assertTrue(np.isnan(b[[2, 5, 6, 7]]).all())
        self.assertTrue((c[[0, 1, 3, 4, 8, 9]] == 1).all())
        _, w = supported_observations(np.ones(3), np.ones(3), [(0, 1)])
        self.assertEqual(w[0], 0)

    def test_velocity_and_edges(self):
        a = np.tile([99, -100.0], 12)
        w = np.ones(24)
        w[8:14] = 0
        d = bounded_delta(a, w, [6, 8], 3.0)
        self.assertTrue((abs(np.diff(d)) <= 3.01).all())
        self.assertFalse(d[8:14].any())

    def test_pair_and_refit(self):
        n, d, o = synthetic()
        o["confidence"][44:55] = 0
        r, stats = refit(d, n, o)
        self.assertEqual(stats["offset"], 4)
        self.assertIn(("右", "小指3"), r)
        for k, v in r.items():
            np.testing.assert_array_equal(v[40:51], d[k][40:51])
            self.assertTrue(np.isfinite(v).all())
            self.assertLessEqual(abs(v - d[k]).max(), 32.01)
        self.assertFalse(any(k[1].startswith("拇指") for k in r))

    def test_unrelated(self):
        n, d, o = synthetic()
        np.random.default_rng(12).shuffle(o["angles"])
        with self.assertRaises(ValueError):
            alignment(get_proxy(d, n), o)

    def test_ambiguous_constant_or_wrong_side(self):
        n, d, o = synthetic()
        o["angles"] = o["angles"][:, ::-1]
        with self.assertRaises(ValueError):
            refit(d, n, o)
        o["angles"][:] = 30
        with self.assertRaises(ValueError):
            refit(d, n, o)

    def test_sparse_preservation(self):
        with tempfile.TemporaryDirectory() as x:
            path = Path(x) / "test motion.vmd"
            p = fixture()
            path.write_bytes(p)
            b, d, index, n = read_vmd(path)
            k = ("左", "食指2")
            q = d[k].copy()
            q[14, 2] += 25
            out = encode(b, index, {k: q})
            one = write_copy(path, out)
            two = write_copy(path, out)
            self.assertNotEqual(one, two)
            self.assertEqual(path.read_bytes(), p)
            raw, y, positions, num = read_vmd(one)
            self.assertEqual(num, n)
            self.assertEqual(raw[-20:], p[-20:])
            self.assertEqual(len(raw) - len(p), 28 * 111)
            for key, v in d.items():
                np.testing.assert_allclose(y[key], q if k == key else v, atol=1e-5)
            o = positions[k][1][14]
            self.assertAlmostEqual(struct.unpack_from("<f", raw, o + 19)[0], 14)
            self.assertEqual(raw[54 : 54 + 222], p[54 : 54 + 222])

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as x:
            path = Path(x) / "test.vmd"
            for data in (fixture(True), fixture()[:700], fixture().replace(b"FlowHMR", b"badtest")):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    read_vmd(path)

    def test_tip_order(self):
        p = np.zeros((21, 3))
        for k, a in zip((6, 10, 14, 18, 2), (8, 22, 39, 62, 85)):
            p[k + 1, 0] = 1
            p[k + 2] = [1 + np.cos(np.radians(a)), np.sin(np.radians(a)), 0]
        np.testing.assert_allclose(all_bends(p)[4:], [8, 22, 39, 62, 85], atol=1.0e-5)

    def test_tip_gate(self):
        for k, j in enumerate(END):
            views = np.tile(np.eye(3), (3, 1, 15, 1, 1))
            for i, v in enumerate([49, 50, 24 if k == 4 else 8]):
                views[i, 0, j] = Rotation.from_euler("z", v, degrees=True).as_matrix()
            r, q = fuse_views(views)
            mid = np.ones((1, 4)) * 15
            end = np.full((1, 5), np.nan)
            end[0, k] = 24 if k == 4 else 7
            out, _ = guide_ends(views, r, q, mid, np.ones_like(mid), end, np.ones_like(end))
            diff = (Rotation.from_matrix(out[0]) * Rotation.from_matrix(r[0]).inv()).magnitude()
            self.assertEqual((diff > 1.0e-8).sum(), 1)
            self.assertTrue(0 < np.rad2deg(diff[j]) <= (8.01 if k == 4 else 17.01))
            ident, _ = guide_ends(views, r, q, mid, np.ones_like(mid), end, np.zeros_like(end))
            np.testing.assert_array_equal(r, ident)


if __name__ == "__main__":
    unittest.main()
