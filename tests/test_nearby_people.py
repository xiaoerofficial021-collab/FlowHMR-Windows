"""Properties of actual person recovery and mask calibration using numeric trajectories."""

from pathlib import Path
import sys
from unittest.mock import patch
import unittest
import numpy as np
from flowhmr.utils.nearby_people33 import NearbyPeople, separate_scale, first_scale
from flowhmr.utils.runtime_video_processing import TrackingResult, TrackInfo
from flowhmr.utils.sam2_crossing_inputs import choose_anchor_frame


class Controls(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((320, 440, 3), np.uint8)
        self.frame[:, 174:] = 210
        self.a = np.array([80, 30, 220, 290, 0.93], dtype=np.float32)
        self.b = np.array([133, 26, 273, 286, 0.91], dtype=np.float32)
        self.c = np.array([285, 20, 420, 305, 0.92], dtype=np.float32)

    def track(self, tid, start, end, box):
        return TrackInfo(
            tid,
            np.arange(start, end),
            np.tile(box[:4], (end - start, 1)),
            end - start,
            float((box[2] - box[0]) * (box[3] - box[1])),
        )

    def resolve(self, frames, initial, shots):
        p = NearbyPeople(20)
        for base, extra in frames:
            p.observe(self.frame, base, extra)
        r = TrackingResult(initial, len(frames) + 20, 440, 320, (20, 19 + len(frames)), shots)
        p.resolve(r, lambda: None)
        return r.tracks

    def test_cut_keeps_independent_actor_before_pair(self):
        tracks = self.resolve(
            [([self.c], [])] * 20 + [([self.a], [self.a, self.b])] * 32,
            [self.track(4, 20, 40, self.c), self.track(5, 40, 72, self.a)],
            ((20, 40), (40, 72)),
        )
        self.assertEqual(
            sorted((int(t.frames[0]), int(t.frames[-1])) for t in tracks), [(20, 39), (40, 71), (40, 71)]
        )
        self.assertEqual(len({t.track_id for t in tracks}), 3)
        face = next(t for t in tracks if t.track_id == 4)
        np.testing.assert_array_equal(face.bboxes, np.tile(self.c[:4], (20, 1)))

    def test_do_not_bridge_long_outage(self):
        tracks = self.resolve(
            [([self.a], [self.a, self.b])] * 21 + [(None, [])] * 36 + [([self.a], [self.a, self.b])] * 24,
            [self.track(1, 20, 41, self.a), self.track(9, 77, 101, self.a)],
            ((20, 101),),
        )
        self.assertFalse(any(t.frames[0] < 41 and t.frames[-1] >= 77 for t in tracks))
        self.assertEqual(len(tracks), 4)

    def test_solo_gap_with_two_contacts_does_not_drop_the_returning_actor(self):
        rows = [([self.a, self.b], [])] * 20 + [([self.a], [])] * 32 + [([self.a], [self.a, self.b])] * 25
        tracks = self.resolve(
            rows, [self.track(1, 20, 97, self.a), self.track(2, 20, 40, self.b)], ((20, 97),)
        )
        ranges = sorted((int(t.frames[0]), int(t.frames[-1])) for t in tracks)
        self.assertEqual(ranges, [(20, 39), (20, 96), (72, 96)])
        self.assertEqual(len(set(t.track_id for t in tracks)), 3)
        kept = next(t for t in tracks if t.length == 77)
        self.assertEqual(kept.track_id, 1)
        np.testing.assert_array_equal(kept.bboxes, np.tile(self.a[:4], (77, 1)))

    def test_reject_switch_inside_long_solo_gap(self):
        rows = (
            [([self.a], [self.a, self.b])] * 19
            + [([self.a], [])] * 16
            + [([self.c], [])] * 16
            + [([self.a], [self.a, self.b])] * 19
        )
        tracks = self.resolve(
            rows, [self.track(1, 20, 55, self.a), self.track(2, 55, 90, self.c)], ((20, 90),)
        )
        self.assertFalse(any(t.frames[0] < 55 <= t.frames[-1] for t in tracks))

    def test_isolated_spurious_candidate_is_not_a_person(self):
        tracks = self.resolve(
            [([self.a], [self.a, self.b] if i in (0, 17, 34) else []) for i in range(47)],
            [self.track(7, 20, 67, self.a)],
            ((20, 67),),
        )
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 7)

    def test_near_concentric_and_nested_predictions(self):
        for item in (self.a + [4, 1, 4, 1, 0], self.a + [33, 50, -5, -45, 0], self.a + [25, 6, -23, -92, 0]):
            t = self.resolve([([self.a], [self.a, item])] * 24, [self.track(1, 20, 44, self.a)], ((20, 44),))
            self.assertEqual(len(t), 1)

    def test_no_two_subjects_from_one_box(self):
        t = self.resolve([([self.a], [])] * 44, [self.track(1, 20, 64, self.a)], ((20, 64),))
        self.assertEqual(len(t), 1)

    def test_do_not_override_third_person(self):
        tracks = self.resolve(
            [([self.a], [self.a, self.b])] * 18 + [([self.a, self.b, self.c], [])] * 20,
            [self.track(1, 20, 58, self.a), self.track(2, 38, 58, self.b), self.track(3, 38, 58, self.c)],
            ((20, 58),),
        )
        self.assertEqual(len(tracks), 3)
        self.assertEqual(len(next(t for t in tracks if t.track_id == 3).frames), 20)

    def test_one_frame_of_background_noise_does_not_remove_an_entire_duet(self):
        frames = [([self.a], [self.a, self.b])] * 42
        frames[16] = ([self.a, self.b, self.c], [])
        tracks = self.resolve(
            frames, [self.track(1, 20, 62, self.a), self.track(2, 36, 37, self.c)], ((20, 62),)
        )
        lasting = [t for t in tracks if len(t.frames) > 15]
        self.assertEqual(len(lasting), 2)
        self.assertTrue(any(t.track_id == 2 and len(t.frames) == 1 for t in tracks))

    def test_non_person_with_second_class_score_is_not_proposed(self):
        import torch
        from flowhmr.utils.runtime_video_processing import YOLOXHumanDetector

        yolox = Path(__file__).resolve().parents[1] / "third_party/YOLOX"
        with patch.object(sys, "path", [str(yolox), *sys.path]):
            try:
                from yolox.utils import postprocess
            except ModuleNotFoundError as exc:
                if exc.name != "yolox":
                    raise
                self.skipTest("Initialize the YOLOX submodule for the detector integration test.")

        class Predictor:
            def __call__(self, _):
                return torch.tensor(
                    [
                        [
                            [68.0, 60.0, 80.0, 100.0, 0.99, 0.97, 0.01],
                            [95.0, 60.0, 80.0, 100.0, 0.97, 0.78, 0.95],
                        ]
                    ]
                )

        det = object.__new__(YOLOXHumanDetector)
        det.model = Predictor()
        det.preproc = lambda x, *_: (x.transpose(2, 0, 1), None)
        det._postprocess = postprocess
        det.test_size = (320, 440)
        det.device = torch.device("cpu")
        det.num_classes = 2
        extras = []
        normal = det.run_human_detection(self.frame, default_to_full_image=False, nearby=extras)
        self.assertEqual(len(normal), 1)
        self.assertFalse(any(float(row[0]) > 45 for row in extras))

    def test_repeated_same_colour_ambiguous_boxes(self):
        self.frame.fill(119)
        t = self.resolve([([self.a], [self.a, self.b])] * 26, [self.track(1, 20, 46, self.a)], ((20, 46),))
        self.assertEqual(len(t), 1)

    def test_never_backfill_a_long_hidden_prefix(self):
        # Opening and closing isolated positives must not be taken as a stable full scale.
        self.assertIsNone(first_scale(np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1]), np.zeros(11, bool)))
        self.assertEqual(2, first_scale(np.array([0, 0, 1, 0, 1, 1, 0, 0]), np.zeros(8, bool)))

    def test_collision_and_short_visible_arms_not_scale_evidence(self):
        own = np.zeros((320, 440), bool)
        own[30:290, 110:172] = True
        other = np.roll(own, 78, axis=1)
        self.assertTrue(separate_scale(self.a, self.a, own, other, own.sum(), other.sum(), own.sum(), 0.47))
        self.assertFalse(separate_scale(self.a, self.a, own, own, own.sum(), own.sum(), own.sum(), 0.47))
        self.assertFalse(
            separate_scale(self.a, [80, 136, 220, 260], own, other, own.sum(), other.sum(), own.sum(), 0.47)
        )

    def test_picker_uses_real_common_frame_and_order_of_centres(self):
        from flowhmr.utils.nearby_people33 import preview_pair, preview_crop

        def item(start, x, t):
            return {
                "index": x,
                "frames": list(range(start, start + len(t))),
                "boxes": [b[:4].tolist() for b in t],
            }

        same = item(19, 0, [self.b] * 15 + [self.c] * 9)
        left = item(21, 1, [self.a] * 22)
        f, points = preview_pair([same, left])
        self.assertTrue(34 <= f <= 42)
        self.assertEqual([x[1] for x in points], ["right", "left"])
        for i in [0, 1]:
            pic = preview_crop(self.frame, points, i)
            self.assertEqual(pic.shape, (192, 144, 3))
        self.assertFalse(
            np.array_equal(preview_crop(self.frame, points, 0), preview_crop(self.frame, points, 1))
        )

    def test_no_comparison_for_unrelated_tracks(self):
        from flowhmr.utils.nearby_people33 import preview_pair

        def item(i, b, n):
            return {"index": i, "frames": list(range(n, n + 10)), "boxes": [b[:4].tolist()] * 10}

        a = item(0, self.a, 12)
        self.assertIsNone(preview_pair([a]))
        self.assertIsNone(preview_pair([a, item(1, self.b, 62)]))
        self.assertIsNone(preview_pair([a, item(1, self.c, 12)]))
        self.assertIsNone(preview_pair([a, item(1, self.b, 12), item(2, self.c, 12)]))

    def test_anchor_on_clear_pair_before_they_cross(self):
        a = self.track(1, 0, 66, self.a)
        b = self.track(2, 0, 66, self.b)
        b.bboxes[:14] = self.c[:4]
        b.bboxes[-20:] = self.c[:4] + [100, 0, 100, 0]
        self.assertLess(choose_anchor_frame([a, b])[0], 14)

    def test_pair_already_overlapping_prefers_clear_common_frame(self):
        a = self.track(1, 0, 66, self.a)
        b = self.track(2, 0, 66, self.b)
        b.bboxes[14:] = self.c[:4]
        self.assertGreaterEqual(choose_anchor_frame([a, b])[0], 14)


if __name__ == "__main__":
    unittest.main()
