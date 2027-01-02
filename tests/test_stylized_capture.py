import unittest
import numpy as np
from types import SimpleNamespace
from flowhmr.utils import style_input28 as m


class Detector:
    def __init__(self, boxes=None):
        self.calls = 0
        self.boxes = boxes

    def run_human_detection(self, img, **kw):
        self.calls += 1
        return self.boxes


class Styles(unittest.TestCase):
    def test_range(self):
        self.assertEqual(m.area("[0.15,0.2,0.8,0.9]"), [0.15, 0.2, 0.8, 0.9])
        self.assertIsNone(m.area(""))
        for x in (
            [-1, 0, 0.6, 0.9],
            [0, 0, 1, 1.1],
            [0, 0, 0.05, 1],
            [0, "nan", 0.8, 1],
            "none",
            {},
            [1, 2],
            "[]",
        ):
            with self.subTest(x=x), self.assertRaises(ValueError):
                m.area(x)

    def test_flat_background_with_no_neural_track(self):
        rgb = np.full((240, 320, 3), 222, np.uint8)
        rgb[35:219, 105:207] = 40
        d = Detector()
        r = m.detect(d, rgb, "anime", None, 0.3)
        self.assertEqual(r.shape, (1, 5))
        self.assertTrue(80 < r[0, 0] < 112 and r[0, 1] < 36 and r[0, 2] > 205 and r[0, 3] > 216)
        self.assertGreaterEqual(d.calls, 2)

    def test_blank_and_hud(self):
        f = np.full((180, 320, 3), 220, np.uint8)
        f[5:12, 12:82] = 20
        self.assertIsNone(m.detect(Detector(), f, "anime", None, 0.3))

    def test_crop_coordinates(self):
        f = np.zeros((240, 400, 3), np.uint8)
        d = Detector(np.array([[10, 10, 106, 153, 0.8]], np.float32))
        a = m.detect(d, f, "game", [0.2, 0.1, 0.7, 0.8], 0.3)
        self.assertEqual(d.calls, 1)
        self.assertLess(abs(a[0, 0] - 90.0), 6)
        self.assertLess(abs(a[0, 1] - 34.0), 9)
        self.assertLess(abs(a[0, 2] - 186.0), 7)
        self.assertLess(abs(a[0, 3] - 177.0), 8)

    def test_roi_is_last_resort(self):
        f = np.zeros((320, 400, 3), np.uint8)
        f[90:150, 175:280, :] = 75
        a = m.detect(Detector(), f, "game", [0.25, 0.1, 0.75, 0.9], 0.3)
        np.testing.assert_allclose(a[0, :4], [100, 32, 300, 288])

    def test_decoded_held_frames(self):
        from unittest.mock import patch

        # A mock decoder makes the held-frame test reproducible without source footage.
        boxes = np.tile([4, 4, 124, 156], (78, 1))
        rng = np.random.default_rng(17)
        data = rng.integers(0, 255, (78, 160, 128, 3), dtype=np.uint8)
        for step in [3, 1]:
            with patch("cv2.VideoCapture") as cap:
                cap.return_value.read.side_effect = [(True, data[k // step]) for k in range(78)]
                held = m.hold_mask("test", 0, boxes)
            np.testing.assert_array_equal(held, np.arange(78) % step != 0)

    def test_exposure_seams(self):
        p = np.zeros((12, 52, 3), dtype="f")
        p[:, 0, 0] = np.arange(12) * 0.01
        orig = p.copy()
        trans = np.zeros((12, 3), dtype="f")
        trans[:, 0] = np.arange(12) * 0.003
        m0 = {"poses": p, "trans": trans, "Rh": p[:, 0].copy()}
        held = np.array([0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1], bool)
        out = m.freeze(m0, held, [(0, 4), (4, 12)])
        np.testing.assert_array_equal(out["poses"][0], out["poses"][2])
        self.assertNotEqual(out["poses"][3, 0, 0], out["poses"][4, 0, 0])
        np.testing.assert_array_equal(p, orig)
        np.testing.assert_array_equal(out["Rh"], out["poses"][:, 0])

    def test_detector_configuration_is_local_to_the_job(self):
        detector = Detector(np.array([[3, 5, 46, 69, 0.92]], dtype=np.float32))
        processor = SimpleNamespace(detector=detector)
        filtered = m.processor_for_style(processor, "game", [0.2, 0.2, 0.9, 0.9])
        self.assertIs(m.processor_for_style(processor, "live", None), processor)
        self.assertIsNot(filtered.detector, detector)
        image = np.zeros((150, 200, 3), dtype=np.uint8)
        out = filtered.detector.run_human_detection(image, nms_thr=0.3)
        # The game preset pads the box symmetrically. Its centre is translated, not scaled.
        np.testing.assert_allclose((out[0, :2] + out[0, 2:4]) * 0.5, [64.5, 67.0])
        self.assertTrue(np.all(out[0, 2:4] - out[0, :2] > [43, 64]))
        np.testing.assert_allclose(detector.run_human_detection(image)[0, :4], [3, 5, 46, 69])

    def test_alternative_tracks_use_source_coordinates(self):
        class Pair(Detector):
            def run_human_detection(self, image, **params):
                params["nearby"].extend([[6, 6, 58, 85, 0.95], [32, 6, 84, 85, 0.91]])
                return np.array([[6, 6, 58, 85, 0.95]])

        processor = SimpleNamespace(detector=Pair())
        style = m.processor_for_style(processor, "anime", [0.1, 0.2, 0.8, 0.9])
        extra = []
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        style.detector.run_human_detection(frame, nearby=extra)
        # Both auxiliary boxes are padded before translating out of the ROI.
        xy = np.asarray(extra)[:, :4]
        np.testing.assert_allclose((xy[:, :2] + xy[:, 2:]) * 0.5, [[52.0, 85.5], [78.0, 85.5]])
        self.assertTrue(np.all(xy[:, 2:] - xy[:, :2] > [52, 79]))


class CaptureSettingsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from importlib.util import spec_from_file_location, module_from_spec
        from pathlib import Path

        spec = spec_from_file_location(
            "flowhmr_capture_settings", Path(__file__).resolve().parents[1] / "tools/web/server.py"
        )
        cls.server = module_from_spec(spec)
        spec.loader.exec_module(cls.server)

    def test_original_defaults_are_conservative(self):
        params = self.server.parse_params({})
        self.assertEqual(params["capture_style"], "live")
        self.assertIsNone(params["capture_area"])
        for key in ("contact32", "hamer", "rom_wrist", "auto_camera_export"):
            self.assertFalse(params[key], key)

    def test_upload_and_rerun(self):
        params = self.server.parse_params(
            {
                "capture_style": "game",
                "capture_area": "[0,0.1,1,0.75]",
                "hamer": "true",
                "rom_side": "0",
                "contact32": "true",
                "image_fit31": "false",
            }
        )
        self.assertEqual(params["capture_area"], [0, 0.1, 1, 0.75])
        self.assertFalse(params["rom_side"])
        self.assertTrue(params["rom_wrist"])
        self.assertTrue(params["contact32"])
        self.assertFalse(params["image_fit31"])
        rerun = self.server.parse_params({"capture_style": "live", "contact32": False}, base=params)
        self.assertIsNone(rerun["capture_area"])
        self.assertFalse(rerun["contact32"])
        self.assertEqual(params["capture_style"], "game")

    def test_malformed_areas_do_not_enable_a_crop(self):
        for bad in ([False, 0, 1, 1], [0, 1, 1, 0], [0, 0, 1, 1.01], [0, 0, 1, float("nan")], "[0,1]"):
            with self.subTest(bad=bad), self.assertRaises(self.server.UserMessage):
                self.server.parse_params({"capture_style": "anime", "capture_area": bad})
        with self.assertRaises(self.server.UserMessage):
            self.server.parse_params({"capture_style": "unknown"})
