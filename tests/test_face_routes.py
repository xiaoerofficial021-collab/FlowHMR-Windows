"""The three facial controls must be independent and local to the desktop."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import unittest
from unittest.mock import patch

spec = spec_from_file_location("web_facial_test", Path(__file__).resolve().parents[1] / "tools/web/server.py")
server = module_from_spec(spec)
spec.loader.exec_module(server)


class FacialRoutes(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        self.eye = "/api/jobs/sample/eye-track29"
        self.face = "/api/jobs/sample/face-tracks30"

    def test_opt_in(self):
        keys = ["eye_tracking", "eyelid_tracking", "expression_tracking"]
        defaults = server.default_params()
        for key in keys:
            self.assertIs(defaults[key], False)
            values = server.parse_params({key: True})
            self.assertEqual([k for k in keys if values[k]], [key])

    def test_cross_site_is_rejected(self):
        for url in (self.eye, self.face):
            self.assertEqual(self.client.get(url, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
            self.assertEqual(
                self.client.post(url, json={}, headers={"Origin": "https://example.invalid"}).status_code, 403
            )

    def test_strict_boolean_switches(self):
        for url, payload in (
            (self.eye, {"enabled": 1}),
            (self.eye, {"enabled": True, "unknown": False}),
            (self.face, {"expression_tracking": "on"}),
            (self.face, {"eye_tracking": True}),
            (self.face, {}),
        ):
            self.assertEqual(self.client.post(url, json=payload).status_code, 400)

    def test_independent_channel_updates(self):
        with (
            patch.object(server.FACE30, "request", return_value={"ok": True}) as face,
            patch.object(server.EYES29, "request", return_value={"ok": True}) as eye,
        ):
            response = self.client.post(self.face, json={"expression_tracking": False})
            face.assert_called_once_with("sample", {"expression_tracking": False})
            self.assertIn("no-store", response.headers["Cache-Control"])
            eye.assert_not_called()
            response = self.client.post(self.eye, json={"enabled": True})
            eye.assert_called_once_with("sample", True)
            self.assertEqual(response.status_code, 200)
