"""Local component checks. These tests neither download nor import external wheels."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("landmark_prepare", HERE / "prepare.py")
components = module_from_spec(spec)
spec.loader.exec_module(components)


class LandmarkPreparation(unittest.TestCase):
    def test_pinned_inputs_and_outputs(self):
        rows = json.loads((HERE / "recipe.json").read_text("utf8"))
        self.assertEqual(set(rows), set(components.ARCHIVES))
        for name, entries in rows.items():
            self.assertEqual(len(entries), len(set(entry[0] for entry in entries)), name)
            for entry in entries:
                self.assertFalse(Path(entry[0]).is_absolute())
                self.assertNotIn("..", Path(entry[0]).parts)
                if entry[1] == "file":
                    self.assertTrue((HERE / entry[2]).is_file())
                else:
                    self.assertIn(entry[1], components.DOWNLOADS)

    def test_wrong_existing_file_is_left_alone(self):
        with (
            TemporaryDirectory() as folder,
            patch("urllib.request.urlopen", side_effect=AssertionError("network")),
        ):
            root = Path(folder).resolve()
            archive = root / "detail_mp.zip"
            archive.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                components.prepare(root, offline=True)
            self.assertEqual(archive.read_bytes(), b"keep")

    def test_missing_offline_input_never_downloads(self):
        with (
            TemporaryDirectory() as folder,
            patch("urllib.request.urlopen", side_effect=AssertionError("network")),
        ):
            root = Path(folder).resolve()
            with self.assertRaises(ValueError):
                components.prepare(root, offline=True, inputs=root)
            self.assertFalse(list(root.glob("*.zip")))

    def test_malformed_source_is_rejected_before_extraction(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = components.DOWNLOADS["mp"][0].rsplit("/", 1)[1]
            (root / name).write_bytes(b"wrong wheel")
            with self.assertRaises(ValueError):
                components.fetch("mp", root, offline=True)
            self.assertEqual((root / name).read_bytes(), b"wrong wheel")
