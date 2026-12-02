"""Source lineage for new and archived Navigate campaigns."""
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from impls.runtime.sources import ogpc_root
from impls.legacy.utils.supervision_sources import freeze_stage, round4_planner, verify_snapshot


class SupervisionSourceTests(unittest.TestCase):
    def test_old_stage_without_source_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / 'label_source_manifest.json'
            with ZipFile(ogpc_root() / 'vendor/navigate/supervision_source_witnesses.zip') as archive:
                manifest.write_bytes(archive.read('manifests/label_source_manifest.json'))
            self.assertIn('historical', verify_snapshot(root/'label_source', manifest))
            self.assertEqual(Path(round4_planner(root).__file__).resolve(),
                             ogpc_root()/'vendor/navigate/round4_planner.py')
            manifest.write_text(manifest.read_text().replace('360b16f7', 'deadbeef'))
            with self.assertRaises(ValueError):
                verify_snapshot(root/'label_source', manifest)
            with self.assertRaises(ValueError):
                round4_planner(root)

    def test_new_detached_snapshot_matches_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'label_source'
            freeze_stage(source, ['vendor/navigate/round4_planner.py'])
            self.assertIn('checkout', verify_snapshot(source, Path(tmp)/'label_source_manifest.json'))
            self.assertTrue(Path(round4_planner(tmp).__file__).resolve().is_relative_to(ogpc_root()))
