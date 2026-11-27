"""Artificial asset fixtures validate the preflight, not any model."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import preflight


class PreflightTests(unittest.TestCase):
    """Validate tool behavior with isolated, artificial fixtures."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)

    def config(self, model_type='qwen3_5'):
        (self.root / 'config.json').write_text(json.dumps({'model_type': model_type}))

    def test_config_without_weights_is_not_complete(self):
        self.config()
        result = preflight.inspect_assets(self.root, 'qwen3_5')
        self.assertTrue(result['identity_matches'])
        self.assertFalse(result['weights_present'])

    def test_similarly_named_model_is_rejected(self):
        self.config('qwen3')
        self.assertFalse(preflight.inspect_assets(self.root, 'qwen3_5')['identity_matches'])

    def test_absent_directory_is_reported(self):
        result = preflight.inspect_assets(self.root / 'absent', 'qwen3_5')
        self.assertFalse(result['config_present'])
        self.assertFalse(result['weights_present'])

    def test_partial_weight_shards_are_rejected(self):
        self.config()
        (self.root / 'part1.safetensors').write_bytes(b'fixture, not weights')
        (self.root / 'model.safetensors.index.json').write_text(json.dumps(
            {'weight_map': {'a': 'part1.safetensors', 'b': 'part2.safetensors'}}))
        result = preflight.inspect_assets(self.root, 'qwen3_5')
        self.assertEqual(result['missing_shards'], ['part2.safetensors'])
        self.assertFalse(result['weights_present'])

    def test_inventory_hash_changes_on_mutation(self):
        self.config()
        before = preflight.inspect_assets(self.root, 'qwen3_5')['config_sha256']
        self.config('qwen3')
        self.assertNotEqual(before, preflight.inspect_assets(self.root, 'qwen3_5')['config_sha256'])

    def test_git_identifier_is_exact_and_revision_pinned(self):
        """Match whole identifiers in pinned UTF-8 and UTF-16 repository files."""
        def git(*args):
            return subprocess.check_output(['git', '-C', str(self.root), *args],
                                           stderr=subprocess.STDOUT, text=True).strip()
        git('init')
        folder = self.root / 'mindformers' / 'models'
        folder.mkdir(parents=True)
        (folder / 'model.py').write_text('model_type = "qwen3"\n')
        git('add', '.')
        git('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-m', 'fixture')
        result = preflight.scan_revision(self.root, 'HEAD', ['qwen3_5'])
        self.assertFalse(result['candidate_found'])
        self.assertEqual(len(result['commit']), 40)
        self.assertTrue(preflight.scan_revision(self.root, 'HEAD', ['qwen3'])['candidate_found'])
        (folder / 'model.py').write_text('model_type = "qwen3_5"\n', encoding='utf-16')
        git('add', '.')
        git('-c', 'user.name=fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-m', 'utf16 fixture')
        result = preflight.scan_revision(self.root, 'HEAD', ['qwen3_5'])
        self.assertTrue(result['candidate_found'])
        self.assertEqual(result['unreadable'], [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
