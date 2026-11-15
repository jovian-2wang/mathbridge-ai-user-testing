import json
import unittest
from unittest.mock import Mock, patch

from ai import instructional_support_repository as repo


def sample(grade):
    return dict(reference_id='sample_'+grade, grade=grade, definition='A test concept.',
                source={'printed_pages':[1], 'storage_path':'private-path'},
                match_patterns=['test concept'], formula='a=b')


class FormulaCatalogTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.multiple(repo, _private_index=(), _next_attempt=0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_grade_isolated_and_cached(self):
        refs = [sample(g) for g in ['4','5','6']]
        client = Mock()
        download = client.return_value.storage.from_.return_value.download
        download.return_value = json.dumps(dict(schema_version=2, references=refs)).encode()
        with patch.object(repo, '_client', client):
            for grade in ['4','5','6']:
                rows = repo.textbook_hint_references('test concept', grade)
                self.assertEqual([r['reference_id'] for r in rows], ['sample_'+grade])
                self.assertNotIn('storage_path', rows[0]['source'])
            self.assertFalse(repo.textbook_hint_references('unrelated', '4'))
            download.assert_called_once()

    def test_transient_failure_uses_baseline_then_recovers(self):
        client = Mock()
        client.return_value.storage.from_.return_value.download.side_effect = [
            ConnectionError(), json.dumps(dict(schema_version=2,references=[sample('5')])).encode()]
        with patch.object(repo, '_client', client), patch.object(repo,'monotonic',return_value=10) as now:
            self.assertTrue(repo.textbook_hint_references('triangle area', '6'))
            self.assertFalse(repo.textbook_hint_references('test concept', '5'))
            self.assertEqual(client.call_count, 1)
            now.return_value = 311
            self.assertEqual(repo.textbook_hint_references('test concept','5')[0]['reference_id'], 'sample_5')
