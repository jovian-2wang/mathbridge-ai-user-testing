from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "scripts" / "build_assessment_item_index_sql.py"
MIGRATION = ROOT / "supabase" / "migrations" / "20260814_unified_assessment_item_runtime.sql"


class AssessmentItemPipelineTests(unittest.TestCase):
    def test_migration_requires_reviewed_graph_before_promotion(self) -> None:
        sql = MIGRATION.read_text(encoding="utf-8")
        for fragment in (
            "create table if not exists public.curriculum_source_items",
            "curriculum_promote_indexed_item",
            "teacher_review_status <> 'approved'",
            "curriculum_runtime_source_tasks",
            "curriculum_unified_question_bank",
        ):
            self.assertIn(fragment, sql)

    def test_index_builder_never_enables_runtime(self) -> None:
        source_text = "1 A release item with enough text to be a source excerpt."
        item = {
            "source_item_id": "STAAR.G6.2024.ITEM.01",
            "source_id": "G6_R093",
            "source_locator": {"page_start": 3, "page_end": 3, "item_number": "1"},
            "item_payload": {"title": "Released assessment item 1", "source_text": source_text},
            "content_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            source = path / "items.json"
            output = path / "items.sql"
            source.write_text(json.dumps({"items": [item]}), encoding="utf-8")
            subprocess.run([sys.executable, str(BUILD), "--input", str(source), "--out", str(output)], check=True)
            sql = output.read_text(encoding="utf-8")
        self.assertIn("'extracted'", sql)
        self.assertIn("'pending'", sql)
        self.assertNotIn("runtime_enabled", sql)

    def test_registered_source_indexer_does_not_publish_or_map_items(self) -> None:
        source = (ROOT / "scripts" / "index_registered_staar_sources.py").read_text(encoding="utf-8")
        self.assertIn("_item_candidates", source)
        self.assertIn("staff mapping and teacher approval", source)
        self.assertNotIn("curriculum_promote_indexed_item(", source)


if __name__ == "__main__":
    unittest.main()
