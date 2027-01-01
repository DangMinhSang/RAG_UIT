import json
import re
import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.build_index import load_index_chunks, to_index_records
from data_pipeline.chunking import ChunkingConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
MOCK_FILE = REPO_ROOT / "data" / "mock_chunks.jsonl"

REQUIRED_FIELDS = {
    "chunk_id",
    "text",
    "status",
    "published_date",
    "title",
    "source_name",
    "source_type",
    "source_url",
    "authority_level",
    "effective_year",
}
FORUM_REQUIRED_FIELDS = {"author_name", "author_role"}
FORUM_SOURCE = "forum.uit.edu.vn"


def run_check_ignore(path):
    return subprocess.run(
        ["git", "check-ignore", "-q", path],
        cwd=REPO_ROOT,
        capture_output=True,
    ).returncode


def load_records():
    records = []
    with MOCK_FILE.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                raise AssertionError(f"blank line at {line_number}")
            records.append(json.loads(line))
    return records


class MockChunksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records()

    def test_file_has_exactly_six_unique_records(self):
        self.assertEqual(len(self.records), 6)
        chunk_ids = [record["chunk_id"] for record in self.records]
        self.assertTrue(all(isinstance(cid, str) and cid for cid in chunk_ids))
        self.assertEqual(len(set(chunk_ids)), 6)

    def test_records_are_flat_with_required_fields(self):
        for record in self.records:
            self.assertIsInstance(record, dict)
            self.assertTrue(REQUIRED_FIELDS.issubset(record.keys()))
            for value in record.values():
                self.assertNotIsInstance(value, (dict, list))

    def test_texts_are_non_empty_vietnamese(self):
        for record in self.records:
            text = record["text"]
            self.assertIsInstance(text, str)
            self.assertTrue(text.strip())
            self.assertRegex(text, r"[ăâđêôơư]|[àáảãạ]|[\u1EA0-\u1EF9]")

    def test_dates_and_years(self):
        for record in self.records:
            self.assertRegex(record["published_date"], r"^\d{4}-\d{2}-\d{2}$")
            parsed = date.fromisoformat(record["published_date"])
            self.assertEqual(parsed.year, record["effective_year"])

    def test_statuses_and_authority_values(self):
        statuses = {"active", "archived"}
        authorities = {"high", "medium_high", "medium", "community", "low"}
        for record in self.records:
            self.assertIn(record["status"], statuses)
            self.assertIn(record["authority_level"], authorities)

    def test_required_source_categories_present(self):
        by_type = {}
        for record in self.records:
            by_type.setdefault(record["source_type"], []).append(record)
        for source_type in ("pdf", "facebook", "forum", "blog"):
            self.assertIn(source_type, by_type)
        self.assertEqual(len(by_type["pdf"]), 2)

    def test_pdf_2013_vs_2026(self):
        pdfs = {
            record["chunk_id"]: record
            for record in self.records
            if record["source_type"] == "pdf"
        }
        old = pdfs["mock_pdf_2013"]
        new = pdfs["mock_pdf_2026"]
        self.assertEqual(old["status"], "archived")
        self.assertEqual(old["effective_year"], 2013)
        self.assertEqual(old["published_date"], "2013-09-01")
        self.assertEqual(new["status"], "active")
        self.assertEqual(new["effective_year"], 2026)
        self.assertEqual(new["published_date"], "2026-09-01")
        for record in (old, new):
            self.assertEqual(record["authority_level"], "high")
            self.assertEqual(record["source_name"], "daa.uit.edu.vn")
            self.assertTrue(record["source_url"].startswith("https://daa.uit.edu.vn/"))
            self.assertTrue(record["source_url"].endswith(".pdf"))
        old_text = old["text"].lower()
        new_text = new["text"].lower()
        for keyword in ("quy chế", "tín chỉ", "học phí"):
            self.assertIn(keyword, old_text)
            self.assertIn(keyword, new_text)
        self.assertNotEqual(old_text, new_text)

    def test_facebook_announcement(self):
        records = [
            record
            for record in self.records
            if record["source_type"] == "facebook"
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["authority_level"], "medium")
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["effective_year"], 2026)
        self.assertEqual(record["source_name"], "Trang thông tin UIT")
        self.assertTrue(
            record["source_url"].startswith("https://www.facebook.com/")
        )
        combined = (
            record["title"] + " " + record["text"]
        ).lower()
        self.assertIn("thông báo", combined)
        self.assertIn("chính thức", combined)

    def test_forum_teacher(self):
        records = [
            record
            for record in self.records
            if record["source_type"] == "forum"
            and record.get("author_role") == "giang_vien_can_bo"
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertTrue(FORUM_REQUIRED_FIELDS.issubset(record.keys()))
        self.assertEqual(record["source_name"], FORUM_SOURCE)
        self.assertTrue(
            record["source_url"].startswith("https://forum.uit.edu.vn/")
        )
        self.assertEqual(record["authority_level"], "medium_high")
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["effective_year"], 2026)
        self.assertRegex(record["author_name"], r"[A-Za-z]")
        self.assertNotRegex(record["author_name"], r"^\d+$")
        text = record["text"].lower()
        self.assertTrue("học phí" in text or "tín chỉ" in text)

    def test_forum_student_mssv(self):
        records = [
            record
            for record in self.records
            if record["source_type"] == "forum"
            and record.get("author_role") == "sinh_vien"
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertTrue(FORUM_REQUIRED_FIELDS.issubset(record.keys()))
        self.assertEqual(record["source_name"], FORUM_SOURCE)
        self.assertTrue(
            record["source_url"].startswith("https://forum.uit.edu.vn/")
        )
        self.assertEqual(record["authority_level"], "community")
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["effective_year"], 2026)
        self.assertRegex(record["author_name"], r"^\d{8}$")
        self.assertNotIn("@", record["author_name"])

    def test_blog_reference_guide(self):
        records = [
            record for record in self.records if record["source_type"] == "blog"
        ]
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["authority_level"], "low")
        self.assertEqual(record["status"], "active")
        self.assertEqual(record["effective_year"], 2026)
        self.assertTrue(record["source_url"].startswith("https://example.com/"))
        self.assertNotIn("uit.edu.vn", record["source_url"])

    def test_legacy_bom_fixture_indexes_with_stable_ids_and_clean_metadata(self):
        record = dict(self.records[0], status="current")
        record.pop("published_date")
        record["metadata"] = {"published_date": ""}
        config = ChunkingConfig(chunk_size=80, chunk_overlap=10, min_chunk_chars=20)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.jsonl"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8-sig")
            rows = load_index_chunks(path, chunking_config=config)
            self.assertEqual(rows, load_index_chunks(path, chunking_config=config))
        ids, documents, metadatas = to_index_records(rows)
        self.assertGreater(len(ids), 1)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertTrue(all(20 <= len(text) <= 80 for text in documents))
        self.assertEqual({metadata["status"] for metadata in metadatas}, {"active"})
        self.assertTrue(all("published_date" not in metadata for metadata in metadatas))

    def test_git_check_ignore_behavior(self):
        self.assertNotEqual(run_check_ignore("data/mock_chunks.jsonl"), 0)
        self.assertEqual(run_check_ignore("data/something_else"), 0)


if __name__ == "__main__":
    unittest.main()
