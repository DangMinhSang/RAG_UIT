import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_pipeline.chunking import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CHUNK_CHARS,
    ChunkingConfig,
    load_chunks,
    load_jsonl_records,
    records_to_chunks,
    split_chunk,
    split_text,
)
from shared.schema import Chunk


def assert_full_coverage(test: unittest.TestCase, parts: list[str], text: str) -> None:
    test.assertTrue(parts)
    test.assertEqual(text.find(parts[0]), 0)
    search_from = 0
    prev_end = 0
    for part in parts:
        idx = text.find(part, search_from)
        test.assertNotEqual(idx, -1, msg=f"Chunk not found in text: {part[:30]!r}")
        test.assertLessEqual(idx, prev_end, msg=f"Gap before chunk: {part[:30]!r}")
        search_from = idx + 1
        prev_end = idx + len(part)
    test.assertEqual(prev_end, len(text))


def write_jsonl(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = ChunkingConfig()
        self.assertEqual(config.chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(config.chunk_overlap, DEFAULT_CHUNK_OVERLAP)
        self.assertEqual(config.min_chunk_chars, DEFAULT_MIN_CHUNK_CHARS)
        self.assertEqual(config, ChunkingConfig(800, 100, 40))
        with self.assertRaises(Exception):
            config.chunk_size = 1

    def test_invalid_values_rejected(self):
        for kwargs in (
            {"chunk_size": 0},
            {"chunk_size": -1},
            {"chunk_size": True},
            {"chunk_size": 2.5},
            {"chunk_size": 10, "chunk_overlap": -1},
            {"chunk_size": 10, "chunk_overlap": 10},
            {"chunk_size": 10, "chunk_overlap": 11},
            {"chunk_size": 10, "chunk_overlap": True},
            {"chunk_size": 10, "min_chunk_chars": 0},
            {"chunk_size": 10, "min_chunk_chars": 11},
            {"chunk_size": 10, "min_chunk_chars": "5"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ChunkingConfig(**kwargs)

    def test_edge_valid_values(self):
        ChunkingConfig(chunk_size=1, chunk_overlap=0, min_chunk_chars=1)
        ChunkingConfig(chunk_size=10, chunk_overlap=9, min_chunk_chars=10)


class LoadJsonlTests(unittest.TestCase):
    def test_skips_blank_lines_and_returns_objects(self):
        with TemporaryDirectory() as tmp:
            path = write_jsonl(
                Path(tmp) / "chunks.jsonl",
                [
                    '{"chunk_id": "a", "text": "hello"}',
                    "",
                    "   ",
                    '{"chunk_id": "b", "text": "xin chào"}',
                ],
            )
            records = load_jsonl_records(path)
        self.assertEqual(
            records,
            [{"chunk_id": "a", "text": "hello"}, {"chunk_id": "b", "text": "xin chào"}],
        )

    def test_utf8_vietnamese_round_trip(self):
        with TemporaryDirectory() as tmp:
            path = write_jsonl(
                Path(tmp) / "chunks.jsonl",
                [json.dumps({"chunk_id": "v", "text": "Học phí năm học 2025–2026"}, ensure_ascii=False)],
            )
            records = load_jsonl_records(path)
        self.assertEqual(records[0]["text"], "Học phí năm học 2025–2026")

    def test_utf8_bom_is_accepted(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bom.jsonl"
            path.write_text('{"chunk_id": "v", "text": "Học phí"}\n', encoding="utf-8-sig")
            self.assertEqual(load_jsonl_records(path), [{"chunk_id": "v", "text": "Học phí"}])

    def test_malformed_json_reports_line_number(self):
        with TemporaryDirectory() as tmp:
            path = write_jsonl(Path(tmp) / "bad.jsonl", ['{"a": 1}', "", "{not json"])
            with self.assertRaisesRegex(ValueError, "(?i)line 3"):
                load_jsonl_records(path)

    def test_non_object_line_rejected_with_line_number(self):
        for payload in ("[1, 2]", '"text"', "42", "null"):
            with self.subTest(payload=payload):
                with TemporaryDirectory() as tmp:
                    path = write_jsonl(Path(tmp) / "bad.jsonl", ["", payload])
                    with self.assertRaisesRegex(ValueError, "(?i)line 2"):
                        load_jsonl_records(path)


class RecordsToChunksTests(unittest.TestCase):
    def test_flat_record(self):
        chunks = records_to_chunks(
            [
                {
                    "chunk_id": "c1",
                    "text": "  Nội dung gốc  ",
                    "status": "superseded",
                    "published_date": "2024-01-02",
                    "source_url": "https://uit.edu.vn/a",
                }
            ]
        )
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.chunk_id, "c1")
        self.assertEqual(chunk.text, "  Nội dung gốc  ")
        self.assertEqual(chunk.status, "superseded")
        self.assertEqual(chunk.published_date, "2024-01-02")
        self.assertEqual(chunk.metadata["source_url"], "https://uit.edu.vn/a")
        self.assertEqual(chunk.metadata["status"], "superseded")
        self.assertEqual(chunk.metadata["published_date"], "2024-01-02")
        self.assertNotIn("chunk_id", chunk.metadata)
        self.assertNotIn("text", chunk.metadata)

    def test_nested_record(self):
        chunks = records_to_chunks(
            [
                {
                    "chunk_id": "c2",
                    "text": "Nested",
                    "metadata": {
                        "status": "active",
                        "published_date": "2025-09-01",
                        "source_url": "https://uit.edu.vn/b",
                    },
                }
            ]
        )
        chunk = chunks[0]
        self.assertEqual(chunk.status, "active")
        self.assertEqual(chunk.published_date, "2025-09-01")
        self.assertEqual(chunk.metadata["status"], "active")
        self.assertEqual(chunk.metadata["published_date"], "2025-09-01")
        self.assertEqual(chunk.metadata["source_url"], "https://uit.edu.vn/b")

    def test_restrictive_status_wins_but_top_level_date_takes_precedence(self):
        chunks = records_to_chunks(
            [
                {
                    "chunk_id": "c3",
                    "text": "T",
                    "status": "archived",
                    "published_date": "2023-03-04",
                    "metadata": {"status": "superseded", "published_date": "2000-01-01"},
                    "faculty": "CNTT",
                }
            ]
        )
        chunk = chunks[0]
        self.assertEqual(chunk.status, "superseded")
        self.assertEqual(chunk.published_date, "2023-03-04")
        self.assertEqual(chunk.metadata["status"], "superseded")
        self.assertEqual(chunk.metadata["published_date"], "2023-03-04")
        self.assertEqual(chunk.metadata["faculty"], "CNTT")

    def test_defaults_when_status_and_date_missing(self):
        chunk = records_to_chunks([{"chunk_id": "d", "text": "T"}])[0]
        self.assertEqual(chunk.status, "active")
        self.assertIsNone(chunk.published_date)
        self.assertEqual(chunk.metadata["status"], "active")
        self.assertNotIn("published_date", chunk.metadata)

    def test_non_string_or_null_published_date_becomes_none(self):
        for value in (None, 20250101, ["2025-01-01"]):
            with self.subTest(value=value):
                chunk = records_to_chunks(
                    [{"chunk_id": "d", "text": "T", "published_date": value}]
                )[0]
                self.assertIsNone(chunk.published_date)
                self.assertNotIn("published_date", chunk.metadata)

    def test_legacy_status_normalized_at_either_level(self):
        for fields, expected in (
            ({"status": "current", "metadata": {"status": "archived"}}, "archived"),
            ({"metadata": {"status": " Current "}}, "active"),
        ):
            with self.subTest(fields=fields):
                chunk = records_to_chunks([{"chunk_id": "e", "text": "T", **fields}])[0]
                self.assertEqual(chunk.status, expected)
                self.assertEqual(chunk.metadata["status"], expected)

    def test_default_active_does_not_override_nested_superseded(self):
        chunk = records_to_chunks([
            {"chunk_id": "e", "text": "T", "status": "active", "metadata": {"status": "superseded"}}
        ])[0]
        self.assertEqual(chunk.status, "superseded")
        self.assertEqual(chunk.metadata["status"], "superseded")

    def test_invalid_status_diagnostics_omit_source_data(self):
        record_id = "private-record-id"
        for bad in ("private-status-value", 123):
            for field, fields in (
                ("status", {"status": bad}),
                ("metadata.status", {"status": "archived", "metadata": {"status": bad}}),
            ):
                with self.subTest(field=field, received=type(bad)):
                    with self.assertRaises(ValueError) as caught:
                        records_to_chunks([{"chunk_id": record_id, "text": "T", **fields}])
                    message = str(caught.exception)
                    self.assertIn(f"Record 0: {field}", message)
                    self.assertIn(type(bad).__name__, message)
                    self.assertNotIn(record_id, message)
                    self.assertNotIn(str(bad), message)

    def test_blank_nested_date_does_not_leak(self):
        for blank in ("", " \t"):
            with self.subTest(blank=blank):
                chunk = records_to_chunks([
                    {"chunk_id": "e", "text": "T", "metadata": {"published_date": blank}}
                ])[0]
                self.assertIsNone(chunk.published_date)
                self.assertIsNone(chunk.metadata.get("published_date"))

    def test_preserves_order(self):
        chunks = records_to_chunks(
            [{"chunk_id": f"c{i}", "text": f"t{i}"} for i in (3, 1, 2)]
        )
        self.assertEqual([c.chunk_id for c in chunks], ["c3", "c1", "c2"])

    def test_invalid_records_rejected(self):
        cases = [
            {"text": "no id"},
            {"chunk_id": "", "text": "empty id"},
            {"chunk_id": "  ", "text": "blank id"},
            {"chunk_id": 5, "text": "non-string id"},
            {"chunk_id": "x"},
            {"chunk_id": "x", "text": "   "},
            {"chunk_id": "x", "text": 123},
            {"chunk_id": "x", "text": "T", "metadata": "not a dict"},
            {"chunk_id": "x", "text": "T", "metadata": ["not", "a", "dict"]},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    records_to_chunks([record])

    def test_duplicate_chunk_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "dup"):
            records_to_chunks(
                [
                    {"chunk_id": "dup", "text": "one"},
                    {"chunk_id": "other", "text": "two"},
                    {"chunk_id": "dup", "text": "three"},
                ]
            )


class SplitTextTests(unittest.TestCase):
    def test_empty_and_whitespace(self):
        config = ChunkingConfig()
        self.assertEqual(split_text("", config), [])
        self.assertEqual(split_text("   \n\t  ", config), [])

    def test_short_text_single_stripped_chunk(self):
        config = ChunkingConfig(chunk_size=50, chunk_overlap=10, min_chunk_chars=5)
        self.assertEqual(split_text("  short text \n", config), ["short text"])

    def test_exact_size_not_split(self):
        config = ChunkingConfig(chunk_size=10, chunk_overlap=5, min_chunk_chars=1)
        text = "a" * 10
        self.assertEqual(split_text(text, config), [text])

    def test_crlf_normalized(self):
        config = ChunkingConfig(chunk_size=200)
        self.assertEqual(split_text("line1\r\nline2\rline3", config), ["line1\nline2\nline3"])

    def test_paragraph_boundary_preferred(self):
        config = ChunkingConfig(chunk_size=60, chunk_overlap=10, min_chunk_chars=10)
        first = "Paragraph one is here." + " " * 0
        second = "Paragraph two continues with more words."
        text = first + "\n\n" + second
        parts = split_text(text, config)
        self.assertGreater(len(parts), 1)
        self.assertEqual(parts[0], first)
        for part in parts:
            self.assertTrue(part)
            self.assertLessEqual(len(part), config.chunk_size)

    def test_sentence_boundary_preferred(self):
        config = ChunkingConfig(chunk_size=50, chunk_overlap=10, min_chunk_chars=10)
        text = "First sentence is short. Second sentence is also short. Third one."
        parts = split_text(text, config)
        self.assertGreater(len(parts), 1)
        self.assertTrue(parts[0].endswith("."))
        for part in parts:
            self.assertLessEqual(len(part), config.chunk_size)

    def test_overlap_and_coverage_long_text(self):
        config = ChunkingConfig(chunk_size=80, chunk_overlap=20, min_chunk_chars=10)
        words = [f"word{i}" for i in range(200)]
        text = " ".join(words)
        parts = split_text(text, config)
        self.assertGreater(len(parts), 2)
        for part in parts:
            self.assertTrue(part.strip())
            self.assertLessEqual(len(part), config.chunk_size)
            self.assertGreaterEqual(len(part), config.min_chunk_chars)
        for prev, nxt in zip(parts, parts[1:]):
            overlap = 0
            for size in range(min(len(prev), len(nxt)), 0, -1):
                if prev.endswith(nxt[:size]):
                    overlap = size
                    break
            self.assertGreater(overlap, 0, msg=f"no overlap between {prev!r} and {nxt!r}")
        assert_full_coverage(self, parts, text)

    def test_no_whitespace_text_respects_size_and_covers(self):
        config = ChunkingConfig(chunk_size=25, chunk_overlap=5, min_chunk_chars=10)
        text = "".join(chr(ord("a") + i % 26) for i in range(103))
        parts = split_text(text, config)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertTrue(0 < len(part) <= config.chunk_size)
        self.assertEqual(parts[0], text[:25])
        self.assertEqual(parts[-1][-5:], text[-5:])
        assert_full_coverage(self, parts, text)

    def test_tiny_tail_avoided(self):
        config = ChunkingConfig(chunk_size=50, chunk_overlap=0, min_chunk_chars=20)
        text = "x" * 45 + " " + "y" * 7
        parts = split_text(text, config)
        self.assertTrue(all(len(part) >= config.min_chunk_chars for part in parts))
        self.assertTrue(all(len(part) <= config.chunk_size for part in parts))
        self.assertEqual("".join(parts), text)
        assert_full_coverage(self, parts, text)

    def test_newline_boundary_does_not_make_tiny_chunks(self):
        config = ChunkingConfig(chunk_size=10, chunk_overlap=1, min_chunk_chars=5)
        text = "a\nbcdefghijklmnop"
        parts = split_text(text, config)
        self.assertTrue(all(5 <= len(part) <= 10 for part in parts), parts)
        assert_full_coverage(self, parts, text)

    def test_tail_cut_accounts_for_whitespace_that_will_be_trimmed(self):
        config = ChunkingConfig(chunk_size=14, chunk_overlap=0, min_chunk_chars=8)
        text = "abcdefghij   klmnopq"
        parts = split_text(text, config)
        self.assertTrue(all(8 <= len(part) <= 14 for part in parts), parts)
        assert_full_coverage(self, parts, text)

    def test_short_tail_can_borrow_context_if_needed(self):
        config = ChunkingConfig(chunk_size=10, chunk_overlap=0, min_chunk_chars=8)
        text = "abcdefghijkl"
        parts = split_text(text, config)
        self.assertTrue(all(8 <= len(part) <= 10 for part in parts), parts)
        assert_full_coverage(self, parts, text)

    def test_isolated_text_is_not_lost_when_minimum_is_impossible(self):
        config = ChunkingConfig(chunk_size=8, chunk_overlap=2, min_chunk_chars=5)
        self.assertEqual(split_text("a" + "\n" * 16 + "b", config), ["a", "b"])

    def test_tail_merged_when_it_fits(self):
        config = ChunkingConfig(chunk_size=60, chunk_overlap=0, min_chunk_chars=20)
        text = "x" * 50 + " " + "y" * 5
        parts = split_text(text, config)
        self.assertTrue(all(len(part) >= config.min_chunk_chars for part in parts))
        assert_full_coverage(self, parts, text)

    def test_vietnamese_unicode_splitting(self):
        config = ChunkingConfig(chunk_size=90, chunk_overlap=15, min_chunk_chars=10)
        sentence = "Học phí năm học 2025–2026 được công bố trên cổng thông tin UIT. "
        text = (sentence * 8).strip()
        parts = split_text(text, config)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertTrue(0 < len(part) <= config.chunk_size)
            self.assertEqual(part, part.strip())
        assert_full_coverage(self, parts, text)

    def test_deterministic(self):
        config = ChunkingConfig(chunk_size=60, chunk_overlap=10, min_chunk_chars=8)
        text = ("Alpha beta gamma delta. " * 20).strip()
        self.assertEqual(split_text(text, config), split_text(text, config))

    def test_zero_overlap(self):
        config = ChunkingConfig(chunk_size=20, chunk_overlap=0, min_chunk_chars=5)
        text = "one two three four five six seven eight nine ten"
        parts = split_text(text, config)
        self.assertGreater(len(parts), 1)
        for part in parts:
            self.assertTrue(0 < len(part) <= config.chunk_size)

    def test_rejects_bad_arguments(self):
        config = ChunkingConfig()
        with self.assertRaises(ValueError):
            split_text(None, config)
        with self.assertRaises(ValueError):
            split_text("text", None)


class SplitChunkTests(unittest.TestCase):
    def test_short_chunk_unchanged(self):
        chunk = Chunk("id1", "  short ", "active", "2025-01-01", {"k": "v"})
        result = split_chunk(chunk, ChunkingConfig(chunk_size=100, chunk_overlap=10))
        self.assertEqual(result, [chunk])
        self.assertIs(result[0], chunk)

    def test_long_chunk_parts_and_metadata(self):
        config = ChunkingConfig(chunk_size=60, chunk_overlap=10, min_chunk_chars=10)
        text = " ".join(f"token{i:02d}" for i in range(60))
        chunk = Chunk("doc#1", text, "active", "2025-05-06", {"source_url": "u", "status": "active"})
        parts = split_chunk(chunk, config)
        self.assertGreater(len(parts), 1)
        ids = [p.chunk_id for p in parts]
        self.assertEqual(ids, [f"doc#1#part-{i:03d}" for i in range(1, len(parts) + 1)])
        self.assertEqual(len(set(ids)), len(ids))
        for index, part in enumerate(parts, start=1):
            self.assertLessEqual(len(part.text), config.chunk_size)
            self.assertEqual(part.status, "active")
            self.assertEqual(part.published_date, "2025-05-06")
            self.assertEqual(part.metadata["source_url"], "u")
            self.assertEqual(part.metadata["parent_chunk_id"], "doc#1")
            self.assertEqual(part.metadata["part_index"], index)
            self.assertNotIn("part_index", chunk.metadata)
        assert_full_coverage(self, [p.text for p in parts], text)

    def test_text_exceeds_size_but_whitespace_strips_to_fit(self):
        config = ChunkingConfig(chunk_size=10, chunk_overlap=2, min_chunk_chars=1)
        self.assertEqual(split_chunk(Chunk("x", "   abcdefghij   "), config),
                         [Chunk("x", "abcdefghij")])

    def test_crlf_and_cr_normalized_before_deciding_whether_to_split(self):
        config = ChunkingConfig(chunk_size=8, chunk_overlap=1, min_chunk_chars=4)
        chunk = Chunk("x", "ab\r\ncd\ref")
        self.assertEqual(split_chunk(chunk, config), [Chunk("x", "ab\ncd\nef")])

    def test_legacy_status_normalized_for_short_and_long_chunks(self):
        config = ChunkingConfig(chunk_size=8, chunk_overlap=1, min_chunk_chars=4)
        for text in ("short", "abcdefghijkl"):
            with self.subTest(text=text):
                chunk = Chunk("x", text, "current", metadata={"status": "current"})
                parts = split_chunk(chunk, config)
                self.assertEqual({part.status for part in parts}, {"active"})
                self.assertEqual({part.metadata["status"] for part in parts}, {"active"})
                self.assertEqual(chunk.metadata["status"], "current")

    def test_invalid_chunk_rejected(self):
        config = ChunkingConfig(chunk_size=10, chunk_overlap=0, min_chunk_chars=1)
        with self.assertRaises(ValueError):
            split_chunk(Chunk("", "text"), config)
        with self.assertRaises(ValueError):
            split_chunk(Chunk("id", "   "), config)


class LoadChunksTests(unittest.TestCase):
    def make_file(self, tmp: str) -> Path:
        lines = [
            json.dumps(
                {
                    "chunk_id": "flat",
                    "text": "Ngắn.",
                    "status": "active",
                    "published_date": "2025-01-01",
                    "source_url": "https://uit.edu.vn/flat",
                },
                ensure_ascii=False,
            ),
            "",
            json.dumps(
                {
                    "chunk_id": "nested",
                    "text": " ".join(f"word{i}" for i in range(160)),
                    "metadata": {"status": "superseded", "source_url": "https://uit.edu.vn/n"},
                },
                ensure_ascii=False,
            ),
        ]
        return write_jsonl(Path(tmp) / "mock.jsonl", lines)

    def test_without_config_keeps_ids_unchanged(self):
        with TemporaryDirectory() as tmp:
            chunks = load_chunks(self.make_file(tmp))
        self.assertEqual([c.chunk_id for c in chunks], ["flat", "nested"])
        self.assertEqual(chunks[0].metadata["source_url"], "https://uit.edu.vn/flat")
        self.assertEqual(chunks[1].status, "superseded")
        self.assertGreater(len(chunks[1].text), DEFAULT_CHUNK_SIZE)

    def test_with_config_splits_long_chunks(self):
        config = ChunkingConfig(chunk_size=80, chunk_overlap=10, min_chunk_chars=10)
        with TemporaryDirectory() as tmp:
            chunks = load_chunks(self.make_file(tmp), config=config)
        self.assertEqual(chunks[0].chunk_id, "flat")
        long_parts = [c for c in chunks if c.metadata.get("parent_chunk_id") == "nested"]
        self.assertGreater(len(long_parts), 1)
        for part in long_parts:
            self.assertLessEqual(len(part.text), config.chunk_size)
            self.assertEqual(part.published_date, None)
            self.assertEqual(part.status, "superseded")
            self.assertEqual(part.metadata["source_url"], "https://uit.edu.vn/n")

    def test_generated_id_collision_rejected_in_either_record_order(self):
        config = ChunkingConfig(chunk_size=8, chunk_overlap=1, min_chunk_chars=4)
        lines = ['{"chunk_id": "doc", "text": "abcdefghijkl"}',
                 '{"chunk_id": "doc#part-001", "text": "short"}']
        with TemporaryDirectory() as tmp:
            for records in (lines, lines[::-1]):
                with self.subTest(records=records):
                    path = write_jsonl(Path(tmp) / "collision.jsonl", records)
                    with self.assertRaisesRegex(ValueError, r"(?i)collision.*doc#part-001"):
                        load_chunks(path, config=config)

    def test_mock_file_if_present(self):
        data_dir = Path(__file__).resolve().parent.parent / "data"
        mock_files = sorted(data_dir.glob("*chunk*.jsonl")) if data_dir.exists() else []
        if not mock_files:
            self.skipTest("No mock JSONL chunk file present")
        for path in mock_files:
            with self.subTest(path=path.name):
                chunks = load_chunks(path)
                self.assertTrue(all(isinstance(c, Chunk) for c in chunks))
                self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))


class PipelineLifecycleMetadataTests(unittest.TestCase):
    def _build(self, doc, *, section_overrides=None, doc_meta=None):
        from data_pipeline.chunking import build_chunks, write_chunks

        section = {
            "section_id": "0",
            "kind": "document",
            "title": doc.get("title", ""),
            "date": doc.get("published_date", ""),
            "url": doc.get("source_url", ""),
            "author": "",
            "text": "Nội dung quy định về học phí và tín chỉ của sinh viên UIT.",
            "meta": {},
        }
        section.update(section_overrides or {})
        payload = {
            "doc_id": "a" * 12,
            "source_type": "pdf",
            "source_url": "https://daa.uit.edu.vn/quy-che.pdf",
            "title": "Quy chế đào tạo",
            "published_date": "2026-09-01",
            "category": "",
            "platform": "",
            "social_group": "",
            "meta": doc_meta or {},
            "sections": [section],
        }
        payload.update(doc)
        with TemporaryDirectory() as tmp:
            interim = Path(tmp)
            (interim / "manifest_interim.jsonl").write_text(
                json.dumps(
                    {
                        "doc_id": payload["doc_id"],
                        "raw_file": "pdfs/x.pdf",
                        "raw_kind": "pdf",
                        "source_type": payload["source_type"],
                        "source_url": payload["source_url"],
                        "title": payload["title"],
                        "published_date": payload["published_date"],
                        "category": payload["category"],
                        "platform": "",
                        "social_group": "",
                        "interim_file": "pdfs/x.json",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            (interim / "pdfs").mkdir()
            (interim / "pdfs" / "x.json").write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            chunks, stats = build_chunks(interim)
            out = write_chunks(chunks, interim / "chunks.jsonl")
            written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        return chunks, stats, written

    def test_build_chunks_supplies_status_and_effective_year_metadata(self):
        chunks, stats, written = self._build({})
        self.assertEqual(stats["errors"], [])
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].metadata["status"], "active")
        self.assertEqual(chunks[0].metadata["effective_year"], 2026)
        self.assertEqual(written[0]["metadata"]["status"], "active")
        self.assertEqual(written[0]["metadata"]["effective_year"], 2026)
        self.assertEqual("status" not in written[0], True)

    def test_explicit_lifecycle_fields_override_date_and_merge_restrictively(self):
        chunks, stats, written = self._build(
            {"status": "archived", "effective_year": "2024"},
            section_overrides={"status": "active", "meta": {"status": "superseded"}},
        )
        self.assertEqual(stats["errors"], [])
        self.assertEqual(chunks[0].metadata["status"], "superseded")
        self.assertEqual(chunks[0].metadata["effective_year"], 2024)
        self.assertEqual(written[0]["metadata"]["status"], "superseded")
        self.assertEqual(written[0]["metadata"]["effective_year"], 2024)

    def test_section_date_sets_effective_year_and_missing_date_omits_it(self):
        chunks, _, _ = self._build({}, section_overrides={"date": "2019-03-04"})
        self.assertEqual(chunks[0].metadata["effective_year"], 2019)
        chunks, _, written = self._build({"published_date": ""})
        self.assertNotIn("effective_year", chunks[0].metadata)
        self.assertNotIn("effective_year", written[0]["metadata"])
        self.assertEqual(chunks[0].metadata["status"], "active")

    def test_explicit_year_from_doc_meta_and_invalid_values_are_rejected(self):
        chunks, stats, _ = self._build({}, doc_meta={"effective_year": 2030})
        self.assertEqual(stats["errors"], [])
        self.assertEqual(chunks[0].metadata["effective_year"], 2030)
        chunks, stats, _ = self._build({"effective_year": "1899"})
        self.assertEqual(chunks, [])
        self.assertEqual(len(stats["errors"]), 1)
        self.assertIn("effective_year", stats["errors"][0]["error"])
        self.assertNotIn("1899", stats["errors"][0]["error"])
        chunks, stats, _ = self._build({}, section_overrides={"status": "private-status"})
        self.assertEqual(chunks, [])
        self.assertEqual(len(stats["errors"]), 1)
        self.assertIn("status", stats["errors"][0]["error"])
        self.assertNotIn("private-status", stats["errors"][0]["error"])


if __name__ == "__main__":
    unittest.main()
