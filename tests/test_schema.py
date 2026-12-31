import unittest

from shared import schema
from shared.schema import (
    AUTHORITY_LEVELS,
    AUTHORITY_ORDER,
    SOURCE_STATUSES,
    Chunk,
    IndexNotReadyError,
    chunk_effective_year,
    chunk_status,
    classify_forum_author,
    classify_source_authority,
    normalize_authority,
    normalize_status,
)


class ClassifyForumAuthorTests(unittest.TestCase):
    def test_mssv_masked_to_first_four_digits(self):
        for mssv in ("1234567", "1234567890"):
            with self.subTest(mssv=mssv):
                result = classify_forum_author(f" {mssv} ")
                self.assertEqual(result["author_role"], "sinh_vien")
                self.assertEqual(result["authority_level"], "community")
                self.assertEqual(result["display_author"], f"Sinh viên ({mssv[:4]}****)")

    def test_digit_length_outside_range_not_student(self):
        self.assertEqual(classify_forum_author("123456")["author_role"], "chua_ro")
        self.assertEqual(classify_forum_author("12345678901")["author_role"], "chua_ro")

    def test_teacher_vietnamese_name_is_medium_high(self):
        result = classify_forum_author("Nguyễn Văn A")
        self.assertEqual(result["author_role"], "giang_vien_can_bo")
        self.assertEqual(result["authority_level"], "medium_high")
        self.assertEqual(result["display_author"], "Nguyễn Văn A")

    def test_empty_and_unknown_fallback_to_community(self):
        self.assertEqual(classify_forum_author(""), {
            "author_role": "chua_ro",
            "authority_level": "community",
            "display_author": "Thành viên",
        })
        self.assertEqual(classify_forum_author(None), {
            "author_role": "chua_ro",
            "authority_level": "community",
            "display_author": "Thành viên",
        })
        self.assertEqual(classify_forum_author("   ")["display_author"], "Thành viên")
        self.assertEqual(classify_forum_author("   ***   ")["author_role"], "chua_ro")

    def test_system_username_is_untrusted_unknown(self):
        for name in ("system", " SYSTEM ", "System"):
            self.assertEqual(classify_forum_author(name), {
                "author_role": "chua_ro",
                "authority_level": "community",
                "display_author": name.strip(),
            })


class ConstantsAndNormalizersTests(unittest.TestCase):
    def test_authority_levels_and_order(self):
        self.assertEqual(AUTHORITY_LEVELS, ("high", "medium_high", "medium", "low", "community"))
        self.assertEqual(set(AUTHORITY_ORDER), set(AUTHORITY_LEVELS))
        self.assertEqual(sorted(AUTHORITY_LEVELS, key=AUTHORITY_ORDER.get, reverse=True), list(AUTHORITY_LEVELS))

    def test_source_statuses(self):
        self.assertEqual(SOURCE_STATUSES, ("active", "archived", "superseded"))

    def test_normalize_authority_accepts_exact_levels_only(self):
        self.assertEqual(normalize_authority(" High "), "high")
        self.assertEqual(normalize_authority("MEDIUM_HIGH"), "medium_high")
        for bad in ("", "  ", "official", "High school", None, 1, "medium-high"):
            with self.subTest(bad=bad):
                self.assertIsNone(normalize_authority(bad))

    def test_normalize_status(self):
        self.assertEqual(normalize_status("current"), "active")
        self.assertEqual(normalize_status(" CURRENT "), "active")
        self.assertEqual(normalize_status("Superseded"), "superseded")
        self.assertEqual(normalize_status("archived"), "archived")
        self.assertEqual(normalize_status(""), "active")
        self.assertEqual(normalize_status(None), "active")
        self.assertEqual(normalize_status("other"), "other")


class ChunkHelperTests(unittest.TestCase):
    def test_backward_compatible_positional_construction(self):
        chunk = Chunk("a", "text", "current", "2026-01-01", {"k": "v"})
        self.assertEqual(chunk.chunk_id, "a")
        self.assertEqual(chunk.text, "text")
        self.assertEqual(chunk.status, "current")
        self.assertEqual(chunk.published_date, "2026-01-01")
        self.assertEqual(chunk.metadata, {"k": "v"})

    def test_default_status_is_active(self):
        self.assertEqual(Chunk("a", "text").status, "active")
        self.assertEqual(Chunk(chunk_id="a", text="text", metadata={"status": "superseded"}).status, "active")

    def test_chunk_status_uses_top_level_then_metadata(self):
        self.assertEqual(chunk_status(Chunk("a", "t")), "active")
        self.assertEqual(chunk_status(Chunk("a", "t", " SUPERSEDED ")), "superseded")
        self.assertEqual(chunk_status(Chunk("a", "t", "current")), "active")
        self.assertEqual(chunk_status(Chunk("a", "t", "", None, {"status": "current"})), "active")
        self.assertEqual(chunk_status(Chunk("a", "t", "", None, {"status": "Archived"})), "archived")
        self.assertEqual(chunk_status(Chunk("a", "t", "   ", None, {"status": "superseded"})), "superseded")
        self.assertEqual(chunk_status(Chunk("a", "t", "", None, {})), "active")

    def test_chunk_effective_year(self):
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2026})), 2026)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": " 2025 "})), 2025)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": "1899"})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2100})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": "abc"})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": True})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2026.0})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"published_date": "2026-01-01"})), None)

    def test_index_not_ready_error_is_runtime_error(self):
        self.assertTrue(issubclass(IndexNotReadyError, RuntimeError))
        self.assertIs(schema.IndexNotReadyError, IndexNotReadyError)


class ClassifySourceAuthorityTests(unittest.TestCase):
    def test_uit_official_hosts_are_high(self):
        urls = [
            "https://uit.edu.vn/quy-che.pdf",
            "https://daa.uit.edu.vn/thong-bao/hoc-phi",
            "http://ctsv.uit.edu.vn/",
            "https://student.uit.edu.vn:8443/lich-thi",
            "https://DAA.UIT.EDU.VN/x",
        ]
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(classify_source_authority(source_type="web", source_url=url), "high")

    def test_authority_host_spoofing_rejected(self):
        spoofs = [
            "https://uit.edu.vn.evil.com/thong-bao",
            "https://evil.com/uit.edu.vn/quy-che.pdf",
            "https://forum.uit.edu.vn.evil.com/thread",
            "https://notuit.edu.vn/x",
            "https://uit.edu.vn@evil.com/x",
            "https://user:pass@daa.uit.edu.vn/x",
            "ftp://daa.uit.edu.vn/x",
            "javascript:alert(1)//uit.edu.vn",
            "//daa.uit.edu.vn/x",
        ]
        for url in spoofs:
            with self.subTest(url=url):
                self.assertEqual(classify_source_authority(source_type="web", source_url=url), "low")

    def test_forum_rules(self):
        forum = "https://forum.uit.edu.vn/t/hoc-phi/123"
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum,
                                                  author_name="Nguyễn Văn A"), "medium_high")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum,
                                                  author_name="1234567"), "community")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum), "community")
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://sub.forum.uit.edu.vn/x",
                                                  author_name="Trần Thị B"), "medium_high")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum,
                                                  author_name="1234567", declared="high"), "community")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum,
                                                  author_name="", declared="medium_high"), "medium_high")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=forum,
                                                  declared="bogus"), "community")

    def test_facebook_rules(self):
        for url in ("https://facebook.com/uit.page/posts/1", "https://www.facebook.com/uit",
                    "https://m.facebook.com/uit/posts/2", "https://fb.com/uit"):
            with self.subTest(url=url):
                self.assertEqual(classify_source_authority(source_type="facebook", source_url=url), "medium")
        self.assertEqual(classify_source_authority(source_type="facebook", source_url=None), "medium")
        self.assertEqual(classify_source_authority(source_type="facebook_post", source_url=None), "medium")
        self.assertEqual(classify_source_authority(source_type="facebook", source_url=None,
                                                  declared="high"), "medium")
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://facebook.com.evil.com/uit"), "low")

    def test_other_http_hosts_and_no_url_are_low(self):
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://blog.example.com/huong-dan"), "low")
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://www.facebook.com/uit"), "medium")
        self.assertEqual(classify_source_authority(source_type="web", source_url=None), "low")
        self.assertEqual(classify_source_authority(source_type=None, source_url=None), "low")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=None,
                                                  author_name="Nguyễn Văn A"), "medium_high")
        self.assertEqual(classify_source_authority(source_type="forum", source_url=None,
                                                  author_name="1234567"), "community")

    def test_declared_only_used_when_rule_cannot_determine(self):
        self.assertEqual(classify_source_authority(source_type="web", source_url=None, declared="medium"), "medium")
        self.assertEqual(classify_source_authority(source_type=None, source_url=None, declared="High"), "high")
        self.assertEqual(classify_source_authority(source_type="web", source_url=None, declared="bogus"), "low")
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://daa.uit.edu.vn/x", declared="low"), "high")
        self.assertEqual(classify_source_authority(source_type="web",
                                                  source_url="https://blog.example.com/x", declared="high"), "low")
        self.assertEqual(classify_source_authority(source_type="web", source_url=None,
                                                  declared="medium_high"), "medium_high")


if __name__ == "__main__":
    unittest.main()
