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
    source_url_host,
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
        for name in ("system", " SYSTEM ", "System", "system admin", "SYSTEM_notices"):
            with self.subTest(name=name):
                self.assertEqual(classify_forum_author(name), {
                    "author_role": "chua_ro",
                    "authority_level": "community",
                    "display_author": name.strip(),
                })

    def test_placeholder_names_are_untrusted(self):
        for name in ("Thành viên", "Khách", "Guest", "Anonymous", "Ẩn danh", " THÀNH  VIÊN ",
                     "Kha\u0301ch", "Member"):
            with self.subTest(name=name):
                self.assertEqual(classify_forum_author(name), {
                    "author_role": "chua_ro",
                    "authority_level": "community",
                    "display_author": name.strip(),
                })

    def test_unicode_decimal_names_are_masked_without_assigning_a_role(self):
        for name in (
            "１２３４５６７", "١٢٣٤٥٦٧", "123456７",
            "Sinh viên (１２３４５６７)", "Sinh vie\u0302n (１２３４５６７)",
        ):
            with self.subTest(name=name):
                self.assertEqual(classify_forum_author(name), {
                    "author_role": "chua_ro",
                    "authority_level": "community",
                    "display_author": "Sinh viên (1234****)",
                })

    def test_student_display_formats_do_not_disclose_unmasked_values(self):
        for label, display in (
            ("Sinh  viên　（１２３４５６７）", "Sinh viên (1234****)"),
            ("Sinh viên (1234-5678)", "Sinh viên"),
        ):
            with self.subTest(label=label):
                author = classify_forum_author(label)
                self.assertEqual(author["display_author"], display)
                self.assertEqual(author["authority_level"], "community")

    def test_letter_detection_is_unicode_aware(self):
        self.assertEqual(classify_forum_author("李明")["author_role"], "giang_vien_can_bo")
        self.assertEqual(classify_forum_author("李明")["authority_level"], "medium_high")
        self.assertEqual(classify_forum_author("×÷")["author_role"], "chua_ro")

    def test_non_string_name_uses_fallback(self):
        for name in (1234567, b"Guest", ["Nguyễn Văn A"]):
            with self.subTest(name=name):
                self.assertEqual(classify_forum_author(name), {
                    "author_role": "chua_ro",
                    "authority_level": "community",
                    "display_author": "Thành viên",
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

    def test_metadata_status_overrides_default_active(self):
        for metadata_status, expected in ((" Superseded ", "superseded"), ("archived", "archived"),
                                          ("current", "active"), (" ", "active"), (1, "invalid")):
            with self.subTest(metadata_status=metadata_status):
                chunk = Chunk("a", "t", metadata={"status": metadata_status})
                self.assertEqual(chunk_status(chunk), expected)

    def test_restrictive_status_wins_in_either_field(self):
        for status, nested, expected in (
            ("superseded", "archived", "superseded"),
            ("archived", " SUPERSeded ", "superseded"),
            ("current", "archived", "archived"),
            ("archived", "current", "archived"),
        ):
            with self.subTest(status=status, nested=nested):
                chunk = Chunk("a", "t", status, metadata={"status": nested})
                self.assertEqual(chunk_status(chunk), expected)

    def test_chunk_effective_year(self):
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2026})), 2026)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": " 2025 "})), 2025)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": "1899"})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2100})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": "abc"})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": True})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"effective_year": 2026.0})), None)
        self.assertEqual(chunk_effective_year(Chunk("a", "t", metadata={"published_date": "2026-01-01"})), None)

    def test_effective_year_requires_ascii_digits(self):
        for value in ("２０２６", "٢٠٢٦", "202６", "+2026", "2_026"):
            with self.subTest(value=value):
                chunk = Chunk("a", "t", metadata={"effective_year": value})
                self.assertIsNone(chunk_effective_year(chunk))

    def test_effective_year_accepts_endpoints_and_leading_zeros(self):
        for value, expected in ((1900, 1900), ("\t2099 ", 2099), ("0002026", 2026),
                                ("0" * 5000 + "2026", 2026), ("9" * 5000, None)):
            with self.subTest(value=value[:20] if isinstance(value, str) else value):
                chunk = Chunk("a", "t", metadata={"effective_year": value})
                self.assertEqual(chunk_effective_year(chunk), expected)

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
        spoofs = (
            ("https://uit.edu.vn.evil.com/thong-bao", "low"),
            ("https://evil.com/uit.edu.vn/quy-che.pdf", "low"),
            ("https://forum.uit.edu.vn.evil.com/thread", "low"),
            ("https://notuit.edu.vn/x", "low"),
            ("https://uit.edu.vn@evil.com/x", "community"),
            ("https://user:pass@daa.uit.edu.vn/x", "community"),
            ("ftp://daa.uit.edu.vn/x", "community"),
            ("javascript:alert(1)//uit.edu.vn", "community"),
            ("//daa.uit.edu.vn/x", "community"),
        )
        for url, expected in spoofs:
            with self.subTest(url=url):
                self.assertEqual(classify_source_authority(source_type="web", source_url=url), expected)

    def test_invalid_supplied_url_does_not_fall_back(self):
        urls = (
            "http://[",
            "https://[::1]bad/contact",
            "https://bad[::1]/contact",
            "https://user:pass@uit.edu.vn/contact",
            "https://@uit.edu.vn/contact",
            "https://uit.edu.vn\\contact",
            "https://uit.edu.vn/with space",
            " https://uit.edu.vn/contact",
            "https://uit.edu.vn/contact\n",
            "ftp://uit.edu.vn/contact",
            "https:///contact",
            "https://uit.edu.vn:notaport/contact",
            "https://uit.edu.vn:65536/contact",
            "https://.uit.edu.vn/contact",
            "https://bad!.uit.edu.vn/contact",
            "\x00https://uit.edu.vn/contact",
            " ",
            "",
        )
        for url in urls:
            for kind in ("web", "forum", "facebook"):
                with self.subTest(url=url, kind=kind):
                    self.assertEqual(classify_source_authority(
                        source_type=kind, source_url=url, author_name="Nguyễn Văn A", declared="high",
                    ), "community")

    def test_source_url_host_normalizes_dns_but_keeps_literal_brackets(self):
        for url, expected in (
            ("https://DAA.UIT.EDU.VN.:8443/a@b", "daa.uit.edu.vn"),
            ("http://[::1]:8080/", "[::1]"),
            ("https://[::1]bad/contact", None),
            ("https://uit.edu.vn:65536/contact", None),
        ):
            with self.subTest(url=url):
                self.assertEqual(source_url_host(url), expected)

    def test_source_url_rejects_raw_unicode_hosts_and_oversized_urls(self):
        prefix = "https://uit.edu.vn/"
        max_url = prefix + "a" * (8192 - len(prefix))
        self.assertEqual(source_url_host(max_url), "uit.edu.vn")
        for url in ("https://tên.uit.edu.vn/quy-che", max_url + "a"):
            with self.subTest(url=url[:40]):
                self.assertIsNone(source_url_host(url))
                self.assertEqual(classify_source_authority(source_type="web", source_url=url), "community")
        self.assertEqual(source_url_host("https://uit.edu.vn/quy-chế"), "uit.edu.vn")
        self.assertEqual(source_url_host("https://xn--tn-bja.uit.edu.vn/"), "xn--tn-bja.uit.edu.vn")

    def test_bracketed_literal_is_not_a_uit_dns_host(self):
        self.assertEqual(classify_source_authority(
            source_type="forum", source_url="https://[v1.uit.edu.vn]/contact", declared="high",
        ), "low")

    def test_at_sign_in_path_or_query_is_not_userinfo(self):
        for url in ("https://uit.edu.vn/contacts/a@b", "https://uit.edu.vn/contact?email=a@b"):
            with self.subTest(url=url):
                self.assertEqual(classify_source_authority(
                    source_type="web", source_url=url, declared="low",
                ), "high")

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
                                                  declared="bogus"), "community")

    def test_forum_rules_ignore_declared_authority(self):
        sources = (
            ("facebook", "https://forum.uit.edu.vn/t/123"),
            ("web", "https://sub.forum.uit.edu.vn/t/123"),
            (" Forum ", None),
        )
        for kind, url in sources:
            for author, declared, expected in (
                (None, "high", "community"),
                ("", "medium_high", "community"),
                ("   ", "low", "community"),
                (1234567, "high", "community"),
                ("Guest", "high", "community"),
                ("system admin", "high", "community"),
                ("李明", "high", "medium_high"),
            ):
                with self.subTest(kind=kind, url=url, author=author, declared=declared):
                    self.assertEqual(classify_source_authority(
                        source_type=kind, source_url=url, author_name=author, declared=declared,
                    ), expected if url else "community")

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
                                                  author_name="Nguyễn Văn A"), "community")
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
