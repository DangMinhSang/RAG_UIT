import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.query_normalization import QueryNormalizer, tokenize


class QueryNormalizerTests(unittest.TestCase):
    def test_default_acronyms(self):
        normalizer = QueryNormalizer()
        for acronym, phrase in {
            "đrl": "điểm rèn luyện",
            "drl": "điểm rèn luyện",
            "cđr": "chuẩn đầu ra",
            "cdr": "chuẩn đầu ra",
            "hp": "học phí",
            "ctsv": "công tác sinh viên",
            "dkhp": "đăng ký học phần",
        }.items():
            with self.subTest(acronym=acronym):
                self.assertEqual(normalizer.normalize(acronym), phrase)

    def test_nfc_and_lowercase(self):
        self.assertEqual(QueryNormalizer().normalize("HO\u0323C PHI\u0301 ĐRL"),
                         "học phí điểm rèn luyện")

    def test_compacts_whitespace(self):
        self.assertEqual(QueryNormalizer().normalize(" \tXem\n\u00a0 HP  "), "xem học phí")
        self.assertEqual(QueryNormalizer().normalize(" \n\t"), "")

    def test_does_not_expand_substrings(self):
        text = "php hp2026 xđrl cđrs hp_code hp\u0338"
        self.assertEqual(QueryNormalizer().normalize(text), text)

    def test_preserves_punctuation_around_expansions(self):
        self.assertEqual(QueryNormalizer().normalize("(HP), CĐR?"),
                         "(học phí), chuẩn đầu ra?")

    def test_custom_json_replaces_defaults_and_uses_literal_text(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            path = Path(directory) / "custom.json"
            mapping = {"KY\u0301": "  KY\u0301   TỰ ", "x": r"\1 hp", ".*": "wrong"}
            path.write_text(json.dumps(mapping), encoding="utf-8")
            normalizer = QueryNormalizer(path)
            self.assertEqual(normalizer.normalize("KÝ x hp .*"), r"ký tự \1 hp hp .*")

    def test_document_tokens_do_not_expand_synonyms(self):
        self.assertEqual(tokenize("(ĐRL), HO\u0323C PHI\u0301! hp\u0338"),
                         ["đrl", "học", "phí", "hp\u0338"])


if __name__ == "__main__":
    unittest.main()
