import dataclasses
import unittest
from unicodedata import normalize

from app.multi_year import (
    COMPARISON_KEYWORDS,
    YEAR_MAX,
    YEAR_MIN,
    YEAR_PATTERN,
    RetrievalPlan,
    YearQuery,
    detect_years,
    is_comparison_question,
    plan_retrieval,
    query_for_year,
)


class DetectYearsTests(unittest.TestCase):
    def test_no_years(self):
        self.assertEqual(detect_years("học phí đăng ký học phần"), ())
        self.assertEqual(detect_years(""), ())
        self.assertEqual(detect_years(None), ())
        self.assertEqual(detect_years(1234), ())

    def test_single_year(self):
        self.assertEqual(detect_years("học phí năm 2024"), (2024,))
        self.assertEqual(detect_years("HỌC PHÍ NĂM 2024"), (2024,))

    def test_multiple_years_preserve_order_and_unique(self):
        self.assertEqual(detect_years("so sánh 2024 với 2022 và 2024"), (2024, 2022))
        self.assertEqual(detect_years("2020 2021 2022"), (2020, 2021, 2022))

    def test_digit_strings_are_not_years(self):
        for text in ("123456", "20245", "12024", "202", "1" + "20245"):
            with self.subTest(text=text):
                self.assertEqual(detect_years(text), ())
        self.assertEqual(detect_years("1 2024"), (2024,))

    def test_decimal_and_version_fragments_are_not_years(self):
        for query in ("gpa 2024.5", "1.2024", "version 2024.1 vs 2025.2", "202٤"):
            with self.subTest(query=query):
                self.assertEqual(detect_years(query), ())
        self.assertEqual(detect_years("năm 2024."), (2024,))
        self.assertEqual(detect_years("١2024"), ())

    def test_year_fragments_inside_identifiers_are_not_years(self):
        plan = plan_retrieval("mã CS2024A và HK_2026")
        self.assertEqual(plan.years, ())
        self.assertEqual(plan.statuses, ("active",))

    def test_bounds(self):
        self.assertEqual(detect_years(f"{YEAR_MIN} {YEAR_MAX}"), (YEAR_MIN, YEAR_MAX))
        self.assertEqual(detect_years("1899 2100 0999"), ())

    def test_nfc_and_decomposed_input(self):
        self.assertEqual(detect_years(normalize("NFD", "học phí năm 2023")), (2023,))

    def test_pattern_constant(self):
        self.assertEqual(YEAR_PATTERN.findall("2024 và 1999, 2100, 12345"), ["2024", "1999"])


class ComparisonQuestionTests(unittest.TestCase):
    def test_keyword_phrases(self):
        for phrase in (
            "so sánh học phí các năm",
            "học phí so với năm trước",
            "học phí khác nhau thế nào",
            "có gì khác gì so với trước",
            "học phí thay đổi thế nào",
            "sự khác biệt giữa các chương trình",
            "học phí giữa năm 2023 và 2024",
            "học phí qua các năm",
            "học phí các năm gần đây",
            "từ năm 2020 đến 2023",
            "phiên bản cũ và phiên bản mới",
            "chương trình trước đây",
        ):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_comparison_question(phrase))

    def test_diacritics_case_and_nfd(self):
        self.assertTrue(is_comparison_question("SO SÁNH HỌC PHÍ"))
        self.assertTrue(is_comparison_question(normalize("NFD", "So sánh học phí")))
        self.assertTrue(is_comparison_question("  Thay   đổi   học phí  "))

    def test_two_years_imply_comparison(self):
        self.assertTrue(is_comparison_question("học phí 2023 2024"))
        self.assertTrue(is_comparison_question("học phí năm 2020 và 2022"))

    def test_dash_range_counts_as_one_year_unit(self):
        for query in ("học phí năm học 2025-2026", "2024-2025", "2024–2025", "2024—2025"):
            with self.subTest(query=query):
                self.assertEqual(len(detect_years(query)), 2)
                self.assertFalse(is_comparison_question(query))
        self.assertTrue(is_comparison_question("so sánh 2024–2025"))
        self.assertTrue(is_comparison_question("2024-2025 và 2026"))
        self.assertTrue(is_comparison_question("2024-2025 và 2025–2026"))
        self.assertTrue(is_comparison_question("từ năm 2024–2025 đến nay"))
        self.assertTrue(is_comparison_question("từ 2024–2025 đến nay"))

    def test_non_comparisons(self):
        for phrase in (
            "học phí năm 2024",
            "hiện nay học phí bao nhiêu",
            "học phí hiện nay",
            "đăng ký học phần",
        ):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_comparison_question(phrase))

    def test_word_boundaries_avoid_substring_matches(self):
        self.assertFalse(is_comparison_question("khác nhau2"))
        self.assertFalse(is_comparison_question("xthay đổix"))
        self.assertFalse(is_comparison_question("các nămm"))
        self.assertFalse(is_comparison_question("so sánhx"))
        self.assertFalse(is_comparison_question(None))
        self.assertFalse(is_comparison_question(""))

    def test_keywords_constant(self):
        self.assertIsInstance(COMPARISON_KEYWORDS, tuple)
        self.assertIn("so sánh", COMPARISON_KEYWORDS)
        self.assertIn("thay đổi", COMPARISON_KEYWORDS)


class PlanRetrievalTests(unittest.TestCase):
    def test_no_year_and_not_comparison(self):
        plan = plan_retrieval("học phí đăng ký học phần")
        self.assertEqual(plan.query, "học phí đăng ký học phần")
        self.assertEqual(plan.years, ())
        self.assertFalse(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active",))
        self.assertEqual(plan.subqueries, ())

    def test_single_year(self):
        plan = plan_retrieval("học phí năm 2024")
        self.assertEqual(plan.years, (2024,))
        self.assertFalse(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active", "archived"))
        self.assertEqual(plan.subqueries, (YearQuery(2024, "học phí năm 2024"),))

    def test_multiple_years(self):
        plan = plan_retrieval("so sánh học phí 2024 với 2022")
        self.assertEqual(plan.years, (2024, 2022))
        self.assertTrue(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active", "archived"))
        self.assertEqual([item.year for item in plan.subqueries], [2024, 2022])
        for item in plan.subqueries:
            self.assertIsInstance(item, YearQuery)
            other = 2022 if item.year == 2024 else 2024
            self.assertIn(str(item.year), item.query)
            self.assertNotIn(str(other), item.query)

    def test_comparison_without_year(self):
        plan = plan_retrieval("học phí thay đổi thế nào")
        self.assertEqual(plan.years, ())
        self.assertTrue(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active", "archived"))
        self.assertEqual(plan.subqueries, ())

    def test_range_query_years(self):
        plan = plan_retrieval("Từ năm 2020 đến 2024 học phí thay đổi thế nào")
        self.assertEqual(plan.years, (2020, 2024))
        self.assertTrue(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active", "archived"))
        self.assertEqual([item.year for item in plan.subqueries], [2020, 2024])

    def test_academic_year_plan_keeps_full_range_in_both_subqueries(self):
        query = "Học kỳ 1 năm học 2025-2026"
        plan = plan_retrieval(query)
        self.assertEqual(plan.years, (2025, 2026))
        self.assertFalse(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active", "archived"))
        self.assertEqual(plan.subqueries, (YearQuery(2025, query), YearQuery(2026, query)))

    def test_digit_string_query_stays_plain(self):
        plan = plan_retrieval("mã lớp 20245 123456")
        self.assertEqual(plan.years, ())
        self.assertEqual(plan.statuses, ("active",))
        self.assertEqual(plan.subqueries, ())

    def test_non_string_graceful(self):
        plan = plan_retrieval(None)
        self.assertEqual(plan.query, "")
        self.assertEqual(plan.years, ())
        self.assertFalse(plan.is_comparison)
        self.assertEqual(plan.statuses, ("active",))
        self.assertEqual(plan.subqueries, ())

    def test_immutability(self):
        plan = plan_retrieval("học phí 2024")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.query = "khác"
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.years = ()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            plan.subqueries[0].query = "khác"
        self.assertEqual(hash(YearQuery(2024, "học phí 2024")), hash(YearQuery(2024, "học phí 2024")))
        self.assertEqual(hash(RetrievalPlan("q", (2024,), False, ("active",), ())),
                         hash(RetrievalPlan("q", (2024,), False, ("active",), ())))


class QueryForYearTests(unittest.TestCase):
    def test_year_already_present(self):
        self.assertEqual(query_for_year("học phí năm 2024", 2024), "học phí năm 2024")
        self.assertEqual(query_for_year("học phí 2024", 2024), "học phí 2024")

    def test_appends_year_when_missing(self):
        self.assertEqual(query_for_year("học phí", 2024), "học phí năm 2024")
        self.assertIn("2024", query_for_year("học phí", 2024))

    def test_empty_query(self):
        self.assertEqual(query_for_year("", 2024), "năm 2024")
        self.assertEqual(query_for_year("   ", 2024), "năm 2024")
        self.assertEqual(query_for_year(None, 2024), "năm 2024")

    def test_subquery_removes_other_years(self):
        result = query_for_year("so sánh học phí 2023 với 2024", 2024)
        self.assertEqual(result, "so sánh học phí 2024")
        self.assertNotIn("2023", result)
        self.assertIn("2024", result)

    def test_only_other_years_left_falls_back_to_year(self):
        self.assertEqual(query_for_year("2023 2024", 2024), "2024")
        self.assertEqual(query_for_year("năm 2023", 2024), "năm 2024")

    def test_three_years(self):
        result = query_for_year("học phí 2020, 2021 và 2022", 2021)
        self.assertEqual(result, "học phí 2021")
        self.assertNotIn("2020", result)
        self.assertNotIn("2022", result)

    def test_range_keeps_target_year(self):
        result = query_for_year("Từ năm 2020 đến 2024 học phí", 2020)
        self.assertIn("2020", result)
        self.assertNotIn("2024", result)
        result = query_for_year("Từ năm 2020 đến 2024 học phí", 2024)
        self.assertIn("2024", result)
        self.assertNotIn("2020", result)

    def test_target_in_dash_range_keeps_both_years_and_removes_unrelated_year(self):
        for dash in ("-", "–", "—", " – "):
            with self.subTest(dash=dash):
                unit = f"2025{dash}2026"
                query = f"  học phí  năm học {unit}  "
                for year in (2025, 2026):
                    self.assertEqual(query_for_year(query, year), f"học phí năm học {unit}")
                    self.assertEqual(query_for_year(f"{query} và năm 2024", year), f"học phí năm học {unit}")
                    self.assertEqual(query_for_year(f"{query} và năm 2024 bao nhiêu?", year),
                                     f"học phí năm học {unit} bao nhiêu?")

    def test_target_outside_dash_range_removes_whole_range(self):
        for dash in ("-", "–", "—"):
            with self.subTest(dash=dash):
                unit = f"2024{dash}2025"
                self.assertEqual(query_for_year(unit, 2026), "năm 2026")
                self.assertEqual(query_for_year(f"học phí năm học {unit} với năm 2026", 2026),
                                 "học phí năm 2026")

    def test_does_not_remove_year_like_decimal_when_removing_a_year(self):
        self.assertEqual(query_for_year("gpa 2024.5 năm 2024 và 2026", 2026), "gpa 2024.5 2026")

    def test_does_not_remove_digits_inside_longer_numbers(self):
        result = query_for_year("mã 12023 và 2024", 2024)
        self.assertIn("12023", result)
        self.assertIn("2024", result)
        result = query_for_year("mã 12023 và 2024", 2023)
        self.assertIn("12023", result)
        self.assertNotIn("2024", result)
        self.assertIn("2023", result)

    def test_deterministic(self):
        query = "so sánh 2023 với 2024 và 2025"
        self.assertEqual(query_for_year(query, 2024), query_for_year(query, 2024))

    def test_duplicate_year_kept(self):
        result = query_for_year("học phí 2024 và 2024", 2024)
        self.assertIn("2024", result)
        self.assertEqual(result, "học phí 2024 và 2024")


if __name__ == "__main__":
    unittest.main()
