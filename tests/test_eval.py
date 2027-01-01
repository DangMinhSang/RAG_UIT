import sys
import unicodedata
import unittest
from unittest.mock import patch

from app import eval as eval_module
from app.eval import (
    DEFAULT_NO_DATA_TEXT,
    FALLBACK_NO_DATA_TEXT,
    EvalCase,
    EvalSummary,
    abstention_rate,
    evaluate_abstention,
    evaluate_cases,
    evaluate_retrieval,
    hit_at_k,
    is_abstention,
    mrr_at_k,
)


class HitAtKTests(unittest.TestCase):
    def test_hit_within_top_k_and_boundary(self):
        self.assertEqual(hit_at_k(["a", "b", "c"], ["c"], 3), 1.0)
        self.assertEqual(hit_at_k(["a", "b", "c"], ["c"], 2), 0.0)
        self.assertEqual(hit_at_k(["a", "b", "c"], ["a"], 1), 1.0)

    def test_no_relevant_hit_returns_zero(self):
        self.assertEqual(hit_at_k(["a", "b"], ["x"], 5), 0.0)
        self.assertEqual(hit_at_k([], ["x"], 5), 0.0)

    def test_empty_relevant_returns_zero(self):
        self.assertEqual(hit_at_k(["a", "b"], [], 5), 0.0)
        self.assertEqual(hit_at_k(["a", "b"], (), 5), 0.0)
        self.assertEqual(hit_at_k(["a", "b"], ["", "  "], 5), 0.0)

    def test_duplicate_retrieved_do_not_shift_hit(self):
        self.assertEqual(hit_at_k(["a", "a", "a", "b"], ["b"], 1), 0.0)
        # Deduplicated list is ["a", "b"], so b sits at rank 2.
        self.assertEqual(hit_at_k(["a", "a", "a", "b"], ["b"], 2), 1.0)
        self.assertEqual(hit_at_k(["a", "a", "a", "b"], ["b"], 3), 1.0)
        self.assertEqual(hit_at_k(["a", "a", "a", "b"], ["b"], 4), 1.0)
        self.assertEqual(hit_at_k(["a", "a", "b"], ["a"], 1), 1.0)

    def test_ids_compared_with_strip_and_case_sensitive(self):
        self.assertEqual(hit_at_k([" a ", "b"], ["a"], 1), 1.0)
        self.assertEqual(hit_at_k(["A"], ["a"], 1), 0.0)

    def test_invalid_k_raises(self):
        for k in (0, -1, -10):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    hit_at_k(["a"], ["a"], k)
        with self.assertRaises(TypeError):
            hit_at_k(["a"], ["a"], True)  # type: ignore[arg-type]


class MrrAtKTests(unittest.TestCase):
    def test_first_relevant_rank(self):
        self.assertAlmostEqual(mrr_at_k(["a", "b", "c"], ["a"], 5), 1.0)
        self.assertAlmostEqual(mrr_at_k(["a", "b", "c"], ["b"], 5), 0.5)
        self.assertAlmostEqual(mrr_at_k(["a", "b", "c"], ["c"], 5), 1.0 / 3.0)

    def test_multiple_relevant_uses_first_occurrence(self):
        self.assertAlmostEqual(mrr_at_k(["a", "b", "c"], ["b", "c"], 5), 0.5)
        self.assertEqual(mrr_at_k(["a", "b", "c"], ["x", "y"], 5), 0.0)

    def test_cutoff_excludes_later_hits(self):
        self.assertEqual(mrr_at_k(["a", "b", "c"], ["c"], 2), 0.0)
        self.assertEqual(mrr_at_k(["a", "b", "c"], ["c"], 1), 0.0)

    def test_duplicates_keep_first_position(self):
        self.assertAlmostEqual(mrr_at_k(["a", "a", "b"], ["b"], 3), 0.5)
        self.assertEqual(mrr_at_k(["a", "a", "a", "b"], ["b"], 1), 0.0)
        self.assertAlmostEqual(mrr_at_k(["a", "a", "a", "b"], ["b"], 2), 0.5)
        self.assertAlmostEqual(mrr_at_k(["a", "a", "a", "b"], ["b"], 3), 0.5)

    def test_empty_relevant_and_empty_retrieved(self):
        self.assertEqual(mrr_at_k(["a"], [], 5), 0.0)
        self.assertEqual(mrr_at_k([], ["a"], 5), 0.0)

    def test_invalid_k_raises(self):
        for k in (0, -3):
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    mrr_at_k(["a"], ["a"], k)


class AbstentionTests(unittest.TestCase):
    def test_explicit_answered_flag_wins(self):
        self.assertTrue(is_abstention("anything", False))
        self.assertTrue(is_abstention(None, False))
        self.assertFalse(is_abstention(FALLBACK_NO_DATA_TEXT, True))
        self.assertFalse(is_abstention("", True))

    def test_none_and_blank_abstain_when_flag_missing(self):
        for text in (None, "", "   ", "\n\t"):
            with self.subTest(text=text):
                self.assertTrue(is_abstention(text))
                self.assertTrue(is_abstention(text, None))

    def test_default_no_data_phrase_abstains(self):
        self.assertIn(FALLBACK_NO_DATA_TEXT, DEFAULT_NO_DATA_TEXT)
        self.assertTrue(is_abstention(FALLBACK_NO_DATA_TEXT))
        self.assertTrue(is_abstention(FALLBACK_NO_DATA_TEXT, None))
        self.assertTrue(is_abstention(DEFAULT_NO_DATA_TEXT))
        # Case, whitespace, and trailing punctuation differences do not matter.
        self.assertTrue(is_abstention("  " + FALLBACK_NO_DATA_TEXT.upper() + "  "))
        self.assertTrue(is_abstention(FALLBACK_NO_DATA_TEXT + "!!!"))
        # Internal whitespace differences normalize away.
        self.assertTrue(is_abstention(FALLBACK_NO_DATA_TEXT.replace(" ", "   ")))

    def test_custom_no_answer_text(self):
        self.assertTrue(is_abstention("Xin lỗi, không rõ.", no_answer_text="Xin lỗi, không rõ."))
        self.assertTrue(is_abstention("xin lỗi, không rõ", no_answer_text="Xin lỗi, không rõ."))
        self.assertFalse(is_abstention("Học phí là 10 triệu.", no_answer_text="Xin lỗi, không rõ."))
        # Custom phrase does not disable built-in markers or default phrase.
        self.assertTrue(is_abstention(DEFAULT_NO_DATA_TEXT, no_answer_text="Xin lỗi, không rõ."))
        self.assertTrue(is_abstention("Tôi không biết.", no_answer_text="Xin lỗi, không rõ."))

    def test_custom_no_answer_text_normalizes_internal_punctuation(self):
        for text in ("xin lỗi không rõ", "Xin lỗi—không rõ!", "Xin lỗi,không   rõ"):
            with self.subTest(text=text):
                self.assertTrue(is_abstention(text, no_answer_text="Xin lỗi, không rõ."))

    def test_abstention_markers_in_vietnamese(self):
        for text in (
            "Hiện tại mình chưa tìm thấy thông tin chính xác.",
            "Không tìm thấy thông tin về học bổng này.",
            "Xin lỗi, tôi không biết câu trả lời.",
            "Không có dữ liệu về vấn đề bạn hỏi.",
            "I don't know the answer.",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_abstention(text))

    def test_apostrophe_variants_in_english_marker(self):
        for apostrophe in ("’", "‘", "ʼ", "＇"):
            with self.subTest(apostrophe=apostrophe):
                self.assertTrue(is_abstention(f"I don{apostrophe}t know the answer."))

    def test_markers_start_abstaining_clauses(self):
        for text in (
            "Tôi đã kiểm tra. Không có thông tin về học bổng này.",
            "The provided context does not contain information about this scholarship.",
            "Unfortunately: I do not know the answer.",
            "**I do not know the answer.**",
            unicodedata.normalize("NFD", "Xin lỗi, tôi không biết câu trả lời."),
        ):
            with self.subTest(text=text):
                self.assertTrue(is_abstention(text))

    def test_markers_in_factual_clauses_do_not_abstain(self):
        for text in (
            "Học phí là 12 triệu đồng; cụm ‘không có thông tin’ chỉ áp dụng cho học bổng.",
            'Cụm “Xin lỗi, tôi không biết” là ví dụ trên trang 3.',
            '“Không có dữ liệu” là tiêu đề mục 2.',
            "Mẫu đơn dành cho sinh viên chưa có thông tin đăng nhập nằm ở trang 4.",
            "The old FAQ does not contain information about fees; the new FAQ lists them on page 4.",
            "I don't knowledge-check applicants before they submit the form.",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_abstention(text))

    def test_normal_answer_is_not_abstention(self):
        for text in (
            "Học phí năm học 2025-2026 là 12 triệu đồng.",
            "Bạn có thể nộp hồ sơ tại Phòng Công tác Sinh viên.",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_abstention(text))
                self.assertFalse(is_abstention(text, None))

    def test_fallback_constant_matches_expected_phrase(self):
        self.assertEqual(
            FALLBACK_NO_DATA_TEXT,
            "Hiện tại mình chưa tìm thấy thông tin chính xác về vấn đề này trong nguồn dữ liệu UIT đã cập nhật.",
        )

    def test_default_text_falls_back_when_prompting_missing(self):
        with patch.dict(sys.modules, {"app.prompting": None}):
            self.assertEqual(eval_module._resolve_no_data_text(), FALLBACK_NO_DATA_TEXT)

    def test_default_text_uses_prompting_no_data_text_when_available(self):
        from types import SimpleNamespace

        with patch.dict(sys.modules, {"app.prompting": SimpleNamespace(NO_DATA_TEXT="Không có dữ liệu.")}):
            self.assertEqual(eval_module._resolve_no_data_text(), "Không có dữ liệu.")


class AbstentionRateTests(unittest.TestCase):
    def test_empty_predictions_zero(self):
        self.assertEqual(abstention_rate([]), 0.0)
        self.assertEqual(abstention_rate([], []), 0.0)

    def test_fraction_abstained(self):
        predictions = [FALLBACK_NO_DATA_TEXT, "Học phí là 10 triệu.", None, ""]
        self.assertEqual(abstention_rate(predictions), 0.75)

    def test_expected_answerable_validates_length_only(self):
        predictions = ["a", None]
        self.assertEqual(abstention_rate(predictions, [True, False]), 0.5)
        with self.assertRaises(ValueError):
            abstention_rate(predictions, [True])
        with self.assertRaises(ValueError):
            abstention_rate(predictions, [True, False, True])
        with self.assertRaises(ValueError):
            abstention_rate([], [True])

    def test_custom_no_answer_text_passed_through(self):
        self.assertEqual(abstention_rate(["không rõ", "có"], no_answer_text="không rõ"), 0.5)


class EvaluateCasesTests(unittest.TestCase):
    def test_empty_cases(self):
        summary = evaluate_cases([])
        self.assertEqual(
            summary,
            EvalSummary(hit_at_k=0.0, mrr_at_k=0.0, abstention_rate=0.0,
                        total=0, answerable=0, unanswerable=0),
        )
        self.assertEqual(evaluate_abstention([]), 0.0)

    def test_aggregation_and_counts(self):
        cases = [
            EvalCase(
                question="q1",
                relevant_ids=("d1",),
                retrieved_ids=("d1", "d2"),
                answered=True,
                expected_answerable=True,
                predicted_answer="Học phí là 10 triệu.",
            ),
            EvalCase(
                question="q2",
                relevant_ids=("d3",),
                retrieved_ids=("d2", "d3"),
                answered=True,
                expected_answerable=True,
            ),
            EvalCase(
                question="q3",
                relevant_ids=(),
                retrieved_ids=("d1",),
                answered=False,
                expected_answerable=False,
            ),
        ]
        summary = evaluate_cases(cases, k=2)
        self.assertEqual(summary.hit_at_k, 1.0)
        self.assertAlmostEqual(summary.mrr_at_k, (1.0 + 0.5) / 2)
        self.assertAlmostEqual(summary.abstention_rate, 1.0 / 3.0)
        self.assertEqual(summary.total, 3)
        self.assertEqual(summary.answerable, 2)
        self.assertEqual(summary.unanswerable, 1)

    def test_k_cutoff_affects_summary(self):
        cases = [
            EvalCase(question="q", relevant_ids=("d3",), retrieved_ids=("d1", "d2", "d3")),
        ]
        summary = evaluate_cases(cases, k=3)
        self.assertEqual(summary.hit_at_k, 1.0)
        self.assertAlmostEqual(summary.mrr_at_k, 1.0 / 3.0)
        summary_k2 = evaluate_cases(cases, k=2)
        self.assertEqual(summary_k2.hit_at_k, 0.0)
        self.assertEqual(summary_k2.mrr_at_k, 0.0)

    def test_cases_with_empty_relevant_excluded_from_retrieval_average(self):
        cases = [
            EvalCase(question="q1", relevant_ids=("a",), retrieved_ids=("a",)),
            EvalCase(question="q2", relevant_ids=(), retrieved_ids=("x",), answered=True),
        ]
        summary = evaluate_cases(cases, k=5)
        self.assertEqual(summary.hit_at_k, 1.0)
        self.assertEqual(summary.mrr_at_k, 1.0)
        self.assertEqual(summary.total, 2)

    def test_abstention_uses_answered_flag_when_no_predicted_text(self):
        cases = [
            EvalCase(question="q1", relevant_ids=("a",), retrieved_ids=("a",), answered=True),
            EvalCase(question="q2", relevant_ids=("a",), retrieved_ids=("a",), answered=False),
            EvalCase(question="q3", relevant_ids=("a",), retrieved_ids=("a",)),
        ]
        self.assertAlmostEqual(evaluate_cases(cases).abstention_rate, 2.0 / 3.0)
        self.assertAlmostEqual(evaluate_abstention(cases), 2.0 / 3.0)

    def test_explicit_answered_flag_overrides_prediction(self):
        for answered, prediction, rate in (
            (True, "Tôi không biết.", 0.0),
            (False, "Trả lời.", 1.0),
        ):
            with self.subTest(answered=answered):
                cases = [EvalCase(question="q", relevant_ids=(), answered=answered,
                                  predicted_answer=prediction)]
                self.assertEqual(evaluate_cases(cases).abstention_rate, rate)
                self.assertEqual(evaluate_abstention(cases), rate)

    def test_unspecified_answered_flag_infers_from_prediction(self):
        for prediction, rate in (
            ("Trả lời.", 0.0),
            ("Tôi không biết.", 1.0),
            ("  ", 1.0),
            (None, 1.0),
        ):
            with self.subTest(prediction=prediction):
                cases = [EvalCase(question="q", relevant_ids=(), predicted_answer=prediction)]
                self.assertEqual(evaluate_cases(cases).abstention_rate, rate)
                self.assertEqual(evaluate_abstention(cases), rate)

    def test_custom_no_answer_text_in_summary(self):
        cases = [EvalCase(question="q", relevant_ids=("a",), predicted_answer="xin lỗi không rõ")]
        self.assertEqual(evaluate_cases(cases, no_answer_text="Xin lỗi, không rõ.").abstention_rate, 1.0)
        self.assertEqual(evaluate_cases(cases).abstention_rate, 0.0)

    def test_evaluate_abstention_matches_summary(self):
        cases = [
            EvalCase(question="q1", relevant_ids=(), answered=True, predicted_answer="Trả lời."),
            EvalCase(question="q2", relevant_ids=(), answered=False, predicted_answer="Trả lời."),
        ]
        self.assertEqual(evaluate_abstention(cases), evaluate_cases(cases).abstention_rate)

    def test_invalid_k_raises(self):
        with self.assertRaises(ValueError):
            evaluate_cases([], k=0)
        with self.assertRaises(ValueError):
            evaluate_retrieval([], k=0)

    def test_to_dict_and_frozen_slots(self):
        summary = EvalSummary(hit_at_k=0.5, mrr_at_k=0.25, abstention_rate=0.75,
                              total=4, answerable=3, unanswerable=1)
        self.assertEqual(summary.to_dict(), {
            "hit_at_k": 0.5,
            "mrr_at_k": 0.25,
            "abstention_rate": 0.75,
            "total": 4,
            "answerable": 3,
            "unanswerable": 1,
        })
        self.assertEqual(set(summary.to_dict()), {
            "hit_at_k", "mrr_at_k", "abstention_rate", "total", "answerable", "unanswerable",
        })
        with self.assertRaises(Exception):
            summary.hit_at_k = 1.0  # type: ignore[misc]
        with self.assertRaises(Exception):
            EvalCase(question="q", relevant_ids=()).question = "x"  # type: ignore[misc]

    def test_case_defaults(self):
        case = EvalCase(question="q", relevant_ids=("a",))
        self.assertEqual(case.retrieved_ids, ())
        self.assertIsNone(case.answered)
        self.assertTrue(case.expected_answerable)
        self.assertIsNone(case.predicted_answer)


class EvaluateRetrievalTests(unittest.TestCase):
    def test_retrieval_only_ignores_abstention(self):
        cases = [
            EvalCase(question="q1", relevant_ids=("a",), retrieved_ids=("b", "a"), answered=False),
            EvalCase(question="q2", relevant_ids=("c",), retrieved_ids=("c",), answered=True),
        ]
        summary = evaluate_retrieval(cases, k=2)
        self.assertEqual(summary.hit_at_k, 1.0)
        self.assertAlmostEqual(summary.mrr_at_k, (0.5 + 1.0) / 2)
        self.assertEqual(summary.abstention_rate, 0.0)
        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.answerable, 2)
        self.assertEqual(summary.unanswerable, 0)

    def test_all_empty_relevant_returns_zeros(self):
        cases = [
            EvalCase(question="q1", relevant_ids=(), retrieved_ids=("a",)),
            EvalCase(question="q2", relevant_ids=(), retrieved_ids=("b",), expected_answerable=False),
        ]
        summary = evaluate_retrieval(cases)
        self.assertEqual(summary.hit_at_k, 0.0)
        self.assertEqual(summary.mrr_at_k, 0.0)
        self.assertEqual(summary.total, 2)
        self.assertEqual(summary.answerable, 1)
        self.assertEqual(summary.unanswerable, 1)


if __name__ == "__main__":
    unittest.main()
