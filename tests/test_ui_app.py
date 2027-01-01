import unittest
from pathlib import Path
from unittest.mock import patch

from app.generator import Citation, GenerationResult

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError as exc:
    if exc.name != "streamlit":
        raise
    AppTest = None


APP = Path(__file__).resolve().parents[1] / "app" / "ui.py"


@unittest.skipIf(AppTest is None, "Streamlit is not installed")
class StreamlitWorkspaceTests(unittest.TestCase):
    def setUp(self):
        index = patch("app.ui_service.open_local_index", side_effect=AssertionError("Do not open a real index"))
        index.start()
        self.addCleanup(index.stop)
        self.app = AppTest.from_file(str(APP))
        self.run_app()

    def run_app(self):
        self.app.run()
        self.assertFalse(self.app.exception, self.app.exception)

    def submit(self, question=None, *, button_label="Tra cứu"):
        if question is not None:
            self.app.text_area(key="question").set_value(question)
        next(button for button in self.app.button if button.label == button_label).click()
        self.run_app()

    def assert_answer_shown(self, expected):
        self.assertEqual("Câu trả lời" in [heading.value for heading in self.app.subheader], expected)

    def test_demo_examples_fill_question_without_submitting(self):
        self.assertEqual(self.app.radio(key="workspace_mode").value, "demo")
        self.assertFalse(self.app.text_area(key="question").value)
        questions = set()
        for index in range(3):
            self.app.button(key=f"example_{index}").click()
            self.run_app()
            questions.add(self.app.text_area(key="question").value)
            self.assert_answer_shown(False)
        self.assertEqual(len(questions), 3)
        self.assertNotIn("", questions)

    def test_source_pane_guides_user_before_first_lookup(self):
        self.assertIn("Nguồn đối chiếu", [heading.value for heading in self.app.subheader])
        self.assertTrue(any("Nguồn sẽ hiện" in item.value for item in self.app.caption))
        self.assertFalse(self.app.get("link_button"))

    def test_vietnamese_is_default(self):
        self.assertEqual(self.app.radio(key="language").value, "vi")
        self.assertIn("Đặt câu hỏi", [heading.value for heading in self.app.subheader])

    def test_english_switch_replaces_answer_and_localizes_abstention(self):
        self.app.button(key="example_0").click()
        self.run_app()
        self.submit()
        self.assert_answer_shown(True)

        self.app.radio(key="language").set_value("en")
        self.run_app()
        headings = [heading.value for heading in self.app.subheader]
        self.assertIn("Ask a question", headings)
        self.assertNotIn("Câu trả lời", headings)
        self.assertFalse(any(exp.label.startswith("[") for exp in self.app.expander))
        self.assertIn("Số tín chỉ tối đa", self.app.text_area(key="question").value)

        self.app.button(key="example_0").click()
        self.run_app()
        self.assertIn("2013 and 2026", self.app.text_area(key="question").value)
        self.submit(button_label="Look up")
        self.assertIn("Answer", [heading.value for heading in self.app.subheader])
        self.assertIn("[1] PDF document", [item.label for item in self.app.expander])
        rendered = "\n".join(item.proto.body for item in self.app.get("html"))
        self.assertIn("Maximum credits per semester", rendered)

        self.app.button(key="example_2").click()
        self.run_app()
        self.submit(button_label="Look up")
        self.assertIn("Not enough information", self.app.info[0].value)

    def test_english_local_setup_guidance(self):
        self.app.radio(key="language").set_value("en")
        self.run_app()
        self.app.radio(key="workspace_mode").set_value("local")
        self.run_app()
        with patch.dict("os.environ", {"LLM_BASE_URL": ""}):
            self.submit("How do I register?", button_label="Look up")
        self.assertIn("Set LLM_BASE_URL", self.app.warning[0].value)

    def test_local_citation_cards_only_link_plain_urls(self):
        self.app.radio(key="workspace_mode").set_value("local")
        self.run_app()
        result = GenerationResult("Có nguồn đối chiếu [1] [2] [3].", (
            Citation(1, "Tài liệu mẫu", "pdf", "https://example.test/policy.pdf", None, "Trích đoạn"),
            Citation(2, "Tài liệu có tham số", "pdf", "https://example.test/policy.pdf?token=private", None, "Trích đoạn"),
            Citation(3, "Tài liệu có fragment", "pdf", "https://example.test/policy.pdf#private", None, "Trích đoạn"),
        ), True)
        self.app.session_state["lookup_result"] = result
        self.run_app()
        self.assertEqual([link.proto.url for link in self.app.get("link_button")], ["https://example.test/policy.pdf"])

    def test_forum_card_qualifies_staff_role_without_relying_on_answer_text(self):
        self.app.radio(key="language").set_value("en")
        self.run_app()
        result = GenerationResult("Check the discussion [1].", (
            Citation(1, "Trao đổi mẫu", "forum", None, "2026-09-01", "Trích đoạn",
                     author_role="giang_vien_can_bo"),
        ), True)
        self.app.session_state["lookup_result"] = result
        self.run_app()
        self.assertTrue(any("Staff role inferred, not verified" in item.value for item in self.app.caption))

    def test_blank_question_shows_guidance(self):
        self.submit("   ")
        self.assert_answer_shown(False)
        self.assertIn("Nhập câu hỏi", self.app.warning[0].value)

    def test_supported_demo_renders_answer_and_sources(self):
        self.app.button(key="example_0").click()
        self.run_app()
        self.submit()
        self.assert_answer_shown(True)
        rendered = "\n".join(item.proto.body for item in self.app.get("html"))
        self.assertIn("[1]", rendered)
        sources = [item.label for item in self.app.expander if item.label.startswith("[")]
        self.assertEqual(sources, ["[1] Văn bản PDF", "[2] Văn bản PDF"])
        self.assertFalse(self.app.get("link_button"))

    def test_unsupported_demo_shows_warning(self):
        self.submit("Sao Hải Vương có bao nhiêu vệ tinh?")
        self.assertTrue(self.app.warning)
        self.assert_answer_shown(False)

    def test_switch_to_unconfigured_local_mode_clears_demo_result_and_never_falls_back(self):
        self.app.button(key="example_0").click()
        self.run_app()
        question = self.app.text_area(key="question").value
        self.submit()
        self.assert_answer_shown(True)
        self.app.radio(key="workspace_mode").set_value("local")
        self.run_app()
        self.assert_answer_shown(False)
        with patch.dict("os.environ", {"LLM_BASE_URL": ""}):
            self.submit(question)
        self.assertTrue(self.app.warning)
        self.assert_answer_shown(False)
