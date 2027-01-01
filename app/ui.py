"""Bilingual Streamlit research desk. Run from the repository root."""

from html import escape
from pathlib import Path

import streamlit as st

from app.generator import GenerationResult
from app.prompting import AnswerLanguage
from app.ui_service import (
    DEMO_EXAMPLES,
    MAX_UI_YEARS,
    DemoQuestionUnavailable,
    LocalSetupError,
    TooManyYears,
    answer_demo,
    answer_question,
    local_chat_client,
    open_local_index,
    render_answer,
)
from app.ui_text import LANGUAGE_LABELS, interface_text
from shared.schema import IndexNotReadyError, source_url_host

_SOURCE_LABEL_KEYS = {"pdf": "pdf", "forum": "forum", "facebook": "facebook",
                      "facebook_post": "facebook", "html": "web", "web": "web"}
HERO = """
<header class="research-header" lang="{language}">
  <div class="research-signature"><span class="research-mark" aria-hidden="true"></span>RAG_UIT</div>
  <div class="research-intro">
    <div>
      <h1>{title}</h1>
      <p>{intro}</p>
    </div>
    <div class="archive-art" aria-hidden="true">
      <div class="archive-card archive-card-a"><span>2013</span><i></i><i></i></div>
      <div class="archive-card archive-card-b"><span>2026</span><i></i><i></i></div>
      <div class="archive-tab"></div>
    </div>
  </div>
</header>
"""


def _clear_result() -> None:
    st.session_state.pop("lookup_result", None)


def _change_language() -> None:
    # Preserve server-known input when translated labels change widget identity.
    st.session_state.question = st.session_state.get("question", "")
    _clear_result()


def _select_example(question: str) -> None:
    st.session_state.question = question
    _clear_result()


def _change_mode() -> None:
    st.session_state.question = ""
    st.session_state.pop("local_retriever", None)
    _clear_result()


def _lookup(question: str, *, demo: bool, language: AnswerLanguage) -> GenerationResult:
    if demo:
        return answer_demo(question, language=language)
    model = local_chat_client()
    if "local_retriever" not in st.session_state:
        st.session_state.local_retriever = open_local_index()
    return answer_question(question, st.session_state.local_retriever, model, language=language)


def _source_panel(result: GenerationResult | None, copy: dict[str, str], *, demo: bool) -> None:
    if result is None or not result.citations:
        return
    st.subheader(copy["sources"])
    st.caption(copy["source_note"])
    for source in result.citations:
        label = copy[_SOURCE_LABEL_KEYS.get(source.source_type, "other_source")]
        with st.expander(f"[{source.index}] {label}"):
            st.text(source.title)
            if source.published_date:
                st.caption(f'{copy["published"]} {source.published_date}')
            if source.source_type == "forum":
                if source.author_role == "giang_vien_can_bo":
                    st.caption(copy["forum_staff"])
                elif source.author_role == "sinh_vien":
                    st.caption(copy["forum_student"])
                else:
                    st.caption(copy["forum_member"])
            if source.excerpt:
                st.text(source.excerpt)
            if demo:
                st.caption(copy["demo_source"])
            elif (source.source_url and "?" not in source.source_url and "#" not in source.source_url
                  and source_url_host(source.source_url) is not None):
                st.link_button(copy["open_source"], source.source_url)
            else:
                st.caption(copy["no_source_link"])


def main() -> None:
    language: AnswerLanguage = st.session_state.get("language", "vi")
    copy = interface_text(language)
    st.set_page_config(page_title=copy["title"], layout="wide", initial_sidebar_state="collapsed")
    styles = Path(__file__).with_name("ui.css").read_text(encoding="utf-8")
    st.html(f"<style>{styles}</style>")
    st.radio("Ngôn ngữ / Language", ("vi", "en"), format_func=LANGUAGE_LABELS.__getitem__,
             horizontal=True, key="language", on_change=_change_language)
    st.html(HERO.format(language=language, title=escape(copy["title"]), intro=escape(copy["intro"])))

    # Keep data source selected even when older Streamlit versions change widget IDs for translated labels.
    mode = st.session_state.get("workspace_mode", "demo")
    st.session_state.workspace_mode = mode
    demo = mode == "demo"
    main_col, side_col = st.columns([2.05, 1], gap="large")

    with main_col:
        st.subheader(copy["ask"])
        if demo:
            st.caption(copy["demo_notice"])
            with st.expander(copy["examples"]):
                for index, example in enumerate(DEMO_EXAMPLES[language]):
                    st.button(example.label, key=f"example_{index}", on_click=_select_example,
                              args=(example.question,), use_container_width=True)
        with st.form("lookup_form", border=False):
            question = st.text_area(
                copy["question"], key="question", height=112, max_chars=600,
                placeholder=copy["placeholder"],
            )
            submit_col, hint_col = st.columns([1, 3])
            with submit_col:
                submitted = st.form_submit_button(copy["submit"], type="primary", use_container_width=True)
            with hint_col:
                st.caption(copy["year_hint"])

        if submitted:
            _clear_result()
            if not question.strip():
                st.warning(copy["blank"])
            else:
                try:
                    with st.spinner(copy["working"]):
                        st.session_state.lookup_result = _lookup(question.strip(), demo=demo, language=language)
                except DemoQuestionUnavailable:
                    st.warning(copy["demo_unsupported"])
                except LocalSetupError as exc:
                    st.warning(copy.get(str(exc), copy["lookup_failed"]))
                except TooManyYears:
                    st.warning(copy["too_many_years"].format(years=MAX_UI_YEARS))
                except IndexNotReadyError:
                    st.warning(copy["index_unavailable"])
                except Exception:
                    st.error(copy["lookup_failed"])

        result = st.session_state.get("lookup_result")
        if result is not None:
            st.subheader(copy["answer"])
            if demo:
                st.caption(copy["demo_answer"])
            if result.has_answer:
                st.html(render_answer(result.answer, language=language))
            else:
                st.info(result.answer)
                st.caption(copy["no_data_hint"])

    with side_col:
        st.subheader(copy["scope"])
        st.radio(copy["data_source"], ("demo", "local"), format_func=copy.__getitem__,
                 key="workspace_mode", on_change=_change_mode)
        if demo:
            st.caption(copy["demo_scope"])
        else:
            st.caption(copy["local_scope"])
            with st.expander(copy["setup"]):
                st.markdown(copy["setup_hint"])
        _source_panel(result, copy, demo=demo)

    st.html(f'<footer class="research-footer" lang="{language}">{escape(copy["footer"])}</footer>')


if __name__ == "__main__":
    main()
