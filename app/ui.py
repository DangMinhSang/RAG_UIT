"""Bilingual Streamlit research desk. Run from the repository root."""

from base64 import b64encode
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
MASTHEAD = """
<header class="research-header" lang="{language}">
  <div class="research-intro">
    <div class="research-signature"><span class="research-mark" aria-hidden="true"></span>RAG_UIT</div>
    <h1>{title}</h1>
    <p>{intro}</p>
  </div>
  <img class="archive-art" src="{art}" alt="" width="376" height="188">
</header>
"""

# st.html strips inline SVG. Render trusted, static artwork as an inert image.
_ARCHIVE_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 376 188"
  font-family="Georgia, serif" font-size="32" font-weight="600">
    <g fill="none" stroke="#6c89a6" stroke-width="1">
      <path d="M0 36h376M0 70h376M0 104h376M0 138h376M0 172h376" opacity=".28" />
      <path d="M328 12v164M354 12v164" opacity=".34" />
      <path d="M29 136h28l13-18h34m192-56h20l13-18h45" />
      <circle cx="29" cy="136" r="3" fill="#142b46" />
      <circle cx="373" cy="44" r="3" fill="#142b46" />
    </g>
    <g transform="translate(91 34) rotate(-11 60 66)">
      <path d="M0 0h99l21 21v112H0z" fill="#dce8f3" stroke="#a5bad1" />
      <path d="M99 0v21h21M18 72h84m-84 14h84m-84 14h50" fill="none" stroke="#748fab" />
      <text x="18" y="55" fill="#142b46">2013</text>
    </g>
    <g transform="translate(192 20) rotate(8 60 66)">
      <path d="M0 0h98l22 22v112H0z" fill="#204d85" stroke="#91aecb" />
      <path d="M98 0v22h22M18 72h84m-84 14h84m-84 14h45" fill="none" stroke="#aac0d8" />
      <text x="18" y="55" fill="#fff">2026</text>
      <path d="M85 116h17v36l-8.5-5-8.5 5z" fill="#e8b45f" />
    </g>
</svg>"""
_ARCHIVE_ART = "data:image/svg+xml;base64," + b64encode(_ARCHIVE_SVG.encode("utf-8")).decode("ascii")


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
    st.subheader(copy["sources"])
    if result is None or not result.citations:
        st.caption(copy["sources_idle" if result is None else "sources_empty"])
        return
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
    st.html(MASTHEAD.format(language=language, art=_ARCHIVE_ART,
                            title=escape(copy["title"]), intro=escape(copy["intro"])))

    # Keep the data source selected even when translated labels change widget IDs.
    st.session_state.workspace_mode = st.session_state.get("workspace_mode", "demo")
    with st.container(key="desk_toolbar"):
        mode_col, language_col, status_col = st.columns([1.25, 1, 1], gap="medium", vertical_alignment="center")
        with mode_col:
            mode = st.radio(copy["data_source"], ("demo", "local"), format_func=copy.__getitem__,
                            horizontal=True, key="workspace_mode", on_change=_change_mode)
        with language_col:
            st.radio("Ngôn ngữ / Language", ("vi", "en"), format_func=LANGUAGE_LABELS.__getitem__,
                     horizontal=True, key="language", on_change=_change_language)
        with status_col:
            st.html(f'<p class="desk-local-status">{escape(copy["local_workspace"])}</p>')
    demo = mode == "demo"

    # Keep reading order on narrow screens: lookup, sources, then optional guidance.
    main_col, source_col, guide_col = st.columns([2.6, 1.3, 1], gap="medium")
    with guide_col, st.container(key="guide_pane"):
        if demo:
            st.subheader(copy["examples"])
            st.caption(copy["example_hint"])
            for index, example in enumerate(DEMO_EXAMPLES[language]):
                st.button(example.label, key=f"example_{index}", on_click=_select_example,
                          args=(example.question,), width="stretch")
            st.caption(copy["demo_scope"])
            st.divider()
        with st.expander(copy["reading_guide"]):
            st.markdown(f'- {copy["reading_year"]}\n- {copy["reading_source"]}')
        if not demo:
            st.caption(copy["local_scope"])
            with st.expander(copy["setup"]):
                st.markdown(copy["setup_hint"])

    with main_col, st.container(key="query_sheet"):
        st.subheader(copy["ask"], anchor="lookup")
        if demo:
            st.caption(copy["demo_notice"])
        with st.form("lookup_form", border=False):
            question = st.text_area(
                copy["question"], key="question", height=112, max_chars=600,
                placeholder=copy["placeholder"],
            )
            submit_col, hint_col = st.columns([1, 2.8], vertical_alignment="center")
            with submit_col:
                submitted = st.form_submit_button(copy["submit"], type="primary", width="stretch")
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
        st.divider()
        if result is None:
            with st.container(key="answer_empty"):
                st.caption(copy["idle_answer"])
        else:
            st.subheader(copy["answer"])
            if result.has_answer:
                st.caption(copy["demo_answer" if demo else "review_answer"])
                st.html(render_answer(result.answer, language=language))
            else:
                st.info(result.answer)
                st.caption(copy["no_data_hint"])

    with source_col, st.container(key="source_pane"):
        _source_panel(result, copy, demo=demo)

    st.html(f'<footer class="research-footer" lang="{language}">{escape(copy["footer"])}</footer>')


if __name__ == "__main__":
    main()
