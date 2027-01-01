"""Local HTTP API boundary for the UIT RAG research desk."""

from __future__ import annotations

import threading
from typing import Callable, Literal

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app import ui_service
from app.generator import GenerationUnavailableError
from app.retriever import Retriever
from app.ui_service import LocalSetupError, TooManyYears, answer_question
from shared.schema import IndexNotReadyError

MAX_QUESTION_CHARS = 600

_SETUP_ERROR_CODES = frozenset(
    {
        "loopback_required",
        "check_llm_config",
        "key_requires_https",
        "embedding_path_required",
        "embedding_unavailable",
    }
)


class QueryRequest(BaseModel):
    question: str
    language: Literal["vi", "en"] = "vi"


def _setup_error_code(exc: LocalSetupError) -> str:
    message = str(exc)
    return message if message in _SETUP_ERROR_CODES else "local_setup_failed"


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


def create_app(
    *,
    retriever_factory: Callable[[], Retriever] | None = None,
    llm_factory: Callable[[], object] | None = None,
) -> FastAPI:
    application = FastAPI()
    lock = threading.Lock()
    missing = object()
    cached_llm: object = missing
    cached_retriever: object = missing

    def resolve_llm_factory() -> Callable[[], object]:
        return llm_factory if llm_factory is not None else ui_service.local_chat_client

    def resolve_retriever_factory() -> Callable[[], Retriever]:
        return retriever_factory if retriever_factory is not None else ui_service.open_local_index

    def load_instances() -> tuple[Retriever, object]:
        nonlocal cached_llm, cached_retriever
        with lock:
            if cached_llm is missing:
                cached_llm = resolve_llm_factory()()
            if cached_retriever is missing:
                cached_retriever = resolve_retriever_factory()()
            return cached_retriever, cached_llm  # type: ignore[return-value]

    async def invalid_request(_request, _exc):
        return _error(422, "invalid_request")

    application.add_exception_handler(RequestValidationError, invalid_request)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/query")
    def query(payload: QueryRequest):
        question = payload.question.strip()
        if not question:
            return _error(422, "question_required")
        if len(question) > MAX_QUESTION_CHARS:
            return _error(422, "question_too_long")
        try:
            retriever, llm = load_instances()
            result = answer_question(question, retriever, llm, language=payload.language)
        except LocalSetupError as exc:
            return _error(503, _setup_error_code(exc))
        except GenerationUnavailableError:
            return _error(503, "llm_unavailable")
        except IndexNotReadyError:
            return _error(503, "index_unavailable")
        except TooManyYears:
            return _error(422, "too_many_years")
        except Exception:
            return _error(502, "generation_failed")
        return result.to_dict()

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
