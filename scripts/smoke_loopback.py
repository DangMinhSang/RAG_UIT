"""Loopback smoke checks for the local UIT RAG stack.

Three modes, none of which print or persist secrets:

* ``--check`` (default): report local artifacts, installed dependencies, and
  loopback-safe LLM settings as JSON. No network, no model loading.
* ``--offline``: synthetic end-to-end smoke test. A stdlib stub OpenAI-compatible
  server runs on ``127.0.0.1`` with a random port; an in-memory Chroma-like
  collection, an inline sparse backend, and a flat reranker feed
  ``app.ui_service.answer_question`` through ``local_chat_client``. If FastAPI is
  importable, ``app.api.create_app`` is also exercised with ``TestClient``.
* ``--live``: open the real pipeline index and query the local Qwen endpoint.
  Refuses to load models when ``--check`` reports the setup as blocked.

Usage::

    python scripts/smoke_loopback.py --check
    python scripts/smoke_loopback.py --offline
    python scripts/smoke_loopback.py --live

Exit codes: ``--check`` 0 unless ``--require-ready`` and not ready; ``--offline``
0 only when ok else 1; ``--live`` 0 when ok else 2.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared import config as shared_config  # noqa: E402

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_LLM_TEMPERATURE = 0.0

OFFLINE_QUESTION = "Năm 2026 sinh viên được đăng ký tối đa bao nhiêu tín chỉ mỗi học kỳ?"
LIVE_QUESTION = OFFLINE_QUESTION

STUB_ANSWER = (
    "Theo quy chế mẫu năm 2026, sinh viên được đăng ký tối đa 24 tín chỉ mỗi học kỳ [1]."
)
STUB_EXCERPT = "24 tín chỉ"

# Same loopback restriction as app/ui_service.py: literal loopback IP only,
# no credentials, query, or fragment.
_LOOPBACK_URL = re.compile(
    r"https?://(?:127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?(?:/[a-zA-Z0-9._/-]*)?"
)
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")

#: Error codes surfaced by app/ui_service.LocalSetupError that are safe to print.
_SETUP_ERROR_CODES = frozenset(
    {
        "loopback_required",
        "check_llm_config",
        "key_requires_https",
        "embedding_path_required",
        "embedding_unavailable",
    }
)


# --------------------------------------------------------------------------- helpers
def _installed(name: str) -> bool:
    """Return True when an optional dependency is importable (without importing it)."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _is_loopback_url(url: object) -> bool:
    return isinstance(url, str) and bool(_LOOPBACK_URL.fullmatch(url))


def _looks_like_local_path(value: str) -> bool:
    if value.startswith((".", "~", "/", "\\")) or "\\" in value:
        return True
    return Path(value).expanduser().is_absolute()


def _hf_cache_roots() -> list[Path]:
    roots: list[Path] = []
    for env_name, suffix in (
        ("HF_HOME", ("hub",)),
        ("HUGGINGFACE_HUB_CACHE", ()),
        ("TRANSFORMERS_CACHE", ()),
    ):
        raw = os.getenv(env_name, "").strip()
        if raw:
            roots.append(Path(raw).expanduser().joinpath(*suffix))
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def _cached_model_available(repo_id: str) -> bool:
    if not _HF_REPO_ID.fullmatch(repo_id):
        return False
    folder = "models--" + repo_id.replace("/", "--")
    for root in _hf_cache_roots():
        snapshots = root / folder / "snapshots"
        if not snapshots.is_dir():
            continue
        try:
            if any(child.is_dir() for child in snapshots.iterdir()):
                return True
        except OSError:
            continue
    return False


def _model_available(value: str) -> tuple[bool, str]:
    """Check a local model directory or an offline Hugging Face cache entry."""
    if _looks_like_local_path(value):
        return Path(value).expanduser().is_dir(), "local_dir"
    return _cached_model_available(value), "hf_cache"


def _resolve_embedding_model(source, env_is_process: bool) -> tuple[str, str]:
    ui_value = str(source.get("RAG_UIT_EMBEDDING_MODEL") or "").strip()
    if ui_value:
        return ui_value, "ui_env"
    env_value = str(source.get("EMBEDDING_MODEL") or "").strip()
    if env_value:
        return env_value, "env"
    if env_is_process:
        return shared_config.get_embedding_model(), "default"
    return DEFAULT_EMBEDDING_MODEL, "default"


def _parse_temperature(raw) -> tuple[float | None, bool]:
    if raw is None or not str(raw).strip():
        return DEFAULT_LLM_TEMPERATURE, True
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(value) or not 0.0 <= value <= shared_config.MAX_TEMPERATURE:
        return None, False
    return value, True


# --------------------------------------------------------------------------- environment check
def check_environment(env=None) -> dict:
    """Report local readiness as a JSON-safe dict without loading models or secrets."""
    env_is_process = env is None
    source = os.environ if env_is_process else env
    blocked: list[str] = []

    vector_dir = Path(shared_config.VECTOR_STORE_DIR) / "chroma"
    vector_exists = vector_dir.is_dir()
    if not vector_exists:
        blocked.append("vector_dir_missing")

    bm25_path = Path(shared_config.BM25_INDEX_PATH)
    bm25_exists = bm25_path.is_file()
    if not bm25_exists:
        blocked.append("bm25_missing")

    embedding_model, embedding_source = _resolve_embedding_model(source, env_is_process)
    embedding_available, embedding_store = _model_available(embedding_model)
    if not embedding_available:
        blocked.append("embedding_missing")

    explicit_reranker = str(source.get("RAG_UIT_RERANKER_MODEL") or "").strip()
    if explicit_reranker:
        reranker_model = explicit_reranker
        reranker_available, reranker_store = _model_available(reranker_model)
        if not reranker_available:
            blocked.append("reranker_missing")
    else:
        reranker_model = DEFAULT_RERANKER_MODEL
        reranker_available, reranker_store = _model_available(reranker_model)

    chromadb_installed = _installed("chromadb")
    if not chromadb_installed:
        blocked.append("chromadb_missing")
    rank_bm25_installed = _installed("rank_bm25")
    if not rank_bm25_installed:
        blocked.append("rank_bm25_missing")

    base_url = str(source.get("LLM_BASE_URL") or "").strip() or None
    loopback_ok = base_url is not None and _is_loopback_url(base_url)
    if base_url is None:
        blocked.append("llm_base_url_missing")
    elif not loopback_ok:
        blocked.append("llm_loopback_required")
    model = str(source.get("LLM_MODEL") or "").strip() or shared_config.DEFAULT_LLM_MODEL
    temperature, temperature_ok = _parse_temperature(source.get("LLM_TEMPERATURE"))
    if not temperature_ok:
        blocked.append("llm_config_invalid")
    api_key_present = bool(str(source.get("LLM_API_KEY") or "").strip())

    explicit_collection = str(source.get("COLLECTION_NAME") or "").strip()
    collection = explicit_collection if explicit_collection and not env_is_process else shared_config.get_collection_name()

    return {
        "mode": "check",
        "ready": not blocked,
        "blocked": blocked,
        "collection": collection,
        "vector_dir": {"path": str(vector_dir), "exists": vector_exists},
        "bm25": {"path": str(bm25_path), "exists": bm25_exists},
        "embedding": {
            "model": embedding_model,
            "available": embedding_available,
            "source": embedding_source,
            "storage": embedding_store,
        },
        "reranker": {
            "model": reranker_model,
            "available": reranker_available,
            "explicit": bool(explicit_reranker),
            "storage": reranker_store,
        },
        "deps": {
            "chromadb_installed": chromadb_installed,
            "rank_bm25_installed": rank_bm25_installed,
        },
        "llm": {
            "base_url": base_url,
            "model": model,
            "temperature": temperature,
            "loopback_ok": loopback_ok,
            "api_key_present": api_key_present,
        },
    }


# --------------------------------------------------------------------------- env patching
@contextmanager
def _patched_env(updates: dict[str, str], *, remove: tuple[str, ...] = ()):
    sentinel = object()
    keys = set(updates) | set(remove)
    saved = {key: os.environ.get(key, sentinel) for key in keys}
    try:
        for key in remove:
            os.environ.pop(key, None)
        for key, value in updates.items():
            os.environ[key] = value
        yield
    finally:
        for key, old in saved.items():
            if old is sentinel:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


@contextmanager
def _url_override(url: str | None):
    if url is None:
        yield
    else:
        with _patched_env({"LLM_BASE_URL": url}):
            yield


# --------------------------------------------------------------------------- stub server
def _start_stub_server() -> dict:
    """Start a loopback OpenAI-compatible stub and return its handle."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests: list[dict] = []

    class StubHandler(BaseHTTPRequestHandler):
        server_version = "SmokeStub/1.0"

        def log_message(self, format, *args):  # noqa: A002 - silence access logs
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):  # noqa: N802 - http.server API
            path = self.path.split("?", 1)[0]
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "invalid_json"})
                return
            if not isinstance(payload, dict):
                payload = {}
            messages = payload.get("messages")
            safe_messages = [
                {"role": item.get("role"), "content": item.get("content")}
                for item in (messages if isinstance(messages, list) else [])
                if isinstance(item, dict)
            ]
            authorization = self.headers.get("Authorization")
            requests.append(
                {
                    "method": "POST",
                    "path": self.path,
                    "model": payload.get("model"),
                    "temperature": payload.get("temperature"),
                    "messages": safe_messages,
                    "has_authorization": authorization is not None,
                    # Never echo or store the header value.
                    "authorization": "redacted" if authorization is not None else None,
                }
            )
            content = json.dumps(
                {
                    "has_answer": True,
                    "answer": STUB_ANSWER,
                    "citations": [{"index": 1, "excerpt": STUB_EXCERPT}],
                },
                ensure_ascii=False,
            )
            model = payload.get("model")
            self._send_json(
                200,
                {
                    "id": "chatcmpl-smoke",
                    "object": "chat.completion",
                    "created": 0,
                    "model": model if isinstance(model, str) else "",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                },
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    server.requests = requests  # type: ignore[attr-defined]
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()

    def shutdown() -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    return {
        "base_url": f"http://127.0.0.1:{port}/v1",
        "port": port,
        "requests": requests,
        "shutdown": shutdown,
    }


def _http_get(url: str, *, timeout: float = 10.0) -> tuple[int, str]:
    """Plain GET that ignores every proxy environment variable."""
    import urllib.error
    import urllib.request

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(url, method="GET")
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


# --------------------------------------------------------------------------- synthetic offline fixtures
class _FakeCollection:
    """Minimal Chroma collection surface used by ChromaDenseSearch."""

    def __init__(self, chunks) -> None:
        self._chunks = tuple(chunks)

    def count(self) -> int:
        return len(self._chunks)

    def query(self, query_embeddings, n_results, include=None) -> dict:
        rows = self._chunks[:n_results]
        return {
            "ids": [[chunk.chunk_id for chunk in rows]],
            "documents": [[chunk.text for chunk in rows]],
            "metadatas": [[dict(chunk.metadata) for chunk in rows]],
        }


class _InlineSparse:
    """Minimal lexical backend without rank_bm25."""

    def __init__(self, chunks) -> None:
        self._chunks = tuple(chunks)

    def search(self, query: str, limit: int) -> list:
        if limit <= 0:
            return []
        from app.query_normalization import tokenize

        terms = set(tokenize(query))
        if not terms:
            return []
        scored = []
        for chunk in self._chunks:
            overlap = len(terms & set(tokenize(chunk.text)))
            if overlap:
                scored.append((overlap, chunk.chunk_id, chunk))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [chunk for _, _, chunk in scored[:limit]]


class _FlatReranker:
    def score(self, pairs) -> list[float]:
        return [1.0 for _ in pairs]


def _offline_chunks() -> list:
    """Load the 2026 mock chunk from data/mock_chunks.jsonl, else build an equivalent Chunk."""
    try:
        from data_pipeline.chunking import load_chunks

        loaded = load_chunks(shared_config.DEFAULT_MOCK_CHUNKS_PATH)
    except Exception:
        loaded = []
    selected = [chunk for chunk in loaded if chunk.chunk_id == "mock_pdf_2026"]
    if selected:
        return selected

    from shared.schema import Chunk

    return [
        Chunk(
            chunk_id="mock_pdf_2026",
            text=(
                "Tài liệu mẫu (mock): Quy chế đào tạo cập nhật năm 2026 áp dụng từ học kỳ 1 "
                "năm học 2026-2027, sinh viên đăng ký tối đa 24 tín chỉ mỗi học kỳ, học phí "
                "tính theo tín chỉ là 550.000 đồng/tín chỉ và thời gian tối đa hoàn thành "
                "chương trình là 6 năm."
            ),
            status="active",
            published_date="2026-09-01",
            metadata={
                "title": "Quy chế đào tạo cập nhật năm 2026",
                "source_name": "daa.uit.edu.vn",
                "source_type": "pdf",
                "source_url": "https://daa.uit.edu.vn/sites/daa/files/mock-quy-che-dao-tao-2026.pdf",
                "authority_level": "high",
                "effective_year": 2026,
                "status": "active",
                "published_date": "2026-09-01",
            },
        )
    ]


def _offline_api_check(retriever, ui_service) -> tuple[dict | None, bool, str | None]:
    """Exercise app.api via TestClient when FastAPI and app.api are available."""
    try:
        from app.api import create_app
        from fastapi.testclient import TestClient
    except Exception as exc:  # missing fastapi or app.api not ready yet
        return None, True, type(exc).__name__

    try:
        application = create_app(
            retriever_factory=lambda: retriever,
            llm_factory=lambda: ui_service.local_chat_client(),
        )
        client = TestClient(application)
        try:
            health = client.get("/health")
            query = client.post(
                "/query", json={"question": OFFLINE_QUESTION, "language": "vi"}
            )
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        try:
            body = query.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        answer = body.get("answer") if isinstance(body.get("answer"), str) else ""
        errors = []
        if health.status_code != 200:
            errors.append("api_health_status")
        if query.status_code != 200:
            errors.append("api_query_status")
        if body.get("has_answer") is not True:
            errors.append("api_has_answer_false")
        if "24" not in answer:
            errors.append("api_answer_missing_24")
        report = {
            "health_status": health.status_code,
            "query_status": query.status_code,
            "has_answer": body.get("has_answer") is True,
            "answer": answer,
            "citations": body.get("citations", []),
            "errors": errors,
        }
        return report, False, None
    except Exception as exc:
        return {"errors": [type(exc).__name__]}, False, type(exc).__name__


# --------------------------------------------------------------------------- offline mode
def run_offline() -> dict:
    """Run the synthetic loopback round trip; return a JSON-safe summary."""
    server = _start_stub_server()
    requests: list[dict] = server["requests"]
    try:
        chunks = _offline_chunks()
        expected = chunks[0].metadata if isinstance(chunks[0].metadata, dict) else {}
        from app.retrieval_backends import ChromaDenseSearch
        from app.retriever import Retriever

        collection = _FakeCollection(chunks)
        dense = ChromaDenseSearch(collection, lambda _query: [1.0, 0.0, 0.0, 0.0])
        retriever = Retriever(dense, _InlineSparse(chunks), _FlatReranker())

        base_url = server["base_url"]
        errors: list[str] = []
        answer = ""
        has_answer = False
        citations: list[dict] = []
        direct_requests: list[dict] = []
        api_report: dict | None = None
        skipped_api = True
        api_skip_reason: str | None = None

        with _patched_env(
            {
                "LLM_BASE_URL": base_url,
                "LLM_MODEL": shared_config.DEFAULT_LLM_MODEL,
                "LLM_TEMPERATURE": "0.0",
                "LLM_TIMEOUT": "15",
            },
            remove=("LLM_API_KEY",),
        ):
            try:
                from app import ui_service

                llm = ui_service.local_chat_client()
                result = ui_service.answer_question(
                    OFFLINE_QUESTION, retriever, llm, language="vi"
                )
                has_answer = bool(result.has_answer)
                answer = result.answer if isinstance(result.answer, str) else ""
                citations = [citation.to_dict() for citation in result.citations]
            except Exception as exc:
                errors.append(f"direct_error:{type(exc).__name__}")
            direct_requests = list(requests)
            requests.clear()
            if "direct_error" not in " ".join(errors):
                try:
                    from app import ui_service as ui_service_module

                    api_report, skipped_api, api_skip_reason = _offline_api_check(
                        retriever, ui_service_module
                    )
                except Exception as exc:
                    skipped_api = True
                    api_skip_reason = type(exc).__name__
            api_requests = list(requests)

        if api_report is not None:
            api_report["llm_requests"] = api_requests

        if not errors:
            if not has_answer:
                errors.append("has_answer_false")
            if "24" not in answer:
                errors.append("answer_missing_24")
            if len(citations) != 1:
                errors.append("citation_count")
            citation = citations[0] if citations else {}
            if citation.get("title") != expected.get("title"):
                errors.append("citation_title_mismatch")
            if citation.get("source_url") != expected.get("source_url"):
                errors.append("citation_source_url_mismatch")
            if not citation.get("excerpt"):
                errors.append("citation_excerpt_missing")
            if len(direct_requests) != 1:
                errors.append("llm_request_count")
            first = direct_requests[0] if direct_requests else {}
            if [item.get("role") for item in first.get("messages", [])] != ["system", "user"]:
                errors.append("message_roles")
            if first.get("has_authorization"):
                errors.append("authorization_sent")
            if first.get("model") != shared_config.DEFAULT_LLM_MODEL:
                errors.append("model_mismatch")
            if first.get("temperature") != 0.0:
                errors.append("temperature_mismatch")
            if api_report is not None and api_report.get("errors"):
                errors.extend(api_report["errors"])

        report = {
            "mode": "offline",
            "ok": not errors,
            "errors": errors,
            "question": OFFLINE_QUESTION,
            "answer": answer,
            "has_answer": has_answer,
            "citations": citations,
            "llm_endpoint_loopback": _is_loopback_url(base_url),
            "server_requests": direct_requests,
            "api": api_report,
            "skipped_api": skipped_api,
            "api_skip_reason": api_skip_reason,
        }
        return report
    finally:
        server["shutdown"]()


# --------------------------------------------------------------------------- live mode
def run_live() -> dict:
    """Query the real local pipeline index and local Qwen endpoint."""
    environment = check_environment()
    if not environment["ready"]:
        return {
            "mode": "live",
            "ok": False,
            "error": "not_ready",
            "blocked": list(environment["blocked"]),
            "environment": environment,
        }
    try:
        from app import ui_service
        from app.ui_service import LocalSetupError
        from shared.schema import IndexNotReadyError
    except Exception as exc:
        return {"mode": "live", "ok": False, "error": type(exc).__name__}

    try:
        llm = ui_service.local_chat_client()
        retriever = ui_service.open_local_index()
        result = ui_service.answer_question(LIVE_QUESTION, retriever, llm, language="vi")
    except LocalSetupError as exc:
        message = str(exc)
        code = message if message in _SETUP_ERROR_CODES else "local_setup_failed"
        return {"mode": "live", "ok": False, "error": code}
    except IndexNotReadyError:
        return {"mode": "live", "ok": False, "error": "index_unavailable"}
    except Exception as exc:
        return {"mode": "live", "ok": False, "error": type(exc).__name__}

    return {
        "mode": "live",
        "ok": bool(result.has_answer),
        "question": LIVE_QUESTION,
        "answer": result.answer,
        "has_answer": bool(result.has_answer),
        "citations": [citation.to_dict() for citation in result.citations],
        "environment": environment,
    }


# --------------------------------------------------------------------------- CLI
def _force_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8")
        except Exception:
            pass


def main(argv: list[str] | None = None) -> int:
    _force_utf8_stdio()
    parser = argparse.ArgumentParser(
        description="Loopback smoke checks for the local UIT RAG stack (never prints secrets)."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check",
        action="store_true",
        help="report artifacts, dependencies, and loopback settings without network (default)",
    )
    modes.add_argument(
        "--offline",
        action="store_true",
        help="run a synthetic loopback smoke test with a stub OpenAI-compatible server",
    )
    modes.add_argument(
        "--live",
        action="store_true",
        help="open the local pipeline index and query the local Qwen endpoint",
    )
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="with --check, exit 1 when the setup is not ready",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="override LLM_BASE_URL for --check/--live (must be a loopback URL)",
    )
    args = parser.parse_args(argv)

    if args.offline:
        try:
            report = run_offline()
        except OSError as exc:
            print(f"socket error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"offline smoke failed: {type(exc).__name__}", file=sys.stderr)
            return 1
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report.get("ok"):
            detail = ", ".join(report.get("errors") or []) or "unknown"
            print(f"offline smoke not ok: {detail}", file=sys.stderr)
            return 1
        return 0

    if args.live:
        with _url_override(args.url):
            report = run_live()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("ok") else 2

    env = None
    if args.url is not None:
        env = dict(os.environ)
        env["LLM_BASE_URL"] = args.url
    report = check_environment(env)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_ready and not report.get("ready"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
