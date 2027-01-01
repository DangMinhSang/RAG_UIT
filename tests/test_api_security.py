"""Security boundary tests for the local fastapi app (offline, no outbound network)."""

import os
import unittest
from unittest.mock import Mock, patch

try:
    import httpx
    from fastapi.testclient import TestClient
    from app.api import MAX_QUESTION_CHARS, create_app
except ModuleNotFoundError as exc:
    if exc.name not in {"fastapi", "httpx", "starlette", "pydantic"}:
        raise
    TestClient = None
    httpx = None

from app.retriever import RetrievalHit
from app.ui_service import LocalSetupError
from data_pipeline.chunking import load_chunks
from shared.config import DEFAULT_MOCK_CHUNKS_PATH

QUESTION = "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"
CITATION_KEYS = {"index", "title", "source_type", "source_url", "published_date", "excerpt"}
SETUP_ERROR_CODES = frozenset(
    {
        "loopback_required",
        "check_llm_config",
        "key_requires_https",
        "embedding_path_required",
        "embedding_unavailable",
    }
)


class FakeRetriever:
    def __init__(self, hits=(), error=None):
        self.hits = list(hits)
        self.error = error

    def retrieve(self, query):
        if self.error is not None:
            raise self.error
        return list(self.hits)

    def retrieve_by_year(self, query):
        if self.error is not None:
            raise self.error
        return ()


class FakeLLM:
    def __init__(self, response='{"has_answer": false}', error=None):
        self.response = response
        self.error = error
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return self.response


def _forum_chunk():
    return next(chunk for chunk in load_chunks(DEFAULT_MOCK_CHUNKS_PATH)
                if chunk.chunk_id == "mock_forum_teacher_2026")


def _hit(chunk=None):
    return RetrievalHit(chunk or _forum_chunk(), 1.0, 0.0, 1.0)


def _client(*, hits=(), llm=None, retriever_factory=None, llm_factory=None):
    if retriever_factory is None:
        retriever_factory = Mock(return_value=FakeRetriever(hits))
    if llm_factory is None:
        llm_factory = Mock(return_value=FakeLLM() if llm is None else llm)
    return TestClient(create_app(retriever_factory=retriever_factory, llm_factory=llm_factory))


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class ErrorLeakTests(unittest.TestCase):
    def _assert_no_leak(self, response, *needles):
        for needle in ("supersecret", "LLM_API_KEY", "/abs/secret", "PRIVATE-QUESTION", *needles):
            self.assertNotIn(needle, response.text)

    def test_unknown_local_setup_error_is_generic_and_hides_secret_and_path(self):
        for side in ("retriever", "llm"):
            with self.subTest(side=side):
                kwargs = {
                    "retriever_factory": Mock(return_value=FakeRetriever()),
                    "llm_factory": Mock(return_value=FakeLLM()),
                }
                kwargs[f"{side}_factory"] = Mock(
                    side_effect=LocalSetupError("/abs/secret LLM_API_KEY=supersecret")
                )
                response = TestClient(create_app(**kwargs)).post(
                    "/query", json={"question": "PRIVATE-QUESTION"}
                )
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json().get("detail"), "local_setup_failed")
                self._assert_no_leak(response)

    def test_runtime_error_during_generation_is_generic_502(self):
        cases = (
            ("llm raises", {"llm": FakeLLM(error=RuntimeError("LLM_API_KEY=supersecret"))}),
            ("retriever raises", {"retriever_factory": Mock(
                return_value=FakeRetriever(error=RuntimeError("LLM_API_KEY=supersecret")))
            }),
        )
        for name, kwargs in cases:
            with self.subTest(name=name):
                kwargs = dict(kwargs)
                if "llm" in kwargs:
                    kwargs["retriever_factory"] = Mock(return_value=FakeRetriever([_hit()]))
                    kwargs["llm_factory"] = Mock(return_value=kwargs.pop("llm"))
                client = _client(**kwargs)
                response = client.post("/query", json={"question": "PRIVATE-QUESTION"})
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json().get("detail"), "generation_failed")
                self._assert_no_leak(response)

    def test_generator_failure_is_generic_502(self):
        with patch("app.ui_service.generate", side_effect=RuntimeError("LLM_API_KEY=supersecret")):
            client = _client(hits=[_hit()])
            response = client.post("/query", json={"question": "PRIVATE-QUESTION"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json().get("detail"), "generation_failed")
        self._assert_no_leak(response)

    def test_citations_drop_author_role_and_model_extra_keys(self):
        llm = FakeLLM(
            '{"has_answer": true, "answer": "Tối đa 24 tín chỉ [1].", '
            '"citations": [{"index": 1, "excerpt": "24 tín chỉ", '
            '"author_role": "model-role", "secret_extra": "LEAK"}]}'
        )
        client = _client(hits=[_hit()], llm=llm)
        response = client.post("/query", json={"question": QUESTION})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(len(body["citations"]), 1)
        self.assertEqual(set(body["citations"][0]), CITATION_KEYS)
        for forbidden in ("author_role", "giang_vien_can_bo", "Nguyen Van Gia Su",
                          "model-role", "secret_extra", "LEAK"):
            self.assertNotIn(forbidden, response.text)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class DefaultLlmLoopbackGuardTests(unittest.TestCase):
    def _post_with_env(self, env):
        application = create_app(retriever_factory=Mock(return_value=FakeRetriever()))
        original_send = httpx.Client.send

        def guarded_send(self, request, *args, **kwargs):
            # TestClient itself inherits httpx.Client.send; only its in-process
            # transport target is allowed. Every outbound host is forbidden.
            if request.url.host != "testserver":
                raise AssertionError("network call attempted")
            return original_send(self, request, *args, **kwargs)

        def forbidden_stream(*args, **kwargs):
            raise AssertionError("network call attempted")

        with patch.dict(os.environ, env, clear=True), \
                patch.object(httpx.Client, "send", guarded_send), \
                patch.object(httpx, "stream", forbidden_stream):
            client = TestClient(application)
            return client.post("/query", json={"question": QUESTION})

    def test_default_llm_factory_rejects_unsafe_urls_without_network(self):
        cases = (
            ("non_loopback", {"LLM_BASE_URL": "https://example.test/v1"},
             ("example.test", "secret", "token", "frag")),
            ("credentials", {"LLM_BASE_URL": "http://user:secret@127.0.0.1:8000/v1"},
             ("secret", "user:", "token", "frag")),
            ("query", {"LLM_BASE_URL": "http://127.0.0.1:8000/v1?token=secret"},
             ("secret", "token", "frag")),
            ("fragment", {"LLM_BASE_URL": "http://127.0.0.1:8000/v1#frag"},
             ("frag", "secret", "token")),
            ("api_key_over_plain_http", {
                "LLM_BASE_URL": "http://127.0.0.1:8000/v1",
                "LLM_API_KEY": "secret",
            }, ("secret", "token", "frag")),
        )
        for name, env, needles in cases:
            with self.subTest(name=name):
                response = self._post_with_env(env)
                self.assertEqual(response.status_code, 503, response.text)
                self.assertIn(response.json().get("detail"), SETUP_ERROR_CODES)
                for needle in (*needles, "127.0.0.1", "example.test:", "8000"):
                    if needle == "example.test:" and name != "non_loopback":
                        continue
                    self.assertNotIn(needle, response.text)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class ValidationBeforeFactoriesTests(unittest.TestCase):
    def _app(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever factory invoked"))
        llm_factory = Mock(side_effect=AssertionError("llm factory invoked"))
        return TestClient(create_app(retriever_factory=retriever_factory, llm_factory=llm_factory)), \
            retriever_factory, llm_factory

    def test_blank_and_whitespace_rejected_before_factories(self):
        client, retriever_factory, llm_factory = self._app()
        for question in ("", "   ", "\t\n  "):
            with self.subTest(question=repr(question)):
                response = client.post("/query", json={"question": question})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json().get("detail"), "question_required")
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_too_long_rejected_before_factories(self):
        self.assertEqual(MAX_QUESTION_CHARS, 600)
        client, retriever_factory, llm_factory = self._app()
        for question in ("a" * (MAX_QUESTION_CHARS + 1),
                         "  " + "a" * (MAX_QUESTION_CHARS + 1) + "  "):
            with self.subTest(length=len(question)):
                response = client.post("/query", json={"question": question})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json().get("detail"), "question_too_long")
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_exactly_600_stripped_chars_reaches_fake_llm(self):
        llm = FakeLLM('{"has_answer": false}')
        retriever_factory = Mock(return_value=FakeRetriever([_hit()]))
        llm_factory = Mock(return_value=llm)
        client = TestClient(create_app(
            retriever_factory=retriever_factory, llm_factory=llm_factory,
        ))
        question = "  " + "a" * MAX_QUESTION_CHARS + "  "
        response = client.post("/query", json={"question": question})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(question.strip()), MAX_QUESTION_CHARS)
        self.assertEqual(len(llm.prompts), 1)
        retriever_factory.assert_called_once_with()
        llm_factory.assert_called_once_with()


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class CorsTests(unittest.TestCase):
    def setUp(self):
        self.client = _client()
        self.origin = {"Origin": "https://evil.example"}

    def _assert_no_permissive_cors(self, response):
        headers = {key.lower(): value for key, value in response.headers.items()}
        allow_origin = headers.get("access-control-allow-origin")
        self.assertNotEqual(allow_origin, "*")
        self.assertIsNone(allow_origin)
        self.assertNotEqual(headers.get("access-control-allow-credentials", "").lower(), "true")

    def test_health_has_no_cors_headers(self):
        response = self.client.get("/health", headers=self.origin)
        self.assertEqual(response.status_code, 200)
        self._assert_no_permissive_cors(response)

    def test_query_has_no_cors_headers(self):
        response = self.client.post("/query", json={"question": QUESTION}, headers=self.origin)
        self.assertEqual(response.status_code, 200, response.text)
        self._assert_no_permissive_cors(response)

    def test_preflight_has_no_wildcard_cors(self):
        preflight = {
            **self.origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        }
        response = self.client.options("/query", headers=preflight)
        self._assert_no_permissive_cors(response)
        self.assertNotEqual(
            response.headers.get("access-control-allow-origin"), "*"
        )

    def test_query_error_has_no_cors_headers(self):
        response = self.client.post("/query", json={"question": "   "}, headers=self.origin)
        self.assertEqual(response.status_code, 422)
        self._assert_no_permissive_cors(response)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class MethodAndShapeTests(unittest.TestCase):
    def test_get_query_is_405(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever factory invoked"))
        llm_factory = Mock(side_effect=AssertionError("llm factory invoked"))
        client = TestClient(create_app(
            retriever_factory=retriever_factory, llm_factory=llm_factory,
        ))
        response = client.get("/query")
        self.assertEqual(response.status_code, 405)
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_bad_language_rejected_without_echo_or_factories(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever factory invoked"))
        llm_factory = Mock(side_effect=AssertionError("llm factory invoked"))
        client = TestClient(create_app(
            retriever_factory=retriever_factory, llm_factory=llm_factory,
        ))
        response = client.post(
            "/query", json={"question": "PRIVATE-QUESTION", "language": "fr"}
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("PRIVATE-QUESTION", response.text)
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_missing_question_rejected_without_factories(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever factory invoked"))
        llm_factory = Mock(side_effect=AssertionError("llm factory invoked"))
        client = TestClient(create_app(
            retriever_factory=retriever_factory, llm_factory=llm_factory,
        ))
        for body in ({}, {"language": "vi"}):
            with self.subTest(body=body):
                response = client.post("/query", json=body)
                self.assertEqual(response.status_code, 422)
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_non_string_question_rejected_without_echo_or_factories(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever factory invoked"))
        llm_factory = Mock(side_effect=AssertionError("llm factory invoked"))
        client = TestClient(create_app(
            retriever_factory=retriever_factory, llm_factory=llm_factory,
        ))
        for question in (123, None, ["PRIVATE-QUESTION"], True, {"q": "PRIVATE-QUESTION"}):
            with self.subTest(question=question):
                response = client.post("/query", json={"question": question})
                self.assertEqual(response.status_code, 422)
                self.assertNotIn("PRIVATE-QUESTION", response.text)
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class SuccessResponseTests(unittest.TestCase):
    def test_success_exposes_only_safe_citation_fields(self):
        chunk = _forum_chunk()
        metadata = chunk.metadata
        self.assertIn("author_role", metadata)
        self.assertEqual(metadata["source_type"], "forum")
        llm = FakeLLM(
            '{"has_answer": true, "answer": "Tối đa 24 tín chỉ [1].", '
            '"citations": [{"index": 1, "excerpt": "24 tín chỉ"}]}'
        )
        client = _client(hits=[_hit(chunk)], llm=llm)
        response = client.post("/query", json={"question": QUESTION})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"answer", "citations", "has_answer"})
        self.assertTrue(body["has_answer"])
        self.assertEqual(body["answer"], "Tối đa 24 tín chỉ [1].")
        self.assertEqual(len(body["citations"]), 1)
        citation = body["citations"][0]
        self.assertEqual(set(citation), CITATION_KEYS)
        self.assertEqual(citation["index"], 1)
        self.assertEqual(citation["title"], metadata["title"])
        self.assertEqual(citation["source_type"], "forum")
        self.assertEqual(citation["source_url"], metadata["source_url"])
        self.assertEqual(citation["published_date"], chunk.published_date)
        self.assertIn(citation["excerpt"], " ".join(chunk.text.split()))
        for forbidden in ("author_role", "giang_vien_can_bo", "Nguyen Van Gia Su",
                          "author_name", "authority_level"):
            self.assertNotIn(forbidden, response.text)


if __name__ == "__main__":
    unittest.main()
