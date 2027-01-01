import os
import threading
import time
import unittest
from unittest.mock import Mock, patch

try:
    from fastapi.testclient import TestClient
    from app.api import MAX_QUESTION_CHARS, QueryRequest, app as module_app, create_app
except ModuleNotFoundError as exc:
    if exc.name not in {"fastapi", "httpx", "starlette", "pydantic"}:
        raise
    TestClient = None

from app.generator import Citation, GenerationResult, GenerationUnavailableError
from app.prompting import SYSTEM_PROMPT, split_prompt_messages
from app.retriever import RetrievalHit
from app.ui_service import LocalSetupError, TooManyYears
from shared.schema import Chunk, IndexNotReadyError

CITATION_KEYS = {"index", "title", "source_type", "source_url", "published_date", "excerpt"}


class FakeRetriever:
    def __init__(self, hits=()):
        self.hits = list(hits)
        self.queries = []

    def retrieve(self, query):
        self.queries.append(query)
        return list(self.hits)

    def retrieve_by_year(self, query):
        self.queries.append(query)
        return ()


class FakeLLM:
    def __init__(self, response='{"has_answer": false}'):
        self.response = response
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.response


def make_chunk():
    return Chunk(
        chunk_id="a" * 16,
        text="Sinh viên được đăng ký tối đa 24 tín chỉ mỗi học kỳ theo quy chế năm 2026.",
        status="active",
        published_date="2026-09-01",
        metadata={
            "title": "Quy chế đào tạo 2026",
            "source_type": "pdf",
            "source_url": "https://student.uit.edu.vn/quy-che-2026.pdf",
            "published_date": "2026-09-01",
            "effective_year": 2026,
        },
        source_type="pdf",
        source_url="https://student.uit.edu.vn/quy-che-2026.pdf",
        title="Quy chế đào tạo 2026",
    )


def valid_llm_response():
    return (
        '{"has_answer": true, "answer": "Tối đa 24 tín chỉ [1].", '
        '"citations": [{"index": 1, "excerpt": "24 tín chỉ"}]}'
    )


def client_for(*, retriever=None, llm=None, retriever_factory=None, llm_factory=None):
    retriever = FakeRetriever() if retriever is None else retriever
    llm = FakeLLM() if llm is None else llm
    application = create_app(
        retriever_factory=retriever_factory or Mock(return_value=retriever),
        llm_factory=llm_factory or Mock(return_value=llm),
    )
    return TestClient(application), application


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class ContractTests(unittest.TestCase):
    def test_constants_and_request_model(self):
        self.assertEqual(MAX_QUESTION_CHARS, 600)
        request = QueryRequest(question="hello")
        self.assertEqual(request.language, "vi")
        self.assertEqual(QueryRequest(question="hello", language="en").language, "en")

    def test_module_level_app_exists(self):
        self.assertIsNotNone(module_app)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class HealthTests(unittest.TestCase):
    def test_health_is_ok_without_calling_factories(self):
        retriever_factory = Mock(side_effect=AssertionError("retriever must not load"))
        llm_factory = Mock(side_effect=AssertionError("llm must not load"))
        application = create_app(retriever_factory=retriever_factory, llm_factory=llm_factory)
        response = TestClient(application).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_module_level_app_health_ignores_broken_environment(self):
        with patch.dict(
            os.environ,
            {"LLM_BASE_URL": "https://example.test/v1", "LLM_API_KEY": "secret", "RAG_UIT_EMBEDDING_MODEL": "/tmp/x"},
            clear=True,
        ):
            response = TestClient(module_app).get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class QueryTests(unittest.TestCase):
    def test_query_returns_answer_citations_and_has_answer(self):
        llm = FakeLLM(valid_llm_response())
        retriever = FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)])
        client, _ = client_for(retriever=retriever, llm=llm)

        response = client.post("/query", json={"question": "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"})

        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(set(body), {"answer", "citations", "has_answer"})
        self.assertEqual(body["answer"], "Tối đa 24 tín chỉ [1].")
        self.assertIs(body["has_answer"], True)
        self.assertEqual(len(body["citations"]), 1)
        citation = body["citations"][0]
        self.assertEqual(set(citation), CITATION_KEYS)
        self.assertNotIn("author_role", citation)
        self.assertEqual(citation["index"], 1)
        self.assertEqual(citation["title"], "Quy chế đào tạo 2026")
        self.assertEqual(citation["source_type"], "pdf")
        self.assertEqual(citation["source_url"], "https://student.uit.edu.vn/quy-che-2026.pdf")
        self.assertEqual(citation["published_date"], "2026-09-01")
        self.assertEqual(citation["excerpt"], "24 tín chỉ")

    def test_query_without_evidence_returns_no_answer(self):
        llm = FakeLLM(valid_llm_response())
        client, _ = client_for(retriever=FakeRetriever(), llm=llm)
        response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertIs(body["has_answer"], False)
        self.assertEqual(body["citations"], [])
        self.assertEqual(llm.prompts, [])

    def test_default_language_is_vietnamese_and_question_is_stripped(self):
        llm = FakeLLM(valid_llm_response())
        retriever = FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)])
        client, _ = client_for(retriever=retriever, llm=llm)
        question = "  Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?  "

        response = client.post("/query", json={"question": question})

        self.assertEqual(response.status_code, 200, response.text)
        stripped = question.strip()
        self.assertEqual(retriever.queries, [stripped])
        messages = split_prompt_messages(llm.prompts[0])
        self.assertEqual(messages[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertIn(f"Câu hỏi của sinh viên: {stripped}", llm.prompts[0])

    def test_english_language_is_passed_through(self):
        llm = FakeLLM(valid_llm_response())
        retriever = FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)])
        client, _ = client_for(retriever=retriever, llm=llm)

        response = client.post(
            "/query",
            json={"question": "How many credits in 2026?", "language": "en"},
        )

        self.assertEqual(response.status_code, 200, response.text)
        prompt = llm.prompts[0]
        messages = split_prompt_messages(prompt)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("Write the answer in English", messages[0]["content"])
        self.assertNotIn("Dùng tiếng Việt", prompt)

    def test_blank_question_rejected_without_resolving_factories(self):
        retriever_factory = Mock(side_effect=AssertionError("must not resolve"))
        llm_factory = Mock(side_effect=AssertionError("must not resolve"))
        application = create_app(retriever_factory=retriever_factory, llm_factory=llm_factory)
        client = TestClient(application)
        for question in ("", "   ", "\n\t  "):
            with self.subTest(question=question):
                response = client.post("/query", json={"question": question})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json(), {"detail": "question_required"})
        retriever_factory.assert_not_called()
        llm_factory.assert_not_called()

    def test_question_over_limit_rejected(self):
        client, _ = client_for()
        response = client.post("/query", json={"question": "a" * (MAX_QUESTION_CHARS + 1)})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "question_too_long"})

    def test_question_at_limit_after_stripping_is_accepted(self):
        client, _ = client_for()
        response = client.post("/query", json={"question": "  " + "a" * MAX_QUESTION_CHARS + "  "})
        self.assertEqual(response.status_code, 200, response.text)

    def test_invalid_body_shape_and_language_are_422_without_echoing_question(self):
        client, _ = client_for()
        secret_question = "PRIVATE-QUESTION-" + "x" * 700
        bodies = (
            {},
            {"question": 123},
            {"question": ["hello"]},
            {"question": None},
            {"question": "PRIVATE-QUESTION-abc", "language": "fr"},
            {"question": secret_question, "language": "fr"},
            {"question": secret_question, "language": None},
        )
        for body in bodies:
            with self.subTest(body=str(body)[:40]):
                response = client.post("/query", json=body)
                self.assertEqual(response.status_code, 422, response.text)
                self.assertNotIn("PRIVATE-QUESTION", response.text)
                self.assertNotIn("xxxx", response.text)

    def test_malformed_json_body_is_422_without_echoing_content(self):
        client, _ = client_for()
        response = client.post(
            "/query",
            content='{"question": "PRIVATE-QUESTION"',
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("PRIVATE-QUESTION", response.text)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class FactoryResolutionTests(unittest.TestCase):
    def test_factories_resolved_once_and_cached(self):
        retriever = FakeRetriever()
        llm = FakeLLM()
        retriever_factory = Mock(return_value=retriever)
        llm_factory = Mock(return_value=llm)
        application = create_app(retriever_factory=retriever_factory, llm_factory=llm_factory)
        client = TestClient(application)

        for _ in range(2):
            response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
            self.assertEqual(response.status_code, 200, response.text)

        retriever_factory.assert_called_once_with()
        llm_factory.assert_called_once_with()

    def test_llm_is_resolved_before_retriever(self):
        order = []

        def llm_factory():
            order.append("llm")
            return FakeLLM()

        def retriever_factory():
            order.append("retriever")
            return FakeRetriever()

        client = TestClient(create_app(retriever_factory=retriever_factory, llm_factory=llm_factory))
        response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(order, ["llm", "retriever"])

    def test_failed_retriever_factory_is_not_cached(self):
        retriever = FakeRetriever()
        retriever_factory = Mock(side_effect=[IndexNotReadyError("missing index"), retriever])
        llm = FakeLLM()
        llm_factory = Mock(return_value=llm)
        client = TestClient(create_app(retriever_factory=retriever_factory, llm_factory=llm_factory))

        first = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(first.status_code, 503)
        self.assertEqual(first.json(), {"detail": "index_unavailable"})
        self.assertNotIn("missing index", first.text)
        self.assertEqual(retriever_factory.call_count, 1)
        self.assertEqual(llm_factory.call_count, 1)

        second = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(retriever_factory.call_count, 2)
        self.assertEqual(llm_factory.call_count, 1)

    def test_failed_llm_factory_is_not_cached(self):
        llm = FakeLLM()
        llm_factory = Mock(side_effect=[LocalSetupError("loopback_required"), llm])
        retriever_factory = Mock(return_value=FakeRetriever())
        client = TestClient(create_app(retriever_factory=retriever_factory, llm_factory=llm_factory))

        first = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(first.status_code, 503)
        self.assertEqual(first.json(), {"detail": "loopback_required"})
        self.assertEqual(retriever_factory.call_count, 0)

        second = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(second.status_code, 200, second.text)
        self.assertEqual(llm_factory.call_count, 2)
        self.assertEqual(retriever_factory.call_count, 1)

    def test_separate_apps_do_not_share_cached_instances(self):
        first_factory = Mock(return_value=FakeRetriever())
        second_factory = Mock(return_value=FakeRetriever())
        create_app(retriever_factory=first_factory, llm_factory=Mock(return_value=FakeLLM()))
        create_app(retriever_factory=second_factory, llm_factory=Mock(return_value=FakeLLM()))
        first_factory.assert_not_called()
        second_factory.assert_not_called()

    def test_concurrent_first_requests_resolve_instances_once(self):
        llm = FakeLLM()
        retriever = FakeRetriever()
        calls = []

        def llm_factory():
            time.sleep(0.05)
            calls.append("llm")
            return llm

        def retriever_factory():
            time.sleep(0.05)
            calls.append("retriever")
            return retriever

        application = create_app(retriever_factory=retriever_factory, llm_factory=llm_factory)
        barrier = threading.Barrier(2)
        statuses = []

        def worker():
            barrier.wait()
            statuses.append(TestClient(application).post(
                "/query", json={"question": "Đăng ký học phần thế nào?"}
            ).status_code)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        self.assertEqual(statuses, [200, 200])
        self.assertEqual(calls.count("llm"), 1)
        self.assertEqual(calls.count("retriever"), 1)

    def test_defaults_resolve_ui_service_factories_lazily(self):
        llm = FakeLLM()
        retriever = FakeRetriever()
        with patch("app.ui_service.local_chat_client", return_value=llm) as llm_factory, \
                patch("app.ui_service.open_local_index", return_value=retriever) as retriever_factory:
            application = create_app()
            llm_factory.assert_not_called()
            retriever_factory.assert_not_called()
            client = TestClient(application)
            self.assertEqual(client.get("/health").status_code, 200)
            llm_factory.assert_not_called()
            retriever_factory.assert_not_called()
            response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 200, response.text)
        llm_factory.assert_called_once_with()
        retriever_factory.assert_called_once_with()

    def test_default_llm_loopback_misconfiguration_surfaces_before_index_load(self):
        with patch.dict(os.environ, {}, clear=True), \
                patch("app.ui_service.open_local_index", side_effect=AssertionError("index must not load")):
            response = TestClient(create_app()).post(
                "/query", json={"question": "Đăng ký học phần thế nào?"}
            )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "loopback_required"})


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class ErrorMappingTests(unittest.TestCase):
    def test_whitelisted_local_setup_codes_are_kept(self):
        cases = (
            ("llm", "loopback_required"),
            ("llm", "check_llm_config"),
            ("llm", "key_requires_https"),
            ("retriever", "embedding_path_required"),
            ("retriever", "embedding_unavailable"),
        )
        for side, code in cases:
            with self.subTest(code=code):
                kwargs = {
                    "llm_factory": Mock(return_value=FakeLLM()),
                    "retriever_factory": Mock(return_value=FakeRetriever()),
                }
                kwargs[f"{side}_factory"] = Mock(side_effect=LocalSetupError(code))
                client = TestClient(create_app(**kwargs))
                response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json(), {"detail": code})

    def test_unrecognized_local_setup_error_is_generic_and_does_not_leak(self):
        client = TestClient(create_app(
            retriever_factory=Mock(side_effect=LocalSetupError("secret-path-/tmp/x")),
            llm_factory=Mock(return_value=FakeLLM()),
        ))
        response = client.post("/query", json={"question": "PRIVATE-QUESTION"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "local_setup_failed"})
        self.assertNotIn("secret", response.text)
        self.assertNotIn("/tmp", response.text)
        self.assertNotIn("PRIVATE-QUESTION", response.text)

    def test_generation_unavailable_maps_to_llm_unavailable(self):
        client = TestClient(create_app(
            retriever_factory=Mock(return_value=FakeRetriever()),
            llm_factory=Mock(side_effect=GenerationUnavailableError("No LLM configured: secret")),
        ))
        response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "llm_unavailable"})
        self.assertNotIn("secret", response.text)

    def test_generation_unavailable_raised_during_generation_maps_to_llm_unavailable(self):
        llm = Mock(side_effect=GenerationUnavailableError("secret"))
        client, _ = client_for(retriever=FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)]), llm=llm)
        response = client.post("/query", json={"question": "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "llm_unavailable"})

    def test_index_not_ready_raised_during_retrieval_maps_to_index_unavailable(self):
        retriever = Mock()
        retriever.retrieve.side_effect = IndexNotReadyError("secret /data/chroma")
        client, _ = client_for(retriever=retriever, llm=FakeLLM())
        response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "index_unavailable"})
        self.assertNotIn("secret", response.text)
        self.assertNotIn("chroma", response.text)

    def test_too_many_years_maps_to_422(self):
        retriever = FakeRetriever()
        llm = FakeLLM()
        with patch("app.api.answer_question", side_effect=TooManyYears) as answer:
            client, _ = client_for(retriever=retriever, llm=llm)
            response = client.post("/query", json={"question": "  So sánh 7 năm  ?  "})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "too_many_years"})
        answer.assert_called_once_with("So sánh 7 năm  ?", retriever, llm, language="vi")

    def test_too_many_years_real_path_without_patch(self):
        llm = FakeLLM(valid_llm_response())
        client, _ = client_for(retriever=FakeRetriever(), llm=llm)
        response = client.post(
            "/query",
            json={"question": "So sánh 2013 và 2014 và 2015 và 2016 và 2017 và 2018 và 2019"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {"detail": "too_many_years"})
        self.assertEqual(llm.prompts, [])

    def test_generic_errors_map_to_502_without_leaking(self):
        cases = (
            RuntimeError("secret RuntimeError /tmp/x"),
            ValueError("secret ValueError"),
            OSError("secret OSError C:/Users/admin"),
        )
        for error in cases:
            with self.subTest(error=type(error).__name__):
                llm = Mock(side_effect=error)
                client, _ = client_for(
                    retriever=FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)]),
                    llm=llm,
                )
                response = client.post(
                    "/query",
                    json={"question": "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"},
                )
                self.assertEqual(response.status_code, 502)
                self.assertEqual(response.json(), {"detail": "generation_failed"})
                self.assertNotIn("secret", response.text)
                self.assertNotIn("/tmp", response.text)
                self.assertNotIn("admin", response.text)
                self.assertNotIn("2026", response.text.replace('"detail":"generation_failed"', ""))

    def test_httpx_error_maps_to_502(self):
        import httpx

        llm = Mock(side_effect=httpx.ConnectError("secret connection refused http://127.0.0.1:9/v1"))
        client, _ = client_for(retriever=FakeRetriever([RetrievalHit(make_chunk(), 1.0, 0.0, 1.0)]), llm=llm)
        response = client.post("/query", json={"question": "Năm 2026 được đăng ký tối đa bao nhiêu tín chỉ?"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": "generation_failed"})
        self.assertNotIn("secret", response.text)
        self.assertNotIn("127.0.0.1", response.text)

    def test_local_setup_error_from_answer_path_is_mapped(self):
        with patch("app.api.answer_question", side_effect=LocalSetupError("embedding_path_required")):
            client, _ = client_for()
            response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "embedding_path_required"})

    def test_answer_result_serialized_via_generation_result(self):
        result = GenerationResult(
            answer="Trả lời [1]",
            citations=(Citation(1, "Tiêu đề", "pdf", "https://student.uit.edu.vn/a.pdf", "2026-09-01", "đoạn", "sinh_vien"),),
            has_answer=True,
        )
        with patch("app.api.answer_question", return_value=result) as answer:
            client, _ = client_for()
            response = client.post("/query", json={"question": "  Câu hỏi  ", "language": "en"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), result.to_dict())
        self.assertNotIn("author_role", response.text)
        self.assertEqual(answer.call_args.kwargs["language"], "en")
        self.assertEqual(answer.call_args.args[0], "Câu hỏi")

    def test_error_responses_do_not_carry_cors_headers_or_question(self):
        client = TestClient(create_app(
            retriever_factory=Mock(return_value=FakeRetriever()),
            llm_factory=Mock(side_effect=LocalSetupError("secret")),
        ))
        response = client.post(
            "/query",
            json={"question": "PRIVATE-QUESTION"},
            headers={"Origin": "https://evil.test"},
        )
        self.assertEqual(response.status_code, 503)
        headers = {key.lower() for key in response.headers}
        self.assertNotIn("access-control-allow-origin", headers)
        self.assertNotIn("PRIVATE-QUESTION", response.text)


@unittest.skipIf(TestClient is None, "FastAPI is not installed")
class CorsTests(unittest.TestCase):
    def test_no_cors_middleware_on_success_or_preflight(self):
        client, _ = client_for()
        origin = {"Origin": "https://evil.test", "Access-Control-Request-Method": "POST"}
        preflight = client.options("/query", headers=origin)
        self.assertNotIn("access-control-allow-origin", {key.lower() for key in preflight.headers})
        response = client.post("/query", json={"question": "Đăng ký học phần thế nào?"}, headers=origin)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("access-control-allow-origin", {key.lower() for key in response.headers})
        health = client.get("/health", headers=origin)
        self.assertNotIn("access-control-allow-origin", {key.lower() for key in health.headers})
