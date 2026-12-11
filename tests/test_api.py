"""FastAPI contract, zero-compute validation, and error-handling tests."""

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.qa.engine import LLMServiceError, UsageMetrics
from app.schemas import AskResponse, SourceItem


def _mock_ready_app(mock_engine: MagicMock | None = None, api_key: str = "test-key"):
    settings = Settings(gemini_api_key=api_key)
    test_app = create_app(settings_override=settings)
    client_cm = TestClient(test_app)
    return test_app, client_cm, mock_engine


def test_empty_and_oversized_questions_return_400_with_zero_compute() -> None:
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        mock_retriever = MagicMock()
        mock_qa = MagicMock()
        test_app.state.retriever = mock_retriever
        test_app.state.qa_engine = mock_qa
        test_app.state.startup_error = None

        for empty_payload in ({"question": ""}, {"question": "   \n\t  "}):
            resp = client.post("/ask", json=empty_payload)
            assert resp.status_code == 400
            assert "empty" in resp.json()["detail"].lower()

        oversized = {"question": "x" * 2001}
        resp_big = client.post("/ask", json=oversized)
        assert resp_big.status_code == 400
        assert "maximum length" in resp_big.json()["detail"].lower()

        # Crucial guardrail: ZERO retrieval or LLM calls were made!
        mock_retriever.retrieve.assert_not_called()
        mock_qa.answer_with_telemetry.assert_not_called()


def test_missing_question_field_returns_422() -> None:
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        resp = client.post("/ask", json={})
        assert resp.status_code == 422


def test_post_ask_exact_contract_and_telemetry_headers() -> None:
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        mock_qa = MagicMock()
        mock_qa.answer_with_telemetry.return_value = (
            AskResponse(
                answer="No, reject. According to Figure 7.1.1, income above 40k and debt ratio above 0.45 leads to Reject.",
                sources=[
                    SourceItem(
                        section="7.1 Decision Trees",
                        page=33,
                        type="figure",
                        label="Figure 7.1.1",
                    )
                ],
            ),
            UsageMetrics(
                latency_ms=123.4,
                prompt_tokens=500,
                completion_tokens=45,
                total_tokens=545,
                estimated_cost_usd=0.000102,
            ),
        )
        test_app.state.qa_engine = mock_qa
        test_app.state.startup_error = None

        resp = client.post(
            "/ask",
            json={"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"},
        )
        assert resp.status_code == 200
        assert resp.json() == {
            "answer": "No, reject. According to Figure 7.1.1, income above 40k and debt ratio above 0.45 leads to Reject.",
            "sources": [
                {
                    "section": "7.1 Decision Trees",
                    "page": 33,
                    "type": "figure",
                    "label": "Figure 7.1.1",
                }
            ],
        }
        assert resp.headers["X-Latency-Ms"] == "123.4"
        assert resp.headers["X-Prompt-Tokens"] == "500"

        # Formula Option B label check
        mock_qa.answer_with_telemetry.return_value = (
            AskResponse(
                answer="Bayes' theorem is P(hypothesis | evidence) = P(evidence | hypothesis) * P(hypothesis) / P(evidence).",
                sources=[
                    SourceItem(
                        section="2.2 Probability and Uncertainty",
                        page=11,
                        type="formula",
                        label="(2.2.1)",
                    )
                ],
            ),
            UsageMetrics(),
        )
        resp_formula = client.post("/ask", json={"question": "What is Bayes' theorem?"})
        assert resp_formula.status_code == 200
        assert resp_formula.json()["sources"][0]["label"] == "(2.2.1)"

        # Unanswerable empty sources check
        mock_qa.answer_with_telemetry.return_value = (
            AskResponse(answer="I don't know — not covered in the book.", sources=[]),
            UsageMetrics(),
        )
        resp_unk = client.post("/ask", json={"question": "Who won the 2022 World Cup?"})
        assert resp_unk.status_code == 200
        assert resp_unk.json()["sources"] == []


def test_llm_error_and_unreadable_file_handling(tmp_path: Path) -> None:
    # 1. Upstream LLM error -> 502 Bad Gateway
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        mock_qa = MagicMock()
        mock_qa.answer_with_telemetry.side_effect = LLMServiceError("Rate limit exceeded")
        test_app.state.qa_engine = mock_qa
        test_app.state.startup_error = None

        resp = client.post("/ask", json={"question": "What is overfitting?"})
        assert resp.status_code == 502
        assert "Upstream LLM error" in resp.json()["detail"]

    # 2. Missing/unreadable PDF -> degraded health + 503 Service Unavailable
    bad_settings = Settings(
        pdf_path=str(tmp_path / "missing.pdf"),
        gemini_api_key="test-key",
    )
    bad_app = create_app(bad_settings)
    with TestClient(bad_app) as bad_client:
        health_resp = bad_client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "degraded"
        assert health_resp.json()["pdf_readable"] is False

        ask_resp = bad_client.post("/ask", json={"question": "What is overfitting?"})
        assert ask_resp.status_code == 503


def test_phase8_bonus_web_ui_previews_and_streaming() -> None:
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        # 1. Web UI renders cleanly
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "Machine Learning Essentials" in ui_resp.text
        assert "sendBtn" in ui_resp.text

        # 2. Cropped figure PNG serves cleanly and blocks path traversal
        fig_resp = client.get("/figures/Figure_7_1_1.png")
        assert fig_resp.status_code == 200
        assert fig_resp.headers["content-type"] == "image/png"
        assert len(fig_resp.content) > 5000

        bad_fig = client.get("/figures/..%2F.env")
        assert bad_fig.status_code in (400, 404)

        # 3. Source preview endpoints for figure & table
        prev_fig = client.get("/api/preview/figure/Figure 7.1.1")
        assert prev_fig.status_code == 200
        assert prev_fig.json()["image_url"] == "/figures/Figure_7_1_1.png"

        prev_tab = client.get("/api/preview/table/Table A.1.1")
        assert prev_tab.status_code == 200
        assert "k-nearest neighbours" in prev_tab.json()["markdown"]

        # 4. Streaming endpoint enforces zero-compute HTTP 400 on empty input
        mock_qa = MagicMock()
        test_app.state.qa_engine = mock_qa
        empty_stream = client.post("/ask/stream", json={"question": "   "})
        assert empty_stream.status_code == 400
        mock_qa.answer_with_telemetry.assert_not_called()

        # 5. Streaming endpoint emits token + metadata + done SSE events
        mock_qa.answer_with_telemetry.return_value = (
            AskResponse(
                answer="No, reject the loan per Figure 7.1.1.",
                sources=[
                    SourceItem(
                        section="7.1 Decision Trees",
                        page=33,
                        type="figure",
                        label="Figure 7.1.1",
                    )
                ],
            ),
            UsageMetrics(latency_ms=42.0, prompt_tokens=100, completion_tokens=20, total_tokens=120, estimated_cost_usd=0.000027),
        )
        stream_resp = client.post("/ask/stream", json={"question": "Loan tree approve?"})
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        body = stream_resp.text
        assert "event: token" in body
        assert "event: metadata" in body
        assert "Figure 7.1.1" in body
        assert "event: done" in body


def test_followup_history_forwarding_and_zero_compute_empty_gate() -> None:
    test_app = create_app(Settings(gemini_api_key="test-key"))
    with TestClient(test_app) as client:
        mock_qa = MagicMock()
        mock_qa.answer_with_telemetry.return_value = (
            AskResponse(
                answer="In simpler terms, overfitting happens when a model memorises quirks of the training data.",
                sources=[
                    SourceItem(
                        section="3.3 Flexibility, Underfitting and Overfitting",
                        page=16,
                        type="text",
                        label="",
                    )
                ],
            ),
            UsageMetrics(latency_ms=80.0, prompt_tokens=300, completion_tokens=30, total_tokens=330, estimated_cost_usd=0.000063),
        )
        test_app.state.qa_engine = mock_qa
        test_app.state.startup_error = None

        sample_history = [
            {"role": "user", "content": "What is overfitting?", "sources": []},
            {
                "role": "assistant",
                "content": "Definition 3.3.1: A model overfits when it learns noise...",
                "sources": [
                    {
                        "section": "3.3 Flexibility, Underfitting and Overfitting",
                        "page": 16,
                        "type": "text",
                        "label": "",
                    }
                ],
            },
        ]

        # Empty follow-up with non-empty history MUST still block at 400 with ZERO compute
        empty_resp = client.post(
            "/ask", json={"question": "   ", "history": sample_history}
        )
        assert empty_resp.status_code == 400
        mock_qa.answer_with_telemetry.assert_not_called()

        # Valid follow-up forwards history cleanly
        ok_resp = client.post(
            "/ask",
            json={
                "question": "Explain it simpler for a high schooler",
                "history": sample_history,
            },
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["sources"][0]["page"] == 16
        call_args = mock_qa.answer_with_telemetry.call_args
        assert call_args.args[0] == "Explain it simpler for a high schooler"
        assert len(call_args.kwargs["history"]) == 2


def test_internal_chunk_tags_are_scrubbed_from_answers() -> None:
    from app.qa.engine import scrub_chunk_tags

    assert (
        scrub_chunk_tags("According to Section 3.2 (PDF Page 16, CHUNK_1), the price is $284,500.")
        == "According to Section 3.2 (PDF Page 16), the price is $284,500."
    )
    assert scrub_chunk_tags("See Table A.1.1 (CHUNK_2, CHUNK_3).") == "See Table A.1.1."
    assert scrub_chunk_tags("No tags here.") == "No tags here."

