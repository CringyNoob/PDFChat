"""FastAPI entrypoint exposing POST /ask, GET /health, and Phase 8 bonus UI/streaming routes."""

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from app.config import Settings, get_settings
from app.qa.engine import LLMServiceError, QAEngine
from app.retrieval.hybrid_retriever import HybridRetriever
from app.schemas import AskRequest, AskResponse, validate_question

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAFE_PNG_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.png$")


def _check_pdf_readable(pdf_path: Path) -> None:
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(f"Reference PDF not found: {pdf_path}")
    # Verify file can be opened and has non-zero content
    with pdf_path.open("rb") as fh:
        header = fh.read(5)
    if not header.startswith(b"%PDF-"):
        raise OSError(f"Reference file is not a readable PDF: {pdf_path}")


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = settings_override or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.settings = settings
        app_instance.state.startup_error = None
        app_instance.state.pdf_readable = False
        app_instance.state.retriever = None
        app_instance.state.qa_engine = None

        try:
            _check_pdf_readable(settings.pdf_full_path)
            app_instance.state.pdf_readable = True

            retriever = HybridRetriever.from_disk(
                chunks_path=settings.chunks_path,
                faiss_index_path=settings.faiss_index_path,
                embedding_model=settings.embedding_model,
            )
            app_instance.state.retriever = retriever
            app_instance.state.qa_engine = QAEngine(
                retriever=retriever,
                api_key=settings.gemini_api_key,
                model_name=settings.gemini_model,
                top_k=settings.retrieval_top_k,
                timeout_seconds=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
            )
        except Exception as exc:
            app_instance.state.startup_error = str(exc)

        yield

    application = FastAPI(
        title="NidusLab PDF Chatbot",
        description="Grounded QA API for Machine_Learning_Essentials.pdf",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health(request: Request) -> dict[str, object]:
        st = request.app.state
        retriever: HybridRetriever | None = getattr(st, "retriever", None)
        cur_settings: Settings = getattr(st, "settings", settings)
        startup_err: str | None = getattr(st, "startup_error", None)
        chunks_loaded = len(retriever.chunks) if retriever is not None else 0
        gemini_ready = bool(cur_settings.gemini_api_key)
        pdf_ok = bool(getattr(st, "pdf_readable", False))
        ok = pdf_ok and chunks_loaded > 0 and startup_err is None
        return {
            "status": "ok" if ok else "degraded",
            "pdf_readable": pdf_ok,
            "chunks_loaded": chunks_loaded,
            "gemini_configured": gemini_ready,
            "error": startup_err,
        }

    @application.post("/ask", response_model=AskResponse)
    def ask(payload: AskRequest, request: Request) -> JSONResponse:
        st = request.app.state
        cur_settings: Settings = getattr(st, "settings", settings)

        # Zero-Compute Fail-Fast Gate: reject empty/whitespace/oversized inputs
        # before touching embeddings, FAISS, BM25, or Gemini.
        try:
            cleaned_question = validate_question(
                payload.question, max_length=cur_settings.max_question_length
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        startup_err: str | None = getattr(st, "startup_error", None)
        qa_engine: QAEngine | None = getattr(st, "qa_engine", None)
        if startup_err is not None or qa_engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Service not ready: {startup_err or 'index not loaded.'}",
            )

        if not cur_settings.gemini_api_key and getattr(qa_engine, "_client", None) is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GEMINI_API_KEY is not configured in environment.",
            )

        try:
            response_model, metrics = qa_engine.answer_with_telemetry(
                cleaned_question,
                history=payload.history,
            )
        except LLMServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Upstream LLM error: {exc}",
            ) from exc

        headers = {
            "X-Latency-Ms": str(metrics.latency_ms),
            "X-Prompt-Tokens": str(metrics.prompt_tokens),
            "X-Completion-Tokens": str(metrics.completion_tokens),
            "X-Estimated-Cost-USD": str(metrics.estimated_cost_usd),
        }
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=response_model.model_dump(),
            headers=headers,
        )

    @application.get("/", response_class=HTMLResponse)
    def web_ui() -> HTMLResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Web UI bundle not found.")
        return HTMLResponse(content=index_html.read_text(encoding="utf-8"))

    @application.get("/figures/{filename}")
    def get_figure_image(filename: str, request: Request) -> FileResponse:
        if not SAFE_PNG_NAME_RE.fullmatch(filename) or ".." in filename:
            raise HTTPException(status_code=400, detail="Invalid figure filename.")
        cur_settings: Settings = getattr(request.app.state, "settings", settings)
        target = (cur_settings.figures_dir / filename).resolve()
        if target.parent != cur_settings.figures_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="Figure image not found.")
        return FileResponse(path=str(target), media_type="image/png")

    @application.get("/api/preview/{chunk_type}/{label}")
    def get_source_preview(chunk_type: str, label: str, request: Request) -> dict[str, object]:
        retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)
        if retriever is None:
            raise HTTPException(status_code=503, detail="Index not loaded.")
        for chunk in retriever.chunks:
            if chunk.type == chunk_type and chunk.label.lower() == label.lower():
                if chunk.type == "figure":
                    img_name = chunk.label.replace(" ", "_").replace(".", "_") + ".png"
                    return {
                        "type": "figure",
                        "label": chunk.label,
                        "section": chunk.section,
                        "page": chunk.page,
                        "image_url": f"/figures/{img_name}",
                    }
                if chunk.type == "table":
                    return {
                        "type": "table",
                        "label": chunk.label,
                        "section": chunk.section,
                        "page": chunk.page,
                        "markdown": chunk.raw_content,
                    }
        raise HTTPException(status_code=404, detail=f"Preview not found for {chunk_type} {label}.")

    @application.post("/ask/stream")
    def ask_stream(payload: AskRequest, request: Request) -> StreamingResponse:
        st = request.app.state
        cur_settings: Settings = getattr(st, "settings", settings)

        # Same Zero-Compute Fail-Fast Gate before touching embeddings or Gemini
        try:
            cleaned_question = validate_question(
                payload.question, max_length=cur_settings.max_question_length
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        startup_err: str | None = getattr(st, "startup_error", None)
        qa_engine: QAEngine | None = getattr(st, "qa_engine", None)
        if startup_err is not None or qa_engine is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Service not ready: {startup_err or 'index not loaded.'}",
            )

        if not cur_settings.gemini_api_key and getattr(qa_engine, "_client", None) is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GEMINI_API_KEY is not configured in environment.",
            )

        def _event_generator() -> Iterator[str]:
            try:
                response_model, metrics = qa_engine.answer_with_telemetry(
                    cleaned_question,
                    history=payload.history,
                )
            except LLMServiceError as exc:
                err_payload = json.dumps({"detail": f"Upstream LLM error: {exc}"})
                yield f"event: error\ndata: {err_payload}\n\n"
                return

            # Stream grounded answer in natural word-group chunks after citation verification
            words = re.findall(r"\S+\s*", response_model.answer)
            step = 4
            for i in range(0, len(words), step):
                delta = "".join(words[i : i + step])
                yield f"event: token\ndata: {json.dumps({'delta': delta})}\n\n"

            meta = {
                "answer": response_model.answer,
                "sources": [s.model_dump() for s in response_model.sources],
                "telemetry": {
                    "latency_ms": metrics.latency_ms,
                    "prompt_tokens": metrics.prompt_tokens,
                    "completion_tokens": metrics.completion_tokens,
                    "total_tokens": metrics.total_tokens,
                    "estimated_cost_usd": metrics.estimated_cost_usd,
                },
            }
            yield f"event: metadata\ndata: {json.dumps(meta)}\n\n"
            yield "event: done\ndata: {}\n\n"

        return StreamingResponse(_event_generator(), media_type="text/event-stream")

    return application


app = create_app()
