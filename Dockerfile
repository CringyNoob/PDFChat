# NidusLab PDF Chatbot — production image
# - Pre-warms the local fastembed ONNX model so the container starts offline-ready
# - Ships the pre-built index (data/processed/chunks.json, data/index/chunks.faiss)
#   and committed figure descriptions, so no vision model is needed at runtime
# - GEMINI_API_KEY is injected at runtime via --env-file / docker compose (never baked in)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    GEMINI_MODEL=gemini-3.5-flash-lite \
    EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 \
    RETRIEVAL_TOP_K=4 \
    MAX_QUESTION_LENGTH=2000 \
    LLM_TIMEOUT_SECONDS=30 \
    LLM_MAX_RETRIES=2

WORKDIR /app

# Dependency layer (cached unless requirements.txt changes) + embedding model warm-up
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/.cache/fastembed').embed(['warmup']))"

# Application code, pre-built index, figure crops/descriptions, and the reference book
COPY app ./app
COPY data ./data
COPY scripts ./scripts
COPY Machine_Learning_Essentials.pdf ./Machine_Learning_Essentials.pdf
COPY .env.example ./.env.example

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Liveness probe against GET /health (python stdlib only; slim image has no curl)
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
