# Fixed multi-platform Python manifest; compose selects the tested CPU platform.
FROM ghcr.io/astral-sh/uv:0.12.19@sha256:04d046b13e60d6bcec73cbc5e1cad25d680dea90c8573340950a0ac2d1aef424 AS uv
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS dependencies
COPY --from=uv /uv /uvx /bin/
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-cache

FROM dependencies AS base_model
COPY base_model_manifest.json ./
COPY scripts/fetch_base_model.py ./scripts/fetch_base_model.py
# Network is needed during build only. All seven files have pinned SHA256/size.
RUN python scripts/fetch_base_model.py --output /opt/models/gpt2

FROM base_model AS runtime
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/huggingface \
    TOKENIZERS_PARALLELISM=false \
    GPT2_BASE_DIR=/opt/models/gpt2 \
    A5_ADAPTER_ROOT=/app/models \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2
COPY app ./app
COPY helper_lib ./helper_lib
COPY models ./models
COPY scripts/verify_http.py scripts/verify_offline_container.py ./scripts/
RUN groupadd --gid 10001 appuser && useradd --uid 10001 --gid 10001 --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
