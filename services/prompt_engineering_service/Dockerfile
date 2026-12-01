# syntax=docker/dockerfile:1
# One service with optional inference dependencies. Build only the target you need.
FROM python:3.13-slim AS common
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HOME=/home/service HF_HOME=/app/model_cache XDG_CACHE_HOME=/app/model_cache TOKENIZERS_PARALLELISM=false \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
RUN groupadd --gid 10001 service && useradd --uid 10001 --gid 10001 --create-home service \
    && mkdir -p /app/data /app/model_cache /app/models/v4_adapter \
    && touch /app/data/.keep /app/model_cache/.keep \
    && chmod 700 /app/data /app/model_cache \
    && chown -R service:service /app/data /app/model_cache /app/models
COPY requirements.txt requirements-mock-linux-lock.txt ./
RUN python -m pip install --no-cache-dir -r requirements-mock-linux-lock.txt && python -m pip check
COPY app.py pytest.ini ./
COPY scripts ./scripts
COPY prompt_service ./prompt_service
COPY tests ./tests
COPY requirements-model.txt ./
# Key generation and all API processing run as an unprivileged user.
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).close()"
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "128", "--timeout-keep-alive", "5", "--timeout-graceful-shutdown", "330", "--no-proxy-headers"]

FROM common AS cpu
RUN python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements-model.txt && python -m pip check
ENV FYP_MODE=cpu
USER service

FROM common AS cuda
# Match the tested Kaggle torch version; the university GPU driver must support CUDA 13.
RUN python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130 \
    && python -m pip install -r requirements-model.txt && python -m pip check
ENV FYP_MODE=cuda
USER service

FROM common AS mock
ENV FYP_MODE=mock
USER service
