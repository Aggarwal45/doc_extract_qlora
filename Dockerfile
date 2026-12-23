# CPU image for the extraction API (app/api.py).
#
# Build:  docker build -t doc-extract-api .
# Run:    docker run --rm -p 8000:8000 \
#           -v "$(pwd)/adapter_best/adapter:/adapter:ro" \
#           -v hf-cache:/models/hf \
#           doc-extract-api
# Then:   curl -X POST localhost:8000/extract -H "Content-Type: application/json" -d '{"text": "..."}'
#
# Design choices
# - CPU-only torch wheel: no GPU is assumed, and it keeps the image ~2 GB smaller than the CUDA build.
# - Neither the adapter nor the base model is baked in. The adapter is mounted read-only at
#   /adapter (it is not in git), and the base model (~3 GB) is downloaded from Hugging Face on
#   first start into the hf-cache volume, so restarts and rebuilds do not download it again.
# - Runs as a non-root user. One uvicorn worker: each worker would hold its own copy of the model.
# - Memory (measured outside Docker, results/cpu_benchmark*.json): float32 peaks at 6.8 GB RSS,
#   bfloat16 at 3.8 GB but is ~2x slower on CPUs without native bf16. If the container is killed
#   while loading, raise Docker Desktop's memory limit (Settings > Resources) or run with
#   -e DTYPE=bfloat16.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    ADAPTER_PATH=/adapter \
    DTYPE=float32

WORKDIR /srv

RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src/ src/
COPY app/api.py app/api.py

RUN useradd --create-home appuser && mkdir -p /models/hf && chown -R appuser /models/hf
USER appuser

EXPOSE 8000
# Model loading takes about a minute (longer on the first start, which downloads the base model).
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
