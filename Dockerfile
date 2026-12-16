# syntax=docker/dockerfile:1

# ---- Build the web UI ----
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- Runtime image ----
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.6.6 /uv /uvx /usr/local/bin/

# Install CPU-only PyTorch first, then the remaining locked runtime packages.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --extra api --no-hashes --no-emit-project -o /tmp/requirements.txt \
    && uv pip install --system --no-cache --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && grep -vE '^(torch|torchvision|nvidia-|triton)' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv pip install --system --no-cache -r /tmp/requirements-cpu.txt \
    && rm -f /tmp/requirements.txt /tmp/requirements-cpu.txt

COPY erasso ./erasso
COPY --from=web /web/dist ./frontend/dist

RUN mkdir -p /app/models
VOLUME ["/app/models"]

EXPOSE 48291
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:48291/api/health', timeout=3)"

CMD ["uvicorn", "erasso.api:app", "--host", "0.0.0.0", "--port", "48291"]
