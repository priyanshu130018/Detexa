# ── Stage 1: Python Dependency Builder ────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Upgrade pip and install prebuilt binary wheels into /install prefix
RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .
RUN sed '/^# Development only/,$d' requirements.txt > runtime.txt \
    && pip install --no-cache-dir --prefix=/install -r runtime.txt

# ── Stage 2: Production Runtime ───────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
COPY . .
RUN mkdir -p /app/logs && chown 10001:10001 /app/logs && chmod 755 /app/entrypoint.sh
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app HOME=/tmp
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import json,urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health/ready',timeout=4)); exit(r['status']!='ready')"]
ENTRYPOINT ["/app/entrypoint.sh"]
