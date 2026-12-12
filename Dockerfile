# CATATAN: artefak dibuat di Python 3.11.9. Pakai 3.11, bukan 3.12, supaya
# pickle scikit-learn 1.9.0 dijamin bisa dibuka.
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRED_LOG=/app/logs/requests.jsonl \
    ALLOWED_ORIGINS=http://localhost:8501

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY src ./src
COPY app ./app
COPY models ./models
RUN mkdir -p /app/logs

EXPOSE 8000

# exception -> exit code non-nol -> container ditandai unhealthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
