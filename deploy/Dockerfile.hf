# Varian untuk Hugging Face Docker Space / Render.
# Space Docker wajib mendengarkan di port 7860 (bukan 8000).
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PRED_LOG=/app/logs/requests.jsonl
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY src ./src
COPY models ./models
RUN mkdir -p /app/logs
EXPOSE 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]
