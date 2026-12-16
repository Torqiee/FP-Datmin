# Backend IndoBERT untuk demo publik Emotweeonal (HF Docker Space, RAM 16 GB).
# LinearSVC tetap in-process di Streamlit; container ini melayani model=indobert.
# Space Docker wajib mendengarkan di port 7860 (bukan 8000).
FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PRED_LOG=/app/logs/requests.jsonl
COPY requirements-deploy.txt requirements-bert.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt -r requirements-bert.txt
COPY src ./src
COPY models ./models
RUN mkdir -p /app/logs
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=3).read()"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]
