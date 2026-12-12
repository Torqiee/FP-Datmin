
"""FastAPI inference service Emotweeonal.

Jalankan: uvicorn src.api:app --host 0.0.0.0 --port 8000
"""
import hashlib
import json
import os
import time
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.inference import MAX_BATCH, MAX_CHARS, EmotionPredictor, InputError

LOG_PATH = os.getenv("PRED_LOG", "logs/requests.jsonl")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",") if o.strip()]

state = {"predictor": None, "n_requests": 0, "n_errors": 0,
         "latencies": [], "emotions": Counter()}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["predictor"] = EmotionPredictor()
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    yield


app = FastAPI(title="Emotweeonal Emotion API", version="1.0.0", lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, description="tweet mentah")
    top_k_words: int = Field(5, ge=0, le=20)


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., max_length=MAX_BATCH)
    top_k_words: int = Field(5, ge=0, le=20)


def error(status, tipe, pesan):
    return JSONResponse(status_code=status, content={"error": {"type": tipe, "message": pesan}})


def _log_error(tipe, status, detail=""):
    """Catat error tanpa menyimpan teks pengguna."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "event": "error", "error_type": tipe, "status": status, "detail": detail[:200]}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    state["n_errors"] += 1


@app.exception_handler(InputError)
async def input_error_handler(request: Request, exc: InputError):
    _log_error("invalid_input", 400, str(exc))
    return error(400, "invalid_input", str(exc))


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    _log_error("validation_error", 422, str(exc.errors())[:200])
    return JSONResponse(status_code=422, content={"error": {
        "type": "validation_error",
        "message": "payload tidak sesuai skema",
        "detail": json.loads(json.dumps(exc.errors(), default=str))}})


@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    _log_error("internal_error", 500, type(exc).__name__)
    return error(500, "internal_error", "terjadi kesalahan pada server")


def _log(teks, hasil):
    """Simpan metrik, BUKAN teks mentah (roadmap Fase 7)."""
    rec = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "text_hash": hashlib.sha256(teks.encode()).hexdigest()[:16],
        "text_len": len(teks),
        "emotion": hasil["emotion"],
        "confidence": hasil["confidence"],
        "low_confidence": hasil["low_confidence"],
        "out_of_domain": hasil["out_of_domain"],
        "latency_ms": hasil["latency_ms"],
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    state["n_requests"] += 1
    state["latencies"].append(hasil["latency_ms"])
    state["emotions"][hasil["emotion"]] += 1
    if hasil["out_of_domain"]:
        state["n_ood"] = state.get("n_ood", 0) + 1


@app.get("/")
def root():
    """Halaman info supaya membuka URL API di browser tidak menghasilkan 404."""
    return {
        "service": "Emotweeonal Emotion API",
        "model_version": state["predictor"].version if state["predictor"] else None,
        "endpoints": ["POST /predict", "POST /predict/batch", "GET /health",
                      "GET /model-info", "GET /metrics", "GET /docs"],
        "disclaimer": ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
                       "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti."),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["predictor"] is not None,
            "model_version": state["predictor"].version if state["predictor"] else None}


@app.get("/model-info")
def model_info():
    return state["predictor"].model_info()


@app.get("/metrics")
def metrics():
    lat = state["latencies"][-1000:]
    lat_sorted = sorted(lat)
    p = lambda q: round(lat_sorted[min(len(lat_sorted) - 1, int(q * len(lat_sorted)))], 2) if lat_sorted else None
    return {"n_requests": state["n_requests"], "n_errors": state["n_errors"],
            "latency_ms_p50": p(0.50), "latency_ms_p95": p(0.95),
            "emotion_distribution": dict(state["emotions"]),
            "n_out_of_domain": state.get("n_ood", 0),
            "limit": {"max_chars": MAX_CHARS, "max_batch": MAX_BATCH}}


@app.post("/predict")
def predict(req: PredictRequest):
    hasil = state["predictor"].predict_one(req.text, top_k_words=req.top_k_words)
    _log(req.text, hasil)
    return hasil


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    out = state["predictor"].predict_batch(req.texts, top_k_words=req.top_k_words)
    for t, h in zip(req.texts, out["results"]):
        _log(t, h)
    return out
