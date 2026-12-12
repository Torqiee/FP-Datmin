"""FastAPI inference service Emotweeonal (dua backend: linear_svc, indobert).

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
from src.inference_bert import BertEmotionPredictor, tersedia as bert_tersedia

LOG_PATH = os.getenv("PRED_LOG", "logs/requests.jsonl")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:8501").split(",") if o.strip()]

state = {"linear": None, "bert": None, "n_requests": 0, "n_errors": 0,
         "latencies": [], "emotions": Counter(), "models": Counter(), "n_ood": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["linear"] = EmotionPredictor()          # backend utama, ringan
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    yield


app = FastAPI(title="Emotweeonal Emotion API", version="1.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


def get_model(nama):
    """IndoBERT lazy load: hanya dimuat kalau diminta dan checkpoint-nya ada."""
    if nama == "indobert":
        if state["bert"] is None:
            if not bert_tersedia():
                return None
            state["bert"] = BertEmotionPredictor()
        return state["bert"]
    if state["linear"] is None:
        state["linear"] = EmotionPredictor()
    return state["linear"]


class PredictRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS, description="tweet mentah")
    model: str = Field("linear_svc", pattern="^(linear_svc|indobert)$")
    top_k_words: int = Field(5, ge=0, le=20)


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., max_length=MAX_BATCH)
    model: str = Field("linear_svc", pattern="^(linear_svc|indobert)$")
    top_k_words: int = Field(5, ge=0, le=20)


def error(status, tipe, pesan):
    return JSONResponse(status_code=status, content={"error": {"type": tipe, "message": pesan}})


def _log_error(tipe, status_kode, detail=""):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": "error",
           "error_type": tipe, "status": status_kode, "detail": str(detail)[:200]}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    state["n_errors"] += 1


@app.exception_handler(InputError)
async def input_error_handler(request: Request, exc: InputError):
    _log_error("invalid_input", 400, str(exc))
    return error(400, "invalid_input", str(exc))


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    _log_error("validation_error", 422, exc.errors()[:1])
    return JSONResponse(status_code=422, content={"error": {
        "type": "validation_error", "message": "payload tidak sesuai skema",
        "detail": json.loads(json.dumps(exc.errors(), default=str))}})


@app.exception_handler(Exception)
async def generic_handler(request: Request, exc: Exception):
    _log_error("internal_error", 500, type(exc).__name__)
    return error(500, "internal_error", "terjadi kesalahan pada server")


def _log(teks, hasil, nama_model):
    """Metrik saja, tanpa teks mentah."""
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "text_hash": hashlib.sha256(teks.encode()).hexdigest()[:16], "text_len": len(teks),
           "model": nama_model, "emotion": hasil["emotion"], "confidence": hasil["confidence"],
           "low_confidence": hasil["low_confidence"], "out_of_domain": hasil.get("out_of_domain", False),
           "latency_ms": hasil["latency_ms"]}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    state["n_requests"] += 1
    state["latencies"].append(hasil["latency_ms"])
    state["emotions"][hasil["emotion"]] += 1
    state["models"][nama_model] += 1
    if hasil.get("out_of_domain"):
        state["n_ood"] += 1


@app.get("/")
def root():
    return {"service": "Emotweeonal Emotion API", "version": "1.1.0",
            "models": {"linear_svc": True, "indobert": bert_tersedia()},
            "endpoints": ["POST /predict", "POST /predict/batch", "GET /health",
                          "GET /model-info", "GET /metrics", "GET /docs"],
            "disclaimer": ("Prediksi ini berasal dari model klasifikasi teks untuk tujuan analisis akademik. "
                           "Hasil tidak merepresentasikan keadaan psikologis seseorang secara pasti.")}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": state["linear"] is not None,
            "model_version": state["linear"].version if state["linear"] else None,
            "indobert_tersedia": bert_tersedia()}


@app.get("/model-info")
def model_info():
    d = get_model("linear_svc").model_info()
    d["available_models"] = {"linear_svc": True, "indobert": bert_tersedia()}
    return d


@app.get("/metrics")
def metrics():
    lat = sorted(state["latencies"][-1000:])
    def q(x):
        return round(lat[min(len(lat) - 1, int(x * len(lat)))], 2) if lat else None
    return {"n_requests": state["n_requests"], "n_errors": state["n_errors"],
            "latency_ms_p50": q(0.50), "latency_ms_p95": q(0.95),
            "emotion_distribution": dict(state["emotions"]),
            "pemakaian_model": dict(state["models"]),
            "n_out_of_domain": state["n_ood"],
            "limit": {"max_chars": MAX_CHARS, "max_batch": MAX_BATCH}}


@app.post("/predict")
def predict(req: PredictRequest):
    model = get_model(req.model)
    if model is None:
        return error(503, "model_unavailable",
                     f"backend '{req.model}' belum tersedia: letakkan checkpoint di models/indobert/")
    hasil = model.predict_one(req.text, top_k_words=req.top_k_words)
    hasil["model"] = req.model
    _log(req.text, hasil, req.model)
    return hasil


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    model = get_model(req.model)
    if model is None:
        return error(503, "model_unavailable",
                     f"backend '{req.model}' belum tersedia: letakkan checkpoint di models/indobert/")
    out = model.predict_batch(req.texts, top_k_words=req.top_k_words)
    out["model"] = req.model
    for t, h in zip(req.texts, out["results"]):
        _log(t, h, req.model)
    return out
