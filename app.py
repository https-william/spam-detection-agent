from pathlib import Path
from typing import List

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from classifier import classifier

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Spam Detection Agent", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeReq(BaseModel):
    text: str


class BatchReq(BaseModel):
    messages: List[str]


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/metrics")
def metrics():
    return classifier.metrics


@app.post("/api/analyze")
def analyze(payload: AnalyzeReq):
    return classifier.analyze(payload.text)


@app.post("/api/batch")
def batch(payload: BatchReq):
    cleaned = [m.strip() for m in payload.messages if m and m.strip()]
    results = [{"text": m, **classifier.analyze(m)} for m in cleaned[:100]]
    spam_count = sum(1 for r in results if r["verdict"] == "Spam")
    sus_count = sum(1 for r in results if r["verdict"] == "Suspicious")
    safe_count = sum(1 for r in results if r["verdict"] == "Safe")
    return {
        "total": len(results),
        "spam": spam_count,
        "suspicious": sus_count,
        "safe": safe_count,
        "results": results,
    }
