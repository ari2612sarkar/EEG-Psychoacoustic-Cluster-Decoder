"""FastAPI application: REST API under /api, the built React frontend at /, the analysis report at /report.

Run from the backend/ folder:
    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import os
import warnings
from contextlib import asynccontextmanager

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import eeg_cluster  # noqa: E402
from eeg_cluster.config import DATA_PATH, FRONTEND_DIST, REPORT_PATH  # noqa: E402
from eeg_cluster.training import ensure_active_model, get_active_id  # noqa: E402

from . import state  # noqa: E402
from .routers import data, models, predict  # noqa: E402

log = logging.getLogger("eeg")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the data, pre-compute the EDA and make sure a prediction model exists (trains the default
    # RBF-SVM in a few seconds if none is saved or it was pickled with another scikit-learn version).
    state.dataset()
    state.eda()
    mid = ensure_active_model(progress=lambda f, m: log.info("default model: %s", m))
    log.info("active model: %s", mid)
    yield


app = FastAPI(title="EEG Psychoacoustic Cluster Decoder", version=eeg_cluster.__version__, lifespan=lifespan,
              description="Predict which of four psychoacoustic sound clusters a listener hears from 14-channel EEG "
                          "band power. Research benchmark, data audit, EDA, training jobs and predictions.")

origins = os.environ.get("EEG_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in origins if o.strip()],
                   allow_methods=["*"], allow_headers=["*"])

app.include_router(data.router)
app.include_router(models.router)
app.include_router(predict.router)


@app.get("/api/health", tags=["meta"])
def health():
    return {"status": "ok", "version": eeg_cluster.__version__, "dataset": str(DATA_PATH.name),
            "active_model": get_active_id(), "frontend_built": (FRONTEND_DIST / "index.html").exists()}


@app.get("/report", include_in_schema=False)
def report():
    if not REPORT_PATH.exists():
        raise HTTPException(404, "docs/analysis_report.html not found")
    return FileResponse(REPORT_PATH, media_type="text/html")


_NO_FRONTEND = """<!doctype html><meta charset="utf-8"><title>EEG Cluster Decoder API</title>
<body style="font-family:system-ui;max-width:640px;margin:48px auto;line-height:1.5;padding:0 16px">
<h1>Backend is running</h1><p>The frontend has not been built yet. Either run <code>npm install && npm run build</code>
in <code>frontend/</code> and reload, or start the dev server with <code>npm run dev</code> and open
<a href="http://localhost:5173">http://localhost:5173</a>.</p><p>API docs: <a href="/docs">/docs</a> ·
analysis report: <a href="/report">/report</a></p></body>"""

if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")


@app.get("/{full_path:path}", include_in_schema=False)
def spa(full_path: str):
    if full_path.startswith("api/"):
        raise HTTPException(404, "Unknown API route")
    f = (FRONTEND_DIST / full_path).resolve()
    if full_path and f.is_file() and FRONTEND_DIST.resolve() in f.parents:
        return FileResponse(f)
    index = FRONTEND_DIST / "index.html"
    if index.exists():
        return FileResponse(index, media_type="text/html")
    return HTMLResponse(_NO_FRONTEND)
