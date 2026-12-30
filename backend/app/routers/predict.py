"""Prediction endpoints: upload a CSV/XLSX file or send band powers as JSON."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from eeg_cluster.config import BANDS, CHANNELS, CLUSTERS, PROJECT_ROOT
from eeg_cluster.inference import UploadError, parse_upload, template_wide
from eeg_cluster.training import ModelLoadError, get_active_id, get_card, predict_proba

from .. import state

router = APIRouter(prefix="/api", tags=["predict"])
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SAMPLES_DIR = PROJECT_ROOT / "samples"


def _model_id(model_id: str | None) -> str:
    mid = model_id or get_active_id()
    if not mid:
        raise HTTPException(503, "No trained model yet - train one on the Train page or run `python -m scripts.train --activate`")
    return mid


def _score(wide: pd.DataFrame, info: list[dict], warnings: list[str], model_id: str, layout: str) -> dict:
    try:
        P, classes = predict_proba(model_id, wide)
        card = get_card(model_id)
    except (ModelLoadError, KeyError) as e:
        raise HTTPException(500, f"Model {model_id} could not be used: {e}")
    classes = np.asarray(classes)
    cols = [f"{ch}_{b}" for ch in CHANNELS for b in BANDS]
    in_sample = [state.match_training_trial(v) for v in wide[cols].to_numpy()]
    preds = []
    for i, (p, meta) in enumerate(zip(P, info)):
        k = int(classes[p.argmax()])
        preds.append({**meta, "pred": k, "confidence": round(float(p.max()), 4),
                      "proba": {str(int(c)): round(float(v), 4) for c, v in zip(classes, p)},
                      "correct": None if meta["true"] is None else bool(meta["true"] == k),
                      "training_trial": in_sample[i]})
    lab = [p for p in preds if p["true"] is not None]
    scored = None
    if lab:
        yt = np.array([p["true"] for p in lab]); yp = np.array([p["pred"] for p in lab])
        cm = [[int(((yt == a) & (yp == b)).sum()) for b in CLUSTERS] for a in CLUSTERS]
        scored = {"n": len(lab), "accuracy": round(float((yt == yp).mean()), 4), "confusion_matrix": cm, "chance": 0.25}
    n_in = sum(t is not None for t in in_sample)
    if n_in:
        warnings = warnings + [
            f"{n_in} of {len(preds)} trial(s) are part of the training data, so their predictions are in-sample and "
            f"optimistic. The honest accuracy of this model is its leave-one-subject-out score "
            f"({card['evaluation'].get('loso', {}).get('accuracy', float('nan')) * 100:.1f}%)."]
    return {"model_id": model_id, "model_name": card["model_name"], "feature_set": card["feature_set_label"],
            "layout": layout, "n_trials": len(preds), "warnings": warnings, "predictions": preds, "scored": scored,
            "honest_loso_accuracy": card["evaluation"].get("loso", {}).get("accuracy")}


@router.post("/predict")
async def predict_file(file: UploadFile = File(...), model_id: str | None = Query(None)):
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 20 MB)")
    try:
        wide, info, warnings = parse_upload(content, file.filename or "upload.csv")
    except UploadError as e:
        raise HTTPException(422, str(e))
    return _score(wide, info, warnings, _model_id(model_id), wide.attrs.get("layout", "unknown"))


class TrialIn(BaseModel):
    trial_id: str | None = None
    bands: dict[str, dict[str, float]] = Field(..., description="{channel: {band: power}} for all 14 channels x 5 bands")
    total_power: dict[str, float] | None = Field(None, description="optional {channel: TotalPower}")
    cluster: int | None = Field(None, description="optional true cluster (1-4) for scoring")


class PredictJSON(BaseModel):
    trials: list[TrialIn]
    model_id: str | None = None


@router.post("/predict/json")
def predict_json(req: PredictJSON):
    if not req.trials:
        raise HTTPException(422, "No trials")
    rows, info = [], []
    for i, t in enumerate(req.trials):
        row = {"trial_id": t.trial_id or f"trial_{i + 1}"}
        bands = {k.upper(): {b.lower(): v for b, v in d.items()} for k, d in t.bands.items()}
        for ch in CHANNELS:
            for b in BANDS:
                v = bands.get(ch, {}).get(b)
                if v is None or not np.isfinite(v) or v <= 0:
                    raise HTTPException(422, f"{row['trial_id']}: missing or non-positive {ch} {b}")
                row[f"{ch}_{b}"] = float(v)
            if t.total_power and ch in {k.upper() for k in t.total_power}:
                row[f"{ch}_TotalPower"] = float({k.upper(): v for k, v in t.total_power.items()}[ch])
        rows.append(row)
        info.append({"trial_id": row["trial_id"], "subject": None, "clip": None,
                     "true": t.cluster if t.cluster in CLUSTERS else None})
    from eeg_cluster.features import ensure_relative
    wide, how = ensure_relative(pd.DataFrame(rows))
    warnings = [] if how == "provided" else [f"Relative power computed from {how}."]
    return _score(wide, info, warnings, _model_id(req.model_id), "json")


@router.get("/predict/template")
def template():
    buf = io.StringIO()
    template_wide().to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=eeg_template_wide.csv"})


@router.get("/samples")
def samples():
    files = sorted(p.name for p in SAMPLES_DIR.glob("*") if p.suffix in (".csv", ".xlsx"))
    return {"samples": files}


@router.get("/samples/{name}")
def sample(name: str):
    p = (SAMPLES_DIR / name).resolve()
    if p.parent != SAMPLES_DIR.resolve() or not p.exists():
        raise HTTPException(404, "Unknown sample")
    return FileResponse(p, filename=p.name)
