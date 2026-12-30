"""Model registry, background training jobs and the stored research benchmark."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from eeg_cluster.benchmark import load_benchmark
from eeg_cluster.features import FEATURE_SETS
from eeg_cluster.models import all_model_options
from eeg_cluster.training import (delete_model, get_active_id, get_card, list_models, set_active,
                                  train_model)

from .. import state
from ..jobs import jobs

router = APIRouter(prefix="/api", tags=["models"])


class TrainRequest(BaseModel):
    model_key: str = Field("svm_rbf", description="model key from /api/models/options")
    feature_set: str = Field("relative", description="deployable feature set key")
    schemes: list[str] = Field(default_factory=lambda: ["loso", "lco"], description="loso, lco and/or skf")
    activate: bool = Field(False, description="make the trained model the active prediction model")


@router.get("/models/options")
def options():
    return {"models": all_model_options(),
            "feature_sets": [{"key": f.key, "label": f.label, "description": f.description}
                             for f in FEATURE_SETS.values() if f.deployable],
            "schemes": [{"key": "loso", "label": "Leave-one-subject-out", "folds": 13},
                        {"key": "lco", "label": "Leave-clips-out", "folds": 5},
                        {"key": "skf", "label": "Stratified 10-fold", "folds": 10}]}


@router.get("/models")
def models():
    return {"active": get_active_id(), "models": list_models()}


@router.get("/models/{model_id}")
def model(model_id: str):
    try:
        return get_card(model_id)
    except KeyError:
        raise HTTPException(404, f"Unknown model {model_id}")


@router.post("/models/{model_id}/activate")
def activate(model_id: str):
    try:
        set_active(model_id)
    except KeyError:
        raise HTTPException(404, f"Unknown model {model_id}")
    return {"active": model_id}


@router.delete("/models/{model_id}")
def remove(model_id: str):
    try:
        delete_model(model_id)
    except KeyError:
        raise HTTPException(404, f"Unknown model {model_id}")
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {"deleted": model_id}


@router.post("/train", status_code=202)
def train(req: TrainRequest):
    keys = {o["key"] for o in all_model_options()}
    if req.model_key not in keys:
        raise HTTPException(422, f"Unknown model '{req.model_key}'")
    if req.feature_set not in FEATURE_SETS or not FEATURE_SETS[req.feature_set].deployable:
        raise HTTPException(422, f"Unknown feature set '{req.feature_set}'")
    schemes = [s for s in req.schemes if s in ("loso", "lco", "skf")]
    if not schemes:
        raise HTTPException(422, "Choose at least one of loso, lco, skf")
    ds = state.dataset()

    def run(progress):
        card = train_model(req.model_key, req.feature_set, tuple(schemes), ds=ds, progress=progress,
                           save=True, activate=req.activate)
        card.pop("oof_loso", None)
        return card

    job = jobs.submit("train", req.model_dump(), run)
    return job.public()


@router.get("/jobs")
def list_jobs():
    return {"busy": jobs.busy(), "jobs": [j.public() for j in jobs.list()]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, f"Unknown job {job_id}")
    return job.public()


@router.get("/benchmark")
def benchmark():
    b = load_benchmark()
    if b is None:
        raise HTTPException(404, "No benchmark yet - run `python -m scripts.benchmark` in backend/")
    return b
