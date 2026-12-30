"""Train, evaluate (nested CV), save and load models.

A trained model is stored as ``artifacts/models/<model_id>/model.joblib`` with a ``card.json`` next to it
holding the honest out-of-fold metrics, the chosen hyper-parameters and the out-of-fold prediction for
every trial. ``artifacts/active_model.json`` points at the model used by the prediction API.
"""
from __future__ import annotations

import json
import platform
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import sklearn

from .config import ACTIVE_MODEL_PATH, CLUSTERS, MODELS_DIR
from .data import Dataset, load_dataset
from .features import FEATURE_SETS, build_features
from .models import all_model_options, make_model
from .validation import SCHEME_LABELS, evaluate, make_splits, summarise, tune

DEFAULT_MODEL = ("svm_rbf", "relative")
_cache: dict[str, dict] = {}


class ModelLoadError(RuntimeError):
    pass


def _model_name(key: str) -> str:
    return next(o["name"] for o in all_model_options() if o["key"] == key)


def train_model(model_key: str = DEFAULT_MODEL[0], feature_set: str = DEFAULT_MODEL[1],
                schemes: tuple[str, ...] = ("loso", "lco"), ds: Dataset | None = None,
                progress: Callable[[float, str], None] | None = None, n_jobs: int | None = None,
                save: bool = True, activate: bool = False) -> dict:
    """Nested-CV evaluation under each scheme, then a final fit on all 260 trials."""
    if feature_set not in FEATURE_SETS or not FEATURE_SETS[feature_set].deployable:
        raise ValueError(f"Feature set '{feature_set}' is not available for deployment")
    ds = ds or load_dataset()
    t0 = time.time()
    X = build_features(ds.wide, feature_set)
    y, subjects = ds.y, ds.subjects
    meta = ds.wide[["subject", "clip_idx", "cluster"]].reset_index(drop=True)
    model, grid = make_model(model_key)
    folds = {s: sum(len(r) for r in make_splits(meta, s)) for s in schemes}
    total = sum(folds.values()) + 1
    done = 0

    def report(msg):
        if progress:
            progress(done / total, msg)

    evaluation, oof = {}, None
    for scheme in schemes:
        report(f"Evaluating with {SCHEME_LABELS[scheme]} ({folds[scheme]} folds)")
        base = done

        def cb(i, n, base=base, scheme=scheme):
            nonlocal done
            done = base + i
            report(f"{SCHEME_LABELS[scheme]}: fold {i}/{n}")

        r = evaluate(model, X.values, y, meta, scheme, grid=grid, n_jobs=n_jobs, progress=cb)
        done = base + folds[scheme]
        m = summarise(r["P"], y, subjects)
        m["chosen_params"] = dict(Counter(json.dumps(p, sort_keys=True, default=str) for p in r["params"]).most_common())
        evaluation[scheme] = m
        if scheme == "loso":
            pred = np.asarray(CLUSTERS)[r["P"].argmax(1)]
            oof = [{"trial_id": t, "subject": int(s), "clip": int(c), "true": int(tc), "pred": int(p),
                    "proba": [round(float(v), 4) for v in pr]}
                   for t, s, c, tc, p, pr in zip(ds.wide.trial_id, subjects, ds.wide.Clip, y, pred, r["P"])]

    report("Fitting the final model on all trials")
    final, best = tune(model, grid, X.values, y, meta, "loso")
    done = total
    report("Done")
    created = datetime.now(timezone.utc)
    model_id = f"{model_key}__{feature_set}__{created.strftime('%Y%m%dT%H%M%S')}"
    card = {
        "model_id": model_id, "model_key": model_key, "model_name": _model_name(model_key),
        "feature_set": feature_set, "feature_set_label": FEATURE_SETS[feature_set].label,
        "n_features": int(X.shape[1]), "classes": CLUSTERS, "final_params": json.loads(json.dumps(best, default=str)),
        "evaluation": evaluation, "oof_loso": oof, "created_at": created.isoformat(timespec="seconds"),
        "train_seconds": round(time.time() - t0, 1), "n_trials": int(len(y)),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    if save:
        d = MODELS_DIR / model_id
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump({"estimator": final, "feature_set": feature_set, "feature_names": list(X.columns),
                     "classes": CLUSTERS, "sklearn_version": sklearn.__version__}, d / "model.joblib")
        (d / "card.json").write_text(json.dumps(card, indent=1))
        if activate:
            set_active(model_id)
    return card


def list_models() -> list[dict]:
    out = []
    active = get_active_id()
    for d in sorted(MODELS_DIR.glob("*/card.json")):
        try:
            c = json.loads(d.read_text())
        except Exception:
            continue
        c.pop("oof_loso", None)
        c["active"] = c["model_id"] == active
        out.append(c)
    return sorted(out, key=lambda c: c["created_at"], reverse=True)


def get_card(model_id: str) -> dict:
    p = MODELS_DIR / model_id / "card.json"
    if not p.exists():
        raise KeyError(model_id)
    return json.loads(p.read_text())


def load_model(model_id: str) -> dict:
    if model_id in _cache:
        return _cache[model_id]
    p = MODELS_DIR / model_id / "model.joblib"
    if not p.exists():
        raise ModelLoadError(f"Model file missing: {p}")
    try:
        obj = joblib.load(p)
    except Exception as e:  # e.g. pickled with an incompatible scikit-learn version
        raise ModelLoadError(f"Could not load {model_id}: {e}") from e
    _cache[model_id] = obj
    return obj


def delete_model(model_id: str) -> None:
    if model_id == get_active_id():
        raise ValueError("Cannot delete the active model; activate another one first")
    d = MODELS_DIR / model_id
    if not d.exists():
        raise KeyError(model_id)
    shutil.rmtree(d)
    _cache.pop(model_id, None)


def get_active_id() -> str | None:
    if ACTIVE_MODEL_PATH.exists():
        try:
            return json.loads(ACTIVE_MODEL_PATH.read_text()).get("model_id")
        except Exception:
            return None
    return None


def set_active(model_id: str) -> None:
    get_card(model_id)  # raises KeyError if unknown
    ACTIVE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ACTIVE_MODEL_PATH.write_text(json.dumps({"model_id": model_id}))


def ensure_active_model(progress: Callable[[float, str], None] | None = None) -> str:
    """Return the active model id, training and activating the default model if none can be loaded."""
    mid = get_active_id()
    if mid:
        try:
            obj = load_model(mid)
            if obj.get("sklearn_version") == sklearn.__version__:
                return mid
        except (ModelLoadError, KeyError):
            pass
    card = train_model(*DEFAULT_MODEL, progress=progress, save=True, activate=True)
    return card["model_id"]


def predict_proba(model_id: str, wide: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    obj = load_model(model_id)
    X = build_features(wide, obj["feature_set"])
    X = X[obj["feature_names"]]
    from .validation import proba
    return proba(obj["estimator"], X.values), obj["classes"]
