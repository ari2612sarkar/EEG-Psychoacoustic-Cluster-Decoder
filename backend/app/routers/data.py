"""Dataset, data-quality audit, exploratory analysis and per-trial endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from eeg_cluster.analysis import trial_profile
from eeg_cluster.benchmark import load_benchmark
from eeg_cluster.training import get_active_id, get_card

from .. import state

router = APIRouter(prefix="/api", tags=["data"])

EDA_SECTIONS = ["overview", "ratings", "variance", "friedman", "pca", "correlation", "channels", "distributions", "order"]


def _headline() -> dict:
    """Key numbers for the dashboard, taken from the stored benchmark and the active model card."""
    out: dict = {}
    b = load_benchmark()
    if b:
        loso = [m for m in b["models"] if m["scheme"] == "loso"]
        for fs in ("A", "B"):
            rows = sorted([m for m in loso if m["feature_set"] == fs], key=lambda m: -m["accuracy"])
            if rows:
                out[f"best_{fs}"] = {"model": rows[0]["model"], "accuracy": rows[0]["accuracy"]}
        sel = [a for a in b.get("nested_selection", []) if a["pipeline"].startswith("RBF-SVM: feature set") and a["scheme"] == "loso"]
        if sel:
            out["blind_nested"] = sel[0]["accuracy"]
        out["threshold_p05"] = b["threshold_p05"]
        out["threshold_bonferroni"] = b.get("threshold_bonferroni")
        perm = b.get("permutation", [])
        if perm:
            out["permutation"] = {k: perm[0][k] for k in ("name", "observed", "p", "n_perm")}
    mid = get_active_id()
    if mid:
        try:
            c = get_card(mid)
            out["active_model"] = {"model_id": mid, "model_name": c["model_name"], "feature_set_label": c["feature_set_label"],
                                   **{s: {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]} for s, m in c["evaluation"].items()}}
        except KeyError:
            pass
    return out


@router.get("/overview")
def overview():
    e = state.eda()
    return {"overview": e["overview"], "audit": state.audit_checks(), "headline": _headline(),
            "variance_median": e["variance"]["median"], "noise_level": e["variance"]["noise_level"],
            "friedman": {k: {kk: e["friedman"][k][kk] for kk in ("n_features", "n_p05", "n_q05", "expected_by_chance")}
                         for k in ("log_power", "engineered")},
            "ratings_friedman": e["ratings"]["friedman"], "silhouette": e["pca"]["silhouette"],
            "artefacts": {k: e["channels"][k] for k in ("outlier_rows_pct", "trials_with_outlier_pct")}}


@router.get("/eda")
def eda_all():
    return state.eda()


@router.get("/eda/{section}")
def eda_section(section: str):
    if section not in EDA_SECTIONS:
        raise HTTPException(404, f"Unknown section. Options: {EDA_SECTIONS}")
    return state.eda()[section]


def _oof_index() -> dict:
    mid = get_active_id()
    if not mid:
        return {}
    try:
        card = get_card(mid)
    except KeyError:
        return {}
    return {o["trial_id"]: o for o in (card.get("oof_loso") or [])}


@router.get("/trials")
def trials(subject: int | None = Query(None, description="filter by subject number")):
    w = state.dataset().wide
    if subject is not None:
        w = w[w.subject == subject]
    oof = _oof_index()
    out = []
    for r in w.itertuples():
        o = oof.get(r.trial_id)
        out.append({"trial_id": r.trial_id, "subject": int(r.subject), "clip": int(r.Clip), "cluster": int(r.cluster),
                    "rating": float(r.Rating), "order": int(r.order),
                    "oof_pred": None if o is None else o["pred"], "oof_proba": None if o is None else o["proba"]})
    return {"active_model": get_active_id(), "trials": out}


@router.get("/trials/{trial_id}")
def trial(trial_id: str):
    w = state.dataset().wide
    row = w[w.trial_id == trial_id]
    if row.empty:
        raise HTTPException(404, f"Unknown trial {trial_id}")
    prof = trial_profile(state.dataset(), int(row.iloc[0].subject), int(row.iloc[0].Clip))
    o = _oof_index().get(trial_id)
    prof["oof"] = None if o is None else {"pred": o["pred"], "proba": o["proba"], "model_id": get_active_id()}
    return prof
