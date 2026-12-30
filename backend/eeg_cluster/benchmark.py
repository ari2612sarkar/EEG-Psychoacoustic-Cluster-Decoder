"""The full research benchmark (same protocol as the analysis notebook), written to benchmark.json.

Sections: feature-set ablation, nested comparison of every model family on two feature sets,
SVM hyper-parameter sensitivity, fully nested feature-set selection, permutation tests, the
leakage pitfalls and the behavioural (rating) reference. Takes ~30 min on 2 cores, a few minutes
on 8+ cores. ``quick=True`` runs a reduced version for smoke tests.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import BANDS, BENCHMARK_PATH, CHANNELS, CLUSTERS, SEED
from .data import Dataset, load_dataset
from .features import engineer, subject_zscore
from .models import ENSEMBLE_MEMBERS, MODEL_SPECS
from .validation import (SCHEME_LABELS, balanced_assign, binomial_p, chance_threshold, evaluate,
                         permutation_test)

CAP = {b: b.capitalize() for b in BANDS}


def _r(x, nd=6):
    return round(float(x), nd)


class BlockSelect(TransformerMixin, BaseEstimator):
    """Keeps one named block of columns, so GridSearchCV can choose the feature set inside the folds."""

    def __init__(self, blocks=None, block=None):
        self.blocks = blocks
        self.block = block

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[:, self.blocks[self.block]]


def _fast_models():
    return {"LR": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=5000))]),
            "SVM-RBF": Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1))]),
            "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=1)}


def run_benchmark(ds: Dataset | None = None, quick: bool = False, log: Callable[[str], None] = print,
                  n_jobs: int | None = None) -> dict:
    ds = ds or load_dataset()
    w, y, subj = ds.wide, ds.y, ds.subjects
    meta = w[["subject", "clip_idx", "cluster"]].reset_index(drop=True)
    B = engineer(w)
    ENG = pd.concat([B[k] for k in ["logpow", "relpow", "ratios", "asym"]], axis=1)
    X_A = subject_zscore(ENG, subj)
    X_B = B["relpow"]
    n = len(y)
    out: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "quick": quick,
                 "n_trials": n, "chance": 1 / len(CLUSTERS), "threshold_p05": _r(chance_threshold(n)),
                 "schemes": SCHEME_LABELS,
                 "feature_sets": {
                     "A": {"label": "Engineered (245), per-subject z-score",
                           "description": "log power + relative power + ratios + asymmetry, z-scored within each subject. Pre-declared."},
                     "B": {"label": "Relative band power (70), no normalisation",
                           "description": "band / total power for 14 channels x 5 bands. Best representation in the ablation."}}}
    t_start = time.time()

    # 1. ablation -------------------------------------------------------------------------------------
    log("ablation ...")
    sets = {"absolute power (70)": B["abspow"], "log power (70)": B["logpow"], "relative power (70)": B["relpow"],
            "EC-baseline dB (70)": B["base_EC_dB"], "EO-baseline dB (70)": B["base_EO_dB"],
            "log + relative (140)": pd.concat([B["logpow"], B["relpow"]], axis=1),
            "engineered: log+rel+ratios+asym (245)": ENG,
            "engineered + regions + total (279)": pd.concat([B[k] for k in ["logpow", "relpow", "ratios", "asym", "region", "logtotal"]], axis=1),
            "all original columns (574)": w[[c for c in w.columns if c.split("_")[0] in CHANNELS]]}
    if quick:
        sets = dict(list(sets.items())[:3])
    abl = []
    for sname, Xs in sets.items():
        for norm in ["none", "subject z"]:
            Xn = Xs.values if norm == "none" else subject_zscore(Xs, subj).values
            for scheme in ["loso", "lco"]:
                for mname, mdl in _fast_models().items():
                    abl.append({"feature_set": sname, "normalisation": norm, "scheme": scheme, "model": mname,
                                "accuracy": _r(evaluate(mdl, Xn, y, meta, scheme, n_jobs=n_jobs)["acc"])})
    out["ablation"] = abl

    # 2. nested comparison of every model family --------------------------------------------------------
    from .models import is_available
    specs = {k: v for k, v in MODEL_SPECS.items() if is_available(k)}
    if quick:
        specs = {k: MODEL_SPECS[k] for k in ["logreg_l2", "lda", "svm_rbf", "random_forest", "catboost", "mlp"]}
    plan = {"A": (X_A.values, ["loso", "lco"] if quick else ["loso", "lco", "skf"]), "B": (X_B.values, ["loso", "lco"])}
    res, P_store = [], {}
    for fs, (Xf, schemes) in plan.items():
        for scheme in schemes:
            for key, spec in specs.items():
                t0 = time.time()
                r = evaluate(spec.make(), Xf, y, meta, scheme, grid=spec.grid or None, n_jobs=n_jobs)
                P_store[(fs, scheme, key)] = r["P"]
                res.append({"feature_set": fs, "scheme": scheme, "model_key": key, "model": spec.name,
                            "family": spec.family, "accuracy": _r(r["acc"]), "macro_f1": _r(r["f1"]),
                            "balanced_assignment": _r((balanced_assign(r["P"], subj) == y).mean()),
                            "params": [json.loads(json.dumps(p, default=str)) for p in r["params"]],
                            "seconds": _r(time.time() - t0, 1)})
                log(f"set {fs} | {scheme:4s} | {spec.name:34s} | {r['acc'] * 100:5.1f}% | {time.time() - t0:5.0f}s")
            members = [k for k in ENSEMBLE_MEMBERS if (fs, scheme, k) in P_store]
            P = np.mean([P_store[(fs, scheme, k)] for k in members], axis=0)
            pred = np.asarray(CLUSTERS)[P.argmax(1)]
            from sklearn.metrics import f1_score
            res.append({"feature_set": fs, "scheme": scheme, "model_key": "ensemble",
                        "model": "Soft-voting ensemble (5 models)", "family": "ensemble",
                        "accuracy": _r((pred == y).mean()), "macro_f1": _r(f1_score(y, pred, average="macro")),
                        "balanced_assignment": _r((balanced_assign(P, subj) == y).mean()), "params": [], "seconds": 0})
    out["models"] = res
    n_combos = len(specs) * 2
    out["threshold_bonferroni"] = _r(chance_threshold(n, alpha=0.05 / n_combos))
    out["n_model_set_combinations"] = n_combos

    # 3. SVM sensitivity on set B ------------------------------------------------------------------------
    log("SVM sensitivity ...")
    Cs, gammas = [0.1, 0.3, 1, 3, 10], ["scale", 0.003, 0.03]
    sens = []
    for scheme in ["loso", "lco"]:
        for C in Cs:
            for g in gammas:
                mdl = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=C, gamma=g))])
                sens.append({"scheme": scheme, "C": C, "gamma": str(g),
                             "accuracy": _r(evaluate(mdl, X_B.values, y, meta, scheme, n_jobs=n_jobs)["acc"])})
    out["svm_sensitivity"] = sens

    # 4. fully nested feature-set selection ----------------------------------------------------------------
    log("nested feature-set selection ...")
    cand = {"relative": B["relpow"], "log relative": np.log10(B["relpow"]), "log power": B["logpow"],
            "EC-baseline dB": B["base_EC_dB"], "engineered 245": ENG,
            "ratios + asymmetry": pd.concat([B["ratios"], B["asym"]], axis=1)}
    mats, blocks, c0 = [], {}, 0
    for nm, Xc in cand.items():
        for norm in ["none", "subject z"]:
            Xn = np.asarray(Xc, float) if norm == "none" else subject_zscore(Xc, subj).values
            mats.append(Xn)
            blocks[f"{nm} | {norm}"] = np.arange(c0, c0 + Xn.shape[1])
            c0 += Xn.shape[1]
    XB = np.hstack(mats)
    auto_specs = {
        "RBF-SVM: feature set + C + gamma tuned": (
            Pipeline([("blk", BlockSelect(blocks)), ("sc", StandardScaler()), ("clf", SVC())]),
            {"blk__block": list(blocks), "clf__C": [0.3, 1, 3], "clf__gamma": ["scale", 0.003, 0.03]}),
        "k-NN: feature set + k tuned": (
            Pipeline([("blk", BlockSelect(blocks)), ("sc", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"blk__block": list(blocks), "clf__n_neighbors": [5, 15, 31]}),
        "Logistic Regression: feature set + C tuned": (
            Pipeline([("blk", BlockSelect(blocks)), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
            {"blk__block": list(blocks), "clf__C": [0.01, 0.1, 1]}),
        "RBF-SVM on set B only: C + gamma tuned": (
            Pipeline([("blk", BlockSelect(blocks, "relative | none")), ("sc", StandardScaler()), ("clf", SVC())]),
            {"clf__C": [0.3, 1, 3], "clf__gamma": ["scale", 0.003, 0.03]}),
    }
    if quick:
        auto_specs = dict(list(auto_specs.items())[-1:])
    auto = []
    for nm, (est, grid) in auto_specs.items():
        for scheme in ["loso", "lco"]:
            r = evaluate(est, XB, y, meta, scheme, grid=grid, n_jobs=n_jobs)
            chosen = pd.Series([p.get("blk__block", "relative | none") for p in r["params"]]).value_counts()
            auto.append({"pipeline": nm, "scheme": scheme, "accuracy": _r(r["acc"]), "macro_f1": _r(r["f1"]),
                         "balanced_assignment": _r((balanced_assign(r["P"], subj) == y).mean()) if scheme == "loso" else None,
                         "blocks_chosen": {k: int(v) for k, v in chosen.items()}})
    out["nested_selection"] = auto

    # 5. permutation tests -----------------------------------------------------------------------------------
    log("permutation tests ...")
    svm1 = Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1))])
    lr01 = Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(C=0.01, max_iter=5000))])
    perms = []
    for name, mdl, Xp, n_perm in [("Set B: RBF-SVM (C=1), relative power", svm1, X_B.values, 100 if quick else 1000),
                                  ("Set A: RBF-SVM (C=1)", svm1, X_A.values, 30 if quick else 300),
                                  ("Set A: Logistic Regression (C=0.01)", lr01, X_A.values, 30 if quick else 300)]:
        pt = permutation_test(mdl, Xp, y, meta, n_perm=n_perm, n_jobs=n_jobs)
        counts, edges = np.histogram(pt["null"], bins=np.arange(0.12, 0.42, 0.01))
        perms.append({"name": name, "observed": _r(pt["observed"]), "p": _r(pt["p"]), "n_perm": n_perm,
                      "null_mean": _r(pt["null"].mean()), "null_p95": _r(np.percentile(pt["null"], 95)),
                      "null_max": _r(pt["null"].max()),
                      "hist": {"counts": counts.tolist(), "edges": [_r(e, 3) for e in edges]}})
        log(f"  {name}: observed {pt['observed'] * 100:.1f}%  p={pt['p']:.3f}")
    out["permutation"] = perms
    best = max(perms[0]["observed"], 0)
    out["binomial"] = {"best_fixed_config_p": binomial_p(round(best * n), n)}

    # 6. pitfalls ---------------------------------------------------------------------------------------------
    log("pitfalls ...")
    pit = []
    long = ds.long
    rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=n_jobs if n_jobs else -1)
    Xr, yr = long[["TotalPower", *BANDS, *[f"Rel{CAP[b]}" for b in BANDS]]].values, long["cluster"].values
    pit.append({"name": "Row-level random 5-fold (each channel row a sample)", "kind": "leaky",
                "accuracy": _r(cross_val_score(rf, Xr, yr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean())})
    pit.append({"name": "Row-level, rows of one trial kept together", "kind": "correct",
                "accuracy": _r(cross_val_score(rf, Xr, yr, cv=GroupKFold(5),
                                               groups=long["subject"].astype(str) + "_" + long["Clip"].astype(str)).mean())})

    def select_then_cv(X, yv, k=10, reps=5):
        Xk = SelectKBest(f_classif, k=k).fit_transform(X, yv)
        return np.mean([cross_val_score(Pipeline([("sc", StandardScaler()), ("clf", SVC())]), Xk, yv,
                                        cv=StratifiedKFold(10, shuffle=True, random_state=r)).mean() for r in range(reps)])

    def select_inside(X, yv, k=10, reps=5):
        pipe = Pipeline([("sc", StandardScaler()), ("sel", SelectKBest(f_classif, k=k)), ("clf", SVC())])
        return np.mean([cross_val_score(pipe, X, yv, cv=StratifiedKFold(10, shuffle=True, random_state=r)).mean()
                        for r in range(reps)])

    rng = np.random.default_rng(1)
    pit.append({"name": "Top-10 features picked on ALL data, then 10-fold CV", "kind": "leaky",
                "accuracy": _r(select_then_cv(X_A.values, y))})
    pit.append({"name": "Same, with randomly shuffled labels (pure noise)", "kind": "leaky",
                "accuracy": _r(np.mean([select_then_cv(X_A.values, rng.permutation(y)) for _ in range(10)]))})
    pit.append({"name": "Top-10 selection inside each fold", "kind": "correct",
                "accuracy": _r(select_inside(X_A.values, y))})
    pit.append({"name": "Trial-level 10-fold without per-subject normalisation (LR)", "kind": "biased",
                "accuracy": _r(evaluate(_fast_models()["LR"], ENG.values, y, meta, "skf", n_jobs=n_jobs)["acc"])})
    pit.append({"name": "Best ablation configuration, quoted as if chosen in advance", "kind": "optimistic",
                "accuracy": max(a["accuracy"] for a in abl if a["scheme"] == "loso")})
    sel = [a for a in auto if a["pipeline"].startswith("RBF-SVM: feature set") and a["scheme"] == "loso"]
    if sel:
        pit.append({"name": "Same SVM family, feature set + hyper-parameters chosen inside CV", "kind": "correct",
                    "accuracy": sel[0]["accuracy"]})
    out["pitfalls"] = pit

    # 7. ratings (behavioural reference, outside the PS) --------------------------------------------------------
    log("ratings ...")
    rz = w.groupby("subject")["Rating"].transform(lambda s: (s - s.mean()) / s.std()).values
    beh = []
    for sname, Xb in {"rating (raw)": w[["Rating"]].values, "rating (z within subject)": rz[:, None],
                      "EEG set A + rating z": np.c_[X_A.values, rz]}.items():
        for mname, mdl in {"Logistic Regression": Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=5000))]),
                           "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=1)}.items():
            r = evaluate(mdl, Xb, y, meta, "loso", n_jobs=n_jobs)
            beh.append({"inputs": sname, "model": mname, "accuracy": _r(r["acc"]),
                        "balanced_assignment": _r((balanced_assign(r["P"], subj) == y).mean())})
    out["ratings_models"] = beh
    out["runtime_seconds"] = _r(time.time() - t_start, 1)
    return out


def save_benchmark(result: dict, path=BENCHMARK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))


def load_benchmark(path=BENCHMARK_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None
