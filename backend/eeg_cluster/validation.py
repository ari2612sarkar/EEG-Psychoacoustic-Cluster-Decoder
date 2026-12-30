"""Leak-free cross-validation.

Three schemes, each predicting every one of the 260 trials exactly once:

* ``loso`` - leave-one-subject-out (13 folds): does the model work on a **new listener**? (primary metric)
* ``lco``  - leave-clips-out (5 folds, one clip of every cluster held out for all listeners): **new sounds**?
* ``skf``  - stratified 10-fold on trials: most optimistic, listeners and clips are seen in training.

Hyper-parameters are tuned *inside* each training fold with group-aware inner folds (nested CV).
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold

from .config import CLUSTERS, SEED, n_jobs as default_n_jobs

SCHEME_LABELS = {"loso": "Leave-one-subject-out", "lco": "Leave-clips-out", "skf": "Stratified 10-fold"}


def make_splits(meta: pd.DataFrame, scheme: str, seed: int = SEED, n_repeats: int = 1) -> list[list[tuple]]:
    """List of repeats, each a list of (train_idx, test_idx). `meta` needs subject, clip_idx, cluster."""
    subj, cidx, y = meta["subject"].to_numpy(), meta["clip_idx"].to_numpy(), meta["cluster"].to_numpy()
    idx = np.arange(len(meta))
    if scheme == "loso":
        return [[(idx[subj != s], idx[subj == s]) for s in np.unique(subj)]]
    if scheme == "lco":
        return [[(idx[cidx != k], idx[cidx == k]) for k in np.unique(cidx)]]
    if scheme == "skf":
        return [list(StratifiedKFold(10, shuffle=True, random_state=seed + r).split(idx, y)) for r in range(n_repeats)]
    raise ValueError(f"unknown scheme {scheme!r}")


def inner_splits(meta_tr: pd.DataFrame, scheme: str, seed: int = SEED) -> list[tuple]:
    idx = np.arange(len(meta_tr))
    if scheme == "loso":
        return list(GroupKFold(n_splits=4).split(idx, groups=meta_tr["subject"].to_numpy()))
    if scheme == "lco":
        g = meta_tr["clip_idx"].to_numpy()
        return [(idx[g != k], idx[g == k]) for k in np.unique(g)]
    return list(StratifiedKFold(3, shuffle=True, random_state=seed).split(idx, meta_tr["cluster"].to_numpy()))


def proba(model, X) -> np.ndarray:
    """Class probabilities; softmax of the decision function for models without predict_proba (SVC)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))
    d = np.asarray(model.decision_function(X))
    if d.ndim == 1:  # binary problems return one score per sample
        d = np.c_[-d, d]
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def tune(model, grid: dict | None, X, y, meta: pd.DataFrame, scheme: str):
    """Fit `model`, choosing hyper-parameters from `grid` with inner group-aware CV. Returns (fitted, params)."""
    if getattr(model, "accepts_meta", False):  # e.g. the ensemble tunes its own members with the same inner folds
        m = clone(model).fit(X, y, meta=meta, scheme=scheme)
        return m, getattr(m, "best_params_", {})
    if grid:
        gs = GridSearchCV(clone(model), grid, cv=inner_splits(meta, scheme), scoring="accuracy",
                          n_jobs=1, refit=True, error_score="raise")
        gs.fit(X, y)
        return gs.best_estimator_, gs.best_params_
    return clone(model).fit(X, y), {}


def _fold(model, grid, X, y, meta, tr, te, scheme):
    m, best = tune(model, grid, X[tr], y[tr], meta.iloc[tr], scheme)
    return te, proba(m, X[te]), best


def _parallel(tasks: list, n_jobs: int, progress: Callable[[int, int], None] | None):
    total = len(tasks)
    if progress is None:
        return Parallel(n_jobs=n_jobs)(tasks)
    try:  # joblib >= 1.3 streams results so progress can be reported fold by fold
        out = []
        for i, r in enumerate(Parallel(n_jobs=n_jobs, return_as="generator")(tasks), 1):
            out.append(r); progress(i, total)
        return out
    except TypeError:
        out = Parallel(n_jobs=n_jobs)(tasks)
        progress(total, total)
        return out


def evaluate(model, X, y, meta: pd.DataFrame, scheme: str, grid: dict | None = None, n_repeats: int = 1,
             n_jobs: int | None = None, progress: Callable[[int, int], None] | None = None) -> dict:
    """Out-of-fold probabilities for every trial; accuracy and macro-F1 pooled over all predictions."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    reps = make_splits(meta, scheme, n_repeats=n_repeats)
    tasks = [delayed(_fold)(model, grid, X, y, meta, tr, te, scheme) for rep in reps for tr, te in rep]
    res = _parallel(tasks, n_jobs, progress)
    accs, f1s, Ps, params = [], [], [], []
    k = 0
    for rep in reps:
        P = np.zeros((len(y), len(classes)))
        for _ in rep:
            te, p, best = res[k]; k += 1
            P[te] = p
            params.append(best)
        pred = classes[P.argmax(1)]
        accs.append(accuracy_score(y, pred)); f1s.append(f1_score(y, pred, average="macro")); Ps.append(P)
    return {"acc": float(np.mean(accs)), "f1": float(np.mean(f1s)), "P": Ps[0], "params": params, "classes": classes}


def balanced_assign(P: np.ndarray, groups, per_class: int = 5, classes: Iterable[int] = CLUSTERS) -> np.ndarray:
    """Design-aware decoding: every subject heard exactly 5 clips per cluster, so labels are assigned per subject
    with the Hungarian algorithm (maximum total log-probability, 5 per class). Transductive - needs the design."""
    classes = np.asarray(list(classes))
    groups = np.asarray(groups)
    pred = np.empty(len(P), dtype=int)
    for g in np.unique(groups):
        ii = np.where(groups == g)[0]
        k = max(1, len(ii) // len(classes)) if per_class is None else per_class
        if len(ii) != k * len(classes):  # design not complete for this group -> plain argmax
            pred[ii] = classes[P[ii].argmax(1)]
            continue
        r, c = linear_sum_assignment(-np.repeat(np.log(np.clip(P[ii], 1e-9, 1)), k, axis=1))
        pred[ii[r]] = classes[c // k]
    return pred


def chance_threshold(n: int, k: int = 4, alpha: float = 0.05) -> float:
    """Smallest accuracy that beats chance (1/k) with a one-sided binomial test at level alpha."""
    return float((stats.binom.ppf(1 - alpha, n, 1 / k) + 1) / n)


def binomial_p(n_correct: int, n: int, k: int = 4) -> float:
    return float(stats.binom.sf(n_correct - 1, n, 1 / k))


def permute_within(y, groups, rng) -> np.ndarray:
    """Shuffle labels within each group (keeps the 5-per-cluster design of every subject)."""
    y = np.asarray(y); groups = np.asarray(groups)
    yp = y.copy()
    for g in np.unique(groups):
        ii = np.where(groups == g)[0]
        yp[ii] = rng.permutation(y[ii])
    return yp


def _perm_once(model, X, y, meta, seed):
    yp = permute_within(y, meta["subject"].to_numpy(), np.random.default_rng(seed))
    return evaluate(model, X, yp, meta, "loso", n_jobs=1)["acc"]


def permutation_test(model, X, y, meta: pd.DataFrame, n_perm: int = 1000, n_jobs: int | None = None,
                     seed: int = 1000) -> dict:
    """LOSO permutation test with within-subject label shuffles (fixed hyper-parameters)."""
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    obs = evaluate(model, X, y, meta, "loso", n_jobs=n_jobs)["acc"]
    null = np.array(Parallel(n_jobs=n_jobs)(delayed(_perm_once)(model, X, y, meta, seed + i) for i in range(n_perm)))
    return {"observed": float(obs), "null": null, "p": float((1 + (null >= obs).sum()) / (n_perm + 1))}


def summarise(P: np.ndarray, y, subjects, classes=CLUSTERS) -> dict:
    """JSON-friendly metrics from out-of-fold probabilities."""
    classes = np.asarray(list(classes)); y = np.asarray(y); subjects = np.asarray(subjects)
    pred = classes[P.argmax(1)]
    per_subj = pd.Series(pred == y).groupby(subjects).mean()
    bal = balanced_assign(P, subjects)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "balanced_assignment_accuracy": float(accuracy_score(y, bal)),
        "n": int(len(y)),
        "n_correct": int((pred == y).sum()),
        "binomial_p": binomial_p(int((pred == y).sum()), len(y), len(classes)),
        "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
        "per_subject_accuracy": {str(int(k)): float(v) for k, v in per_subj.items()},
        "per_class_recall": {str(int(c)): float((pred[y == c] == c).mean()) for c in classes},
    }
