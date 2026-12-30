"""Feature engineering on the trial-level (wide) table.

All features are computed per trial from the 14 x 5 band powers, so a trained model can score a
single new trial on its own. The only exception is per-subject z-scoring, which needs several
unlabelled trials of the same subject and is therefore used for research only (not for deployment).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .config import BANDS, CHANNELS, PAIRS, REGIONS

CAP = {b: b.capitalize() for b in BANDS}


def band_cols() -> list[str]:
    return [f"{ch}_{b}" for ch in CHANNELS for b in BANDS]


def ensure_relative(w: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Make sure `<ch>_Rel<Band>` columns exist. Returns (table, how they were obtained)."""
    w = w.copy()
    rel_cols = [f"{ch}_Rel{CAP[b]}" for ch in CHANNELS for b in BANDS]
    if all(c in w.columns for c in rel_cols):
        return w, "provided"
    how = "TotalPower"
    for ch in CHANNELS:
        if f"{ch}_TotalPower" in w.columns and w[f"{ch}_TotalPower"].notna().all():
            total = w[f"{ch}_TotalPower"]
        else:
            total = w[[f"{ch}_{b}" for b in BANDS]].sum(axis=1)
            how = "sum of the five bands (TotalPower missing)"
        for b in BANDS:
            w[f"{ch}_Rel{CAP[b]}"] = w[f"{ch}_{b}"] / total
    return w, how


def engineer(w: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Feature blocks built from the per-trial band powers."""
    w, _ = ensure_relative(w)
    B: dict[str, pd.DataFrame] = {}
    B["abspow"] = pd.DataFrame({f"{ch}_{b}": w[f"{ch}_{b}"] for ch in CHANNELS for b in BANDS}, index=w.index)
    B["logpow"] = pd.DataFrame({f"{ch}_log_{b}": np.log10(w[f"{ch}_{b}"]) for ch in CHANNELS for b in BANDS}, index=w.index)
    B["relpow"] = pd.DataFrame({f"{ch}_rel_{b}": w[f"{ch}_Rel{CAP[b]}"] for ch in CHANNELS for b in BANDS}, index=w.index)
    B["logrel"] = np.log10(B["relpow"]).rename(columns=lambda c: c.replace("_rel_", "_logrel_"))
    if all(f"{ch}_TotalPower" in w.columns for ch in CHANNELS):
        B["logtotal"] = pd.DataFrame({f"{ch}_log_total": np.log10(w[f"{ch}_TotalPower"]) for ch in CHANNELS}, index=w.index)
    for cond in ["EC", "EO"]:
        cols = [f"{ch}_{cond}_{CAP[b]}_dB" for ch in CHANNELS for b in BANDS]
        if all(c in w.columns for c in cols):
            B[f"base_{cond}_dB"] = pd.DataFrame({f"{ch}_{cond}_{b}_dB": w[f"{ch}_{cond}_{CAP[b]}_dB"]
                                                 for ch in CHANNELS for b in BANDS}, index=w.index)
    rat = {}
    for ch in CHANNELS:
        P = {b: w[f"{ch}_{b}"] for b in BANDS}
        rat[f"{ch}_theta/beta"] = np.log10(P["theta"] / P["beta"])
        rat[f"{ch}_alpha/beta"] = np.log10(P["alpha"] / P["beta"])
        rat[f"{ch}_theta/alpha"] = np.log10(P["theta"] / P["alpha"])
        rat[f"{ch}_beta/(alpha+theta)"] = np.log10(P["beta"] / (P["alpha"] + P["theta"]))
        rat[f"{ch}_slow/fast"] = np.log10((P["delta"] + P["theta"]) / (P["beta"] + P["gamma"]))
    B["ratios"] = pd.DataFrame(rat, index=w.index)
    B["asym"] = pd.DataFrame({f"asym_{r}-{l}_{b}": np.log10(w[f"{r}_{b}"]) - np.log10(w[f"{l}_{b}"])
                              for l, r in PAIRS for b in BANDS}, index=w.index)
    B["region"] = pd.DataFrame({f"reg_{n}_{b}": B["logpow"][[f"{ch}_log_{b}" for ch in chs]].mean(axis=1)
                                for n, chs in REGIONS.items() for b in BANDS}, index=w.index)
    return B


def subject_zscore(X: pd.DataFrame, subjects) -> pd.DataFrame:
    """Standardise every feature within each subject across that subject's own trials (label-free).

    In leave-one-subject-out CV it only uses the held-out subject's own *unlabelled* trials, so it is
    leak-free but transductive: a new subject must contribute a batch of trials before prediction."""
    X = pd.DataFrame(X).astype(float)
    g = X.groupby(np.asarray(subjects))
    return (X - g.transform("mean")) / g.transform("std").replace(0, 1.0)


@dataclass(frozen=True)
class FeatureSet:
    key: str
    label: str
    description: str
    build: Callable[[dict[str, pd.DataFrame]], pd.DataFrame]
    deployable: bool = True  # False = needs per-subject normalisation over a batch of trials


FEATURE_SETS: dict[str, FeatureSet] = {
    "relative": FeatureSet(
        "relative", "Relative band power (70)",
        "Band power divided by total power, 14 channels x 5 bands. Cancels each listener's overall signal gain while "
        "keeping the spectral shape - the strongest representation in the benchmark.",
        lambda B: B["relpow"]),
    "log_relative": FeatureSet(
        "log_relative", "Log relative band power (70)", "log10 of the relative band powers.",
        lambda B: B["logrel"]),
    "log_power": FeatureSet(
        "log_power", "Log absolute band power (70)",
        "log10 of the absolute band powers. Dominated by between-subject differences.",
        lambda B: B["logpow"]),
    "engineered": FeatureSet(
        "engineered", "Engineered (245)",
        "Log power + relative power + spectral ratios (theta/beta, alpha/beta, theta/alpha, engagement, slow/fast) + "
        "hemispheric asymmetry for 7 electrode pairs.",
        lambda B: pd.concat([B[k] for k in ["logpow", "relpow", "ratios", "asym"]], axis=1)),
}


def build_features(w: pd.DataFrame, key: str) -> pd.DataFrame:
    if key not in FEATURE_SETS:
        raise KeyError(f"Unknown feature set '{key}'. Options: {list(FEATURE_SETS)}")
    return FEATURE_SETS[key].build(engineer(w))
