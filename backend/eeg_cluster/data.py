"""Loading the Excel workbook, building the trial-level table and auditing data quality.

The `Sound_Results` sheet stores one row per subject x clip x channel (3640 rows). The unit of
analysis is the *trial* (subject x clip), so the 14 channel rows are pivoted into columns named
``<channel>_<feature>`` -> 260 rows.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BANDS, CHANNELS, DATA_PATH

CAP = {b: b.capitalize() for b in BANDS}
META_COLS = ["Subject", "Epoch", "Part", "Trial", "Clip", "Channel", "subject", "order", "cluster", "Rating"]


def load_long(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """One row per subject x clip x channel, with cluster label, presentation order and rating."""
    s = pd.read_excel(path, sheet_name="Sound_Results")
    s["subject"] = s["Subject"].astype(str).str.extract(r"(?i)subject\s*0*(\d+)", expand=False).astype(int)
    for c in ["Part", "Trial", "Clip"]:
        s[c] = s[c].astype(int)
    s["order"] = s["Epoch"].astype(str).str.extract(r"Epoch_(\d+)", expand=False).astype(int)
    s["cluster"] = s["Clip"] // 10  # first digit of the clip code = cluster (problem statement)
    if "Rating" in s.columns:
        s = s.drop(columns=["Rating"])  # empty in this sheet; the real ratings are in the 'Ratings' sheet
    r = pd.read_excel(path, sheet_name="Ratings")
    r["subject"] = r["Subject"].astype(str).str.extract(r"(?i)subject\s*0*(\d+)", expand=False).astype(int)
    r[["Part", "Trial"]] = r[["Part", "Trial"]].astype(int)
    return s.merge(r[["subject", "Part", "Trial", "Rating"]], on=["subject", "Part", "Trial"],
                   how="left", validate="many_to_one")


def load_baselines(path: str | Path = DATA_PATH) -> pd.DataFrame:
    pre = pd.read_excel(path, sheet_name="Pre_Baselines")
    post = pd.read_excel(path, sheet_name="Post_Baseline")
    b = pd.concat([pre, post], ignore_index=True)
    b["subject"] = b["Subject"].astype(str).str.extract(r"(?i)subject\s*0*(\d+)", expand=False).astype(int)
    return b


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    """Pivot channel rows into one row per trial with columns ``<channel>_<feature>``."""
    value_cols = [c for c in long.columns if c not in META_COLS]
    w = long.pivot_table(index=["subject", "Clip"], columns="Channel", values=value_cols)
    w.columns = [f"{ch}_{c}" for c, ch in w.columns]
    meta = (long.drop_duplicates(["subject", "Clip"]).set_index(["subject", "Clip"])
                [["cluster", "order", "Part", "Trial", "Rating"]])
    out = meta.join(w).reset_index().sort_values(["subject", "Clip"]).reset_index(drop=True)
    out["clip_idx"] = out.groupby("cluster")["Clip"].rank(method="dense").astype(int)  # 1..5 inside each cluster
    out["trial_id"] = "S" + out["subject"].map("{:02d}".format) + "_C" + out["Clip"].astype(str)
    return out


@dataclass
class Dataset:
    long: pd.DataFrame
    wide: pd.DataFrame
    baselines: pd.DataFrame
    raw_sheets: dict

    @property
    def y(self) -> np.ndarray:
        return self.wide["cluster"].to_numpy()

    @property
    def subjects(self) -> np.ndarray:
        return self.wide["subject"].to_numpy()


@lru_cache(maxsize=4)
def load_dataset(path: str | None = None) -> Dataset:
    path = Path(path) if path else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}. Put the Excel file in data/ or set EEG_DATA_PATH.")
    sheets = pd.read_excel(path, sheet_name=None)
    long = load_long(path)
    return Dataset(long=long, wide=to_wide(long), baselines=load_baselines(path), raw_sheets=sheets)


def audit(ds: Dataset) -> list[dict]:
    """Integrity checks that decide what may be used as a feature."""
    long, base, raw = ds.long, ds.baselines, ds.raw_sheets["Sound_Results"]
    g = long.groupby(["subject", "Channel"])
    pre = base[base.Condition == "Pre_EyesClosed"].set_index(["subject", "Channel"])[BANDS].add_suffix("_preEC")
    post = base[base.Condition == "Post_EyesClosed"].set_index(["subject", "Channel"])[BANDS].add_suffix("_postEC")
    m = long.join(pre, on=["subject", "Channel"]).join(post, on=["subject", "Channel"])
    band_sum = float((long[BANDS].sum(axis=1) / long["TotalPower"]).median())
    trials = long.drop_duplicates(["subject", "Clip"])
    checks = [
        dict(id="structure", ok=bool(long.groupby("subject").size().eq(20 * len(CHANNELS)).all()),
             title="Every subject has 20 clips x 14 channels",
             detail=f"{long.subject.nunique()} subjects, {trials.shape[0]} trials, {long.shape[0]} channel rows."),
        dict(id="balance", ok=bool(trials.cluster.value_counts().nunique() == 1),
             title="Classes are balanced",
             detail="Counts per cluster: " + ", ".join(f"C{k}={v}" for k, v in trials.cluster.value_counts().sort_index().items())),
        dict(id="rating_empty", ok=False, severity="info",
             title="'Rating' column in Sound_Results is empty",
             detail=f"All {int(raw['Rating'].isna().sum())} values are missing; ratings are merged from the 'Ratings' sheet "
                    f"({int(long.drop_duplicates(['subject', 'Clip']).Rating.isna().sum())} missing after merge).")
        if "Rating" in raw.columns and raw["Rating"].isna().all() else
        dict(id="rating_empty", ok=True, title="Ratings present", detail="Rating column is populated."),
        dict(id="postec_constant", ok=not bool((g["PostEC_Delta_dB"].nunique() == 1).all()), severity="error",
             title="PostEC_* columns are constant within each subject",
             detail="They equal 10*log10(post-EC / pre-EC baseline): one value per subject x channel, identical for all 20 "
                    "trials. They carry no trial information (they only identify the subject) and are excluded. "
                    "Likely a bug in the preprocessing script."
                    if bool(np.allclose(m["PostEC_Delta_dB"], 10 * np.log10(m["delta_postEC"] / m["delta_preEC"]))) else
                    "PostEC columns do not vary within subject."),
        dict(id="ec_db", ok=bool(np.allclose(m["EC_Delta_dB"], 10 * np.log10(m["delta"] / m["delta_preEC"]))),
             severity="info", title="EC/EO dB and %-change columns are re-expressions of band power",
             detail="EC_*_dB = 10*log10(trial power / pre-EC baseline) and %-change = 100*(ratio-1): no new information "
                    "beyond the 70 band powers, but a useful per-subject normalisation."),
        dict(id="rel", ok=bool(np.allclose(long["RelAlpha"], long["alpha"] / long["TotalPower"])), severity="info",
             title="Rel* = band power / TotalPower",
             detail=f"Median (sum of the 5 bands) / TotalPower = {band_sum:.3f} (band edges overlap slightly)."),
        dict(id="label_leak", ok=False, severity="warning",
             title="'Clip' and 'Epoch' contain the label",
             detail="cluster = Clip // 10. These columns (and Part/Trial) must never be used as model inputs."),
    ]
    from scipy.stats import chi2_contingency
    chi2, p, *_ = chi2_contingency(pd.crosstab(trials["cluster"], trials["Part"]))
    same_order = trials.pivot(index="subject", columns="order", values="Clip").nunique(axis=0).min() == 1
    checks.append(dict(
        id="order", ok=bool(p > 0.05 and not same_order), severity="info",
        title="Presentation order is randomised per subject",
        detail=f"Cluster vs block (Part) independence: chi2={chi2:.2f}, p={p:.2f}; "
               f"{'some positions always play the same clip' if same_order else 'no position always plays the same clip'}."))
    return checks
