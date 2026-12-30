"""Turn an uploaded CSV / Excel file into the trial-level table the models expect.

Two layouts are accepted:

* **long** (same as the `Sound_Results` sheet): one row per trial x channel with columns
  ``Channel, delta, theta, alpha, beta, gamma`` plus a trial identifier (``trial_id``, or ``Subject`` +
  ``Epoch``/``Clip``). Optional: ``TotalPower``, ``RelDelta`` ... ``RelGamma``, ``Clip`` or ``cluster``.
* **wide**: one row per trial with 70 columns ``<channel>_<band>`` (e.g. ``AF3_delta``). Optional:
  ``<channel>_TotalPower``, ``trial_id``, ``subject``, ``Clip`` or ``cluster``.

If ``Clip`` or ``cluster`` is present the predictions are also scored against it.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .config import BANDS, CHANNELS
from .features import ensure_relative

CAP = {b: b.capitalize() for b in BANDS}


class UploadError(ValueError):
    pass


def _read(content: bytes, filename: str) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith((".xlsx", ".xlsm", ".xls")):
            sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
            return sheets.get("Sound_Results", next(iter(sheets.values())))
        if name.endswith((".csv", ".txt")):
            return pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise UploadError(f"Could not read {filename}: {e}") from e
    raise UploadError("Unsupported file type - upload .csv or .xlsx")


def _canon(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names: bands lower-case, known meta columns in canonical spelling."""
    ren = {}
    known = {"channel": "Channel", "subject": "Subject", "epoch": "Epoch", "clip": "Clip", "cluster": "cluster",
             "trial_id": "trial_id", "trialid": "trial_id", "trial": "Trial", "totalpower": "TotalPower",
             "total_power": "TotalPower", "part": "Part", "rating": "Rating"}
    for c in df.columns:
        k = str(c).strip()
        low = k.lower().replace(" ", "")
        if low in BANDS:
            ren[c] = low
        elif low in known:
            ren[c] = known[low]
        elif low.startswith("rel") and low[3:] in BANDS:
            ren[c] = f"Rel{CAP[low[3:]]}"
        else:
            ren[c] = k
    return df.rename(columns=ren)


def _wide_from_long(df: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    missing = [b for b in BANDS if b not in df.columns]
    if missing:
        raise UploadError(f"Long format needs band columns {BANDS}; missing {missing}")
    df = df.copy()
    df["Channel"] = df["Channel"].astype(str).str.strip().str.upper()
    unknown = sorted(set(df["Channel"]) - set(CHANNELS))
    if unknown:
        warnings.append(f"Ignored rows for unknown channels: {', '.join(unknown)}")
        df = df[df["Channel"].isin(CHANNELS)]
    if "trial_id" not in df.columns:
        keys = [k for k in (["Subject", "Epoch"], ["Subject", "Clip"], ["Epoch"]) if all(c in df.columns for c in k)]
        if not keys:
            raise UploadError("Long format needs a trial identifier: 'trial_id', or 'Subject' + 'Epoch'/'Clip'")
        df["trial_id"] = (df[keys[0]].astype(str).apply(lambda col: col.str.replace(r"\.set$", "", regex=True))
                          .agg(" ".join, axis=1))
    values = [c for c in [*BANDS, "TotalPower", *[f"Rel{CAP[b]}" for b in BANDS]] if c in df.columns]
    dup = df.duplicated(["trial_id", "Channel"]).sum()
    if dup:
        raise UploadError(f"{dup} duplicated trial x channel rows")
    w = df.pivot_table(index="trial_id", columns="Channel", values=values, aggfunc="first")
    w.columns = [f"{ch}_{v}" for v, ch in w.columns]
    meta_cols = [c for c in ["Subject", "Clip", "cluster", "Epoch"] if c in df.columns]
    meta = df.drop_duplicates("trial_id").set_index("trial_id")[meta_cols]
    w = meta.join(w).reset_index()
    order = df.drop_duplicates("trial_id")["trial_id"].tolist()
    return w.set_index("trial_id").loc[order].reset_index()


def _canon_wide(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        m = re.match(r"^\s*([A-Za-z]+\d*)[ _\-]+([A-Za-z]+)\s*$", str(c))
        if m and m.group(1).upper() in CHANNELS:
            ch, feat = m.group(1).upper(), m.group(2).lower()
            if feat in BANDS:
                ren[c] = f"{ch}_{feat}"
            elif feat in ("totalpower", "total"):
                ren[c] = f"{ch}_TotalPower"
            elif feat.startswith("rel") and feat[3:] in BANDS:
                ren[c] = f"{ch}_Rel{CAP[feat[3:]]}"
    return df.rename(columns=ren)


def parse_upload(content: bytes, filename: str) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Returns (wide table with standard columns, per-trial info, warnings)."""
    warnings: list[str] = []
    df = _canon(_read(content, filename))
    if df.empty:
        raise UploadError("The file is empty")
    if "Channel" in df.columns:
        w = _wide_from_long(df, warnings)
        layout = "long"
    else:
        w = _canon_wide(df)
        layout = "wide"
        if "trial_id" not in w.columns:
            w["trial_id"] = [f"trial_{i + 1}" for i in range(len(w))]
    need = [f"{ch}_{b}" for ch in CHANNELS for b in BANDS]
    missing = [c for c in need if c not in w.columns]
    if missing:
        raise UploadError(f"{layout.capitalize()} layout: missing {len(missing)} of the 70 channel x band values, "
                          f"e.g. {', '.join(missing[:6])}. Every trial needs all 14 channels x 5 bands.")
    vals = w[need].apply(pd.to_numeric, errors="coerce")
    bad = vals.isna().any(axis=1)
    if bad.any():
        raise UploadError(f"{int(bad.sum())} trial(s) have missing or non-numeric band powers: "
                          f"{', '.join(map(str, w.loc[bad, 'trial_id'].head(5)))}")
    if (vals <= 0).any().any():
        raise UploadError("Band powers must be positive (they are spectral power values, not dB)")
    w[need] = vals
    w, how = ensure_relative(w)
    if how != "provided":
        warnings.append(f"Relative power computed from {how}.")
    true = None
    if "cluster" in w.columns:
        true = pd.to_numeric(w["cluster"], errors="coerce")
    elif "Clip" in w.columns:
        true = pd.to_numeric(w["Clip"], errors="coerce") // 10
    info = []
    for i, r in w.iterrows():
        t = None if true is None or pd.isna(true.iloc[i]) else int(true.iloc[i])
        info.append({"trial_id": str(r["trial_id"]),
                     "subject": None if "Subject" not in w.columns else str(r["Subject"]),
                     "clip": None if "Clip" not in w.columns or pd.isna(r["Clip"]) else int(r["Clip"]),
                     "true": t if t in (1, 2, 3, 4) else None})
    if any(i["true"] is None for i in info) and any(i["true"] is not None for i in info):
        warnings.append("Some trials have no valid label; accuracy is computed on the labelled ones only.")
    w.attrs["layout"] = layout
    return w, info, warnings


def template_wide(n_rows: int = 0) -> pd.DataFrame:
    cols = ["trial_id", "subject", "cluster"] + [f"{ch}_{b}" for ch in CHANNELS for b in BANDS] + \
           [f"{ch}_TotalPower" for ch in CHANNELS]
    return pd.DataFrame(columns=cols, index=range(n_rows))
