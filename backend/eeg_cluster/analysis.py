"""Exploratory analysis and feature statistics, returned as JSON-friendly dictionaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import BANDS, CHANNELS, CLUSTERS, SEED
from .data import Dataset
from .features import engineer, subject_zscore

CAP = {b: b.capitalize() for b in BANDS}


def _f(x, nd=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def overview(ds: Dataset) -> dict:
    w = ds.wide
    return {
        "n_subjects": int(w.subject.nunique()), "n_trials": int(len(w)), "n_channels": len(CHANNELS),
        "n_bands": len(BANDS), "n_clips": int(w.Clip.nunique()), "channels": CHANNELS, "bands": BANDS,
        "subjects": [int(s) for s in sorted(w.subject.unique())], "clusters": CLUSTERS,
        "clips": {str(k): sorted(int(c) for c in g.Clip.unique()) for k, g in w.groupby("cluster")},
        "class_counts": {str(int(k)): int(v) for k, v in w.cluster.value_counts().sort_index().items()},
        "chance": 1 / len(CLUSTERS),
        "sheets": {k: {"rows": int(v.shape[0]), "columns": int(v.shape[1])} for k, v in ds.raw_sheets.items()},
    }


def ratings(ds: Dataset) -> dict:
    w = ds.wide
    M = w.groupby(["subject", "cluster"])["Rating"].mean().unstack()
    chi2, p = stats.friedmanchisquare(*[M[k] for k in M.columns])
    by_cluster = w.groupby("cluster")["Rating"].agg(["mean", "std", "median", "count"])
    by_clip = w.groupby("Clip")["Rating"].agg(["mean", "sem"])
    return {
        "friedman": {"chi2": _f(chi2), "p": float(p), "kendall_w": _f(chi2 / (M.shape[0] * (M.shape[1] - 1)))},
        "by_cluster": [{"cluster": int(k), "mean": _f(r["mean"]), "sd": _f(r["std"]), "median": _f(r["median"]),
                        "n": int(r["count"])} for k, r in by_cluster.iterrows()],
        "by_clip": [{"clip": int(k), "cluster": int(k) // 10, "mean": _f(r["mean"]), "sem": _f(r["sem"])}
                    for k, r in by_clip.iterrows()],
        "points": [{"cluster": int(c), "rating": _f(r, 2)} for c, r in zip(w.cluster, w.Rating)],
    }


def _eta2(x, g):
    x, g = np.asarray(x, float), np.asarray(g)
    m = x.mean()
    return sum((g == k).sum() * (x[g == k].mean() - m) ** 2 for k in np.unique(g)) / ((x - m) ** 2).sum()


def variance_decomposition(ds: Dataset) -> dict:
    B = engineer(ds.wide)
    L = B["logpow"]
    Lz = subject_zscore(L, ds.subjects)
    rows = [{"feature": c, "subject": _f(_eta2(L[c], ds.subjects)), "cluster_raw": _f(_eta2(L[c], ds.y)),
             "cluster_subject_z": _f(_eta2(Lz[c], ds.y))} for c in L.columns]
    df = pd.DataFrame(rows)
    return {"features": rows,
            "median": {k: _f(df[k].median()) for k in ["subject", "cluster_raw", "cluster_subject_z"]},
            "noise_level": _f(3 / (len(ds.wide) - 1))}


def friedman(ds: Dataset) -> dict:
    """Per-feature Friedman test on subject x cluster means (within-subject design) with BH-FDR."""
    B = engineer(ds.wide)
    out, pvals = {}, {}
    blocks = {"log_power": B["logpow"],
              "engineered": pd.concat([B[k] for k in ["logpow", "relpow", "ratios", "asym"]], axis=1)}
    for name, X in blocks.items():
        Xz = subject_zscore(X, ds.subjects)
        rows = []
        for c in Xz.columns:
            M = Xz[c].groupby([ds.subjects, ds.y]).mean().unstack()
            chi2, p = stats.friedmanchisquare(*[M[k].values for k in M.columns])
            rows.append({"feature": c, "chi2": _f(chi2), "p": float(p),
                         "kendall_w": _f(chi2 / (M.shape[0] * (M.shape[1] - 1))),
                         "means": [_f(v) for v in M.mean().values]})
        T = pd.DataFrame(rows)
        T["q"] = stats.false_discovery_control(T["p"].values)
        T = T.sort_values("p")
        pvals[name] = dict(zip(T["feature"], T["p"]))
        out[name] = {"n_features": int(len(T)), "n_p05": int((T.p < .05).sum()), "n_q05": int((T.q < .05).sum()),
                     "expected_by_chance": _f(0.05 * len(T), 1),
                     "top": [{**r, "q": float(r["q"])} for r in T.head(15).to_dict("records")]}
    # channel x band maps for log power
    Lz = subject_zscore(B["logpow"], ds.subjects)
    pmap = pvals["log_power"]
    means = Lz.groupby(ds.y).mean()
    out["map"] = {
        "channels": CHANNELS, "bands": BANDS,
        "neglog10_p": [[_f(-np.log10(pmap[f"{ch}_log_{b}"]), 3) for b in BANDS] for ch in CHANNELS],
        "cluster_means": {str(k): [[_f(means.loc[k, f"{ch}_log_{b}"], 3) for b in BANDS] for ch in CHANNELS]
                          for k in CLUSTERS},
    }
    return out


def pca(ds: Dataset) -> dict:
    B = engineer(ds.wide)
    L = B["logpow"]
    Zr_model = PCA(n_components=10, random_state=SEED).fit(StandardScaler().fit_transform(L))
    Zr = Zr_model.transform(StandardScaler().fit_transform(L))
    X = subject_zscore(pd.concat([B[k] for k in ["logpow", "relpow", "ratios", "asym"]], axis=1), ds.subjects)
    Xs = StandardScaler().fit_transform(X)
    pz = PCA(random_state=SEED).fit(Xs)
    Zz = pz.transform(Xs)
    cum = np.cumsum(pz.explained_variance_ratio_)
    loads = pd.DataFrame(pz.components_[:3].T, index=X.columns, columns=["PC1", "PC2", "PC3"])
    w = ds.wide
    return {
        "raw": {"explained": [_f(v) for v in Zr_model.explained_variance_ratio_[:10]],
                "points": [{"x": _f(a, 3), "y": _f(b, 3), "subject": int(s), "cluster": int(c), "trial_id": t}
                           for a, b, s, c, t in zip(Zr[:, 0], Zr[:, 1], w.subject, w.cluster, w.trial_id)],
                "centroids": [{"subject": int(s), "x": _f(Zr[ds.subjects == s, 0].mean(), 3),
                               "y": _f(Zr[ds.subjects == s, 1].mean(), 3)} for s in np.unique(ds.subjects)]},
        "subject_z": {"cumulative": [_f(v) for v in cum],
                      "n_for": {str(t): int(np.searchsorted(cum, t / 100) + 1) for t in (80, 90, 95)},
                      "points": [{"x": _f(a, 3), "y": _f(b, 3), "subject": int(s), "cluster": int(c), "trial_id": t}
                                 for a, b, s, c, t in zip(Zz[:, 0], Zz[:, 1], w.subject, w.cluster, w.trial_id)],
                      "top_loadings": {pc: list(loads[pc].abs().sort_values(ascending=False).index[:6]) for pc in loads}},
        "silhouette": {"raw_by_subject": _f(silhouette_score(Zr[:, :5], ds.subjects)),
                       "raw_by_cluster": _f(silhouette_score(Zr[:, :5], ds.y)),
                       "subject_z_by_cluster": _f(silhouette_score(Zz[:, :5], ds.y))},
    }


def correlation(ds: Dataset) -> dict:
    Lz = subject_zscore(engineer(ds.wide)["logpow"], ds.subjects)
    order = [f"{ch}_log_{b}" for b in BANDS for ch in CHANNELS]
    C = Lz[order].corr().values
    same = np.kron(np.eye(5), np.ones((14, 14))).astype(bool) & ~np.eye(70, dtype=bool)
    off = ~np.eye(70, dtype=bool)
    return {"labels": order, "matrix": [[_f(v, 3) for v in row] for row in C],
            "mean_abs_same_band": _f(np.abs(C[same]).mean(), 3),
            "mean_abs_cross_band": _f(np.abs(C[off & ~same]).mean(), 3),
            "pairs_above_0_8": int((np.abs(C[off]) > .8).sum() // 2)}


def channels(ds: Dataset) -> dict:
    lt = ds.long.assign(logTP=np.log10(ds.long.TotalPower))
    grp = lt.groupby(["subject", "Channel"])["logTP"]
    mad = grp.transform(lambda s: stats.median_abs_deviation(s, scale="normal"))
    lt["rz"] = (lt.logTP - grp.transform("median")) / mad
    flagged = lt.rz.abs() > 3.5
    per_ch = []
    for ch in CHANNELS:
        v = lt.loc[lt.Channel == ch, "logTP"]
        q = v.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        per_ch.append({"channel": ch, "q05": _f(q[0.05], 3), "q25": _f(q[0.25], 3), "median": _f(q[0.5], 3),
                       "q75": _f(q[0.75], 3), "q95": _f(q[0.95], 3),
                       "outlier_pct": _f(flagged[lt.Channel == ch].mean() * 100, 2)})
    rel = ds.long.groupby("Channel")[[f"Rel{CAP[b]}" for b in BANDS]].median().reindex(CHANNELS)
    return {"per_channel": per_ch, "median_relative_power": [[_f(v, 3) for v in row] for row in rel.values],
            "outlier_rows_pct": _f(flagged.mean() * 100, 2),
            "trials_with_outlier_pct": _f(lt.assign(f=flagged).groupby(["subject", "Clip"]).f.any().mean() * 100, 2)}


def distributions(ds: Dataset) -> dict:
    out = {}
    for b in BANDS:
        v = ds.long[b].to_numpy()
        lv = np.log10(v)
        h1, e1 = np.histogram(v, bins=40)
        h2, e2 = np.histogram(lv, bins=40)
        out[b] = {"raw": {"counts": h1.tolist(), "edges": [_f(e, 3) for e in e1], "skew": _f(stats.skew(v), 2)},
                  "log": {"counts": h2.tolist(), "edges": [_f(e, 3) for e in e2], "skew": _f(stats.skew(lv), 2)}}
    return out


def presentation_order(ds: Dataset) -> dict:
    t = ds.long.drop_duplicates(["subject", "Clip"])
    tbl = t.pivot(index="subject", columns="order", values="cluster")
    chi2, p, *_ = stats.chi2_contingency(pd.crosstab(t["cluster"], t["Part"]))
    return {"subjects": [int(s) for s in tbl.index], "matrix": tbl.astype(int).values.tolist(),
            "chi2": _f(chi2, 2), "p": _f(p, 3)}


def trial_profile(ds: Dataset, subject: int, clip: int) -> dict:
    w = ds.wide
    row = w[(w.subject == subject) & (w.Clip == clip)]
    if row.empty:
        raise KeyError(f"No trial for subject {subject}, clip {clip}")
    r = row.iloc[0]
    return {
        "trial_id": r.trial_id, "subject": int(subject), "clip": int(clip), "cluster": int(r.cluster),
        "rating": _f(r.Rating, 2), "order": int(r.order), "channels": CHANNELS, "bands": BANDS,
        "absolute": [[_f(r[f"{ch}_{b}"], 3) for b in BANDS] for ch in CHANNELS],
        "relative": [[_f(r[f"{ch}_Rel{CAP[b]}"], 4) for b in BANDS] for ch in CHANNELS],
        "total": [_f(r[f"{ch}_TotalPower"], 3) for ch in CHANNELS],
    }


def full_eda(ds: Dataset) -> dict:
    return {"overview": overview(ds), "ratings": ratings(ds), "variance": variance_decomposition(ds),
            "friedman": friedman(ds), "pca": pca(ds), "correlation": correlation(ds), "channels": channels(ds),
            "distributions": distributions(ds), "order": presentation_order(ds)}
