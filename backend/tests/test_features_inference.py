from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eeg_cluster.config import BANDS, CHANNELS, PROJECT_ROOT
from eeg_cluster.features import FEATURE_SETS, build_features, ensure_relative
from eeg_cluster.inference import UploadError, parse_upload

SAMPLES = PROJECT_ROOT / "samples"


@pytest.mark.parametrize("key,n", [("relative", 70), ("log_relative", 70), ("log_power", 70), ("engineered", 245)])
def test_feature_shapes(ds, key, n):
    X = build_features(ds.wide, key)
    assert X.shape == (260, n)
    assert np.isfinite(X.values).all()


def test_relative_from_band_sum():
    row = {f"{ch}_{b}": 1.0 for ch in CHANNELS for b in BANDS}
    w, how = ensure_relative(pd.DataFrame([row]))
    assert "sum" in how
    assert w[f"AF3_RelAlpha"].iloc[0] == pytest.approx(0.2)


def test_parse_long_sample():
    content = (SAMPLES / "example_long_format.csv").read_bytes()
    w, info, warnings = parse_upload(content, "example_long_format.csv")
    assert len(w) == 20 and w.attrs["layout"] == "long"
    assert all(i["true"] in (1, 2, 3, 4) for i in info)


def test_parse_wide_sample_matches_long(ds):
    wl, il, _ = parse_upload((SAMPLES / "example_long_format.csv").read_bytes(), "a.csv")
    ww, iw, _ = parse_upload((SAMPLES / "example_wide_format.csv").read_bytes(), "b.csv")
    a = build_features(wl, "relative").sort_index(axis=1).values
    order = [i["true"] for i in il]
    assert sorted(order) == sorted(i["true"] for i in iw)
    assert a.shape == build_features(ww, "relative").shape


def test_missing_channel_is_rejected():
    df = pd.read_csv(SAMPLES / "example_wide_format.csv").drop(columns=["AF3_alpha"])
    with pytest.raises(UploadError, match="missing"):
        parse_upload(df.to_csv(index=False).encode(), "x.csv")


def test_non_positive_power_is_rejected():
    df = pd.read_csv(SAMPLES / "example_wide_format.csv")
    df.loc[0, "O1_beta"] = -3
    with pytest.raises(UploadError, match="positive"):
        parse_upload(df.to_csv(index=False).encode(), "x.csv")


def test_deployable_sets_exclude_subject_normalisation():
    assert all(f.deployable for f in FEATURE_SETS.values())
