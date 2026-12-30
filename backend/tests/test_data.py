import numpy as np

from eeg_cluster.config import CHANNELS
from eeg_cluster.data import audit


def test_shapes(ds):
    assert ds.long.shape[0] == 13 * 20 * 14
    assert ds.wide.shape[0] == 260
    assert ds.wide.subject.nunique() == 13
    assert set(ds.wide.Clip // 10) == {1, 2, 3, 4}


def test_balanced_labels(ds):
    counts = np.bincount(ds.y)[1:]
    assert (counts == 65).all()
    # every subject heard exactly 5 clips of each cluster
    assert (ds.wide.groupby(["subject", "cluster"]).size() == 5).all()


def test_ratings_merged(ds):
    assert ds.wide.Rating.notna().all()
    assert ds.wide.Rating.between(0, 10).all()


def test_wide_has_all_channels(ds):
    for ch in CHANNELS:
        assert f"{ch}_alpha" in ds.wide.columns and f"{ch}_RelAlpha" in ds.wide.columns


def test_audit_flags_known_issues(ds):
    checks = {c["id"]: c for c in audit(ds)}
    assert checks["postec_constant"]["ok"] is False      # the preprocessing bug is detected
    assert checks["structure"]["ok"] and checks["balance"]["ok"]
    assert checks["order"]["ok"]                          # randomised presentation order
