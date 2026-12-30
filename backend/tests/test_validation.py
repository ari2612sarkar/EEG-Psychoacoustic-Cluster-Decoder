import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eeg_cluster.features import build_features
from eeg_cluster.validation import balanced_assign, chance_threshold, evaluate, make_splits


@pytest.mark.parametrize("scheme", ["loso", "lco", "skf"])
def test_every_trial_tested_once(meta, scheme):
    folds = make_splits(meta, scheme)[0]
    tested = np.concatenate([te for _, te in folds])
    assert sorted(tested) == list(range(len(meta)))
    for tr, te in folds:
        assert not set(tr) & set(te)


def test_loso_never_shares_subjects(meta):
    for tr, te in make_splits(meta, "loso")[0]:
        assert not set(meta.subject.iloc[tr]) & set(meta.subject.iloc[te])


def test_lco_never_shares_clips(ds, meta):
    clips = ds.wide.Clip.to_numpy()
    for tr, te in make_splits(meta, "lco")[0]:
        assert not set(clips[tr]) & set(clips[te])
        assert sorted(meta.cluster.iloc[te].unique()) == [1, 2, 3, 4]


def test_chance_threshold():
    assert chance_threshold(260) == pytest.approx(0.30, abs=1e-9)
    assert chance_threshold(20) == pytest.approx(0.45, abs=1e-9)


def test_balanced_assign_respects_design(ds):
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(4), size=len(ds.y))
    pred = balanced_assign(P, ds.subjects)
    for s in np.unique(ds.subjects):
        assert (np.bincount(pred[ds.subjects == s], minlength=5)[1:] == 5).all()


def test_reference_result_reproduces(ds, meta):
    """RBF-SVM (C=1) on relative band power: 35.8 % leave-one-subject-out in the study."""
    X = build_features(ds.wide, "relative").values
    r = evaluate(Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1))]), X, ds.y, meta, "loso")
    assert r["acc"] == pytest.approx(93 / 260, abs=1 / 260)


def test_shuffled_labels_are_at_chance(ds, meta):
    X = build_features(ds.wide, "relative").values
    rng = np.random.default_rng(3)
    accs = [evaluate(Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1))]), X, rng.permutation(ds.y), meta, "loso")["acc"]
            for _ in range(5)]
    assert np.mean(accs) < 0.31


def test_two_cluster_problem_works(ds, meta):
    """Pairwise tasks (e.g. cluster 2 vs 3) must work: binary SVMs return 1-D decision scores."""
    m = np.isin(ds.y, [2, 3])
    X = build_features(ds.wide, "relative").values[m]
    r = evaluate(Pipeline([("sc", StandardScaler()), ("clf", SVC(C=1))]), X, ds.y[m], meta[m].reset_index(drop=True), "loso")
    assert r["P"].shape == (m.sum(), 2) and 0 <= r["acc"] <= 1
