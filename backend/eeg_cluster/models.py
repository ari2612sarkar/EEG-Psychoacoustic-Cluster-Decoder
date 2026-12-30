"""Model zoo: every family compared in the study, each with a deliberately small hyper-parameter grid
(260 trials cannot support large searches), plus the soft-voting ensemble."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED

_SK_VERSION = tuple(int(p) for p in sklearn.__version__.split(".")[:2])


def _l1_logreg() -> LogisticRegression:
    # scikit-learn >= 1.8 deprecates `penalty`; older versions ignore l1_ratio unless penalty="elasticnet"
    if _SK_VERSION >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="saga", max_iter=5000)
    return LogisticRegression(penalty="l1", solver="saga", max_iter=5000)


class ZeroBased(ClassifierMixin, BaseEstimator):
    """XGBoost needs labels 0..K-1; this maps 1..4 <-> 0..3."""

    def __init__(self, est=None):
        self.est = est

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.est_ = clone(self.est).fit(X, np.searchsorted(self.classes_, y))
        return self

    def predict_proba(self, X):
        return self.est_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def _xgb():
    from xgboost import XGBClassifier
    return ZeroBased(XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, tree_method="hist",
                                   max_bin=32, n_jobs=1, random_state=SEED, verbosity=0))


def _lgbm():
    from lightgbm import LGBMClassifier
    return LGBMClassifier(learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                          min_child_samples=10, n_jobs=1, random_state=SEED, verbose=-1)


def _cat():
    from catboost import CatBoostClassifier
    return CatBoostClassifier(learning_rate=0.05, l2_leaf_reg=5, boosting_type="Plain", border_count=32, rsm=0.3,
                              random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False)


def _sc():
    return ("sc", StandardScaler())


@dataclass
class ModelSpec:
    key: str
    name: str
    family: str
    factory: Callable[[], object]
    grid: dict = field(default_factory=dict)
    description: str = ""
    optional_dependency: str | None = None

    def make(self):
        return self.factory()


MODEL_SPECS: dict[str, ModelSpec] = {s.key: s for s in [
    ModelSpec("logreg_l2", "Logistic Regression (L2)", "linear",
              lambda: Pipeline([_sc(), ("clf", LogisticRegression(max_iter=5000))]), {"clf__C": [1e-3, 1e-2, 1e-1, 1]},
              "Multinomial logistic regression with ridge penalty."),
    ModelSpec("logreg_l1", "Logistic Regression (L1)", "linear",
              lambda: Pipeline([_sc(), ("clf", _l1_logreg())]), {"clf__C": [0.02, 0.05, 0.2]},
              "Sparse logistic regression (lasso penalty, saga solver)."),
    ModelSpec("lda", "Shrinkage LDA", "linear",
              lambda: Pipeline([_sc(), ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))]), {},
              "Linear discriminant analysis with Ledoit-Wolf shrinkage - a classic EEG baseline."),
    ModelSpec("svm_rbf", "SVM (RBF)", "kernel",
              lambda: Pipeline([_sc(), ("clf", SVC(kernel="rbf"))]), {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 1e-3]},
              "Support vector machine with Gaussian kernel. Best single model on relative band power."),
    ModelSpec("svm_linear", "SVM (linear)", "kernel",
              lambda: Pipeline([_sc(), ("clf", SVC(kernel="linear"))]), {"clf__C": [1e-4, 1e-3, 1e-2]},
              "Linear support vector machine."),
    ModelSpec("knn", "k-NN", "instance",
              lambda: Pipeline([_sc(), ("clf", KNeighborsClassifier())]), {"clf__n_neighbors": [5, 15, 31]},
              "k-nearest neighbours on standardised features."),
    ModelSpec("gnb", "Gaussian Naive Bayes", "probabilistic",
              lambda: Pipeline([_sc(), ("clf", GaussianNB())]), {}, "Naive Bayes with Gaussian likelihoods."),
    ModelSpec("pca_lr", "PCA + Logistic Regression", "pca",
              lambda: Pipeline([_sc(), ("pca", PCA(random_state=SEED)), ("clf", LogisticRegression(max_iter=5000))]),
              {"pca__n_components": [5, 10, 20, 40], "clf__C": [0.01, 1]}, "PCA fitted inside each fold, then logistic regression."),
    ModelSpec("pca_svm", "PCA + SVM (RBF)", "pca",
              lambda: Pipeline([_sc(), ("pca", PCA(random_state=SEED)), ("clf", SVC())]),
              {"pca__n_components": [5, 10, 20], "clf__C": [0.1, 1, 10]}, "PCA fitted inside each fold, then RBF-SVM."),
    ModelSpec("anova_lr", "ANOVA top-k + Logistic Regression", "selection",
              lambda: Pipeline([_sc(), ("sel", SelectKBest(f_classif)), ("clf", LogisticRegression(max_iter=5000))]),
              {"sel__k": [5, 10, 25, 50], "clf__C": [0.01, 1]}, "Univariate F-test feature selection inside each fold."),
    ModelSpec("mlp", "Neural network (MLP)", "neural",
              lambda: Pipeline([_sc(), ("clf", MLPClassifier(max_iter=3000, early_stopping=True, validation_fraction=0.15,
                                                             n_iter_no_change=30, random_state=SEED))]),
              {"clf__hidden_layer_sizes": [(32,), (128, 64)], "clf__alpha": [1e-2, 1.0]},
              "Multi-layer perceptron with early stopping and L2 weight decay."),
    ModelSpec("random_forest", "Random Forest", "trees",
              lambda: RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=1),
              {"min_samples_leaf": [1, 5]}, "300 bagged decision trees."),
    ModelSpec("extra_trees", "Extra Trees", "trees",
              lambda: ExtraTreesClassifier(n_estimators=300, max_features="sqrt", random_state=SEED, n_jobs=1),
              {"min_samples_leaf": [1, 5]}, "300 extremely randomised trees."),
    ModelSpec("adaboost", "AdaBoost", "boosting",
              lambda: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), random_state=SEED),
              {"n_estimators": [200], "learning_rate": [0.1, 0.5]}, "Boosted decision stumps."),
    ModelSpec("hist_gb", "Gradient Boosting (HistGB)", "boosting",
              lambda: HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=1.0, random_state=SEED),
              {"max_depth": [2, 3], "max_iter": [150]}, "scikit-learn histogram gradient boosting."),
    ModelSpec("xgboost", "XGBoost", "boosting", _xgb, {"est__max_depth": [2, 4], "est__n_estimators": [200]},
              "Extreme gradient boosting.", "xgboost"),
    ModelSpec("lightgbm", "LightGBM", "boosting", _lgbm, {"num_leaves": [4, 8], "n_estimators": [200]},
              "Leaf-wise gradient boosting.", "lightgbm"),
    ModelSpec("catboost", "CatBoost", "boosting", _cat, {"depth": [4, 6], "iterations": [300]},
              "Gradient boosting with symmetric (oblivious) trees.", "catboost"),
]}

ENSEMBLE_MEMBERS = ["logreg_l2", "svm_rbf", "random_forest", "catboost", "mlp"]


class SoftVoteEnsemble(ClassifierMixin, BaseEstimator):
    """Averages the class probabilities of several models, each tuned on the training data.

    `fit(X, y, meta=..., scheme=...)` tunes every member with the same group-aware inner folds used in the
    study; without `meta` it falls back to stratified 3-fold tuning."""

    accepts_meta = True

    def __init__(self, members=tuple(ENSEMBLE_MEMBERS)):
        self.members = members

    def fit(self, X, y, meta=None, scheme="loso"):
        from .validation import tune  # local import avoids a cycle
        self.classes_ = np.unique(y)
        self.fitted_, self.best_params_ = [], {}
        for key in self.members:
            spec = MODEL_SPECS[key]
            if meta is not None:
                m, best = tune(spec.make(), spec.grid, X, y, meta, scheme)
            elif spec.grid:
                gs = GridSearchCV(spec.make(), spec.grid, cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                  scoring="accuracy").fit(X, y)
                m, best = gs.best_estimator_, gs.best_params_
            else:
                m, best = clone(spec.make()).fit(X, y), {}
            self.fitted_.append(m)
            self.best_params_[key] = best
        return self

    def predict_proba(self, X):
        from .validation import proba
        return np.mean([proba(m, X) for m in self.fitted_], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def is_available(key: str) -> bool:
    """False when an optional boosting library (xgboost / lightgbm / catboost) is not installed."""
    import importlib.util
    keys = ENSEMBLE_MEMBERS if key == "ensemble" else [key]
    return all(MODEL_SPECS[k].optional_dependency is None or
               importlib.util.find_spec(MODEL_SPECS[k].optional_dependency) is not None for k in keys)


def all_model_options() -> list[dict]:
    """Models offered in the app (the 18 single models plus the ensemble)."""
    out = [dict(key="ensemble", name="Soft-voting ensemble (5 models)", family="ensemble",
                description="Average of the probabilities of " + ", ".join(MODEL_SPECS[k].name for k in ENSEMBLE_MEMBERS)
                            + ", each tuned inside the training data.", grid={}, available=is_available("ensemble"))]
    out += [dict(key=s.key, name=s.name, family=s.family, description=s.description,
                 grid={k: [str(v) for v in vals] for k, vals in s.grid.items()}, available=is_available(s.key))
            for s in MODEL_SPECS.values()]
    return out


def make_model(key: str):
    """Returns (estimator, grid) for a model key."""
    if key != "ensemble" and key not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{key}'. Options: {['ensemble', *MODEL_SPECS]}")
    if not is_available(key):
        raise RuntimeError(f"Model '{key}' needs an optional library that is not installed (xgboost / lightgbm / catboost)")
    if key == "ensemble":
        return SoftVoteEnsemble(), None
    spec = MODEL_SPECS[key]
    return spec.make(), (spec.grid or None)
