"""Shared, lazily computed application state (dataset, EDA results, training-set fingerprints)."""
from __future__ import annotations

import hashlib
import threading
from functools import lru_cache

import numpy as np

from eeg_cluster.analysis import full_eda
from eeg_cluster.config import BANDS, CHANNELS
from eeg_cluster.data import Dataset, audit, load_dataset

_lock = threading.Lock()


def dataset() -> Dataset:
    with _lock:
        return load_dataset()


@lru_cache(maxsize=1)
def eda() -> dict:
    return full_eda(dataset())


@lru_cache(maxsize=1)
def audit_checks() -> list[dict]:
    return audit(dataset())


def _fingerprint(values: np.ndarray) -> str:
    return hashlib.sha1(np.round(np.asarray(values, float), 3).tobytes()).hexdigest()


@lru_cache(maxsize=1)
def training_fingerprints() -> dict[str, str]:
    """Hash of every training trial's 70 band powers -> trial_id (to flag in-sample uploads)."""
    w = dataset().wide
    cols = [f"{ch}_{b}" for ch in CHANNELS for b in BANDS]
    return {_fingerprint(r): t for r, t in zip(w[cols].to_numpy(), w["trial_id"])}


def match_training_trial(values: np.ndarray) -> str | None:
    return training_fingerprints().get(_fingerprint(values))
