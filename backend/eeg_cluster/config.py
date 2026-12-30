"""Project-wide constants and paths.

Every path can be overridden with an environment variable, so the package also works when the
data or the artifacts live somewhere else (e.g. inside a Docker volume).
"""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent

DATA_PATH = Path(os.environ.get(
    "EEG_DATA_PATH", PROJECT_ROOT / "data" / "Result05_BandPower_Final_Results_with_Rating.xlsx"))
ARTIFACTS_DIR = Path(os.environ.get("EEG_ARTIFACTS_DIR", BACKEND_DIR / "artifacts"))
MODELS_DIR = ARTIFACTS_DIR / "models"
BENCHMARK_PATH = ARTIFACTS_DIR / "benchmark.json"
ACTIVE_MODEL_PATH = ARTIFACTS_DIR / "active_model.json"
FRONTEND_DIST = Path(os.environ.get("EEG_FRONTEND_DIST", PROJECT_ROOT / "frontend" / "dist"))
REPORT_PATH = PROJECT_ROOT / "docs" / "analysis_report.html"

SEED = 0

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
# Emotiv EPOC X montage: left hemisphere front-to-back, then right hemisphere back-to-front
CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
PAIRS = [("AF3", "AF4"), ("F7", "F8"), ("F3", "F4"), ("FC5", "FC6"), ("T7", "T8"), ("P7", "P8"), ("O1", "O2")]
REGIONS = {
    "frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8", "FC5", "FC6"],
    "temporal": ["T7", "T8"],
    "parietal": ["P7", "P8"],
    "occipital": ["O1", "O2"],
}
CLUSTERS = [1, 2, 3, 4]
CHANCE = 1.0 / len(CLUSTERS)


#: Default ceiling on cross-validation worker processes when EEG_N_JOBS is not set.
#: Each joblib worker is a fresh interpreter that re-imports NumPy, SciPy and scikit-learn
#: (roughly 150-250 MB apiece), so "one worker per core" exhausts the RAM of an ordinary laptop
#: long before it runs out of cores. The folds here are small and few (13 for LOSO), so going
#: wider than this buys very little anyway. Set EEG_N_JOBS=-1 to use every core regardless.
DEFAULT_MAX_JOBS = 4


def n_jobs() -> int:
    """Worker processes for cross-validation.

    ``EEG_N_JOBS`` wins when set (``-1`` means every core). Otherwise this returns the number of
    cores capped at :data:`DEFAULT_MAX_JOBS`, which keeps training inside the memory budget of a
    typical machine; an uncapped default is what makes cross-validation die with ``MemoryError``
    on a many-core laptop with little free RAM.
    """
    env = os.environ.get("EEG_N_JOBS")
    if env:
        return int(env)
    return max(1, min(os.cpu_count() or 1, DEFAULT_MAX_JOBS))
