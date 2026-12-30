"""Test configuration: artifacts go to a temporary folder so the real models are never touched."""
import os
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ["EEG_ARTIFACTS_DIR"] = tempfile.mkdtemp(prefix="eeg_test_artifacts_")
os.environ.setdefault("EEG_N_JOBS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from eeg_cluster.data import load_dataset  # noqa: E402


@pytest.fixture(scope="session")
def ds():
    return load_dataset()


@pytest.fixture(scope="session")
def meta(ds):
    return ds.wide[["subject", "clip_idx", "cluster"]].reset_index(drop=True)
