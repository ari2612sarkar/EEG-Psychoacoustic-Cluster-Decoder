"""EEG-based prediction of psychoacoustic audio clusters (B.Tech project).

Core package used by the API, the command-line scripts and the tests:

* ``data``        - load the Excel workbook, build the trial table, audit data quality
* ``features``    - band-power feature engineering and the deployable feature sets
* ``validation``  - leak-free cross-validation (LOSO, leave-clips-out, stratified), nested tuning, permutation tests
* ``models``      - the model zoo (18 families + soft-voting ensemble)
* ``analysis``    - EDA / feature statistics / PCA as JSON-friendly dicts
* ``training``    - train, evaluate, save, load and activate models
* ``inference``   - parse uploaded CSV/XLSX files for prediction
* ``benchmark``   - the full research benchmark (same protocol as the notebook)

Importing this package also caps the BLAS thread pools (see ``_cap_blas_threads``). Every entry
point - the API, the command-line scripts and the tests - imports ``eeg_cluster`` before NumPy is
first loaded, which is the only moment at which those limits can still be applied.
"""
import os as _os

__version__ = "1.0.0"


def _cap_blas_threads(default: str = "2") -> None:
    """Limit the BLAS thread pools before NumPy is imported.

    OpenBLAS allocates a private buffer per thread, sized for the machine's core count, as soon as
    NumPy loads. On a many-core machine with little free RAM that allocation fails outright:

        OpenBLAS error: Memory allocation still failed after 10 retries, giving up.

    scikit-learn parallelises across *processes* (``EEG_N_JOBS``), so each worker only needs a
    small thread pool anyway; capping it costs almost no speed and avoids the crash. Values
    already set in the environment are left untouched, so ``OMP_NUM_THREADS=8 uvicorn ...`` still
    wins.
    """
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        _os.environ.setdefault(var, default)


_cap_blas_threads()
