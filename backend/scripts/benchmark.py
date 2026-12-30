"""Run the full research benchmark and write artifacts/benchmark.json (used by the dashboard).

    python -m scripts.benchmark            # full protocol (~30 min on 2 cores, faster with more)
    python -m scripts.benchmark --quick    # reduced smoke-test version (~3 min)
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eeg_cluster.benchmark import run_benchmark, save_benchmark  # noqa: E402
from eeg_cluster.config import BENCHMARK_PATH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--out", default=str(BENCHMARK_PATH))
    a = ap.parse_args()
    from pathlib import Path
    res = run_benchmark(quick=a.quick, n_jobs=a.jobs, log=lambda m: print(m, flush=True))
    save_benchmark(res, Path(a.out))
    print(f"saved {a.out} ({res['runtime_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
