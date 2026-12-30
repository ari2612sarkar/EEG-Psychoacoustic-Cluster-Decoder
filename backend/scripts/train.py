"""Train + evaluate a model with nested cross-validation and save it as an artifact.

Examples (run from the backend/ folder):
    python -m scripts.train                                   # default: RBF-SVM on relative band power, activated
    python -m scripts.train --model ensemble --activate
    python -m scripts.train --model catboost --features engineered --schemes loso
    python -m scripts.train --list
"""
import argparse
import json
import os
import sys
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eeg_cluster.features import FEATURE_SETS  # noqa: E402
from eeg_cluster.models import all_model_options  # noqa: E402
from eeg_cluster.training import list_models, set_active, train_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="svm_rbf", choices=[o["key"] for o in all_model_options()])
    ap.add_argument("--features", default="relative", choices=[k for k, f in FEATURE_SETS.items() if f.deployable])
    ap.add_argument("--schemes", default="loso,lco", help="comma list of loso, lco, skf")
    ap.add_argument("--activate", action="store_true", help="make this the model used by the prediction API")
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores)")
    ap.add_argument("--list", action="store_true", help="list trained models and exit")
    a = ap.parse_args()
    if a.list:
        for c in list_models():
            ev = c["evaluation"].get("loso", {})
            print(f"{'*' if c['active'] else ' '} {c['model_id']:55s} LOSO {ev.get('accuracy', float('nan')) * 100:5.1f}%")
        return

    def progress(frac, msg):
        print(f"[{frac * 100:5.1f}%] {msg}", flush=True)

    card = train_model(a.model, a.features, tuple(s.strip() for s in a.schemes.split(",") if s.strip()),
                       progress=progress, n_jobs=a.jobs, save=True, activate=a.activate)
    print(json.dumps({"model_id": card["model_id"],
                      **{s: {k: round(v, 4) for k, v in m.items() if k in ("accuracy", "macro_f1", "balanced_assignment_accuracy")}
                         for s, m in card["evaluation"].items()},
                      "final_params": card["final_params"]}, indent=1))
    if a.activate:
        set_active(card["model_id"])
        print("activated", card["model_id"])


if __name__ == "__main__":
    main()
