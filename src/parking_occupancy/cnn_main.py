"""Frozen ResNet18 + logistic regression on the same subset, split and spots as main.py.

    python -m parking_occupancy.cnn_main          # features + tuning on validation
    python -m parking_occupancy.cnn_main --test   # then evaluate once on test

CNN features are cached in data/ so they are computed only once.
"""

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from parking_occupancy.data import load_pklot_subset, make_split
from parking_occupancy.evaluate import metrics, metrics_by_group, print_metrics
from parking_occupancy.main import save_json
from parking_occupancy.methods.cnn import extract_cnn_features, load_backbone

SEED = 42
CACHE_DIR = "data"
# Inverse regularisation strengths tried on validation (smaller = simpler model).
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]


def cached_features(part, view, model):
    """Load one split's CNN features from data/, or compute and save them."""
    path = os.path.join(CACHE_DIR, f"cnn_features_{part}.npz")
    info_path = os.path.join(CACHE_DIR, f"cnn_info_{part}.json")
    if os.path.exists(path) and os.path.exists(info_path):
        arrays = np.load(path)
        with open(info_path) as f:
            return arrays["X"], arrays["y"], json.load(f)
    X, y, info = extract_cnn_features(view, model)
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(path, X=X, y=y)
    with open(info_path, "w") as f:
        json.dump(info, f)
    return X, y, info


def report(title, y, pred, info):
    """Metrics overall, by weather and by camera, printed like main.py."""
    result = {
        "metrics": metrics(y, pred),
        "by_weather": metrics_by_group(y, pred, info, "weather"),
        "by_camera": metrics_by_group(y, pred, info, "camera"),
    }
    print_metrics(title, result["metrics"])
    for key in ("by_weather", "by_camera"):
        for group, m in result[key].items():
            print_metrics(f"  {group}", m)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also evaluate on the test set")
    args = parser.parse_args()

    ds = load_pklot_subset(seed=SEED)
    split = make_split(ds, seed=SEED)
    model = load_backbone()

    X_train, y_train, _ = cached_features("train", ds.select(split["train"]), model)
    X_val, y_val, info_val = cached_features("val", ds.select(split["val"]), model)
    # Should match the classical pipeline (3,333 validation spots) for a fair comparison.
    print(f"spots: train {len(y_train)}, val {len(y_val)}")

    tuning, best = {}, None
    for C in C_VALUES:
        # Standardising puts all 512 features on one scale, so C acts on them equally.
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(X_train, y_train)
        acc = float((clf.predict(X_val) == y_val).mean())
        tuning[str(C)] = acc
        print(f"validation C={C:<6} acc {acc:.3f}")
        if best is None or acc > best[1]:
            best = (C, acc, clf)
    C, _, clf = best
    print("chosen C:", C)

    validation = report("val overall", y_val, clf.predict(X_val), info_val)
    save_json({"tuning": tuning, "chosen_C": C, **validation}, "cnn_validation.json")

    if not args.test:
        print("Test set not used (run with --test for the final evaluation).")
        return

    # Final evaluation: same C and classifier, nothing re-tuned.
    X_test, y_test, info_test = cached_features("test", ds.select(split["test"]), model)
    test = report("TEST overall", y_test, clf.predict(X_test), info_test)
    save_json({"chosen_C": C, **test}, "cnn_test.json")


if __name__ == "__main__":
    main()
