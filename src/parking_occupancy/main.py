"""Run the classical pipeline end to end.

    python -m parking_occupancy.main          # tune on validation only
    python -m parking_occupancy.main --test   # then evaluate once on test

Results are saved as JSON in results/.
"""

import argparse
import json
import os

from parking_occupancy.data import load_pklot_subset, make_split
from parking_occupancy.evaluate import metrics, metrics_by_group, print_metrics
from parking_occupancy.methods.classifier import RULES, predict, tune
from parking_occupancy.methods.features import extract_features
from parking_occupancy.reference import build_references

SEED = 42
RESULTS_DIR = "results"


def save_json(data, name):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, name), "w") as f:
        json.dump(data, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="also evaluate on the test set")
    args = parser.parse_args()

    ds = load_pklot_subset(seed=SEED)
    split = make_split(ds, seed=SEED)
    print({part: len(ids) for part, ids in split.items()}, "images (train/val/test)")

    # Empty-lot references from training images only.
    references, counts = build_references(ds.select(split["train"]))
    print("references built from empty train images:", counts)

    # Tune every rule on validation; keep the best one.
    X_val, y_val, info_val = extract_features(ds.select(split["val"]), references)
    validation = {}
    for rule in RULES:
        thresholds, acc = tune(X_val, y_val, rule)
        validation[rule] = {"thresholds": thresholds, "accuracy": acc}
        print(f"validation {rule:13s} acc {acc:.3f}  thresholds {thresholds}")
    best_rule = max(validation, key=lambda r: validation[r]["accuracy"])
    best_thresholds = validation[best_rule]["thresholds"]
    print("chosen rule:", best_rule, best_thresholds)

    pred_val = predict(X_val, best_rule, best_thresholds)
    print_metrics("val overall", metrics(y_val, pred_val))
    save_json({"rules": validation, "chosen_rule": best_rule,
               "metrics": metrics(y_val, pred_val),
               "by_weather": metrics_by_group(y_val, pred_val, info_val, "weather"),
               "by_camera": metrics_by_group(y_val, pred_val, info_val, "camera")},
              "validation.json")

    if not args.test:
        print("Test set not used (run with --test for the final evaluation).")
        return

    # Final evaluation: same rule and thresholds, nothing re-tuned.
    X_test, y_test, info_test = extract_features(ds.select(split["test"]), references)
    pred_test = predict(X_test, best_rule, best_thresholds)
    test = {"rule": best_rule, "thresholds": best_thresholds,
            "metrics": metrics(y_test, pred_test),
            "by_weather": metrics_by_group(y_test, pred_test, info_test, "weather"),
            "by_camera": metrics_by_group(y_test, pred_test, info_test, "camera")}
    print_metrics("TEST overall", test["metrics"])
    for key in ["by_weather", "by_camera"]:
        for group, m in test[key].items():
            print_metrics(f"  {group}", m)
    save_json(test, "test.json")


if __name__ == "__main__":
    main()
