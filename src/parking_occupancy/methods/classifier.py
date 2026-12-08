"""Threshold decision rules on the spot features (tuned on validation only)."""

import itertools

import numpy as np

from parking_occupancy.methods.features import FEATURE_NAMES

# Candidate thresholds: the 1st..99th percentiles of each feature.
PERCENTILES = np.arange(1, 100)

# Rule name -> (features used, how they combine). A spot is occupied when
# its features are above their thresholds: all of them ("and") or any ("or").
RULES = {
    "bg_diff": (["bg_diff"], "and"),
    "edges": (["edges"], "and"),
    "bg_and_edges": (["bg_diff", "edges"], "and"),
    "bg_or_edges": (["bg_diff", "edges"], "or"),
    "bg_and_blob": (["bg_diff", "blob"], "and"),
}


def predict(X, rule, thresholds):
    """Occupied (1) / free (0) for every spot.

    Args:
        X: (n, n_features) features, columns FEATURE_NAMES.
        rule: a key of RULES.
        thresholds: {feature name: threshold} for the rule's features.
    """
    features, combine = RULES[rule]
    above = [X[:, FEATURE_NAMES.index(f)] > thresholds[f] for f in features]
    if combine == "and":
        occupied = np.logical_and.reduce(above)
    else:
        occupied = np.logical_or.reduce(above)
    return occupied.astype(int)


def accuracy(y_true, y_pred):
    """Fraction of spots classified correctly."""
    return float((y_true == y_pred).mean())


def tune(X, y, rule):
    """Grid search of the thresholds that maximise accuracy on (X, y).

    Call with VALIDATION data only.

    Returns:
        (thresholds, accuracy) of the best combination.
    """
    features, _ = RULES[rule]
    candidates = [np.percentile(X[:, FEATURE_NAMES.index(f)], PERCENTILES) for f in features]

    best_thresholds, best_acc = None, -1.0
    for values in itertools.product(*candidates):
        thresholds = {f: float(v) for f, v in zip(features, values)}
        acc = accuracy(y, predict(X, rule, thresholds))
        if acc > best_acc:
            best_thresholds, best_acc = thresholds, acc
    return best_thresholds, best_acc
