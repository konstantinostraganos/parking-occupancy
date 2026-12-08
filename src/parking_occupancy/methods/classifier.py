"""Threshold decision rules on the spot features (tuned on validation only)."""

import numpy as np

from parking_occupancy.methods.features import FEATURE_NAMES

# Candidate thresholds: the 1st..99th percentiles of each feature.
PERCENTILES = np.arange(1, 100)

RULES = ["bg_diff", "edges", "and", "or"]


def predict(X, rule, thresholds):
    """Occupied (1) / free (0) for every spot.

    Args:
        X: (n, 2) features, columns FEATURE_NAMES.
        rule: "bg_diff" or "edges" (one feature), "and" (both above their
            threshold) or "or" (at least one above).
        thresholds: {"bg_diff": t1, "edges": t2}.
    """
    bg_high = X[:, FEATURE_NAMES.index("bg_diff")] > thresholds["bg_diff"]
    edges_high = X[:, FEATURE_NAMES.index("edges")] > thresholds["edges"]
    if rule == "bg_diff":
        occupied = bg_high
    elif rule == "edges":
        occupied = edges_high
    elif rule == "and":
        occupied = bg_high & edges_high
    else:
        occupied = bg_high | edges_high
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
    bg_candidates = np.percentile(X[:, 0], PERCENTILES)
    edge_candidates = np.percentile(X[:, 1], PERCENTILES)
    # A one-feature rule ignores the other threshold: no need to search it.
    if rule == "bg_diff":
        edge_candidates = [0.0]
    if rule == "edges":
        bg_candidates = [0.0]

    best_thresholds, best_acc = None, -1.0
    for t1 in bg_candidates:
        for t2 in edge_candidates:
            thresholds = {"bg_diff": float(t1), "edges": float(t2)}
            acc = accuracy(y, predict(X, rule, thresholds))
            if acc > best_acc:
                best_thresholds, best_acc = thresholds, acc
    return best_thresholds, best_acc
