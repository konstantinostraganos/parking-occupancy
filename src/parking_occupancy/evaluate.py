"""Evaluation metrics, overall and per group (weather, camera)."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


def metrics(y_true, y_pred):
    """Accuracy, precision, recall, F1 (occupied = positive) and confusion matrix.

    Returns:
        dict; "confusion" is [[TN, FP], [FN, TP]]
        (rows = true free/occupied, columns = predicted free/occupied).
    """
    return {
        "n_spots": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def metrics_by_group(y_true, y_pred, info, key):
    """metrics() separately for each value of info[key] (e.g. key="weather")."""
    groups = sorted({d[key] for d in info})
    result = {}
    for group in groups:
        idx = [i for i, d in enumerate(info) if d[key] == group]
        result[group] = metrics(y_true[idx], y_pred[idx])
    return result


def print_metrics(title, m):
    """One line per metrics dict."""
    (tn, fp), (fn, tp) = m["confusion"]
    print(f"{title:14s} n={m['n_spots']:5d}  acc {m['accuracy']:.3f}  prec {m['precision']:.3f}  "
          f"rec {m['recall']:.3f}  f1 {m['f1']:.3f}  | TN {tn} FP {fp} FN {fn} TP {tp}")
