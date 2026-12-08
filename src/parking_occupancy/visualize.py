"""Draw the decision on the full image: coloured spots and a free-spot counter.

    python -m parking_occupancy.visualize   # one test image per camera x weather

Uses the rule and thresholds saved by main.py in results/validation.json.
Images are saved in results/visualizations/.
"""

import json
import os

import cv2
import numpy as np

from parking_occupancy.data import get_spots, load_pklot_subset, make_split
from parking_occupancy.methods.classifier import predict
from parking_occupancy.methods.features import spot_features
from parking_occupancy.methods.preprocess import to_gray
from parking_occupancy.reference import build_references, layout_key

GREEN = (0, 200, 0)  # BGR
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
OUT_DIR = os.path.join("results", "visualizations")


def classify_image(img, sample, reference, rule, thresholds):
    """Predict every labelled spot of one image.

    Returns:
        List of (polygon, predicted label, true label).
    """
    gray = to_gray(img)
    spots = get_spots(sample, gray.shape)
    X = np.array([spot_features(gray, reference, polygon) for _, polygon, _ in spots])
    predictions = predict(X, rule, thresholds)
    return [(polygon, pred, label) for (_, polygon, label), pred in zip(spots, predictions)]


def draw_result(img, results, show_errors=True):
    """Green = predicted free, red = predicted occupied, plus a free-spot counter.

    With show_errors, wrong predictions get an extra yellow outline.
    """
    out = img.copy()
    for polygon, pred, label in results:
        cv2.polylines(out, [polygon], True, RED if pred else GREEN, 2)
        if show_errors and pred != label:
            cv2.polylines(out, [polygon], True, YELLOW, 1)

    n_free = sum(1 for _, pred, _ in results if pred == 0)
    text = f"Free: {n_free} / {len(results)}"
    # Black box behind the text so it is readable on any background.
    cv2.rectangle(out, (10, 10), (330, 60), (0, 0, 0), -1)
    cv2.putText(out, text, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return out


def main():
    with open(os.path.join("results", "validation.json")) as f:
        saved = json.load(f)
    rule = saved["chosen_rule"]
    thresholds = saved["rules"][rule]["thresholds"]

    ds = load_pklot_subset()
    split = make_split(ds)
    references, _ = build_references(ds.select(split["train"]))
    os.makedirs(OUT_DIR, exist_ok=True)

    # First test image of each camera x weather combination.
    done = set()
    for sample in ds.select(split["test"]):
        group = (sample.source, sample.weather.label)
        key = layout_key(sample)
        if group in done or key not in references:
            continue
        done.add(group)

        img = cv2.imread(sample.filepath)
        results = classify_image(img, sample, references[key], rule, thresholds)
        n_errors = sum(1 for _, pred, label in results if pred != label)
        name = f"{sample.source}_{sample.weather.label}_{os.path.basename(sample.filepath)}"
        cv2.imwrite(os.path.join(OUT_DIR, name), draw_result(img, results))
        print(f"{name}: {len(results)} spots, {n_errors} wrong")


if __name__ == "__main__":
    main()
