"""Figures for the report, saved in reports/figures/.

    python -m parking_occupancy.figures

Run main.py --test first: thresholds and test results are read from results/.
"""

import json
import os

import cv2
import fiftyone as fo
import numpy as np
from matplotlib import pyplot as plt

from parking_occupancy.data import FREE, OCCUPIED, crop_spot, get_spots, load_pklot_subset, make_split
from parking_occupancy.methods.classifier import predict
from parking_occupancy.methods.features import FEATURE_NAMES, extract_features
from parking_occupancy.methods.preprocess import equalise, histogram, to_gray
from parking_occupancy.reference import build_references, layout_key
from parking_occupancy.visualize import classify_image, draw_result

OUT_DIR = os.path.join("reports", "figures")
BLUE, ORANGE = "#257de0", "#f47230"  # free, occupied
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    plt.close()
    print("saved", name)


def style(ax, title, xlabel="", ylabel=""):
    """Recessive axes: no top/right spines, light horizontal grid."""
    ax.set_title(title, fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def no_ticks(ax, title):
    ax.set_title(title, fontsize=9, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_spot(sample, space_id, shape):
    """Polygon and label of one spot of a sample."""
    for sid, polygon, label in get_spots(sample, shape):
        if sid == space_id:
            return polygon, label
    return None, None


def fig_dataset_example(ds):
    """One image per camera with the ground-truth spot polygons."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.4))
    for ax, camera in zip(axes, ["pucpr", "ufpr04", "ufpr05"]):
        sample = ds.match((fo.ViewField("source") == camera) & (fo.ViewField("weather.label") == "sunny")).first()
        img = cv2.imread(sample.filepath)
        for _, polygon, label in get_spots(sample, img.shape):
            cv2.polylines(img, [polygon], True, (0, 0, 255) if label == OCCUPIED else (0, 200, 0), 2)
        ax.imshow(rgb(img))
        no_ticks(ax, f"{camera} (green = free, red = occupied, ground truth)")
    save("dataset_example.png")


def fig_crops_and_masks(ds):
    """Spot crop, its polygon mask, and the masked crop."""
    sample = ds.match(fo.ViewField("source") == "pucpr").first()
    img = cv2.imread(sample.filepath)
    spots = get_spots(sample, img.shape)
    chosen = [s for s in spots if s[2] == FREE][:2] + [s for s in spots if s[2] == OCCUPIED][:2]
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for col, (sid, polygon, label) in enumerate(chosen):
        crop, mask = crop_spot(img, polygon)
        masked = crop.copy()
        masked[mask == 0] = 0
        name = "free" if label == FREE else "occupied"
        for row, (im, what) in enumerate([(rgb(crop), "crop"), (mask, "mask"), (rgb(masked), "masked crop")]):
            axes[row, col].imshow(im, "gray")
            no_ticks(axes[row, col], f"spot {sid} ({name}): {what}")
    save("crops_and_masks.png")


def fig_references(references, counts):
    keys = sorted(references)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, key in zip(axes.flat, keys):
        ax.imshow(references[key], "gray")
        no_ticks(ax, f"{key.split('@')[0]} (layout {key.split('@')[1]}): median of {counts[key]} empty train images")
    save("references.png")


def fig_lighting_equalisation(train):
    """The same spot in sun, cloud and rain: raw vs equalised, with histograms."""
    camera, space_id = "ufpr04", 10
    fig, axes = plt.subplots(3, 3, figsize=(10, 8))
    for row, weather in enumerate(["sunny", "cloudy", "rainy"]):
        view = train.match((fo.ViewField("source") == camera) & (fo.ViewField("weather.label") == weather))
        for sample in view:
            gray = to_gray(cv2.imread(sample.filepath))
            polygon, label = find_spot(sample, space_id, gray.shape)
            if polygon is not None and label == FREE:
                break
        spot, mask = crop_spot(gray, polygon)
        spot_eq = equalise(spot, mask)
        axes[row, 0].imshow(spot, "gray", vmin=0, vmax=255)
        no_ticks(axes[row, 0], f"{weather}: raw")
        axes[row, 1].imshow(spot_eq, "gray", vmin=0, vmax=255)
        no_ticks(axes[row, 1], f"{weather}: equalised (mask)")
        ax = axes[row, 2]
        ax.plot(histogram(spot, mask), color=MUTED, linewidth=1.5, label="raw")
        ax.plot(histogram(spot_eq, mask), color=BLUE, linewidth=1.5, label="equalised")
        style(ax, f"{weather}: grey-level histogram", "grey level", "pixels")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Free spot {space_id} of {camera} under three weather conditions", fontsize=11)
    save("lighting_equalisation.png")


def fig_feature_distributions(X, y, rule, thresholds):
    """Validation distributions of the three features, with chosen thresholds."""
    labels = {"bg_diff": "mean |spot - reference| (equalised)",
              "edges": "fraction of Canny edge pixels (raw)",
              "blob": "largest change region / spot area"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, name in zip(axes, FEATURE_NAMES):
        values = X[:, FEATURE_NAMES.index(name)]
        bins = np.linspace(0, np.percentile(values, 99.5), 50)
        ax.hist(values[y == FREE], bins, histtype="step", linewidth=2, color=BLUE, label=f"free (n={(y == FREE).sum()})")
        ax.hist(values[y == OCCUPIED], bins, histtype="step", linewidth=2, color=ORANGE, label=f"occupied (n={(y == OCCUPIED).sum()})")
        if name in thresholds:
            ax.axvline(thresholds[name], color=TEXT, linestyle="--", linewidth=1, label=f"threshold {thresholds[name]:.3g}")
        style(ax, f"{name} (validation)", labels[name], "spots")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Chosen rule: {rule}", fontsize=11)
    save("feature_distributions.png")


def fig_blob_steps(val, references):
    """The blob feature step by step, for one occupied and one free spot."""
    sample = next(s for s in val if s.source == "pucpr")
    gray = to_gray(cv2.imread(sample.filepath))
    ref = references[layout_key(sample)]
    spots = get_spots(sample, gray.shape)
    chosen = [next(s for s in spots if s[2] == OCCUPIED), next(s for s in spots if s[2] == FREE)]
    kernel = np.ones((5, 5), np.uint8)
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
    for row, (sid, polygon, label) in enumerate(chosen):
        spot, mask = crop_spot(gray, polygon)
        ref_spot, _ = crop_spot(ref, polygon)
        spot_eq, ref_eq = equalise(spot, mask), equalise(ref_spot, mask)
        diff = cv2.absdiff(spot_eq, ref_eq)
        changed = ((diff > 50) & (mask > 0)).astype(np.uint8) * 255
        opened = cv2.dilate(cv2.erode(changed, kernel), kernel)
        n, labels_img, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        largest = np.zeros_like(opened)
        if n > 1:
            largest[labels_img == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])] = 255
        name = "occupied" if label == OCCUPIED else "free"
        steps = [(spot_eq, "spot (equalised)"), (ref_eq, "reference (equalised)"), (diff, "absolute difference"),
                 (changed, "diff > 50"), (opened, "erode + dilate 5x5"),
                 (largest, f"largest region: {(largest > 0).sum() / (mask > 0).sum():.2f}")]
        for col, (im, title) in enumerate(steps):
            axes[row, col].imshow(im, "gray")
            no_ticks(axes[row, col], f"{name}: {title}" if col == 0 else title)
    save("blob_steps.png")


def fig_error_examples(X, y, info, rule, thresholds, ds):
    """Validation errors: false alarms (top) and missed cars (bottom)."""
    pred = predict(X, rule, thresholds)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
    for row, (wrong, title) in enumerate([((pred == 1) & (y == 0), "free, predicted occupied"),
                                          ((pred == 0) & (y == 1), "occupied, predicted free")]):
        idx = rng.choice(np.flatnonzero(wrong), 6, replace=False)
        for col, i in enumerate(idx):
            d = info[i]
            img = cv2.imread(d["filepath"])
            sample = ds.match(fo.ViewField("filepath") == d["filepath"]).first()
            polygon, _ = find_spot(sample, d["space_id"], img.shape)
            crop, _ = crop_spot(img, polygon)
            axes[row, col].imshow(rgb(crop))
            no_ticks(axes[row, col], f"{d['camera']} {d['weather']}")
        axes[row, 0].set_ylabel(title, fontsize=9)
    save("error_examples.png")


def fig_ufpr05_failure(ds, test, references, rule, thresholds):
    """Camera shift on ufpr05: reference vs test image, difference, and result."""
    sample = test.match(fo.ViewField("filepath").ends_with("2013-04-13_06_45_01.jpg")).first()
    img = cv2.imread(sample.filepath)
    gray = to_gray(img)
    ref = references[layout_key(sample)]
    results = classify_image(img, sample, ref, rule, thresholds)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    panels = [(ref, "reference (median of empty train images)", "gray"),
              (gray, "test image 2013-04-13 06:45, rainy, empty lot", "gray"),
              (cv2.absdiff(gray, ref), "absolute difference: outlines of all lines = camera shift", "gray"),
              (rgb(draw_result(img, results)), "result: polygons no longer on the painted spots", None)]
    for ax, (im, title, cmap) in zip(axes.flat, panels):
        ax.imshow(im, cmap)
        no_ticks(ax, title)
    save("ufpr05_failure.png")


def fig_results():
    """Test confusion matrix and accuracy by weather / camera (validation vs test)."""
    with open(os.path.join("results", "validation.json")) as f:
        val = json.load(f)
    with open(os.path.join("results", "test.json")) as f:
        test = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
    cm = np.array(test["metrics"]["confusion"])
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["free", "occupied"])
    ax.set_yticks([0, 1], ["free", "occupied"])
    ax.set_xlabel("predicted", color=MUTED)
    ax.set_ylabel("true", color=MUTED)
    ax.set_title(f"Test confusion matrix (acc {test['metrics']['accuracy']:.3f})", fontsize=10, color=TEXT)

    for ax, key, title in [(axes[1], "by_weather", "Accuracy by weather"), (axes[2], "by_camera", "Accuracy by camera")]:
        groups = list(test[key])
        x = np.arange(len(groups))
        val_acc = [val[key][g]["accuracy"] if g in val[key] else np.nan for g in groups]
        test_acc = [test[key][g]["accuracy"] for g in groups]
        ax.bar(x - 0.2, val_acc, 0.38, color=MUTED, label="validation")
        ax.bar(x + 0.2, test_acc, 0.38, color=BLUE, label="test")
        for xi, v in zip(x, test_acc):
            ax.text(xi + 0.2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(x, groups)
        ax.set_ylim(0.5, 1.02)
        style(ax, title, "", "accuracy")
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    save("results.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join("results", "validation.json")) as f:
        saved = json.load(f)
    rule = saved["chosen_rule"]
    thresholds = saved["rules"][rule]["thresholds"]

    ds = load_pklot_subset()
    split = make_split(ds)
    train, val, test = (ds.select(split[p]) for p in ["train", "val", "test"])
    references, counts = build_references(train)

    fig_dataset_example(ds)
    fig_crops_and_masks(ds)
    fig_references(references, counts)
    fig_lighting_equalisation(train)
    X, y, info = extract_features(val, references)
    fig_feature_distributions(X, y, rule, thresholds)
    fig_blob_steps(val, references)
    fig_error_examples(X, y, info, rule, thresholds, ds)
    fig_ufpr05_failure(ds, test, references, rule, thresholds)
    fig_results()


if __name__ == "__main__":
    main()
