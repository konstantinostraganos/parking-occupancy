"""Classical rule vs CNN on the same test spots, as one report figure.

    python -m parking_occupancy.compare

Run main.py --test and cnn_main.py --test first: both results are read from
results/, nothing is re-computed.
"""

import json
import os

import numpy as np
from matplotlib import pyplot as plt

OUT_DIR = os.path.join("reports", "figures")
# Same palette as figures.py, so all report figures read as one set.
BLUE = "#257de0"
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
CLASSICAL_COLOR, CNN_COLOR = "#a6a6a6", BLUE

# (section of the results JSON, group within it, label on the x axis)
GROUPS = [
    ("metrics", None, "Overall"),
    ("by_weather", "cloudy", "Cloudy"),
    ("by_weather", "rainy", "Rainy"),
    ("by_weather", "sunny", "Sunny"),
    ("by_camera", "pucpr", "PUCPR"),
    ("by_camera", "ufpr04", "UFPR04"),
    ("by_camera", "ufpr05", "UFPR05"),
]


def load(name):
    with open(os.path.join("results", name)) as f:
        return json.load(f)


def group_metrics(result, section, group):
    return result[section] if group is None else result[section][group]


def draw_confusion(ax, metrics, title):
    """2x2 confusion matrix in the style of figures.py."""
    cm = np.array(metrics["confusion"])
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["free", "occupied"])
    ax.set_yticks([0, 1], ["free", "occupied"])
    ax.set_xlabel("predicted", color=MUTED)
    ax.set_ylabel("true", color=MUTED)
    ax.set_title(f"{title} (acc {metrics['accuracy']:.3f})", fontsize=10, color=TEXT)


def main():
    classical, cnn = load("test.json"), load("cnn_test.json")
    # Both pipelines must be scored on the same spots for the bars to be comparable.
    n_classical, n_cnn = classical["metrics"]["n_spots"], cnn["metrics"]["n_spots"]
    if n_classical != n_cnn:
        raise ValueError(f"Different test sets: classical {n_classical} spots, CNN {n_cnn}.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [2.4, 1, 1]})

    ax = axes[0]
    labels = [label for _, _, label in GROUPS]
    x = np.arange(len(GROUPS))
    for offset, result, color, name in [(-0.2, classical, CLASSICAL_COLOR, "classical (bg_and_blob)"),
                                        (0.2, cnn, CNN_COLOR, "CNN (ResNet18 + LR)")]:
        acc = [group_metrics(result, s, g)["accuracy"] for s, g, _ in GROUPS]
        ax.bar(x + offset, acc, 0.38, color=color, label=name)
        for xi, v in zip(x, acc):
            ax.text(xi + offset, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, color=TEXT)
    # Separates the overall bar from the per-weather and per-camera groups.
    for boundary in (0.5, 3.5):
        ax.axvline(boundary, color=GRID, linewidth=1)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.5, 1.05)
    ax.set_title(f"Test accuracy on the same {n_cnn:,} spots", fontsize=10, color=TEXT)
    ax.set_ylabel("accuracy", color=MUTED)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    # Below the axis: every column is a bar, so there is no empty corner inside.
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    draw_confusion(axes[1], classical["metrics"], "Classical")
    draw_confusion(axes[2], cnn["metrics"], "CNN")

    os.makedirs(OUT_DIR, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "comparison.png"), dpi=150)
    plt.close()
    print("saved", os.path.join(OUT_DIR, "comparison.png"))


if __name__ == "__main__":
    main()
