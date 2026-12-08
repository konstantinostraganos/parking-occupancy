"""Dataset loading for PKLot (Voxel51 version on Hugging Face)."""
import pandas as pd
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

HF_REPO = "Voxel51/PKLot"


def load_pklot(name: str = "pklot", max_samples: int | None = None) -> fo.Dataset:
    """Load PKLot from the local FiftyOne database, downloading it only once.

    Args:
        name: Local dataset name. Use a different name for partial downloads
            so a small sample is never mistaken for the full dataset.
        max_samples: Optional cap on downloaded images, for quick checks.
    """
    # Reusing the local copy avoids re-downloading ~4 GB on every run.
    if fo.dataset_exists(name):
        return fo.load_dataset(name)

    # Persistent so the dataset survives kernel restarts and is shared
    # between notebooks and scripts.
    return load_from_hub(
        HF_REPO,
        name=name,
        persistent=True,
        max_samples=max_samples,
    )


def build_image_table(dataset: fo.Dataset) -> pd.DataFrame:
    """Return one row per image with the fields needed for exploration and splitting."""
    # values() reads each field in a single database query, which is far faster
    # than iterating over 12k samples one by one.
    return pd.DataFrame(
        {
            "filepath": dataset.values("filepath"),
            "source": dataset.values("source"),
            "weather": dataset.values("weather.label"),
            "date": pd.to_datetime(dataset.values("date")),
            "timestamp": pd.to_datetime(dataset.values("parking_timestamp")),
        }
    )

def build_slot_table(dataset: fo.Dataset) -> pd.DataFrame:
    """Return one row per (image, slot) with the slot status and image context."""
    images = build_image_table(dataset)
    statuses = dataset.values("parking_spaces.polylines.occupancy_status")
    slot_ids = dataset.values("parking_spaces.polylines.space_id")

    # Repeat each image row once per slot so slot attributes can sit alongside
    # weather and time, which is what the split and the evaluation group by.
    counts = [len(s) for s in statuses]
    slots = images.loc[images.index.repeat(counts)].reset_index(drop=True)
    slots["slot_id"] = [sid for image_ids in slot_ids for sid in image_ids]
    slots["status"] = [st for image_statuses in statuses for st in image_statuses]
    return slots


def find_unlabelled_days(slots: pd.DataFrame, threshold: float = 0.9) -> list:
    """Return days on which every image has at least `threshold` unknown slots."""
    unknown = slots["status"] == "unknown"
    mostly_unknown = unknown.groupby([slots["date"], slots["filepath"]]).mean() >= threshold
    # A day is dropped only if all of its images are unlabelled, so partially
    # labelled days keep their usable images.
    per_day = mostly_unknown.groupby(level="date").all()
    return sorted(per_day[per_day].index)


def make_day_split(
    images: pd.DataFrame,
    exclude_days=(),
    val_frac: float = 0.2,
    test_frac: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign whole days to train/val/test, stratified by the day's weather mix."""
    kept = images[~images["date"].isin(exclude_days)]
    days = (
        kept.groupby("date")["weather"]
        .agg(lambda s: "+".join(sorted(s.unique())))
        .rename("day_type")
        .reset_index()
    )

    parts = []
    for day_type, group in days.groupby("day_type"):
        # Each split needs at least one day of every type for per-condition results.
        if len(group) < 3:
            raise ValueError(f"Day type '{day_type}' has {len(group)} days; need at least 3.")
        # Fixed seed: random enough to avoid hand-picking days, identical on every run.
        shuffled = group.sample(frac=1, random_state=seed)
        n_test = max(1, round(len(group) * test_frac))
        n_val = max(1, round(len(group) * val_frac))
        labels = ["test"] * n_test + ["val"] * n_val + ["train"] * (len(group) - n_test - n_val)
        parts.append(shuffled.assign(split=labels))

    return pd.concat(parts).sort_values("date").reset_index(drop=True)

def day_statistics(slots: pd.DataFrame) -> pd.DataFrame:
    """Per-day counts used to judge split balance: occupancy and images per weather."""
    labelled = slots[slots["status"] != "unknown"]
    occupied = (labelled["status"] == "occupied").groupby(labelled["date"]).sum().rename("occupied")
    total = labelled.groupby("date").size().rename("labelled")
    images = (
        slots.drop_duplicates("filepath")
        .pivot_table(index="date", columns="weather", values="filepath", aggfunc="count", fill_value=0)
    )
    return pd.concat([occupied, total, images], axis=1).fillna(0)


def split_quality(split: pd.DataFrame, stats: pd.DataFrame) -> tuple[float, int]:
    """Return (largest occupancy-rate gap between a split and the whole, fewest images of any weather in any split)."""
    per_split = stats.join(split.set_index("date")["split"], how="inner").groupby("split").sum()
    rate = per_split["occupied"] / per_split["labelled"]
    overall = per_split["occupied"].sum() / per_split["labelled"].sum()
    weather_cols = [c for c in per_split.columns if c not in ("occupied", "labelled")]
    return float((rate - overall).abs().max()), int(per_split[weather_cols].min().min())


def choose_balanced_split(
    images: pd.DataFrame,
    slots: pd.DataFrame,
    exclude_days=(),
    n_trials: int = 500,
    min_images: int = 100,
) -> tuple[pd.DataFrame, int, float]:
    """Search seeds for the day split with the most similar occupancy across splits.

    Only label statistics are used, never method results, so the choice cannot
    favour any method.
    """
    stats = day_statistics(slots)
    best = None
    for seed in range(n_trials):
        split = make_day_split(images, exclude_days=exclude_days, seed=seed)
        gap, fewest = split_quality(split, stats)
        # Every weather needs enough test images for per-condition results to mean anything.
        if fewest < min_images:
            continue
        if best is None or gap < best[2]:
            best = (split, seed, gap)
    if best is None:
        raise ValueError(f"No split with at least {min_images} images per weather and split.")
    return best
