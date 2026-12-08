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
