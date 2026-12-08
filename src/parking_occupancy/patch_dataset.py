# File: src/parking_occupancy/patch_dataset.py
"""Build and load the per-split patch sets shared by every method."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from parking_occupancy.paths import DATA_DIR
from parking_occupancy.patches import PATCH_SIZE, extract_patch, slot_mask

LABELS = {"not occupied": 0, "occupied": 1}


def select_rows(slots: pd.DataFrame, split: pd.DataFrame, frame_step: int = 3) -> pd.DataFrame:
    """Labelled slots from every `frame_step`-th image of each split day."""
    tagged = slots.merge(split[["date", "split"]], on="date")
    tagged = tagged[tagged["status"].isin(LABELS)]
    # Consecutive 5-minute frames are near duplicates; thinning keeps every day
    # and hour while cutting storage roughly by `frame_step`.
    frames = tagged.drop_duplicates("filepath").sort_values("timestamp")
    keep = frames[frames.groupby("date").cumcount() % frame_step == 0]["filepath"]
    return tagged[tagged["filepath"].isin(keep)].reset_index(drop=True)


def build_split(rows: pd.DataFrame, polygons: dict, size: int = PATCH_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Cut every row's patch; `rows` must have a 0..n-1 index."""
    # Preallocated so memory peaks at the final array size, not twice that.
    patches = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    # Each image is decoded once and all its slots cut from it, since JPEG
    # decoding dominates the cost.
    for filepath, group in tqdm(rows.groupby("filepath"), desc="images"):
        image = cv2.imread(filepath)
        for idx, slot_id in zip(group.index, group["slot_id"]):
            patches[idx] = extract_patch(image, polygons[slot_id], size)
    labels = rows["status"].map(LABELS).to_numpy(dtype=np.uint8)
    return patches, labels


def save_split(name: str, patches: np.ndarray, labels: np.ndarray, rows: pd.DataFrame, out_dir: Path = DATA_DIR) -> None:
    """Write patches/labels as compressed NumPy and per-patch metadata as CSV."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"patches_{name}.npz", patches=patches, labels=labels)
    meta = rows[["date", "timestamp", "weather", "slot_id", "status"]].copy()
    # File name only: full local paths differ between machines.
    meta.insert(0, "image", rows["filepath"].map(lambda p: Path(p).name))
    meta.to_csv(out_dir / f"patches_{name}.csv", index=False)


def save_masks(polygons: dict, width: int, height: int, size: int = PATCH_SIZE, out_dir: Path = DATA_DIR) -> None:
    """Save one mask per slot; geometry is fixed, so masks are shared by all images."""
    ids = sorted(polygons)
    masks = np.stack([slot_mask(polygons[i], width, height, size) for i in ids])
    np.savez_compressed(out_dir / "masks.npz", slot_ids=np.array(ids), masks=masks)


def load_split(name: str, data_dir: Path = DATA_DIR) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load (patches, labels, metadata) for one split."""
    arrays = np.load(data_dir / f"patches_{name}.npz")
    meta = pd.read_csv(data_dir / f"patches_{name}.csv", parse_dates=["date", "timestamp"])
    return arrays["patches"], arrays["labels"], meta


def load_masks(data_dir: Path = DATA_DIR) -> dict[int, np.ndarray]:
    """Load {slot_id: mask} saved by `save_masks`."""
    arrays = np.load(data_dir / "masks.npz")
    return dict(zip(arrays["slot_ids"].tolist(), arrays["masks"]))
