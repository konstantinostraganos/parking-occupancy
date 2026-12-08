"""Dataset loading for PKLot (Voxel51 version on Hugging Face)."""

import os

import cv2
import numpy as np
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub
from huggingface_hub import snapshot_download

HF_REPO = "Voxel51/PKLot"
HF_LOCAL_DIR = os.path.join(fo.config.default_dataset_dir, "huggingface", "hub", HF_REPO)

# Occupied is the positive class.
FREE = 0
OCCUPIED = 1
STATUS_TO_LABEL = {"not occupied": FREE, "occupied": OCCUPIED}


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


def load_pklot_subset(name="pklot-subset", n_per_group=30, n_days=10, seed=42):
    """Load a balanced subset: n_per_group images per (camera, weather), over up to n_days days.

    Downloads only the annotations and the chosen images, not the full ~4 GB.

    Returns:
        Persistent FiftyOne dataset (3 cameras x 3 weathers x 30 = 270 images).
    """
    if fo.dataset_exists(name):
        return fo.load_dataset(name)

    # Annotations for all images (no image files).
    snapshot_download(
        HF_REPO,
        repo_type="dataset",
        local_dir=HF_LOCAL_DIR,
        allow_patterns=["samples.json", "metadata.json", "fiftyone.yml"],
    )
    ds = fo.Dataset.from_dir(
        dataset_dir=HF_LOCAL_DIR,
        dataset_type=fo.types.FiftyOneDataset,
        name=name,
        persistent=True,
    )

    rng = np.random.default_rng(seed)
    ids = ds.values("id")
    cameras = ds.values("source")
    weathers = ds.values("weather.label")
    days = [d.isoformat() for d in ds.values("date")]

    chosen = []
    for camera in sorted(set(cameras)):
        for weather in sorted(set(weathers)):
            by_day = {}
            for i in range(len(ids)):
                if cameras[i] == camera and weathers[i] == weather:
                    by_day.setdefault(days[i], []).append(i)

            group_days = sorted(by_day)
            rng.shuffle(group_days)
            group_days = group_days[:n_days]

            # One image per day in turn, so images are spread over many days.
            queues = [list(rng.permutation(by_day[d])) for d in group_days]
            picked = []
            while len(picked) < n_per_group and any(queues):
                for q in queues:
                    if q and len(picked) < n_per_group:
                        picked.append(q.pop())
            chosen.extend(picked)

    ds.delete_samples(ds.exclude([ids[i] for i in chosen]))

    # Download only the chosen images.
    rel_paths = [os.path.relpath(p, HF_LOCAL_DIR).replace(os.sep, "/") for p in ds.values("filepath")]
    snapshot_download(
        HF_REPO,
        repo_type="dataset",
        local_dir=HF_LOCAL_DIR,
        allow_patterns=rel_paths,
        max_workers=8,
    )
    return ds


def get_spots(sample, img_shape):
    """Return the labelled spots of one image in pixel coordinates.

    Args:
        sample: FiftyOne sample with a `parking_spaces` field.
        img_shape: image shape (height, width[, channels]).

    Returns:
        List of (space_id, polygon (4, 2) int32 [x, y], label FREE/OCCUPIED).
    """
    height, width = img_shape[0], img_shape[1]
    spots = []
    for p in sample.parking_spaces.polylines:
        # Skip "unknown" labels (no ground truth) and empty polygons.
        if p.occupancy_status not in STATUS_TO_LABEL:
            continue
        if len(p.points) == 0 or len(p.points[0]) == 0:
            continue
        # Relative (0..1) -> pixels.
        polygon = (np.array(p.points[0]) * [width, height]).round().astype(np.int32)
        spots.append((p.space_id, polygon, STATUS_TO_LABEL[p.occupancy_status]))
    return spots


def crop_spot(img, polygon):
    """Crop the rectangle around a spot and build a mask of the spot itself.

    Args:
        img: full image (grey or BGR).
        polygon: (N, 2) int32 [x, y] corners, from get_spots.

    Returns:
        crop: image rectangle around the spot.
        mask: uint8, 255 inside the spot, 0 outside (neighbouring spots/road).
    """
    x_min = max(int(polygon[:, 0].min()), 0)
    x_max = min(int(polygon[:, 0].max()), img.shape[1] - 1)
    y_min = max(int(polygon[:, 1].min()), 0)
    y_max = min(int(polygon[:, 1].max()), img.shape[0] - 1)
    crop = img[y_min:y_max + 1, x_min:x_max + 1].copy()

    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [(polygon - [x_min, y_min]).astype(np.int32)], 255)
    return crop, mask


def make_split(ds, seed=42, val_fraction=0.2, test_fraction=0.2):
    """Split images into train / val / test by day, per camera.

    By day, because images of the same day are near-duplicates (taken every
    5 minutes) and would leak from test into tuning.

    Args:
        ds: FiftyOne dataset or view with `source` and `date` fields.
        seed: fixed random seed.
        val_fraction, test_fraction: share of each camera's days.

    Returns:
        {"train": [sample ids], "val": [...], "test": [...]}; use ds.select(ids).
    """
    rng = np.random.default_rng(seed)
    ids = ds.values("id")
    cameras = ds.values("source")
    days = [d.isoformat() for d in ds.values("date")]

    day_to_part = {}
    for camera in sorted(set(cameras)):
        camera_days = sorted({d for c, d in zip(cameras, days) if c == camera})
        rng.shuffle(camera_days)
        n_val = round(val_fraction * len(camera_days))
        n_test = round(test_fraction * len(camera_days))
        for i, day in enumerate(camera_days):
            if i < n_test:
                part = "test"
            elif i < n_test + n_val:
                part = "val"
            else:
                part = "train"
            day_to_part[(camera, day)] = part

    split = {"train": [], "val": [], "test": []}
    for sample_id, camera, day in zip(ids, cameras, days):
        split[day_to_part[(camera, day)]].append(sample_id)
    return split
