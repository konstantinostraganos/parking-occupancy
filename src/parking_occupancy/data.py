"""Dataset loading for PKLot (Voxel51 version on Hugging Face).

FiftyOne is used only to load images and annotations. Everything after
loading (cropping, features, decisions) uses numpy / cv2.
"""

import cv2
import numpy as np
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

HF_REPO = "Voxel51/PKLot"

# Numeric labels used everywhere in the project.
# "Occupied" is the positive class (1): precision/recall then answer
# "how many cars did we detect correctly".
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


def get_spots(sample, img_shape):
    """Return the usable parking spots of one image, in pixel coordinates.

    Args:
        sample: FiftyOne sample with a `parking_spaces` Polylines field.
        img_shape: shape of the loaded image, (height, width[, channels]).

    Returns:
        List of (space_id, polygon, label):
        - space_id: int, the spot number (same spot = same id in every image
          of one camera).
        - polygon: int32 array of shape (4, 2), the [x, y] pixel corners.
        - label: FREE (0) or OCCUPIED (1).
    """
    height, width = img_shape[0], img_shape[1]
    spots = []
    for p in sample.parking_spaces.polylines:
        # "unknown" spots have no ground truth: we can neither tune nor
        # evaluate on them, so they are skipped.
        if p.occupancy_status not in STATUS_TO_LABEL:
            continue
        # Some ufpr04 images have spots with no polygon at all.
        if len(p.points) == 0 or len(p.points[0]) == 0:
            continue
        # Points are relative (0..1): multiply x by width and y by height.
        # int32 is the type cv2 drawing/filling functions expect.
        polygon = (np.array(p.points[0]) * [width, height]).round().astype(np.int32)
        spots.append((p.space_id, polygon, STATUS_TO_LABEL[p.occupancy_status]))
    return spots


def crop_spot(img, polygon):
    """Cut one parking spot out of the full image.

    The spot is a tilted 4-corner polygon, but numpy slicing needs a
    rectangle. So we crop the smallest upright rectangle around the polygon
    and also return a mask that marks which pixels of that rectangle are
    really inside the spot (the corners of the rectangle belong to
    neighbouring spots or to the road, and must not count in features).

    Args:
        img: full image (grayscale or BGR), numpy array.
        polygon: int32 array (N, 2) of [x, y] pixel corners, from get_spots.

    Returns:
        crop: the rectangle of the image around the spot (a copy).
        mask: uint8 array, same height/width as crop, 255 inside the spot
              and 0 outside (same 0/255 convention as the course's
              thresholded images).
    """
    # Bounding rectangle by hand: smallest and largest x and y of the corners.
    # (cv2.boundingRect does the same thing.) Clip so we never index outside
    # the image.
    x_min = max(int(polygon[:, 0].min()), 0)
    x_max = min(int(polygon[:, 0].max()), img.shape[1] - 1)
    y_min = max(int(polygon[:, 1].min()), 0)
    y_max = min(int(polygon[:, 1].max()), img.shape[0] - 1)

    # Rows are y, columns are x (same as img[250:280, 260:290] in mv-wk3).
    # +1 because the slice end is excluded.
    crop = img[y_min:y_max + 1, x_min:x_max + 1].copy()

    # Polygon corners relative to the crop's top-left corner.
    local_polygon = polygon - [x_min, y_min]

    # cv2.fillPoly sets every pixel inside the polygon to 255. Inside, it
    # scans the image row by row, finds where each row crosses the polygon
    # edges, and fills between those crossings (scan-line filling).
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_polygon.astype(np.int32)], 255)
    return crop, mask


def make_split(ds, seed=42, val_fraction=0.2, test_fraction=0.2):
    """Split the images into train / validation / test BY DAY, per camera.

    Why by day: images are taken every 5 minutes, so two images of the same
    day are almost identical. If they landed in both train and test, the
    test score would be too optimistic (data leakage).
    Why per camera: each camera has its own days and its own spot layout,
    so every camera should appear in all three parts.

    Args:
        ds: FiftyOne dataset (or view) with `source` and `date` fields.
        seed: random seed, fixed so the split is the same on every run.
        val_fraction, test_fraction: share of each camera's days for
            validation and test; the rest goes to train.

    Returns:
        Dict {"train": [sample ids], "val": [...], "test": [...]}.
        Use ds.select(ids) to get the images of one part.
    """
    rng = np.random.default_rng(seed)

    # Read the three fields for all images at once (fast, no image loading).
    ids = ds.values("id")
    cameras = ds.values("source")
    days = [d.isoformat() for d in ds.values("date")]

    # Decide for each (camera, day) which part it belongs to.
    day_to_part = {}
    for camera in sorted(set(cameras)):
        # sorted() first so the order does not depend on the database order;
        # then shuffle with the fixed seed.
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
