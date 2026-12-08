"""Empty-lot reference image per camera (background for subtraction)."""

import cv2
import numpy as np

from parking_occupancy.methods.preprocess import to_gray


def layout_key(sample):
    """Camera name plus its spot layout, e.g. 'ufpr04@0.245,0.553'.

    ufpr04 moved once, so the same camera has two layouts. The position of
    the first spot's first corner identifies the layout.
    Returns None if the image has no spot polygons.
    """
    for p in sample.parking_spaces.polylines:
        if len(p.points) > 0 and len(p.points[0]) > 0:
            x, y = p.points[0][0]
            return f"{sample.source}@{x:.3f},{y:.3f}"
    return None


def is_empty_lot(sample):
    """True if every spot is labelled free (no occupied, no unknown)."""
    statuses = [p.occupancy_status for p in sample.parking_spaces.polylines]
    return len(statuses) > 0 and all(s == "not occupied" for s in statuses)


def build_references(train_view):
    """Median grey image of the empty-lot TRAIN images, per layout.

    Median instead of mean: a passer-by or a passing shadow in a few images
    does not end up in the reference.

    Args:
        train_view: FiftyOne view with the training images only.

    Returns:
        (references, counts): {layout_key: uint8 grey image},
        {layout_key: number of empty images used}.
    """
    groups = {}
    for sample in train_view:
        key = layout_key(sample)
        if key is None or not is_empty_lot(sample):
            continue
        groups.setdefault(key, []).append(to_gray(cv2.imread(sample.filepath)))

    references, counts = {}, {}
    for key, images in groups.items():
        references[key] = np.median(np.stack(images), axis=0).astype(np.uint8)
        counts[key] = len(images)
    return references, counts
