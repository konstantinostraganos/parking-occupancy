"""Per-spot features for the free / occupied decision."""

import cv2
import numpy as np

from parking_occupancy.data import crop_spot, get_spots
from parking_occupancy.methods.preprocess import equalise, to_gray
from parking_occupancy.reference import layout_key

FEATURE_NAMES = ["bg_diff", "edges", "blob"]


def background_difference(spot, reference_spot, mask):
    """Mean absolute grey difference between the spot and the empty-lot reference.

    Args:
        spot, reference_spot: grey crops of the same spot (same shape, same dtype).
        mask: uint8 spot mask, 255 inside.

    Returns:
        float: 0 = identical to the empty lot; larger = more change (a car).
    """
    # absdiff, not spot - reference: in uint8, 5 - 10 would wrap to 251.
    diff = cv2.absdiff(spot, reference_spot)
    return float(diff[mask > 0].mean())


def edge_density(spot, mask, low=100, high=200):
    """Fraction of spot pixels that are Canny edges.

    A car has many edges (windows, lights, outline); empty asphalt has few.

    Args:
        spot: grey crop, uint8.
        mask: uint8 spot mask, 255 inside.
        low, high: Canny hysteresis thresholds on the gradient magnitude.

    Returns:
        float in [0, 1].
    """
    edges = cv2.Canny(spot, low, high)
    return float((edges[mask > 0] > 0).mean())


def blob_fraction(spot, reference_spot, mask, diff_threshold=50, kernel_size=5):
    """Share of the spot covered by the largest connected region of change.

    A car gives one large compact region; shadows, rain and noise give small
    scattered ones, which the erode/dilate step removes.

    Args:
        spot, reference_spot: grey crops of the same spot.
        mask: uint8 spot mask, 255 inside.
        diff_threshold: grey difference above which a pixel counts as changed
            (fixed 50 beat 30, 70 and Otsu on validation; Otsu always finds a
            split, even in an empty spot with only noise).
        kernel_size: size of the square erode/dilate kernel (5 beat 3).

    Returns:
        float in [0, 1].
    """
    diff = cv2.absdiff(spot, reference_spot)
    changed = ((diff > diff_threshold) & (mask > 0)).astype(np.uint8) * 255

    # Erode then dilate: removes regions thinner than the kernel, keeps big ones.
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    changed = cv2.dilate(cv2.erode(changed, kernel), kernel)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(changed, connectivity=8)
    if n_labels == 1:  # only the background label: no change at all
        return 0.0
    largest = stats[1:, cv2.CC_STAT_AREA].max()  # label 0 is the background
    return float(largest / (mask > 0).sum())


def spot_features(gray, reference, polygon):
    """All features for one spot, in FEATURE_NAMES order.

    bg_diff and blob use equalised crops (helps with lighting); edges uses raw
    crops (equalisation turns flat asphalt into false edges).
    """
    spot, mask = crop_spot(gray, polygon)
    ref_spot, _ = crop_spot(reference, polygon)
    spot_eq = equalise(spot, mask)
    ref_eq = equalise(ref_spot, mask)
    return [
        background_difference(spot_eq, ref_eq, mask),
        edge_density(spot, mask),
        blob_fraction(spot_eq, ref_eq, mask),
    ]


def extract_features(view, references):
    """Features, labels and info for every labelled spot of every image in view.

    Args:
        view: FiftyOne view (e.g. the validation images).
        references: {layout_key: grey empty-lot image}, from build_references.

    Returns:
        X: (n_spots, 3) float array, columns FEATURE_NAMES.
        y: (n_spots,) int array, FREE / OCCUPIED.
        info: list of dicts (filepath, space_id, camera, weather) per spot,
              for error analysis.
    """
    X, y, info = [], [], []
    for sample in view:
        key = layout_key(sample)
        if key not in references:
            continue  # no spots, or a layout without empty training images
        gray = to_gray(cv2.imread(sample.filepath))
        for space_id, polygon, label in get_spots(sample, gray.shape):
            X.append(spot_features(gray, references[key], polygon))
            y.append(label)
            info.append({
                "filepath": sample.filepath,
                "space_id": space_id,
                "camera": sample.source,
                "weather": sample.weather.label,
            })
    return np.array(X), np.array(y), info
