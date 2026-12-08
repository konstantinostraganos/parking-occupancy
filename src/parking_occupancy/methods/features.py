"""Per-spot features for the free / occupied decision."""

import cv2
import numpy as np

from parking_occupancy.data import crop_spot, get_spots
from parking_occupancy.methods.preprocess import equalise, to_gray
from parking_occupancy.reference import layout_key

FEATURE_NAMES = ["bg_diff", "edges"]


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


def spot_features(gray, reference, polygon):
    """Both features for one spot.

    bg_diff uses equalised crops (helps with lighting); edges uses raw crops
    (equalisation turns flat asphalt into false edges).
    """
    spot, mask = crop_spot(gray, polygon)
    ref_spot, _ = crop_spot(reference, polygon)
    bg = background_difference(equalise(spot, mask), equalise(ref_spot, mask), mask)
    return [bg, edge_density(spot, mask)]


def extract_features(view, references):
    """Features, labels and info for every labelled spot of every image in view.

    Args:
        view: FiftyOne view (e.g. the validation images).
        references: {layout_key: grey empty-lot image}, from build_references.

    Returns:
        X: (n_spots, 2) float array, columns FEATURE_NAMES.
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
