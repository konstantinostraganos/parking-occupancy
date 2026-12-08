"""Per-spot features for the free / occupied decision."""

import cv2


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
