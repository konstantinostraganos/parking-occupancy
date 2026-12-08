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
