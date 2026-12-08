"""Lighting correction for spot crops (shadows, poor light)."""

import cv2
import numpy as np

GREY_LEVELS = 256


def to_gray(img):
    """BGR image -> grey uint8 image."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def spot_pixels(gray, mask=None):
    """Grey values of the pixels inside the mask (all pixels if mask is None)."""
    if mask is None:
        return gray.flatten()
    return gray[mask > 0]


def histogram(gray, mask=None):
    """256-bin grey-level histogram of the spot pixels."""
    hist, bins = np.histogram(spot_pixels(gray, mask), GREY_LEVELS, [0, GREY_LEVELS])
    return hist


def equalise_lookup(gray, mask=None):
    """Equalisation lookup table built from the spot pixels only.

    new_value = (cdf - cdf_min) * (L - 1) / (M*N - cdf_min),
    with M*N = number of pixels inside the mask.

    Returns:
        uint8 array of length 256: lookup[old_value] = new_value.
    """
    cdf = histogram(gray, mask).cumsum()
    size = cdf[-1]
    cdf_mod = np.ma.masked_equal(cdf, 0)

    # Single grey level: nothing to spread (and the formula would divide by 0).
    if size - cdf_mod.min() == 0:
        return np.arange(GREY_LEVELS, dtype=np.uint8)

    lookup = (cdf_mod - cdf_mod.min()) * (GREY_LEVELS - 1) / (size - cdf_mod.min())
    return np.ma.filled(lookup, 0).round().astype(np.uint8)


def equalise(gray, mask=None):
    """Histogram equalisation using only the spot pixels.

    Used instead of cv2.equalizeHist, which has no mask and would also count
    neighbouring spots. Without a mask both give the same result.
    """
    return equalise_lookup(gray, mask)[gray]


def normalise_mean_std(gray, mask=None):
    """Subtract the spot's mean and divide by its std (removes brightness/contrast).

    Returns:
        float32 image; mean 0 and std 1 inside the mask.
    """
    pixels = spot_pixels(gray, mask).astype(np.float32)
    std = pixels.std() + 1e-6  # avoid division by 0 on a flat spot
    return (gray.astype(np.float32) - pixels.mean()) / std
