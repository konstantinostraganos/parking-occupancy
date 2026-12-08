"""Pre-processing against shadows and poor lighting.

Course basis: histogram equalisation (lectures L3/L4/L9/L10, scripts
mv-wk9-equal-2026.py, mv-wk10-pickup.py, bkgr-basic.py).

The same spot looks very different in sun, shade, cloud and rain. Spreading
its grey levels over the full 0..255 range (equalisation), or removing its
average brightness and contrast (normalisation), makes spots from different
lighting more comparable before we compute features.

All functions work on ONE spot crop and, optionally, its mask (255 inside the
spot, 0 outside, from data.crop_spot), so neighbouring spots and the road do
not influence the statistics.
"""

import cv2
import numpy as np

# Number of grey levels in an 8-bit image ('L' in the equalisation formula).
GREY_LEVELS = 256


def to_gray(img):
    """Convert a BGR image to one grey channel.

    The course did this by hand with equal weights (0.33 each, mv-wk2).
    cv2.cvtColor computes, for every pixel, 0.299*R + 0.587*G + 0.114*B:
    the same idea, with weights that follow how bright the human eye finds
    each colour (green looks brightest, blue darkest).

    Args:
        img: BGR image, uint8 (as loaded by cv2.imread).

    Returns:
        Grey image, uint8, same height and width.
    """
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def spot_pixels(gray, mask=None):
    """Return the grey values of the pixels that belong to the spot.

    Args:
        gray: grey image, uint8.
        mask: uint8 mask (255 = spot) or None to use every pixel.

    Returns:
        1-D array of pixel values (like image.flatten() in the course).
    """
    if mask is None:
        return gray.flatten()
    return gray[mask > 0]


def histogram(gray, mask=None):
    """Grey-level histogram of the spot, as in mv-wk10-pickup.py.

    Args:
        gray: grey image, uint8.
        mask: optional spot mask.

    Returns:
        hist: int array of length 256; hist[v] = number of pixels with value v.
    """
    # 256 bins over [0, 256): one bin per grey level.
    hist, bins = np.histogram(spot_pixels(gray, mask), GREY_LEVELS, [0, GREY_LEVELS])
    return hist


def equalise_lookup(gray, mask=None):
    """Build the equalisation lookup table by hand (course formula).

    Steps (same as mv-wk9-equal-2026.py):
    1. histogram, 2. cumulative sum (CDF), 3. mask the zeros of the CDF so
    cdf_min is the smallest NON-zero value, 4. formula
        new_value = (cdf - cdf_min) * (L - 1) / (M*N - cdf_min)
    5. fill masked entries with 0 and round.

    Here M*N is the number of pixels INSIDE the spot (not the whole crop),
    because only those pixels were counted in the histogram.

    Args:
        gray: grey image, uint8.
        mask: optional spot mask.

    Returns:
        lookup: uint8 array of length 256; lookup[old_value] = new_value.
    """
    hist = histogram(gray, mask)
    cdf = hist.cumsum()
    size = cdf[-1]  # 'M x N': the last CDF value = total number of pixels

    cdf_mod = np.ma.masked_equal(cdf, 0)
    # If the spot has a single grey level, size - cdf_min = 0 and the formula
    # divides by zero. Nothing to spread then: return the identity table.
    if size - cdf_mod.min() == 0:
        return np.arange(GREY_LEVELS, dtype=np.uint8)

    lookup = (cdf_mod - cdf_mod.min()) * (GREY_LEVELS - 1) / (size - cdf_mod.min())
    lookup = np.ma.filled(lookup, 0)
    return lookup.round().astype(np.uint8)


def equalise_manual(gray, mask=None):
    """Histogram equalisation by hand: build the lookup table, then apply it.

    Applying the table is just indexing: lookup[gray] replaces every pixel
    value v by lookup[v] (image2 = lookup[image] in the course).

    Args:
        gray: grey image, uint8.
        mask: optional spot mask; the table is built from spot pixels only.

    Returns:
        Equalised grey image, uint8, same shape. Pixels outside the mask are
        also mapped, but features ignore them anyway.
    """
    return equalise_lookup(gray, mask)[gray]


def equalise_cv2(gray):
    """Histogram equalisation with the cv2 built-in, for comparison.

    cv2.equalizeHist does the same steps as equalise_manual (histogram ->
    CDF -> formula -> lookup table -> apply), on the whole image. It has no
    mask argument, so it also counts the pixels outside the spot; this is
    one reason we keep the manual version for the pipeline.

    Args:
        gray: grey image, uint8.

    Returns:
        Equalised grey image, uint8.
    """
    return cv2.equalizeHist(gray)


def normalise_mean_std(gray, mask=None):
    """Remove the spot's average brightness and contrast (z-score).

    A shadow roughly makes every pixel darker by a factor (and may shift it);
    subtracting the mean and dividing by the standard deviation cancels both,
    so a shaded empty spot and a sunny empty spot end up with similar values.
    Unlike equalisation, this keeps the SHAPE of the histogram.

    Args:
        gray: grey image, uint8.
        mask: optional spot mask; mean and std come from spot pixels only.

    Returns:
        float32 image: 0 = average brightness of the spot, +1/-1 = one
        standard deviation brighter/darker.
    """
    pixels = spot_pixels(gray, mask).astype(np.float32)
    mean = pixels.mean()
    # Small constant so a perfectly flat spot (std = 0) does not divide by 0.
    std = pixels.std() + 1e-6
    return (gray.astype(np.float32) - mean) / std
