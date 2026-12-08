"""Checks for methods/preprocess.py. Run with: pytest tests"""

import cv2
import numpy as np

from parking_occupancy.methods.preprocess import (
    equalise,
    equalise_lookup,
    histogram,
    normalise_mean_std,
)

RNG = np.random.default_rng(42)


def test_equalise_without_mask_matches_cv2():
    gray = RNG.integers(40, 180, size=(60, 80), dtype=np.uint8)
    assert np.array_equal(equalise(gray), cv2.equalizeHist(gray))


def test_histogram_counts_only_masked_pixels():
    gray = np.zeros((10, 10), dtype=np.uint8)
    gray[:, 5:] = 200
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:, :5] = 255
    hist = histogram(gray, mask)
    assert hist[0] == 50 and hist[200] == 0


def test_flat_spot_gives_identity_lookup():
    gray = np.full((5, 5), 90, dtype=np.uint8)
    assert np.array_equal(equalise_lookup(gray), np.arange(256))


def test_normalisation_mean_zero_std_one_inside_mask():
    gray = RNG.integers(0, 256, size=(30, 30), dtype=np.uint8)
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:25, 5:25] = 255
    out = normalise_mean_std(gray, mask)[mask > 0]
    assert abs(out.mean()) < 1e-4 and abs(out.std() - 1) < 1e-3
