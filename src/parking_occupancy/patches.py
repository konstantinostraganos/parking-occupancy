# File: src/parking_occupancy/patches.py
"""Slot geometry and patch extraction."""

import numpy as np


def slot_to_pixels(points, width: int, height: int) -> np.ndarray:
    """Convert one slot's normalized vertices to integer pixel coordinates."""
    # Vertices are stored in [0, 1] so annotations are resolution independent;
    # OpenCV drawing and masking need integer pixel positions.
    polygon = np.asarray(points, dtype=np.float32) * np.array([width, height], dtype=np.float32)
    return np.round(polygon).astype(np.int32)
