# File: src/parking_occupancy/patches.py
"""Slot geometry and patch extraction."""

import numpy as np
import cv2


def slot_to_pixels(points, width: int, height: int) -> np.ndarray:
    """Convert one slot's normalized vertices to integer pixel coordinates."""
    # Vertices are stored in [0, 1] so annotations are resolution independent;
    # OpenCV drawing and masking need integer pixel positions.
    polygon = np.asarray(points, dtype=np.float32) * np.array([width, height], dtype=np.float32)
    return np.round(polygon).astype(np.int32)

# File: src/parking_occupancy/patches.py (append)
PATCH_SIZE = 48


def slot_bbox(polygon: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of a slot, clipped to the image."""
    x, y, w, h = cv2.boundingRect(polygon)
    # Edge slots can extend past the frame; clipping keeps slicing valid.
    return max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)


def slot_mask(polygon: np.ndarray, width: int, height: int, size: int = PATCH_SIZE) -> np.ndarray:
    """Binary mask of the slot polygon at patch resolution (1 inside, 0 outside)."""
    full = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(full, [polygon], 1)
    x0, y0, x1, y1 = slot_bbox(polygon, width, height)
    # Nearest neighbour keeps the mask strictly 0/1 after resizing.
    return cv2.resize(full[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_NEAREST)


def extract_patch(image: np.ndarray, polygon: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    """Crop a slot's bounding box and resize it to a fixed square patch."""
    height, width = image.shape[:2]
    x0, y0, x1, y1 = slot_bbox(polygon, width, height)
    crop = image[y0:y1, x0:x1]
    # INTER_AREA averages pixels when shrinking (no aliasing on near slots);
    # INTER_LINEAR is smoother when enlarging the small far slots.
    shrinking = crop.shape[0] > size or crop.shape[1] > size
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interpolation)
