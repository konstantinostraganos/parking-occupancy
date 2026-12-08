# File: src/parking_occupancy/visualize.py
"""Drawing helpers for report figures and the demo."""

import cv2

# BGR order, because images are read and drawn with OpenCV.
STATUS_COLORS = {
    "not occupied": (0, 200, 0),
    "occupied": (0, 0, 230),
    "unknown": (0, 220, 220),
}


def draw_slots(image, polygons, statuses, thickness: int = 2):
    """Return a copy of the image with each slot outlined in its status colour."""
    # Draw on a copy so the original pixels stay untouched for processing.
    canvas = image.copy()
    for polygon, status in zip(polygons, statuses):
        color = STATUS_COLORS.get(status, (255, 255, 255))
        cv2.polylines(canvas, [polygon], isClosed=True, color=color, thickness=thickness)
    return canvas
