# File: src/parking_occupancy/slots.py
"""Slot geometry stored as JSON, one file per camera."""

import json
from pathlib import Path

import cv2
import numpy as np

from parking_occupancy.patches import slot_to_pixels


def export_slots(sample, camera: str, path: Path) -> None:
    """Write the slot polygons of one annotated image to a JSON file in pixel coordinates."""
    # Image size is read from the file itself rather than assumed, and stored
    # alongside the polygons so they can be rescaled if resolution ever changes.
    height, width = cv2.imread(sample.filepath).shape[:2]
    spaces = sorted(sample.parking_spaces.polylines, key=lambda s: int(s["space_id"]))
    payload = {
        "camera": camera,
        "image_size": [width, height],
        "slots": [
            {"id": int(s["space_id"]), "polygon": slot_to_pixels(s.points[0], width, height).tolist()}
            for s in spaces
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_slots(path: Path) -> dict[int, np.ndarray]:
    """Read a slot JSON file into {slot_id: polygon} with int32 pixel vertices."""
    payload = json.loads(Path(path).read_text())
    return {s["id"]: np.asarray(s["polygon"], dtype=np.int32) for s in payload["slots"]}

# File: src/parking_occupancy/slots.py (append)
def load_image_size(path: Path) -> tuple[int, int]:
    """Return (width, height) of the camera image the slot file was made for."""
    width, height = json.loads(Path(path).read_text())["image_size"]
    return width, height
