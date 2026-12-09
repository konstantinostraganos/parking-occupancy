# File: src/parking_occupancy/methods/baselines.py
"""Reference methods that every real method must beat."""

import cv2
import numpy as np

from parking_occupancy.methods.base import ThresholdMethod


class AlwaysFree:
    """Predicts free everywhere; its accuracy equals the share of free slots."""

    name = "always_free"

    def fit(self, *args, **kwargs):
        return self

    def predict(self, patches, slot_ids, masks):
        return np.zeros(len(patches), dtype=np.uint8)


class AlwaysBusy(AlwaysFree):
    """Predicts busy everywhere; the mirror check of AlwaysFree."""

    name = "always_busy"

    def predict(self, patches, slot_ids, masks):
        return np.ones(len(patches), dtype=np.uint8)


class IntensitySpread(ThresholdMethod):
    """Standard deviation of grey level inside the slot (histogram spread, L3)."""

    name = "intensity_spread"

    def feature(self, patch, mask):
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Only pixels inside the slot polygon, so neighbouring cars do not count.
        return float(gray[mask == 1].std())
