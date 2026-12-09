# File: src/parking_occupancy/methods/base.py
"""Common interface for occupancy methods: one number per patch, one learned threshold."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score


class ThresholdMethod:
    """A method that maps each patch to a single feature and thresholds it.

    Subclasses implement `feature`; fitting the threshold is shared so every
    method is tuned the same way, on training data only.
    """

    name = "threshold"

    def feature(self, patch: np.ndarray, mask: np.ndarray) -> float:
        raise NotImplementedError

    def features(self, patches: np.ndarray, slot_ids, masks: dict) -> np.ndarray:
        return np.array([self.feature(p, masks[s]) for p, s in zip(patches, slot_ids)], dtype=np.float64)

    def fit(self, patches: np.ndarray, labels: np.ndarray, slot_ids, masks: dict) -> "ThresholdMethod":
        values = self.features(patches, slot_ids, masks)
        # Quantiles give candidate thresholds spread over the actual feature range,
        # whatever its scale, without testing every distinct value.
        candidates = np.unique(np.quantile(values, np.linspace(0.01, 0.99, 197)))
        best_score = -1.0
        for threshold in candidates:
            # Try both directions: busy may mean a larger or a smaller feature.
            for direction in (1, -1):
                predicted = (direction * (values - threshold) > 0).astype(np.uint8)
                # Balanced accuracy so a threshold cannot win by favouring the larger class.
                score = balanced_accuracy_score(labels, predicted)
                if score > best_score:
                    best_score, self.threshold, self.direction = score, threshold, direction
        self.train_score = best_score
        return self

    def predict(self, patches: np.ndarray, slot_ids, masks: dict) -> np.ndarray:
        values = self.features(patches, slot_ids, masks)
        return (self.direction * (values - self.threshold) > 0).astype(np.uint8)
