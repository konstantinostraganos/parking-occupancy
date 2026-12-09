"""Pretrained ResNet18 as a frozen feature extractor for each parking spot.

Used only as an optional comparison with the classical rule: the network is not
trained, it turns each spot into 512 numbers on which a linear classifier is fit.
"""

import cv2
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from parking_occupancy.data import crop_spot, get_spots

INPUT_SIZE = 224
# ImageNet statistics: the pretrained filters expect inputs normalised this way.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Outside the polygon we paint the ImageNet mean colour (BGR, 0-255), which becomes
# zero after normalisation, so neighbouring spots add no signal, as with the classical mask.
FILL_BGR = np.round(IMAGENET_MEAN[::-1] * 255).astype(np.uint8)


def load_backbone(pretrained: bool = True) -> torch.nn.Module:
    """ResNet18 with ImageNet weights and its classification layer removed."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    # Drop the 1000-class ImageNet head and keep the 512-d pooled features.
    model.fc = torch.nn.Identity()
    return model.eval()


def prepare_spot(image_bgr: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Masked, resized and normalised spot crop as a CHW float32 array."""
    crop, mask = crop_spot(image_bgr, polygon)
    crop[mask == 0] = FILL_BGR
    crop = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


@torch.no_grad()
def embed(model: torch.nn.Module, spots: list, batch_size: int = 64) -> np.ndarray:
    """512-d features for a list of prepared spots, computed in batches."""
    out = []
    for start in range(0, len(spots), batch_size):
        batch = torch.from_numpy(np.stack(spots[start:start + batch_size]))
        out.append(model(batch).numpy())
    return np.concatenate(out)


def extract_cnn_features(view, model):
    """Features, labels and info for every labelled spot, in the same order and
    with the same info keys as the classical `extract_features`.

    Returns:
        X: (n_spots, 512) float32, y: (n_spots,) int, info: list of dicts.
    """
    X, y, info = [], [], []
    for sample in tqdm(view, total=len(view), desc="images"):
        image = cv2.imread(sample.filepath)
        spots = get_spots(sample, image.shape)
        if not spots:
            continue
        X.append(embed(model, [prepare_spot(image, polygon) for _, polygon, _ in spots]))
        for space_id, _, label in spots:
            y.append(label)
            info.append({
                "filepath": sample.filepath,
                "space_id": space_id,
                "camera": sample.source,
                "weather": sample.weather.label,
            })
    return np.concatenate(X), np.array(y), info
