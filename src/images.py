"""Load photos into memory and augment them."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from data import CLASSES

IMAGE_SIZE = 224
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return torch.from_numpy(np.array(image)).permute(2, 0, 1)


def load_split(photos: pd.DataFrame, image_dir: Path, split: str):
    """Return (uint8 images, class numbers, file names) for one split."""
    part = photos[photos["split"] == split]
    images = torch.empty(len(part), 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
    for i, name in enumerate(part["file"]):
        with Image.open(image_dir / name) as image:
            images[i] = to_tensor(image)
    labels = torch.tensor([CLASSES.index(label) for label in part["label"]])
    return images, labels, part["file"].tolist()


def normalise(batch: torch.Tensor) -> torch.Tensor:
    return (batch.float() / 255 - IMAGENET_MEAN) / IMAGENET_STD


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Random flips, quarter turns, brightness and contrast (0..255 floats).

    The photos are taken from above, so every orientation is realistic.
    """
    batch = batch.float()
    if torch.rand(1) < 0.5:
        batch = batch.flip(-1)
    batch = torch.rot90(batch, k=int(torch.randint(4, (1,))), dims=(-2, -1))
    size = (len(batch), 1, 1, 1)
    brightness = torch.empty(size).uniform_(0.8, 1.2)
    contrast = torch.empty(size).uniform_(0.8, 1.2)
    mean = batch.mean(dim=(1, 2, 3), keepdim=True)
    return (((batch - mean) * contrast + mean) * brightness).clamp(0, 255)
