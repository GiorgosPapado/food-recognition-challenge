"""Single source of truth for image preprocessing (train, val and any predict script).

decode -> EXIF orientation -> RGB -> plain resize to size x size (no crop, no
padding) -> float32 CHW, ImageNet-normalised. Training augmentation is applied
by the caller on the PIL image between ``load_rgb`` and ``to_tensor``.
Change anything here => bump PREPROCESS_VERSION.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

PREPROCESS_VERSION = "v1-exif-rgb-resize-square-lanczos-imagenet"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb(source: str | Path | Image.Image, size: int) -> Image.Image:
    """Decode, apply EXIF orientation, convert to RGB, resize to (size, size).

    The resize is skipped when the image already has that size.
    """
    if isinstance(source, Image.Image):
        img = source
    else:
        with Image.open(source) as f:
            f.load()
            img = f.copy()
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return img


def to_tensor(img: Image.Image) -> torch.Tensor:
    """RGB PIL image -> normalised float32 tensor of shape (3, H, W)."""
    arr = np.asarray(img, dtype=np.float32) / np.float32(255.0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    norm = ((arr - mean) / std).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(norm.transpose(2, 0, 1)))


def preprocess(source: str | Path | Image.Image, size: int) -> torch.Tensor:
    """Full inference-time preprocessing (no augmentation)."""
    return to_tensor(load_rgb(source, size))
