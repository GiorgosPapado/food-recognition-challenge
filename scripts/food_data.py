"""Dataset, augmentation and dataloader construction (rotation and lighting only)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402
from preprocess import IMAGENET_MEAN, load_rgb, to_tensor  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

FILL = tuple(round(m * 255) for m in IMAGENET_MEAN)  # (124, 116, 104)


def worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2**32)


class FoodDataset(Dataset):
    """Images + multi-hot targets; optional rotation / lighting augmentation."""

    def __init__(self, df: pd.DataFrame, label_cols: list[str], image_dir: Path, size: int,
                 aug: dict | None) -> None:
        self.files = df["Filename"].tolist()
        self.y = df[label_cols].to_numpy(dtype=np.float32, copy=True)
        self.image_dir = image_dir
        self.size = size
        self.aug = aug

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = load_rgb(self.image_dir / self.files[i], self.size)
        if self.aug is not None:
            img = augment(img, **self.aug)
        return to_tensor(img), torch.from_numpy(self.y[i])


def augment(img: Image.Image, rot_deg: float, brightness: float, contrast: float) -> Image.Image:
    """Random 90-degree rotation, small-angle rotation (ImageNet-mean fill), brightness, contrast."""
    k = random.randint(0, 3)
    if k:
        img = img.rotate(90 * k, expand=True)
    angle = random.uniform(-rot_deg, rot_deg)
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=FILL)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(1 - brightness, 1 + brightness))
    return ImageEnhance.Contrast(img).enhance(random.uniform(1 - contrast, 1 + contrast))


def make_loader(df: pd.DataFrame, label_cols: list[str], args, aug: dict | None, train: bool) -> DataLoader:
    """``args`` needs image_dir, img_size, batch_size, workers, seed."""
    ds = FoodDataset(df, label_cols, args.image_dir, args.img_size, aug)
    kw = {"num_workers": args.workers, "worker_init_fn": worker_init,
          "pin_memory": torch.cuda.is_available(), "persistent_workers": args.workers > 0}
    if train:
        gen = torch.Generator().manual_seed(args.seed)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, generator=gen, **kw)
    return DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False, **kw)


def take(df: pd.DataFrame, split: str, limit: int | None) -> pd.DataFrame:
    part = df[df["split"] == split]
    return part.head(limit) if limit else part
