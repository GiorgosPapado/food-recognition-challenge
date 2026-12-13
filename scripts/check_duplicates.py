"""Near-duplicate check: average-hash the resized images and compare splits.

Reports, for val and holdout images, how many have an exact or near
(Hamming distance <= --max-dist) average-hash match in the train split of
data/subset_split.csv. Run after resize_images.py has finished.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import preflight_files  # noqa: E402
from PIL import Image  # noqa: E402


def ahash(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Average hash as a flat bool array of hash_size**2 bits."""
    small = img.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float32)
    return (arr > arr.mean()).ravel()


def hamming_min(query: np.ndarray, ref: np.ndarray, chunk: int = 64) -> np.ndarray:
    """For each query hash (Q, B) the minimum Hamming distance to any ref hash (R, B)."""
    out = np.empty(len(query), dtype=np.int32)
    for s in range(0, len(query), chunk):
        q = query[s : s + chunk]
        out[s : s + chunk] = (q[:, None, :] != ref[None, :, :]).sum(2).min(1)
    return out


def hash_files(files: list[str], image_dir: Path) -> np.ndarray:
    hashes = []
    for f in files:
        with Image.open(image_dir / f) as im:
            hashes.append(ahash(im))
    return np.stack(hashes) if hashes else np.zeros((0, 64), dtype=bool)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=Path("data/subset_split.csv"))
    p.add_argument("--image-dir", type=Path, default=Path("data/images_train_384"))
    p.add_argument("--max-dist", type=int, default=4)
    args = p.parse_args()
    df = pd.read_csv(args.csv, usecols=["Filename", "split"])
    preflight_files(df["Filename"].tolist(), args.image_dir, "subset images")
    hashes = {s: hash_files(df[df["split"] == s]["Filename"].tolist(), args.image_dir)
              for s in ("train", "val", "holdout")}
    for s in ("val", "holdout"):
        if len(hashes[s]) == 0:
            continue
        d = hamming_min(hashes[s], hashes["train"])
        print(f"{s} vs train: n={len(d)} exact(dist 0)={(d == 0).sum()} "
              f"near(dist<={args.max_dist})={(d <= args.max_dist).sum()}")


if __name__ == "__main__":
    main()
