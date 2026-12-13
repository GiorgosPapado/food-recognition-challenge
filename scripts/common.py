"""Small shared helpers: pre-flight file checks and file hashing."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path


def preflight_files(filenames: Sequence[str], image_dir: Path, what: str = "images") -> None:
    """Exit with an actionable message on duplicate or missing image files."""
    names = list(filenames)
    dups = len(names) - len(set(names))
    if dups:
        raise SystemExit(f"{what}: {dups} duplicate filenames in the CSV; fix {what} list first.")
    missing = [n for n in names if not (image_dir / n).is_file()]
    if missing:
        raise SystemExit(
            f"{what}: {len(missing)} of {len(names)} files missing in {image_dir} "
            f"(e.g. {missing[:3]}). Run scripts/resize_images.py (it may still be running)."
        )


def atomic_torch_save(obj: object, path: Path) -> None:
    """Save to ``<path>.tmp``, flush + fsync, then os.replace: an interruption keeps the old file."""
    import torch  # local: keeps this module light

    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Same guarantee for text files (JSON)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
