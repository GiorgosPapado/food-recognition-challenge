"""Resize every image to one fixed square size (default 384x384).

Plain LANCZOS resize: no crop, no padding, upscaling allowed for small images
(nearly all images are square, so distortion is negligible). EXIF orientation
is applied, images are converted to RGB and saved as JPEG quality 95 under the
same filename. Existing outputs are skipped, so the script is resumable.
Output folders default to ``data/images_{train,test}_<size>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
from functools import partial  # noqa: E402
from multiprocessing import Pool  # noqa: E402

from preprocess import load_rgb  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resize_one(src: Path, dst_dir: Path, size: int) -> str:
    """Resize one image. Returns 'done', 'skipped' or 'error: ...'."""
    dst = dst_dir / src.name
    if dst.exists():
        return "skipped"
    try:
        img = load_rgb(src, size)
        tmp = dst.with_suffix(".tmp")
        img.save(tmp, format="JPEG", quality=95)
        tmp.replace(dst)  # atomic: a partial file is never mistaken for done
        return "done"
    except Exception as exc:  # noqa: BLE001 - report and continue
        return f"error: {src.name}: {exc}"


def process_dir(src_dir: Path, dst_dir: Path, size: int, workers: int, limit: int | None) -> None:
    if not src_dir.is_dir():
        print(f"WARNING: source folder not found, skipping: {src_dir}", file=sys.stderr)
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in EXTS)
    if limit is not None:
        files = files[:limit]
    fn = partial(resize_one, dst_dir=dst_dir, size=size)
    counts = {"done": 0, "skipped": 0, "error": 0}
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(fn, files, chunksize=16), 1):
            if res.startswith("error"):
                counts["error"] += 1
                print(res, file=sys.stderr)
            else:
                counts[res] += 1
            if i % 2000 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    print(
        f"{src_dir} -> {dst_dir}: total={len(files)} resized={counts['done']} "
        f"skipped={counts['skipped']} errors={counts['error']}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--train-in", type=Path, default=Path("images_train"))
    p.add_argument("--test-in", type=Path, default=Path("images_test"))
    p.add_argument("--train-out", type=Path, default=None, help="default data/images_train_<size>")
    p.add_argument("--test-out", type=Path, default=None, help="default data/images_test_<size>")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="only first N files per folder (testing)")
    args = p.parse_args()
    train_out = args.train_out or Path(f"data/images_train_{args.size}")
    test_out = args.test_out or Path(f"data/images_test_{args.size}")
    process_dir(args.train_in, train_out, args.size, args.workers, args.limit)
    process_dir(args.test_in, test_out, args.size, args.workers, args.limit)


if __name__ == "__main__":
    main()
