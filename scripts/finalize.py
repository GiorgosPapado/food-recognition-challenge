"""Decide thresholds for a finished (or stopped) run on the holdout.

Runs the same step train.py runs at the end: predict the holdout with the
checkpoint, tune on one random half, score global-only vs per-class on the
other half, then write thresholds.json, final_eval.json and update the
checkpoint (threshold_mode, thresholds, final_eval).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from common import preflight_files  # noqa: E402
from device import resolve_device  # noqa: E402
from engine import build_model, load_class_names  # noqa: E402
from final_eval import run_final  # noqa: E402
from food_data import take  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="run folder, e.g. runs/convnext_asl_v1")
    p.add_argument("--checkpoint", default="best.pt", help="file name inside --run (default best.pt)")
    p.add_argument("--csv", type=Path, default=Path("data/subset_split.csv"))
    p.add_argument("--categories-csv", type=Path, default=Path("categories_new.csv"))
    p.add_argument("--image-dir", type=Path, default=Path("data/images_train_384"))
    p.add_argument("--min-val-pos", type=int, default=None, help="default: run's config.json, else 8")
    p.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=None,
                   help="default: run's config.json, else off")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=None, help="default: the checkpoint's seed")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--allow-val", action="store_true",
                   help="if the CSV has no holdout rows, tune on val (biased)")
    p.add_argument("--limit", type=int, default=None, help="first N rows per split (smoke test)")
    return p.parse_args(argv)


def run_config(run: Path) -> dict:
    cfg = run / "config.json"
    return json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    ckpt_path = args.run / args.checkpoint
    if not ckpt_path.is_file():
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    df = pd.read_csv(args.csv)
    label_cols = list(ckpt["class_ids"])
    frames = {s: take(df, s, args.limit) for s in ("val", "holdout")}
    if not len(frames["holdout"]) and not args.allow_val:
        raise SystemExit("No holdout rows in the CSV. Re-run make_subset.py, or pass --allow-val.")
    used = frames["holdout"] if len(frames["holdout"]) else frames["val"]
    preflight_files(used["Filename"].tolist(), args.image_dir, "finalize images")
    cfg = run_config(args.run)
    min_pos = args.min_val_pos if args.min_val_pos is not None else cfg.get("min_val_pos", 8)
    chl = args.channels_last if args.channels_last is not None else bool(cfg.get("channels_last", False))
    run_args = SimpleNamespace(
        image_dir=args.image_dir, img_size=ckpt["img_size"], batch_size=args.batch_size,
        workers=args.workers, seed=ckpt["seed"] if args.seed is None else args.seed,
        channels_last=chl, min_val_pos=min_pos)
    device = resolve_device(args.device)
    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
    classes = (label_cols, load_class_names(args.categories_csv, label_cols))
    run_final(model, ckpt_path, frames, classes, run_args, device, allow_val=args.allow_val)


if __name__ == "__main__":
    main()
