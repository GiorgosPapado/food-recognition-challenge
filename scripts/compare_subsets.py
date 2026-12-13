"""Compare training-set candidates (split CSVs from make_subset.py) side by side.

For each CSV: size, labels/img, multi-label share, classes present, per-class counts and train-count
buckets for train / val / holdout, correlation of the class counts with the full-data prior, an
epoch-time ESTIMATE and the holdout-overlap check. Also prints the most common classes and writes a
per-class CSV (data/subset_comparison.csv) for Excel.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from make_subset import rare_class_cut  # noqa: E402

SPLITS = ("train", "val", "holdout")
BUCKETS = (("<20", 0, 20), ("20-50", 20, 50), ("50-100", 50, 100), ("100-500", 100, 500),
           ("500+", 500, 10**9))
TRAIN_IPS, VAL_IPS = 6.0, 18.0  # images/s measured at the current 20 W GPU cap


def split_stats(y: np.ndarray, full: np.ndarray) -> dict:
    counts = y.sum(0)
    n_lab = y.sum(1)
    corr = float(np.corrcoef(counts, full)[0, 1]) if len(y) and counts.std() > 0 else float("nan")
    return {
        "images": len(y), "labels/img": n_lab.mean() if len(y) else 0.0,
        "multi share": (n_lab > 1).mean() if len(y) else 0.0,
        "classes present": int((counts > 0).sum()),
        "per-class min": int(counts.min()), "per-class median": float(np.median(counts)),
        "per-class max": int(counts.max()), "corr(count, full prior)": corr,
    }


def bucket_counts(train_counts: np.ndarray) -> dict[str, int]:
    return {f"classes {name} train imgs": int(((train_counts >= lo) & (train_counts < hi)).sum())
            for name, lo, hi in BUCKETS}


def print_set(name: str, df: pd.DataFrame, cols: list[str], full: np.ndarray) -> dict:
    parts = {s: df[df["split"] == s][cols].to_numpy(dtype=np.int64) for s in SPLITS}
    stats = {s: split_stats(parts[s], full) for s in SPLITS}
    table = pd.DataFrame(stats)
    print(f"\n=== {name} ===")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(pd.Series(bucket_counts(parts["train"].sum(0))).to_string())
    n_tr, n_va = stats["train"]["images"], stats["val"]["images"]
    minutes = (n_tr / TRAIN_IPS + n_va / VAL_IPS) / 60
    print(f"estimated epoch time: {minutes:.0f} min (ESTIMATE: train {n_tr}/{TRAIN_IPS:g} img/s + "
          f"val {n_va}/{VAL_IPS:g} img/s, at the current 20 W GPU cap)")
    tv = set(df[df["split"] != "holdout"]["Filename"])
    ov = tv & set(df[df["split"] == "holdout"]["Filename"])
    print(f"holdout overlap with train/val: {len(ov)} images ({'OK' if not ov else 'LEAK'}); "
          f"duplicate filenames: {int(df['Filename'].duplicated().sum())}")
    return {"counts": parts}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csvs", nargs="*", type=Path,
                   default=[Path("data/subset_split_boost.csv"), Path("data/subset_split_alt.csv")])
    p.add_argument("--labels-csv", type=Path, default=Path("train_onehot.csv"))
    p.add_argument("--categories-csv", type=Path, default=Path("categories_new.csv"))
    p.add_argument("--out", type=Path, default=Path("data/subset_comparison.csv"))
    p.add_argument("--rare-classes", type=int, default=250)
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()
    missing = [c for c in args.csvs if not c.is_file()]
    if missing:
        raise SystemExit(f"Split CSV(s) not found: {missing}. Run scripts/make_subset.py first.")

    full_df = pd.read_csv(args.labels_csv)
    cols = [c for c in full_df.columns if c != "Filename"]
    full = full_df[cols].to_numpy(dtype=np.int64).sum(0)
    cat = pd.read_csv(args.categories_csv)
    names = dict(zip(cat["ID"].astype(str), cat["name"].astype(str), strict=False))
    rare, cut, n_at_cut, n_in = rare_class_cut(full, args.rare_classes)
    print(f"{len(cols)} classes; {args.rare_classes} smallest: cut at full count {cut} "
          f"({n_in} of {n_at_cut} classes with that count included)")

    result = pd.DataFrame({"class_id": cols, "name": [names.get(c, "") for c in cols], "full_count": full,
                           f"rare{args.rare_classes}": np.isin(np.arange(len(cols)), rare)})
    holdouts = {}
    for path in args.csvs:
        df = pd.read_csv(path)
        out = print_set(path.stem, df, cols, full)
        for s in ("train", "val"):
            result[f"{s}_{path.stem}"] = out["counts"][s].sum(0)
        holdouts[path.stem] = set(df[df["split"] == "holdout"]["Filename"])
    same = len({frozenset(h) for h in holdouts.values()}) == 1
    print(f"\nholdout identical across all compared sets: {same}")

    top = result.sort_values("full_count", ascending=False).head(args.top)
    show = ["class_id", "name", "full_count"] + [f"train_{p.stem}" for p in args.csvs]
    print(f"\n{args.top} most common classes (train image counts per set):")
    print(top[show].to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
