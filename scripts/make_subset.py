"""Select a class-balanced subset and make a stratified train/val split.

Subset selection (soft cap)
---------------------------
The user wants: multi-label images as the core, every one of the 498 classes
present, at most ``--per-class`` (50) images per class. A strict cap is
impossible because labels co-occur (e.g. water appears next to almost
everything), so the cap is a *soft target*:

1. Take the multi-label pool (images with more than 1 label) and order it by the
   rarest label of each image (global frequency, rarest first; ties broken
   randomly with ``--seed``).
2. Walk the pool in that order; accept an image if at least one of its classes
   is still below the target, and then increment the counts of *all* its
   classes. Accepted images can therefore push other classes above the target
   (the overshoot is reported).
3. For classes still below the target, fill from the single-label images of
   that class (random, seeded) up to the target. Every class has at least 12
   images, so every class ends up present.

Split
-----
Multi-label iterative stratification (Sechidis et al., 2011), implemented inline
in numpy. Output: ``data/subset_split.csv`` with ``Filename``, ``split``
(train/val) and the label columns.

Boost (optional)
----------------
``--boost-min-total N`` (default 0 = off) and ``--boost-extra K`` add images for the
dominant classes (>= N images in the full CSV) that the soft cap starves. The pool is every image
in no split (not train/val/holdout); it is shuffled (seeded, own RNG stream) and an image is added
while it has a dominant class with fewer than K added images. The added images are split 80/20
(iterative stratification) and appended after the unchanged base rows; the holdout is never touched.
Use ``--out data/subset_split_boost.csv`` to keep the default CSV intact.

Strategy ``alt`` (``--strategy alt``)
-------------------------------------
Alternative training set: (a) ALL multi-label images, (b) ALL images containing any of the
``--alt-rare-classes`` (250) smallest classes by full-data count (ties broken by class id), (c) a random
``--alt-single-frac`` (40%) of the remaining single-label images. The holdout rows are read from
``--holdout-from`` (data/subset_split.csv) and excluded from every rule, so the holdout is identical across
sets. Train/val is an 80/20 iterative stratification. Output default: data/subset_split_alt.csv.

Holdout
-------
``--holdout-size`` (3000) images are drawn at random (separate seeded RNG
stream, so the train/val split is unchanged) from the images NOT in the
subset and marked ``split=holdout``. The subset is class-balanced, so its
class prior differs from the real one; the holdout has the natural prior and
is used only after training to tune and report thresholds. Never trained on.

Known limitation: no groups (trap, device, season, ...) exist in this data, so
the split is image-level and near-duplicate images are NOT checked; near
duplicates across train and val would make validation scores optimistic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def select_subset(y: np.ndarray, per_class: int, rng: np.random.Generator) -> np.ndarray:
    """Return a boolean mask of the selected rows of the label matrix ``y``."""
    n, n_cls = y.shape
    freq = y.sum(0)
    n_lab = y.sum(1)
    selected = np.zeros(n, dtype=bool)
    counts = np.zeros(n_cls, dtype=np.int64)

    multi_idx = np.flatnonzero(n_lab > 1)
    rarest = np.array([freq[y[i] == 1].min() for i in multi_idx])
    tie = rng.random(len(multi_idx))
    order = multi_idx[np.lexsort((tie, rarest))]  # primary key: rarest, then random
    for i in order:
        labels = np.flatnonzero(y[i])
        if (counts[labels] < per_class).any():
            selected[i] = True
            counts[labels] += 1

    single = n_lab == 1
    single_cls = y.argmax(1)
    for c in np.flatnonzero(counts < per_class):
        cand = np.flatnonzero(single & (single_cls == c) & ~selected)
        take = min(per_class - counts[c], len(cand))
        if take > 0:
            chosen = rng.choice(cand, size=take, replace=False)
            selected[chosen] = True
            counts[c] += take
    return selected


def iterative_stratify(
    y: np.ndarray, val_frac: float, rng: np.random.Generator
) -> np.ndarray:
    """Iterative stratification into two folds. Returns 0 (train) / 1 (val) per row."""
    n, _ = y.shape
    fracs = np.array([1.0 - val_frac, val_frac])
    desired_total = fracs * n
    desired = fracs[:, None] * y.sum(0)[None, :]  # (2, n_cls) desired label counts
    assign = np.full(n, -1, dtype=np.int8)
    remaining = y.astype(bool).copy()  # unassigned examples' labels

    while (assign < 0).any():
        left = np.flatnonzero(assign < 0)
        per_label = remaining[left].sum(0)
        if per_label.max() == 0:  # unlabeled leftovers: fill by desired size
            for i in left:
                f = int(np.argmax(desired_total + rng.random(2) * 1e-9))
                assign[i] = f
                desired_total[f] -= 1
            break
        cand = np.where(per_label > 0, per_label, np.iinfo(np.int64).max)
        mins = np.flatnonzero(cand == cand.min())
        lab = int(rng.choice(mins))
        rows = left[remaining[left, lab]]
        for i in rng.permutation(rows):
            d = desired[:, lab]
            best = np.flatnonzero(d == d.max())
            if len(best) > 1:
                dt = desired_total[best]
                best = best[dt == dt.max()]
            f = int(rng.choice(best))
            assign[i] = f
            desired[f, np.flatnonzero(y[i])] -= 1
            desired_total[f] -= 1
            remaining[i] = False
    return assign


def draw_holdout(selected: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Random (seeded) row indices from the images NOT in the subset (natural distribution).

    Never used for training. The pool excludes the subset, so it is the natural
    distribution minus the (rare-heavy) subset images.
    """
    pool = np.flatnonzero(~selected)
    return np.sort(rng.choice(pool, size=min(size, len(pool)), replace=False))


def select_boost(y: np.ndarray, pool: np.ndarray, dominant: np.ndarray, extra: int,
                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Greedy boost of dominant classes from ``pool`` (row indices not used anywhere else).

    The pool is shuffled (seeded); an image is added if it has at least one dominant class whose
    added count is still below ``extra``; counts of all its dominant classes are updated.
    Returns (chosen row indices in pick order, added count per class (C,)).
    """
    added = np.zeros(y.shape[1], dtype=np.int64)
    chosen = []
    dom_mask = np.zeros(y.shape[1], dtype=bool)
    dom_mask[dominant] = True
    for i in rng.permutation(pool):
        labs = np.flatnonzero(y[i].astype(bool) & dom_mask)
        if len(labs) and (added[labs] < extra).any():
            chosen.append(i)
            added[labs] += 1
        if (added[dominant] >= extra).all():
            break
    return np.array(chosen, dtype=np.int64), added


def build_boost(df: pd.DataFrame, label_cols: list[str], used: np.ndarray, args) -> pd.DataFrame:
    """Rows for the boost images (split = train/val, 80/20 iterative stratification)."""
    y = df[label_cols].to_numpy(dtype=np.int8)
    dominant = np.flatnonzero(y.sum(0) >= args.boost_min_total)
    rng = np.random.default_rng([args.seed, 2])  # own stream: base subset/split/holdout unaffected
    pool = np.flatnonzero(~used)
    chosen, added = select_boost(y, pool, dominant, args.boost_extra, rng)
    short = [(label_cols[c], int(args.boost_extra - added[c]))
             for c in dominant if added[c] < args.boost_extra]
    print(f"boost: {len(dominant)} dominant classes (>= {args.boost_min_total} images), pool {len(pool)}, "
          f"added {len(chosen)}; unmet classes (shortfall): {short if short else 'none'}")
    extra_df = df.iloc[chosen].reset_index(drop=True)
    assign = iterative_stratify(extra_df[label_cols].to_numpy(dtype=np.int8), args.val_frac, rng)
    extra_df.insert(1, "split", np.where(assign == 1, "val", "train"))
    return extra_df


def report_boost(base: pd.DataFrame, added: pd.DataFrame, hold: pd.DataFrame, label_cols: list[str],
                 args) -> None:
    ya = added[label_cols].to_numpy()
    yb = base[label_cols].to_numpy()
    print(f"added {len(added)} images: labels/img {ya.sum(1).mean():.2f}, multi-label share "
          f"{(ya.sum(1) > 1).mean():.3f}; added train {(added['split'] == 'train').sum()}, "
          f"val {(added['split'] == 'val').sum()}")
    dom = np.flatnonzero(_full_freq(args, label_cols) >= args.boost_min_total)
    names = _names(args.categories_csv, label_cols)
    before, after = yb.sum(0), yb.sum(0) + ya.sum(0)
    for c in dom:
        print(f"  class {label_cols[c]:>3} {names[c][:28]:<28} {before[c]:>4} -> {after[c]:>4}")
    print(f"dominant-class count min {before[dom].min()} -> {after[dom].min()}, "
          f"median {np.median(before[dom]):.0f} -> {np.median(after[dom]):.0f}")
    both = pd.concat([base, added])
    nt, nv = (both["split"] == "train").sum(), (both["split"] == "val").sum()
    print(f"new train {nt}, val {nv} (val share {nv / (nt + nv):.3f}), holdout {len(hold)}")
    overlap = set(hold["Filename"]) & set(both["Filename"])
    print(f"holdout disjoint from train/val: {not overlap} ({len(overlap)} overlaps); holdout rows unchanged")


def _full_freq(args, label_cols: list[str]) -> np.ndarray:
    return pd.read_csv(args.labels_csv, usecols=label_cols).to_numpy().sum(0)


def _names(path: Path, label_cols: list[str]) -> list[str]:
    if not path.is_file():
        return [""] * len(label_cols)
    cat = pd.read_csv(path)
    m = dict(zip(cat["ID"].astype(str), cat["name"].astype(str), strict=False))
    return [m.get(c, "") for c in label_cols]


def report_holdout(sub: pd.DataFrame, hold: pd.DataFrame, label_cols: list[str]) -> None:
    yv = sub[sub["split"] == "val"][label_cols].to_numpy()
    yh = hold[label_cols].to_numpy()
    print(f"holdout: {len(yh)} images, labels/img {yh.sum(1).mean():.3f} (val {yv.sum(1).mean():.3f}), "
          f"multi share {(yh.sum(1) > 1).mean():.3f} (val {(yv.sum(1) > 1).mean():.3f})")
    hc = yh.sum(0)
    print(f"holdout per-class positives min/median/max: {hc.min()}/{np.median(hc):.0f}/{hc.max()}; "
          f"classes with <3 holdout positives: {(hc < 3).sum()}, with 0: {(hc == 0).sum()}")
    print(f"corr(per-class freq) holdout vs val: {np.corrcoef(yh.mean(0), yv.mean(0))[0, 1]:.4f} "
          "(expected to differ: holdout is the natural class prior)")


def report(df: pd.DataFrame, label_cols: list[str], per_class: int) -> None:
    y = df[label_cols].to_numpy()
    counts = y.sum(0)
    multi = (y.sum(1) > 1).mean()
    print(f"subset size: {len(df)}  multi-label share: {multi:.3f}")
    print(f"per-class count min/median/max: {counts.min()}/{np.median(counts):.0f}/{counts.max()}")
    over = counts - per_class
    print(f"classes exceeding {per_class}: {(over > 0).sum()}")
    top = np.argsort(-over)[:10]
    print("top 10 overshoots (class: count):", ", ".join(f"{label_cols[c]}: {counts[c]}" for c in top))

    is_val = (df["split"] == "val").to_numpy()
    ytr, yva = y[~is_val], y[is_val]
    print(f"train: {len(ytr)}  val: {len(yva)} ({len(yva) / len(df):.3f})")
    eligible = counts >= 2
    missing_val = int(((yva.sum(0) == 0) & eligible).sum())
    missing_tr = int(((ytr.sum(0) == 0) & eligible).sum())
    print(f"classes (>=2 imgs) missing from val: {missing_val}, from train: {missing_tr}")
    ptr, pva = ytr.mean(0), yva.mean(0)
    corr = np.corrcoef(ptr, pva)[0, 1]
    print(
        f"label dist similarity: corr(per-class freq)={corr:.4f}  "
        f"mean|diff|={np.abs(ptr - pva).mean():.5f}  "
        f"labels/img train={ytr.sum(1).mean():.3f} val={yva.sum(1).mean():.3f}  "
        f"multi share train={(ytr.sum(1) > 1).mean():.3f} val={(yva.sum(1) > 1).mean():.3f}"
    )


def rare_class_cut(freq: np.ndarray, n_rare: int) -> tuple[np.ndarray, int, int, int]:
    """The ``n_rare`` smallest classes by full count (ties broken by class id).

    Returns (class indices, count at the cut, classes with that count, how many of those are included).
    """
    order = np.lexsort((np.arange(len(freq)), freq))
    rare = np.sort(order[:n_rare])
    cut = int(freq[order[n_rare - 1]])
    return rare, cut, int((freq == cut).sum()), int((freq[rare] == cut).sum())


def select_alt(y: np.ndarray, rare: np.ndarray, in_hold: np.ndarray, single_frac: float,
               rng: np.random.Generator) -> tuple[np.ndarray, dict[str, int]]:
    """Rules (a) multi-label, (b) any rare class, (c) random fraction of the other single-label images.

    Holdout rows are excluded from every rule. Returns (selected mask, stats incl. exclusions per rule).
    """
    n_lab = y.sum(1)
    rule_a = n_lab > 1
    rule_b = (y[:, rare] > 0).any(1) & ~rule_a
    rest = ~rule_a & ~rule_b  # single-label images of non-rare classes
    eligible = np.flatnonzero(rest & ~in_hold)
    pick = rng.choice(eligible, size=round(single_frac * len(eligible)), replace=False)
    rule_c = np.zeros(len(y), dtype=bool)
    rule_c[pick] = True
    sel = (rule_a | rule_b) & ~in_hold | rule_c
    stats = {
        "a_total": int(rule_a.sum()), "a_excluded": int((rule_a & in_hold).sum()),
        "b_total": int(rule_b.sum()), "b_excluded": int((rule_b & in_hold).sum()),
        "c_candidates": int(rest.sum()), "c_excluded": int((rest & in_hold).sum()),
        "c_eligible": len(eligible), "c_picked": len(pick),
    }
    return sel, stats


def run_alt(df: pd.DataFrame, label_cols: list[str], args) -> None:
    """Strategy 'alt': multi-label + rare-class + random single-label images, same holdout rows."""
    if not args.holdout_from.is_file():
        raise SystemExit(f"--holdout-from {args.holdout_from} not found: run the default strategy first.")
    src = pd.read_csv(args.holdout_from)
    hold = src[src["split"] == "holdout"].reset_index(drop=True)
    in_hold = df["Filename"].isin(set(hold["Filename"])).to_numpy()
    if int(in_hold.sum()) != len(hold):
        raise SystemExit("Some holdout filenames are not in the labels CSV.")
    y = df[label_cols].to_numpy(dtype=np.int8)
    rare, cut, n_at_cut, n_in = rare_class_cut(y.sum(0), args.alt_rare_classes)
    rng = np.random.default_rng([args.seed, 3])
    sel, st = select_alt(y, rare, in_hold, args.alt_single_frac, rng)
    sub = df[sel].reset_index(drop=True)
    assign = iterative_stratify(sub[label_cols].to_numpy(dtype=np.int8), args.val_frac, rng)
    sub.insert(1, "split", np.where(assign == 1, "val", "train"))
    out = pd.concat([sub, hold[sub.columns]], ignore_index=True)
    assert not set(sub["Filename"]) & set(hold["Filename"]), "holdout leaked into train/val"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} (train+val {len(sub)}, holdout {len(hold)})")
    print(f"rare classes: {len(rare)} smallest by full count; the cut lands on count {cut} "
          f"({n_in} of the {n_at_cut} classes with that count included, ties broken by class id)")
    print(f"rule (a) multi-label: {st['a_total']} images, {st['a_excluded']} excluded (in holdout)")
    print(f"rule (b) rare-class single-label: {st['b_total']} images, "
          f"{st['b_excluded']} excluded (in holdout)")
    print(f"rule (c) random {args.alt_single_frac:.0%} of other single-label: "
          f"{st['c_candidates']} candidates, {st['c_excluded']} in holdout, "
          f"eligible {st['c_eligible']}, picked {st['c_picked']}")
    report(sub, label_cols, args.per_class)
    report_holdout(sub, hold, label_cols)
    print("holdout rows identical to --holdout-from; disjoint from train/val: True")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels-csv", type=Path, default=Path("train_onehot.csv"))
    p.add_argument("--out", type=Path, default=None,
                   help="default data/subset_split.csv (data/subset_split_alt.csv for --strategy alt)")
    p.add_argument("--per-class", type=int, default=50)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-size", type=int, default=3000,
                   help="natural-distribution holdout drawn from images NOT in the subset")
    p.add_argument("--boost-min-total", type=int, default=0,
                   help="0 = off. Classes with >= this many images in the full CSV are boosted")
    p.add_argument("--boost-extra", type=int, default=300,
                   help="images added per boosted class (from images in no split), split 80/20")
    p.add_argument("--categories-csv", type=Path, default=Path("categories_new.csv"))
    p.add_argument("--strategy", choices=["default", "alt"], default="default")
    p.add_argument("--alt-rare-classes", type=int, default=250,
                   help="alt: include ALL images of the N smallest classes (full-data count)")
    p.add_argument("--alt-single-frac", type=float, default=0.4,
                   help="alt: fraction of the remaining single-label images added at random")
    p.add_argument("--holdout-from", type=Path, default=Path("data/subset_split.csv"),
                   help="alt: take the holdout rows from this CSV (keeps the holdout comparable)")
    args = p.parse_args()
    if args.out is None:
        args.out = Path("data/subset_split_alt.csv" if args.strategy == "alt" else "data/subset_split.csv")
    if args.strategy == "alt" and args.out.resolve() == args.holdout_from.resolve():
        raise SystemExit("--out must differ from --holdout-from (it would overwrite the holdout source).")

    df = pd.read_csv(args.labels_csv)
    label_cols = [c for c in df.columns if c != "Filename"]
    if args.strategy == "alt":
        run_alt(df, label_cols, args)
        return
    y = df[label_cols].to_numpy(dtype=np.int8)
    rng = np.random.default_rng(args.seed)

    sel = select_subset(y, args.per_class, rng)
    sub = df[sel].reset_index(drop=True)
    assign = iterative_stratify(sub[label_cols].to_numpy(dtype=np.int8), args.val_frac, rng)
    sub.insert(1, "split", np.where(assign == 1, "val", "train"))

    # separate RNG stream: the train/val split above is unaffected by the holdout draw
    hold_idx = draw_holdout(sel, args.holdout_size, np.random.default_rng([args.seed, 1]))
    hold = df.iloc[hold_idx].reset_index(drop=True)
    hold.insert(1, "split", "holdout")
    out = pd.concat([sub, hold], ignore_index=True)
    boosted = None
    if args.boost_min_total > 0:
        used = sel.copy()
        used[hold_idx] = True
        boosted = build_boost(df, label_cols, used, args)
        base_rows = out.copy()
        out = pd.concat([out, boosted], ignore_index=True)  # base rows stay an unchanged prefix
        assert out.iloc[: len(base_rows)].equals(base_rows), "base rows changed by the boost"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} (train+val {len(sub)}, holdout {len(hold)})")
    report(sub, label_cols, args.per_class)
    report_holdout(sub, hold, label_cols)
    if boosted is not None:
        report_boost(sub, boosted, hold, label_cols, args)


if __name__ == "__main__":
    main()
