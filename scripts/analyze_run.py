"""Analyse a finished run on train-sample, val, holdout (labelled) and test (unlabelled).

Usage: python scripts/analyze_run.py <project_dir> <run_name> [auto|cuda|cpu]
Caches probabilities to <run>/analysis_probs.npz so re-runs are fast.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

proj = Path(sys.argv[1]).resolve()
run = proj / "runs" / sys.argv[2]
sys.path.insert(0, str(proj / "scripts"))

from thresholds import micro_prf, predict  # noqa: E402


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    import torch
    from device import resolve_device
    from engine import build_model
    from predict import load_checkpoint, predict_probs

    ckpt = load_checkpoint(run / "best.pt")
    cols = list(ckpt["class_ids"])
    split = pd.read_csv(proj / "data" / "subset_split.csv")
    full = pd.read_csv(proj / "train_onehot.csv")
    rng = np.random.default_rng(0)
    tr = split[split.split == "train"]
    tr = tr.iloc[rng.choice(len(tr), 1500, replace=False)]
    sets = {"train(sample)": tr, "val": split[split.split == "val"], "holdout": split[split.split == "holdout"]}
    test_files = sorted(p.name for p in (proj / "data/images_test_384").iterdir())

    cache = run / "analysis_probs.npz"
    if cache.exists():
        P = dict(np.load(cache))
    else:
        dev = resolve_device(sys.argv[3] if len(sys.argv) > 3 else "auto")
        model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
        model.load_state_dict(ckpt["model_state"])
        P = {}
        for name, df in sets.items():
            P[name] = predict_probs(model, list(df.Filename), proj / "data/images_train_384", ckpt["img_size"], dev,
                                    False, 32, 2)
        P["test"] = predict_probs(model, test_files, proj / "data/images_test_384", ckpt["img_size"], dev,
                                  False, 32, 2)
        np.savez_compressed(cache, **P)
        del model
        torch.cuda.empty_cache()

    thr_final = np.asarray(ckpt["thresholds"])
    print(f"checkpoint epoch {ckpt.get('epoch')}, threshold_mode={ckpt.get('threshold_mode')}, "
          f"global thr={ckpt.get('threshold')}")
    print(f"final_eval: {ckpt.get('final_eval')}\n")

    train_freq = full[cols].sum().to_numpy()
    sub_train_cnt = split[split.split == "train"][cols].sum().to_numpy()
    buckets = [(0, 20), (20, 50), (50, 100), (100, 500), (500, 10**6)]

    print("== Labelled sets (final thresholds) ==")
    for name, df in sets.items():
        y = df[cols].to_numpy()
        pr = P[name]
        p, r, f = micro_prf(pr, y, thr_final)
        pred = predict(pr, thr_final)
        k = y.sum(1)
        single, multi = k == 1, k > 1
        ps, rs, _ = micro_prf(pr[single], y[single], thr_final)
        pm, rm, _ = micro_prf(pr[multi], y[multi], thr_final)
        exact = (pred == y).all(1).mean()
        print(f"{name:14s} n={len(df):5d} micro-F1={f:.3f} P={p:.3f} R={r:.3f} exact={exact:.3f} "
              f"true lab/img={k.mean():.2f} pred lab/img={pred.sum(1).mean():.2f} "
              f"| single-label F1={f1(ps, rs):.3f} multi-label F1={f1(pm, rm):.3f}")
        # by how many training images the class had in the subset
        parts = []
        for lo, hi in buckets:
            m = (sub_train_cnt >= lo) & (sub_train_cnt < hi)
            tp = (pred[:, m] & y[:, m].astype(bool)).sum()
            fp = (pred[:, m] & ~y[:, m].astype(bool)).sum()
            fn = (~pred[:, m] & y[:, m].astype(bool)).sum()
            share = y[:, m].sum() / max(y.sum(), 1)
            parts.append(f"[{lo}-{hi if hi < 10**6 else 'inf'}) F1={2*tp/max(2*tp+fp+fn,1):.2f} share={share:.2f}")
        print("   by subset-train count: " + "  ".join(parts))

    print("\n== Top frequent classes on holdout (where micro-F1 is decided) ==")
    names = dict(zip(cols, ckpt["class_names"], strict=True))
    yh = sets["holdout"][cols].to_numpy().astype(bool)
    ph = predict(P["holdout"], thr_final)
    order = np.argsort(-yh.sum(0))[:12]
    for j in order:
        tp = (ph[:, j] & yh[:, j]).sum()
        fp = (ph[:, j] & ~yh[:, j]).sum()
        fn = (~ph[:, j] & yh[:, j]).sum()
        print(f"  {names[cols[j]][:28]:28s} n={yh[:, j].sum():4d} subset-train={sub_train_cnt[j]:4d} "
              f"full-train={train_freq[j]:5d} P={tp/max(tp+fp,1):.2f} R={tp/max(tp+fn,1):.2f}")

    print("\n== Test set (no labels): prediction statistics vs labelled sets ==")
    full_prior = full[cols].mean().to_numpy()
    for name in ["val", "holdout", "test"]:
        pr = P[name]
        pred = predict(pr, thr_final)
        maxp = pr.max(1)
        fallback = (~(pr >= thr_final).any(1)).mean()
        corr = np.corrcoef(pred.mean(0), full_prior)[0, 1]
        print(f"{name:8s} pred lab/img={pred.sum(1).mean():.2f} top-1-fallback share={fallback:.2f} "
              f"mean max-prob={maxp.mean():.3f} median={np.median(maxp):.3f} "
              f"corr(pred class freq, full-data prior)={corr:.3f} classes predicted={(pred.sum(0) > 0).sum()}")


if __name__ == "__main__":
    main()
