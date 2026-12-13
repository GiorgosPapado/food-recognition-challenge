"""Final threshold decision on the holdout (shared by train.py and finalize.py).

The checkpoint predicts the natural-distribution holdout; the holdout is split
50/50 (seeded). Thresholds are tuned on one half (global, then per-class) and
scored on the other. Per-class thresholds are stored only if they beat
global-only on the report half (``threshold_mode``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from asl import AsymmetricLoss  # noqa: E402
from common import atomic_torch_save, atomic_write_text  # noqa: E402
from engine import evaluate  # noqa: E402
from food_data import make_loader  # noqa: E402
from thresholds import final_thresholds  # noqa: E402


def write_final(run_dir: Path, ckpt_name: str, ckpt: dict, res: dict, classes: tuple[list, list],
                source: str) -> dict:
    """Write thresholds.json / final_eval.json and update the checkpoint with the decision."""
    label_cols, class_names = classes
    scores = {k: float(res[k]) for k in ("tune_f1_global", "report_f1_global", "report_f1_per_class")}
    info = {"threshold_mode": res["threshold_mode"], "global_threshold": float(res["global_threshold"]),
            "source": source, "checkpoint": ckpt_name, "n_tune": res["n_tune"],
            "n_report": res["n_report"], **scores}
    thr = [float(t) for t in res["thresholds"]]
    rows = [{"class_id": c, "name": nm, "threshold": t, "n_tune_pos": int(n), "used_global": bool(u)}
            for c, nm, t, n, u in zip(label_cols, class_names, thr, res["n_pos"], res["used_global"],
                                      strict=True)]
    ckpt.update({"threshold": info["global_threshold"], "thresholds": thr,
                 "threshold_mode": info["threshold_mode"], "final_eval": info})
    atomic_torch_save(ckpt, run_dir / ckpt_name)  # checkpoint first, then the JSON files
    suffix = "" if ckpt_name == "best.pt" else f"_{Path(ckpt_name).stem}"  # keep best.pt's files intact
    atomic_write_text(run_dir / f"thresholds{suffix}.json",
                      json.dumps({**info, "classes": rows}, indent=1, ensure_ascii=False))
    atomic_write_text(run_dir / f"final_eval{suffix}.json", json.dumps(info, indent=1))
    print(f"final thresholds ({source}): mode={info['threshold_mode']} report-half micro-F1 "
          f"global {scores['report_f1_global']:.4f} vs per-class {scores['report_f1_per_class']:.4f}")
    return info


def run_final(model: torch.nn.Module, ckpt_path: Path, frames: dict[str, pd.DataFrame],
              classes: tuple[list, list], args, device: torch.device, allow_val: bool = True) -> dict:
    """Load ``ckpt_path`` into ``model``, predict the holdout, decide and write thresholds.

    ``frames`` has the ``holdout`` and ``val`` dataframes. ``args`` needs image_dir, img_size,
    batch_size, workers, seed, channels_last, min_val_pos.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    ho = frames["holdout"]
    if len(ho):
        df, source = ho, "holdout"
    elif allow_val:
        print("WARNING: NO HOLDOUT rows in the CSV (re-run make_subset.py). Tuning thresholds on val, "
              "which is class-balanced and was used for epoch selection: they WILL be biased.",
              file=sys.stderr)
        df, source = frames["val"], "val (biased fallback)"
    else:
        raise SystemExit("No holdout rows in the CSV. Re-run make_subset.py, or pass --allow-val.")
    loader = make_loader(df, classes[0], args, None, False)
    _, probs, ys = evaluate(model, loader, AsymmetricLoss(), device, args.channels_last)
    res = final_thresholds(probs, ys, args.min_val_pos, args.seed)
    return write_final(ckpt_path.parent, ckpt_path.name, ckpt, res, classes, source)
