"""Train a timm ConvNeXt with Asymmetric Loss for multi-label food classification.

Augmentation is rotation (random 90-degree k plus a small random angle) and
brightness/contrast jitter only; validation has none.

Epoch selection: micro-F1 at the best GLOBAL threshold on the val split.
After training, ``final_eval.run_final`` decides the thresholds on the
natural-distribution holdout (see that module).

Resume / init:
  --resume runs/<name>/last.pt   continue the SAME run (optimizer, scheduler, scaler, RNG, epoch,
                                 best F1 restored). Bit-exact only with --workers 0: persistent
                                 DataLoader workers are not re-created with their old RNG state, so with
                                 workers > 0 the continuation is only statistically equivalent.
  --init-from <best.pt|last.pt>  start a NEW run from those weights with a fresh optimizer/schedule
                                 (warmup 0.5 epoch; a lower --lr, e.g. 5e-5, is recommended).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from asl import AsymmetricLoss  # noqa: E402
from common import atomic_torch_save, atomic_write_text, preflight_files, sha256_file  # noqa: E402
from device import resolve_device  # noqa: E402
from engine import (  # noqa: E402
    amp_setup,
    build_model,
    cosine_with_warmup,
    evaluate,
    load_class_names,
    make_param_groups,
    train_epoch,
)
from final_eval import run_final  # noqa: E402
from food_data import make_loader, take  # noqa: E402
from preprocess import PREPROCESS_VERSION  # noqa: E402
from thresholds import best_global_threshold, micro_prf  # noqa: E402

FALLBACK_RULE = "top1_if_empty"
DEFAULT_MODEL = "convnext_tiny.fb_in22k_ft_in1k"
DEFAULT_IMG_SIZE = 384
REQUIRED_KEYS = ("model_state", "model_name", "img_size", "num_classes", "class_ids")
# kept from the CLI on --resume; model / img_size are compared with the checkpoint, not overwritten
RESUME_KEEP_CLI = {"resume", "device", "workers", "epochs", "init_from", "stop_after", "model", "img_size"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=None,
                   help=f"default {DEFAULT_MODEL} (on resume/init: the checkpoint's)")
    p.add_argument("--no-pretrained", action="store_true", help="random init (offline smoke tests)")
    p.add_argument("--csv", type=Path, default=Path("data/subset_split.csv"))
    p.add_argument("--categories-csv", type=Path, default=Path("categories_new.csv"))
    p.add_argument("--image-dir", type=Path, default=Path("data/images_train_384"))
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    p.add_argument("--run-name", default=None)
    p.add_argument("--img-size", type=int, default=None,
                   help="default 384 (on resume/init: the checkpoint's)")
    p.add_argument("--epochs", type=int, default=None, help="default 15 (on --resume: the saved value)")
    p.add_argument("--warmup-epochs", type=float, default=None, help="default 1 (0.5 with --init-from)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--accum-steps", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--head-lr-mult", type=float, default=10.0)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rot-deg", type=float, default=15.0)
    p.add_argument("--brightness", type=float, default=0.2)
    p.add_argument("--contrast", type=float, default=0.2)
    p.add_argument("--min-val-pos", type=int, default=8,
                   help="classes with fewer positives in the tune half keep the global threshold")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (saves memory)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="first N rows per split (smoke test)")
    p.add_argument("--resume", type=Path, default=None, help="last.pt of the run to continue")
    p.add_argument("--init-from", type=Path, default=None, help="checkpoint whose weights start a new run")
    p.add_argument("--stop-after", type=int, default=None,
                   help="stop after this epoch without the final evaluation (simulated interruption)")
    args = p.parse_args(argv)
    if args.resume and args.init_from:
        p.error("--resume and --init-from are mutually exclusive")
    return args


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def capture_rng() -> dict:
    """RNG states as plain lists / tensors (loadable with weights_only=True)."""
    py = random.getstate()
    ns = np.random.get_state()
    return {
        "python": [py[0], list(py[1]), py[2]],
        "numpy": {"keys": torch.from_numpy(ns[1].astype(np.int64)), "pos": int(ns[2]),
                  "has_gauss": int(ns[3]), "cached": float(ns[4])},
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(s: dict) -> None:
    random.setstate((s["python"][0], tuple(s["python"][1]), s["python"][2]))
    n = s["numpy"]
    np.random.set_state(("MT19937", n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"],
                         n["cached"]))
    torch.set_rng_state(s["torch"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def build_checkpoint(model_state: dict, args, label_cols: list[str], class_names: list[str], epoch: int,
                     threshold: float, meta: dict) -> dict:
    """Plain types and tensors only, so it loads with torch.load(weights_only=True).

    ``meta``: subset_csv_sha256 and optionally init_from / init_from_sha256.
    """
    return {
        "model_state": model_state, "model_name": args.model, "img_size": int(args.img_size),
        "num_classes": len(label_cols), "epoch": int(epoch),
        "threshold": float(threshold), "thresholds": [float(threshold)] * len(label_cols),
        "threshold_mode": "global", "final_eval": {},
        "class_ids": list(label_cols), "class_names": list(class_names),
        "preprocess_version": PREPROCESS_VERSION, "fallback_rule": FALLBACK_RULE,
        "seed": int(args.seed), "init_from": "", "init_from_sha256": "", **meta,
    }


def check_compat(ckpt: dict, args, label_cols: list[str], csv_sha: str | None = None) -> None:
    """Refuse a checkpoint that does not match the requested model / size / classes / subset."""
    missing = [k for k in REQUIRED_KEYS if k not in ckpt]
    if missing:
        raise SystemExit(f"Checkpoint is incompatible: old-format checkpoint, missing keys {missing}.")
    n_cls = len(label_cols)
    problems = []
    if list(ckpt["class_ids"]) != list(label_cols):
        problems.append("class_ids differ from the CSV label columns (names or order)")
    if ckpt["model_name"] != args.model:
        problems.append(f"model {ckpt['model_name']!r} != --model {args.model!r}")
    if ckpt["img_size"] != args.img_size:
        problems.append(f"img_size {ckpt['img_size']} != --img-size {args.img_size}")
    if ckpt["num_classes"] != n_cls:
        problems.append(f"num_classes {ckpt['num_classes']} != {n_cls} in the CSV")
    if csv_sha is not None and ckpt.get("subset_csv_sha256") != csv_sha:
        problems.append("subset CSV changed since the checkpoint was written (sha256 differs)")
    if problems:
        raise SystemExit("Checkpoint is incompatible: " + "; ".join(problems))


def prepare_data(args) -> tuple[dict, list[str], list[str], str]:
    if not args.image_dir.is_dir():
        raise SystemExit(f"Image folder not found: {args.image_dir}. Run scripts/resize_images.py first.")
    if not args.csv.is_file():
        raise SystemExit(f"{args.csv} not found. Run scripts/make_subset.py first.")
    df = pd.read_csv(args.csv)
    label_cols = [c for c in df.columns if c not in ("Filename", "split")]
    class_names = load_class_names(args.categories_csv, label_cols)
    frames = {s: take(df, s, args.limit) for s in ("train", "val", "holdout")}
    preflight_files(pd.concat(list(frames.values()))["Filename"].tolist(), args.image_dir,
                    "train/val/holdout")
    if len(frames["train"]) < args.batch_size:
        raise SystemExit(f"Only {len(frames['train'])} train rows for batch size {args.batch_size} "
                         "(drop_last=True).")
    return frames, label_cols, class_names, sha256_file(args.csv)


def fill_from_source(args, source: dict | None) -> None:
    """--model / --img-size not given: take them from the resume / init-from checkpoint."""
    if source is None:
        return
    if args.model is None:
        args.model = source.get("model_name")
    if args.img_size is None:
        args.img_size = source.get("img_size")


def apply_resume_args(args, ckpt: dict) -> None:
    """Restore the saved training args (except a few CLI-owned ones); warn if epochs is raised."""
    overridden = []
    for k, v in ckpt["args"].items():
        if k in RESUME_KEEP_CLI or not hasattr(args, k):
            continue
        new = Path(v) if isinstance(getattr(args, k), Path) and v is not None else v
        if getattr(args, k) != new:
            overridden.append(f"{k}={v}")
        setattr(args, k, new)
    if overridden:
        print("resume: saved args override the CLI/defaults: " + ", ".join(overridden))
    saved_epochs = ckpt["args"]["epochs"]
    if args.epochs is None:
        args.epochs = saved_epochs
    elif args.epochs != saved_epochs:
        print(f"WARNING: --epochs {args.epochs} differs from the saved {saved_epochs}: "
              "the cosine schedule is rebuilt for the new total.", file=sys.stderr)


def build_training(args, model, steps_per_epoch: int, device: torch.device) -> SimpleNamespace:
    opt = torch.optim.AdamW(make_param_groups(model, args.lr, args.head_lr_mult, args.weight_decay))
    warmup = round(args.warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_with_warmup(warmup, steps_per_epoch * args.epochs))
    fp16 = device.type == "cuda" and amp_setup(device)[1] == torch.float16
    scaler = torch.amp.GradScaler(device.type, enabled=fp16)
    return SimpleNamespace(opt=opt, sched=sched, scaler=scaler, loss_fn=AsymmetricLoss(),
                           history=[], best=-1.0, start_epoch=1)


def restore_training(tr: SimpleNamespace, ckpt: dict, run_dir: Path) -> None:
    tr.opt.load_state_dict(ckpt["optimizer"])
    tr.sched.load_state_dict(ckpt["scheduler"])
    tr.scaler.load_state_dict(ckpt["scaler"])
    tr.best = float(ckpt["best_f1"])
    tr.start_epoch = int(ckpt["epoch"]) + 1
    restore_rng(ckpt["rng"])
    m = run_dir / "metrics.csv"
    if m.is_file():
        hist = pd.read_csv(m)
        tr.history = hist[hist["epoch"] <= ckpt["epoch"]].to_dict("records")


def save_epoch(tr: SimpleNamespace, model, args, classes, scores: tuple[int, float, float],
               meta: dict, run_dir: Path) -> None:
    """Write last.pt (full training state) and best.pt when the global-threshold F1 improved.

    ``scores`` = (epoch, global threshold, global micro-F1).
    """
    epoch, g_thr, g_f1 = scores
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = {**build_checkpoint(state, args, classes[0], classes[1], epoch, g_thr, meta),
            "f1_global": g_f1}
    if g_f1 > tr.best:
        tr.best = g_f1
        atomic_torch_save(ckpt, run_dir / "best.pt")
    atomic_torch_save({**ckpt, "optimizer": tr.opt.state_dict(), "scheduler": tr.sched.state_dict(),
                "scaler": tr.scaler.state_dict(), "best_f1": tr.best, "rng": capture_rng(),
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}},
                       run_dir / "last.pt")


def run_epochs(tr: SimpleNamespace, model, loaders: tuple, args, classes, meta: dict, run_dir: Path,
               device: torch.device) -> bool:
    """Train the remaining epochs. Returns False when stopped early by --stop-after."""
    train_loader, val_loader = loaders
    for epoch in range(tr.start_epoch, args.epochs + 1):
        train_loader.generator.manual_seed(args.seed + epoch)  # reproducible shuffle across resume
        tr_loss = train_epoch(model, train_loader, tr.loss_fn, tr.opt, tr.sched, tr.scaler, device, args)
        va_loss, probs, ys = evaluate(model, val_loader, tr.loss_fn, device, args.channels_last)
        g_thr, g_f1 = best_global_threshold(probs, ys)
        _, g_p, g_r = micro_prf(probs, ys, g_thr)
        tr.history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                           "global_thr": g_thr, "f1_global": g_f1, "prec_global": g_p,
                           "rec_global": g_r, "lr": tr.sched.get_last_lr()[0]})
        pd.DataFrame(tr.history).to_csv(run_dir / "metrics.csv", index=False)
        print(f"epoch {epoch}/{args.epochs} train {tr_loss:.4f} val {va_loss:.4f} thr {g_thr:.2f} "
              f"micro-F1 {g_f1:.4f} (P {g_p:.4f} R {g_r:.4f})", flush=True)
        save_epoch(tr, model, args, classes, (epoch, g_thr, g_f1), meta, run_dir)
        if args.stop_after and epoch >= args.stop_after:
            return False
    return True


def init_run(args) -> tuple[Path, dict | None]:
    """Resolve the run dir and the --resume checkpoint (loaded, weights_only)."""
    if args.resume:
        if not args.resume.is_file():
            raise SystemExit(f"--resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        if "optimizer" not in ckpt:
            raise SystemExit("--resume needs a last.pt written by this version (no optimizer state).")
        return args.resume.parent, ckpt
    run_dir = args.out_dir / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    if args.init_from and run_dir.resolve() == args.init_from.resolve().parent:
        raise SystemExit("--init-from run dir equals the source run dir; choose a new --run-name.")
    return run_dir, None


def finish_args(args) -> None:
    if args.epochs is None:
        args.epochs = 15
    if args.warmup_epochs is None:
        args.warmup_epochs = 0.5 if args.init_from else 1.0
    args.model = args.model or DEFAULT_MODEL
    args.img_size = args.img_size or DEFAULT_IMG_SIZE


def load_source(args, resume_ckpt: dict | None) -> tuple[dict | None, dict]:
    """Weights source (resume or --init-from checkpoint) and the init_from meta to record."""
    if resume_ckpt is not None:  # keep the provenance of an init-from run across resumes
        keys = ("init_from", "init_from_sha256")
        return resume_ckpt, {k: resume_ckpt.get(k, "") for k in keys}
    if not args.init_from:
        return None, {}
    if not args.init_from.is_file():
        raise SystemExit(f"--init-from checkpoint not found: {args.init_from}")
    src = torch.load(args.init_from, map_location="cpu", weights_only=True)
    return src, {"init_from": str(args.init_from), "init_from_sha256": sha256_file(args.init_from)}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_dir, resume_ckpt = init_run(args)
    source, init_meta = load_source(args, resume_ckpt)
    fill_from_source(args, source)
    if resume_ckpt is not None:
        apply_resume_args(args, resume_ckpt)
    finish_args(args)
    frames, label_cols, class_names, csv_sha = prepare_data(args)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    classes = (label_cols, class_names)
    meta = {"subset_csv_sha256": csv_sha, **init_meta}
    if source is not None:
        check_compat(source, args, label_cols, csv_sha if resume_ckpt is not None else None)
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(run_dir / "config.json", json.dumps(
        {**vars(args), "preprocess_version": PREPROCESS_VERSION, **meta}, indent=1, default=str))

    aug = {"rot_deg": args.rot_deg, "brightness": args.brightness, "contrast": args.contrast}
    loaders = (make_loader(frames["train"], label_cols, args, aug, True),
               make_loader(frames["val"], label_cols, args, None, False))
    model = build_model(args.model, len(label_cols), not args.no_pretrained)
    if source is not None:
        model.load_state_dict(source["model_state"])
    model = model.to(device)
    if args.grad_ckpt:
        model.set_grad_checkpointing(True)  # type: ignore[operator]
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    tr = build_training(args, model, math.ceil(len(loaders[0]) / args.accum_steps), device)
    if resume_ckpt is not None:
        restore_training(tr, resume_ckpt, run_dir)
        print(f"resumed {args.resume}: epoch {tr.start_epoch - 1} done, best F1 {tr.best:.4f}")
    if not run_epochs(tr, model, loaders, args, classes, meta, run_dir, device):
        print(f"stopped after epoch {args.stop_after}; resume with --resume {run_dir / 'last.pt'}")
        return
    print(f"best val micro-F1 (global threshold) {tr.best:.4f}")
    run_final(model, run_dir / "best.pt", frames, classes, args, device)


if __name__ == "__main__":
    main()
