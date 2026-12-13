"""Predict the test images with a trained checkpoint and write submission.csv.

Output format matches train_onehot.csv: ``Filename`` + one 0/1 column per class
(in the checkpoint's ``class_ids`` order). Uses the stored thresholds and the
top-1 fallback (an image with no class above its threshold gets its argmax).
``--tta`` averages the probabilities over the four 90-degree rotations (the
only transforms allowed by the project rules); off by default.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from common import preflight_files  # noqa: E402
from device import resolve_device  # noqa: E402
from preprocess import PREPROCESS_VERSION, preprocess  # noqa: E402
from thresholds import predict  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402


class ImageList(Dataset):
    def __init__(self, files: list[str], image_dir: Path, size: int) -> None:
        self.files, self.image_dir, self.size = files, image_dir, size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int) -> torch.Tensor:
        return preprocess(self.image_dir / self.files[i], self.size)


@torch.no_grad()
def predict_probs(model: torch.nn.Module, files: list[str], image_dir: Path, size: int,
                  device: torch.device, tta: bool = False, batch_size: int = 32,
                  workers: int = 0) -> np.ndarray:
    """Sigmoid probabilities (N, C); with ``tta`` averaged over the 4 rotations by 90 degrees."""
    model.eval().to(device)
    loader = DataLoader(ImageList(files, image_dir, size), batch_size=batch_size, num_workers=workers)
    # Same autocast as train.py's evaluation, so the thresholds see the same numeric path.
    use_amp = device.type == "cuda"
    dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    out = []
    for x in loader:
        x = x.to(device)
        ks = (0, 1, 2, 3) if tta else (0,)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            logits = [model(torch.rot90(x, k, dims=(2, 3))) for k in ks]
        p = torch.stack([torch.sigmoid(lg.float()) for lg in logits])
        out.append(p.mean(0).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def write_submission(path: Path, files: list[str], class_ids: list[str], probs: np.ndarray,
                     thresholds: np.ndarray) -> pd.DataFrame:
    pred = predict(probs, thresholds).astype(np.int8)
    sub = pd.DataFrame(pred, columns=class_ids)
    sub.insert(0, "Filename", files)
    sub.to_csv(path, index=False)
    return sub


def load_checkpoint(path: Path) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt["preprocess_version"] != PREPROCESS_VERSION:
        raise SystemExit(f"Checkpoint preprocess {ckpt['preprocess_version']} != code {PREPROCESS_VERSION}.")
    return ckpt


def holdout_decision_warning(ckpt: dict) -> str | None:
    """Warning text if the checkpoint carries no holdout threshold decision, else None."""
    if ckpt.get("final_eval"):
        return None
    return ("WARNING: this checkpoint has NO holdout threshold decision (final_eval is empty; e.g. "
            "last.pt or a stopped run). Its thresholds are just the global val threshold. Run "
            "`python scripts/finalize.py --run <run dir>` first for a trustworthy submission.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--image-dir", type=Path, default=Path("data/images_test_384"))
    p.add_argument("--out", type=Path, default=Path("submission.csv"))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--tta", action="store_true", help="average the 4 rotations by 90 degrees")
    args = p.parse_args()
    if not args.image_dir.is_dir():
        raise SystemExit(f"Image folder not found: {args.image_dir}. Run scripts/resize_images.py first.")
    from engine import build_model  # lazy: keeps timm out of module import

    ckpt = load_checkpoint(args.checkpoint)
    warning = holdout_decision_warning(ckpt)
    if warning:
        print("!" * 20 + "\n" + warning + "\n" + "!" * 20, file=sys.stderr)
    files = sorted(f.name for f in args.image_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
    preflight_files(files, args.image_dir, "test images")
    device = resolve_device(args.device)
    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    probs = predict_probs(model, files, args.image_dir, ckpt["img_size"], device, args.tta,
                          args.batch_size, args.workers)
    sub = write_submission(args.out, files, ckpt["class_ids"], probs, np.asarray(ckpt["thresholds"]))
    print(f"wrote {args.out}: {len(sub)} images, mean labels/img "
          f"{sub.iloc[:, 1:].to_numpy().sum(1).mean():.2f}, threshold_mode={ckpt['threshold_mode']}")


if __name__ == "__main__":
    main()
