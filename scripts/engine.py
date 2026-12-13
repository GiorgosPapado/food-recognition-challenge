"""Model building, optimiser groups, schedule and the train / evaluate loops."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def build_model(name: str, n_cls: int, pretrained: bool) -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:
        raise SystemExit("timm is not installed. Run: pip install -r requirements.txt") from exc
    return timm.create_model(name, pretrained=pretrained, num_classes=n_cls)


def make_param_groups(model: torch.nn.Module, lr: float, head_mult: float, wd: float) -> list[dict]:
    """Head gets lr * head_mult; norm / bias / 1-D params get no weight decay."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}  # type: ignore[operator]
    groups: dict[tuple[bool, bool], list] = {(h, d): [] for h in (False, True) for d in (False, True)}
    for name, p in model.named_parameters():
        if p.requires_grad:
            decay = not (p.ndim <= 1 or name.endswith(".bias"))
            groups[(id(p) in head_ids, decay)].append(p)
    return [
        {"params": ps, "lr": lr * (head_mult if is_head else 1.0), "weight_decay": wd if decay else 0.0}
        for (is_head, decay), ps in groups.items() if ps
    ]


def cosine_with_warmup(warmup: int, total: int):
    """LR multiplier per optimiser step: linear warmup (may be 0 steps) then cosine to 0."""

    def fn(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return fn


def amp_setup(device: torch.device) -> tuple[bool, torch.dtype | None]:
    if device.type != "cuda":
        return False, None
    return True, torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def train_epoch(model, loader, loss_fn, opt, sched, scaler, device, args) -> float:
    model.train()
    use_amp, dtype = amp_setup(device)
    total, n = 0.0, 0
    opt.zero_grad(set_to_none=True)
    for b, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if args.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            logits = model(x)
        loss = loss_fn(logits, y)
        scaler.scale(loss / args.accum_steps).backward()
        if (b + 1) % args.accum_steps == 0 or b + 1 == len(loader):
            scaler.unscale_(opt)  # no-op when the scaler is disabled
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / max(1, n)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, channels_last: bool) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    use_amp, dtype = amp_setup(device)
    probs, ys, total, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            logits = model(x)
        total += loss_fn(logits, y).item() * len(x)
        n += len(x)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.cpu().numpy())
    return total / max(1, n), np.concatenate(probs), np.concatenate(ys)


def load_class_names(path: Path, label_cols: list[str]) -> list[str]:
    if not path.is_file():
        return [""] * len(label_cols)
    cat = pd.read_csv(path)
    names = dict(zip(cat["ID"].astype(str), cat["name"].astype(str), strict=False))
    return [names.get(c, "") for c in label_cols]
