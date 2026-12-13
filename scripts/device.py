"""Device resolution. No CUDA work happens at import time."""

from __future__ import annotations

import sys

import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Return the torch device for ``auto`` | ``cuda`` | ``cpu``.

    ``cuda`` without a usable CUDA build exits with an actionable message.
    ``auto`` falls back to CPU with a warning.
    """
    if requested not in {"auto", "cuda", "cpu"}:
        raise SystemExit(f"Unknown --device {requested!r}; use auto, cuda or cpu.")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "cuda":
        raise SystemExit(
            "CUDA was requested but is not available (torch "
            f"{torch.__version__}). Install the CUDA build of torch from "
            "https://pytorch.org/get-started/locally/ and check the NVIDIA driver."
        )
    print("WARNING: CUDA not available, using CPU. Training will be very slow.", file=sys.stderr)
    return torch.device("cpu")
