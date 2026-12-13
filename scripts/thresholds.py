"""Micro-F1 with a top-1 fallback, global threshold scan and per-class tuning.

All functions take ``probs`` (N, C float) and ``y`` (N, C bool/0-1) numpy arrays.
An image with no class at or above its threshold gets its argmax class.
"""

from __future__ import annotations

import numpy as np

GRID = np.round(np.arange(0.05, 0.9501, 0.01), 2)


def predict(probs: np.ndarray, thr: float | np.ndarray) -> np.ndarray:
    """Boolean predictions with top-1 fallback. ``thr`` is a scalar or (C,)."""
    pred = probs >= thr
    empty = ~pred.any(1)
    if empty.any():
        rows = np.flatnonzero(empty)
        pred[rows, probs[rows].argmax(1)] = True
    return pred


def micro_prf(probs: np.ndarray, y: np.ndarray, thr: float | np.ndarray) -> tuple[float, float, float]:
    """Return (micro-F1, micro-precision, micro-recall)."""
    yb = y.astype(bool)
    pred = predict(probs, thr)
    tp = float((pred & yb).sum())
    npred = float(pred.sum())
    npos = float(yb.sum())
    prec = tp / npred if npred else 0.0
    rec = tp / npos if npos else 0.0
    f1 = 2 * tp / (npred + npos) if (npred + npos) else 0.0
    return f1, prec, rec


def best_global_threshold(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Scan GRID; return (best threshold, its micro-F1)."""
    scores = [micro_prf(probs, y, float(t))[0] for t in GRID]
    i = int(np.argmax(scores))
    return float(GRID[i]), float(scores[i])


def _best_for_class(
    pc: np.ndarray, yc: np.ndarray, fallback: tuple[np.ndarray, np.ndarray, np.ndarray], c: int,
    base: tuple[float, float, float, float],
) -> float:
    """Best grid threshold for one class, others fixed (exact, incl. top-1 fallback).

    ``fallback`` = (rows with no other prediction, argmax class per row, argmax hits the label);
    ``base`` = (TP and predictions from the other classes, total positives, current threshold).
    """
    none_other, fb_cls, fb_hit = fallback
    tp_o, np_o, npos, cur = base
    fb_is_c = none_other & (fb_cls == c)
    fb_other = none_other & (fb_cls != c)
    best_thr, best_f1 = cur, -1.0
    for thr in [cur, *GRID]:  # cur first so ties keep the current value
        eff = (pc >= thr) | fb_is_c
        # rows with no other prediction and not predicted as c fall back to argmax
        fb = fb_other & ~(pc >= thr)
        tp = tp_o + float((eff & yc).sum()) + float((fb & fb_hit).sum())
        npred = np_o + float(eff.sum()) + float(fb.sum())
        f1 = 2 * tp / (npred + npos) if (npred + npos) else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_thr = f1, float(thr)
    return best_thr


def choose_mode(f1_global: float, f1_per_class: float) -> str:
    """Per-class thresholds are used only if they strictly beat global-only on the report half."""
    return "per_class" if f1_per_class > f1_global else "global"


def final_thresholds(probs: np.ndarray, y: np.ndarray, min_pos: int, seed: int) -> dict:
    """Tune on a random half, decide on the other half (seeded 50/50 split).

    Returns a dict with ``thresholds`` (C,), ``used_global`` (C,), ``n_pos`` (tune-half
    positives per class), ``threshold_mode``, ``global_threshold`` and the report-half
    scores ``report_f1_global`` / ``report_f1_per_class``.
    """
    perm = np.random.default_rng(seed).permutation(len(probs))
    tune, rep = perm[: len(perm) // 2], perm[len(perm) // 2 :]
    g_thr, tune_f1 = best_global_threshold(probs[tune], y[tune])
    pc_thr, used_global = tune_per_class(probs[tune], y[tune], g_thr, min_pos)
    f1_g = micro_prf(probs[rep], y[rep], g_thr)[0]
    f1_pc = micro_prf(probs[rep], y[rep], pc_thr)[0]
    mode = choose_mode(f1_g, f1_pc)
    if mode == "global":
        pc_thr = np.full(probs.shape[1], g_thr)
        used_global = np.ones(probs.shape[1], dtype=bool)
    return {
        "thresholds": pc_thr, "used_global": used_global, "n_pos": y[tune].sum(0).astype(int),
        "threshold_mode": mode, "global_threshold": g_thr, "tune_f1_global": tune_f1,
        "report_f1_global": f1_g, "report_f1_per_class": f1_pc,
        "n_tune": len(tune), "n_report": len(rep),
    }


def tune_per_class(
    probs: np.ndarray, y: np.ndarray, global_thr: float, min_pos: int = 3, passes: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Coordinate ascent on micro-F1, one class threshold at a time.

    Classes with fewer than ``min_pos`` positives keep ``global_thr``.
    Returns (thresholds (C,), used_global (C,) bool; True when the threshold
    stayed at the global value because the class was skipped).
    """
    yb = y.astype(bool)
    n_cls = probs.shape[1]
    thr = np.full(n_cls, global_thr, dtype=np.float64)
    n_pos = yb.sum(0)
    tunable = np.flatnonzero(n_pos >= min_pos)
    fb_cls = probs.argmax(1)
    fb_hit = yb[np.arange(len(yb)), fb_cls]
    npos = float(yb.sum())
    for _ in range(passes):
        for c in tunable:
            pred = probs >= thr
            pc_cur = pred[:, c]
            row_pred = pred.sum(1) - pc_cur
            none_other = row_pred == 0
            tp_o = float((pred & yb).sum() - (pc_cur & yb[:, c]).sum())
            np_o = float(pred.sum() - pc_cur.sum())
            thr[c] = _best_for_class(
                probs[:, c], yb[:, c], (none_other, fb_cls, fb_hit), int(c),
                (tp_o, np_o, npos, float(thr[c])),
            )
    used_global = (n_pos < min_pos) | np.isclose(thr, global_thr)
    return thr, used_global
