"""CPU-only tests for ASL, threshold tuning, subset/split and preprocessing.

Needs only torch, numpy, pandas, PIL, pytest (the timm test skips if timm is
missing). Run: python -m pytest tests/test_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from asl import AsymmetricLoss  # noqa: E402
from make_subset import draw_holdout, iterative_stratify, select_subset  # noqa: E402
from preprocess import preprocess  # noqa: E402
from thresholds import (  # noqa: E402
    best_global_threshold,
    choose_mode,
    final_thresholds,
    micro_prf,
    predict,
    tune_per_class,
)


def test_asl_matches_manual_value() -> None:
    logits = torch.tensor([[2.0, -1.0]])
    y = torch.tensor([[1.0, 0.0]])
    p = torch.sigmoid(logits)
    pos = torch.log(p[0, 0])  # gamma_pos = 0
    p_neg = (p[0, 1] - 0.05).clamp(min=0)
    neg = torch.log(1 - p_neg) * p_neg**4  # focal weight (1 - pt) = p_neg, gamma_neg = 4
    expected = -(pos + neg)
    got = AsymmetricLoss()(logits, y)
    assert torch.isclose(got, expected, atol=1e-6)


def test_asl_gradient_and_ordering() -> None:
    y = torch.tensor([[1.0, 0.0, 0.0]])
    good = torch.tensor([[5.0, -5.0, -5.0]], requires_grad=True)
    bad = torch.tensor([[-5.0, 5.0, 5.0]])
    loss = AsymmetricLoss()(good, y)
    loss.backward()
    assert good.grad is not None and torch.isfinite(good.grad).all()
    assert loss < AsymmetricLoss()(bad, y)


def test_micro_f1_and_fallback() -> None:
    probs = np.array([[0.9, 0.1], [0.2, 0.3]])
    y = np.array([[1, 0], [0, 1]])
    assert predict(probs, 0.5).tolist() == [[True, False], [False, True]]  # row 2 via top-1
    f1, p, r = micro_prf(probs, y, 0.5)
    assert (f1, p, r) == (1.0, 1.0, 1.0)
    thr, f = best_global_threshold(probs, y)
    assert 0.05 <= thr <= 0.95 and f == 1.0


def _synthetic(n: int = 600, c: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.random((n, c)) < 0.2
    shift = np.linspace(0.0, 0.3, c)  # class-specific calibration differences
    signal = 0.5 * y * (0.5 + 0.3 * rng.random((n, c)))
    probs = np.clip(0.15 + shift + signal + 0.2 * rng.random((n, c)), 0, 1)
    return probs, y.astype(int)


def test_per_class_tuning_not_worse_and_exact_last_class() -> None:
    probs, y = _synthetic()
    g_thr, g_f1 = best_global_threshold(probs, y)
    thr, _ = tune_per_class(probs, y, g_thr, min_pos=3, passes=1)
    assert micro_prf(probs, y, thr)[0] >= g_f1 - 1e-12
    # last class was optimised against the final other thresholds: brute-force check
    c = probs.shape[1] - 1
    best = -1.0
    for t in np.round(np.arange(0.05, 0.9501, 0.01), 2):
        trial = thr.copy()
        trial[c] = t
        best = max(best, micro_prf(probs, y, trial)[0])
    assert micro_prf(probs, y, thr)[0] == pytest.approx(best, abs=1e-9)


def test_per_class_keeps_global_for_rare_classes() -> None:
    probs, y = _synthetic()
    y[:, 0] = 0
    y[:2, 0] = 1  # 2 positives < min_pos
    thr, used_global = tune_per_class(probs, y, 0.4, min_pos=3)
    assert thr[0] == 0.4 and used_global[0]


def test_iterative_stratification_balanced() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random((500, 8)) < 0.15).astype(np.int8)
    y[y.sum(1) == 0, 0] = 1
    assign = iterative_stratify(y, 0.2, np.random.default_rng(2))
    assert set(np.unique(assign)) <= {0, 1}
    assert abs(assign.mean() - 0.2) < 0.03
    ratio = y[assign == 1].sum(0) / y.sum(0)
    assert np.all(np.abs(ratio - 0.2) < 0.08)
    again = iterative_stratify(y, 0.2, np.random.default_rng(2))
    assert (assign == again).all()  # seeded


def test_select_subset_covers_all_classes() -> None:
    rng = np.random.default_rng(3)
    y = (rng.random((400, 10)) < 0.2).astype(np.int8)
    for c in range(10):  # guarantee some single-label images per class
        y[c * 5 : c * 5 + 5] = 0
        y[c * 5 : c * 5 + 5, c] = 1
    sel = select_subset(y, 8, np.random.default_rng(0))
    avail = y.sum(0)
    got = y[sel].sum(0)
    short = np.flatnonzero(got < np.minimum(8, avail))
    assert short.size == 0, f"classes below min(target, available): {short}"


def test_preprocess_shape_and_exif(tmp_path: Path) -> None:
    img = Image.new("RGB", (60, 40), (200, 100, 50))
    path = tmp_path / "a.jpg"
    img.save(path)
    t = preprocess(path, 32)
    assert t.shape == (3, 32, 32) and t.dtype == torch.float32
    gray = Image.new("L", (10, 10), 128)  # non-RGB input is converted
    assert preprocess(gray, 16).shape == (3, 16, 16)


def test_timm_model_forward() -> None:
    timm = pytest.importorskip("timm")
    model = timm.create_model("convnext_atto", pretrained=False, num_classes=5)
    assert model(torch.zeros(1, 3, 64, 64)).shape == (1, 5)


def test_holdout_disjoint_from_subset_and_seeded() -> None:
    sel = np.zeros(100, dtype=bool)
    sel[:60] = True
    h1 = draw_holdout(sel, 20, np.random.default_rng([42, 1]))
    h2 = draw_holdout(sel, 20, np.random.default_rng([42, 1]))
    assert (h1 == h2).all() and len(set(h1)) == 20
    assert not sel[h1].any(), "holdout overlaps the train/val subset"
    assert len(draw_holdout(sel, 500, np.random.default_rng(0))) == 40  # capped by the pool


def test_holdout_in_real_csv_is_disjoint() -> None:
    csv = Path(__file__).resolve().parents[1] / "data" / "subset_split.csv"
    if not csv.is_file():
        pytest.skip("data/subset_split.csv missing: run scripts/make_subset.py")
    import pandas as pd

    df = pd.read_csv(csv, usecols=["Filename", "split"])
    assert df["Filename"].is_unique
    sets = {s: set(df[df["split"] == s]["Filename"]) for s in ("train", "val", "holdout")}
    assert all(sets.values()), f"empty split(s): {[s for s, v in sets.items() if not v]}"
    for a, b in (("train", "val"), ("train", "holdout"), ("val", "holdout")):
        assert not sets[a] & sets[b], f"{a} and {b} share filenames"


@pytest.mark.parametrize(
    ("g", "pc", "mode"), [(0.5, 0.6, "per_class"), (0.5, 0.5, "global"), (0.5, 0.4, "global")]
)
def test_choose_mode(g: float, pc: float, mode: str) -> None:
    assert choose_mode(g, pc) == mode


def test_final_thresholds_consistent_with_mode() -> None:
    probs, y = _synthetic(n=1200)
    res = final_thresholds(probs, y, min_pos=8, seed=0)
    assert res["n_tune"] + res["n_report"] == 1200
    thr = res["thresholds"]
    if res["threshold_mode"] == "global":
        assert (thr == res["global_threshold"]).all() and res["used_global"].all()
        assert res["report_f1_per_class"] <= res["report_f1_global"]
    else:
        assert res["report_f1_per_class"] > res["report_f1_global"]
    assert final_thresholds(probs, y, 8, 0)["threshold_mode"] == res["threshold_mode"]  # seeded


def test_augment_fill_and_shape() -> None:
    import random

    from food_data import FILL, augment

    assert FILL == (124, 116, 104)
    random.seed(0)
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    out = augment(img, rot_deg=15, brightness=0.0, contrast=0.0)
    assert out.size == (64, 64) and out.mode == "RGB"
    # corners of a rotated white square show the fill colour (not black)
    out45 = img.rotate(45, fillcolor=FILL)
    assert out45.getpixel((0, 0)) == FILL


def test_checkpoint_predict_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("timm")
    import argparse

    import pandas as pd
    from engine import build_model
    from predict import load_checkpoint, predict_probs, write_submission
    from train import build_checkpoint

    model = build_model("convnext_atto", 5, pretrained=False)
    args = argparse.Namespace(model="convnext_atto", img_size=64, seed=1)
    ids = [str(i) for i in range(5)]
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = build_checkpoint(state, args, ids, ["a"] * 5, 1, 0.5, {"subset_csv_sha256": "abc"})
    torch.save(ckpt, tmp_path / "c.pt")
    loaded = load_checkpoint(tmp_path / "c.pt")  # weights_only=True must work
    assert loaded["fallback_rule"] == "top1_if_empty" and loaded["subset_csv_sha256"] == "abc"
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    files = ["b.jpg", "a.jpg", "c.jpg"]
    for f in files:
        Image.new("RGB", (80, 80), (10, 200, 30)).save(img_dir / f)
    probs = predict_probs(model, sorted(files), img_dir, 64, torch.device("cpu"), tta=True)
    assert probs.shape == (3, 5)
    sub = write_submission(tmp_path / "s.csv", sorted(files), ids, probs, np.full(5, 0.99))
    back = pd.read_csv(tmp_path / "s.csv")
    assert list(back.columns) == ["Filename", *ids] and len(back) == 3
    assert (back.iloc[:, 1:].sum(axis=1) >= 1).all(), "top-1 fallback missing"
    assert sub.iloc[:, 1:].isin([0, 1]).all().all()


def test_ahash_identical_and_different() -> None:
    from check_duplicates import ahash, hamming_min

    rng = np.random.default_rng(0)
    a = Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8))
    b = Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8))
    ha, hb = ahash(a)[None], ahash(b)[None]
    assert hamming_min(ha, ha)[0] == 0
    assert hamming_min(ha, hb)[0] > 4


def test_atomic_save_keeps_original_when_saving_fails(tmp_path: Path) -> None:
    from common import atomic_torch_save, atomic_write_text

    class Boom:
        def __reduce__(self) -> tuple:
            raise RuntimeError("interrupted mid-write")

    target = tmp_path / "last.pt"
    atomic_torch_save({"v": 1}, target)
    with pytest.raises(RuntimeError, match="interrupted"):
        atomic_torch_save({"v": 2, "x": Boom()}, target)
    assert torch.load(target, weights_only=True) == {"v": 1}, "original checkpoint was damaged"
    assert not list(tmp_path.glob("*.tmp")), "temp file left behind"
    j = tmp_path / "a.json"
    atomic_write_text(j, "{}")
    assert j.read_text() == "{}" and not list(tmp_path.glob("*.tmp"))


def _synthetic_labels_csv(path: Path) -> None:
    import pandas as pd

    rng = np.random.default_rng(5)
    n_cls = 20
    y = np.zeros((1800, n_cls), dtype=int)
    for c in range(n_cls):  # 14 single-label images per class
        y[c * 14 : (c + 1) * 14, c] = 1
    p = np.full(n_cls, 0.03)
    p[:2] = 0.35  # two dominant classes
    rest = (rng.random((len(y) - n_cls * 14, n_cls)) < p).astype(int)
    rest[rest.sum(1) == 0, 2] = 1
    y[n_cls * 14 :] = rest
    df = pd.DataFrame(y, columns=[str(c) for c in range(n_cls)])
    df.insert(0, "Filename", [f"{i}.jpg" for i in range(len(y))])
    df.to_csv(path, index=False)


def _run_subset(monkeypatch: pytest.MonkeyPatch, labels: Path, out: Path, *extra: str) -> None:
    import make_subset

    argv = ["make_subset.py", "--labels-csv", str(labels), "--out", str(out), "--per-class", "10",
            "--holdout-size", "100", "--categories-csv", str(labels.parent / "none.csv"), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    make_subset.main()


def test_boost_off_is_byte_identical_and_matches_real_csv(tmp_path: Path, monkeypatch) -> None:
    labels = tmp_path / "labels.csv"
    _synthetic_labels_csv(labels)
    _run_subset(monkeypatch, labels, tmp_path / "a.csv")
    _run_subset(monkeypatch, labels, tmp_path / "b.csv", "--boost-min-total", "0")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    root = Path(__file__).resolve().parents[1]
    real, onehot = root / "data" / "subset_split.csv", root / "train_onehot.csv"
    if not (real.is_file() and onehot.is_file()):
        pytest.skip("real data/subset_split.csv or train_onehot.csv missing")
    regen = tmp_path / "real.csv"
    monkeypatch.setattr(sys, "argv", ["make_subset.py", "--labels-csv", str(onehot), "--out", str(regen)])
    import make_subset

    make_subset.main()
    assert regen.read_bytes() == real.read_bytes(), "default output drifted from data/subset_split.csv"


def test_boost_keeps_base_and_holdout_and_meets_targets(tmp_path: Path, monkeypatch) -> None:
    import pandas as pd

    labels = tmp_path / "labels.csv"
    _synthetic_labels_csv(labels)
    _run_subset(monkeypatch, labels, tmp_path / "base.csv")
    _run_subset(monkeypatch, labels, tmp_path / "boost.csv", "--boost-min-total", "300",
                "--boost-extra", "40")
    base, boost = pd.read_csv(tmp_path / "base.csv"), pd.read_csv(tmp_path / "boost.csv")
    full = pd.read_csv(labels)
    assert boost.iloc[: len(base)].equals(base), "base rows changed"
    added = boost.iloc[len(base):]
    assert len(added) > 0 and set(added["split"]) <= {"train", "val"}
    assert not set(added["Filename"]) & set(base["Filename"]), "boost re-used a base image"
    assert boost["Filename"].is_unique
    hold = set(base[base["split"] == "holdout"]["Filename"])
    assert not hold & set(added["Filename"]), "holdout image was added to train/val"
    assert set(boost[boost["split"] == "holdout"]["Filename"]) == hold
    cols = [c for c in full.columns if c != "Filename"]
    dominant = [c for c in cols if full[c].sum() >= 300]
    assert {"0", "1"} <= set(dominant)
    pool = full[~full["Filename"].isin(set(base["Filename"]))]
    for c in dominant:
        want = min(40, int(pool[c].sum()))
        assert int(added[c].sum()) >= want, f"class {c}: added {added[c].sum()} < min(40, available) {want}"
    assert abs((added["split"] == "val").mean() - 0.2) < 0.05


def test_alt_strategy_rules_and_identical_holdout(tmp_path: Path, monkeypatch) -> None:
    import pandas as pd
    from make_subset import rare_class_cut

    labels = tmp_path / "labels.csv"
    _synthetic_labels_csv(labels)
    _run_subset(monkeypatch, labels, tmp_path / "base.csv")
    _run_subset(monkeypatch, labels, tmp_path / "alt.csv", "--strategy", "alt", "--holdout-from",
                str(tmp_path / "base.csv"), "--alt-rare-classes", "5", "--alt-single-frac", "0.4")
    base, alt, full = (pd.read_csv(tmp_path / n) for n in ("base.csv", "alt.csv", "labels.csv"))
    h_base = base[base["split"] == "holdout"].reset_index(drop=True)
    h_alt = alt[alt["split"] == "holdout"].reset_index(drop=True)
    assert h_alt.equals(h_base), "alt holdout rows differ from the base holdout"
    tv = alt[alt["split"] != "holdout"]
    assert not set(tv["Filename"]) & set(h_base["Filename"]), "holdout image in train/val"
    assert tv["Filename"].is_unique and set(tv["split"]) == {"train", "val"}
    cols = [c for c in full.columns if c != "Filename"]
    y = full[cols].to_numpy()
    out = ~full["Filename"].isin(set(h_base["Filename"])).to_numpy()
    got = full["Filename"].isin(set(tv["Filename"])).to_numpy()
    rare, *_ = rare_class_cut(y.sum(0), 5)
    multi = y.sum(1) > 1
    has_rare = (y[:, rare] > 0).any(1)
    assert got[out & multi].all(), "a multi-label image outside the holdout is missing"
    assert got[out & has_rare].all(), "an image of a rare class outside the holdout is missing"
    rest = out & ~multi & ~has_rare
    assert abs(got[rest].sum() - round(0.4 * rest.sum())) <= 1, "single-label share is not ~40%"
    assert not got[~out].any()
    assert len(tv) == got.sum()
    assert abs((tv["split"] == "val").mean() - 0.2) < 0.03


def test_alt_refuses_to_overwrite_holdout_source(tmp_path: Path, monkeypatch) -> None:
    labels = tmp_path / "labels.csv"
    _synthetic_labels_csv(labels)
    _run_subset(monkeypatch, labels, tmp_path / "base.csv")
    with pytest.raises(SystemExit, match="overwrite"):
        _run_subset(monkeypatch, labels, tmp_path / "base.csv", "--strategy", "alt", "--holdout-from",
                    str(tmp_path / "base.csv"))
