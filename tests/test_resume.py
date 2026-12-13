"""Resume, init-from and finalize on a tiny synthetic dataset (CPU, convnext_atto, no download).

Needs torch, timm, pandas, PIL (skipped without timm). Each test trains a few steps in tmp_path.
Run: python -m pytest tests/test_resume.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

pytest.importorskip("timm")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import finalize  # noqa: E402
import train  # noqa: E402
from predict import holdout_decision_warning  # noqa: E402

N_CLS = 5


def make_dataset(root: Path, n_cls: int = N_CLS) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    imgs = root / "imgs"
    imgs.mkdir()
    rows = []
    splits = ["train"] * 24 + ["val"] * 8 + ["holdout"] * 8
    for i, split in enumerate(splits):
        name = f"{i}.jpg"
        Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).save(imgs / name)
        y = (rng.random(n_cls) < 0.4).astype(int)
        y[i % n_cls] = 1
        rows.append({"Filename": name, "split": split, **{str(c): int(y[c]) for c in range(n_cls)}})
    csv = root / "subset.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, imgs


@pytest.fixture
def ds(tmp_path: Path) -> dict:
    csv, imgs = make_dataset(tmp_path)
    out = tmp_path / "runs"
    common = ["--csv", str(csv), "--image-dir", str(imgs), "--categories-csv", str(tmp_path / "none.csv"),
              "--out-dir", str(out), "--model", "convnext_atto", "--no-pretrained", "--device", "cpu",
              "--workers", "0", "--img-size", "64", "--batch-size", "4", "--accum-steps", "2",
              "--seed", "1", "--min-val-pos", "1"]
    return {"csv": csv, "imgs": imgs, "out": out, "common": common, "root": tmp_path}


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def test_resume_matches_uninterrupted_run(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "full", "--epochs", "2"])
    train.main([*ds["common"], "--run-name", "part", "--epochs", "2", "--stop-after", "1"])
    part = ds["out"] / "part"
    assert not (part / "final_eval.json").exists(), "stopped run must not run the final evaluation"
    assert "optimizer" in load(part / "last.pt")  # last.pt carries the full state, weights_only OK
    train.main([*ds["common"], "--run-name", "ignored", "--epochs", "2", "--resume", str(part / "last.pt")])
    a, b = load(ds["out"] / "full" / "last.pt"), load(part / "last.pt")
    assert a["epoch"] == b["epoch"] == 2
    assert a["best_f1"] == b["best_f1"]
    assert a["scheduler"]["_step_count"] == b["scheduler"]["_step_count"]
    # exact (bitwise) equality: CPU, workers=0, RNG states restored
    for k, v in a["model_state"].items():
        assert torch.equal(v, b["model_state"][k]), f"weights differ after resume: {k}"
    ma = pd.read_csv(ds["out"] / "full" / "metrics.csv")
    mb = pd.read_csv(part / "metrics.csv")
    assert ma.equals(mb), "metrics.csv differs after resume"
    assert json.loads((ds["out"] / "full" / "final_eval.json").read_text()) == json.loads(
        (part / "final_eval.json").read_text())
    assert (ds["out"] / "ignored").exists() is False  # resume reuses the same run dir


def test_resume_refuses_mismatch(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "part", "--epochs", "2", "--stop-after", "1"])
    last = str(ds["out"] / "part" / "last.pt")
    bad_model = [*ds["common"], "--resume", last]
    bad_model[bad_model.index("--model") + 1] = "convnext_pico"
    with pytest.raises(SystemExit, match="incompatible"):
        train.main(bad_model)
    ds["csv"].write_text(ds["csv"].read_text() + "\n")  # content changes -> sha256 changes
    with pytest.raises(SystemExit, match="sha256"):
        train.main([*ds["common"], "--resume", last])


def test_init_from_loads_weights_and_refuses_mismatch(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "src", "--epochs", "1"])
    src = ds["out"] / "src" / "best.pt"
    train.main([*ds["common"], "--run-name", "new", "--epochs", "1", "--init-from", str(src),
                "--lr", "0", "--weight-decay", "0"])
    new, old = load(ds["out"] / "new" / "best.pt"), load(src)
    for k, v in old["model_state"].items():
        assert torch.equal(v, new["model_state"][k]), f"init-from weights not loaded: {k}"
    cfg = json.loads((ds["out"] / "new" / "config.json").read_text())
    assert cfg["init_from_sha256"] and new["init_from"] == str(src) and cfg["warmup_epochs"] == 0.5
    with pytest.raises(SystemExit, match="equals the source"):
        train.main([*ds["common"], "--run-name", "src", "--epochs", "1", "--init-from", str(src)])
    csv5, imgs = make_dataset(ds["root"] / "sub", n_cls=4) if (ds["root"] / "sub").mkdir() is None else (0, 0)
    args = [*ds["common"], "--run-name", "n2", "--init-from", str(src)]
    args[args.index("--csv") + 1] = str(csv5)
    args[args.index("--image-dir") + 1] = str(imgs)
    with pytest.raises(SystemExit, match="num_classes"):
        train.main(args)
    wrong = [*ds["common"], "--run-name", "n3", "--init-from", str(src)]
    wrong[wrong.index("--model") + 1] = "convnext_pico"
    with pytest.raises(SystemExit, match="incompatible"):
        train.main(wrong)


def test_resume_and_init_from_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        train.parse_args(["--resume", "a.pt", "--init-from", "b.pt"])


def test_finalize_writes_same_files_as_train(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "full", "--epochs", "1"])
    run = ds["out"] / "full"
    before = {n: (run / n).read_text() for n in ("thresholds.json", "final_eval.json")}
    for n in before:
        (run / n).unlink()
    fin = ["--run", str(run), "--csv", str(ds["csv"]), "--image-dir", str(ds["imgs"]),
           "--categories-csv", str(ds["root"] / "none.csv"), "--device", "cpu", "--workers", "0",
           "--batch-size", "4"]  # min_val_pos comes from the run's config.json
    finalize.main(fin)
    for n, text in before.items():
        assert (run / n).read_text() == text, f"finalize wrote a different {n} than train"
    assert load(run / "best.pt")["final_eval"]["source"] == "holdout"


def test_finalize_refuses_without_holdout_unless_allowed(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "full", "--epochs", "1"])
    run = ds["out"] / "full"
    df = pd.read_csv(ds["csv"])
    nohold = ds["root"] / "nohold.csv"
    df[df["split"] != "holdout"].to_csv(nohold, index=False)
    shutil.copy(run / "best.pt", run / "copy.pt")
    fin = ["--run", str(run), "--csv", str(nohold), "--image-dir", str(ds["imgs"]), "--device", "cpu",
           "--workers", "0", "--batch-size", "4", "--min-val-pos", "1", "--checkpoint", "copy.pt"]
    with pytest.raises(SystemExit, match="holdout"):
        finalize.main(fin)
    finalize.main([*fin, "--allow-val"])
    assert load(run / "copy.pt")["final_eval"]["source"].startswith("val")
    info = json.loads((run / "final_eval_copy.json").read_text())
    assert info["checkpoint"] == "copy.pt" and (run / "thresholds_copy.json").is_file()
    assert not (run / "final_eval.json").read_text() == (run / "final_eval_copy.json").read_text()
    assert json.loads((run / "final_eval.json").read_text())["source"] == "holdout"  # best.pt's kept


def test_predict_warns_without_holdout_decision(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "part", "--epochs", "2", "--stop-after", "1"])
    last = load(ds["out"] / "part" / "last.pt")
    msg = holdout_decision_warning(last)
    assert msg is not None and "finalize.py" in msg
    assert holdout_decision_warning({"final_eval": {"threshold_mode": "global"}}) is None


def test_resume_keeps_init_from_provenance(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "src", "--epochs", "1"])
    src = str(ds["out"] / "src" / "best.pt")
    train.main([*ds["common"], "--run-name", "new", "--epochs", "2", "--init-from", src, "--stop-after", "1"])
    train.main([*ds["common"], "--resume", str(ds["out"] / "new" / "last.pt")])
    for name in ("best.pt", "last.pt"):
        ck = load(ds["out"] / "new" / name)
        assert ck["init_from"] == src and len(ck["init_from_sha256"]) == 64, f"{name} lost init_from"
    cfg = json.loads((ds["out"] / "new" / "config.json").read_text())
    assert cfg["init_from"] == src


def test_init_from_refuses_class_id_mismatch_and_old_format(ds: dict, tmp_path: Path) -> None:
    train.main([*ds["common"], "--run-name", "src", "--epochs", "1"])
    src = ds["out"] / "src" / "best.pt"
    df = pd.read_csv(ds["csv"])
    df = df.rename(columns={"0": "x0"})  # same class count, different class ids
    renamed = tmp_path / "renamed.csv"
    df.to_csv(renamed, index=False)
    args = [*ds["common"], "--run-name", "n", "--init-from", str(src)]
    args[args.index("--csv") + 1] = str(renamed)
    with pytest.raises(SystemExit, match="class_ids"):
        train.main(args)
    old = load(src)
    del old["class_ids"]
    torch.save(old, tmp_path / "old.pt")
    with pytest.raises(SystemExit, match="old-format"):
        train.main([*ds["common"], "--run-name", "n2", "--init-from", str(tmp_path / "old.pt")])


def test_resume_finished_run_and_model_defaults_from_checkpoint(ds: dict) -> None:
    train.main([*ds["common"], "--run-name", "full", "--epochs", "1"])
    run = ds["out"] / "full"
    before = (run / "final_eval.json").read_text()
    best_before = load(run / "last.pt")["best_f1"]
    bare = [a for i, a in enumerate(ds["common"]) if a not in ("--model", "--img-size")
            and ds["common"][i - 1] not in ("--model", "--img-size")]
    train.main([*bare, "--resume", str(run / "last.pt")])  # nothing left to train; model from checkpoint
    assert (run / "final_eval.json").read_text() == before
    assert load(run / "last.pt")["best_f1"] == best_before and load(run / "last.pt")["epoch"] == 1
