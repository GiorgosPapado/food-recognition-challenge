# Food recognition (multi-label, micro-F1)

Install the CUDA build of torch first (see `requirements.txt`), then `pip install -r requirements.txt`.
Run from the project root, in this order:

```
# 1. resize every image to 384x384 -> data/images_train_384, data/images_test_384 (resumable)
python scripts/resize_images.py --workers 4

# 2. class-balanced subset, iterative-stratified train/val split, natural-distribution holdout
#    -> data/subset_split.csv (split = train | val | holdout)
python scripts/make_subset.py --per-class 50 --val-frac 0.2 --holdout-size 3000 --seed 42

#    optional boost of the 23 dominant classes (>= 500 images): +300 images each from images in no split,
#    split 80/20, appended after the unchanged base rows; the default CSV is left untouched
python scripts/make_subset.py --boost-min-total 500 --boost-extra 300 --out data/subset_split_boost.csv
#    then train with --csv data/subset_split_boost.csv

#    alternative training set (all multi-label + all images of the 250 smallest classes + random 40% of the
#    other single-label images); the holdout rows are copied from data/subset_split.csv
python scripts/make_subset.py --strategy alt --alt-rare-classes 250 --alt-single-frac 0.4 \
    --holdout-from data/subset_split.csv           # -> data/subset_split_alt.csv
#    compare candidate sets side by side (also writes data/subset_comparison.csv for Excel)
python scripts/compare_subsets.py data/subset_split_boost.csv data/subset_split_alt.csv

# 3. train (ConvNeXt-tiny + ASL) -> runs/<run>/{best.pt,last.pt,metrics.csv,config.json,thresholds.json,final_eval.json}
python scripts/train.py --run-name convnext_tiny_v1
python scripts/train.py --run-name smoke --limit 64 --epochs 1      # smoke test (add --grad-ckpt if memory is tight)

#    interrupted run: continue the SAME run (optimizer, scheduler, RNG, epoch and best F1 restored)
python scripts/train.py --run-name convnext_tiny_v1 --resume runs/convnext_tiny_v1/last.pt
#    "5 more epochs" as a NEW run from the weights of a finished run (fresh optimizer, 0.5-epoch warmup; a lower lr such as 5e-5 is recommended)
python scripts/train.py --run-name convnext_tiny_v2 --init-from runs/convnext_tiny_v1/best.pt --epochs 5 --lr 5e-5
#    decide thresholds on the holdout for a stopped/interrupted run (train.py does this itself at the end)
python scripts/finalize.py --run runs/convnext_tiny_v1            # --checkpoint last.pt (writes thresholds_last.json / final_eval_last.json), --allow-val

# 4. predict the test set -> submission.csv (Filename + 498 0/1 columns); --tta = 4 rotations by 90 degrees
python scripts/predict.py --checkpoint runs/convnext_tiny_v1/best.pt

# optional: near-duplicate check of val/holdout against train (average hash)
python scripts/check_duplicates.py

# optional: analyse a finished run on train-sample / val / holdout / test (caches probabilities in the run dir)
python scripts/analyze_run.py . convnext_asl_v2 cuda
```

Data is not committed (competition data, and the derived split CSVs are 15-29 MB). Every split CSV is
regenerated deterministically by `make_subset.py` (seed 42). Their sha256 values are recorded in
`docs/evaluation/models/convnext_tiny_asl.md`, and `train.py` stores the hash in every checkpoint.

Tests (CPU): `python -m pytest tests` (`test_resume.py` trains a tiny model for a few steps).

Resume details: `--resume` and `--init-from` are mutually exclusive. Resume refuses a different model, img size, class count or subset CSV (sha256); raising `--epochs` rebuilds the cosine schedule (warning). Resume is bit-exact only with `--workers 0` (persistent DataLoader workers are not re-created with their old RNG state; with workers > 0 it is statistically equivalent). On resume `--model` / `--img-size` default to the checkpoint's, and the saved args that override the CLI are printed. `last.pt` / `best.pt` / JSON files are written atomically (tmp file + fsync + replace). `predict.py` warns loudly for a checkpoint without a holdout decision (e.g. `last.pt`): run `finalize.py` first.

Notes
- Epochs are selected by micro-F1 at the best global threshold on val. After training, the holdout (natural class prior, never trained on) is split 50/50: thresholds are tuned on one half and scored on the other. Per-class thresholds are kept only if they beat global-only on the report half (`threshold_mode` in `final_eval.json`, `thresholds.json` and the checkpoint).
- The 50-per-class cap is a soft target (see `scripts/make_subset.py` docstring).
- Preprocessing lives only in `scripts/preprocess.py` (`PREPROCESS_VERSION`).
- Model contract: `contracts/models/convnext_tiny_asl.md`; evaluation record (results of run `convnext_asl_v2`, findings, candidate sets): `docs/evaluation/models/convnext_tiny_asl.md`; per-class comparison of the candidate sets: `docs/evaluation/subset_comparison.csv`.
