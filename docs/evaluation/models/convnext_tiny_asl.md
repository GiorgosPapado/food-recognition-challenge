# Evaluation: convnext_tiny_asl

## Run `convnext_asl_v2`, the first full run and the baseline

| Field | Value |
|---|---|
| Run name | `convnext_asl_v2` |
| Date | 2026-12-13 |
| Preprocess version | `v1-exif-rgb-resize-square-lanczos-imagenet` (384×384) |
| Subset CSV | `data/subset_split.csv` (default strategy, seed 42, soft cap 50/class, val-frac 0.2, holdout 3000), sha256 `47ab35e1b48d2cfdf861591ffc5f5eec0da457ae5fb039735a4cc7f29f28e26e` |
| Data sizes | train 9,235 / val 2,340 / holdout 3,000 |
| Hardware / software | RTX 3060 Laptop 6 GB **capped at 20 W by the firmware** (about 6 img/s), torch 2.14.1+cu130, timm 1.0.32 |
| Args | `convnext_tiny.fb_in22k_ft_in1k`, ASL (γ−=4, γ+=0, clip 0.05), batch 16 × accum 2, AdamW lr 2e-4 (head ×10), wd 0.05 (none on norm/bias), clip 1.0, 1 warmup epoch + cosine, bf16, 10 epochs planned, augmentation: rot90 + ±15° rotation + brightness/contrast 0.2 |
| Stopping | stopped after epoch 6 by the rule "stop at 6 unless epoch 6 is a new best" |

### Per epoch (val, class-balanced, global threshold)

| Epoch | Train loss | Val loss | Thr | Val micro-F1 | P | R |
|---|---|---|---|---|---|---|
| 1 | 4.06 | 2.76 | 0.54 | 0.270 | 0.29 | 0.25 |
| 2 | 2.45 | 2.47 | 0.53 | 0.352 | 0.38 | 0.33 |
| 3 | 1.92 | 2.51 | 0.58 | 0.381 | 0.42 | 0.35 |
| **4** | 1.43 | 2.91 | 0.65 | **0.389** | 0.44 | 0.35 |
| 5 | 0.95 | 3.79 | 0.67 | 0.386 | 0.45 | 0.34 |
| 6 | 0.56 | 5.45 | 0.68 | 0.382 | 0.45 | 0.33 |

### Final (best.pt = epoch 4, `finalize.py`)

| Metric | Value |
|---|---|
| threshold_mode chosen | `per_class` |
| Holdout tune-half micro-F1, global threshold 0.73 | 0.425 |
| **Holdout report-half micro-F1, global threshold** | **0.405** |
| **Holdout report-half micro-F1, per-class thresholds** | **0.452** (the unbiased number to compare runs with) |
| Train sample (1,500) micro-F1, final thresholds | 0.745 (P 0.73, R 0.76) |
| Val micro-F1, final thresholds | 0.369 (P 0.41, R 0.33; thresholds tuned for the natural prior, not for the balanced val) |
| Holdout all 3,000 micro-F1, final thresholds | 0.481 (P 0.44, R 0.53; optimistic, because half of it tuned the thresholds) |
| Test: predicted labels/img, top-1-fallback share, mean max-prob | 1.88, 0.18, 0.793 (val 2.06 / 0.18 / 0.798; holdout 1.76 / 0.17 / 0.789): no shift detected |
| Test-time augmentation (--tta) | not evaluated |
| Public leaderboard micro-F1 | not submitted |

### Findings
- **Overfitting:** train F1 0.75 against val 0.39. Val loss doubled from epoch 4 to 6. About 9k images is too little for this model with only mild augmentation.
- **The frequent classes were starved by the 50/class soft cap.** They carry most of the micro-F1 on natural data, yet water had 99 of 2,928 images in training and coffee 78 of 1,406. On the holdout these classes have good recall (0.65–0.90) but low precision (bread-white 0.37, bread-wholemeal 0.36, coffee 0.41). The model also over-predicts: 1.76 labels/img against 1.46 true.
- **The training prior does not match the natural one:** 2.5 labels/img and 70% multi-label in training, against 1.46 and 27% on the holdout.

These led to two larger candidate sets (`--boost-min-total 500 --boost-extra 300`, and `--strategy alt`). They are compared in `docs/evaluation/subset_comparison.csv` and with `scripts/compare_subsets.py`.

| Candidate set | sha256 | train / val |
|---|---|---|
| `data/subset_split_boost.csv` | `5c9a7a770f5a11b378977901090c9cf451dda5272a97402af94f81846d703f55` | 13,917 / 3,508 |
| `data/subset_split_alt.csv` | `00e6010abc0dae294bc2b37f080f81573b879317061ab158b70fccb7ad3ae723` | 20,228 / 5,090 |

All three sets share the identical 3,000-image holdout, so the holdout report-half F1 is comparable across runs.

## Limitations
- The split is image-level.
- Near-duplicates: `scripts/check_duplicates.py` (an 8×8 average hash, a coarse check) found exact matches for 6 of 2,340 val images and near matches (distance ≤ 4) for 172; for the holdout, 3 of 3,000 exact and 242 near. Hash matches are candidates, not confirmed duplicates.
- Val is used for epoch selection. The holdout half used for the threshold decision is disjoint from the half used for tuning.
- The holdout is "natural minus subset", so it has fewer labels per image than the full data (1.46 vs 1.76). Its F1 is a guide, not a test estimate.
