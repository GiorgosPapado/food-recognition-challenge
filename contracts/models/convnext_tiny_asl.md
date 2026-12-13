# Model contract: convnext_tiny_asl

- Task: multi-label food classification (498 classes), metric micro-F1.
- Backbone: timm `convnext_tiny.fb_in22k_ft_in1k`, head replaced with 498 outputs; trained with Asymmetric Loss (gamma_neg=4, gamma_pos=0, clip=0.05).
- Input: RGB image, preprocessing `PREPROCESS_VERSION = v1-exif-rgb-resize-square-lanczos-imagenet` (`scripts/preprocess.py`): EXIF transpose, RGB, plain resize to 384x384 (no crop/pad), ImageNet mean/std. Must match between train and predict.
- Output: 498 logits; apply sigmoid. Label = prob >= per-class threshold; if none, the argmax class (top-1 fallback).
- Classes: column names "0".."497" of `data/subset_split.csv` = IDs in `categories_new.csv` (id -> name stored in the checkpoint as `class_ids` / `class_names`).
- Thresholds: 498 values in `runs/<run>/thresholds.json` and checkpoint key `thresholds` (global value in `threshold`). They are tuned on one half of the natural-distribution holdout and scored on the other half; `threshold_mode` is `per_class` only if that beats global-only on the report half, else every class has the global value. Classes with fewer than `--min-val-pos` (8) tune-half positives keep the global value. If the holdout is missing, tuning falls back to val (biased; loud warning, `source` recorded). The val split is class-balanced, so thresholds tuned on it are not trusted.
- Fallback rule: `top1_if_empty` (image with no class above threshold gets its argmax).
- Checkpoint (`runs/<run>/best.pt`, `last.pt`; load with `weights_only=True`, plain types and tensors only): `model_state, model_name, img_size, num_classes, epoch, threshold, thresholds, threshold_mode, final_eval, class_ids, class_names, preprocess_version, fallback_rule, subset_csv_sha256, seed`.
- Extra checkpoint keys: `init_from`, `init_from_sha256` (set by `--init-from`; empty otherwise). `last.pt` additionally stores `optimizer, scheduler, scaler, best_f1, rng, args, f1_global` for `--resume` (still plain types and tensors, loadable with `weights_only=True`). `best.pt` has `final_eval == {}` until train.py's final step or `scripts/finalize.py` fills it; `predict.py` warns when it is empty.
- Submission: `scripts/predict.py` writes `submission.csv` (Filename + 498 0/1 columns in `class_ids` order); optional TTA = mean over 4 rotations by 90 degrees.
- Epoch selection: micro-F1 at the best global threshold on val.
- Known limitation: image-level split, near-duplicates not checked.
- Weights license: UNVERIFIED. Not checked (no network access during build). Check the timm model card for `convnext_tiny.fb_in22k_ft_in1k` (the ConvNeXt reference code is MIT-licensed upstream, but the pretrained-weights terms and the ImageNet-22k data terms must be confirmed) before any redistribution. Do not commit weights.
