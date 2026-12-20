# FloodSight — Results Summary

## Hypothesis 1: Fine-tuning helps

> A YOLOv8-seg model fine-tuned on flood data beats the pre-trained baseline (IoU, F1, precision, recall).

COCO-pretrained YOLOv8-seg has no water/flood class, so a literal zero-shot COCO
baseline cannot produce a flood mask at all (trivial IoU=0 — not a meaningful
comparison). The baseline was instead operationalized as **training from
random-initialized weights** vs **training from COCO-pretrained weights**, both on
identical flood data, epochs, and augmentation — directly testing whether transfer
learning helps.

| Variant | IoU | F1 | Precision | Recall | N images |
|---|---|---|---|---|---|
| scratch (random init) | 0.067 | 0.126 | 0.644 | 0.070 | 560 |
| pretrained (COCO → fine-tuned) | **0.585** | **0.738** | **0.903** | **0.624** | 560 |

**Result: strongly confirmed.** The scratch model essentially fails to learn flood
segmentation under the training budget used (20 epochs, CPU-only — see
Implementation Notes). The pretrained/fine-tuned model reaches a strong, usable
IoU of 0.585 with high precision (0.90). Transfer learning is doing substantial,
measurable work here.

See `reports/phase2_segmentation/` for the full metrics and comparison chart.

## Hypothesis 2: Fusion helps

> An XGBoost classifier using visual + weather features beats visual-only and
> weather-only (ablation study).

| Variant | Accuracy | F1 (macro) | Precision (macro) | Recall (macro) |
|---|---|---|---|---|
| visual_only | 0.996 | 0.995 | 0.992 | 0.998 |
| weather_only | 0.361 | 0.260 | 0.403 | 0.426 |
| fused | 0.996 | 0.995 | 0.992 | 0.998 |

**Result: not supported.** Fused ties visual-only exactly on the held-out test
set. This is a genuine finding, not a bug — traced to two design factors:

1. **Label construction.** Risk labels are `max(coverage_level, rate_level,
   rainfall_level)` — worst-case across three independently-thresholded signals.
   Coverage is frequently "high" on its own in this flood-heavy dataset (median
   coverage 43%, high-threshold 35%), so coverage/rate alone already determine
   the label in the large majority of frames.
2. **Weather-proxy limitation.** Real per-frame weather could not be joined to
   this dataset (no reliable video timestamps/geolocation — see Data Notes), so
   rainfall is a single constant value per video, not a real-time signal. It
   cannot explain any frame-to-frame label variation the way coverage does.

Feature importance on the fused model confirms this: `coverage_roll_mean` ≈ 90%
of gain, `rate_of_change` ≈ 8%, `rainfall_mm_per_hr` ≈ 2%. The weather-only model
actually performs *worse than a majority-class baseline* (36% vs. ~70% from
always predicting "high"), since a single per-video constant carries no
information about which specific frame is being classified.

**This should be reported as a critical limitation, not concealed.** The
risk-threshold values were deliberately left untouched after this result
emerged — recalibrating them to manufacture a "fusion wins" outcome would be
circular. A genuine test of hypothesis 2 would need real per-frame/per-event
weather data, which this dataset does not provide.

See `reports/phase4_classifier/` for confusion matrices, per-class metrics, and
the feature-importance plot.

## Implementation notes worth citing in the report

- **MPS (Apple GPU) is unusable for this task on this hardware/software
  combination**: a PyTorch `.view()`/stride RuntimeError during the
  segmentation loss backward pass, confirmed not fixable via config after
  upgrading Ultralytics. Training ran CPU-only.
- Given CPU-only training cost (~18 min/epoch on the full 2785-frame train
  set), train/val frames were subsampled to every 4th frame per video (cuts
  redundancy between near-duplicate consecutive video frames) and epochs cut
  50→20. The **test set was left full and unsampled** for a more rigorous
  final evaluation, since inference is cheap regardless of training speed.
- The Mendeley dataset had several data-quality quirks handled explicitly in
  the pipeline (see `config.yaml` comments and `src/data/discover.py`): mixed
  image file extensions in one video, ~185 orphan annotation frames with no
  matching image, one corrupt image file, and ~10% of frames having a mask
  resolution slightly different from their paired image.
- Training-time rainfall is a documented proxy: real historical Klang Valley
  precipitation (Jan-Mar 2023, Open-Meteo archive), rank-matched to each
  video's mean flood severity, restricted to hours with nonzero recorded
  rainfall (assigning most real flood-event videos a 0mm/hr reading would be
  implausible). Flagged `rainfall_is_proxy=True` in `data/processed/features.csv`.
