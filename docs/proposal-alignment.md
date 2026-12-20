# Proposal alignment

The implemented scope is video-based flood detection, coverage/change extraction, weather fusion, severity classification, configurable alerts and web delivery. Future flood forecasting, depth estimation and a municipal CCTV rollout remain outside this implementation.

The user-requested Malaysia overview extends the interface with an upload-free public river-monitoring map. It is separate from the proposal's trained visual/weather pipeline: station markers come from JPS / Public InfoBanjir, not nationwide YOLO inference. River warning levels do not establish confirmed flooded areas. This addition should be described explicitly in the final report's scope and architecture.

| Proposal function | Implementation | Remaining evidence or dependency |
|---|---|---|
| Flood/non-flood segmentation | Existing fine-tuned YOLO model and overlay, original video shown alongside | Broader scene/domain validation; models unchanged |
| Coverage and change | Coverage percentage and derivative using elapsed source time, trends | Moving camera views can change image coverage independently of water movement |
| Weather fusion | Source time/location inputs, consistent latest-completed-hour matching during training and inference, coordinate/time provenance, reusable visual tables and visual-only fallback | Verified recording metadata is still needed; gridded weather is not local gauge rainfall |
| Low/Medium/High classification | XGBoost training and model-set activation, artifact integrity checks, matching visual fallback, separate editable rule output | Deployed models remain legacy until a matched-weather experiment is completed and activated |
| Configurable dashboard | React + FastAPI, WebSocket updates, video/sample/stream sources, start/stop, threshold alerts, saved analyses and CSV | Actual stream availability depends on the user's camera; public deployment requires a separate deployment design |
| Fair fusion ablation | One-command experiment runner, grouped tuning, preserved segmentation test partitions, identical held-out rows, per-frame predictions, folds, metrics and model hashes | Proxy comparison rerun with grouped tuning; genuinely matched data is still needed. A positive fusion effect is not guaranteed |
| Baseline comparison | Author-published V-FloodNet image checkpoint acquired and evaluated on all 560 held-out frames; IoU 0.7772/F1 0.8746 versus evaluated YOLO 0.5850/0.7382; separate Research-tab results and saved hashes | This is an external comparison across architectures, not a controlled fine-tuning ablation. Full training-source non-overlap and event identities remain unverified; see docs/research-evidence.md |

## Evidence required before calling the full research objective complete

The [controlled YOLO experiment](controlled-yolo-experiment.md) now provides an isolated source-training, checkpoint-freezing, multi-seed target-fine-tuning and paired-evaluation workflow. Its prepared plan remains waiting for reviewed independent source data and verified target event groups; no controlled research result is claimed yet. Event confirmation is sufficient for segmentation preparation; full time/location metadata is still required for weather fusion.

The 20 December 2026 [research audit](research-evidence.md) found no usable capture-time/location metadata in the proposal or local dataset. It adds a per-video evidence review sheet, validator, author-request draft and reproducible external baseline. It preserves historical runs and deployed models; it does not mark the original research hypotheses complete.

1. Recording provenance establishing actual place, start time, timezone and frame timing for each fusion-training source.
2. Sufficient independent events and classes for event-grouped tuning and held-out evaluation. Frames from the same event must stay together. Final test events must also be unseen by segmentation training.
3. Reproducible segmentation metrics, per-class classifier precision/recall/F1 and confusion matrices, and video-only/weather-only/combined comparisons on the same held-out events.
4. Clear separation between agreement with constructed severity rules and independent evidence of useful real-world severity assessment. Add non-flood and difficult-visibility scenes and independent grading where possible.
5. Measured processing throughput on the demonstration hardware before describing operation as real time.

The new research run contains a fresh full segmentation evaluation and grouped XGBoost ablation on the available proxy-weather data. Historical reports and deployed weights are preserved. Research & limitations shows current results and remaining dependencies without treating proxy weather or unsupported class labels as completion of the original research hypothesis.
