# Research evidence audit — 20 December 2026

The published flood-capable image baseline has now been obtained and evaluated. Recording metadata remains unverified. These results strengthen the research record but do not complete the proposal's two hypotheses.

## Current findings

| Item | Evidence | Status |
|---|---|---|
| Per-video recording location and capture time | Audited all 21 clip folders and image EXIF; 20 MP4s available. Dataset paper supplies a city and light/dark conditions, not per-clip capture times/coordinates. | Not recovered; 0 videos eligible for genuinely matched weather |
| Source account | Dataset paper identifies `@ParepareInformasi`, with collection by permission. | Dataset-level source established; individual post links absent |
| Embedded proposal links | CP1 proposal links to the Mendeley dataset and V-FloodNet paper; the Chapter 1 draft also links public river-monitoring sites. Neither contains original Instagram clip links. | Checked, including DOCX hyperlink relationships |
| Flood-capable checkpoint | Author-published V-FloodNet image model: LinkNet with EfficientNet-B4, trained for RGB water segmentation. Original and derived state-dict checksummed. No training performed. | Available as an external benchmark |
| Controlled fine-tuning hypothesis | Existing YOLO was initialised from COCO. V-FloodNet uses a different architecture and training history. | Still requires a controlled experiment or an explicit supervisor-approved methodology revision |

The MP4 creation dates that are present are in August 2023. The 110 image date tags are generic processing-time tags, not `DateTimeOriginal`; no image recording GPS was found. Do not substitute these dates, date-like clip IDs, Instagram upload times, or a Parepare city centroid for recording evidence. The missing source MP4 is `2023020201.mp4`. One image, `2023020107_020.png`, is unreadable and remains excluded from usable feature extraction.

Seven-image frame-matching diagnostics suggest a constant 0.1-second interval for two clips only (`2023020102`, `2023033002`). These are candidates, not verified timings; all other clips require timing review. No timing candidate was promoted into the review sheet. A configured 2 Hz extraction setting does not establish how this externally prepared dataset was sampled.

## External segmentation benchmark

Both models were evaluated on the same 560 held-out frames from videos `2022111801`, `2022111804`, `2023033003`. The existing seeded video split was preserved. Pixel confusion counts are pooled over frames; these are flood-positive IoU/F1, not class-averaged mIoU or classification Macro F1.

| Model | IoU | F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Published V-FloodNet image component, unchanged weights | 0.7772 | 0.8746 | 0.9545 | 0.8071 |
| Current FloodSight YOLOv8n-seg | 0.5850 | 0.7382 | 0.9033 | 0.6241 |

V-FloodNet scores higher overall. FloodSight scores higher on one of the three test videos; per-video and per-frame results are saved rather than reporting only pooled results. The current FloodSight scores reproduce the earlier saved evaluation. Checkpoint and test-data hashes were unchanged throughout this run.

This is **an external model comparison**, not proof that fine-tuning helps or hurts. Architecture, training data, input size and postprocessing differ. The external model labels visible water, including permanent water. A complete item-level training-source manifest was not supplied with the checkpoint, so individual-image/event non-overlap has not been independently proven. The test split is by video, not verified event. These limitations must accompany the scores.

The baseline uses the author's 416×416 RGB preprocessing, ImageNet normalization, 0.5 rounding threshold and largest-water-component postprocessing. The author's empty-mask edge case was corrected so an empty prediction remains empty rather than becoming all water. Thresholds and preprocessing were fixed before looking at test scores. Example images use the middle indexed frame of each test clip, selected before inference; columns are raw image, ground truth, baseline, FloodSight. This benchmarks the **image component**, not the complete temporal V-FloodNet system or its water-depth estimation.

## What closes the recording-metadata gap

Use `data/source_metadata.review.csv`, one row for each of the 21 clip IDs. Keep unknown fields blank. A reviewer must inspect evidence and fill:

- Recording coordinates and location evidence, with uncertainty documented in notes.
- Capture date/time and IANA timezone, and recording-time evidence. `recorded_at` must refer to numbered frame `000`, not necessarily the beginning of a trimmed source video. Date-only or light/dark information cannot support an hourly match.
- A real event ID and event evidence linking clips from the same flood event.
- Frame interval and timing evidence, including trimming, speed changes, cuts, duplicate frames and initial offsets. An irregular sequence cannot be represented as a constant interval; it needs per-frame timestamp support before fusion.
- A provenance reference, reviewer name and review date; set `verification_status` to `verified` only after checking the evidence.

The validator checks completeness, ranges and event separation; it does not authenticate a person's evidence. If author-confirmed event IDs cross the current train/validation/test partitions, rebuild the event split and retrain segmentation before claiming held-out-event classifier performance. Do not simply relabel already-seen frames as test data.

The prepared author-request draft is in `docs/metadata-author-request.md`. It has **not been sent**. If the dataset authors did not retain these facts, keep this dataset for segmentation and collect a separate, provenance-recorded fusion dataset. Record camera coordinates, capture timestamps/timezone, event IDs, frame presentation times and original-file checksums at capture. Include several independent events and non-flood scenes, and freeze held-out events before training. A handful of adjacent clips from one storm will not supply independent weather observations.

## Reproduce the audit and validation

From the FloodSight project directory:

```bash
.venv/bin/python -m src.research.audit_metadata --raw data/raw --output reports/research_gap_audit/NEW_AUDIT/metadata
.venv/bin/python -m src.research.recover_timing --raw data/raw --output reports/research_gap_audit/NEW_AUDIT/metadata
.venv/bin/python -m src.research.verify_metadata --review data/source_metadata.review.csv --report reports/metadata-validation.json
```

The final command exits with status 2 for the current incomplete sheet and exports nothing. Once every row has been reviewed and valid, export to a new file:

```bash
.venv/bin/python -m src.research.verify_metadata --review data/source_metadata.review.csv --output data/source_metadata.csv
.venv/bin/python -m src.features.build_table --metadata data/source_metadata.csv
.venv/bin/python -m src.classifier.train --features data/processed/features_matched.csv
```

The importer preserves an existing approved metadata file. The feature builder and grouped experiment retain their existing weather/event checks. No matched table or new classifier has been created in this audit.

## Reproduce the external benchmark

The archived baseline dependencies are isolated from the app's environment. Use the existing application Python/torch:

```bash
.venv/bin/python -m pip install --no-deps --target .research-deps -r requirements-research.txt
PYTHONPATH="$PWD/.research-deps:$PWD" .venv/bin/python -m src.research.external_baseline --weights models/research_baselines/vfloodnet_linknet/link_efficientb4_state_dict.pt --source-manifest models/research_baselines/vfloodnet_linknet/download-manifest.json --output reports/external_baselines/NEW_RUN
```

Use a new output directory. No weights are downloaded automatically during evaluation. The preparation scripts retrieve a pinned author's archive member, verify its bytes and ZIP CRC, then convert its tensors using PyTorch's restricted weights-only loader and a finite inspected layer whitelist. Two deterministic inputs produced bit-identical outputs before and after conversion. No baseline training, checkpoint tuning, application-model replacement or activation occurred.

If preparing the checkpoint on a new machine, use a new destination:

```bash
.venv/bin/python scripts/research/download_baseline.py --output models/research_baselines/vfloodnet_linknet
PYTHONPATH="$PWD/.research-deps:$PWD" .venv/bin/python scripts/research/convert_baseline.py --directory models/research_baselines/vfloodnet_linknet
```

The full proposal runner still reports its original pending conditions: it expects a comparable YOLO checkpoint and genuinely matched metadata. Its historical reports have not been edited to mark this separate benchmark as full research completion. For a controlled domain-adaptation experiment, train a flood-capable YOLO on documented independent source data, freeze and evaluate it, then fine-tune a separate copy from that same checkpoint using only the target training partition and re-evaluate on the same untouched event test set. The current COCO-initialised target model cannot be presented as that paired experiment.

## Sources and usage

1. [Intizhami et al., dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10661843/), Data in Brief 51 (2023), 109768. CC BY. Describes source account, light/dark conditions and the 21 clip IDs.
2. [Mendeley dataset V3](https://data.mendeley.com/datasets/3kzr8mt8s2/3), as cited by the proposal. [V5](https://data.mendeley.com/datasets/3kzr8mt8s2/5) has an updated six-class description. The locally installed version has not been proved by publisher checksums; the audit freezes the actual local files instead of silently upgrading them. Publisher file-list requests failed during this audit; no claim is made that every publisher-side file was inspected.
3. [Liang et al., V-FloodNet paper](https://www.sciencedirect.com/science/article/pii/S1364815222002869), Environmental Modelling & Software 160 (2023), 105586. Its code/data availability statement permits academic research; the repository has no general redistribution license. Keep downloaded weights local; do not infer permission for unrestricted redistribution.
4. [Official V-FloodNet source](https://github.com/xmlyqing00/V-FloodNet), source revision `60c30fbac9d264d020148780504871556285f455`; [author's checkpoint archive](https://huggingface.co/xmlyqing00/V-FloodNet/tree/a0b9c2de193de188434220949f10da84e61844cb), revision pinned in the download manifest.

This audit does not establish future-flood prediction accuracy, independent severity labels or Malaysian generalisation. The existing proxy-weather finding remains unchanged.
