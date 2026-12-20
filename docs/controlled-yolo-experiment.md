# Controlled YOLO fine-tuning experiment

The new workflow compares **the same flood-trained YOLOv8n-seg checkpoint before and after target-domain fine-tuning**. Each target seed starts from a separate copy of that frozen checkpoint. The model graph, binary flood class, test frames, confidence threshold, image size and evaluation procedure remain the same. Validation selects the fine-tuned checkpoint; test results are computed after every training seed has finished.

This workflow is prepared, with a saved readiness report at `reports/controlled_yolo/20261220_preparation/`. No real research training has been started. Two dependencies remain: reviewed independent source data for the starting flood model, and confirmed event groups for the target videos. The published V-FloodNet image model remains a separate external benchmark because it uses another architecture.

## Inputs needed

| Input | Purpose | Current state |
|---|---|---|
| Independent flood segmentation dataset | Train the starting binary flood YOLO without any target footage | Not supplied |
| Source provenance review | Establish dataset origin, reuse terms, flood-label meaning, initialization origin and target-data exclusion | Blank example in `configs/source_provenance.example.json` |
| Local generic YOLOv8n-seg COCO checkpoint | Initialize source pretraining; the source-trained flood model becomes the baseline | `yolov8n-seg.pt` exists locally |
| Target event review | Keep every clip from the same flood event in one partition | 21 unverified rows in `data/segmentation_events.review.csv` |

Segmentation requires event identity/evidence, a named reviewer and review date. It does **not** require weather timestamps or coordinates. Confirming event groups can therefore unblock this experiment before complete weather metadata arrives. The event-review CSV is separate from the recording-weather review CSV.

At least three confirmed events are required for nonempty train/validation/test partitions; that minimum is a software requirement, not evidence of adequate research sample size. More independent events improve the evaluation. Do not derive event IDs from filename date prefixes. Clips from the same underlying event, including reposted scenes, must stay together.

## Fixed default protocol

`configs/controlled_yolo.yaml` records the prepared settings:

- YOLOv8n-seg with a single `flood` class; source pretraining seed 42.
- Target seeds 42, 43 and 44, each starting from the identical source checkpoint.
- Maximum 20 epochs per training run, validation early stopping, batch 16, 640-pixel inputs, CPU, AMP off, AdamW with initial learning rate 0.001.
- Horizontal flip and value-channel jitter; other configured geometry/mix augmentations and implicit Albumentations transforms are disabled. Full effective trainer arguments are saved.
- Event-level split using seed 42 and the central train/val/test proportions. Training uses every fourth valid frame per video; validation and test retain all valid frames.
- Identical prediction settings for both checkpoints: confidence 0.25, NMS IoU 0.7, maximum 300 detections, no test-time augmentation.
- Flood-positive pixel IoU, F1, precision and recall, with raw confusion counts, per-frame and per-video/event results. These are not class-averaged mIoU or classifier Macro F1.

Three target seeds mean three separate fine-tuning runs. Starting a full CPU training job is a separate action from preparing the plan. Edit settings in a **new** experiment configuration before preparing a new plan; existing plans and outputs are preserved.

## 1. Review and train the source baseline

Provide an independent, locally available dataset in YOLO segmentation format: one class called `flood`, positive flood polygons in both train and validation, and matching `images/` and `labels/` directories. Empty labels are allowed for non-flood images. Box-only labels are rejected. Define what counts as floodwater, especially permanent water, before selecting a source dataset. No source dataset has been silently selected or downloaded.

Supported source YAML:

```yaml
path: /absolute/path/to/independent_source_dataset
train: images/train
val: images/val
nc: 1
names: [flood]
```

Copy `configs/source_provenance.example.json` to a local review file and fill every field from evidence. Set `target_dataset_excluded` to true only after reviewing the source material, its initial checkpoint and possible target-scene overlap. The program records this attestation; it cannot authenticate it.

The following command **starts source training** after local checks pass:

```bash
.venv/bin/python -m src.research.controlled_yolo train-source \
  --config configs/controlled_yolo.yaml \
  --data /absolute/path/to/independent_source_dataset/data.yaml \
  --provenance /absolute/path/to/source_review.json \
  --init-weights yolov8n-seg.pt \
  --output models/controlled_sources/SOURCE_RUN
```

The source train/validation directories must be distinct. Both are checked against **all** local target images. Byte-level and decoded-image hashes catch exact copies and metadata-only changes. They do not detect every edited or recompressed duplicate, so human provenance review remains necessary. Source images/labels are copied into an isolated training layout before use; source test data is unused. Validation selects `best.pt`, which is copied to `baseline.pt` and recorded in `source_manifest.json` with hashes, dataset inventory, provenance and software versions.

The source baseline must be generated by this source-only workflow. The existing Parepare-trained deployment weights cannot serve as an independent starting baseline. Checkpoint and source-data files are checked for changes. Generic COCO weights have no flood class and are not accepted as the binary flood baseline.

## 2. Prepare the target comparison

Complete `data/segmentation_events.review.csv` using confirmed event evidence. Its columns are:

`video_id,event_id,event_evidence,verified_by,verified_at,verification_status`

Leave unknown fields blank. Set `verification_status` to `verified` only after reviewing the evidence. Then prepare a **new** plan:

```bash
.venv/bin/python -m src.research.controlled_yolo prepare \
  --config configs/controlled_yolo.yaml \
  --events data/segmentation_events.review.csv \
  --source-manifest models/controlled_sources/SOURCE_RUN/source_manifest.json \
  --output reports/controlled_yolo/NEW_PLAN
```

Preparation performs no training or inference. With missing evidence it saves `prepared_waiting_for_evidence`, lists the blockers and creates no trainer dataset. A ready plan freezes the event review, protocol, source checkpoint, implementation hashes, software versions, raw target frame/mask hashes and copied training-label hashes. Unreadable pairs are explicitly excluded.

The new partition is built from verified events and is independent of the old video split. The number of test frames will be determined by the confirmed event groups; it is not automatically the earlier 560-frame test set. Source-only initialization and fresh target training are required so the new test events have not already been used for learning or checkpoint selection. Test images are absent from the trainer dataset and its YAML.

## 3. Run the ready plan

This command **starts target fine-tuning and evaluation**:

```bash
.venv/bin/python -m src.research.controlled_yolo run \
  --plan reports/controlled_yolo/NEW_PLAN
```

A waiting plan is rejected before training starts. Each seed loads `baseline.pt`; a training-start callback verifies every learned parameter matches the frozen source model before the first optimization step. A class-head reset or unintended initialization aborts the run. The actual graph, scale and parameter shapes must match before/after, including legacy YOLOv8 nano checkpoint metadata.

The baseline checkpoint is preserved. Fine-tuned checkpoints, trainer arguments and initialization traces remain inside the plan directory. A run lock prevents accidental reuse; failed attempts are retained and a new plan is required for a retry. No deployed segmentation or severity model is changed or activated.

Outputs include `comparison.json`, a readable `comparison.md`, `per_frame.csv`, `per_video_and_event.csv`, training logs/checkpoints and hashes. Per-seed results and mean/sample SD are saved, with signed changes from the baseline. Negative or zero changes are retained. Seed SD measures training variation; it is not an event-level confidence interval or a statistical-significance result.

## Interpretation and verification

Historical results from this dataset have already been inspected. A new event split does not make those observations a pristine prospective holdout. For stronger generalisation claims, freeze additional independent events before model selection. Source/event evidence, near-duplicate scenes and the small number of independent events remain human research responsibilities.

A one-epoch source-training → frozen-baseline → one-epoch target-fine-tuning → paired-evaluation check is run on synthetic images solely to verify the implementation. Those artifacts use `purpose: software_test` and status `software_verification_only`; they are not flood-performance evidence and cannot be imported into a `purpose: research` plan.

Implementation uses the installed Ultralytics/PyTorch versions, with checkpoint training and prediction behavior checked against [Ultralytics training documentation](https://docs.ultralytics.com/modes/train/) and [segmentation documentation](https://docs.ultralytics.com/tasks/segment/). The resulting experiment tests domain adaptation for segmentation; weather fusion and independent severity evaluation remain separate.
