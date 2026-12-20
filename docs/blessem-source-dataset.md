# Independent source dataset for the YOLO baseline

**BlessemFlood21** is selected for source pretraining. The publisher documents an aerial survey of Erftstadt-Blessem, Germany, during the July 2021 flood. It supplies a georeferenced three-channel RGB mosaic and aligned binary water masks. The target Flood Amateur Video dataset is documented as footage from Parepare, Indonesia. This clear geographic provenance is the main reason for selecting Blessem over mixed internet-image collections.

The dataset is distributed by Fraunhofer under **CC BY-NC-SA 4.0**. This setup retains that license and attribution for converted assets. The dataset license differs from the journal article's license. Source: [publisher record and license](https://fordatis.fraunhofer.de/handle/fordatis/379?locale=en&mode=full).

The masks label **visible water, including natural water bodies and floodwater**. NIR imagery assisted the authors' human-in-the-loop annotation; the learning input here is RGB only. The internal YOLO class name `flood` is an alias for that positive water label. It does not mean every positive pixel is newly inundated ground. This is aerial water-extent pretraining followed by adaptation to Parepare flood footage, with a difference in viewpoint and label definition. Source: [dataset paper, sections 2–3](https://arxiv.org/html/2407.05007v1).

## Selection rationale

| Candidate | Assessment |
|---|---|
| BlessemFlood21 | Selected: documented German event, true RGB input, binary masks and a public publisher download with file checksums. One aerial event and natural-water positives remain limitations. |
| FloodNet | Strong documented US provenance, but natural water, flooded roads and flooded buildings are separate classes. A naive binary merge would change the intended visible-water target. |
| Flood Area Segmentation | Small binary RGB dataset, with less precise per-image event/location provenance for establishing independence. |
| Flood Master/FloodSeg | Combines source collections and has a written access/license workflow; less direct for an immediately reproducible setup. |

## Reproduce preparation

From the FloodSight directory, install the optional geospatial reader separately from the app environment:

```bash
.venv/bin/python -m pip install --no-deps --target .dataset-deps -r requirements-datasets.txt
.venv/bin/python -m src.research.fetch_blessem --output data/external/blessemflood21/raw
PYTHONPATH="$PWD/.dataset-deps:$PWD" .venv/bin/python -m src.research.prepare_blessem \
  --rgb data/external/blessemflood21/raw/ortho_blessem_20210718_rgb_v.01.24.tif \
  --mask data/external/blessemflood21/raw/ortho_blessem_20210718_mask_v.01.24.tif \
  --output data/external/blessemflood21/yolo \
  --target-raw data/raw \
  --initial-weights yolov8n-seg.pt
```

The two rasters total about 3.2 GB. Existing complete files must pass the publisher's byte counts and MD5 checksums. The reader additionally records SHA-256 hashes. The publisher ignores byte-range download requests; interrupted files stay visibly incomplete rather than being registered as complete rasters. Use a new conversion output directory for a repeat experiment.

## Conversion decisions

The supplied RGB pixels are **16-bit**, so the adapter explicitly converts them to 8-bit images for YOLO. Per-channel 2nd/98th percentile limits are fitted on valid training-tile pixel samples only, then frozen for validation. Validation and Parepare images do not influence the intensity limits. Band order, image/mask dimensions, CRS and geotransform must match; source mask values must be exactly 0/1.

The adapter:

- Extracts non-overlapping 512×512 windows. Incomplete edge strips are dropped and their dimensions recorded.
- Excludes tiles with less than 99% valid RGB coverage. It treats all-channel-zero pixels as missing coverage, in addition to the raster validity mask.
- Assigns whole 8×8-tile geographic blocks to source train/validation, using seed 42 and a 20% validation fraction stratified by source water presence.
- Removes training tiles within one tile of validation tiles. This creates a spatial gap; source validation remains within the same flood event.
- Checks exact decoded-image duplicates and preserves binary masks alongside the YOLO labels.
- Represents holes using retraced, water-only polygon bridges rather than filling non-water islands. Every retained mask must achieve at least 0.99 pixel IoU after polygon rasterization. Low-fidelity/unrepresentable tiles and tiny removed components are recorded rather than silently labelled as background.
- Writes normalized coordinates with enough precision for the 512-pixel grid. Ultralytics still resamples polygons and predicts instance masks during training; conversion fidelity is not model accuracy.

The preparation log records rejected tiles, the spatial buffer, intensity limits, original-file hashes and conversion software versions. The local audit then checks the actual exported YOLO labels and compares exact file/decoded-image hashes against all readable Parepare image/annotation pairs. Exact matching does not detect every recompressed or edited duplicate; geographic independence relies on the documented source origins as well.

No source event is held out for a claim of cross-event source generalisation: Blessem supplies one event. Source validation is for checkpoint selection only. The later paired experiment must use verified, separate Parepare event groups.

## Train the source baseline after reviewing the setup

The dataset setup does **not** train or activate a model. Its `source_review.json` identifies an automated setup audit; it does not impersonate student, supervisor or dataset-author sign-off. Read the preparation and independence reports before a research run.

```bash
.venv/bin/python -m src.research.controlled_yolo train-source \
  --config configs/controlled_yolo.yaml \
  --data data/external/blessemflood21/yolo/data.yaml \
  --provenance data/external/blessemflood21/source_review.json \
  --init-weights yolov8n-seg.pt \
  --output models/controlled_sources/blessem_source_01
```

This command starts the configured source-training job. Source validation selects the checkpoint; it is then frozen as the before-fine-tuning baseline. Inspect its source validation results before using it for the target experiment. Keep target test scores out of source-model/hyperparameter selection.

Confirmed target event groups are still needed for [the controlled Parepare experiment](controlled-yolo-experiment.md). Full recording times and coordinates are needed later for weather fusion. This setup does not close those metadata gaps or establish forecasting accuracy.

## Attribution

Polushko, V., et al. BlessemFlood21: Advancing Flood Analysis with a High-Resolution Georeferenced Dataset for Humanitarian Aid Support. Dataset: [10.24406/fordatis/323](https://doi.org/10.24406/fordatis/323). Related paper: [arXiv:2407.05007](https://arxiv.org/abs/2407.05007). Adaptations in this project: tiling, spatial splitting, training-only radiometric scaling, binary-mask polygon conversion and duplicate/fidelity filtering. Converted imagery and masks retain the dataset's CC BY-NC-SA 4.0 attribution and license.
