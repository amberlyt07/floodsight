# FloodSight

FloodSight assesses **observed flood severity** from camera/video footage and weather at the source location and time. It highlights floodwater, measures visible coverage and change, and displays Low/Medium/High severity. It does not measure water depth or predict future inundation.

The application uses **FastAPI + React**, sharing inference code with the CLI. WebSocket updates deliver results while a background worker processes recordings or live streams. A reproducible experiment workflow trains all three XGBoost variants and evaluates untouched versus fine-tuned segmentation checkpoints. Existing deployed models are retained until a completed matched-weather experiment is explicitly activated.

## Run locally

From the project directory, using Python 3.12 and Node 22.12+ (or a supported newer Node):

```bash
source .venv/bin/activate
pip install -r requirements.txt
cd frontend
npm ci
npm run build
cd ..
python -m src.serve
```

Open http://127.0.0.1:8501. The server binds to localhost and serves the compiled React application. Stop an older Streamlit process if it occupies that port. `streamlit run src/dashboard/app.py` now shows migration instructions instead of running the old assessment flow.

For frontend development, run the Python server, then `npm run dev` inside `frontend/`; Vite proxies `/api` and WebSocket requests to port 8501.

## Display themes

Use the light/dark switch in the top-right utility bar. It starts from your browser preference when no choice has been saved, remembers your selection on this browser, and supports keyboard activation. Forms, charts, alerts and result badges adapt together.

## Assessment workflow

The default **Malaysia overview** tab works without a recording. It maps public JPS / Public InfoBanjir river stations, with state filters, current alert categories, timestamps and official graph links. The source feed is refreshed at most every five minutes; a failed refresh uses the saved snapshot with an explicit cached-data notice. Readings older than two hours are marked outdated and excluded from current danger/warning counts. Missing data is never represented as zero flooding. Map tiles use OpenStreetMap and require network access.

These markers indicate river-level observations, **not confirmed flooded roads, flood boundaries or nationwide YOLO predictions**. This public context is distinct from the video assessment workflow below. The provider's public website feed is not a guaranteed API contract; format changes or outages may make observations unavailable.

1. Select a dataset sample, upload an MP4/MOV/AVI recording (up to 200 MB), or enter an RTSP/HTTP(S) live stream address.
2. Give it a source name. For matched weather, supply the actual location and, for recordings, the recording start date/time and IANA timezone. Never substitute the upload time. Unknown metadata means **visual-only analysis**.
3. Start the assessment. Stop controls interrupt capture; network operations have timeouts, so stopping can take a few seconds (weather calls may take up to their network timeout).
4. Inspect original/overlay frames, coverage, coverage change, weather provenance and timestamps, model severity, threshold-rule severity, and threshold-crossing alerts.
5. Reopen completed/stopped sessions from Saved analyses, or download timeline CSV and inspect the source/threshold details.

Dataset samples retain clip IDs. They are **not** monitoring feeds for Malaysian towns. The Mendeley dataset was collected in Parepare, Indonesia; exact recording metadata remains unknown unless independently supplied.

### Weather interpretation

- Recorded frames are joined to Open-Meteo hourly data at their source coordinates, using their recording time plus actual elapsed video time. Historical reanalysis is an estimate of weather over a model grid, not a measurement at the camera.
- Rainfall is the **total millimetres over one hour**. Recordings, training and live capture all use the latest completed hour at the frame timestamp. This avoids supplying the classifier with rain that happened after the frame and keeps training consistent with inference. UTC is used for matching; source coordinates, hourly period, retrieval time and provenance are retained. See [Open-Meteo's hourly precipitation definition](https://open-meteo.com/en/docs/historical-weather-api).
- Live weather refreshes every minute. Missing/null/out-of-range/provider-error values remain unavailable; they never become zero. Zero is used only when an actual hourly reading is zero.
- Weather failure or unknown metadata uses the installed visual-only classifier. The UI discloses the fallback. Missing weather means the assessment has incomplete evidence.
- Explicit CLI rainfall overrides are simulation scenarios, not matched observations.

## Existing models and evaluation

The [controlled YOLO workflow](docs/controlled-yolo-experiment.md) is now prepared separately from the legacy trainer. It trains a source-only binary flood baseline, freezes it, fine-tunes separate copies with three target seeds, and evaluates all checkpoints on the same verified event-disjoint test frames. `prepare` reports missing evidence without starting training. A saved preparation is in `reports/controlled_yolo/20261220_preparation/`; confirmed target event groups and independent source data are still required. Existing deployment models are preserved.

The **20 December 2026 research audit** adds an author-published V-FloodNet image baseline and a reproducible external benchmark on the same 560 test frames: baseline IoU **0.7772**, F1 **0.8746**; evaluated FloodSight YOLO IoU **0.5850**, F1 **0.7382**. The Research tab displays this separate comparison. Architecture, training data and input size differ, so these scores do not isolate fine-tuning. [Research evidence and reproduction commands](docs/research-evidence.md) document the protocol, source hashes and limitations. Recording metadata is still unverified, and a controlled domain-adaptation experiment remains pending.

Weights in `models/` remain unchanged. Existing risk classifiers were trained on threshold-derived categories and substitute, severity-ranked historical weather. Their saved scores measure agreement with those rules, not verified future flood outcomes. Existing saved experiments did **not** show an improvement from adding weather.

The saved segmentation experiment compares random-initialised training with COCO-initialised fine-tuning on the same flood data. This differs from the proposal's untouched pretrained baseline. COCO weights do not have a flood class; an appropriate flood baseline or an explicitly documented experiment revision is needed before claiming that original comparison was completed.

Research & limitations displays the latest proposal comparison run, its actual metrics and pending data dependencies, followed by the older metrics explicitly labelled as legacy. New training uses grouped event folds; old metric files are not relabelled as if they had been regenerated. Sample analyses with unknown recording metadata continue to use the visual-only fallback.

## Build a genuinely matched training table

Keep the existing Mendeley dataset for segmentation development. For a defensible fusion experiment, obtain footage and annotations with verified timestamps, locations, sampling intervals, and provenance. The software cannot recover unknown recording metadata.

Use `data/source_metadata.review.csv` to collect evidence for each video, then validate and export it with `python -m src.research.verify_metadata --review data/source_metadata.review.csv --output data/source_metadata.csv`. Unknown fields stay blank and unverified rows are rejected. See [the evidence workflow](docs/research-evidence.md) and [the prepared author request](docs/metadata-author-request.md). The original header-only example remains available for externally verified metadata. Required core fields are:

- `video_id`: directory/clip ID used in `data/raw/images` and `data/raw/annotations`.
- `event_id`: shared ID for all clips of the same flood event, even if filmed by different cameras.
- `source_name`, `latitude`, `longitude`, `recorded_at`, `timezone`: actual source metadata. `recorded_at` is the timestamp of numeric frame suffix `000`.
- `frame_interval_seconds`: verified interval between numbered source frames; numeric suffix gaps are preserved. Do not infer this interval from annotation row counts.
- `provenance`: reference to the camera export log or other evidence establishing the metadata.

Then:

```bash
python -m src.features.build_table --visual-features data/processed/features.csv --metadata data/source_metadata.csv
python -m src.classifier.train --features data/processed/features_matched.csv
```

The first command reuses existing visual coverage, replaces proxy weather with genuine timestamp/location matching, and recomputes rates with verified frame timing. Omit `--visual-features` to run YOLO over the dataset again. The feature builder fails if metadata or matched weather is unavailable. It preserves the segmentation partitions and refuses events crossing them, instead of moving segmentation-training scenes into the classifier test set. If new event metadata reveals overlap, repartition and retrain segmentation first. Training tunes all three feature variants on the same grouped folds, checks held-out event separation, and records source-data hashes, thresholds, grouping and label provenance. Ensure final evaluation events were also unseen by all model training; externally supplied checkpoint history cannot be inferred by this software.

New experiments go to `reports/classifier_experiments/<timestamp>/`, with models, per-frame predictions, fold assignments, confusion matrices, per-class metrics, majority baseline, feature importance and `manifest.json`. They preserve deployed weights. Activate a completed matched-weather model set with:

```bash
python -m src.classifier.deploy reports/classifier_experiments/RUN_ID
```

New analyses then load its fused XGBoost classifier and its matching visual-only fallback. Activation checks feature/class ordering and model hashes and refuses simulated-weather experiments. Each analysis records which model set it used. Return to the preserved original models with `python -m src.classifier.deploy --deactivate`.

Threshold-derived labels remain the research target; independent grading would strengthen practical validation. These categories do not constitute calibrated future flood probabilities.

## Run the proposal comparisons together

With verified metadata and an untouched checkpoint that already supports a flood/water class:

```bash
python -m src.research.run --metadata data/source_metadata.csv --baseline-weights /path/to/flood_baseline.pt --baseline-class flood
```

This reuses visual features, joins weather, trains visual-only/weather-only/fused XGBoost on identical held-out rows and grouped tuning folds, and compares the two segmentation checkpoints on the same full test set. Results go to `reports/research_runs/RUN_ID/`; activate its matched classifiers using `python -m src.classifier.deploy reports/research_runs/RUN_ID/classifier`. The baseline file is evaluated without training or altering it. Supply the checkpoint's actual flood class name using `--baseline-class`.

With only the files currently available, the explicitly limited diagnostic is:

```bash
python -m src.research.run --allow-proxy --allow-unsupported-baseline
```

This runs grouped XGBoost comparisons on the original proxy-weather table and evaluates the installed COCO checkpoint's unsupported flood label space. The checkpoint has no flood class, so its empty flood masks yield zero overlap; this is **not a meaningful domain-adaptation baseline**. The report remains partial and lists verified recording metadata and a flood-capable baseline as pending. No simulated model is deployed. A weather-fusion result that ties or loses to visual-only is retained as measured; thresholds are never tuned to force a positive result.

For explicitly simulated, legacy-style reproduction only:

```bash
python -m src.features.build_table --weather-mode proxy
python -m src.classifier.train --features data/processed/features_proxy.csv --allow-proxy
```

Default matched training refuses proxy/unknown weather provenance. No thresholds are retuned to force a positive fusion result.

## Command-line assessment

Without verified metadata, this runs visual-only:

```bash
python -m src.run_pipeline --video data/raw/video/2022111804.mp4 --max-frames 10
```

For a recording whose details you genuinely know:

```bash
python -m src.run_pipeline --video /path/to/recording.mp4 --lat LATITUDE --lon LONGITUDE --recorded-at RECORDING_ISO_DATETIME --timezone Asia/Kuala_Lumpur
```

`--rainfall 0` explicitly runs a manual zero-rainfall scenario. CSV, source JSON, and plot are saved under a timestamped `reports/pipeline_runs/` directory unless `--output-dir` is given.

## Segmentation stages

The original data preparation, segmentation training and evaluation modules remain available:

```bash
python -m src.data.prepare
python -m src.segmentation.train
python -m src.segmentation.evaluate
```

Place the manually acquired Flood Amateur Video for Semantic Segmentation dataset (DOI: https://doi.org/10.17632/3kzr8mt8s2.3) under `data/raw/{images,annotations,video}`. Existing data handling covers mixed image extensions, orphan annotations, corrupt images, and mask/image size differences. Training is configured for CPU because the original Apple MPS/PyTorch combination failed in the segmentation backward pass. Review hardware/training budget before starting a full training run.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
cd frontend
npm run build
```

Tests cover weather matching and null values, timezone conversion, threshold validation, visual fallback, real-time intervals, grouped tuning and held-out overlap rejection, provenance requirements, worker stop/concurrency, persistence, upload errors, API images/CSV, and WebSocket delivery. Research integration tests use clearly labelled fixtures to train actual small XGBoost models, verify activation and model integrity, and reject future weather and overlapping events. Network weather calls and camera feeds are mocked in deterministic tests; fixture scores are not research results.

## Local data

Analyses, preview frames, CSVs and uploaded recordings are stored under `data/monitoring/` and ignored by Git. Set `FLOODSIGHT_STATE_DIR` to choose another local state directory. Live stream addresses are kept in worker memory and are not written to result metadata. Do not commit private source metadata or credentials. The local service is not an authenticated public deployment.

See `docs/proposal-alignment.md` for scope and remaining evidence requirements.

See `docs/report-structure.md` for the final-report outline adapted from the supplied HelmetWatch reference, including evidence to gather for architecture, experiments, testing, screenshots and limitations.
