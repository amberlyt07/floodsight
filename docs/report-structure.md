# FloodSight final-report structure

This outline adapts the organisation of the user-supplied HelmetWatch Capstone 2 final report. It is a documentation reference, not evidence that FloodSight has achieved the same outcomes. Use original writing, figures, screenshots and measurements from this project. Follow the university's current report template and supervisor guidance where they differ.

## Chapter 1: Introduction

- Explain the Malaysian monitoring problem, intended users and the decisions the software supports.
- State measurable objectives and distinguish observed severity assessment from forecasting future floods.
- Define two workflows: a public Malaysia overview requiring no upload, and detailed assessment of user-provided recordings or streams.
- Explain that government river observations provide context; YOLO/XGBoost do not generate the national monitoring observations.
- State scope, exclusions, data dependencies and any approved changes from the proposal.

## Chapter 2: Literature review

- Compare visual flood segmentation methods, weather fusion, severity classification and monitoring dashboards.
- Use comparison tables with dataset, method, metrics, limitations and relevance to the chosen design.
- Explain why the project uses YOLOv8-seg and XGBoost. Do not import the reference report's helmet/OCR claims or citations without reading the original sources.
- Connect research gaps to implemented functions and experimental questions.

## Chapter 3: Methodology and implementation

### Architecture and workflow

Draw an architecture diagram with two distinct input paths:

1. Public InfoBanjir station feed → validation and caching → freshness checks → Malaysia map and station details.
2. Video and verified recording metadata → YOLO flood masks → coverage and timed change → matched hourly weather → XGBoost severity → persisted analysis and alerts.

Show FastAPI, React, saved artifacts and source/model provenance. Explain the responsibility and input/output of each module, as the reference does in Section 3.2.

### Data and model preparation

- Identify dataset versions, usable paired frames, exclusions, annotations and preprocessing.
- Record exact partition membership. Keep events together and keep final test events out of all model training and tuning.
- Describe threshold-derived labels explicitly; classifier agreement is not independently verified flood-outcome accuracy.
- Explain verified coordinates, source recording time, timezone, sampling interval and provenance requirements.
- Document the completed-hour rainfall definition and the absence of future rainfall in training features.
- State the baseline actually used. The installed COCO checkpoint has no flood class; its empty-mask diagnostic is not a meaningful domain-adaptation experiment.

### Interface and failure handling

- Include screenshots of the default Malaysia map, filters, station details, video overlays, trends, saved analyses and research results.
- Explain station timestamps, outdated/unavailable states and source outages. River level is relative to a station datum, not flood depth on land.
- Explain visual-only fallback when weather is missing, upload validation, stream failures and interrupted analyses.
- Record dependencies, hardware, model versions and commands required to reproduce the software.

## Chapter 4: Results, testing and evaluation

Keep model evaluation separate from software tests, following the reference's separation of component and system evaluation.

| Evidence | What to report |
|---|---|
| Segmentation | IoU, precision, recall and F1 on a declared held-out set; representative correct and failed masks |
| Classifier | Per-tier precision/recall/F1, accuracy and confusion matrices; label construction and source provenance |
| Fusion ablation | Visual-only, weather-only and combined results on identical held-out rows with grouped tuning; report ties or losses honestly |
| Baseline comparison | Exactly which checkpoints were compared, training histories, class definitions and identical evaluation conditions |
| Software tests | Case ID, requirement, input, expected behaviour, actual result and evidence; include failure and boundary cases |
| System integration | Source → processing → saved result → dashboard/export; demonstrate provenance survives reopening |
| National overview | Verified source parsing, state/filter reconciliation, stale readings excluded from current counts, cached outage and first-load failure |
| Performance | Hardware, number of frames, sampling rate, model inference time and end-to-end time reported separately |
| Usability | Defined user tasks, method, participants if any and observed outcomes. A developer walkthrough must not be called an independent user study |

Use actual screenshots, logs and saved experiment artifacts. Do not treat the number of passing unit tests as evidence of model accuracy. Do not copy another student's scores or label a pending experiment complete.

## Chapter 5: Conclusion and future work

- For each objective, state achieved, partial or pending, with evidence and remaining dependency.
- Discuss source reliability, geographic generalisation, visibility, threshold-derived labels and the limited baseline.
- Explain how observed failure cases motivate specific improvements.
- Separate demonstrated operation from future continuous CCTV monitoring, independently validated flood prediction and public deployment.

## Evidence to assemble before writing the final results

1. Approved objective/baseline wording.
2. Dataset and recording metadata provenance.
3. Reproducible experiment manifests and held-out results.
4. Current test output and representative integration logs.
5. Screenshots showing successful and unavailable/error states.
6. Hardware-specific timing measurements and any completed usability study.

The reference is useful for structure, traceability and clear limitations. Its project domain, academic results and evaluation design are not substitutes for FloodSight's own evidence.
