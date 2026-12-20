"""Reproducible XGBoost ablation with one held-out set and inspectable predictions."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.classifier.labels import LEVELS, add_risk_labels
from src.classifier.train import (FEATURE_SETS, event_groups, grouped_folds,
    train_and_evaluate_variant, validate_weather_provenance, save_confusion_matrix,
    save_ablation_comparison, save_feature_importance)
from src.features.matched_weather import WEATHER_ALIGNMENT
from src.utils.config import resolve_path
from src.utils.seed import set_seed


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_experiment(feature_path, cfg, output_dir=None, allow_proxy=False):
    feature_path = resolve_path(feature_path)
    if not feature_path.exists():
        raise ValueError("Build a feature table with verified recording metadata first.")
    frame = pd.read_csv(feature_path, dtype={"video_id": str, "frame_id": str, "event_id": str})
    required = {"video_id", "frame_id", "split", *FEATURE_SETS["fused"]}
    if required - set(frame) or frame.empty:
        raise ValueError(f"Feature table is empty or missing columns: {sorted(required - set(frame))}")
    if frame.duplicated(["video_id", "frame_id"]).any():
        raise ValueError("Duplicate frame keys would bias the experiment.")
    if frame[["video_id", "frame_id"]].isna().any().any():
        raise ValueError("Each feature row needs a video and frame identifier.")
    if (not pd.to_numeric(frame["coverage_roll_mean"], errors="coerce").between(0, 100).all()
            or not pd.to_numeric(frame["rainfall_mm_per_hr"], errors="coerce").ge(0).all()):
        raise ValueError("Coverage must be 0–100% and rainfall must be nonnegative.")
    if not frame["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Unknown or missing data partitions.")
    simulated = validate_weather_provenance(frame, allow_proxy)
    frame = add_risk_labels(frame, cfg["risk_thresholds"])
    train = frame[frame.split.isin(["train", "val"])].copy()
    test = frame[frame.split.eq("test")].copy()
    if train.empty or test.empty:
        raise ValueError("Both training/tuning and held-out test events are required.")
    if set(event_groups(train)) & set(event_groups(test)):
        raise ValueError("An event crosses training/tuning and held-out test partitions.")
    folds = grouped_folds(train, cfg["classifier"]["cv_folds"], cfg["seed"])
    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = resolve_path(output_dir) if output_dir else resolve_path(cfg["paths"]["reports_dir"]) / "classifier_experiments" / created
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Experiment output must be a new or empty directory; existing evidence is preserved.")
    models, evaluation = directory / "models", directory / "evaluation"
    models.mkdir(parents=True, exist_ok=True)
    evaluation.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "created_at": created, "feature_file": str(feature_path),
        "feature_sha256": sha256(feature_path), "simulated_weather": bool(simulated),
        "weather_provenance": "proxy/simulation or unverified" if simulated else "matched model weather",
        "weather_alignment": "legacy/unverified" if simulated else WEATHER_ALIGNMENT,
        "risk_thresholds": cfg["risk_thresholds"], "features": FEATURE_SETS, "classes": LEVELS,
        "seed": cfg["seed"], "classifier_config": cfg["classifier"],
        "train_events": sorted(set(event_groups(train))), "test_events": sorted(set(event_groups(test))),
        "event_grouping": "event_id" if "event_id" in frame else "video_id (event identity unverified)",
        "label_basis": "threshold-derived observed severity; not independently graded outcomes",
        "rows": {"training_tuning": len(train), "test": len(test)},
        "deployment": "Requires explicit activation; simulated experiments cannot be activated."}
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    try:
        set_seed(cfg["seed"])
        fold_rows = []
        for number, (fit, valid) in enumerate(folds):
            for role, indices in (("fit", fit), ("validation", valid)):
                fold_rows.extend({"fold": number, "role": role, "event_id": event}
                                 for event in sorted(set(event_groups(train.iloc[indices]))))
        pd.DataFrame(fold_rows).to_csv(evaluation / "folds.csv", index=False)
        predictions = test[["video_id", "frame_id", "risk_level", "risk_level_int"]].copy()
        predictions["event_id"] = event_groups(test)
        results = {}
        for variant, features in FEATURE_SETS.items():
            model, metrics = train_and_evaluate_variant(variant, features, train, test, cfg["classifier"], cfg["seed"])
            results[variant] = metrics
            joblib.dump(model, models / f"risk_classifier_{variant}.joblib")
            predicted = model.predict(test[features]).astype(int)
            predictions[f"{variant}_predicted"] = [LEVELS[value] for value in predicted]
            save_confusion_matrix(metrics["confusion_matrix"], variant, evaluation)
            if variant == "fused":
                save_feature_importance(model, features, evaluation)
        majority = int(train.risk_level_int.mode().iloc[0])
        majority_predictions = [majority] * len(test)
        baseline = {"class": LEVELS[majority], "test_accuracy": accuracy_score(test.risk_level_int, majority_predictions),
                    "test_f1_macro": f1_score(test.risk_level_int, majority_predictions, labels=[0, 1, 2], average="macro", zero_division=0)}
        predictions.to_csv(evaluation / "predictions.csv", index=False)
        (evaluation / "metrics.json").write_text(json.dumps(results, indent=2))
        (evaluation / "majority_baseline.json").write_text(json.dumps(baseline, indent=2))
        save_ablation_comparison(results, evaluation)
        delta = results["fused"]["test_f1_macro"] - results["visual_only"]["test_f1_macro"]
        conclusion = ("Combined features improve held-out macro F1." if delta > 1e-9 else
                      "Combined features tie visual-only on held-out macro F1." if abs(delta) <= 1e-9 else
                      "Combined features reduce held-out macro F1.")
        if simulated:
            conclusion += " Proxy/unverified weather: this does not test genuine event-weather fusion."
        lines = ["# XGBoost weather-fusion comparison", "", manifest["weather_provenance"], "",
                 "| Variant | Accuracy | Macro F1 | Macro precision | Macro recall |",
                 "|---|---:|---:|---:|---:|"]
        for name, metrics in results.items():
            lines.append(f"| {name} | {metrics['test_accuracy']:.4f} | {metrics['test_f1_macro']:.4f} | {metrics['test_precision_macro']:.4f} | {metrics['test_recall_macro']:.4f} |")
        lines += ["", conclusion, "", "Labels are constructed severity rules, not future flood outcomes."]
        (evaluation / "metrics.md").write_text("\n".join(lines))
        manifest.update(status="completed", model_sha256={p.name: sha256(p) for p in models.glob("*.joblib")},
                        fusion_delta_macro_f1=delta, conclusion=conclusion)
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2))
    return directory
