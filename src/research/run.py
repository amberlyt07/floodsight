"""Run the available proposal comparisons and record unmet data dependencies."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd

from src.classifier.experiment import run_experiment
from src.features.build_table import prepare_matched_table, save_matched_table
from src.segmentation.compare import compare_checkpoints
from src.utils.config import load_config, resolve_path


def latest_summary(cfg):
    paths = sorted((resolve_path(cfg["paths"]["reports_dir"]) / "research_runs").glob("*/summary.json"), reverse=True)
    for path in paths:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return None


def latest_external_summary(cfg):
    """Keep completed external benchmarks distinct from proposal ablations."""
    paths = sorted((resolve_path(cfg["paths"]["reports_dir"]) / "external_baselines").glob("*/comparison.json"), reverse=True)
    for path in paths:
        try:
            report = json.loads(path.read_text())
            if report.get("status") == "completed_external_benchmark" and report.get("checkpoint_and_test_hashes_unchanged"):
                return report
        except (OSError, ValueError, AttributeError):
            continue
    return None


def run_comparisons(cfg, baseline_weights="yolov8n-seg.pt", metadata=None,
                    visual_features="data/processed/features.csv", output_dir=None,
                    baseline_class=None, allow_unsupported=False, allow_proxy=False):
    created = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = resolve_path(output_dir) if output_dir else resolve_path(cfg["paths"]["reports_dir"]) / "research_runs" / created
    root.mkdir(parents=True, exist_ok=False)
    summary = {"created_at": created, "status": "running", "run_dir": str(root), "pending": []}

    def save():
        temp = root / "summary.tmp"
        temp.write_text(json.dumps(summary, indent=2))
        temp.replace(root / "summary.json")

    save()
    try:
        print("Evaluating untouched and fine-tuned segmentation checkpoints...", flush=True)
        try:
            summary["segmentation"] = compare_checkpoints(cfg, baseline_weights, root / "segmentation",
                                                           baseline_class, allow_unsupported)
            if summary["segmentation"]["status"] != "completed":
                summary["pending"].append("A flood-capable untouched segmentation baseline is required for a meaningful domain-adaptation comparison.")
        except ValueError as error:
            summary["segmentation"] = {"status": "pending", "reason": str(error)}
            summary["pending"].append(str(error))
        save()
        features = resolve_path(visual_features)
        if metadata:
            print("Matching recording coordinates and timestamps to hourly weather...", flush=True)
            visual = pd.read_csv(features, dtype={"video_id": str, "frame_id": str})
            matched = prepare_matched_table(visual, resolve_path(metadata), cfg)
            features = root / "features_matched.csv"
            save_matched_table(matched, features, resolve_path(visual_features), resolve_path(metadata))
        else:
            summary["pending"].append("Verified per-video location, recording time, sampling interval and event metadata are needed for genuine fusion training.")
        if metadata or allow_proxy:
            print("Training visual-only, weather-only and combined XGBoost models on identical grouped folds...", flush=True)
            experiment = run_experiment(features, cfg, root / "classifier", allow_proxy=not bool(metadata))
            manifest = json.loads((experiment / "manifest.json").read_text())
            summary["classifier"] = {"status": "simulated" if manifest["simulated_weather"] else "completed",
                "metrics": json.loads((experiment / "evaluation/metrics.json").read_text()),
                "conclusion": manifest["conclusion"], "weather_provenance": manifest["weather_provenance"],
                "experiment_dir": str(experiment), "fusion_delta_macro_f1": manifest["fusion_delta_macro_f1"]}
        else:
            summary["classifier"] = {"status": "pending", "reason": "Supply --metadata for matched-weather training. --allow-proxy runs only an explicitly simulated comparison."}
        summary["status"] = "partial" if summary["pending"] else "completed"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        save()
        lines = ["# FloodSight proposal comparisons", "", f"Status: {summary['status']}", ""]
        for item in summary["pending"]:
            lines.append(f"- Pending: {item}")
        lines += ["", "See segmentation/comparison.md and classifier/evaluation/metrics.md for available results."]
        (root / "README.md").write_text("\n".join(lines))
    print(f"Saved {summary['status']} research run: {root}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata")
    parser.add_argument("--visual-features", default="data/processed/features.csv")
    parser.add_argument("--baseline-weights", default="yolov8n-seg.pt")
    parser.add_argument("--baseline-class")
    parser.add_argument("--output-dir")
    parser.add_argument("--allow-unsupported-baseline", action="store_true")
    parser.add_argument("--allow-proxy", action="store_true")
    args = parser.parse_args()
    run_comparisons(load_config(), args.baseline_weights, args.metadata, args.visual_features,
                    args.output_dir, args.baseline_class, args.allow_unsupported_baseline, args.allow_proxy)


if __name__ == "__main__":
    main()
