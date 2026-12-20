"""Activate a complete matched-weather model set without overwriting old weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.classifier.experiment import sha256
from src.classifier.labels import LEVELS
from src.classifier.train import FEATURE_SETS
from src.features.matched_weather import WEATHER_ALIGNMENT
from src.utils.config import load_config, resolve_path


def pointer_path(cfg):
    return resolve_path(cfg["paths"]["models_dir"]) / "active_classifier.json"


def validate_bundle(directory):
    directory = resolve_path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed" or manifest.get("simulated_weather") is not False:
        raise ValueError("Only completed experiments with verified matched-weather provenance can be activated.")
    if manifest.get("weather_alignment") != WEATHER_ALIGNMENT or manifest.get("features") != FEATURE_SETS or manifest.get("classes") != LEVELS:
        raise ValueError("Experiment features, weather alignment or class definitions differ from this inference pipeline.")
    for variant in FEATURE_SETS:
        filename = f"risk_classifier_{variant}.joblib"
        path = directory / "models" / filename
        if not path.exists() or sha256(path) != manifest.get("model_sha256", {}).get(filename):
            raise ValueError(f"Missing or changed model artifact: {filename}")
    return directory, manifest


def activate(directory, cfg):
    directory, manifest = validate_bundle(directory)
    for variant, features in FEATURE_SETS.items():
        model = joblib.load(directory / "models" / f"risk_classifier_{variant}.joblib")
        if list(model.feature_names_in_) != features or list(model.classes_) != [0, 1, 2]:
            raise ValueError(f"Unexpected model feature or class ordering: {variant}")
    pointer = pointer_path(cfg)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temporary = pointer.with_suffix(".tmp")
    temporary.write_text(json.dumps({"experiment_dir": str(directory),
        "manifest_sha256": sha256(directory / "manifest.json")}, indent=2))
    temporary.replace(pointer)
    return manifest


def classifier_info(cfg):
    pointer = pointer_path(cfg)
    if not pointer.exists():
        return {"status": "legacy", "model_note": "Existing classifiers were trained on threshold-derived labels and proxy weather. These are severity ratings, not validated future flood probabilities.",
                "models_dir": str(resolve_path(cfg["paths"]["models_dir"]))}
    selected = json.loads(pointer.read_text())
    directory, manifest = validate_bundle(selected["experiment_dir"])
    if sha256(directory / "manifest.json") != selected["manifest_sha256"]:
        raise ValueError("Active experiment manifest changed after activation.")
    return {"status": "matched", "models_dir": str(directory / "models"),
            "experiment": directory.name, "risk_thresholds": manifest["risk_thresholds"],
            "model_note": "XGBoost models trained with matched hourly weather and event-grouped tuning. Outputs classify threshold-derived observed severity; they are not future flood probabilities."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", help="Completed matched-weather experiment directory")
    parser.add_argument("--deactivate", action="store_true", help="Return to preserved legacy weights")
    args = parser.parse_args()
    cfg = load_config()
    if args.deactivate:
        pointer_path(cfg).unlink(missing_ok=True)
    elif args.experiment:
        activate(args.experiment, cfg)
        print("Activated matched-weather classifiers. New analyses use this model set.")
    else:
        parser.error("Provide an experiment directory or --deactivate.")


if __name__ == "__main__":
    main()
