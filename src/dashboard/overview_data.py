"""Real metrics for the Overview command-centre panels — no placeholder numbers.

Pulls straight from what Phases 2 and 4 already computed and saved to disk.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib

RISK_FEATURES = ["coverage_roll_mean", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"]
RISK_FEATURE_LABELS = {
    "coverage_roll_mean": "Flood coverage",
    "rate_of_change_pct_per_sec": "Rate of change",
    "rainfall_mm_per_hr": "Rainfall",
}


def load_segmentation_metrics(reports_dir: str | Path, variant: str = "pretrained") -> dict:
    path = Path(reports_dir) / "phase2_segmentation" / "metrics.json"
    with open(path) as f:
        return json.load(f)[variant]


def load_feature_importance(models_dir: str | Path, variant: str = "fused") -> dict:
    model = joblib.load(Path(models_dir) / f"risk_classifier_{variant}.joblib")
    return {
        RISK_FEATURE_LABELS[feat]: float(imp) * 100
        for feat, imp in zip(RISK_FEATURES, model.feature_importances_)
    }
