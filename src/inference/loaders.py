"""Build a FloodInferencePipeline from config.yaml — shared by the dashboard and CLI."""
from __future__ import annotations

import joblib
from ultralytics import YOLO

from src.classifier.train import FEATURE_SETS
from src.classifier.deploy import classifier_info
from src.inference.pipeline import FloodInferencePipeline
from src.segmentation.device import resolve_device
from src.utils.config import resolve_path


def build_pipeline(cfg: dict) -> FloodInferencePipeline:
    seg_cfg = cfg["segmentation"]
    dash_cfg = cfg["dashboard"]
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    selected = classifier_info(cfg)
    classifier_dir = resolve_path(selected["models_dir"])
    device = resolve_device(seg_cfg["device"])

    seg_weights = models_dir / seg_cfg["variants"]["pretrained"]["weights_name"]
    seg_model = YOLO(str(seg_weights))

    risk_variant = dash_cfg["risk_model"]
    risk_model = joblib.load(classifier_dir / f"risk_classifier_{risk_variant}.joblib")
    risk_features = FEATURE_SETS[risk_variant]

    return FloodInferencePipeline(
        seg_model=seg_model,
        risk_model=risk_model,
        risk_features=risk_features,
        device=device,
        thresholds=selected.get("risk_thresholds", cfg["risk_thresholds"]),
        rolling_window=cfg["features"]["rolling_mean_window"],
        frame_sample_rate_hz=cfg["data"]["frame_sample_rate_hz"],
        conf=dash_cfg["conf"],
        visual_model=joblib.load(classifier_dir / "risk_classifier_visual_only.joblib"),
        model_info=selected,
    )
