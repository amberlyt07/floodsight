"""Integration checks for the matched-feature → XGBoost → deployment workflow."""
import copy
import json
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from src.classifier.deploy import activate, classifier_info
from src.classifier.experiment import run_experiment
from src.classifier.train import validate_weather_provenance, train_and_evaluate_variant
from src.classifier.labels import add_risk_labels
from src.features.build_table import prepare_matched_table, save_matched_table
from src.features.matched_weather import WeatherSeries
from src.inference.pipeline import FloodInferencePipeline
from src.segmentation.eval_utils import predicted_binary_mask
from src.utils.config import load_config


@pytest.fixture
def matched_features(tmp_path, monkeypatch):
    cfg = copy.deepcopy(load_config())
    cfg["classifier"].update(cv_folds=3, param_grid={"n_estimators": [3], "max_depth": [2], "learning_rate": [0.1]})
    cfg["paths"]["models_dir"] = str(tmp_path / "deployed")
    cfg["features"]["rolling_mean_window"] = 1
    rows, metadata = [], []
    for number in range(10):
        video = f"video-{number}"
        split = "train" if number < 6 else "val" if number < 8 else "test"
        for index, coverage in enumerate([2., 20., 45.]):
            rows.append(dict(video_id=video, frame_id=f"{video}_{index:03d}", frame_index=index,
                             coverage_pct=coverage, split=split))
        metadata.append(dict(video_id=video, event_id=f"storm-{number}", source_name=video,
            latitude=3 + number / 100, longitude=101, recorded_at=f"2023-01-{number+1:02d}T08:30",
            timezone="Asia/Kuala_Lumpur", frame_interval_seconds=600,
            provenance=f"fixture export record {number}"))
    meta_path = tmp_path / "metadata.csv"
    pd.DataFrame(metadata).to_csv(meta_path, index=False)
    requests = []
    def weather(lat, lon, start, end, config):
        requests.append((lat, lon, start, end))
        values = pd.Series(0., index=pd.date_range(start.replace(hour=0, minute=0), periods=25, freq="h"))
        return WeatherSeries(values, "fixture hourly data", "2023-02-01T00:00Z")
    monkeypatch.setattr("src.features.training_weather.fetch_hourly_weather", weather)
    visual = pd.DataFrame(rows)
    matched = prepare_matched_table(visual, meta_path, cfg)
    path = tmp_path / "features_matched.csv"
    save_matched_table(matched, path, None, meta_path)
    return cfg, matched, path, meta_path, requests


def test_verified_join_preserves_rows_places_times_and_segmentation_holdout(matched_features):
    cfg, matched, path, metadata, requests = matched_features
    assert len(matched) == 30 and len(requests) == 10
    assert requests[0][0:2] == (3, 101)
    assert requests[0][2].isoformat() == "2023-01-01T00:30:00+00:00"
    assert matched.iloc[1].elapsed_seconds == 600
    assert matched.iloc[1].rate_of_change_pct_per_sec == pytest.approx(18 / 600)
    assert matched[matched.split.eq("test")].video_id.unique().tolist() == ["video-8", "video-9"]
    assert not validate_weather_provenance(matched)
    assert path.with_suffix(".manifest.json").exists()
    future = matched.copy()
    future["weather_time"] = pd.to_datetime(future.weather_time) + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="provenance"):
        validate_weather_provenance(future)
    meta = pd.read_csv(metadata)
    meta.loc[meta.video_id.eq("video-8"), "event_id"] = "storm-0"
    meta.to_csv(metadata, index=False)
    with pytest.raises(ValueError, match="segmentation partitions"):
        prepare_matched_table(matched, metadata, cfg)


def test_real_xgboost_ablation_activation_fallback_and_artifact_integrity(matched_features, tmp_path):
    cfg, matched, path, _, _ = matched_features
    directory = run_experiment(path, cfg, tmp_path / "experiment")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["status"] == "completed" and not manifest["simulated_weather"]
    assert not set(manifest["train_events"]) & set(manifest["test_events"])
    predictions = pd.read_csv(directory / "evaluation/predictions.csv")
    assert len(predictions) == 6
    assert {"visual_only_predicted", "weather_only_predicted", "fused_predicted"} <= set(predictions)
    folds = pd.read_csv(directory / "evaluation/folds.csv")
    for _, fold in folds.groupby("fold"):
        assert not set(fold[fold.role.eq("fit")].event_id) & set(fold[fold.role.eq("validation")].event_id)
    activate(directory, cfg)
    assert classifier_info(cfg)["status"] == "matched"
    models = directory / "models"
    seg = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(orig_shape=(8, 8), masks=None)])
    pipeline = FloodInferencePipeline(seg, joblib.load(models / "risk_classifier_fused.joblib"),
        ["coverage_roll_mean", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"], "cpu", cfg["risk_thresholds"],
        1, 2, visual_model=joblib.load(models / "risk_classifier_visual_only.joblib"))
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    assert pipeline.process_frame(image, 0, 0., 0.).risk_basis == "fused"
    assert pipeline.process_frame(image, 1, None, .5).risk_basis == "visual_only"
    (models / "risk_classifier_fused.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed model"):
        classifier_info(cfg)


def test_simulated_experiments_cannot_be_activated(matched_features, tmp_path):
    cfg, matched, _, _, _ = matched_features
    matched["rainfall_is_proxy"] = True
    path = tmp_path / "proxy.csv"
    matched.to_csv(path, index=False)
    with pytest.raises(ValueError, match="provenance"):
        run_experiment(path, cfg, tmp_path / "rejected")
    directory = run_experiment(path, cfg, tmp_path / "simulated", allow_proxy=True)
    with pytest.raises(ValueError, match="matched-weather provenance"):
        activate(directory, cfg)


def test_only_explicit_flood_classes_contribute_to_baseline_mask():
    left = np.array([[0, 0], [.4, 0], [.4, 1], [0, 1]])
    right = np.array([[.6, 0], [1, 0], [1, 1], [.6, 1]])
    result = SimpleNamespace(masks=SimpleNamespace(xyn=[left, right]), boxes=SimpleNamespace(cls=[0, 1]))
    mask = predicted_binary_mask(result, (10, 10), class_ids=[1])
    assert mask[:, :4].sum() == 0 and mask[:, 6:].sum() > 0
    assert predicted_binary_mask(result, (10, 10), class_ids=[]).sum() == 0


def test_classifier_reports_missing_test_tiers_instead_of_crashing(matched_features):
    cfg, matched, _, _, _ = matched_features
    labelled = add_risk_labels(matched, cfg["risk_thresholds"])
    train = labelled[labelled.split.isin(["train", "val"])]
    test = labelled[labelled.split.eq("test") & labelled.risk_level.eq("low")]
    _, metrics = train_and_evaluate_variant("visual_only", ["coverage_roll_mean", "rate_of_change_pct_per_sec"],
                                            train, test, cfg["classifier"], cfg["seed"])
    assert 0 <= metrics["test_accuracy"] <= 1
    assert metrics["per_class"]["high"]["support"] == 0
    assert len(metrics["confusion_matrix"]) == 3
