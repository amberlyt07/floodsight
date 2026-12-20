from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

from src.classifier.labels import assess_rule, validate_thresholds
from src.classifier.train import grouped_folds, train_and_evaluate_variant, validate_weather_provenance
from src.features.matched_weather import WeatherSeries, fetch_hourly_weather
from src.features.training_weather import attach_matched_weather
from src.inference.pipeline import FloodInferencePipeline, iter_video_samples
from src.monitoring import AnalysisManager
from src.sources import SourceMetadata, recording_time
from src.utils.config import load_config

CFG = load_config()
UTC = timezone.utc


def test_recording_time_and_unknown_metadata():
    assert recording_time("2023-01-01T08:30", "Asia/Kuala_Lumpur").isoformat() == "2023-01-01T00:30:00+00:00"
    assert not SourceMetadata("Unknown clip").validate().can_match_weather
    assert SourceMetadata("Camera", "stream", latitude=0, longitude=0).validate().can_match_weather
    with pytest.raises(ValueError, match="future"):
        recording_time("2999-01-01T12:00Z")
    with pytest.raises(ValueError, match="Ambiguous"):
        recording_time("2023-11-05T01:30", "America/New_York")
    with pytest.raises(ValueError):
        SourceMetadata("Clip", latitude=float("nan"), longitude=1).validate()


def test_weather_hour_boundaries_and_missing_values():
    weather = WeatherSeries(pd.Series([0., 8., None], index=pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC")), "test", "now")
    stamp = datetime(2023, 1, 1, 0, 30, tzinfo=UTC)
    assert weather.at(stamp)["rainfall_mm_per_hr"] == 0
    assert weather.at(stamp, live=True)["rainfall_mm_per_hr"] == 0
    assert weather.at(datetime(2023, 1, 1, 1, 30, tzinfo=UTC))["rainfall_mm_per_hr"] == 8
    assert weather.at(datetime(2023, 1, 1, 2, 30, tzinfo=UTC))["rainfall_mm_per_hr"] is None
    assert weather.at(datetime(2023, 1, 2, tzinfo=UTC), live=True)["weather_status"] == "unavailable"


def test_archive_request_uses_recording_location_time_and_checks_units(monkeypatch):
    response = Mock()
    response.json.return_value = {"hourly_units": {"precipitation": "mm"},
                                  "hourly": {"time": ["2023-01-01T00:00"], "precipitation": [2.4]}}
    request = Mock(return_value=response)
    monkeypatch.setattr("src.features.matched_weather.requests.get", request)
    series = fetch_hourly_weather(3, 101, datetime(2023, 1, 1, tzinfo=UTC),
                                  datetime(2023, 1, 1, 0, 30, tzinfo=UTC), CFG["weather"])
    assert request.call_args.args[0] == CFG["weather"]["archive_base_url"]
    assert request.call_args.kwargs["params"]["latitude"] == 3
    assert request.call_args.kwargs["params"]["timezone"] == "UTC"
    assert series.at(datetime(2023, 1, 1, 0, 30, tzinfo=UTC))["rainfall_mm_per_hr"] == 2.4
    response.json.return_value["hourly_units"]["precipitation"] = "inch"
    with pytest.raises(ValueError, match="units"):
        fetch_hourly_weather(3, 101, datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 1, 1, tzinfo=UTC), CFG["weather"])


def test_rule_thresholds_missing_weather_and_zero_rain_are_distinct():
    rules = CFG["risk_thresholds"]
    assert assess_rule(2, 0, None, rules) == "low"
    assert assess_rule(2, 0, 6, rules) == "high"
    broken = json.loads(json.dumps(rules))
    broken["coverage_pct"]["medium"] = 99
    with pytest.raises(ValueError):
        validate_thresholds(broken)


def test_pipeline_visual_fallback_and_actual_elapsed_time(monkeypatch):
    model = Mock()
    model.predict.return_value = [SimpleNamespace(orig_shape=(2, 2))]
    masks = iter([np.zeros((2, 2), dtype=int), np.ones((2, 2), dtype=int)])
    monkeypatch.setattr("src.inference.pipeline.predicted_binary_mask", lambda *a: next(masks))
    fused, visual = Mock(), Mock()
    fused.predict.return_value, visual.predict.return_value = [2], [0]
    pipeline = FloodInferencePipeline(model, fused, ["coverage_roll_mean", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"], "cpu", CFG["risk_thresholds"], 1, 2, visual_model=visual)
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    first = pipeline.process_frame(frame, 0, None, 0)
    second = pipeline.process_frame(frame, 1, 0, 2)
    assert first.risk_basis == "visual_only"
    assert second.risk_basis == "fused"
    assert second.rate_of_change_pct_per_sec == 50
    assert fused.predict.call_args.args[0]["rainfall_mm_per_hr"].iloc[0] == 0
    assert visual.predict.call_count == 1


def test_capture_is_released_when_generator_is_closed(monkeypatch):
    cap = Mock()
    cap.isOpened.return_value = True
    cap.get.return_value = 30.
    cap.read.return_value = (True, np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr("src.inference.pipeline.cv2.VideoCapture", lambda *a: cap)
    frames = iter_video_samples("clip.mp4", 2, 100)
    next(frames)
    frames.close()
    cap.release.assert_called_once()


def test_grouped_cross_validation_never_shares_an_event():
    df = pd.DataFrame([{"event_id": f"event-{i}", "risk_level_int": label} for i in range(9) for label in (0, 1, 2)])
    folds = grouped_folds(df, 3, 42)
    for train, val in folds:
        assert not set(df.iloc[train].event_id) & set(df.iloc[val].event_id)


def test_claiming_nonproxy_weather_without_metadata_is_rejected():
    frame = pd.DataFrame({"rainfall_is_proxy": [False]})
    with pytest.raises(ValueError, match="provenance"):
        validate_weather_provenance(frame)
    assert validate_weather_provenance(frame, allow_proxy=True)


def test_interrupted_runs_and_empty_video_fail_honestly(tmp_path, monkeypatch):
    monkeypatch.setattr("src.monitoring.iter_video_samples", lambda *a: iter([]))
    manager = AnalysisManager(CFG, tmp_path, lambda c: FakePipeline())
    jid = manager.start("empty.mp4", SourceMetadata("Empty video"), CFG["risk_thresholds"])
    job = await_done(manager, jid)
    assert job["status"] == "failed" and not job["rows"]
    assert "No frames" in job["error"]
    job["status"] = "running"
    (tmp_path / jid / "analysis.json").write_text(json.dumps(job))
    assert AnalysisManager(CFG, tmp_path).snapshot(jid)["status"] == "interrupted"


def test_actual_grouped_training_and_held_out_overlap_rejection():
    df = pd.DataFrame([{"event_id": f"event-{i}", "risk_level_int": label,
                        "coverage_roll_mean": label * 45 + i * .1} for i in range(9) for label in (0, 1, 2)])
    train, test = df[df.event_id != "event-8"], df[df.event_id == "event-8"]
    settings = {"cv_folds": 2, "class_weighting": True,
                "param_grid": {"n_estimators": [2], "max_depth": [2], "n_jobs": [1]}}
    model, metrics = train_and_evaluate_variant("visual_only", ["coverage_roll_mean"], train, test, settings, 42)
    assert len(model.predict(test[["coverage_roll_mean"]])) == len(test)
    assert "StratifiedGroupKFold" in metrics["validation_protocol"]
    with pytest.raises(ValueError, match="share an event"):
        train_and_evaluate_variant("visual_only", ["coverage_roll_mean"], train, train.iloc[:3], settings, 42)


def test_training_metadata_requires_provenance_and_keeps_frame_gaps(tmp_path, monkeypatch):
    df = pd.DataFrame({"video_id": ["one", "one"], "frame_id": ["one_000", "one_004"], "coverage_pct": [0, 10]})
    meta = tmp_path / "metadata.csv"
    pd.DataFrame([dict(video_id="one",event_id="storm-1",source_name="Camera",latitude=3,longitude=101,
                       recorded_at="2023-01-01T00:00Z",timezone="UTC",frame_interval_seconds=2,
                       provenance="camera export log")]).to_csv(meta,index=False)
    weather = WeatherSeries(pd.Series([0., 2.], index=pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC")), "test", "now")
    monkeypatch.setattr("src.features.training_weather.fetch_hourly_weather", lambda *a: weather)
    result = attach_matched_weather(df, meta, CFG["weather"])
    assert result.elapsed_seconds.tolist() == [0, 8]
    assert result.rainfall_mm_per_hr.tolist() == [0, 0]
    assert result.event_id.tolist() == ["storm-1", "storm-1"]
    assert not result.rainfall_is_proxy.any()


class FakePipeline:
    frame_sample_rate_hz = 2
    def reset(self): pass
    def process_frame(self, frame, idx, rainfall, elapsed):
        return SimpleNamespace(overlay_rgb=frame, coverage_pct=20., coverage_roll_mean=20.,
                               rate_of_change_pct_per_sec=0., risk_level="medium",
                               risk_basis="visual_only" if rainfall is None else "fused")


def await_done(manager, jid):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        job = manager.snapshot(jid)
        if job["status"] not in {"running", "queued", "stopping"}:
            return job
        time.sleep(.02)
    raise AssertionError("Worker did not finish")


def test_weather_outage_persists_missing_rainfall_and_visual_basis(tmp_path, monkeypatch):
    frame = np.zeros((8, 8, 3),dtype=np.uint8)
    monkeypatch.setattr("src.monitoring.iter_video_samples", lambda *a: iter([(0, frame, 0.), (1, frame, .5)]))
    monkeypatch.setattr("src.monitoring.fetch_hourly_weather", Mock(side_effect=RuntimeError("offline")))
    manager = AnalysisManager(CFG, tmp_path, lambda c: FakePipeline())
    source = SourceMetadata("Recorded clip", "upload", latitude=3, longitude=101, recorded_at="2023-01-01T00:00Z")
    jid = manager.start("unused.mp4", source, CFG["risk_thresholds"], 2, "medium")
    job = await_done(manager, jid)
    assert job["status"] == "completed"
    assert all(r["rainfall_mm_per_hr"] is None and r["model_basis"] == "visual_only" for r in job["rows"])
    assert len(job["alerts"]) == 1
    assert (tmp_path / jid / "timeline.csv").exists()
    assert AnalysisManager(CFG, tmp_path).snapshot(jid)["source"]["recorded_at"].endswith("+00:00")


def test_stream_stop_and_concurrent_run_guard(tmp_path, monkeypatch):
    ready = threading.Event()
    def frames(*args):
        event = args[-1]
        ready.set()
        while not event.wait(.02):
            yield 0, np.zeros((8,8,3), dtype=np.uint8), .1
    monkeypatch.setattr("src.monitoring.iter_video_samples", frames)
    manager = AnalysisManager(CFG, tmp_path, lambda c: FakePipeline())
    source = SourceMetadata("Camera", "stream")
    jid = manager.start("rtsp://private-camera", source, CFG["risk_thresholds"], 2000)
    assert ready.wait(3)
    with pytest.raises(RuntimeError, match="active"):
        manager.start("other", source, CFG["risk_thresholds"])
    manager.stop(jid)
    assert await_done(manager, jid)["status"] == "stopped"
    assert "private-camera" not in (tmp_path / jid / "analysis.json").read_text()
