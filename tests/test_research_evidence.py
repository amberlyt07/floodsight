"""Research evidence gates; all recording examples here are synthetic fixtures."""
import csv

import numpy as np
import pytest
import pandas as pd

from src.research.external_baseline import counts, largest_water_component, scores
from src.research.verify_metadata import CORE_FIELDS, EVIDENCE_FIELDS, export_verified, validate_review
from src.features.training_weather import attach_matched_weather
from src.research.run import latest_external_summary


def reviewed(video="a", event="synthetic-storm-a"):
    row = dict.fromkeys((*CORE_FIELDS, *EVIDENCE_FIELDS), "synthetic fixture evidence")
    row.update(video_id=video, event_id=event, source_name="Synthetic test fixture",
               latitude="3.1", longitude="101.6", recorded_at="2023-01-01T08:30:00",
               timezone="Asia/Kuala_Lumpur", frame_interval_seconds="0.1",
               verification_status="verified", verified_by="Synthetic fixture reviewer",
               verified_at="2026-01-01T00:00:00+00:00")
    return row


def test_unverified_complete_rows_are_rejected():
    row = reviewed()
    row["verification_status"] = "unverified"
    errors, _ = validate_review([row], {"a": "train"})
    assert any("verification_status" in error for error in errors)


def test_source_evidence_is_required_and_time_is_normalised():
    row = reviewed()
    errors, normalised = validate_review([row], {"a": "train"})
    assert not errors
    assert normalised[0]["recorded_at"] == "2023-01-01T00:30:00+00:00"
    row["recording_time_evidence"] = "unknown"
    assert any("recording_time_evidence" in e for e in validate_review([row], {"a": "train"})[0])


def test_confirmed_event_must_not_cross_segmentation_splits():
    errors, _ = validate_review([reviewed("a"), reviewed("b")], {"a": "train", "b": "test"})
    assert any("crosses segmentation partitions" in e for e in errors)


@pytest.mark.parametrize("interval", ["nan", "inf", "0", "-1", "3601"])
def test_invalid_intervals_are_rejected(interval):
    row = reviewed()
    row["frame_interval_seconds"] = interval
    assert validate_review([row], {"a": "train"})[0]


def test_duplicate_and_missing_videos_are_rejected():
    errors, _ = validate_review([reviewed(), reviewed()], {"a": "train", "b": "test"})
    assert any("Duplicate" in e for e in errors)
    assert any("Missing dataset videos" in e for e in errors)


def test_incomplete_review_cannot_create_production_metadata(tmp_path):
    row = reviewed()
    row["verification_status"] = "unverified"
    path, output = tmp_path / "review.csv", tmp_path / "source_metadata.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    report = export_verified(path, {"a": "train"}, output)
    assert report["status"] == "blocked_missing_verified_metadata"
    assert not output.exists()


def test_verified_export_preserves_evidence_and_existing_approved_file(tmp_path):
    row = reviewed()
    review, output = tmp_path / "review.csv", tmp_path / "metadata.csv"
    pd.DataFrame([row]).to_csv(review, index=False)
    report = export_verified(review, {"a": "train"}, output)
    assert report["status"] == "ready"
    saved = pd.read_csv(output).iloc[0]
    assert saved.recorded_at == "2023-01-01T00:30:00+00:00"
    assert saved.recording_time_evidence == row["recording_time_evidence"]
    with pytest.raises(FileExistsError):
        export_verified(review, {"a": "train"}, output)


def test_weather_join_rejects_unverified_review_before_network_request(tmp_path, monkeypatch):
    row = reviewed()
    row["verification_status"] = "unverified"
    path = tmp_path / "review.csv"
    pd.DataFrame([row]).to_csv(path, index=False)
    def forbidden(*args, **kwargs):
        pytest.fail("Unverified metadata must be rejected before fetching weather")
    monkeypatch.setattr("src.features.training_weather.fetch_hourly_weather", forbidden)
    with pytest.raises(ValueError, match="unverified"):
        attach_matched_weather(pd.DataFrame([{"video_id": "a", "frame_id": "a_000"}]), path, {})


def test_external_results_remain_separate_and_incomplete_runs_are_ignored(tmp_path):
    cfg = {"paths": {"reports_dir": str(tmp_path)}}
    completed = tmp_path / "external_baselines/20261220"
    incomplete = tmp_path / "external_baselines/20261221"
    completed.mkdir(parents=True)
    incomplete.mkdir()
    import json
    report = {"status": "completed_external_benchmark", "checkpoint_and_test_hashes_unchanged": True,
              "is_same_architecture_finetuning_ablation": False, "metrics": {"fixture": {"iou": 0.5}}}
    (completed / "comparison.json").write_text(json.dumps(report))
    (incomplete / "comparison.json").write_text(json.dumps({"status": "running"}))
    assert latest_external_summary(cfg) == report
    (completed / "comparison.json").write_text("invalid json")
    assert latest_external_summary(cfg) is None


def test_empty_baseline_prediction_remains_empty():
    assert not largest_water_component(np.zeros((10, 10), np.uint8)).any()
    assert largest_water_component(np.ones((10, 10), np.uint8)).all()
    two = np.zeros((10, 10), np.uint8)
    two[1:3, 1:3] = 1
    two[5:8, 5:8] = 1
    output = largest_water_component(two)
    assert output.sum() == 9 and not output[1:3, 1:3].any()


def test_pooled_segmentation_metrics_use_pixel_confusion_counts():
    prediction = np.array([[1, 1], [0, 0]])
    target = np.array([[1, 0], [1, 0]])
    result = scores(counts(prediction, target))
    assert result["iou"] == pytest.approx(1 / 3)
    assert result["f1"] == pytest.approx(0.5)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 1, 1, 1)
