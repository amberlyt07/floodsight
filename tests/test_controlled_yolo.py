"""Synthetic fixtures verify the experiment mechanics, never research accuracy."""
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from src.research import controlled_yolo as experiment
from src.research.controlled_data import (
    EVENT_FIELDS, assert_no_duplicates, digest, event_review, image_digest,
    json_digest, save_json, source_inventory, split_events, target_inventory,
)
from src.utils.config import load_config


@pytest.fixture
def setup(tmp_path):
    cfg = copy.deepcopy(load_config())
    raw = tmp_path / "raw"
    for video in range(4):
        for frame in range(3):
            name = f"v{video}_{frame:03d}"
            image = raw / "images" / f"v{video}" / f"{name}.png"
            mask = raw / "annotations" / f"v{video}" / f"{name}.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            mask.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.random.default_rng(video * 10 + frame).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(image)
            labels = np.zeros((64, 64, 3), dtype=np.uint8)
            labels[32:] = cfg["data"]["flood_color_rgb"]
            Image.fromarray(labels).save(mask)
    cfg["paths"]["raw_dataset_dir"] = str(raw)
    protocol = yaml.safe_load((Path(__file__).parents[1] / "configs/controlled_yolo.yaml").read_text())
    protocol.update(purpose="software_test", target_seeds=[42, 43], train_stride=1)
    protocol["training"].update(epochs=1, batch=2, imgsz=64)
    protocol_path = tmp_path / "protocol.yaml"
    protocol_path.write_text(yaml.safe_dump(protocol))
    events = tmp_path / "events.csv"
    with events.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(dict(video_id=f"v{i}", event_id=f"synthetic-event-{i}", event_evidence="Synthetic test fixture",
                              verified_by="Fixture", verified_at="2026-01-01T00:00:00Z", verification_status="verified") for i in range(4))
    return tmp_path, cfg, protocol_path, events


class FakeYOLO:
    calls = []
    reset_before_callback = False

    def __init__(self, path):
        self.path = Path(path)
        self.model = torch.nn.Linear(2, 2)
        self.model.load_state_dict(torch.load(path, weights_only=True))
        self.callbacks = []

    def add_callback(self, event, callback):
        assert event == "on_train_start"
        self.callbacks.append(callback)

    def train(self, **args):
        self.calls.append((self.path, args))
        if self.reset_before_callback:
            with torch.no_grad():
                self.model.weight.add_(1)
        trainer = SimpleNamespace(model=self.model)
        for callback in self.callbacks:
            callback(trainer)
        with torch.no_grad():
            self.model.weight.add_(0.01)
        best = Path(args["project"]) / args["name"] / "weights/best.pt"
        best.parent.mkdir(parents=True)
        torch.save(self.model.state_dict(), best)
        self.trainer = SimpleNamespace(best=best, args=SimpleNamespace(**args))


@pytest.fixture
def fake_baseline(setup, monkeypatch):
    root, cfg, protocol_path, events = setup
    FakeYOLO.calls = []
    FakeYOLO.reset_before_callback = False
    monkeypatch.setattr(experiment, "YOLO", FakeYOLO)
    profile = {"architecture": "synthetic_test_module", "classes": ["flood"], "parameter_shapes_sha256": "fixture"}
    monkeypatch.setattr(experiment, "inspect_model", lambda *a, **k: profile)
    baseline = root / "source_baseline.pt"
    torch.save(torch.nn.Linear(2, 2).state_dict(), baseline)
    image, label = root / "source.png", root / "source.txt"
    Image.fromarray(np.full((64, 64, 3), 27, np.uint8)).save(image)
    label.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9")
    source = {"kind": "controlled_yolo_source_baseline", "status": "completed", "purpose": "software_test",
              "baseline_path": str(baseline), "baseline_sha256": digest(baseline), "profile": profile,
              "parameter_sha256": experiment.parameter_digest(FakeYOLO(baseline).model),
              "source_records": [{"image": str(image), "label": str(label), "image_sha256": digest(image),
                                  "label_sha256": digest(label), "pixel_sha256": image_digest(image)}]}
    path = root / "source_manifest.json"
    save_json(path, source)
    return (*setup, path)


def test_event_split_keeps_all_clips_of_each_event_together():
    groups = {"a": "storm-a", "b": "storm-a", "c": "storm-b", "d": "storm-c", "e": "storm-d"}
    ratios = {"train": 0.7, "val": 0.15, "test": 0.15}
    splits = split_events(groups, ratios, 42)
    assert splits["a"] == splits["b"]
    assert set(splits.values()) == {"train", "val", "test"}
    assert splits == split_events(groups, ratios, 42)
    with pytest.raises(ValueError):
        split_events({"a": "one", "b": "two"}, ratios, 42)


def test_unverified_events_are_never_guessed_from_filenames(setup):
    root, cfg, protocol, events = setup
    with events.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["verification_status"] = "unverified"
    with events.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVENT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    groups, errors = event_review(events, [f"v{i}" for i in range(4)])
    assert not groups and len(errors) == 4
    plan = experiment.prepare(protocol, events, None, root / "waiting", cfg)
    assert plan["status"] == "prepared_waiting_for_evidence"
    assert not (root / "waiting/data/data.yaml").exists()
    with pytest.raises(ValueError, match="waiting"):
        experiment.run(root / "waiting")
    assert not (root / "waiting/run.lock").exists()


def test_decoded_duplicate_check_catches_metadata_only_image_changes(tmp_path):
    from PIL.PngImagePlugin import PngInfo
    first, second = tmp_path / "a.png", tmp_path / "different-name.png"
    image = Image.fromarray(np.full((64, 64, 3), 17, np.uint8))
    image.save(first)
    metadata = PngInfo()
    metadata.add_text("Description", "different metadata, identical pixels")
    image.save(second, pnginfo=metadata)
    assert digest(first) != digest(second)
    with pytest.raises(ValueError, match="overlap"):
        assert_no_duplicates([{"image_sha256": digest(first), "pixel_sha256": image_digest(first)}],
                             [{"image_sha256": digest(second), "pixel_sha256": image_digest(second)}], "Source/target overlap")


def test_source_yolo_requires_polygon_labels_not_boxes(tmp_path):
    for split, value in (("train", 10), ("val", 20)):
        image, label = tmp_path / "images" / split / "image.png", tmp_path / "labels" / split / "image.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        Image.fromarray(np.full((64, 64, 3), value, np.uint8)).save(image)
        label.write_text("0 0.5 0.5 0.8 0.8")
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "images/train", "val": "images/val", "names": ["flood"]}))
    with pytest.raises(ValueError, match="polygons"):
        source_inventory(path)
    for label in tmp_path.glob("labels/*/*.txt"):
        label.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9")
    assert len(source_inventory(path)) == 2


def test_ready_plan_has_no_test_paths_in_trainer_yaml_and_rejects_drift(fake_baseline):
    root, cfg, protocol, events, source = fake_baseline
    destination = root / "ready"
    plan = experiment.prepare(protocol, events, source, destination, cfg)
    assert plan["status"] == "prepared_ready"
    data = yaml.safe_load((destination / "data/data.yaml").read_text())
    assert set(data) == {"path", "train", "val", "nc", "names"}
    records = json.loads((destination / "target_manifest.json").read_text())
    test = [r for r in records if r["split"] == "test"]
    assert test and all(not r["used_for_training_or_selection"] for r in test)
    assert not (destination / "data/images/test").exists()
    experiment.verify_plan(destination)
    Path(test[0]["annotation"]).write_bytes(b"changed annotation")
    with pytest.raises(ValueError, match="changed"):
        experiment.run(destination)
    assert not FakeYOLO.calls


def test_source_target_overlap_is_rejected_before_training(fake_baseline):
    root, cfg, protocol, events, source = fake_baseline
    manifest = json.loads(source.read_text())
    records, _ = target_inventory(cfg["paths"]["raw_dataset_dir"])
    row = records[0]
    manifest["source_records"][0].update(image=row["image"], image_sha256=row["image_sha256"], pixel_sha256=row["pixel_sha256"])
    save_json(source, manifest)
    with pytest.raises(ValueError, match="overlaps target"):
        experiment.prepare(protocol, events, source, root / "rejected", cfg)
    assert not FakeYOLO.calls


@pytest.mark.parametrize("change", ["external_benchmark", "software_test_as_research"])
def test_external_or_synthetic_baselines_cannot_enter_research_plan(fake_baseline, change):
    root, cfg, protocol, events, source = fake_baseline
    manifest = json.loads(source.read_text())
    if change == "external_benchmark":
        manifest["kind"] = "external_rgb_water_segmentation_benchmark"
    else:
        payload = yaml.safe_load(protocol.read_text())
        payload["purpose"] = "research"
        protocol.write_text(yaml.safe_dump(payload))
    save_json(source, manifest)
    with pytest.raises(ValueError, match="source-only YOLO baseline"):
        experiment.prepare(protocol, events, source, root / "rejected", cfg)


def test_paired_run_uses_same_start_for_all_seeds_and_keeps_negative_results(fake_baseline, monkeypatch):
    root, cfg, protocol, events, source = fake_baseline
    destination = root / "paired"
    plan = experiment.prepare(protocol, events, source, destination, cfg)
    def evaluate(weights, records, protocol, data_cfg, profile):
        true_positive = 80 if Path(weights).name == "baseline.pt" else 60
        return [{"video_id": r["video_id"], "frame_id": r["frame_id"], "event_id": r["event_id"],
                 **experiment.scores({"tp": true_positive, "fp": 10, "fn": 100 - true_positive, "tn": 50})} for r in records]
    monkeypatch.setattr(experiment, "evaluate", evaluate)
    result = experiment.run(destination)
    assert result["status"] == "software_verification_only"
    assert result["fine_tuning_across_seeds"]["iou"]["mean_delta_from_baseline"] < 0
    assert len(FakeYOLO.calls) == 2
    for path, args in FakeYOLO.calls:
        assert path == destination / "baseline.pt"
        assert args["pretrained"] is True and args["resume"] is False
    for seed in (42, 43):
        trace = json.loads((destination / f"initialization_seed_{seed}.json").read_text())
        assert trace["matches_frozen_baseline"]
    assert digest(destination / "baseline.pt") == plan["baseline_sha256"]
    with pytest.raises(FileExistsError):
        experiment.run(destination)


def test_reset_initialization_fails_instead_of_claiming_controlled_result(fake_baseline):
    root, cfg, protocol, events, source = fake_baseline
    destination = root / "reset"
    experiment.prepare(protocol, events, source, destination, cfg)
    FakeYOLO.reset_before_callback = True
    with pytest.raises(ValueError, match="reset or changed"):
        experiment.run(destination)
    assert not (destination / "comparison.json").exists()
    assert json.loads((destination / "state.json").read_text())["status"] == "failed"
