"""Local data/evidence checks for the paired YOLO experiment.

Hashes detect identical files/decoded images; a person's source review is
still needed for edited duplicates, event identity and provenance authenticity.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from src.data.discover import discover_pairs
from src.sources import recording_time

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
EVENT_FIELDS = ("video_id", "event_id", "event_evidence", "verified_by", "verified_at", "verification_status")
UNKNOWN = {"", "unknown", "unverified", "tbd", "todo", "n/a", "none", "nan"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def image_digest(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
        width, height = image.size
        payload = f"RGB:{width}:{height}:".encode() + image.tobytes()
        return hashlib.sha256(payload).hexdigest()


def target_inventory(raw):
    records, excluded = [], []
    for pair in discover_pairs(raw):
        try:
            pixels = image_digest(pair.image_path)
            with Image.open(pair.mask_path) as annotation:
                annotation.load()
        except (OSError, ValueError) as error:
            excluded.append({"video_id": pair.video_id, "frame_id": pair.frame_id, "reason": str(error)})
            continue
        records.append({"video_id": pair.video_id, "frame_id": pair.frame_id,
                        "image": str(pair.image_path.resolve()), "annotation": str(pair.mask_path.resolve()),
                        "image_sha256": digest(pair.image_path), "annotation_sha256": digest(pair.mask_path),
                        "pixel_sha256": pixels})
    if not records:
        raise ValueError("No readable target frames and annotations")
    return records, excluded


def verify_files(records):
    for row in records:
        for field in ("image", "annotation", "label"):
            if field in row and digest(row[field]) != row[f"{field}_sha256"]:
                raise ValueError(f"Frozen {field} changed: {row[field]}")


def event_review(path, video_ids):
    if path is None or not Path(path).is_file():
        return {}, ["A reviewed event sheet is required; dates are not inferred from clip IDs."]
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if set(EVENT_FIELDS) - set(reader.fieldnames or []):
            return {}, ["Event sheet needs: " + ", ".join(EVENT_FIELDS)]
        rows = [{key: str(value or "").strip() for key, value in row.items() if key is not None} for row in reader]
    ids = [r["video_id"].strip() for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != set(video_ids):
        return {}, ["Event sheet must contain exactly one row for every target video, with no extra IDs."]
    groups, errors = {}, []
    for row in rows:
        if row["verification_status"].strip().lower() != "verified" or any(
                row[key].strip().lower() in UNKNOWN for key in EVENT_FIELDS[:-1]):
            errors.append(f"{row['video_id']}: event identity/evidence is unverified")
            continue
        try:
            recording_time(row["verified_at"], "UTC")
        except ValueError as error:
            errors.append(f"{row['video_id']}: invalid review date: {error}")
            continue
        groups[row["video_id"].strip()] = row["event_id"].strip()
    if not errors and len(set(groups.values())) < 3:
        errors.append("At least three verified events are needed for nonempty train, validation and test groups.")
    return groups, errors


def split_events(groups, ratios, seed):
    if set(ratios) != {"train", "val", "test"} or any(not math.isfinite(float(v)) or v <= 0 for v in ratios.values()) or not math.isclose(sum(ratios.values()), 1):
        raise ValueError("Supply positive train/val/test ratios summing to one")
    events = sorted(set(groups.values()))
    if len(events) < 3:
        raise ValueError("At least three independent event groups are required")
    random.Random(seed).shuffle(events)
    n_train = max(1, min(len(events) - 2, round(len(events) * ratios["train"])))
    n_val = max(1, min(len(events) - n_train - 1, round(len(events) * ratios["val"])))
    subsets = {"train": events[:n_train], "val": events[n_train:n_train + n_val], "test": events[n_train + n_val:]}
    roles = {event: role for role, values in subsets.items() for event in values}
    return {video: roles[event] for video, event in groups.items()}


def assert_no_duplicates(left, right, message):
    for key in ("image_sha256", "pixel_sha256"):
        if {r[key] for r in left} & {r[key] for r in right}:
            raise ValueError(message + f" ({key})")


def assert_split_independence(records):
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        assert_no_duplicates([r for r in records if r["split"] == first],
                             [r for r in records if r["split"] == second],
                             f"Identical target images cross {first}/{second} partitions")


def source_inventory(data_yaml):
    """Supported input: local YOLO image/label directories, one flood class.

    Deliberately excludes remote URLs, auto-download hooks and image-list files.
    The source test partition, if present, is not used for training or selection.
    """
    data_yaml = Path(data_yaml).resolve()
    data = yaml.safe_load(data_yaml.read_text())
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if names != ["flood"] or data.get("nc", 1) != 1 or "download" in data:
        raise ValueError("Source YAML must have one class named flood and no download hook")
    root = Path(data.get("path", data_yaml.parent))
    root = (data_yaml.parent / root).resolve() if not root.is_absolute() else root.resolve()
    records = []
    for split in ("train", "val"):
        entry = data.get(split)
        if not isinstance(entry, str) or "://" in entry:
            raise ValueError("Source train/val must be local image directories")
        folder = (root / entry).resolve()
        if not folder.is_dir():
            raise ValueError(f"Missing source image directory: {folder}")
        subset = []
        for image in sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_TYPES):
            parts = list(image.parts)
            indices = [i for i, part in enumerate(parts) if part == "images"]
            if not indices:
                raise ValueError("Source layout must use matching images/ and labels/ directories")
            parts[indices[-1]] = "labels"
            label = Path(*parts).with_suffix(".txt")
            if not label.is_file():
                raise ValueError(f"Missing source segmentation label: {label}")
            positive = False
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                values = [float(v) for v in line.split()]
                if len(values) < 7 or len(values) % 2 != 1 or values[0] != 0 or not all(
                        math.isfinite(v) and 0 <= v <= 1 for v in values[1:]):
                    raise ValueError(f"Expected class-0 segmentation polygons, not boxes: {label}")
                if len(set(zip(values[1::2], values[2::2]))) < 3:
                    raise ValueError(f"Degenerate source polygon: {label}")
                positive = True
            subset.append({"split": split, "image": str(image), "label": str(label),
                           "image_sha256": digest(image), "label_sha256": digest(label),
                           "pixel_sha256": image_digest(image), "has_flood_polygon": positive})
        if not subset or not any(r["has_flood_polygon"] for r in subset):
            raise ValueError(f"Source {split} must contain images and positive flood polygons")
        records.extend(subset)
    assert_no_duplicates([r for r in records if r["split"] == "train"],
                         [r for r in records if r["split"] == "val"], "Source train/val images overlap")
    return records


def source_review(path):
    data = json.loads(Path(path).read_text())
    required = ("dataset_name", "dataset_reference", "license_reference", "label_definition",
                "independence_evidence", "initialisation_reference", "reviewed_by", "reviewed_at")
    if data.get("target_dataset_excluded") is not True or any(str(data.get(k, "")).strip().lower() in UNKNOWN for k in required):
        raise ValueError("Complete the source-data provenance review and affirm target_dataset_excluded only after checking the evidence")
    recording_time(data["reviewed_at"], "UTC")
    return data
