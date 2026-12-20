"""Validate a human-reviewed evidence sheet before exporting weather metadata.

This checks completeness and consistency; it cannot authenticate external
evidence. A named reviewer must inspect the source material and sign off.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from src.data.discover import discover_pairs, video_ids
from src.data.split import split_videos
from src.sources import SourceMetadata, recording_time
from src.utils.config import load_config, resolve_path

CORE_FIELDS = ("video_id", "event_id", "source_name", "latitude", "longitude",
               "recorded_at", "timezone", "frame_interval_seconds", "provenance")
EVIDENCE_FIELDS = ("location_evidence", "recording_time_evidence", "event_evidence",
                   "timing_evidence", "verified_by", "verified_at")
PLACEHOLDERS = {"", "unknown", "unverified", "tbd", "todo", "n/a", "none", "nan"}


def validate_review(rows, expected_splits):
    errors, normalized = [], []
    ids = [row.get("video_id", "").strip() for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate video_id rows are not allowed")
    missing, extra = set(expected_splits) - set(ids), set(ids) - set(expected_splits)
    if missing:
        errors.append(f"Missing dataset videos: {sorted(missing)}")
    if extra:
        errors.append(f"Unknown dataset videos: {sorted(extra)}")
    event_partitions = {}
    for original in rows:
        row = {k: str(v or "").strip() for k, v in original.items()}
        video = row.get("video_id", "(missing video_id)")
        needed = [key for key in (*CORE_FIELDS, *EVIDENCE_FIELDS)
                  if row.get(key, "").lower() in PLACEHOLDERS]
        if needed:
            errors.append(f"{video}: missing verified fields: {', '.join(needed)}")
        if row.get("verification_status", "").lower() != "verified":
            errors.append(f"{video}: verification_status must be verified after a human evidence review")
        if needed or row.get("verification_status", "").lower() != "verified":
            continue
        try:
            source = SourceMetadata(row["source_name"], "upload", latitude=float(row["latitude"]),
                                    longitude=float(row["longitude"]), recorded_at=row["recorded_at"],
                                    timezone=row["timezone"], event_id=row["event_id"]).validate()
            interval = float(row["frame_interval_seconds"])
            if not math.isfinite(interval) or not 0 < interval <= 3600:
                raise ValueError("frame interval must be finite and between 0 and 3600 seconds")
            recording_time(row["verified_at"], "UTC")
            # Preserve the explicit location/time supplied by the reviewer.
            # Normalise absolute time to UTC for reproducible weather requests.
            row["recorded_at"] = source.recorded_at
            row["verification_status"] = "verified"
            normalized.append(row)
            split = expected_splits.get(video)
            if split:
                event_partitions.setdefault(row["event_id"], set()).add(split)
        except (ValueError, TypeError) as error:
            errors.append(f"{video}: {error}")
    for event, partitions in event_partitions.items():
        if len(partitions) > 1:
            errors.append(f"Event {event!r} crosses segmentation partitions {sorted(partitions)}; "
                          "do not move already-seen videos into the test split. Rebuild an event-disjoint training experiment.")
    return errors, normalized


def export_verified(review_path, expected_splits, output=None):
    with Path(review_path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    required = set(CORE_FIELDS) | set(EVIDENCE_FIELDS) | {"verification_status"}
    missing = sorted(required - set(fields))
    errors, normalized = validate_review(rows, expected_splits)
    if missing:
        errors.insert(0, f"Review sheet is missing columns: {', '.join(missing)}")
    report = {"status": "ready" if not errors else "blocked_missing_verified_metadata",
              "reviewed_rows": len(rows), "eligible_rows": len(normalized) if not errors else 0,
              "errors": errors,
              "scope": "Schema and split consistency checks; the named human reviewer remains responsible for evidence authenticity."}
    if not errors and output is not None:
        # Exclusive creation preserves any existing approved metadata file.
        with Path(output).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(normalized)
        report["exported"] = str(output)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg = load_config()
    pairs = discover_pairs(resolve_path(cfg["paths"]["raw_dataset_dir"]))
    splits = split_videos(video_ids(pairs), **{f"{key}_ratio": cfg["data"]["split"][key]
                          for key in ("train", "val", "test")}, seed=cfg["seed"])
    partition = {video: split for split, videos in splits.items() for video in videos}
    report = export_verified(args.review, partition, args.output)
    payload = json.dumps(report, indent=2) + "\n"
    if args.report:
        args.report.write_text(payload)
    print(payload)
    if report["errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
