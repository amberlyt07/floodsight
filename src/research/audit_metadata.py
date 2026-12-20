"""Inventory evidence without converting file dates/IDs into recording facts.

Run with FloodSight's Python and PYTHONPATH pointing to its project root.
The review CSV intentionally leaves unverified recording fields blank.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
from PIL import Image, ExifTags

from src.data.discover import discover_pairs, video_ids
from src.data.split import split_videos
from src.utils.config import load_config


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def movie_header(path):
    """Read real MP4 atoms, not incidental 'mvhd' text in compressed pixels."""
    result = {}
    with path.open("rb") as stream:
        def walk(start, end):
            pos = start
            while pos + 8 <= end:
                stream.seek(pos)
                size, kind = struct.unpack(">I4s", stream.read(8))
                header = 8
                if size == 1:
                    size = struct.unpack(">Q", stream.read(8))[0]
                    header = 16
                elif size == 0:
                    size = end - pos
                if size < header or pos + size > end:
                    return
                if kind == b"moov":
                    walk(pos + header, pos + size)
                elif kind == b"mvhd":
                    stream.seek(pos + header)
                    data = stream.read(min(40, size - header))
                    version = data[0]
                    if version not in (0, 1):
                        return
                    creation, modification = struct.unpack_from(">QQ" if version else ">II", data, 4)
                    result.update(version=version,
                                  creation_seconds_since_1904=creation,
                                  modification_seconds_since_1904=modification)
                    for key, value in (("creation_time_candidate", creation),
                                       ("modification_time_candidate", modification)):
                        result[key] = ((datetime(1904, 1, 1, tzinfo=timezone.utc)
                                        + timedelta(seconds=value)).isoformat() if value else None)
                pos += size
        walk(0, path.stat().st_size)
    result["interpretation"] = "Container/encoding evidence only; not verified capture time"
    return result


def exif_candidates(path):
    """Only capture-relevant tags; do not expose arbitrary binary editor blobs."""
    with Image.open(path) as image:
        exif = image.getexif()
        result = {}
        if exif:
            for tag in (306, 36867, 36868, 36880, 36881, 36882):
                value = exif.get(tag)
                if value is not None:
                    result[ExifTags.TAGS.get(tag, str(tag))] = str(value)
            for ifd in (34665, 34853):
                try:
                    values = exif.get_ifd(ifd)
                except (KeyError, SyntaxError, ValueError):
                    values = {}
                if ifd == 34853 and values:
                    result["GPS_candidates"] = {
                        ExifTags.GPSTAGS.get(k, str(k)): str(v)[:300] for k, v in values.items()}
                elif values:
                    for k in (306, 36867, 36868, 36880, 36881, 36882):
                        if k in values:
                            result[ExifTags.TAGS.get(k, str(k))] = str(values[k])
        return result


def write_csv(path, rows, columns=None):
    columns = columns or list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    pairs = discover_pairs(args.raw)
    splits = split_videos(video_ids(pairs), **{
        f"{key}_ratio": cfg["data"]["split"][key] for key in ("train", "val", "test")}, seed=cfg["seed"])
    partition = {video: split for split, videos in splits.items() for video in videos}
    details, inventory, review, frames = [], [], [], []
    for video_id in video_ids(pairs):
        selected = [p for p in pairs if p.video_id == video_id]
        clip = args.raw / "video" / f"{video_id}.mp4"
        images = sorted(p for p in (args.raw / "images" / video_id).iterdir()
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        candidate_tags = []
        unreadable = []
        for image in images:
            try:
                values = exif_candidates(image)
                if values:
                    candidate_tags.append({"file": image.name, "tags": values})
            except (OSError, ValueError) as error:
                unreadable.append({"file": image.name, "error": str(error)})
        record = {"video_id": video_id, "split": partition[video_id],
                  "paired_frames": len(selected), "raw_images": len(images),
                  "source_video_present": clip.exists(),
                  "source_video_sha256": sha256(clip) if clip.exists() else "",
                  "capture_tag_candidates": candidate_tags,
                  "unreadable_images": unreadable}
        if clip.exists():
            cap = cv2.VideoCapture(str(clip))
            record.update(video_frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                          video_fps=cap.get(cv2.CAP_PROP_FPS),
                          width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
            record["container_metadata"] = movie_header(clip)
        record["weather_eligible"] = False
        record["blocking_fields"] = ["recording_location", "capture_time_and_timezone",
                                     "verified_event_id", "source_frame_timing"]
        details.append(record)
        inventory.append({key: record.get(key, "") for key in (
            "video_id", "split", "paired_frames", "raw_images", "source_video_present",
            "source_video_sha256", "video_frame_count", "video_fps", "width", "height",
            "weather_eligible")})
        review.append(dict(video_id=video_id, event_id="", source_name="ParepareInformasi / Mendeley (dataset-level source)",
                           latitude="", longitude="", recorded_at="", timezone="",
                           frame_interval_seconds="", provenance="",
                           verification_status="unverified", original_source_url="",
                           location_evidence="", recording_time_evidence="", event_evidence="",
                           timing_evidence="", verified_by="", verified_at="",
                           notes="Missing source MP4" if not clip.exists() else ""))
        for pair in selected:
            frames.append({"video_id": video_id, "frame_id": pair.frame_id,
                           "split": partition[video_id], "image": str(pair.image_path),
                           "annotation": str(pair.mask_path), "image_sha256": sha256(pair.image_path),
                           "annotation_sha256": sha256(pair.mask_path)})
    write_csv(out / "video_inventory.csv", inventory)
    # Never overwrite a person's manual review work on a repeat audit.
    review_path = out / "source_metadata.review.csv"
    if not review_path.exists():
        write_csv(review_path, review)
    write_csv(out / "frame_manifest.csv", frames)
    summary = {"status": "metadata_incomplete", "videos": len(details),
               "source_videos": sum(r["source_video_present"] for r in details),
               "paired_frames": len(pairs), "test_frames": sum(p["split"] == "test" for p in frames),
               "weather_eligible_videos": 0,
               "frames_with_capture_tag_candidates": sum(len(r["capture_tag_candidates"]) for r in details),
               "unreadable_images": sum(len(r["unreadable_images"]) for r in details),
               "source": "https://doi.org/10.17632/3kzr8mt8s2.3",
               "known_location": "Parepare, South Sulawesi, Indonesia (dataset-level only)",
               "original_account": "@ParepareInformasi (dataset paper)",
               "rule": "No filename date, file creation date or city centroid is accepted as verified recording metadata.",
               "splits": splits}
    (out / "metadata_audit.json").write_text(json.dumps({"summary": summary, "videos": details}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
