"""Find candidate frame-to-video matches; never infer wall-clock capture time.

This is a diagnostic, not automatic metadata verification. Nonlinear editing,
re-encoding, static frames and missing original video can prevent a constant
interval from being established. The review CSV is deliberately not filled.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def fingerprint(image):
    return cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, detailed = [], []
    for folder in sorted((args.raw / "images").iterdir()):
        if not folder.is_dir():
            continue
        video = args.raw / "video" / f"{folder.name}.mp4"
        if not video.exists():
            rows.append(dict(video_id=folder.name, status="missing_video", matches=0,
                             candidate_interval_seconds="", maximum_pixel_mae=""))
            continue
        images = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        chosen = [images[i] for i in sorted(set(np.linspace(0, len(images) - 1, 7).astype(int)))]
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        decoded, positions = [], []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            decoded.append(fingerprint(image))
            positions.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        cap.release()
        if not decoded:
            raise ValueError(f"Cannot decode {video}")
        decoded = np.stack(decoded)
        matches = []
        for image_path in chosen:
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            suffix = int(image_path.stem.rsplit("_", 1)[1])
            distance = np.abs(decoded - fingerprint(image)).mean(axis=(1, 2, 3))
            best = int(np.argmin(distance))
            near = np.flatnonzero(distance <= distance[best] + 0.25)
            matches.append({"frame_id": image_path.stem, "suffix": suffix,
                            "candidate_video_frame": best, "candidate_offset_seconds": positions[best],
                            "mean_absolute_pixel_difference": float(distance[best]),
                            "ambiguous_near_ties": len(near) > 1})
        acceptable = (len(matches) == 7 and all(m["mean_absolute_pixel_difference"] <= 2.5
                       and not m["ambiguous_near_ties"] for m in matches))
        interval = None
        if acceptable:
            xs = np.array([m["suffix"] for m in matches])
            ys = np.array([m["candidate_offset_seconds"] for m in matches])
            slope, intercept = np.polyfit(xs, ys, 1)
            residual = float(np.max(np.abs(ys - (slope * xs + intercept))))
            acceptable = bool(slope > 0 and residual <= 1 / fps + 0.001)
            if acceptable:
                interval = float(slope)
        record = {"video_id": folder.name, "status": "candidate_constant_interval" if acceptable else "needs_manual_timing_review",
                  "matches": len(matches), "candidate_interval_seconds": interval or "",
                  "maximum_pixel_mae": max((m["mean_absolute_pixel_difference"] for m in matches), default="")}
        rows.append(record)
        detailed.append({**record, "samples": matches})
        print(folder.name, record["status"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "timing_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "timing_match_evidence.json").write_text(json.dumps({
        "status": "diagnostic_only", "method": "Seven uniform image samples matched by 64x64 RGB pixel MAE to all decoded source frames",
        "rule": "Candidates require manual confirmation. No absolute recording times or locations are inferred; source_metadata.review.csv is unchanged.",
        "videos": detailed}, indent=2) + "\n")


if __name__ == "__main__":
    main()
