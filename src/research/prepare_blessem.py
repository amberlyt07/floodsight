"""Convert publisher BlessemFlood21 rasters to a spatially split YOLO source set.

The internal class name `flood` maps to visible WATER, including natural water.
This adapter does not infer newly inundated ground or add recording metadata.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from src.research.controlled_data import digest, save_json

PUBLISHER = "https://fordatis.fraunhofer.de/handle/fordatis/379"
LICENSE = "https://creativecommons.org/licenses/by-nc-sa/4.0/"


def inside_water(mask, first, second):
    x0, y0 = np.minimum(first, second)
    x1, y1 = np.maximum(first, second)
    line = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.line(line, tuple(first - [x0, y0]), tuple(second - [x0, y0]), 1, 1)
    return bool(np.all(mask[y0:y1 + 1, x0:x1 + 1][line.astype(bool)]))


def polygon_segments(mask, min_area=20):
    """Join inner rings with retraced, water-only bridges for OpenCV/YOLO masks.

    YOLO has no separate hole field. Retraced bridge paths preserve holes when
    rasterized by its polygon2mask routine. Every exported tile is checked for
    pixel fidelity; unrepresentable/low-fidelity tiles are not silently labelled.
    """
    mask = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    polygons = []
    for index, contour in enumerate(contours):
        if hierarchy[0, index, 3] != -1 or cv2.contourArea(contour) < min_area or len(contour) < 3:
            continue
        outline = contour[:, 0].astype(np.int32)
        holes, child = [], int(hierarchy[0, index, 2])
        while child >= 0:
            holes.append(contours[child][:, 0].astype(np.int32))
            child = int(hierarchy[0, child, 0])
        while holes:
            options = []
            for hole_id, hole in enumerate(holes):
                distances = ((outline[:, None, :].astype(np.float32) - hole[None, :, :]) ** 2).sum(axis=2)
                count = min(256, distances.size)
                choices = np.argpartition(distances.ravel(), count - 1)[:count]
                options.extend((float(distances.ravel()[choice]), hole_id, int(choice // len(hole)), int(choice % len(hole))) for choice in choices)
            bridge = next(((hole_id, oi, hi) for _, hole_id, oi, hi in sorted(options)
                           if inside_water(mask, outline[oi], holes[hole_id][hi])), None)
            if bridge is None:
                raise ValueError("No water-only bridge could preserve a mask hole")
            hole_id, oi, hi = bridge
            hole = holes.pop(hole_id)
            ring = np.concatenate((hole[hi:], hole[:hi + 1]))
            outline = np.concatenate((outline[:oi + 1], ring, outline[oi:]))
        polygons.append(outline)
    return polygons


def polygon_fidelity(mask, polygons):
    reconstructed = np.zeros_like(mask, dtype=np.uint8)
    for polygon in polygons:
        cv2.fillPoly(reconstructed, [polygon.astype(np.int32)], 1)
    union = np.count_nonzero(reconstructed | mask)
    return np.count_nonzero(reconstructed & mask) / union if union else 1.0


def assign_blocks(tiles, block_tiles=8, validation_fraction=0.2, buffer_tiles=1, seed=42):
    """Stratify source-only blocks by water presence; buffer training tiles.

    Source validation is spatially separated within one event, not a second
    independent flood event. No target annotations or metrics choose this split.
    """
    if block_tiles < 2 or buffer_tiles < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Use blocks >=2 tiles, a positive gap and validation fraction between zero and one")
    blocks = {}
    for row in tiles:
        block = (row["row"] // block_tiles, row["col"] // block_tiles)
        blocks.setdefault(block, []).append(row)
    positive = [b for b, rows in blocks.items() if any(r["water_pixels"] for r in rows)]
    negative = [b for b in blocks if b not in positive]
    if len(positive) < 2:
        raise ValueError("Need at least two water-containing spatial blocks for source training/validation")
    rng = random.Random(seed)
    validation = set()
    for values in (sorted(positive), sorted(negative)):
        rng.shuffle(values)
        number = min(len(values) - 1, max(1, round(len(values) * validation_fraction))) if len(values) > 1 else 0
        validation.update(values[:number])
    held_out = [(r["row"], r["col"]) for b in validation for r in blocks[b]]
    for row in tiles:
        block = (row["row"] // block_tiles, row["col"] // block_tiles)
        if block in validation:
            row["split"] = "val"
        elif any(abs(row["row"] - rr) <= buffer_tiles and abs(row["col"] - cc) <= buffer_tiles for rr, cc in held_out):
            row["split"] = "buffer_excluded"
        else:
            row["split"] = "train"
        row["block_id"] = f"{block[0]}_{block[1]}"
    for role in ("train", "val"):
        if not any(r["split"] == role and r["water_pixels"] for r in tiles):
            raise ValueError(f"No source water tiles remain in {role}; review spatial split before proceeding")
    return tiles


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scale_rgb(image, limits):
    if limits is None:
        return image.astype(np.uint8)
    lo, hi = np.asarray(limits[0]), np.asarray(limits[1])
    if np.any(hi <= lo):
        raise ValueError("Training-only radiometric range is degenerate")
    return np.rint(np.clip((image.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def convert(rgb_path, mask_path, output, *, tile_size=512, block_tiles=8, buffer_tiles=1,
            validation_fraction=0.2, seed=42, min_valid_fraction=0.99, min_area=20,
            min_polygon_iou=0.99):
    import rasterio
    from rasterio.windows import Window
    rgb_path, mask_path, output = Path(rgb_path).resolve(), Path(mask_path).resolve(), Path(output).resolve()
    if tile_size < 32 or tile_size & (tile_size - 1):
        raise ValueError("Tile size must be a power of two for exact normalized pixel coordinates")
    if not 0 < min_valid_fraction <= 1 or not 0 < min_polygon_iou <= 1:
        raise ValueError("Validity and polygon-fidelity fractions must be between zero and one")
    output.mkdir(parents=True, exist_ok=False)
    rejected, tiles, seen, samples = [], [], {}, {}
    summary = {"status": "preparing", "created_at": datetime.now(timezone.utc).isoformat(),
               "dataset": "BlessemFlood21", "publisher": PUBLISHER, "license": LICENSE,
               "event": "Erftstadt-Blessem, Germany, July 2021", "internal_class_name": "flood",
               "positive_semantics": "Visible water (natural water bodies AND floodwater), not proof of newly inundated ground",
               "settings": dict(tile_size=tile_size, block_tiles=block_tiles, buffer_tiles=buffer_tiles,
                                validation_fraction=validation_fraction, seed=seed, min_valid_fraction=min_valid_fraction,
                                min_contour_area=min_area, min_polygon_iou=min_polygon_iou),
               "conversion_environment": {"rasterio": rasterio.__version__, "GDAL": rasterio.__gdal_version__,
                                          "numpy": np.__version__, "opencv": cv2.__version__},
               "limitations": ["Aerial-to-ground domain shift; one source event only.",
                               "Masks are NIR-assisted human-in-the-loop annotations, not independent survey ground truth.",
                               "Internal class alias flood includes natural water; report source/target label differences.",
                               "Spatial source validation is not independent-event validation.",
                               "YOLO resamples polygons and predicts instance masks; native-mask fidelity does not guarantee model accuracy."]}
    save_json(output / "preparation.json", summary)
    try:
        with rasterio.Env(GDAL_CACHEMAX=256 * 1024 * 1024), rasterio.open(rgb_path) as rgb, rasterio.open(mask_path) as labels:
            if rgb.count != 3 or len(set(rgb.dtypes)) != 1 or rgb.dtypes[0] not in {"uint8", "uint16"}:
                raise ValueError("Expected the publisher's three-channel integer RGB raster; no implicit NIR input")
            if tuple(c.name for c in rgb.colorinterp) != ("red", "green", "blue"):
                raise ValueError("RGB band order is not explicitly red/green/blue")
            if labels.count != 1 or (rgb.width, rgb.height, rgb.crs, rgb.transform) != (labels.width, labels.height, labels.crs, labels.transform):
                raise ValueError("Image and mask dimensions, CRS or geotransform do not match")
            summary["raster"] = {"width": rgb.width, "height": rgb.height, "crs": str(rgb.crs),
                                  "transform": list(rgb.transform), "bounds": list(rgb.bounds),
                                  "dtypes": rgb.dtypes, "colorinterp": [c.name for c in rgb.colorinterp],
                                  "full_tiles": (rgb.height // tile_size) * (rgb.width // tile_size),
                                  "edge_rows_dropped": rgb.height % tile_size, "edge_columns_dropped": rgb.width % tile_size}
            for row in range(rgb.height // tile_size):
                for col in range(rgb.width // tile_size):
                    window = Window(col * tile_size, row * tile_size, tile_size, tile_size)
                    image = rgb.read(window=window).transpose(1, 2, 0)
                    mask = labels.read(1, window=window)
                    if not np.isin(mask, [0, 1]).all():
                        raise ValueError("Unexpected label values; water=1/background=0 must be explicit")
                    valid = (rgb.dataset_mask(window=window) != 0) & image.any(axis=2)
                    key = {"row": row, "col": col}
                    if float(valid.mean()) < min_valid_fraction:
                        rejected.append({**key, "reason": "insufficient valid RGB coverage"})
                        continue
                    pix_hash = hashlib.sha256(f"{image.dtype}:RGB:{tile_size}:{tile_size}:".encode() + image.tobytes()).hexdigest()
                    if pix_hash in seen:
                        rejected.append({**key, "reason": "duplicate decoded image tile", "duplicate_of": seen[pix_hash]})
                        continue
                    seen[pix_hash] = f"{row}_{col}"
                    try:
                        polygons = polygon_segments(mask.astype(np.uint8), min_area)
                        fidelity = polygon_fidelity(mask.astype(np.uint8), polygons)
                        if fidelity < min_polygon_iou:
                            rejected.append({**key, "reason": "polygon fidelity below threshold", "polygon_iou": fidelity})
                            continue
                    except ValueError as error:
                        rejected.append({**key, "reason": str(error)})
                        continue
                    tiles.append({**key, "water_pixels": int((mask == 1).sum()),
                                  "valid_fraction": float(valid.mean()), "pixel_sha256": pix_hash,
                                  "polygon_iou": float(fidelity)})
                    sample = image[::16, ::16].reshape(-1, 3)
                    samples[(row, col)] = sample[sample.any(axis=1)]
                if row % 8 == 0:
                    print(f"Inspected raster row {row + 1}/{rgb.height // tile_size}; {len(tiles)} usable tiles", flush=True)
            assign_blocks(tiles, block_tiles, validation_fraction, buffer_tiles, seed)
            limits = None
            if rgb.dtypes[0] == "uint16":
                training_pixels = np.concatenate([samples[(t["row"], t["col"])] for t in tiles if t["split"] == "train"])
                limits = np.percentile(training_pixels, [2, 98], axis=0).tolist()
                summary["radiometry"] = {"method": "per-channel 2nd/98th percentiles fitted on valid TRAIN tile samples only; clip and round to uint8",
                                         "percentile_limits": limits, "sampling": "every 16th source pixel in both axes", "sample_pixels": len(training_pixels)}
            else:
                summary["radiometry"] = {"method": "uint8 identity; no intensity fitting"}
            samples.clear()
            exported, scaled_seen = [], {}
            for index, tile in enumerate(tiles):
                role = tile["split"]
                if role == "buffer_excluded":
                    continue
                window = Window(tile["col"] * tile_size, tile["row"] * tile_size, tile_size, tile_size)
                image = scale_rgb(rgb.read(window=window).transpose(1, 2, 0), limits)
                mask = labels.read(1, window=window).astype(np.uint8)
                polygons = polygon_segments(mask, min_area)
                pixel_sha = hashlib.sha256(f"RGB:{tile_size}:{tile_size}:".encode() + image.tobytes()).hexdigest()
                if pixel_sha in scaled_seen:
                    rejected.append({"row": tile["row"], "col": tile["col"], "reason": "duplicate image after radiometric scaling"})
                    continue
                scaled_seen[pixel_sha] = (tile["row"], tile["col"])
                name = f"blessem_r{tile['row']:03d}_c{tile['col']:03d}"
                image_path = output / "images" / role / (name + ".png")
                label_path = output / "labels" / role / (name + ".txt")
                mask_output = output / "masks" / role / (name + ".png")
                for path in (image_path, label_path, mask_output):
                    path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(image_path, compress_level=1)
                Image.fromarray(mask * 255).save(mask_output, compress_level=1)
                lines = ["0 " + " ".join(f"{value / tile_size:.9f}" for value in polygon.flatten()) for polygon in polygons]
                label_path.write_text("\n".join(lines))
                exported.append({**tile, "pixel_sha256": pixel_sha, "image": str(image_path), "label": str(label_path), "mask": str(mask_output),
                                 "image_sha256": digest(image_path), "label_sha256": digest(label_path), "mask_sha256": digest(mask_output)})
                if index % 200 == 0:
                    print(f"Exported {len(exported)} source tiles", flush=True)
        for role in ("train", "val"):
            if not any(t["split"] == role and t["water_pixels"] > 0 for t in exported):
                raise ValueError(f"No positive {role} tiles after export checks")
        write_csv(output / "tiles.csv", tiles)
        write_csv(output / "exported_manifest.csv", exported)
        save_json(output / "rejected_tiles.json", rejected)
        data_yaml = {"path": str(output), "train": "images/train", "val": "images/val", "nc": 1, "names": ["flood"]}
        (output / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))
        summary.update(status="converted_pending_independence_audit", n_usable_tiles=len(tiles), n_exported=len(exported),
                       split_counts=dict(Counter(t["split"] for t in exported)), buffer_tiles_excluded=sum(t["split"] == "buffer_excluded" for t in tiles),
                       positive_tiles={role: sum(t["split"] == role and t["water_pixels"] > 0 for t in exported) for role in ("train", "val")},
                       minimum_polygon_iou=min(t["polygon_iou"] for t in exported),
                       rejection_counts=dict(Counter(r["reason"] for r in rejected)),
                       input_files={"rgb": {"path": str(rgb_path), "sha256": digest(rgb_path)},
                                    "mask": {"path": str(mask_path), "sha256": digest(mask_path)}},
                       converter_sha256=digest(__file__))
        save_json(output / "preparation.json", summary)
        return summary
    except Exception as error:
        summary.update(status="failed", error=str(error))
        save_json(output / "preparation.json", summary)
        raise


def audit_source(output, target_raw, initial_weights):
    """Check exported bytes, source/target independence and local initialization.

    Records an AUTOMATED audit, never a student/supervisor/author sign-off.
    Does not train a model or fill target recording/event metadata.
    """
    from ultralytics import YOLO
    import ultralytics
    from src.research.controlled_data import assert_no_duplicates, json_digest, source_inventory, target_inventory, verify_files
    from src.research.controlled_yolo import inspect_model
    from src.research.fetch_blessem import FILES, verify_file
    output, initial_weights = Path(output).resolve(), Path(initial_weights).resolve()
    prepared = json.loads((output / "preparation.json").read_text())
    if prepared["status"] not in {"converted_pending_independence_audit", "source_data_ready"}:
        raise ValueError("Finish conversion before the independence audit")
    for role in ("rgb", "mask"):
        recorded = prepared["input_files"][role]
        result = verify_file(recorded["path"], next(f for f in FILES if f["role"] == role))
        if result["sha256"] != recorded["sha256"]:
            raise ValueError("A raw publisher raster changed after conversion")
    with (output / "exported_manifest.csv").open(newline="") as stream:
        exported = list(csv.DictReader(stream))
    verify_files(exported)
    if any(digest(row["mask"]) != row["mask_sha256"] for row in exported):
        raise ValueError("A converted source mask changed")
    source = source_inventory(output / "data.yaml")
    target, excluded = target_inventory(target_raw)
    assert_no_duplicates(source, target, "Blessem source data overlaps Parepare target data")
    if not initial_weights.is_file():
        raise ValueError("Provide the existing local COCO initialization; nothing is downloaded automatically")
    model = YOLO(str(initial_weights))
    profile = inspect_model(model, flood=False)
    coco = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/datasets/coco.yaml").read_text())["names"]
    if model.names != coco:
        raise ValueError("Source initialization is not the generic COCO class space")
    stamp = datetime.now(timezone.utc).isoformat()
    report = {"status": "source_data_ready", "audited_at": stamp, "source_images": len(source),
              "source_split_counts": dict(Counter(row["split"] for row in source)),
              "source_positive_tiles": {role: sum(row["split"] == role and row["has_flood_polygon"] for row in source) for role in ("train", "val")},
              "target_readable_pairs": len(target), "target_excluded_pairs": len(excluded),
              "exact_file_matches": 0, "exact_decoded_image_matches": 0,
              "source_manifest_sha256": json_digest(source), "target_manifest_sha256": json_digest(target),
              "initialization_profile": profile, "initialization_sha256": digest(initial_weights),
              "baseline_training_started": False, "target_recording_metadata_modified": False,
              "review_type": "Automated source setup audit; no human sign-off is asserted",
              "limitations": prepared["limitations"] + ["Exact duplicate checks do not detect all edits/recompressions; geographic provenance is supplied by the dataset authors."]}
    review = {"dataset_name": "BlessemFlood21 v.01.24 — spatially split RGB water-extent source tiles",
              "dataset_reference": PUBLISHER,
              "license_reference": LICENSE,
              "label_definition": "Internal class 0/flood = author water label 1: visible water, including natural water bodies and floodwater. Background=0. Aerial RGB source; this is not a newly-inundated-ground label.",
              "independence_evidence": f"Publisher/paper identify Erftstadt-Blessem, Germany, July 2021, while the target paper identifies Parepare, Indonesia. {len(source)} exported source images were compared against {len(target)} readable target pairs: no exact file or decoded-image matches. See yolo/independence_audit.json; near-duplicate edits are not exhaustively detected.",
              "initialisation_reference": f"Existing local Ultralytics YOLOv8n-seg generic COCO checkpoint {initial_weights.name}, SHA256 {report['initialization_sha256']}; checked actual graph and 80-class COCO labels. No target-trained flood checkpoint used.",
              "reviewed_by": "Codex — automated publisher-record, geometry, checksum, format and duplicate audit",
              "reviewed_at": stamp, "target_dataset_excluded": True,
              "review_type": "automated_setup_audit", "human_signoff": "not_recorded",
              "prepared_data": str(output / "data.yaml"), "audit_report": str(output / "independence_audit.json")}
    save_json(output / "independence_audit.json", report)
    save_json(output.parent / "source_review.json", review)
    prepared["status"] = "source_data_ready"
    save_json(output / "preparation.json", prepared)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--mask", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-raw", type=Path)
    parser.add_argument("--initial-weights", type=Path)
    args = parser.parse_args()
    from src.research.fetch_blessem import FILES, verify_file
    verify_file(args.mask, next(item for item in FILES if item["role"] == "mask"))
    verify_file(args.rgb, next(item for item in FILES if item["role"] == "rgb"))
    result = convert(args.rgb, args.mask, args.output)
    if bool(args.target_raw) != bool(args.initial_weights):
        parser.error("Supply both --target-raw and --initial-weights for the independence audit")
    if args.target_raw:
        audit_source(args.output, args.target_raw, args.initial_weights)
        result["status"] = "source_data_ready"
    print(json.dumps({k: result[k] for k in ("status", "n_exported", "split_counts", "positive_tiles", "minimum_polygon_iou")}, indent=2))


if __name__ == "__main__":
    main()
