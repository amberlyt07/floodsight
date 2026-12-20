"""Phase 1 orchestrator: raw dataset -> YOLO-seg training layout in data/processed/.

Usage: python -m src.data.prepare
"""
from __future__ import annotations

import logging
import shutil
from collections import Counter
from pathlib import Path

import yaml

from src.data.discover import discover_pairs, subsample_pairs, video_ids
from src.data.masks import binary_mask_to_yolo_polygons, load_binary_flood_mask, polygons_to_yolo_lines
from src.data.split import split_videos
from src.data.visualize_samples import save_augmentation_preview, save_conversion_samples
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def write_split(pairs_by_split: dict[str, list], processed_dir: Path, data_cfg: dict) -> Counter:
    flood_color_rgb = tuple(data_cfg["flood_color_rgb"])
    tolerance = data_cfg["flood_color_tolerance"]
    min_area = data_cfg["min_contour_area_px"]

    empty_mask_count = Counter()

    for split_name, pairs in pairs_by_split.items():
        images_out = processed_dir / "images" / split_name
        labels_out = processed_dir / "labels" / split_name
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        for pair in pairs:
            dest_image = images_out / f"{pair.frame_id}{pair.image_path.suffix}"
            shutil.copyfile(pair.image_path, dest_image)

            binary = load_binary_flood_mask(str(pair.mask_path), flood_color_rgb, tolerance)
            polygons = binary_mask_to_yolo_polygons(binary, min_area)
            lines = polygons_to_yolo_lines(polygons, class_id=0)

            if not lines:
                empty_mask_count[split_name] += 1

            label_path = labels_out / f"{pair.frame_id}.txt"
            label_path.write_text("\n".join(lines))

    return empty_mask_count


def write_data_yaml(processed_dir: Path) -> Path:
    data_yaml = {
        "path": str(processed_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["flood"],
    }
    out_path = processed_dir / "data.yaml"
    with open(out_path, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    return out_path


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    data_cfg = cfg["data"]

    raw_dir = resolve_path(cfg["paths"]["raw_dataset_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])

    logger.info("Discovering image/annotation pairs in %s ...", raw_dir)
    pairs = discover_pairs(raw_dir)
    logger.info("Found %d usable pairs across %d videos", len(pairs), len(video_ids(pairs)))

    split_cfg = data_cfg["split"]
    splits = split_videos(
        video_ids(pairs),
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=cfg["seed"],
    )
    for split_name, vids in splits.items():
        logger.info("%s: %d videos -> %s", split_name, len(vids), vids)

    pairs_by_split = {
        split_name: [p for p in pairs if p.video_id in vids]
        for split_name, vids in splits.items()
    }

    stride = data_cfg["frame_subsample_stride"]
    for split_name in ("train", "val"):
        before = len(pairs_by_split[split_name])
        pairs_by_split[split_name] = subsample_pairs(pairs_by_split[split_name], stride)
        logger.info(
            "%s: subsampled %d -> %d frames (every %d-th, per video)",
            split_name, before, len(pairs_by_split[split_name]), stride,
        )
    logger.info("test: %d frames (left unsampled)", len(pairs_by_split["test"]))

    logger.info("Converting masks and writing YOLO-seg layout to %s ...", processed_dir)
    empty_mask_count = write_split(pairs_by_split, processed_dir, data_cfg)
    for split_name, count in empty_mask_count.items():
        if count:
            logger.warning(
                "%s: %d frame(s) had no flood pixels (empty label file — valid, "
                "means no water visible in that frame)", split_name, count
            )

    data_yaml_path = write_data_yaml(processed_dir)
    logger.info("Wrote %s", data_yaml_path)

    sample_dir = reports_dir / "phase1_samples"
    logger.info("Saving conversion + augmentation preview samples to %s ...", sample_dir)
    conversion_samples = save_conversion_samples(pairs, data_cfg, sample_dir, seed=cfg["seed"])
    augment_samples = save_augmentation_preview(
        pairs, data_cfg["augmentation"], sample_dir, seed=cfg["seed"]
    )
    logger.info(
        "Saved %d conversion-check images and %d augmentation-preview images",
        len(conversion_samples),
        len(augment_samples),
    )

    logger.info("Phase 1 complete.")


if __name__ == "__main__":
    main()
