"""Pair up raw images with their annotation masks, handling the dataset's known quirks:
mixed image extensions (.jpg/.png) and a handful of orphan annotations with no image.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class FramePair:
    video_id: str
    frame_id: str          # e.g. "2022111801_000"
    image_path: Path
    mask_path: Path


def discover_pairs(raw_dataset_dir: str | Path) -> list[FramePair]:
    raw_dir = Path(raw_dataset_dir)
    images_dir = raw_dir / "images"
    annotations_dir = raw_dir / "annotations"

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset dir not found: {raw_dir}. Download the Mendeley flood "
            f"dataset (DOI 10.17632/3kzr8mt8s2.3) and place it there — see README.md."
        )
    if not images_dir.exists() or not annotations_dir.exists():
        raise FileNotFoundError(
            f"Expected '{images_dir}' and '{annotations_dir}' — raw dataset layout "
            f"looks different than expected. See README.md for the expected structure."
        )

    pairs: list[FramePair] = []
    skipped: list[str] = []

    for video_dir in sorted(annotations_dir.iterdir()):
        if not video_dir.is_dir():
            continue
        video_id = video_dir.name
        image_video_dir = images_dir / video_id

        for mask_path in sorted(video_dir.glob("*.png")):
            frame_id = mask_path.stem
            image_path = _find_image(image_video_dir, frame_id)
            if image_path is None:
                skipped.append(frame_id)
                continue
            pairs.append(FramePair(video_id, frame_id, image_path, mask_path))

    if skipped:
        logger.warning(
            "%d annotation frame(s) had no matching image and were skipped "
            "(e.g. %s)", len(skipped), skipped[:5]
        )

    if not pairs:
        raise RuntimeError("No image/annotation pairs found — check data/raw/ layout.")

    return pairs


def _find_image(image_video_dir: Path, frame_id: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = image_video_dir / f"{frame_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def video_ids(pairs: list[FramePair]) -> list[str]:
    return sorted({p.video_id for p in pairs})


def subsample_pairs(pairs: list[FramePair], stride: int) -> list[FramePair]:
    """Keep every `stride`-th frame per video (sorted by frame_id) to cut
    redundancy between near-duplicate consecutive video frames."""
    if stride <= 1:
        return pairs

    by_video: dict[str, list[FramePair]] = {}
    for p in pairs:
        by_video.setdefault(p.video_id, []).append(p)

    kept: list[FramePair] = []
    for video_pairs in by_video.values():
        video_pairs.sort(key=lambda p: p.frame_id)
        kept.extend(video_pairs[::stride])
    return kept
