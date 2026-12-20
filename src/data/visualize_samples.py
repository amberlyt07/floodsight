"""Save before/after sample visuals so conversion correctness can be eyeballed."""
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

from src.data.augment import build_augmentation
from src.data.discover import FramePair
from src.data.masks import binary_mask_to_yolo_polygons, load_binary_flood_mask


def _draw_polygons(image: np.ndarray, polygons: list[list[float]]) -> np.ndarray:
    h, w = image.shape[:2]
    out = image.copy()
    for poly in polygons:
        pts = np.array(poly, dtype=np.float64).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts = pts.astype(np.int32)
        cv2.polylines(out, [pts], isClosed=True, color=(0, 0, 255), thickness=3)
    return out


def save_conversion_samples(
    pairs: list[FramePair],
    data_cfg: dict,
    out_dir: str | Path,
    n_samples: int = 6,
    seed: int = 42,
) -> list[Path]:
    """Save side-by-side [original | binary mask overlay | polygon overlay] images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    sample = rng.sample(pairs, min(n_samples, len(pairs)))

    flood_color_rgb = tuple(data_cfg["flood_color_rgb"])
    tolerance = data_cfg["flood_color_tolerance"]
    min_area = data_cfg["min_contour_area_px"]

    saved_paths = []
    for pair in sample:
        image = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
        binary = load_binary_flood_mask(str(pair.mask_path), flood_color_rgb, tolerance)
        # Mask and image resolutions occasionally differ for the same frame (a
        # dataset quirk) — polygons are normalised so training is unaffected,
        # but the overlay needs the mask resampled to the image's own size.
        if binary.shape[:2] != image.shape[:2]:
            binary = cv2.resize(
                binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
            )
        polygons = binary_mask_to_yolo_polygons(binary, min_area)

        overlay = image.copy()
        overlay[binary == 1] = (0.5 * overlay[binary == 1] + 0.5 * np.array([255, 0, 0])).astype(
            np.uint8
        )
        poly_drawn = _draw_polygons(image, polygons)

        h = image.shape[0]
        target_h = 480
        scale = target_h / h
        resize = lambda im: cv2.resize(im, (int(im.shape[1] * scale), target_h))

        montage = np.hstack([resize(image), resize(overlay), resize(poly_drawn)])
        out_path = out_dir / f"{pair.frame_id}_convert_check.jpg"
        cv2.imwrite(str(out_path), montage)
        saved_paths.append(out_path)

    return saved_paths


def save_augmentation_preview(
    pairs: list[FramePair],
    aug_cfg: dict,
    out_dir: str | Path,
    n_samples: int = 4,
    seed: int = 42,
) -> list[Path]:
    """Save [original | augmented] pairs so the augmentation config can be sanity-checked."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    sample = rng.sample(pairs, min(n_samples, len(pairs)))
    transform = build_augmentation(aug_cfg)

    saved_paths = []
    for pair in sample:
        image = cv2.cvtColor(cv2.imread(str(pair.image_path)), cv2.COLOR_BGR2RGB)
        augmented = transform(image=image)["image"]

        h = image.shape[0]
        target_h = 480
        scale = target_h / h
        resize = lambda im: cv2.resize(im, (int(im.shape[1] * scale), target_h))

        montage = np.hstack([resize(image), resize(augmented)])
        montage_bgr = cv2.cvtColor(montage, cv2.COLOR_RGB2BGR)
        out_path = out_dir / f"{pair.frame_id}_augment_preview.jpg"
        cv2.imwrite(str(out_path), montage_bgr)
        saved_paths.append(out_path)

    return saved_paths
