"""Colour mask -> binary flood mask -> YOLO-seg normalised polygons."""
from __future__ import annotations

import cv2
import numpy as np


def load_binary_flood_mask(
    mask_path: str,
    flood_color_rgb: tuple[int, int, int],
    tolerance: int = 0,
) -> np.ndarray:
    """Read a colour annotation mask and collapse it to a binary flood mask.

    Any pixel matching flood_color_rgb (within `tolerance` per channel) becomes 1,
    everything else (buildings/sky/plants/people/vehicles and their inconsistent
    per-video colour variants) becomes 0.
    """
    bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    target = np.array(flood_color_rgb, dtype=np.int16)
    diff = np.abs(rgb.astype(np.int16) - target)
    binary = np.all(diff <= tolerance, axis=-1).astype(np.uint8)
    return binary


def binary_mask_to_yolo_polygons(
    binary_mask: np.ndarray,
    min_area_px: int = 20,
) -> list[list[float]]:
    """Convert a binary mask into normalised YOLO-seg polygons.

    Returns a list of polygons; each polygon is a flat [x1, y1, x2, y2, ...] list
    of normalised (0-1) coordinates. Contours with area below min_area_px are
    dropped as annotation noise.
    """
    h, w = binary_mask.shape
    contours, _ = cv2.findContours(
        binary_mask * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    polygons: list[list[float]] = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area_px:
            continue
        if len(contour) < 3:
            continue
        points = contour.reshape(-1, 2).astype(np.float64)
        points[:, 0] /= w
        points[:, 1] /= h
        polygons.append(points.flatten().tolist())

    return polygons


def polygons_to_yolo_lines(polygons: list[list[float]], class_id: int = 0) -> list[str]:
    lines = []
    for poly in polygons:
        coords = " ".join(f"{c:.6f}" for c in poly)
        lines.append(f"{class_id} {coords}")
    return lines
