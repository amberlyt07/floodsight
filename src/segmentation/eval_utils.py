"""Pixel-level IoU / F1 / precision / recall for a YOLOv8-seg flood model."""
from __future__ import annotations

import logging

import cv2
import numpy as np
from ultralytics import YOLO

from src.data.discover import FramePair
from src.data.masks import load_binary_flood_mask

logger = logging.getLogger(__name__)


def predicted_binary_mask(result, shape: tuple[int, int], class_ids=None) -> np.ndarray:
    """Union of all predicted flood-instance polygons, rasterised at `shape` (h, w)."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if result.masks is None:
        return mask
    for index, poly in enumerate(result.masks.xyn):
        if class_ids is not None and int(result.boxes.cls[index]) not in class_ids:
            continue
        pts = poly.copy()
        pts[:, 0] *= w
        pts[:, 1] *= h
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask


def evaluate_model(
    weights_path: str,
    pairs: list[FramePair],
    data_cfg: dict,
    device: str,
    conf: float = 0.25,
    class_ids=None,
) -> dict:
    """Aggregate pixel-level confusion counts over `pairs` and return IoU/F1/P/R."""
    model = YOLO(weights_path)
    flood_color_rgb = tuple(data_cfg["flood_color_rgb"])
    tolerance = data_cfg["flood_color_tolerance"]

    tp = fp = fn = tn = 0

    for pair in pairs:
        gt = load_binary_flood_mask(str(pair.mask_path), flood_color_rgb, tolerance)
        if class_ids == []:
            # No flood output exists in this model's label space. Its binary
            # flood prediction is empty; unrelated object masks are not water.
            pred = np.zeros(gt.shape, dtype=np.uint8)
        else:
            result = model.predict(str(pair.image_path), device=device, conf=conf,
                                   imgsz=data_cfg["image_size"], verbose=False)[0]
            pred = predicted_binary_mask(result, gt.shape, class_ids)

        tp += int(np.sum((pred == 1) & (gt == 1)))
        fp += int(np.sum((pred == 1) & (gt == 0)))
        fn += int(np.sum((pred == 0) & (gt == 1)))
        tn += int(np.sum((pred == 0) & (gt == 0)))

    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "n_images": len(pairs),
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
