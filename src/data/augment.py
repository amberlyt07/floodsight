"""Augmentation transform shared between the Phase 1 preview and Phase 2 training.

Augmentation is applied on-the-fly (not baked into stored files) — this module just
builds the transform from config so both places stay in sync.
"""
from __future__ import annotations

import albumentations as A


def build_augmentation(aug_cfg: dict) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=aug_cfg["horizontal_flip_prob"]),
            A.RandomBrightnessContrast(
                brightness_limit=aug_cfg["brightness_limit"],
                contrast_limit=aug_cfg["contrast_limit"],
                p=aug_cfg["brightness_contrast_prob"],
            ),
        ]
    )
