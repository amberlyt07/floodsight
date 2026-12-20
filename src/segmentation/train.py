"""Phase 2: fine-tune / train-from-scratch YOLOv8-seg on the flood dataset.

Usage:
    python -m src.segmentation.train                     # train both variants, full epochs
    python -m src.segmentation.train --epochs 3           # override epoch count (e.g. smoke test)
    python -m src.segmentation.train --variant pretrained # train only one variant
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ultralytics import YOLO

from src.segmentation.device import resolve_device
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

VARIANTS = ("scratch", "pretrained")


def train_variant(variant: str, epochs: int, cfg: dict) -> Path:
    seg_cfg = cfg["segmentation"]
    data_cfg = cfg["data"]
    aug_cfg = data_cfg["augmentation"]

    data_yaml = resolve_path(cfg["paths"]["processed_dir"]) / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} not found — run `python -m src.data.prepare` first.")

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = models_dir / "runs"

    device = resolve_device(seg_cfg["device"])
    model_size = seg_cfg["model_size"]

    if variant == "scratch":
        model = YOLO(f"{model_size}.yaml")
    elif variant == "pretrained":
        model = YOLO(seg_cfg["pretrained_weights"])
    else:
        raise ValueError(f"Unknown variant: {variant}")

    run_name = f"{variant}_e{epochs}"
    logger.info("Training variant=%s epochs=%d device=%s ...", variant, epochs, device)

    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=data_cfg["image_size"],
        batch=seg_cfg["batch_size"],
        device=device,
        seed=cfg["seed"],
        patience=seg_cfg["patience"],
        project=str(runs_dir),
        name=run_name,
        exist_ok=True,
        # Match the configured augmentation policy (flip + brightness/contrast)
        # and disable Ultralytics' other default augmentations (mosaic, mixup,
        # geometric transforms) so results stay explainable against config.yaml.
        # Ultralytics has no separate "contrast" knob, so brightness_contrast
        # maps to hsv_v (value-channel jitter) — the closest equivalent.
        fliplr=aug_cfg["horizontal_flip_prob"],
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=aug_cfg["brightness_limit"] if aug_cfg["brightness_contrast_prob"] > 0 else 0.0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        verbose=True,
    )

    best_weights = runs_dir / run_name / "weights" / "best.pt"
    dest_name = seg_cfg["variants"][variant]["weights_name"]
    dest_path = models_dir / dest_name
    dest_path.write_bytes(best_weights.read_bytes())
    logger.info("Saved %s weights to %s", variant, dest_path)
    return dest_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None, help="Override configured epoch count")
    parser.add_argument("--variant", choices=VARIANTS, default=None, help="Train only this variant")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    epochs = args.epochs if args.epochs is not None else cfg["segmentation"]["epochs"]
    variants = [args.variant] if args.variant else list(VARIANTS)

    for variant in variants:
        train_variant(variant, epochs, cfg)


if __name__ == "__main__":
    main()
