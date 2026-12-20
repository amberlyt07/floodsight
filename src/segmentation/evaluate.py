"""Phase 2: evaluate trained segmentation variant(s) on the held-out test split.

Usage:
    python -m src.segmentation.evaluate                    # evaluate every variant with saved weights
    python -m src.segmentation.evaluate --variant scratch   # evaluate just one
"""
from __future__ import annotations

import argparse
import json
import logging

import matplotlib.pyplot as plt

from src.data.discover import discover_pairs, video_ids
from src.data.split import split_videos
from src.segmentation.device import resolve_device
from src.segmentation.eval_utils import evaluate_model
from src.utils.config import load_config, resolve_path
from src.utils.viz import save_fig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def get_test_pairs(cfg: dict) -> list:
    raw_dir = resolve_path(cfg["paths"]["raw_dataset_dir"])
    pairs = discover_pairs(raw_dir)
    split_cfg = cfg["data"]["split"]
    splits = split_videos(
        video_ids(pairs),
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=cfg["seed"],
    )
    test_video_ids = set(splits["test"])
    return [p for p in pairs if p.video_id in test_video_ids]


def plot_comparison(results: dict[str, dict], reports_dir) -> None:
    metrics = ["iou", "f1", "precision", "recall"]
    variants = list(results.keys())

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(metrics))
    width = 0.8 / len(variants)
    for i, variant in enumerate(variants):
        values = [results[variant][m] for m in metrics]
        offsets = [xi + i * width for xi in x]
        ax.bar(offsets, values, width=width, label=variant)

    ax.set_xticks([xi + width * (len(variants) - 1) / 2 for xi in x])
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Segmentation: scratch vs pretrained-fine-tuned (test set)")
    ax.legend()
    save_fig(fig, reports_dir, "phase2_segmentation_comparison.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("scratch", "pretrained"), default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    cfg = load_config()
    seg_cfg = cfg["segmentation"]
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"]) / "phase2_segmentation"
    device = resolve_device(seg_cfg["device"])

    logger.info("Rebuilding test split ...")
    test_pairs = get_test_pairs(cfg)
    logger.info("Test set: %d frames", len(test_pairs))

    variants = [args.variant] if args.variant else list(seg_cfg["variants"].keys())
    results = {}
    for variant in variants:
        weights_path = models_dir / seg_cfg["variants"][variant]["weights_name"]
        if not weights_path.exists():
            logger.warning("Skipping %s — weights not found at %s", variant, weights_path)
            continue
        logger.info("Evaluating variant=%s weights=%s ...", variant, weights_path)
        results[variant] = evaluate_model(
            str(weights_path), test_pairs, cfg["data"], device, conf=args.conf
        )
        logger.info("%s: %s", variant, {k: v for k, v in results[variant].items() if k != "n_images"})

    if not results:
        raise RuntimeError("No trained weights found to evaluate — run src.segmentation.train first.")

    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = ["| Variant | IoU | F1 | Precision | Recall | N images |", "|---|---|---|---|---|---|"]
    for variant, m in results.items():
        lines.append(
            f"| {variant} | {m['iou']:.4f} | {m['f1']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['n_images']} |"
        )
    (reports_dir / "metrics.md").write_text("\n".join(lines))

    if len(results) > 1:
        plot_comparison(results, reports_dir)

    logger.info("Wrote metrics to %s", reports_dir)


if __name__ == "__main__":
    main()
