"""Compare an untouched checkpoint and a fine-tuned checkpoint on identical frames."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from src.classifier.experiment import sha256
from src.segmentation.device import resolve_device
from src.segmentation.evaluate import get_test_pairs
from src.segmentation.eval_utils import evaluate_model
from src.utils.config import load_config, resolve_path


def flood_classes(names, explicit=None):
    names = names if isinstance(names, dict) else dict(enumerate(names))
    wanted = {explicit.strip().lower()} if explicit else {"flood", "floodwater", "flood water"}
    return [int(key) for key, name in names.items() if str(name).strip().lower() in wanted]


def compare_checkpoints(cfg, baseline_weights, output_dir, baseline_class=None, allow_unsupported=False):
    baseline = resolve_path(baseline_weights)
    fine = resolve_path(cfg["paths"]["models_dir"]) / cfg["segmentation"]["variants"]["pretrained"]["weights_name"]
    if not baseline.is_file() or not fine.is_file():
        raise ValueError("Both segmentation checkpoints must exist locally; evaluation does not download or train weights.")
    base_model, fine_model = YOLO(str(baseline)), YOLO(str(fine))
    base_classes = flood_classes(base_model.names, baseline_class)
    fine_classes = flood_classes(fine_model.names)
    if not fine_classes:
        raise ValueError("The fine-tuned model has no flood class.")
    if not base_classes and not allow_unsupported:
        raise ValueError("Untouched checkpoint has no flood class. Supply a flood-capable baseline with --baseline-class, or explicitly request the unsupported-label diagnostic.")
    pairs = get_test_pairs(cfg)
    if not pairs:
        raise ValueError("No held-out segmentation frames were found.")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    artifacts = {"untouched_pretrained": {"path": str(baseline), "sha256": sha256(baseline), "class_ids": base_classes},
                 "fine_tuned": {"path": str(fine), "sha256": sha256(fine), "class_ids": fine_classes}}
    device = resolve_device(cfg["segmentation"]["device"])
    metrics = {}
    for name, artifact in artifacts.items():
        metrics[name] = evaluate_model(artifact["path"], pairs, cfg["data"], device,
            cfg["dashboard"]["conf"], class_ids=artifact["class_ids"])
        if sha256(artifact["path"]) != artifact["sha256"]:
            raise ValueError("A checkpoint changed during evaluation.")
    pd.DataFrame([{"video_id": pair.video_id, "frame_id": pair.frame_id,
        "image": str(pair.image_path), "annotation": str(pair.mask_path)} for pair in pairs]).to_csv(directory / "test_frames.csv", index=False)
    conclusion = ("Checkpoint comparison completed on identical held-out frames. Verify that both checkpoints' training histories exclude these events."
                  if base_classes else "The untouched checkpoint has no flood class, so its flood mask is empty. Zero overlap is a label-space diagnostic, not evidence of the benefit of domain adaptation. A flood-capable untouched baseline is still required for a meaningful research comparison.")
    report = {"status": "completed" if base_classes else "unsupported_baseline_diagnostic", "metrics": metrics,
        "artifacts": artifacts, "baseline_labels": base_model.names, "n_frames": len(pairs),
        "image_size": cfg["data"]["image_size"], "confidence": cfg["dashboard"]["conf"],
        "split": "Existing seeded video-level segmentation test partition; event identities are unverified until metadata is supplied.",
        "conclusion": conclusion}
    (directory / "comparison.json").write_text(json.dumps(report, indent=2))
    lines = ["# Untouched pretrained versus fine-tuned segmentation", "", conclusion, "",
        "| Model | IoU | F1 | Precision | Recall | Frames |", "|---|---:|---:|---:|---:|---:|"]
    for name, result in metrics.items():
        lines.append(f"| {name} | {result['iou']:.4f} | {result['f1']:.4f} | {result['precision']:.4f} | {result['recall']:.4f} | {result['n_images']} |")
    (directory / "comparison.md").write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-weights", required=True)
    parser.add_argument("--baseline-class")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-unsupported-baseline", action="store_true")
    args = parser.parse_args()
    report = compare_checkpoints(load_config(), args.baseline_weights, resolve_path(args.output_dir),
                                 args.baseline_class, args.allow_unsupported_baseline)
    print(report["conclusion"])


if __name__ == "__main__":
    main()
