"""Frozen external water-segmentation benchmark on FloodSight's held-out clips.

This is a cross-architecture comparison, not a causal fine-tuning ablation.
No training or activation is performed. Optional dependencies are isolated
from the application environment; see docs/research-evidence.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.data.masks import load_binary_flood_mask
from src.segmentation.device import resolve_device
from src.segmentation.eval_utils import predicted_binary_mask
from src.segmentation.evaluate import get_test_pairs
from src.utils.config import load_config, resolve_path


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def largest_water_component(mask):
    """Author's largest-water-region rule, with empty predictions kept empty.

    Upstream's zero-component case selects background and returns all ones.
    This explicit empty guard prevents that evaluation artefact.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=np.uint8)
    selected = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == selected).astype(np.uint8)


class PublishedWaterBaseline:
    def __init__(self, weights):
        import segmentation_models_pytorch as smp
        if smp.__version__ != "0.2.1":
            raise ValueError("This archived checkpoint requires segmentation-models-pytorch==0.2.1")
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        if (payload.get("architecture"), payload.get("encoder_name"), payload.get("input_size"),
                payload.get("activation")) != ("Linknet", "efficientnet-b4", 416, "sigmoid"):
            raise ValueError("Weights do not match the frozen baseline architecture/preprocessing")
        self.model = smp.Linknet(encoder_name="efficientnet-b4", encoder_depth=5,
                                encoder_weights=None, in_channels=3, classes=1,
                                activation="sigmoid").eval()
        self.model.load_state_dict(payload["state_dict"], strict=True)
        self.preprocess = transforms.Compose([
            transforms.Resize((416, 416)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict(self, image_path, shape):
        with Image.open(image_path) as image:
            tensor = self.preprocess(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            probability = self.model(tensor)
            probability = transforms.Resize(list(shape))(probability)
        # Threshold and image sizing are set from the author's inference script,
        # never selected using FloodSight's held-out masks.
        binary = probability.squeeze().cpu().numpy().round().astype(np.uint8)
        return largest_water_component(binary)


def counts(prediction, target):
    prediction, target = prediction.astype(bool), target.astype(bool)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and annotation shapes differ")
    return {"tp": int(np.count_nonzero(prediction & target)),
            "fp": int(np.count_nonzero(prediction & ~target)),
            "fn": int(np.count_nonzero(~prediction & target)),
            "tn": int(np.count_nonzero(~prediction & ~target))}


def scores(c):
    tp, fp, fn = (c[k] for k in ("tp", "fp", "fn"))
    ratio = lambda a, b: a / b if b else 0.0
    return {**c, "iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(weights: Path, source_manifest: Path, output: Path):
    from ultralytics import YOLO
    cfg = load_config()
    source = json.loads(source_manifest.read_text())
    if source.get("checkpoint_sha256") != "ab073b386a30375e0947246dbfcbab5b23197056d8918841f6b7e2764add7440":
        raise ValueError("Unknown published baseline source")
    # The converted state-dict is derived without training. Its hash is recorded
    # by the conversion audit; require it before opening any test image.
    converted_hash = sha256(weights)
    if source.get("state_dict_sha256") != converted_hash:
        raise ValueError("Baseline state-dict checksum does not match its provenance manifest")
    fine_path = resolve_path(cfg["paths"]["models_dir"]) / cfg["segmentation"]["variants"]["pretrained"]["weights_name"]
    fine_hash = sha256(fine_path)
    pairs = get_test_pairs(cfg)
    if not pairs:
        raise ValueError("The held-out split is empty")
    output.mkdir(parents=True, exist_ok=False)
    manifest_rows = [{"video_id": p.video_id, "frame_id": p.frame_id,
                      "image": str(p.image_path), "annotation": str(p.mask_path),
                      "image_sha256": sha256(p.image_path), "annotation_sha256": sha256(p.mask_path)} for p in pairs]
    write_csv(output / "test_frames.csv", manifest_rows)
    protocol = {
        "status": "running", "created_at": datetime.now(timezone.utc).isoformat(),
        "experiment": "external_rgb_water_segmentation_benchmark",
        "scope": "Untouched V-FloodNet image model vs FloodSight YOLOv8n-seg, both on identical held-out frames",
        "is_same_architecture_finetuning_ablation": False,
        "training_performed": False, "n_frames": len(pairs),
        "test_videos": sorted({p.video_id for p in pairs}),
        "test_manifest_sha256": sha256(output / "test_frames.csv"),
        "baseline_source": source, "baseline_state_dict_sha256": converted_hash,
        "floodsight_weights_sha256": fine_hash,
        "baseline_preprocessing": "RGB, 416x416 bilinear PIL resize, ImageNet normalization; probability resized using torchvision Resize before round(0.5); largest water component",
        "baseline_postprocessing_correction": "Empty mask stays empty instead of upstream all-background-component bug returning all water",
        "floodsight_preprocessing": {"image_size": cfg["data"]["image_size"], "confidence": cfg["dashboard"]["conf"]},
        "ground_truth": {"flood_color_rgb": cfg["data"]["flood_color_rgb"], "tolerance": cfg["data"]["flood_color_tolerance"]},
        "limitations": [
            "Different architectures, pretraining data and input sizes; cannot attribute score differences solely to fine-tuning.",
            "Baseline predicts visible water, including permanent water; FloodSight annotations label floodwater.",
            "No item-level external training manifest was published; source-dataset independence is supported by papers, not proven for every image.",
            "Current split is by video; verified event identities remain unavailable, so event-independent generalisation is unproven.",
            "Not evidence of Malaysian deployment accuracy or future-flood forecasting performance."]}
    (output / "comparison.json").write_text(json.dumps(protocol, indent=2) + "\n")
    baseline = PublishedWaterBaseline(weights)
    fine_model = YOLO(str(fine_path))
    flood_ids = [int(k) for k, v in fine_model.names.items() if str(v).strip().lower() == "flood"]
    if not flood_ids:
        raise ValueError("Fine-tuned checkpoint has no flood class")
    totals = {name: dict.fromkeys(("tp", "fp", "fn", "tn"), 0) for name in ("published_water_baseline", "floodsight_finetuned")}
    per_frame, per_video = [], []
    chosen = {video: [p for p in pairs if p.video_id == video][len([p for p in pairs if p.video_id == video]) // 2].frame_id
              for video in sorted({p.video_id for p in pairs})}
    for i, pair in enumerate(pairs):
        target = load_binary_flood_mask(str(pair.mask_path), tuple(cfg["data"]["flood_color_rgb"]), cfg["data"]["flood_color_tolerance"])
        base_prediction = baseline.predict(pair.image_path, target.shape)
        result = fine_model.predict(str(pair.image_path), device=resolve_device(cfg["segmentation"]["device"]),
                                    conf=cfg["dashboard"]["conf"], imgsz=cfg["data"]["image_size"], verbose=False)[0]
        fine_prediction = predicted_binary_mask(result, target.shape, flood_ids)
        for name, prediction in (("published_water_baseline", base_prediction), ("floodsight_finetuned", fine_prediction)):
            c = counts(prediction, target)
            for key in c:
                totals[name][key] += c[key]
            per_frame.append({"model": name, "video_id": pair.video_id, "frame_id": pair.frame_id, **scores(c)})
        if pair.frame_id == chosen[pair.video_id]:
            with Image.open(pair.image_path) as image:
                rgb = np.array(image.convert("RGB").resize((384, 256)))
            tiles = [rgb]
            for mask in (target, base_prediction, fine_prediction):
                tiles.append(np.repeat(cv2.resize(mask.astype(np.uint8) * 255, (384, 256), interpolation=cv2.INTER_NEAREST)[..., None], 3, axis=2))
            Image.fromarray(np.concatenate(tiles, axis=1)).save(output / f"{pair.frame_id}_raw_gt_baseline_floodsight.png")
        if (i + 1) % 40 == 0:
            print(f"Evaluated {i + 1}/{len(pairs)} fixed test frames", flush=True)
    for name in totals:
        for video in sorted(chosen):
            rows = [r for r in per_frame if r["model"] == name and r["video_id"] == video]
            c = {key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn", "tn")}
            per_video.append({"model": name, "video_id": video, "n_images": len(rows), **scores(c)})
    write_csv(output / "per_frame.csv", per_frame)
    write_csv(output / "per_video.csv", per_video)
    if converted_hash != sha256(weights) or fine_hash != sha256(fine_path):
        raise RuntimeError("Checkpoint changed during evaluation")
    for pair, row in zip(pairs, manifest_rows):
        if sha256(pair.image_path) != row["image_sha256"] or sha256(pair.mask_path) != row["annotation_sha256"]:
            raise RuntimeError("Test data changed during evaluation")
    protocol.update(status="completed_external_benchmark", metrics={name: {"n_images": len(pairs), **scores(c)} for name, c in totals.items()},
                    checkpoint_and_test_hashes_unchanged=True,
                    example_selection="Middle indexed frame of each test video, fixed before inference; left to right: raw, ground truth, baseline, FloodSight")
    (output / "comparison.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(protocol["metrics"], indent=2), flush=True)
    return protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.weights, args.source_manifest, args.output)


if __name__ == "__main__":
    main()
