"""Prepare and run a source-trained YOLO -> target fine-tuning comparison.

No training occurs in `prepare`. Real runs require reviewed independent source
data and verified target event groups. Outputs never replace deployed weights.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from src.data.masks import binary_mask_to_yolo_polygons, load_binary_flood_mask, polygons_to_yolo_lines
from src.research.controlled_data import (
    assert_no_duplicates, assert_split_independence, digest, event_review, json_digest,
    save_json, source_inventory, source_review, split_events, target_inventory, verify_files,
)
from src.segmentation.eval_utils import predicted_binary_mask
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed


def now():
    return datetime.now(timezone.utc).isoformat()


def read_protocol(path):
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("architecture") != "yolov8n-seg" or cfg.get("purpose") not in {"research", "software_test"}:
        raise ValueError("Specify yolov8n-seg and an explicit research/software_test purpose")
    if not cfg.get("target_seeds") or len(set(cfg["target_seeds"])) != len(cfg["target_seeds"]):
        raise ValueError("Specify unique target fine-tuning seeds")
    if any(not isinstance(seed, int) for seed in cfg["target_seeds"]):
        raise ValueError("Seeds must be integers")
    training = cfg["training"]
    if training["epochs"] < 1 or training["batch"] < 1 or training["imgsz"] < 64 or training["imgsz"] % 32:
        raise ValueError("Positive training budget and image size >=64 divisible by 32 are required")
    if training["optimizer"] == "auto" or training["device"] != "cpu" or training["amp"] is not False:
        raise ValueError("This first controlled protocol uses an explicit optimizer, CPU and AMP disabled")
    if cfg["train_stride"] < 1 or not 0 < cfg["evaluation"]["conf"] < 1:
        raise ValueError("Invalid sampling stride or fixed confidence threshold")
    if set(cfg["augmentation"]) - {"fliplr", "flipud", "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "mosaic", "mixup", "copy_paste", "close_mosaic"}:
        raise ValueError("Only augmentation settings may appear in augmentation")
    if set(cfg["evaluation"]) != {"conf", "iou", "max_det", "augment", "rect", "retina_masks"}:
        raise ValueError("Freeze all prediction settings explicitly in evaluation")
    return cfg


def inspect_model(model, flood=True):
    """Verify the actual graph/scale, not a claimed architecture filename."""
    expected = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/models/v8/yolov8-seg.yaml").read_text())
    graph = model.model.yaml
    nano = graph.get("scale") == "n" or (graph.get("scale") is None and
            graph.get("depth_multiple") == 0.33 and graph.get("width_multiple") == 0.25)
    if model.task != "segment" or not nano or any(graph.get(k) != expected[k] for k in ("backbone", "head")):
        raise ValueError("Checkpoint must use the unmodified YOLOv8n segmentation graph")
    names = dict(model.names)
    if flood and names != {0: "flood"}:
        raise ValueError("Baseline must have a trained single flood class; generic COCO and other-class heads are refused")
    shapes = [(name, list(value.shape)) for name, value in model.model.named_parameters()]
    return {"architecture": "yolov8n-seg", "classes": list(names.values()), "parameter_shapes_sha256": json_digest(shapes)}


def parameter_digest(module):
    output = hashlib.sha256()
    for name, parameter in module.named_parameters():
        value = parameter.detach().cpu().float().contiguous()
        output.update(name.encode())
        output.update(str(list(value.shape)).encode())
        output.update(value.numpy().tobytes())
    return output.hexdigest()


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "numpy": np.__version__, "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("Pillow", "opencv-python", "torchvision", "PyYAML", "albumentations")}}


def implementation():
    from src.research import controlled_data
    from src.data import masks
    from src.segmentation import eval_utils
    return {str(path): digest(path) for path in
            (Path(__file__), Path(controlled_data.__file__), Path(masks.__file__), Path(eval_utils.__file__))}


def training_args(protocol, data_yaml, project, name, seed):
    return {**protocol["training"], **protocol["augmentation"], "data": str(data_yaml),
            "project": str(project), "name": name, "seed": seed, "resume": False,
            "pretrained": True, "freeze": 0, "exist_ok": False, "val": True,
            "save": True, "save_period": -1, "plots": False, "cache": False,
            "workers": 0, "deterministic": True, "compile": False, "verbose": False,
            "augmentations": []}  # Disable implicit Albumentations blur/CLAHE defaults.


def write_dataset(records, output, data_cfg, target=False):
    """Only train/val are materialized; no test reference enters trainer YAML."""
    exported = []
    for number, row in enumerate(records):
        if row["split"] not in {"train", "val"} or (target and not row["used_for_training_or_selection"]):
            continue
        role = row["split"]
        name = f"{number:06d}_{Path(row['image']).stem}"
        image = output / "images" / role / (name + Path(row["image"]).suffix)
        label = output / "labels" / role / (name + ".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(row["image"], image)
        if target:
            mask = load_binary_flood_mask(row["annotation"], tuple(data_cfg["flood_color_rgb"]), data_cfg["flood_color_tolerance"])
            label.write_text("\n".join(polygons_to_yolo_lines(binary_mask_to_yolo_polygons(mask, data_cfg["min_contour_area_px"]))))
        else:
            shutil.copyfile(row["label"], label)
        if digest(image) != row["image_sha256"] or (not target and digest(label) != row["label_sha256"]):
            raise ValueError("Source files changed while the training dataset was copied")
        exported.append({"image": str(image), "label": str(label), "image_sha256": digest(image), "label_sha256": digest(label)})
    output.mkdir(parents=True, exist_ok=True)
    path = output / "data.yaml"
    path.write_text(yaml.safe_dump({"path": str(output.resolve()), "train": "images/train", "val": "images/val", "nc": 1, "names": ["flood"]}, sort_keys=False))
    return path, exported


def save_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_source(protocol_path, data_yaml, provenance_path, init_weights, output, app_cfg=None):
    """Train an independent source-only binary head, then freeze its best weights."""
    protocol = read_protocol(protocol_path)
    app_cfg = app_cfg or load_config()
    init_weights, output = Path(init_weights).resolve(), Path(output).resolve()
    if not init_weights.is_file():
        raise ValueError("A local initialization checkpoint is required; no auto-downloads")
    review = source_review(provenance_path)
    source = source_inventory(data_yaml)
    target, _ = target_inventory(resolve_path(app_cfg["paths"]["raw_dataset_dir"]))
    assert_no_duplicates(source, target, "Source data overlaps the target dataset")
    initial = YOLO(str(init_weights))
    inspect_model(initial, flood=False)
    # Only a reviewed generic COCO starting point may initialize this stage.
    coco = yaml.safe_load((Path(ultralytics.__file__).parent / "cfg/datasets/coco.yaml").read_text())["names"]
    if initial.names != coco:
        raise ValueError("Source pretraining must start from the reviewed local COCO initialization, not target-trained flood weights")
    initial_hash = digest(init_weights)
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "training_source", "purpose": protocol["purpose"], "created_at": now()}
    save_json(output / "state.json", state)
    try:
        copied_yaml, exported = write_dataset(source, output / "data", app_cfg["data"])
        args = training_args(protocol, copied_yaml, output / "training", "source", protocol["source_seed"])
        set_seed(protocol["source_seed"])
        initial.train(**args)
        best = Path(initial.trainer.best)
        if not best.is_file():
            raise ValueError("Source training did not save a best validation checkpoint")
        baseline = output / "baseline.pt"
        shutil.copyfile(best, baseline)
        checked = YOLO(str(baseline))
        profile = inspect_model(checked)
        verify_files(source)
        verify_files(exported)
        verify_files(target)
        if digest(init_weights) != initial_hash:
            raise ValueError("Initialization weights changed during source training")
        manifest = {"kind": "controlled_yolo_source_baseline", "status": "completed", "purpose": protocol["purpose"],
                    "created_at": now(), "baseline_path": str(baseline), "baseline_sha256": digest(baseline),
                    "parameter_sha256": parameter_digest(checked.model), "profile": profile,
                    "initial_weights_sha256": initial_hash, "source_review": review, "source_records": source,
                    "excluded_target_manifest_sha256": json_digest(target), "protocol": protocol,
                    "training_arguments": args, "validation_metrics": {k: float(v) for k, v in initial.trainer.metrics.items()},
                    "training_effective_arguments": vars(initial.trainer.args),
                    "selection": "best.pt selected only using Ultralytics validation fitness", "environment": environment()}
        manifest["implementation_sha256"] = implementation()
        save_json(output / "source_manifest.json", manifest)
        state["status"] = "completed_source_training"
        return manifest
    except Exception as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        save_json(output / "state.json", state)


def prepare(protocol_path, events_path, source_manifest_path, output, app_cfg=None):
    app_cfg = app_cfg or load_config()
    protocol = read_protocol(protocol_path)
    output = Path(output).resolve()
    records, excluded = target_inventory(resolve_path(app_cfg["paths"]["raw_dataset_dir"]))
    groups, blockers = event_review(events_path, {r["video_id"] for r in records})
    source = None
    if source_manifest_path is None or not Path(source_manifest_path).is_file():
        blockers.append("An independent flood-capable YOLOv8n-seg source baseline and its source_manifest.json are required.")
    else:
        source = json.loads(Path(source_manifest_path).read_text())
        if source.get("kind") != "controlled_yolo_source_baseline" or source.get("status") != "completed" or source.get("purpose") != protocol["purpose"]:
            raise ValueError("Use a completed source-only YOLO baseline with matching research/software_test purpose")
        if digest(source["baseline_path"]) != source["baseline_sha256"]:
            raise ValueError("Source baseline changed")
        model = YOLO(source["baseline_path"])
        if inspect_model(model) != source["profile"] or parameter_digest(model.model) != source["parameter_sha256"]:
            raise ValueError("Source model architecture/parameters differ from its training manifest")
        verify_files(source["source_records"])
        assert_no_duplicates(source["source_records"], records, "Source-trained baseline data overlaps target data")
    if not blockers:
        roles = split_events(groups, {k: app_cfg["data"]["split"][k] for k in ("train", "val", "test")}, protocol["split_seed"])
        for row in records:
            row.update(event_id=groups[row["video_id"]], split=roles[row["video_id"]], used_for_training_or_selection=True)
        # Keep all validation/test frames; sample training frames by video order.
        for video in sorted(groups):
            training = [r for r in records if r["video_id"] == video and r["split"] == "train"]
            for index, row in enumerate(training):
                row["used_for_training_or_selection"] = index % protocol["train_stride"] == 0
        for row in records:
            if row["split"] == "test":
                row["used_for_training_or_selection"] = False
        assert_split_independence(records)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "target_manifest.json", records)
    save_json(output / "excluded_frames.json", excluded)
    save_json(output / "protocol.json", protocol)
    manifest = {"kind": "controlled_yolo_target_plan", "created_at": now(), "purpose": protocol["purpose"],
                "status": "prepared_ready" if not blockers else "prepared_waiting_for_evidence", "blockers": blockers,
                "n_readable_frames": len(records), "n_excluded": len(excluded), "environment": environment(),
                "implementation_sha256": implementation(),
                "target_manifest_sha256": digest(output / "target_manifest.json"),
                "protocol_sha256": digest(output / "protocol.json"), "data_config": app_cfg["data"],
                "prior_test_exposure": "Historical video-level results have already been inspected; this protocol creates a new event-disjoint split and does not establish a pristine prospective holdout."}
    if not blockers:
        shutil.copyfile(events_path, output / "events.csv")
        baseline = output / "baseline.pt"
        shutil.copyfile(source["baseline_path"], baseline)
        save_json(output / "source_manifest.json", source)
        data_yaml, exported = write_dataset(records, output / "data", app_cfg["data"], target=True)
        save_json(output / "exported_manifest.json", exported)
        manifest.update(baseline_sha256=digest(baseline), source_manifest_sha256=digest(output / "source_manifest.json"),
                        events_sha256=digest(output / "events.csv"), exported_manifest_sha256=digest(output / "exported_manifest.json"),
                        data_yaml_sha256=digest(data_yaml), profile=source["profile"], parameter_sha256=source["parameter_sha256"],
                        counts={role: sum(r["split"] == role for r in records) for role in ("train", "val", "test")},
                        event_counts={role: len({r["event_id"] for r in records if r["split"] == role}) for role in ("train", "val", "test")})
    save_json(output / "plan.json", manifest)
    save_csv(output / "target_frames.csv", records)
    notes = ["# Controlled YOLO experiment preparation", "", f"Status: {manifest['status']}",
             f"Readable frames: {len(records)}; excluded unreadable pairs: {len(excluded)}.",
             "", "Preparation performs no model training or evaluation.", ""]
    if blockers:
        notes += ["## Evidence required", "", *[f"- {item}" for item in blockers], "",
                  "Complete the event/source reviews, then prepare a NEW directory. This waiting plan is preserved."]
    else:
        notes += ["Train/validation/test events are separate. Test images are absent from the trainer YAML.",
                  "Each target seed starts from the same frozen source checkpoint. Validation selects checkpoints.",
                  "", "Run with: python -m src.research.controlled_yolo run --plan <this directory>"]
    (output / "README.md").write_text("\n".join(notes) + "\n")
    return manifest


def verify_plan(root):
    root = Path(root).resolve()
    plan = json.loads((root / "plan.json").read_text())
    if plan.get("status") != "prepared_ready":
        raise ValueError("Experiment is waiting for verified event groups and an independent source baseline; training was not started")
    for name, field in (("protocol.json", "protocol_sha256"), ("target_manifest.json", "target_manifest_sha256"),
                        ("baseline.pt", "baseline_sha256"), ("source_manifest.json", "source_manifest_sha256"),
                        ("events.csv", "events_sha256"), ("exported_manifest.json", "exported_manifest_sha256"),
                        ("data/data.yaml", "data_yaml_sha256")):
        if digest(root / name) != plan[field]:
            raise ValueError(f"Frozen experiment input changed: {name}; prepare a new plan")
    records = json.loads((root / "target_manifest.json").read_text())
    verify_files(records)
    verify_files(json.loads((root / "exported_manifest.json").read_text()))
    protocol = json.loads((root / "protocol.json").read_text())
    if environment() != plan["environment"]:
        raise ValueError("Software/platform environment differs from the prepared plan")
    if implementation() != plan["implementation_sha256"]:
        raise ValueError("Experiment implementation changed; prepare a new plan")
    return plan, records, protocol


def scores(c):
    tp, fp, fn = (c[key] for key in ("tp", "fp", "fn"))
    ratio = lambda a, b: a / b if b else 0.0
    return {**c, "iou": ratio(tp, tp + fp + fn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}


def evaluate(weights, records, protocol, data_cfg, expected_profile):
    model = YOLO(str(weights))
    if inspect_model(model) != expected_profile:
        raise ValueError("Before/after model architectures or flood label spaces differ")
    rows = []
    for row in records:
        gt = load_binary_flood_mask(row["annotation"], tuple(data_cfg["flood_color_rgb"]), data_cfg["flood_color_tolerance"])
        result = model.predict(row["image"], device="cpu", imgsz=protocol["training"]["imgsz"],
                               **protocol["evaluation"], verbose=False, save=False)[0]
        pred = predicted_binary_mask(result, gt.shape, [0]).astype(bool)
        gt = gt.astype(bool)
        c = {"tp": int(np.count_nonzero(pred & gt)), "fp": int(np.count_nonzero(pred & ~gt)),
             "fn": int(np.count_nonzero(~pred & gt)), "tn": int(np.count_nonzero(~pred & ~gt))}
        rows.append({"video_id": row["video_id"], "frame_id": row["frame_id"], "event_id": row["event_id"], **scores(c)})
    return rows


def run(root):
    root = Path(root).resolve()
    plan, records, protocol = verify_plan(root)
    # Exclusive lock also prevents accidental reruns after failure/completion.
    with (root / "run.lock").open("x") as stream:
        stream.write(now())
    state = {"status": "fine_tuning", "created_at": now(), "purpose": protocol["purpose"]}
    save_json(root / "state.json", state)
    trained = []
    try:
        torch.set_num_threads(2)
        for seed in protocol["target_seeds"]:
            verify_plan(root)
            set_seed(seed)
            model = YOLO(str(root / "baseline.pt"))
            if inspect_model(model) != plan["profile"] or parameter_digest(model.model) != plan["parameter_sha256"]:
                raise ValueError("Fine-tuning initialization is not the frozen source baseline")
            trace_path = root / f"initialization_seed_{seed}.json"
            def check_start(trainer, trace_path=trace_path):
                actual = parameter_digest(trainer.model)
                if actual != plan["parameter_sha256"]:
                    raise ValueError("Trainer reset or changed baseline parameters before the first training step")
                save_json(trace_path, {"starting_checkpoint_sha256": plan["baseline_sha256"],
                                       "parameter_sha256": actual, "matches_frozen_baseline": True})
            model.add_callback("on_train_start", check_start)
            args = training_args(protocol, root / "data/data.yaml", root / "training", f"seed_{seed}", seed)
            model.train(**args)
            best = Path(model.trainer.best)
            if not trace_path.exists() or not best.is_file():
                raise ValueError("Training lineage proof or validation-selected checkpoint is missing")
            best_model = YOLO(str(best))
            if inspect_model(best_model) != plan["profile"]:
                raise ValueError("Training changed the model architecture")
            trained.append({"seed": seed, "path": str(best), "sha256": digest(best), "training_arguments": args,
                            "training_effective_arguments": vars(model.trainer.args),
                            "initialization_trace_sha256": digest(trace_path)})
        # Test results are computed only after every target seed has finished.
        state["status"] = "evaluating_fixed_test_set"
        save_json(root / "state.json", state)
        test = [r for r in records if r["split"] == "test"]
        all_rows, summaries, grouped = [], {}, []
        models = [("untouched_source_baseline", root / "baseline.pt")]
        models += [(f"fine_tuned_seed_{item['seed']}", Path(item["path"])) for item in trained]
        for name, weights in models:
            before = digest(weights)
            rows = evaluate(weights, test, protocol, plan["data_config"], plan["profile"])
            if before != digest(weights):
                raise ValueError("Checkpoint changed during evaluation")
            counts = {key: sum(r[key] for r in rows) for key in ("tp", "fp", "fn", "tn")}
            summaries[name] = {"n_images": len(rows), **scores(counts)}
            all_rows.extend({"model": name, **row} for row in rows)
            for unit in ("video_id", "event_id"):
                for identifier in sorted({r[unit] for r in rows}):
                    subset = [r for r in rows if r[unit] == identifier]
                    c = {key: sum(r[key] for r in subset) for key in ("tp", "fp", "fn", "tn")}
                    grouped.append({"model": name, "unit": unit, "id": identifier, "n_images": len(subset), **scores(c)})
        verify_plan(root)
        for item in trained:
            if digest(item["path"]) != item["sha256"]:
                raise ValueError("Fine-tuned checkpoint changed")
        seed_metrics = [summaries[f"fine_tuned_seed_{item['seed']}"] for item in trained]
        aggregate = {metric: {"mean": statistics.mean(m[metric] for m in seed_metrics),
                               "sample_std": statistics.stdev(m[metric] for m in seed_metrics) if len(seed_metrics) > 1 else None,
                               "mean_delta_from_baseline": statistics.mean(m[metric] for m in seed_metrics) - summaries["untouched_source_baseline"][metric]}
                     for metric in ("iou", "f1", "precision", "recall")}
        save_csv(root / "per_frame.csv", all_rows)
        save_csv(root / "per_video_and_event.csv", grouped)
        result = {"status": "completed_controlled_benchmark" if protocol["purpose"] == "research" else "software_verification_only",
                  "created_at": now(), "purpose": protocol["purpose"], "metrics": summaries,
                  "fine_tuning_across_seeds": aggregate, "trained": trained, "plan_sha256": digest(root / "plan.json"),
                  "baseline_sha256": plan["baseline_sha256"], "event_counts": plan["event_counts"],
                  "conclusion": "Paired before/after YOLO scores on identical fixed event-disjoint test frames. Gains, ties and losses are all retained.",
                  "limitations": [plan["prior_test_exposure"], "Human source/event evidence is recorded, not independently authenticated by this software.",
                                  "Exact duplicate checks do not detect all edited or near-duplicate images.",
                                  "Seed spread describes training variation, not a confidence interval over independent events.",
                                  "This comparison does not establish weather-fusion or future-flood prediction accuracy."]}
        save_json(root / "comparison.json", result)
        lines = ["# Controlled YOLO before/after comparison", "", f"Status: {result['status']}", "",
                 "| Model | IoU | F1 | Precision | Recall | Frames |", "|---|---:|---:|---:|---:|---:|"]
        for name, metric in summaries.items():
            lines.append(f"| {name} | {metric['iou']:.4f} | {metric['f1']:.4f} | {metric['precision']:.4f} | {metric['recall']:.4f} | {metric['n_images']} |")
        lines += ["", "## Variation across target-training seeds", ""]
        for metric, value in aggregate.items():
            lines.append(f"- {metric}: mean {value['mean']:.4f}; sample SD {value['sample_std']}; mean change from baseline {value['mean_delta_from_baseline']:+.4f}")
        lines += ["", "## Limits", "", *[f"- {item}" for item in result["limitations"]]]
        (root / "comparison.md").write_text("\n".join(lines) + "\n")
        state["status"] = result["status"]
        return result
    except Exception as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        save_json(root / "state.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    source = sub.add_parser("train-source", help="Train on reviewed independent local source data; does start training")
    source.add_argument("--config", required=True)
    source.add_argument("--data", required=True)
    source.add_argument("--provenance", required=True)
    source.add_argument("--init-weights", required=True)
    source.add_argument("--output", required=True)
    planning = sub.add_parser("prepare", help="Freeze a plan and report missing dependencies; never train")
    planning.add_argument("--config", default="configs/controlled_yolo.yaml")
    planning.add_argument("--events", default="data/segmentation_events.review.csv")
    planning.add_argument("--source-manifest")
    planning.add_argument("--output", required=True)
    execute = sub.add_parser("run", help="Fine-tune/evaluate a fully ready frozen plan; does start training")
    execute.add_argument("--plan", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(resolve_path(args.config), resolve_path(args.events),
                         resolve_path(args.source_manifest) if args.source_manifest else None, resolve_path(args.output))
        print(json.dumps({k: result[k] for k in ("status", "n_readable_frames", "n_excluded", "blockers")}, indent=2))
    elif args.command == "train-source":
        result = train_source(resolve_path(args.config), resolve_path(args.data), resolve_path(args.provenance),
                              resolve_path(args.init_weights), resolve_path(args.output))
        print(json.dumps({"status": result["status"], "baseline_sha256": result["baseline_sha256"]}, indent=2))
    else:
        result = run(resolve_path(args.plan))
        print(json.dumps({"status": result["status"], "fine_tuning_across_seeds": result["fine_tuning_across_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
