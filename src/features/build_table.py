"""Phase 3: build the fused (visual + weather) feature table.

Usage: python -m src.features.build_table
"""
from __future__ import annotations

import logging
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO

from src.data.discover import discover_pairs, video_ids
from src.data.split import split_videos
from src.features.coverage import add_rate_of_change_and_rolling, compute_coverage_series
from src.features.weather import assign_proxy_rainfall_by_severity, fetch_training_proxy_series
from src.features.training_weather import attach_matched_weather
from src.segmentation.device import resolve_device
from src.utils.config import load_config, resolve_path
from src.utils.viz import save_fig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def prepare_matched_table(visual: pd.DataFrame, metadata_path, cfg: dict) -> pd.DataFrame:
    required = {"video_id", "frame_id", "frame_index", "coverage_pct", "split"}
    if required - set(visual):
        raise ValueError(f"Visual feature table is missing: {sorted(required - set(visual))}")
    coverage = pd.to_numeric(visual["coverage_pct"], errors="coerce")
    if not coverage.between(0, 100).all():
        raise ValueError("Visual coverage must be a finite percentage between 0 and 100.")
    if not visual["split"].isin(["train", "val", "test"]).all():
        raise ValueError("Each visual row must retain its segmentation train/val/test partition.")
    if visual.groupby("video_id")["split"].nunique().gt(1).any():
        raise ValueError("A video occurs in multiple segmentation partitions.")
    result = attach_matched_weather(visual, metadata_path, cfg["weather"])
    if result.groupby("event_id")["split"].nunique().gt(1).any():
        raise ValueError("A verified event spans segmentation partitions. Repartition and retrain segmentation by event before evaluating fusion; test events cannot be moved into training.")
    # Preserve the segmentation partitions instead of shuffling its training
    # scenes into the classifier test set when event metadata is added.
    return add_rate_of_change_and_rolling(result, cfg["data"]["frame_sample_rate_hz"],
                                          cfg["features"]["rolling_mean_window"])


def save_matched_table(df, destination, visual_path, metadata_path):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    manifest = {"status": "completed", "rows": len(df), "videos": df.video_id.nunique(),
                "events": df.event_id.nunique(), "weather_alignment": "latest_completed_hour",
                "metadata_sha256": hashlib.sha256(Path(metadata_path).read_bytes()).hexdigest(),
                "features_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "visual_features_sha256": hashlib.sha256(Path(visual_path).read_bytes()).hexdigest() if visual_path else None,
                "partitions": "Preserved segmentation partitions; verified events cannot cross partitions.",
                "segmentation_holdout_note": "Verify the provenance of the visual table and segmentation weights; externally supplied training histories cannot be inferred."}
    destination.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))


def save_preview_plots(df: pd.DataFrame, reports_dir, n_videos: int = 3) -> None:
    sample_videos = df["video_id"].drop_duplicates().head(n_videos)
    for video_id in sample_videos:
        sub = df[df["video_id"] == video_id]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(sub["frame_index"], sub["coverage_pct"], alpha=0.4, label="coverage %")
        ax.plot(sub["frame_index"], sub["coverage_roll_mean"], label="rolling mean")
        ax.set_xlabel("frame index")
        ax.set_ylabel("flood coverage %")
        ax.set_title(f"Coverage over time — {video_id}")
        ax.legend()
        save_fig(fig, reports_dir, f"coverage_timeseries_{video_id}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build features with matched or explicitly simulated weather.")
    parser.add_argument("--metadata", help="CSV containing verified recording provenance; see data/source_metadata.example.csv")
    parser.add_argument("--weather-mode", choices=["matched", "proxy"], default="matched")
    parser.add_argument("--output", help="Feature CSV destination (default: data/processed/features_matched.csv)")
    parser.add_argument("--visual-features", help="Reuse an existing visual CSV instead of rerunning YOLO; original partitions are preserved")
    args = parser.parse_args()
    if args.weather_mode == "matched" and not args.metadata:
        parser.error("Matched weather requires --metadata. Unknown dates/locations cannot be inferred. Use --weather-mode proxy only for explicitly simulated experiments.")
    cfg = load_config()
    if args.visual_features:
        if args.weather_mode != "matched":
            parser.error("--visual-features is for attaching verified matched weather.")
        visual_path = resolve_path(args.visual_features)
        visual = pd.read_csv(visual_path, dtype={"video_id": str, "frame_id": str})
        df = prepare_matched_table(visual, resolve_path(args.metadata), cfg)
        out = resolve_path(args.output or "data/processed/features_matched.csv")
        save_matched_table(df, out, visual_path, resolve_path(args.metadata))
        logger.info("Wrote %d matched rows to %s without rerunning YOLO", len(df), out)
        return
    seg_cfg = cfg["segmentation"]
    data_cfg = cfg["data"]
    weather_cfg = cfg["weather"]

    raw_dir = resolve_path(cfg["paths"]["raw_dataset_dir"])
    processed_dir = resolve_path(cfg["paths"]["processed_dir"])
    weather_cache_dir = resolve_path(cfg["paths"]["weather_cache_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"]) / "phase3_features"
    models_dir = resolve_path(cfg["paths"]["models_dir"])

    device = resolve_device(seg_cfg["device"])
    weights_path = models_dir / seg_cfg["variants"]["pretrained"]["weights_name"]
    logger.info("Loading segmentation model: %s", weights_path)
    model = YOLO(str(weights_path))

    logger.info("Discovering frame pairs ...")
    pairs = discover_pairs(raw_dir)
    all_video_ids = video_ids(pairs)

    split_cfg = data_cfg["split"]
    splits = split_videos(
        all_video_ids,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        test_ratio=split_cfg["test"],
        seed=cfg["seed"],
    )
    video_to_split = {vid: split_name for split_name, vids in splits.items() for vid in vids}

    logger.info("Computing per-frame flood coverage for %d videos (%d frames total) ...",
                len(all_video_ids), len(pairs))
    per_video_frames = {}
    for vid in all_video_ids:
        video_pairs = [p for p in pairs if p.video_id == vid]
        per_video_frames[vid] = compute_coverage_series(video_pairs, model, device)
        logger.info("  %s: %d frames, mean coverage %.2f%%", vid, len(video_pairs),
                    per_video_frames[vid]["coverage_pct"].mean())

    df = pd.concat(per_video_frames.values(), ignore_index=True)
    df["split"] = df["video_id"].map(video_to_split)
    df = add_rate_of_change_and_rolling(
        df, data_cfg["frame_sample_rate_hz"], cfg["features"]["rolling_mean_window"]
    )

    if args.weather_mode == "matched":
        df = prepare_matched_table(df, resolve_path(args.metadata), cfg)
    else:
        logger.warning("SIMULATED WEATHER: severity-rank proxy is not evidence about actual event weather.")
        proxy_series = fetch_training_proxy_series(weather_cfg, weather_cache_dir)
        video_severity = {vid: frames["coverage_pct"].mean() for vid, frames in per_video_frames.items()}
        proxy_rainfall = assign_proxy_rainfall_by_severity(video_severity, proxy_series)
        df["rainfall_mm_per_hr"] = df["video_id"].map(proxy_rainfall)
        df["rainfall_is_proxy"] = True
        df["event_id"] = df["video_id"]
        df["weather_status"] = "proxy"
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = resolve_path(args.output) if args.output else processed_dir / f"features_{args.weather_mode}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.weather_mode == "matched":
        save_matched_table(df, out_path, None, resolve_path(args.metadata))
    else:
        df.to_csv(out_path, index=False)
    logger.info("Wrote %d rows to %s", len(df), out_path)

    logger.info("Saving coverage-over-time preview plots to %s ...", reports_dir)
    save_preview_plots(df, reports_dir)

    logger.info("Phase 3 complete.")


if __name__ == "__main__":
    main()
