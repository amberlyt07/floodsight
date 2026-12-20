"""Recorded-video CLI with explicit source provenance and matched weather."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import logging
import math

import matplotlib.pyplot as plt
import pandas as pd

from src.classifier.labels import assess_rule
from src.features.matched_weather import fetch_hourly_weather
from src.inference.loaders import build_pipeline
from src.inference.pipeline import iter_video_samples
from src.sources import SourceMetadata
from src.utils.config import load_config, resolve_path
from src.utils.viz import save_fig

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Video → observed flood severity (not future forecasting)")
    parser.add_argument("--video", required=True)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--recorded-at", help="Actual recording start, ISO date/time (not the upload date)")
    parser.add_argument("--timezone", default="Asia/Kuala_Lumpur")
    parser.add_argument("--name")
    parser.add_argument("--rainfall", type=float, help="Explicit simulated rainfall scenario in mm over one hour")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if not 1 <= args.max_frames <= 2000:
        parser.error("--max-frames must be between 1 and 2000")
    if args.rainfall is not None and (not math.isfinite(args.rainfall) or args.rainfall < 0):
        parser.error("Scenario rainfall must be finite and nonnegative")
    path = Path(args.video)
    if not path.is_file():
        parser.error("Video file not found")
    cfg = load_config()
    metadata = SourceMetadata(args.name or path.stem, "upload", latitude=args.lat, longitude=args.lon,
                              recorded_at=args.recorded_at, timezone=args.timezone).validate()
    pipeline = build_pipeline(cfg)
    weather = None
    start = datetime.fromisoformat(metadata.recorded_at) if metadata.recorded_at else datetime.now(timezone.utc)
    if metadata.can_match_weather and args.rainfall is None:
        try:
            weather = fetch_hourly_weather(metadata.latitude, metadata.longitude, start,
                                            start + timedelta(days=1), cfg["weather"])
        except Exception:
            logger.warning("Weather unavailable; using the visual-only classifier.")
    elif args.rainfall is None:
        logger.info("No verified recording time/location: visual-only assessment.")
    rows = []
    frames = iter_video_samples(str(path), pipeline.frame_sample_rate_hz, args.max_frames)
    try:
        for idx, frame, elapsed in frames:
            timestamp = start + timedelta(seconds=elapsed)
            observation = weather.at(timestamp) if weather else {
                "rainfall_mm_per_hr": None, "weather_status": "unavailable", "weather_source": None, "weather_time": None}
            if args.rainfall is not None:
                observation.update(rainfall_mm_per_hr=args.rainfall, weather_status="manual_scenario", weather_source="User-specified scenario; not observed weather")
            result = pipeline.process_frame(frame, idx, observation["rainfall_mm_per_hr"], elapsed)
            rows.append({"frame_index": idx, "elapsed_seconds": elapsed,
                         "frame_time": timestamp.isoformat() if metadata.recorded_at else None,
                         "coverage_pct": float(result.coverage_pct), "coverage_roll_mean": result.coverage_roll_mean,
                         "rate_of_change_pct_per_sec": float(result.rate_of_change_pct_per_sec),
                         "risk_level": result.risk_level, "model_basis": result.risk_basis,
                         "rule_risk": assess_rule(result.coverage_roll_mean, result.rate_of_change_pct_per_sec,
                                                  observation["rainfall_mm_per_hr"], cfg["risk_thresholds"]), **observation})
    finally:
        frames.close()
    if not rows:
        raise RuntimeError("No frames could be decoded; no timeline was produced.")
    out = Path(args.output_dir) if args.output_dir else resolve_path(cfg["paths"]["reports_dir"]) / "pipeline_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "risk_timeline.csv", index=False)
    (out / "source.json").write_text(json.dumps({"source": metadata.to_dict(), "weather_mode": rows[-1]["weather_status"],
                                               "risk_thresholds": cfg["risk_thresholds"], "label_basis": "threshold-derived severity"}, indent=2))
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(df.elapsed_seconds, df.coverage_roll_mean)
    axes[0].set_ylabel("Visible flood coverage (%)")
    axes[1].step(df.elapsed_seconds, df.risk_level.map({"low": 0, "medium": 1, "high": 2}), where="post")
    axes[1].set_yticks([0, 1, 2], ["low", "medium", "high"])
    axes[1].set_xlabel("Elapsed source time (seconds)")
    axes[1].set_ylabel("Observed severity")
    save_fig(fig, out, "risk_timeline.png")
    logger.info("Processed %d frames; final severity=%s (%s). Saved to %s", len(df), rows[-1]["risk_level"], rows[-1]["model_basis"], out)


if __name__ == "__main__":
    main()
