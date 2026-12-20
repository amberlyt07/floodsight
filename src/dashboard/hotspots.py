"""Legacy dataset summaries. Clip names never imply genuine site monitoring."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.classifier.labels import add_risk_labels




def load_hotspots(features_csv_path: str | Path, thresholds: dict) -> pd.DataFrame:
    df = pd.read_csv(features_csv_path, dtype={"video_id": str, "frame_id": str})

    summary = (
        df.sort_values(["video_id", "frame_index"])
        .groupby("video_id")
        .agg(
            latest_coverage=("coverage_roll_mean", "last"),
            mean_coverage=("coverage_pct", "mean"),
            latest_rate=("rate_of_change_pct_per_sec", "last"),
            rainfall_mm_per_hr=("rainfall_mm_per_hr", "first"),
            n_frames=("frame_id", "count"),
        )
        .reset_index()
    )

    labeled = add_risk_labels(
        summary.rename(columns={"latest_coverage": "coverage_roll_mean", "latest_rate": "rate_of_change_pct_per_sec"}),
        thresholds,
    )
    summary["risk_level"] = labeled["risk_level"]

    summary = summary.sort_values("mean_coverage", ascending=False).reset_index(drop=True)
    summary["location"] = "Dataset clip " + summary["video_id"].astype(str) + " (exact site unknown)"

    return summary[
        ["location", "video_id", "risk_level", "latest_coverage", "mean_coverage",
         "rainfall_mm_per_hr", "n_frames"]
    ]
