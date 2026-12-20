"""Attach traceable weather to prepared feature rows; never guess provenance."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.features.matched_weather import fetch_hourly_weather
from src.sources import SourceMetadata


def attach_matched_weather(df: pd.DataFrame, metadata_path: str | Path, weather_cfg: dict) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path, dtype={"video_id": str, "event_id": str}).fillna("")
    required = {"video_id", "event_id", "source_name", "latitude", "longitude", "recorded_at", "timezone",
                "frame_interval_seconds", "provenance"}
    if required - set(metadata):
        raise ValueError(f"Metadata is missing columns: {sorted(required - set(metadata))}")
    if "verification_status" in metadata and not metadata.verification_status.astype(str).str.strip().str.lower().eq("verified").all():
        raise ValueError("Recording metadata contains unverified rows. Complete the evidence review and run src.research.verify_metadata before weather matching.")
    if metadata.video_id.duplicated().any():
        raise ValueError("Metadata must contain exactly one row per video.")
    missing = set(df.video_id.astype(str)) - set(metadata.video_id)
    if missing:
        raise ValueError(f"Recording metadata is missing for videos: {sorted(missing)}")
    if df.empty or df.duplicated(["video_id", "frame_id"]).any():
        raise ValueError("Supply nonempty visual features with unique (video_id, frame_id) keys.")
    result = df.copy()
    result["rainfall_mm_per_hr"] = float("nan")
    for _, entry in metadata.iterrows():
        subset = result.video_id.astype(str) == entry.video_id
        if not subset.any():
            continue
        if not str(entry.event_id).strip() or not str(entry.provenance).strip():
            raise ValueError("Every recording needs an event_id and a metadata provenance reference.")
        source = SourceMetadata(str(entry.source_name), "upload", latitude=float(entry.latitude),
                                longitude=float(entry.longitude), recorded_at=str(entry.recorded_at),
                                timezone=str(entry.timezone), event_id=str(entry.event_id)).validate()
        interval = float(entry.frame_interval_seconds)
        if not 0 < interval <= 3600:
            raise ValueError("frame_interval_seconds must be a verified positive interval <= 3600 s.")
        # Preserve original numeric frame suffixes, including gaps caused by
        # skipped/corrupt frames. Metadata time is the time of suffix 000.
        suffixes = result.loc[subset, "frame_id"].str.extract(r"_(\d+)$", expand=False)
        if suffixes.isna().any():
            raise ValueError("Frame IDs must end in a numeric source-frame suffix.")
        seconds = suffixes.astype(int) * interval
        start = datetime.fromisoformat(source.recorded_at)
        timestamps = seconds.map(lambda s: start + timedelta(seconds=float(s)))
        weather = fetch_hourly_weather(source.latitude, source.longitude, start,
                                        max(timestamps), weather_cfg)
        observations = timestamps.map(weather.at)
        rainfall = observations.map(lambda value: value["rainfall_mm_per_hr"])
        if rainfall.isna().any():
            raise ValueError(f"Matched hourly rainfall is unavailable for part of {entry.video_id}; no values were imputed.")
        result.loc[subset, "rainfall_mm_per_hr"] = rainfall
        result.loc[subset, "frame_time"] = timestamps.map(lambda t: t.isoformat())
        result.loc[subset, "elapsed_seconds"] = seconds
        result.loc[subset, "event_id"] = source.event_id
        result.loc[subset, "weather_source"] = weather.provider
        result.loc[subset, "metadata_provenance"] = str(entry.provenance)
        result.loc[subset, "weather_status"] = "matched"
        result.loc[subset, "source_latitude"] = source.latitude
        result.loc[subset, "source_longitude"] = source.longitude
        for column in ("weather_time", "weather_period_start", "weather_fetched_at", "weather_alignment"):
            result.loc[subset, column] = observations.map(lambda value: value.get(column, ""))
    result["rainfall_is_proxy"] = False
    return result
