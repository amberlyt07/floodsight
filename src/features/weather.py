"""Open-Meteo weather: live/forecast for inference, historical-proxy for training.

The amateur flood videos have no reliable timestamp/geolocation, so real weather
can't be joined to them for classifier training. We instead pull a real historical
precipitation series for a representative Klang Valley window (config: weather.
training_proxy) and assign each video a rainfall value by matching its flood
severity rank to the precipitation rank in that series — grounded in real rainfall
data, but explicitly NOT the actual weather during that video. Every row produced
this way is flagged `rainfall_is_proxy=True` so it's never silently mistaken for
real per-video weather.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)


def fetch_training_proxy_series(weather_cfg: dict, cache_dir: str | Path) -> pd.Series:
    """Hourly precipitation (mm) for the configured proxy window, cached locally."""
    proxy = weather_cfg["training_proxy"]
    cache_path = Path(cache_dir) / (
        f"training_proxy_{proxy['lat']}_{proxy['lon']}_{proxy['start_date']}_{proxy['end_date']}.json"
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        logger.info("Using cached training-proxy weather: %s", cache_path)
        payload = json.loads(cache_path.read_text())
    else:
        logger.info(
            "Fetching training-proxy weather from Open-Meteo archive: lat=%s lon=%s %s..%s "
            "(documented proxy — see src/features/weather.py docstring)",
            proxy["lat"], proxy["lon"], proxy["start_date"], proxy["end_date"],
        )
        response = requests.get(
            weather_cfg["archive_base_url"],
            params={
                "latitude": proxy["lat"],
                "longitude": proxy["lon"],
                "start_date": proxy["start_date"],
                "end_date": proxy["end_date"],
                "hourly": "precipitation",
                "timezone": "auto",
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        cache_path.write_text(json.dumps(payload))

    hourly = payload["hourly"]
    return pd.Series(hourly["precipitation"], index=pd.to_datetime(hourly["time"]), name="precipitation_mm")


def assign_proxy_rainfall_by_severity(
    video_severity: dict[str, float], proxy_series: pd.Series
) -> dict[str, float]:
    """Rank-match each video's mean flood coverage to a precipitation value from the
    historical proxy series, so higher observed flood severity gets paired with a
    higher historical rainfall reading (monotonic, not causal — see module docstring).

    Sampled only from hours with nonzero recorded precipitation: every video is a
    real flood event, so pairing most of them with a 0mm/hr reading (the majority
    outcome of a 3-month window, which is mostly dry) would be an implausible proxy.
    Restricting to rainy hours keeps the assignment physically defensible.
    """
    videos_sorted = sorted(video_severity, key=lambda v: video_severity[v])
    n = len(videos_sorted)

    rainy_hours = proxy_series[proxy_series > 0]
    precip_sorted = rainy_hours.sort_values().to_numpy()
    # Evenly spaced picks across the rainy-hour distribution, one per video.
    idx = [round(i * (len(precip_sorted) - 1) / max(n - 1, 1)) for i in range(n)]
    picks = precip_sorted[idx]

    return {video: float(picks[i]) for i, video in enumerate(videos_sorted)}
