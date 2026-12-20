"""Hourly weather matched to source coordinates and frame timestamps.

Precipitation is a preceding-hour total (mm over one hour). Both recordings
and live inputs use the latest completed hour, so training never uses rainfall
from after the frame and has the same feature definition as live inference.
Missing/null/stale responses remain missing, never become zero rainfall.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math

import pandas as pd
import requests

WEATHER_ALIGNMENT = "latest_completed_hour"


@dataclass
class WeatherSeries:
    values: pd.Series
    provider: str
    fetched_at: str

    def at(self, timestamp: datetime, live: bool = False) -> dict:
        at = pd.Timestamp(timestamp).tz_convert("UTC")
        hour = at.floor("h")
        provenance = {"weather_source": self.provider, "weather_time": hour.isoformat(),
                      "weather_period_start": (hour - pd.Timedelta(hours=1)).isoformat(),
                      "weather_fetched_at": self.fetched_at, "weather_alignment": WEATHER_ALIGNMENT}
        value = self.values.get(hour)
        if value is None or pd.isna(value) or not math.isfinite(float(value)) or float(value) < 0:
            return {"rainfall_mm_per_hr": None, "weather_status": "unavailable", **provenance}
        return {"rainfall_mm_per_hr": float(value), "weather_status": "matched",
                **provenance}


def fetch_hourly_weather(lat: float, lon: float, start: datetime, end: datetime, cfg: dict) -> WeatherSeries:
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Weather matching requires timezone-aware timestamps.")
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end < start or (end - start).days > 31:
        raise ValueError("Weather request must cover a valid period of at most 31 days.")
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Coordinates are out of range.")
    now = datetime.now(timezone.utc)
    recent = start.date() >= (now - timedelta(days=5)).date()
    endpoint = cfg["api_base_url"] if recent else cfg["archive_base_url"]
    params = {"latitude": lat, "longitude": lon, "hourly": "precipitation",
              "timezone": "UTC", "start_date": start.date().isoformat(),
              "end_date": (end + timedelta(hours=1)).date().isoformat()}
    response = requests.get(endpoint, params=params, timeout=(5, 15))
    response.raise_for_status()
    payload = response.json()
    if payload.get("hourly_units", {}).get("precipitation") != "mm":
        raise ValueError("Weather provider returned unexpected precipitation units.")
    hourly = payload.get("hourly", {})
    times, values = hourly.get("time", []), hourly.get("precipitation", [])
    if not times or len(times) != len(values):
        raise ValueError("Weather provider returned an incomplete hourly series.")
    index = pd.to_datetime(times, utc=True)
    if index.has_duplicates:
        raise ValueError("Weather provider returned duplicate timestamps.")
    series = pd.Series(pd.to_numeric(values, errors="coerce"), index=index).sort_index()
    return WeatherSeries(series, "Open-Meteo recent model data" if recent else
                         "Open-Meteo historical reanalysis", now.isoformat())
