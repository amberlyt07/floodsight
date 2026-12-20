"""Public river observations for the upload-free Malaysia overview.

These are JPS station readings, not flooded-area polygons or model predictions.
Source field meanings follow the Public InfoBanjir map's station popups.
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import threading
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import requests

SOURCE = "https://publicinfobanjir.water.gov.my/"
FEED = SOURCE + "wp-content/themes/enlighten/data/latestreadingstrendabc.json"
MYT = ZoneInfo("Asia/Kuala_Lumpur")
LEVELS = ("danger", "warning", "alert", "normal", "outdated", "unavailable")


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > -999 else None
    except (ValueError, TypeError):
        return None


def station_time(value):
    try:
        return datetime.strptime(str(value), "%d/%m/%Y %H:%M").replace(tzinfo=MYT)
    except (ValueError, TypeError):
        return None


def normalize_stations(rows, now):
    """One mappable water station per ID; stale warnings never count as current."""
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Unexpected Public InfoBanjir station feed format.")
    result = {}
    for row in rows:
        if "WL" not in str(row.get("i", "")).split(","):
            continue
        station_id = str(row.get("a", "")).strip()
        lat, lon = number(row.get("c")), number(row.get("d"))
        if not station_id or lat is None or lon is None or not (0 <= lat <= 8.5 and 98.5 <= lon <= 120):
            continue
        observed = station_time(row.get("q"))
        water = number(row.get("m"))
        reported = str(row.get("n", "")).strip().lower()
        status = reported
        if water is None or observed is None or reported not in LEVELS[:4] or observed > now + timedelta(minutes=5):
            status = "unavailable"
        elif now - observed > timedelta(hours=2):
            status = "outdated"
        previous = result.get(station_id)
        if previous and (previous["observed_at"] or "") >= (observed.isoformat() if observed else ""):
            continue
        result[station_id] = {"id": station_id, "name": str(row.get("b", station_id)),
            "latitude": lat, "longitude": lon, "district": str(row.get("e", "")),
            "state": str(row.get("f", "Unknown")).strip().title(), "river": str(row.get("g", "")),
            "basin": str(row.get("h", "")), "status": status,
            "reported_status": reported if reported in LEVELS[:4] else "unavailable",
            "water_level_m": water, "observed_at": observed.isoformat() if observed else None,
            "trend": str(row.get("s", "")),
            "source_url": SOURCE + "wl-graph/?" + urlencode({"stationid": station_id})}
    return sorted(result.values(), key=lambda item: (LEVELS.index(item["status"]), item["state"], item["name"]))


class MalaysiaMonitor:
    def __init__(self, cache_path: Path, session=None, clock=None):
        self.path = cache_path
        self.session = session or requests.Session()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.lock = threading.Lock()
        self.snapshot = None
        self.last_attempt = None
        self.error = None
        try:
            saved = json.loads(self.path.read_text())
            normalize_stations(saved["rows"], self.clock())
            datetime.fromisoformat(saved["fetched_at"])
            self.snapshot = saved
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def get(self):
        with self.lock:
            now = self.clock()
            # Limit requests across tabs. An outage retries after one minute.
            retry_seconds = 60 if self.error else 300
            if self.last_attempt is None or (now - self.last_attempt).total_seconds() >= retry_seconds:
                self.last_attempt = now
                try:
                    response = self.session.get(FEED, timeout=(5, 15))
                    response.raise_for_status()
                    rows = response.json()
                    normalized = normalize_stations(rows, now)
                    if not normalized:
                        raise ValueError("The provider returned no usable water stations.")
                    self.snapshot = {"fetched_at": now.isoformat(), "rows": rows}
                    self.error = None
                    # Caching is optional: a disk error must not hide a good response.
                    try:
                        self.path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = self.path.with_suffix(".tmp")
                        temporary.write_text(json.dumps(self.snapshot, allow_nan=False))
                        temporary.replace(self.path)
                    except OSError:
                        pass
                except (requests.RequestException, ValueError, TypeError):
                    self.error = "Public InfoBanjir could not be refreshed. Check the official portal for the latest situation."
            stations = normalize_stations(self.snapshot["rows"], now) if self.snapshot else []
            counts = {level: sum(row["status"] == level for row in stations) for level in LEVELS} if self.snapshot else None
            return copy.deepcopy({"status": "cached" if self.error and self.snapshot else "unavailable" if self.error else "available",
                "fetched_at": self.snapshot["fetched_at"] if self.snapshot else None,
                "checked_at": now.isoformat(), "source_name": "JPS / Public InfoBanjir",
                "source_url": SOURCE, "feed_url": FEED, "error": self.error,
                "recent_window_minutes": 120, "stations": stations, "counts": counts,
                "meaning": "River-level observations. They do not confirm flooded roads, properties or flood boundaries."})
