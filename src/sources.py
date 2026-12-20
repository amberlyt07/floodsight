"""Source provenance shared by the dashboard, CLI and training-data builder."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def recording_time(value: str, zone: str = "Asia/Kuala_Lumpur") -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        tz = ZoneInfo(zone)
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise ValueError("Provide a valid recording date/time and IANA timezone.") from exc
    if dt.tzinfo is None:
        early, late = dt.replace(tzinfo=tz, fold=0), dt.replace(tzinfo=tz, fold=1)
        if early.utcoffset() != late.utcoffset():
            raise ValueError("Ambiguous or nonexistent local time: include an explicit UTC offset.")
        dt = early
    if dt.astimezone(timezone.utc) > datetime.now(timezone.utc):
        raise ValueError("A recording cannot start in the future.")
    return dt.astimezone(timezone.utc)


@dataclass
class SourceMetadata:
    name: str
    source_type: str = "sample"
    location: str = "Unknown location"
    latitude: float | None = None
    longitude: float | None = None
    recorded_at: str | None = None
    timezone: str = "Asia/Kuala_Lumpur"
    event_id: str = ""

    def validate(self) -> "SourceMetadata":
        self.name = self.name.strip()
        if not self.name or len(self.name) > 160:
            raise ValueError("Source name must contain 1–160 characters.")
        if self.source_type not in {"sample", "upload", "stream"}:
            raise ValueError("Unknown source type.")
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("Supply both latitude and longitude, or neither.")
        if self.latitude is not None:
            if not (isfinite(self.latitude) and -90 <= self.latitude <= 90 and
                    isfinite(self.longitude) and -180 <= self.longitude <= 180):
                raise ValueError("Coordinates are out of range.")
        if self.recorded_at:
            self.recorded_at = recording_time(self.recorded_at, self.timezone).isoformat()
        if self.source_type == "stream" and self.recorded_at:
            raise ValueError("Live streams use capture time, not a recording date.")
        return self

    @property
    def can_match_weather(self) -> bool:
        return self.latitude is not None and (self.source_type == "stream" or bool(self.recorded_at))

    def to_dict(self) -> dict:
        return asdict(self)
