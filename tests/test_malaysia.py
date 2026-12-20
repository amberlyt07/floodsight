from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest
import requests

from src.malaysia import MalaysiaMonitor, normalize_stations

NOW = datetime(2026, 11, 22, 16, 30, tzinfo=timezone.utc)  # 23 Nov, 00:30 MYT


def row(station_id="one", **values):
    return {"a": station_id, "b": "Test river", "c": "3.1", "d": "101.5", "e": "Test district",
            "f": "SELANGOR", "g": "Test river", "h": "Test basin", "i": "RF,WL", "m": "4.2",
            "n": "Danger", "q": "23/11/2026 00:15", "s": "Rising", **values}


def test_current_alerts_are_separate_from_stale_missing_and_future_readings():
    stations = normalize_stations([row(), row("old", n="Warning", q="22/11/2026 12:00"),
        row("missing", m="-9999"), row("future", q="24/11/2026 00:15"),
        row("rain", i="RF"), row("bad_location", c="0", d="0")], NOW)
    by_id = {station["id"]: station for station in stations}
    assert set(by_id) == {"one", "old", "missing", "future"}
    assert by_id["one"]["status"] == "danger"
    assert by_id["one"]["observed_at"] == "2026-11-23T00:15:00+08:00"
    assert by_id["old"]["status"] == "outdated" and by_id["old"]["reported_status"] == "warning"
    assert by_id["missing"]["water_level_m"] is None
    assert by_id["future"]["status"] == "unavailable"


def test_feed_shape_and_duplicates():
    with pytest.raises(ValueError):
        normalize_stations({"error": "provider format changed"}, NOW)
    result = normalize_stations([row(q="23/11/2026 00:00"), row(q="23/11/2026 00:15", m="0", n="Normal")], NOW)
    assert len(result) == 1 and result[0]["water_level_m"] == 0 and result[0]["status"] == "normal"


def test_cached_outage_does_not_rebrand_old_danger_as_current(tmp_path):
    response = Mock()
    response.json.return_value = [row()]
    session = Mock()
    session.get.return_value = response
    now = [NOW]
    service = MalaysiaMonitor(tmp_path / "snapshot.json", session, lambda: now[0])
    assert service.get()["counts"]["danger"] == 1
    assert service.get()["counts"]["danger"] == 1
    assert session.get.call_count == 1
    now[0] += timedelta(hours=3)
    session.get.side_effect = requests.Timeout()
    cached = service.get()
    assert cached["status"] == "cached" and cached["counts"]["danger"] == 0
    assert cached["counts"]["outdated"] == 1 and cached["error"]
    assert cached["fetched_at"] == NOW.isoformat()
    restored = MalaysiaMonitor(tmp_path / "snapshot.json", session, lambda: now[0]).get()
    assert restored["status"] == "cached" and len(restored["stations"]) == 1


def test_first_load_failure_is_unavailable_instead_of_zero_floods(tmp_path):
    session = Mock()
    session.get.side_effect = requests.Timeout()
    result = MalaysiaMonitor(tmp_path / "missing.json", session, lambda: NOW).get()
    assert result["status"] == "unavailable" and result["counts"] is None
    assert result["fetched_at"] is None and not result["stations"]
