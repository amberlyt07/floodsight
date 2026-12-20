"""One local analysis worker, persisted results, and interruptible capture."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import copy
import json
from pathlib import Path
import threading
import time
import uuid

import cv2
import pandas as pd

from src.classifier.labels import assess_rule, validate_thresholds, LEVELS
from src.features.matched_weather import fetch_hourly_weather
from src.inference.loaders import build_pipeline
from src.inference.pipeline import iter_video_samples
from src.sources import SourceMetadata


def utcnow():
    return datetime.now(timezone.utc)


class AnalysisManager:
    def __init__(self, cfg: dict, root: Path, pipeline_factory=build_pipeline):
        self.cfg, self.root, self.pipeline_factory = cfg, root, pipeline_factory
        root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs, self.stops = {}, {}
        for path in root.glob("*/analysis.json"):
            try:
                job = json.loads(path.read_text())
                if job["status"] in {"queued", "running", "stopping"}:
                    job["status"] = "interrupted"
                    job["error"] = "Server stopped before this analysis finished."
                    path.write_text(json.dumps(job, allow_nan=False))
                self.jobs[job["id"]] = job
            except (ValueError, KeyError, OSError):
                continue

    def snapshot(self, job_id):
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError("Analysis not found.")
            return copy.deepcopy(self.jobs[job_id])

    def list_jobs(self):
        with self.lock:
            return [{k: copy.deepcopy(v) for k, v in j.items() if k != "rows"}
                    for j in sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)]

    def _save(self, job):
        directory = self.root / job["id"]
        directory.mkdir(exist_ok=True)
        temp = directory / "analysis.tmp"
        temp.write_text(json.dumps(job, allow_nan=False))
        temp.replace(directory / "analysis.json")

    def start(self, source: str, metadata: SourceMetadata, thresholds: dict,
              max_frames: int = 60, alert_level: str = "high"):
        metadata.validate()
        validate_thresholds(thresholds)
        if not 1 <= max_frames <= 2000 or alert_level not in {"medium", "high"}:
            raise ValueError("Use 1–2000 sampled frames and a medium/high alert threshold.")
        with self.lock:
            if any(j["status"] in {"queued", "running", "stopping"} for j in self.jobs.values()):
                raise RuntimeError("Another analysis is active. Stop it before starting a new source.")
            jid = uuid.uuid4().hex
            self.jobs[jid] = {"id": jid, "source": metadata.to_dict(), "thresholds": copy.deepcopy(thresholds),
                              "max_frames": max_frames, "alert_level": alert_level,
                              "status": "queued", "created_at": utcnow().isoformat(),
                              "updated_at": utcnow().isoformat(), "rows": [], "alerts": [],
                              "weather_message": "Weather not requested: source location or recording time is unknown.",
                              "error": None}
            self.stops[jid] = threading.Event()
            self._save(self.jobs[jid])
            threading.Thread(target=self._run, args=(jid, source, metadata), daemon=True).start()
            return jid

    def stop(self, jid):
        with self.lock:
            job = self.jobs[jid]
            if job["status"] in {"queued", "running", "stopping"}:
                self.stops[jid].set()
                job["status"] = "stopping"
            return copy.deepcopy(job)

    def shutdown(self):
        for event in self.stops.values():
            event.set()

    def _run(self, jid, source, metadata):
        wall_started = time.monotonic()
        job, event = self.jobs[jid], self.stops[jid]
        directory = self.root / jid
        frames = None
        try:
            with self.lock:
                job["status"] = "running"
                self._save(job)
            pipeline = self.pipeline_factory(self.cfg)
            pipeline.reset()
            with self.lock:
                job["model_info"] = getattr(pipeline, "model_info", None)
                self._save(job)
            if event.is_set():
                return
            live = metadata.source_type == "stream"
            start = utcnow() if live or not metadata.recorded_at else datetime.fromisoformat(metadata.recorded_at)
            weather, last_attempt = None, None
            frames = iter_video_samples(source, pipeline.frame_sample_rate_hz, job["max_frames"], live, event)
            previous_alert = False
            for idx, frame, elapsed in frames:
                if event.is_set():
                    break
                timestamp = utcnow() if live else start + timedelta(seconds=elapsed)
                # Recordings fetch weather lazily for their current day. Streams refresh
                # once a minute, including retries after a failed request.
                refresh = last_attempt is None or (live and (utcnow() - last_attempt).total_seconds() >= 60)
                if not live and weather is not None and weather.at(timestamp)["rainfall_mm_per_hr"] is None:
                    refresh = (utcnow() - last_attempt).total_seconds() >= 60
                if metadata.can_match_weather and refresh:
                    last_attempt = utcnow()
                    try:
                        weather = fetch_hourly_weather(metadata.latitude, metadata.longitude,
                                                       timestamp - timedelta(hours=1),
                                                       timestamp + timedelta(days=1), self.cfg["weather"])
                        job["weather_message"] = "Hourly weather matched using user-supplied source metadata; model estimates, not a local gauge."
                    except Exception:
                        weather = None
                        job["weather_message"] = "Weather unavailable from provider. Analysis is using visual evidence only."
                observation = weather.at(timestamp, live) if weather else {
                    "rainfall_mm_per_hr": None, "weather_status": "unavailable",
                    "weather_source": None, "weather_time": None}
                if weather is not None:
                    job["weather_message"] = (
                        "Hourly weather matched using user-supplied source metadata; model estimates, not a local gauge."
                        if observation["weather_status"] == "matched" else
                        "The provider has no usable rainfall reading for this frame. Analysis uses visual evidence only.")
                if event.is_set():
                    break
                result = pipeline.process_frame(frame, idx, observation["rainfall_mm_per_hr"], elapsed)
                rule = assess_rule(result.coverage_roll_mean, result.rate_of_change_pct_per_sec,
                                   observation["rainfall_mm_per_hr"], job["thresholds"])
                row = {"frame_index": idx, "elapsed_seconds": round(elapsed, 3),
                       "frame_time": timestamp.isoformat() if metadata.can_match_weather or live else None,
                       "coverage_pct": float(result.coverage_pct), "coverage_roll_mean": result.coverage_roll_mean,
                       "rate_of_change_pct_per_sec": float(result.rate_of_change_pct_per_sec),
                       "model_risk": result.risk_level, "model_basis": result.risk_basis,
                       "rule_risk": rule, **observation}
                for name, image in (("overlay", cv2.cvtColor(result.overlay_rgb, cv2.COLOR_RGB2BGR)), ("original", frame)):
                    temporary = directory / f"{name}.tmp.jpg"
                    if not cv2.imwrite(str(temporary), image):
                        raise RuntimeError("Could not save preview frame.")
                    temporary.replace(directory / f"{name}.jpg")
                with self.lock:
                    job["rows"].append(row)
                    alert = LEVELS.index(rule) >= LEVELS.index(job["alert_level"])
                    if alert and not previous_alert:
                        job["alerts"].append({"frame_index": idx, "elapsed_seconds": row["elapsed_seconds"],
                                              "level": rule, "basis": result.risk_basis})
                    previous_alert = alert
                    job["updated_at"] = utcnow().isoformat()
                    self._save(job)
            if not job["rows"] and not event.is_set():
                raise ValueError("No frames could be decoded from this source.")
        except Exception as exc:
            with self.lock:
                if not event.is_set():
                    job["error"] = str(exc) if not metadata.source_type == "stream" else "Stream or model processing failed. Check the stream address and availability."
                    job["status"] = "failed"
        finally:
            close = getattr(frames, "close", None)
            if close:
                close()
            with self.lock:
                if job["status"] != "failed":
                    job["status"] = "stopped" if event.is_set() else "completed"
                job["updated_at"] = utcnow().isoformat()
                job["processing_seconds"] = round(time.monotonic() - wall_started, 3)
                job["sampled_frames_per_second"] = len(job["rows"]) / max(job["processing_seconds"], .001)
                self._save(job)
                if job["rows"]:
                    pd.DataFrame(job["rows"]).to_csv(directory / "timeline.csv", index=False)
