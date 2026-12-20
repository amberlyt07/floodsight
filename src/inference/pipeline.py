"""Framework-agnostic video -> risk pipeline.

Shared by the FastAPI/React dashboard and the recorded-video CLI.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.classifier.labels import LEVELS
from src.segmentation.eval_utils import predicted_binary_mask


@dataclass
class FrameResult:
    frame_index: int
    coverage_pct: float
    coverage_roll_mean: float
    rate_of_change_pct_per_sec: float
    risk_level: str
    overlay_rgb: np.ndarray
    mask: np.ndarray
    elapsed_seconds: float = 0.0
    risk_basis: str = "fused"


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Return an RGB image with the flood mask drawn as a translucent red overlay."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    overlay = rgb.copy()
    overlay[mask == 1] = (
        (1 - alpha) * overlay[mask == 1] + alpha * np.array([255, 0, 0])
    ).astype(np.uint8)
    return overlay


def iter_video_samples(video_path: str, sample_rate_hz: float, max_frames: int,
                       live: bool = False, stop_event=None):
    if sample_rate_hz <= 0 or max_frames < 1:
        raise ValueError("Sample rate and frame limit must be positive.")
    if live:
        cap = cv2.VideoCapture(str(video_path), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
    else:
        cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not live and (not np.isfinite(fps) or fps <= 0):
        cap.release()
        raise ValueError("Video has no usable frame rate; its timing cannot be established.")
    step = 1 if live else max(int(round(fps / sample_rate_hz)), 1)
    frame_idx, yielded = 0, 0
    started, next_sample = time.monotonic(), 0.0
    try:
        while yielded < max_frames and not (stop_event and stop_event.is_set()):
            ret, frame = cap.read()
            if not ret:
                if live and not (stop_event and stop_event.is_set()):
                    raise RuntimeError("Live stream disconnected or timed out.")
                break
            elapsed = time.monotonic() - started if live else frame_idx / fps
            if (live and elapsed >= next_sample) or (not live and frame_idx % step == 0):
                yield yielded, frame, elapsed
                yielded += 1
                next_sample = elapsed + 1 / sample_rate_hz
            frame_idx += 1
    finally:
        cap.release()


def iter_video_frames(video_path: str, sample_rate_hz: float, max_frames: int):
    for idx, frame, _ in iter_video_samples(video_path, sample_rate_hz, max_frames):
        yield idx, frame


@dataclass
class FloodInferencePipeline:
    seg_model: YOLO
    risk_model: object  # fitted sklearn-compatible classifier (see src/classifier/train.py)
    risk_features: list[str]
    device: str
    thresholds: dict
    rolling_window: int
    frame_sample_rate_hz: float
    conf: float = 0.25
    visual_model: object = None
    model_info: dict | None = None
    _history: deque = field(default_factory=deque, init=False, repr=False)
    _previous_time: float | None = field(default=None, init=False, repr=False)

    def reset(self) -> None:
        self._history.clear()
        self._previous_time = None

    def process_frame(self, frame_bgr: np.ndarray, frame_index: int, rainfall_mm_per_hr: float | None,
                      elapsed_seconds: float | None = None) -> FrameResult:
        elapsed_seconds = frame_index / self.frame_sample_rate_hz if elapsed_seconds is None else elapsed_seconds
        results = self.seg_model.predict(frame_bgr, device=self.device, conf=self.conf, verbose=False)
        result = results[0]
        h, w = result.orig_shape
        mask = predicted_binary_mask(result, (h, w))
        coverage_pct = 100.0 * mask.sum() / mask.size

        prev = self._history[-1] if self._history else coverage_pct
        self._history.append(coverage_pct)
        while len(self._history) > self.rolling_window:
            self._history.popleft()
        coverage_roll_mean = float(np.mean(self._history))

        dt = elapsed_seconds - self._previous_time if self._previous_time is not None else None
        if dt is not None and dt <= 0:
            raise ValueError("Frame timestamps must increase.")
        rate_of_change = (coverage_pct - prev) / dt if dt else 0.0
        self._previous_time = elapsed_seconds

        feature_row = pd.DataFrame(
            [
                {
                    "coverage_roll_mean": coverage_roll_mean,
                    "rate_of_change_pct_per_sec": rate_of_change,
                    "rainfall_mm_per_hr": rainfall_mm_per_hr,
                }
            ]
        )
        needs_weather = "rainfall_mm_per_hr" in self.risk_features
        if rainfall_mm_per_hr is None and needs_weather:
            if self.visual_model is None:
                raise ValueError("Weather unavailable and no visual-only classifier is installed.")
            risk_int = int(self.visual_model.predict(feature_row[["coverage_roll_mean", "rate_of_change_pct_per_sec"]])[0])
            basis = "visual_only"
        else:
            risk_int = int(self.risk_model.predict(feature_row[self.risk_features])[0])
            basis = "fused" if needs_weather else "visual_only"
        risk_level = LEVELS[risk_int]

        overlay_rgb = overlay_mask(frame_bgr, mask)

        return FrameResult(
            frame_index=frame_index,
            coverage_pct=coverage_pct,
            coverage_roll_mean=coverage_roll_mean,
            rate_of_change_pct_per_sec=rate_of_change,
            risk_level=risk_level,
            overlay_rgb=overlay_rgb,
            mask=mask,
            elapsed_seconds=elapsed_seconds,
            risk_basis=basis,
        )

    def process_video(self, video_path: str, max_frames: int, rainfall_mm_per_hr: float | None):
        self.reset()
        for idx, frame, elapsed in iter_video_samples(video_path, self.frame_sample_rate_hz, max_frames):
            yield self.process_frame(frame, idx, rainfall_mm_per_hr, elapsed)
