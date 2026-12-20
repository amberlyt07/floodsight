"""Per-video flood-area coverage %, rate of change, and rolling-mean smoothing."""
from __future__ import annotations

import logging

import pandas as pd
from ultralytics import YOLO

from src.data.discover import FramePair
from src.segmentation.eval_utils import predicted_binary_mask

logger = logging.getLogger(__name__)


def compute_coverage_series(
    video_pairs: list[FramePair], model: YOLO, device: str, conf: float = 0.25
) -> pd.DataFrame:
    """Run the segmentation model over one video's frames (temporal order) and
    return per-frame predicted flood-area coverage %. Unreadable images (e.g. the
    known truncated 2023020107_020.png) are skipped with a logged warning rather
    than breaking the whole video's sequence.
    """
    ordered = sorted(video_pairs, key=lambda p: p.frame_id)

    rows = []
    frame_index = 0
    for pair in ordered:
        results = model.predict(str(pair.image_path), device=device, conf=conf, verbose=False)
        if not results:
            logger.warning("Skipping unreadable frame: %s", pair.image_path)
            continue
        result = results[0]
        h, w = result.orig_shape
        mask = predicted_binary_mask(result, (h, w))
        coverage_pct = 100.0 * mask.sum() / mask.size
        rows.append(
            {
                "video_id": pair.video_id,
                "frame_id": pair.frame_id,
                "frame_index": frame_index,
                "coverage_pct": coverage_pct,
            }
        )
        frame_index += 1
    return pd.DataFrame(rows)


def add_rate_of_change_and_rolling(
    df: pd.DataFrame, frame_sample_rate_hz: float, rolling_window: int
) -> pd.DataFrame:
    """Adds coverage_roll_mean (smoothed) and rate_of_change_pct_per_sec, per video,
    assuming frames within a video are evenly spaced at frame_sample_rate_hz."""
    df = df.sort_values(["video_id", "frame_index"]).copy()

    df["coverage_roll_mean"] = df.groupby("video_id")["coverage_pct"].transform(
        lambda s: s.rolling(rolling_window, min_periods=1).mean()
    )
    if "elapsed_seconds" in df:
        dt = df.groupby("video_id")["elapsed_seconds"].diff()
        if (dt.dropna() <= 0).any():
            raise ValueError("Frame timestamps must strictly increase within each video.")
        change = df.groupby("video_id")["coverage_pct"].diff()
        df["rate_of_change_pct_per_sec"] = (change / dt).fillna(0.0)
    else:
        df["rate_of_change_pct_per_sec"] = df.groupby("video_id")["coverage_pct"].transform(
            lambda s: s.diff().fillna(0.0) * frame_sample_rate_hz
        )
    return df
