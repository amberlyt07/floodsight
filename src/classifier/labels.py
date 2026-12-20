"""Transparent, threshold-based Low/Medium/High risk labels — not learned by the model.

A frame's label is the MAX (worst-case) severity across coverage, rate of change,
and rainfall, each independently thresholded. Only a positive (rising) rate of
change counts toward risk — a receding flood isn't more dangerous just because it's
changing fast.
"""
from __future__ import annotations

import pandas as pd
import math

LEVELS = ["low", "medium", "high"]
LEVEL_TO_INT = {level: i for i, level in enumerate(LEVELS)}


def validate_thresholds(thresholds: dict) -> None:
    for name in ("coverage_pct", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"):
        values = thresholds.get(name, {})
        medium, high = values.get("medium"), values.get("high")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (medium, high)):
            raise ValueError(f"{name}: thresholds must be finite numbers.")
        if not 0 <= medium < high:
            raise ValueError(f"{name}: require 0 <= medium < high.")
        if name == "coverage_pct" and high > 100:
            raise ValueError("Coverage thresholds cannot exceed 100%.")


def assess_rule(coverage: float, rate: float, rainfall: float | None, thresholds: dict) -> str:
    """Severity from available evidence; caller must disclose missing weather."""
    validate_thresholds(thresholds)
    signals = {"coverage_pct": coverage, "rate_of_change_pct_per_sec": max(rate, 0)}
    if rainfall is not None:
        signals["rainfall_mm_per_hr"] = rainfall
    return LEVELS[max(_level(value, **thresholds[name]) for name, value in signals.items())]


def _level(value: float, medium: float, high: float) -> int:
    if value >= high:
        return LEVEL_TO_INT["high"]
    if value >= medium:
        return LEVEL_TO_INT["medium"]
    return LEVEL_TO_INT["low"]


def add_risk_labels(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    validate_thresholds(thresholds)
    if df[["coverage_roll_mean", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"]].isna().any().any():
        raise ValueError("Cannot assign combined risk labels with missing features/weather.")
    df = df.copy()

    coverage_level = df["coverage_roll_mean"].apply(
        lambda v: _level(v, thresholds["coverage_pct"]["medium"], thresholds["coverage_pct"]["high"])
    )
    rate_level = df["rate_of_change_pct_per_sec"].clip(lower=0).apply(
        lambda v: _level(
            v,
            thresholds["rate_of_change_pct_per_sec"]["medium"],
            thresholds["rate_of_change_pct_per_sec"]["high"],
        )
    )
    rainfall_level = df["rainfall_mm_per_hr"].apply(
        lambda v: _level(v, thresholds["rainfall_mm_per_hr"]["medium"], thresholds["rainfall_mm_per_hr"]["high"])
    )

    risk_int = pd.concat([coverage_level, rate_level, rainfall_level], axis=1).max(axis=1)
    df["risk_level_int"] = risk_int
    df["risk_level"] = risk_int.map(dict(enumerate(LEVELS)))
    return df
