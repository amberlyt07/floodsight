"""Phase 4: risk classifier + ablation study (visual-only vs weather-only vs fused).

Usage: python -m src.classifier.train
"""
from __future__ import annotations

import logging
import argparse

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.classifier.labels import LEVELS
from src.utils.config import load_config
from src.utils.viz import save_fig
from src.features.matched_weather import WEATHER_ALIGNMENT

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

FEATURE_SETS = {
    "visual_only": ["coverage_roll_mean", "rate_of_change_pct_per_sec"],
    "weather_only": ["rainfall_mm_per_hr"],
    "fused": ["coverage_roll_mean", "rate_of_change_pct_per_sec", "rainfall_mm_per_hr"],
}


def event_groups(df: pd.DataFrame) -> pd.Series:
    column = "event_id" if "event_id" in df.columns else "video_id"
    if df[column].isna().any() or df[column].astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing {column}: cannot establish independent groups.")
    return df[column].astype(str)


def validate_weather_provenance(df: pd.DataFrame, allow_proxy: bool = False) -> bool:
    proxy = df.get("rainfall_is_proxy", pd.Series(True, index=df.index)).astype(str).str.lower().ne("false")
    provenance_columns = ["weather_status", "weather_source", "frame_time", "metadata_provenance", "event_id",
                          "weather_time", "weather_alignment", "source_latitude", "source_longitude"]
    complete = all(c in df.columns and df[c].notna().all() and df[c].astype(str).str.strip().ne("").all()
                   for c in provenance_columns)
    matched = complete and df["weather_status"].eq("matched").all() and not proxy.any()
    if matched:
        frame_times = pd.to_datetime(df["frame_time"], utc=True, errors="coerce")
        weather_times = pd.to_datetime(df["weather_time"], utc=True, errors="coerce")
        matched = (df["weather_alignment"].eq(WEATHER_ALIGNMENT).all()
                   and frame_times.notna().all() and weather_times.notna().all()
                   and weather_times.eq(frame_times.dt.floor("h")).all()
                   and pd.to_numeric(df["source_latitude"], errors="coerce").between(-90, 90).all()
                   and pd.to_numeric(df["source_longitude"], errors="coerce").between(-180, 180).all())
    if not matched and not allow_proxy:
        raise ValueError("Matched weather with event IDs, frame times and metadata provenance is required. Use --allow-proxy only for an explicitly simulated experiment.")
    return not matched


def grouped_folds(df: pd.DataFrame, n_splits: int, seed: int):
    groups = event_groups(df)
    if groups.nunique() < n_splits:
        raise ValueError(f"Need at least {n_splits} distinct events for grouped cross-validation.")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(df, df["risk_level_int"], groups))
    expected = set(range(len(LEVELS)))
    for train, val in folds:
        if set(df.iloc[train].risk_level_int) != expected:
            raise ValueError("A grouped training fold lacks a risk tier. Supply more independent events or reduce cv_folds.")
        if set(groups.iloc[train]) & set(groups.iloc[val]):
            raise ValueError("Event leakage in cross-validation split.")
    return folds


def train_and_evaluate_variant(
    variant: str,
    features: list[str],
    trainval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    clf_cfg: dict,
    seed: int,
) -> tuple[XGBClassifier, dict]:
    X_train, y_train = trainval_df[features], trainval_df["risk_level_int"]
    X_test, y_test = test_df[features], test_df["risk_level_int"]
    if trainval_df.empty or test_df.empty or not np.isfinite(pd.concat([X_train, X_test]).to_numpy(dtype=float)).all():
        raise ValueError("Training and test features must be nonempty and finite; missing weather cannot be imputed as zero.")

    sample_weight = (
        compute_sample_weight("balanced", y_train) if clf_cfg["class_weighting"] else None
    )

    base = XGBClassifier(
        objective="multi:softprob",
        num_class=len(LEVELS),
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=clf_cfg.get("model_jobs", 2),
    )
    if set(event_groups(trainval_df)) & set(event_groups(test_df)):
        raise ValueError("Train/tuning and held-out test data share an event.")
    cv = grouped_folds(trainval_df, clf_cfg["cv_folds"], seed)
    grid = GridSearchCV(base, param_grid=clf_cfg["param_grid"], cv=cv, scoring="f1_macro",
                        n_jobs=clf_cfg.get("search_jobs", 1), error_score="raise")
    grid.fit(X_train, y_train, sample_weight=sample_weight)

    model = grid.best_estimator_
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, labels=[0, 1, 2], target_names=LEVELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

    metrics = {
        "best_params": grid.best_params_,
        "cv_f1_macro": grid.best_score_,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": report["macro avg"]["f1-score"],
        "test_precision_macro": report["macro avg"]["precision"],
        "test_recall_macro": report["macro avg"]["recall"],
        "per_class": {level: report[level] for level in LEVELS},
        "confusion_matrix": cm.tolist(),
        "validation_protocol": "StratifiedGroupKFold by event_id (video_id fallback)",
        "label_basis": "threshold-derived severity; not independently graded flood outcomes",
    }
    logger.info(
        "%s: cv_f1_macro=%.4f test_acc=%.4f test_f1_macro=%.4f best_params=%s",
        variant, metrics["cv_f1_macro"], metrics["test_accuracy"], metrics["test_f1_macro"],
        metrics["best_params"],
    )
    return model, metrics


def save_confusion_matrix(cm, variant: str, reports_dir) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LEVELS, yticklabels=LEVELS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {variant}")
    save_fig(fig, reports_dir, f"confusion_matrix_{variant}.png")


def save_ablation_comparison(results: dict[str, dict], reports_dir) -> None:
    metrics = ["test_accuracy", "test_f1_macro", "test_precision_macro", "test_recall_macro"]
    variants = list(results.keys())

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.8 / len(variants)
    for i, variant in enumerate(variants):
        values = [results[variant][m] for m in metrics]
        offsets = [xi + i * width for xi in range(len(metrics))]
        ax.bar(offsets, values, width=width, label=variant)
    ax.set_xticks([xi + width * (len(variants) - 1) / 2 for xi in range(len(metrics))])
    ax.set_xticklabels(["Accuracy", "F1 (macro)", "Precision (macro)", "Recall (macro)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Risk classifier ablation: visual-only vs weather-only vs fused (test set)")
    ax.legend()
    save_fig(fig, reports_dir, "ablation_comparison.png")


def save_feature_importance(model: XGBClassifier, features: list[str], reports_dir) -> None:
    importances = model.feature_importances_
    fig, ax = plt.subplots(figsize=(7, 4))
    order = sorted(range(len(features)), key=lambda i: importances[i])
    ax.barh([features[i] for i in order], [importances[i] for i in order])
    ax.set_xlabel("Feature importance (gain-based)")
    ax.set_title("Fused model — feature importance")
    save_fig(fig, reports_dir, "feature_importance_fused.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/processed/features_matched.csv")
    parser.add_argument("--allow-proxy", action="store_true", help="Explicitly permit a simulated-weather experiment")
    parser.add_argument("--output-dir", help="Experiment output root; default: reports/classifier_experiments/<timestamp>")
    args = parser.parse_args()
    from src.classifier.experiment import run_experiment
    directory = run_experiment(args.features, load_config(), args.output_dir, args.allow_proxy)
    logger.info("Wrote classifier experiment to %s", directory)


if __name__ == "__main__":
    main()
