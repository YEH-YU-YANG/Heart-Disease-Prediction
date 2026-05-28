from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import pandas as pd

from heart_disease_prediction.paths import PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, REPORTS_DIR


DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/heart-disease.names"
)
RAW_DATA_PATH = RAW_DIR / "processed.cleveland.data"
RAW_NAMES_PATH = RAW_DIR / "heart-disease.names"

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "heart_disease"


def download_if_missing(url: str, path: Path) -> None:
    if path.exists():
        return
    try:
        urlretrieve(url, path)
    except URLError as exc:
        raise RuntimeError(
            f"Missing {path} and could not download it from {url}. "
            "Check network access or place the file manually."
        ) from exc


def load_dataset() -> pd.DataFrame:
    download_if_missing(DATA_URL, RAW_DATA_PATH)
    download_if_missing(NAMES_URL, RAW_NAMES_PATH)

    df = pd.read_csv(RAW_DATA_PATH, header=None, names=COLUMN_NAMES, na_values="?")
    for column in COLUMN_NAMES:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df[TARGET] = (df["target"] > 0).astype(int)
    return df


def summarize_missing_value_deletion(df: pd.DataFrame) -> dict[str, object]:
    complete_mask = df[FEATURES].notna().all(axis=1)
    full = df
    complete = df.loc[complete_mask]
    dropped = df.loc[~complete_mask]

    def class_count(frame: pd.DataFrame, value: int) -> int:
        return int((frame[TARGET] == value).sum())

    def positive_rate(frame: pd.DataFrame) -> float:
        return float(class_count(frame, 1) / len(frame)) if len(frame) else 0.0

    return {
        "full_rows": int(len(full)),
        "complete_case_rows": int(len(complete)),
        "dropped_rows": int(len(dropped)),
        "full_negative_count": class_count(full, 0),
        "full_positive_count": class_count(full, 1),
        "full_positive_rate": positive_rate(full),
        "complete_case_negative_count": class_count(complete, 0),
        "complete_case_positive_count": class_count(complete, 1),
        "complete_case_positive_rate": positive_rate(complete),
        "dropped_negative_count": class_count(dropped, 0),
        "dropped_positive_count": class_count(dropped, 1),
        "dropped_positive_rate": positive_rate(dropped),
    }


def save_correlation_summaries(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    corr = df[FEATURES + [TARGET]].corr(numeric_only=True)
    target_correlations = (
        corr[TARGET]
        .drop(TARGET)
        .rename("correlation")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    target_correlations["absolute_correlation"] = target_correlations["correlation"].abs()
    target_correlations = target_correlations.sort_values("absolute_correlation", ascending=False)
    target_correlations.to_csv(REPORTS_DIR / "target_correlations.csv", index=False)

    pair_rows = [
        {
            "feature_a": feature_a,
            "feature_b": feature_b,
            "correlation": float(corr.loc[feature_a, feature_b]),
            "absolute_correlation": abs(float(corr.loc[feature_a, feature_b])),
        }
        for feature_a, feature_b in combinations(FEATURES, 2)
    ]
    feature_pairs = pd.DataFrame(pair_rows).sort_values("absolute_correlation", ascending=False)
    feature_pairs.to_csv(REPORTS_DIR / "feature_correlation_pairs.csv", index=False)
    return {
        "target_correlations": target_correlations,
        "feature_correlation_pairs": feature_pairs,
    }


def save_dataset_summary(df: pd.DataFrame) -> dict[str, object]:
    missing = df[FEATURES].isna().sum().rename("missing_count")
    class_counts = df[TARGET].value_counts().sort_index()
    summary = {
        "dataset": "UCI Heart Disease Cleveland",
        "rows": int(len(df)),
        "feature_count": len(FEATURES),
        "positive_class": "target > 0",
        "negative_class_count": int(class_counts.get(0, 0)),
        "positive_class_count": int(class_counts.get(1, 0)),
        "missing_values": {key: int(value) for key, value in missing.items()},
        "missing_value_deletion_summary": summarize_missing_value_deletion(df),
        "source_data": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
        "source_metadata": str(RAW_NAMES_PATH.relative_to(PROJECT_ROOT)),
    }
    (REPORTS_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df.to_csv(PROCESSED_DIR / "heart_disease_cleveland_binary.csv", index=False)
    missing.to_csv(REPORTS_DIR / "missing_values.csv")
    class_counts.rename(index={0: "no_disease", 1: "disease"}).to_csv(REPORTS_DIR / "class_balance.csv")
    return summary
