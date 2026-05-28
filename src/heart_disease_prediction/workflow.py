from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from heart_disease_prediction.data import load_dataset, save_correlation_summaries, save_dataset_summary
from heart_disease_prediction.figures import create_eda_figures, create_model_figures
from heart_disease_prediction.models import evaluate_models, run_missing_value_strategy_experiment
from heart_disease_prediction.paths import ensure_directories
from heart_disease_prediction.report import write_report_markdown


@dataclass(frozen=True)
class AnalysisResult:
    summary: dict[str, object]
    model_context: dict[str, object]
    missing_value_experiment: pd.DataFrame
    report_path: Path | None


def run_analysis(generate_report: bool = False) -> AnalysisResult:
    ensure_directories()
    df = load_dataset()
    summary = save_dataset_summary(df)
    correlation_summaries = save_correlation_summaries(df)
    create_eda_figures(df)
    missing_value_experiment = run_missing_value_strategy_experiment(df)
    cv_results, test_results, feature_importance, model_context = evaluate_models(df)
    create_model_figures(cv_results, test_results, feature_importance, model_context)

    report_path = None
    if generate_report:
        report_path = write_report_markdown(
            summary,
            cv_results,
            test_results,
            feature_importance,
            model_context,
            missing_value_experiment,
            correlation_summaries,
        )

    return AnalysisResult(
        summary=summary,
        model_context=model_context,
        missing_value_experiment=missing_value_experiment,
        report_path=report_path,
    )
