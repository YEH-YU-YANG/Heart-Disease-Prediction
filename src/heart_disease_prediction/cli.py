from __future__ import annotations

import argparse
from collections.abc import Sequence

from heart_disease_prediction.paths import PROCESSED_DIR, REPORTS_DIR
from heart_disease_prediction.workflow import run_analysis


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Topic 2 Heart Disease Prediction analysis workflow.")
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Also write the current Markdown review report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    result = run_analysis(generate_report=args.generate_report)

    print("Analysis complete")
    print(f"Rows: {result.summary['rows']}")
    print(f"Best model by CV AUC: {result.model_context['best_model_by_cv_auc']}")
    print(f"Processed dataset: {PROCESSED_DIR / 'heart_disease_cleveland_binary.csv'}")
    print(f"Metrics: {REPORTS_DIR / 'cross_validation_metrics.csv'}, {REPORTS_DIR / 'test_metrics.csv'}")
    if result.report_path is not None:
        print(f"Report Markdown: {result.report_path}")
