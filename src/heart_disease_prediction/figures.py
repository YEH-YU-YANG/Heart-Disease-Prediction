from __future__ import annotations

from pathlib import Path

import pandas as pd

from heart_disease_prediction.paths import configure_runtime_environment


configure_runtime_environment()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from heart_disease_prediction.data import FEATURES, TARGET
from heart_disease_prediction.paths import FIGURES_DIR


def save_text_diagram(filename: str, title: str, rows: list[tuple[str, str]], accent: str = "#9b1d20") -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    ax.axis("off")
    ax.set_facecolor("#f8f7f3")
    fig.patch.set_facecolor("#f8f7f3")
    ax.text(0.04, 0.91, title, fontsize=22, fontweight="bold", color="#1f2933", transform=ax.transAxes)
    y = 0.75
    for label, value in rows:
        ax.add_patch(
            plt.Rectangle((0.04, y - 0.045), 0.25, 0.085, color=accent, alpha=0.96, transform=ax.transAxes)
        )
        ax.text(0.06, y, label, fontsize=13, color="white", fontweight="bold", va="center", transform=ax.transAxes)
        ax.text(0.34, y, value, fontsize=13, color="#24313d", va="center", transform=ax.transAxes)
        y -= 0.13
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def create_eda_figures(df: pd.DataFrame) -> dict[str, Path]:
    figures: dict[str, Path] = {}

    figures["dataset_overview"] = save_text_diagram(
        "dataset_overview.png",
        "Dataset Overview: Cleveland Heart Disease",
        [
            ("Rows", f"{len(df)} patient records"),
            ("Features", "13 clinical attributes"),
            ("Target", "Binary: no disease vs. disease"),
            ("Source", "UCI Heart Disease Cleveland dataset"),
            ("Caution", "Coursework model comparison, not clinical diagnosis"),
        ],
    )

    class_counts = df[TARGET].map({0: "No disease", 1: "Disease"}).value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index, palette=["#2d6a4f", "#9b1d20"], ax=ax)
    if ax.legend_ is not None:
        ax.legend_.remove()
    ax.set_title("Class Balance", fontsize=16, fontweight="bold")
    ax.set_ylabel("Patients")
    ax.set_xlabel("")
    for index, value in enumerate(class_counts.values):
        ax.text(index, value + 2, str(value), ha="center", fontweight="bold")
    figures["class_balance"] = FIGURES_DIR / "class_balance.png"
    fig.savefig(figures["class_balance"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    missing = df[FEATURES].isna().sum()
    fig, ax = plt.subplots(figsize=(9, 5))
    missing.plot(kind="bar", ax=ax, color="#4c6f91")
    ax.set_title("Missing Values by Feature", fontsize=16, fontweight="bold")
    ax.set_ylabel("Missing count")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)
    figures["missing_values"] = FIGURES_DIR / "missing_values.png"
    fig.savefig(figures["missing_values"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    plot_df = df.copy()
    plot_df["target_label"] = plot_df[TARGET].map({0: "No disease", 1: "Disease"})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    axes = axes.flatten()
    for ax, feature in zip(axes, ["age", "trestbps", "chol", "thalach", "oldpeak"]):
        sns.histplot(
            data=plot_df,
            x=feature,
            hue="target_label",
            stat="density",
            common_norm=False,
            element="step",
            kde=True,
            palette={"No disease": "#2d6a4f", "Disease": "#9b1d20"},
            ax=ax,
        )
        ax.set_title(feature, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Density")
    axes[-1].axis("off")
    fig.suptitle("Numeric Feature Distributions by Class", fontsize=16, fontweight="bold")
    fig.tight_layout()
    figures["feature_distributions"] = FIGURES_DIR / "feature_distributions.png"
    fig.savefig(figures["feature_distributions"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    corr = df[FEATURES + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.4, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    figures["correlation_heatmap"] = FIGURES_DIR / "correlation_heatmap.png"
    fig.savefig(figures["correlation_heatmap"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    figures["preprocessing_pipeline"] = save_text_diagram(
        "preprocessing_pipeline.png",
        "Preprocessing Pipeline",
        [
            ("Split", "Stratified train/test split with fixed random seed"),
            ("Impute", "Median for numeric features, mode for categorical features"),
            ("Encode", "One-hot encode categorical clinical codes"),
            ("Scale", "Standardize numeric features for distance and margin models"),
            ("Leakage guard", "All transformations are inside scikit-learn Pipeline"),
        ],
        accent="#355070",
    )

    figures["algorithm_map"] = save_text_diagram(
        "algorithm_map.png",
        "Five Classifiers Compared",
        [
            ("Tree", "Decision Tree with depth control for interpretability"),
            ("Forest", "Random Forest ensemble for stronger nonlinear baseline"),
            ("Margin", "SVM with RBF kernel for nonlinear boundaries"),
            ("Distance", "KNN with k=5 as required"),
            ("Linear", "Logistic Regression as interpretable baseline"),
        ],
        accent="#6d597a",
    )

    return figures


def create_model_figures(
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_context: dict[str, object],
) -> dict[str, Path]:
    figures: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(11, 5.8))
    plot_df = cv_results.sort_values("roc_auc_mean")
    ax.barh(
        plot_df["model"],
        plot_df["roc_auc_mean"],
        xerr=plot_df["roc_auc_std"],
        color="#4c6f91",
        ecolor="#1f2933",
        capsize=4,
    )
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("5-fold CV AUC-ROC")
    ax.set_title("Cross-Validation AUC Comparison", fontsize=16, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    for index, row in enumerate(plot_df.itertuples()):
        label_x = min(row.roc_auc_mean + row.roc_auc_std + 0.012, 0.985)
        ax.text(
            label_x,
            index,
            f"{row.roc_auc_mean:.3f} +/- {row.roc_auc_std:.3f}",
            va="center",
            ha="right" if label_x >= 0.985 else "left",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.subplots_adjust(left=0.26, right=0.96)
    figures["cv_comparison"] = FIGURES_DIR / "cv_auc_comparison.png"
    fig.savefig(figures["cv_comparison"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, payload in model_context["roc_payload"].items():
        ax.plot(payload["fpr"], payload["tpr"], linewidth=2, label=f"{name} AUC={payload['auc']:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", linewidth=1)
    ax.set_title("ROC Curves on Holdout Test Set", fontsize=16, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=9)
    figures["roc_curves"] = FIGURES_DIR / "roc_curves.png"
    fig.savefig(figures["roc_curves"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    matrices = model_context["confusion_payload"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.flatten()
    for ax, (name, matrix) in zip(axes, matrices.items()):
        ConfusionMatrixDisplay(matrix, display_labels=["No disease", "Disease"]).plot(
            ax=ax,
            cmap="Reds",
            colorbar=False,
            values_format="d",
        )
        ax.set_title(name, fontsize=11, fontweight="bold")
    axes[-1].axis("off")
    fig.suptitle("Confusion Matrices on Holdout Test Set", fontsize=16, fontweight="bold")
    fig.tight_layout()
    figures["confusion_matrices"] = FIGURES_DIR / "confusion_matrices.png"
    fig.savefig(figures["confusion_matrices"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    top_importance = feature_importance.head(10).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.barh(top_importance["feature"], top_importance["importance_mean"], color="#9b1d20")
    ax.set_title("Random Forest Permutation Importance", fontsize=16, fontweight="bold")
    ax.set_xlabel("Mean AUC decrease after permutation")
    figures["feature_importance"] = FIGURES_DIR / "feature_importance.png"
    fig.savefig(figures["feature_importance"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    metrics_long = test_results.melt(id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "roc_auc"])
    fig, ax = plt.subplots(figsize=(13, 6.4))
    sns.barplot(data=metrics_long, x="model", y="value", hue="variable", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Holdout Test Metric Comparison", fontsize=16, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(
        title="Metric",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        ncol=1,
        frameon=False,
    )
    fig.subplots_adjust(right=0.82, bottom=0.2)
    figures["test_metrics"] = FIGURES_DIR / "test_metric_comparison.png"
    fig.savefig(figures["test_metrics"], dpi=180, bbox_inches="tight")
    plt.close(fig)

    figures["recommendations"] = save_text_diagram(
        "recommendations.png",
        "Actionable Recommendations",
        [
            ("Clinical workflow", "Use model output as triage support, never as standalone diagnosis"),
            ("Risk review", "Pair predictions with risk-factor discussion and clinician review"),
            ("Governance", "Validate on external cohorts before any real-world use"),
            ("Data quality", "Track missing values and measurement consistency"),
        ],
        accent="#2d6a4f",
    )

    return figures
