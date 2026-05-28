from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from heart_disease_prediction.data import FEATURES, TARGET
from heart_disease_prediction.paths import REPORTS_DIR
from heart_disease_prediction.preprocessing import make_preprocessor


RANDOM_STATE = 42


def build_models() -> dict[str, Pipeline]:
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=RANDOM_STATE),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }
    return {
        name: Pipeline(steps=[("preprocess", make_preprocessor()), ("model", model)])
        for name, model in models.items()
    }


def run_missing_value_strategy_experiment(df: pd.DataFrame) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    strategy_frames = [
        ("imputation_pipeline", df),
        ("complete_case_deletion", df.dropna(subset=FEATURES)),
    ]
    rows = []

    for strategy_order, (strategy, strategy_df) in enumerate(strategy_frames):
        X = strategy_df[FEATURES]
        y = strategy_df[TARGET]
        positive_count = int((y == 1).sum())
        negative_count = int((y == 0).sum())
        row_base = {
            "strategy_order": strategy_order,
            "strategy": strategy,
            "rows": int(len(strategy_df)),
            "negative_count": negative_count,
            "positive_count": positive_count,
            "positive_rate": float(positive_count / len(strategy_df)),
        }
        for name, pipeline in build_models().items():
            scores = cross_validate(pipeline, X, y, cv=cv, scoring={"roc_auc": "roc_auc"}, n_jobs=-1)
            values = scores["test_roc_auc"]
            rows.append(
                row_base
                | {
                    "model": name,
                    "roc_auc_mean": float(values.mean()),
                    "roc_auc_std": float(values.std()),
                }
            )

    experiment = (
        pd.DataFrame(rows)
        .sort_values(["strategy_order", "roc_auc_mean"], ascending=[True, False])
        .drop(columns="strategy_order")
        .reset_index(drop=True)
    )
    experiment.to_csv(REPORTS_DIR / "missing_value_strategy_experiment.csv", index=False)
    return experiment


def evaluate_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv_rows = []
    test_rows = []
    roc_payload = {}
    confusion_payload = {}

    for name, pipeline in models.items():
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        cv_row = {"model": name}
        for metric in scoring:
            values = scores[f"test_{metric}"]
            cv_row[f"{metric}_mean"] = float(values.mean())
            cv_row[f"{metric}_std"] = float(values.std())
        cv_rows.append(cv_row)

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_score = pipeline.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_score)
        roc_payload[name] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
        confusion_payload[name] = confusion_matrix(y_test, y_pred)

        test_rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
                "roc_auc": roc_auc_score(y_test, y_score),
            }
        )

    cv_results = pd.DataFrame(cv_rows).sort_values("roc_auc_mean", ascending=False)
    test_results = pd.DataFrame(test_rows).sort_values("roc_auc", ascending=False)
    cv_results.to_csv(REPORTS_DIR / "cross_validation_metrics.csv", index=False)
    test_results.to_csv(REPORTS_DIR / "test_metrics.csv", index=False)

    best_model_name = str(cv_results.iloc[0]["model"])
    best_pipeline = models[best_model_name].fit(X_train, y_train)
    rf_pipeline = models["Random Forest"].fit(X_train, y_train)
    perm = permutation_importance(
        rf_pipeline,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
    )
    feature_importance = (
        pd.DataFrame(
            {
                "feature": FEATURES,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    feature_importance.to_csv(REPORTS_DIR / "random_forest_permutation_importance.csv", index=False)

    model_context = {
        "best_model_by_cv_auc": best_model_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "best_pipeline": best_pipeline,
        "roc_payload": roc_payload,
        "confusion_payload": confusion_payload,
    }
    return cv_results, test_results, feature_importance, model_context
