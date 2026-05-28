# Heart Disease Prediction

本專案實作 `Final_Prject_Guidelines.pdf` 的 Topic 2: Heart Disease Classification。

## PDF 要求快照

- Dataset: UCI Heart Disease Cleveland，303 samples，13 features，binary classification。
- Five classifiers: Decision Tree、Random Forest、SVM with RBF kernel、KNN with `k=5`、Logistic Regression。
- Evaluation metrics: Accuracy、AUC-ROC、Precision、Recall、F1、5-fold cross-validation。
- Required visualizations: ROC curves、confusion matrix、feature importance，並包含 EDA 圖表。
- Report format: PDF 原始要求是 PowerPoint `.pptx`，10 至 30 slides，供 20 至 30 分鐘課堂簡報使用；目前先使用 Markdown report 審閱內容與圖表，待內容確認後再重新設計 PPTX。
- Report structure: Problem Definition & Dataset Overview、Exploratory Data Analysis、Data Preprocessing、Algorithm Implementation & Tuning、Results Evaluation & Visualization、Conclusion & Business Insights。
- Final recommendations: 至少 3 點 actionable recommendations；內容只能作課程模型比較與資料分析，不得宣稱臨床診斷能力。

專案規則要求交付使用 Python script，不使用 Jupyter Notebook / `.ipynb`。

## Outputs

- Analysis command wrapper: `src/heart_disease_topic2.py`
- Analysis package: `src/heart_disease_prediction/`
- Processed dataset: `data/processed/heart_disease_cleveland_binary.csv`
- Metrics: `reports/cross_validation_metrics.csv`, `reports/test_metrics.csv`
- Feature importance: `reports/random_forest_permutation_importance.csv`
- Figures: `reports/figures/`
- Current review report: `reports/heart_disease_prediction_report.md`

## Reproduce

Code-first run:

```bash
conda run -n heart-disease-prediction python src/heart_disease_topic2.py
```

Markdown report generation:

```bash
conda run -n heart-disease-prediction python src/heart_disease_topic2.py --generate-report
```

## Code Organization

- `src/heart_disease_topic2.py`: stable CLI wrapper.
- `src/heart_disease_prediction/paths.py`: project paths and runtime cache setup.
- `src/heart_disease_prediction/data.py`: UCI file loading, target mapping, dataset summaries.
- `src/heart_disease_prediction/preprocessing.py`: leakage-safe `ColumnTransformer`.
- `src/heart_disease_prediction/models.py`: five required classifiers, cross-validation, holdout metrics, feature importance.
- `src/heart_disease_prediction/figures.py`: EDA, ROC, confusion matrix, metric, and recommendation figures.
- `src/heart_disease_prediction/report.py`: Markdown report generation.
- `src/heart_disease_prediction/workflow.py`: code-first workflow orchestration.
- `src/heart_disease_prediction/cli.py`: command-line arguments and console output.

## Dataset

Script 使用 UCI Heart Disease Cleveland dataset。Binary target 將原始 `target > 0` 視為 heart disease。

- Rows: 303
- Features: 13
- Best model by 5-fold CV AUC-ROC: Logistic Regression

本專案只用於 coursework model comparison，不得用作 clinical diagnostic system。
