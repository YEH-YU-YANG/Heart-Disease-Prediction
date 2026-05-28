from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pandas as pd

from heart_disease_prediction.paths import REPORTS_DIR


def _score(value: object) -> str:
    return f"{float(value):.3f}"


def _mean_std(row: pd.Series, metric: str) -> str:
    return f"{_score(row[f'{metric}_mean'])} +/- {_score(row[f'{metric}_std'])}"


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join([header, divider, body])


def _cv_table(cv_results: pd.DataFrame) -> str:
    rows = [
        [
            str(row["model"]),
            _mean_std(row, "accuracy"),
            _mean_std(row, "precision"),
            _mean_std(row, "recall"),
            _mean_std(row, "f1"),
            _mean_std(row, "roc_auc"),
        ]
        for _, row in cv_results.iterrows()
    ]
    return _markdown_table(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC-ROC"], rows)


def _holdout_table(test_results: pd.DataFrame) -> str:
    rows = [
        [
            str(row["model"]),
            _score(row["accuracy"]),
            _score(row["precision"]),
            _score(row["recall"]),
            _score(row["f1"]),
            _score(row["roc_auc"]),
        ]
        for _, row in test_results.iterrows()
    ]
    return _markdown_table(["Model", "Accuracy", "Precision", "Recall", "F1", "AUC-ROC"], rows)


def _importance_table(feature_importance: pd.DataFrame) -> str:
    rows = [
        [str(row["feature"]), _score(row["importance_mean"]), _score(row["importance_std"])]
        for _, row in feature_importance.head(10).iterrows()
    ]
    return _markdown_table(["Feature", "Mean AUC drop", "Std"], rows)


def _strategy_label(strategy: object) -> str:
    labels = {
        "imputation_pipeline": "Pipeline imputation",
        "complete_case_deletion": "Complete-case deletion",
    }
    return labels.get(str(strategy), str(strategy))


def _signed_score(value: object) -> str:
    return f"{float(value):+.3f}"


def _correlation_list(rows: pd.DataFrame, limit: int) -> str:
    return "、".join(
        f"`{row['feature']}` ({_signed_score(row['correlation'])})"
        for _, row in rows.head(limit).iterrows()
    )


def _feature_pair_list(rows: pd.DataFrame, limit: int) -> str:
    return "、".join(
        f"`{row['feature_a']}`-`{row['feature_b']}` ({_signed_score(row['correlation'])})"
        for _, row in rows.head(limit).iterrows()
    )


def _missing_value_experiment_table(missing_value_experiment: pd.DataFrame) -> str:
    rows = [
        [
            _strategy_label(row["strategy"]),
            str(int(row["rows"])),
            f"{float(row['positive_rate']):.1%}",
            str(row["model"]),
            f"{_score(row['roc_auc_mean'])} +/- {_score(row['roc_auc_std'])}",
        ]
        for _, row in missing_value_experiment.iterrows()
    ]
    return _markdown_table(["Strategy", "Rows", "Disease rate", "Model", "5-fold AUC-ROC"], rows)


def _glossary_table() -> str:
    rows = [
        [
            "Dataset",
            "資料集",
            "很多筆資料放在一起。這份作業的資料集就是 303 位 Cleveland 病患紀錄，每一筆都包含一些身體檢查或測試欄位。",
        ],
        [
            "Row / sample",
            "一筆資料",
            "表格中的一列。你可以把它想成一位病患的一份紀錄，不是整個資料集。",
        ],
        [
            "Feature",
            "模型拿來判斷的欄位",
            "例如 age、chol、thalach。模型不能憑空猜，它只能根據這些欄位找規律。",
        ],
        [
            "Target / label",
            "模型要猜的答案",
            "這份作業的答案是有沒有 heart disease。原始資料用 0 到 4 表示，這裡改成 0 代表 no disease，1 代表 disease。",
        ],
        [
            "Binary classification",
            "二選一分類",
            "答案只有兩類，例如 yes/no、disease/no disease。這份作業不是預測嚴重程度，而是先做有無疾病的二分類。",
        ],
        [
            "Classifier",
            "分類方法",
            "Decision Tree、Random Forest、SVM、KNN、Logistic Regression 都是分類方法。它們都是在學習如何把一筆病患資料分到兩類之一。",
        ],
        [
            "EDA",
            "先看資料長什麼樣子",
            "正式訓練模型前，先檢查類別比例、缺值、分布、相關性。目的不是下結論，而是避免後面模型比較建立在不清楚的資料上。",
        ],
        [
            "Preprocessing",
            "模型訓練前的資料整理",
            "包含補缺值、把類別欄位轉成模型可讀格式、把數值尺度調整到比較公平的範圍。",
        ],
        [
            "Missing value",
            "缺值",
            "某筆資料某個欄位沒有填。缺值不能直接丟給大多數模型，所以要先決定補值或刪除。",
        ],
        [
            "Imputation",
            "補缺值",
            "用合理規則補上缺掉的值。這份作業 numeric 欄位用中位數補，categorical 欄位用最常見的值補。",
        ],
        [
            "Scaling / normalization",
            "把數字調到可比較的尺度",
            "例如年齡和膽固醇數值範圍不同。SVM、KNN、Logistic Regression 會受尺度影響，所以要標準化。",
        ],
        [
            "One-hot encoding",
            "把類別轉成多個 0/1 欄位",
            "像胸痛類型不是一般連續數字，不能直接當成 1 比 4 小。One-hot encoding 會把類別拆成模型比較能理解的欄位。",
        ],
        [
            "Train/test split",
            "訓練資料和測試資料切開",
            "先拿一部分資料給模型學，另一部分先藏起來，最後用藏起來的資料檢查模型是否能處理沒看過的紀錄。",
        ],
        [
            "Cross-validation",
            "輪流切資料檢查穩不穩",
            "資料很小時，只切一次可能剛好運氣好或不好。5-fold cross-validation 會把資料分成 5 份，輪流用其中一份當驗證資料。",
        ],
        [
            "Fold",
            "交叉驗證中的其中一份資料",
            "5-fold 就是把資料切成 5 份，跑 5 次。每一次都有不同的一份當驗證資料。",
        ],
        [
            "Data leakage",
            "偷看到考題",
            "如果模型訓練前就用到測試資料的統計資訊，分數會看起來比較好但不可信。Pipeline 的目的之一就是避免這件事。",
        ],
        [
            "Threshold",
            "把機率切成 yes/no 的門檻",
            "模型常先輸出 disease 機率，例如 0.7。threshold 決定幾分以上算 disease，預設 0.5 不一定最適合醫療情境。",
        ],
        [
            "Overfitting",
            "背答案而不是學規律",
            "模型在訓練資料表現很好，但換資料就變差。小資料集特別容易發生，所以要限制模型複雜度並看 cross-validation。",
        ],
        [
            "Baseline",
            "拿來比較的基本做法",
            "不是說它很爛，而是先建立一個簡單可解釋的基準。Logistic Regression 在這份作業中就是很重要的 baseline。",
        ],
        [
            "Hyperparameter",
            "訓練前先設定的模型開關",
            "例如 Decision Tree 的 max_depth、KNN 的 k。它們不是模型自己學出來的，而是分析者先設定。",
        ],
        [
            "Correlation",
            "兩個欄位一起變動的程度",
            "如果一個欄位變大時另一個也常變大，可能是正相關；一個變大另一個常變小，可能是負相關。但相關不等於因果。",
        ],
        [
            "Heatmap",
            "用顏色表示數字大小的表格",
            "每個格子是一個數字，顏色幫你快速看哪些關係強。這份報告的 heatmap 是 correlation heatmap。",
        ],
        [
            "ROC curve",
            "看不同門檻下模型表現的曲線",
            "它不是只看一個 threshold，而是把很多 threshold 都看過。曲線越靠左上，通常代表模型排序能力越好。",
        ],
        [
            "AUC-ROC",
            "ROC 曲線下面積",
            "可以粗略想成模型把 disease 排在 no disease 前面的能力。越接近 1 越好，0.5 接近亂猜。",
        ],
        [
            "Confusion matrix",
            "把預測對錯拆開看的表格",
            "不只看總共對幾筆，而是看 no disease / disease 各自對錯多少，特別能看 false negative。",
        ],
        [
            "False positive",
            "沒病卻被預測有病",
            "可能造成不必要的追蹤檢查或焦慮。它不是完全沒成本。",
        ],
        [
            "False negative",
            "有病卻被預測沒病",
            "在醫療情境通常更需要小心，因為可能漏掉需要注意的病患。",
        ],
        [
            "Precision",
            "被模型說有病的人裡，有多少真的有病",
            "Precision 高，代表 false positive 較少。它回答的是：模型喊 disease 時有多可信。",
        ],
        [
            "Recall",
            "真的有病的人裡，有多少被抓到",
            "Recall 高，代表 false negative 較少。它回答的是：模型有沒有漏掉 disease cases。",
        ],
        [
            "F1",
            "Precision 和 Recall 的折衷分數",
            "當你同時在意 false positive 和 false negative 時，F1 可以當一個綜合參考。",
        ],
        [
            "Feature importance",
            "模型覺得哪些欄位比較重要",
            "它是在解釋模型行為，不是在證明醫學原因。不同模型的重要性算法也不一定相同。",
        ],
        [
            "External validation",
            "拿另一批外部資料再驗證",
            "如果只在 Cleveland dataset 表現好，不代表到別的醫院也好。真正應用前需要外部驗證。",
        ],
    ]
    return _markdown_table(["英文詞", "白話中文", "你可以怎麼理解"], rows)


def _metric_guide_table() -> str:
    rows = [
        [
            "Accuracy",
            "總共猜對幾成",
            "兩類數量差不多時可以參考；如果類別很不平衡，Accuracy 可能很容易騙人。",
        ],
        [
            "Precision",
            "模型說有病的人裡，有多少真的有病",
            "適合看 false positive 多不多。Precision 低代表模型常把 no disease 誤報成 disease。",
        ],
        [
            "Recall",
            "真的有病的人裡，有多少被模型抓到",
            "醫療題目通常很重視，因為 recall 低代表 false negative 多，可能漏掉 disease cases。",
        ],
        [
            "F1",
            "Precision 和 Recall 的折衷",
            "如果你不想只看 Precision 或只看 Recall，可以用 F1 看整體平衡。",
        ],
        [
            "AUC-ROC",
            "模型排序 disease 風險的能力",
            "它不依賴單一 threshold。這份報告用 cross-validation AUC-ROC 當主要排名依據。",
        ],
    ]
    return _markdown_table(["指標", "白話意思", "看它的原因"], rows)


def _figure_guide(filename: str, title: str, how_to_read: str, meaning: str, caution: str) -> str:
    return (
        f"![{title}](figures/{filename})\n\n"
        f"**怎麼看：** {dedent(how_to_read).strip()}\n\n"
        f"**這張圖代表什麼：** {dedent(meaning).strip()}\n\n"
        f"**不要過度解讀：** {dedent(caution).strip()}\n"
    )


def _clean_report(markdown: str) -> str:
    lines = []
    for line in markdown.strip().splitlines():
        lines.append(line[4:] if line.startswith("    ") else line)
    return "\n".join(lines).rstrip() + "\n"


def write_report_markdown(
    summary: dict[str, object],
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_context: dict[str, object],
    missing_value_experiment: pd.DataFrame,
    correlation_summaries: dict[str, pd.DataFrame],
) -> Path:
    best_cv = cv_results.iloc[0]
    best_test = test_results.iloc[0]
    top_features = feature_importance.head(5)
    missing_deletion = summary["missing_value_deletion_summary"]
    imputation_experiment = missing_value_experiment[
        missing_value_experiment["strategy"] == "imputation_pipeline"
    ]
    complete_case_experiment = missing_value_experiment[
        missing_value_experiment["strategy"] == "complete_case_deletion"
    ]
    best_imputation = imputation_experiment.iloc[0]
    best_complete_case = complete_case_experiment.iloc[0]
    target_correlations = correlation_summaries["target_correlations"]
    feature_pairs = correlation_summaries["feature_correlation_pairs"]
    positive_target_correlations = target_correlations[target_correlations["correlation"] > 0]
    negative_target_correlations = target_correlations[target_correlations["correlation"] < 0]
    rows = int(summary["rows"])
    positive_count = int(summary["positive_class_count"])
    negative_count = int(summary["negative_class_count"])
    positive_rate = positive_count / rows
    negative_rate = negative_count / rows
    missing_items = [
        f"`{feature}` {count} 筆"
        for feature, count in summary["missing_values"].items()
        if int(count) > 0
    ]
    missing_summary = "、".join(missing_items) if missing_items else "所有 input features 皆無缺值"
    top_feature_summary = "、".join(
        f"`{row['feature']}` ({_score(row['importance_mean'])})"
        for _, row in top_features.iterrows()
    )
    positive_correlation_summary = _correlation_list(positive_target_correlations, 5)
    negative_correlation_summary = _correlation_list(negative_target_correlations, 3)
    pair_correlation_summary = _feature_pair_list(feature_pairs, 5)
    report = f"""
    # Heart Disease Prediction Markdown Report

    本報告對齊 `Final_Prject_Guidelines.pdf` 的 Topic 2: Heart Disease Classification。內容改用 Markdown 作為目前審閱版本，保留完整分析敘述、圖表與數值表；後續若要重做 PPTX，應以這份 Markdown 內容為基準再重新設計。

    **重要限制：** 這是課程用分類模型比較，不是 clinical diagnostic system。任何結果都只能解讀為資料分析與模型比較，不能宣稱可取代醫師判斷或直接用於臨床診斷。

    ## PDF 要求對齊總覽

    | PDF 要求 | 本報告位置 |
    | --- | --- |
    | Problem Definition & Dataset Overview | Section 1 |
    | Exploratory Data Analysis: distributions、missing values、class balance、correlation heatmap | Section 2 |
    | Data Preprocessing: missing values、outlier decision、feature engineering、normalization | Section 3 |
    | Algorithm Implementation & Tuning: five classifiers、principles、code walkthrough、hyperparameters | Section 4 |
    | Results Evaluation & Visualization: metrics、ROC、confusion matrix、comparison table | Section 5 |
    | Conclusion & Business Insights: findings、limitations、至少 3 點建議 | Section 6 |

    ## 先講白話：這份作業到底在做什麼

    你可以先把這份作業想成一個很普通的表格判斷問題：我們手上有 {rows} 筆病患資料，每一筆資料有 13 個欄位，例如年齡、胸痛類型、膽固醇、最大心率。每一筆資料最後也有一個答案：這位病患在資料中被標成 no disease 或 disease。

    模型做的事，就是看前面 13 個欄位，學習「什麼樣的資料比較像 disease，什麼樣的資料比較像 no disease」。這裡不是要做真正臨床診斷，而是比較五種課堂指定的分類方法，看看哪一種在這份資料上比較穩、比較會分辨兩類。

    報告裡保留英文詞，是因為 PDF、圖表和程式輸出都會用這些英文。但是你不需要先背英文，下面這張表先把最常卡住的詞翻成白話。

    ## 專有名詞白話表

    {_glossary_table()}

    ## 為什麼要照這個流程做

    這份報告不是先猜哪個模型最好，再挑圖來支持它。順序是先確認資料能不能被公平比較，再比較模型：

    1. **先看資料本身。** 也就是 EDA。這一步像是在考試前先檢查題目有沒有缺頁、答案比例是不是很偏。如果 class balance 很歪、缺值很多、或 feature 分布怪異，後面的模型分數可能只是資料問題造成的。
    2. **再固定資料整理方式。** 也就是 preprocessing。五個模型必須吃同一套資料處理流程，否則比較不公平，也容易發生 data leakage。Data leakage 可以想成模型偷看到考題，分數會變漂亮但不可信。
    3. **再用五個指定模型比較。** 這是 PDF 的核心要求，所以 Decision Tree、Random Forest、SVM、KNN、Logistic Regression 都要跑。它們都是分類方法，只是學習規律的方式不同。
    4. **最後用多種圖一起判斷。** Cross-validation 看穩定性，ROC 看模型排序能力，confusion matrix 看錯誤類型，feature importance 看模型依賴哪些欄位。每張圖回答的問題不同，所以不能只看一張圖就下結論。

    換句話說，圖表不是裝飾，而是用來回答「資料是否可信」、「比較是否公平」、「模型到底好在哪裡」、「哪些結論不能亂講」。

    ## 圖表閱讀總則

    - **Bar chart:** 長條圖。先看哪根比較長，長的代表數字比較大。如果旁邊有黑線，那通常是 error bar，表示這個數字有一些不確定性，不是完全固定。
    - **Distribution plot:** 分布圖。它不是看單一數字，而是看一群人的數值大概集中在哪裡。兩條曲線越分開，代表這個欄位越可能幫助區分兩類；重疊越多，代表單靠它不太夠。
    - **Heatmap:** 熱力圖。它其實是一張表格，只是用顏色代替數字。顏色越深代表關係越強；紅色和藍色通常代表方向相反。但 heatmap 只告訴你兩個欄位一起變動，不代表其中一個造成另一個。
    - **ROC curve:** ROC 曲線。模型常會先給一個風險分數，然後用 threshold 決定 disease/no disease。ROC 是把很多 threshold 都試過後畫出來的曲線。曲線越靠左上，代表模型在不同門檻下整體比較會分。
    - **Confusion matrix:** 混淆矩陣。它把預測結果拆成四種：真正沒病且猜沒病、沒病但猜有病、有病但猜沒病、有病且猜有病。medical context 特別要注意有病卻猜沒病，也就是 false negative。
    - **Feature importance:** 特徵重要性。它問的是「模型做判斷時比較依賴哪些欄位」。這只能說明模型怎麼運作，不能直接說明醫學原因。

    ## 模型分數怎麼看

    下面五個分數會一直出現。先讀這張表，再看後面的模型比較會比較不容易卡住。

    {_metric_guide_table()}

    ---

    ## 1. Problem Definition & Dataset Overview

    ### 問題定義

    本專案要做的是 binary classification，也就是二選一分類。白話來說，模型每次看到一筆病患資料，就要回答一個問題：「這筆資料比較像 no disease，還是比較像 disease？」

    模型不是看完整病歷，也不是看醫師判斷，它只看資料表中的 13 個欄位。這些欄位包含年齡、性別、胸痛類型、血壓、膽固醇、最大心率等。原始 `target` 欄位的定義是 `0` 代表 no disease，`1` 到 `4` 代表不同程度的 disease presence；本專案依照 Cleveland dataset 常見做法，將 `target > 0` 合併為 positive class，也就是 disease。

    這個設定適合比較不同分類器對同一份表格資料的表現，但不適合直接推出臨床結論。原因是資料量只有 {rows} 筆，而且 Cleveland subset 是經典教學資料集，不是現代臨床部署資料。

    {_figure_guide(
        "dataset_overview.png",
        "Dataset overview",
        "先看圖中每一列文字：Rows 是樣本數，Features 是模型可用欄位數，Target 是要預測的答案，Caution 是使用邊界。",
        f"這張圖把資料集大小、特徵數、target 定義與使用限制放在一起。最重要的訊息是：資料只有 {rows} 筆、13 個 features，因此模型比較應以 cross-validation 與保守解讀為主。",
        "它不是模型結果圖，不能從這張圖看出哪個模型比較好，也不能看出任何臨床診斷能力。"
    )}

    ### Dataset source、license 與 provenance

    這一段是在交代資料從哪裡來。報告不能只放模型分數，還要說明資料來源，因為資料來源會影響結果能不能被信任。Provenance 的意思就是「來源與來歷」；這裡要記錄本地使用的是哪個 UCI 檔案，以及資料集原始說明要求如何引用。

    - Dataset: UCI Heart Disease Cleveland dataset。
    - Local source files: `{summary["source_data"]}`、`{summary["source_metadata"]}`。
    - Rows: {rows}。
    - Features: {summary["feature_count"]}。
    - Target: binary `heart_disease`，由原始 `target > 0` 轉換而來。
    - Local UCI metadata 沒有提供現代明確 license 條款；報告與發表應引用 UCI 來源，並依 `heart-disease.names` 要求列出 principal investigators。

    ### Column definitions

    Column definitions 是欄位說明。你可以把它想成資料表的字典：每個欄位名字到底代表什麼。這很重要，因為模型只看到欄位和數字；讀報告的人需要知道這些數字大概對應到什麼身體檢查或臨床紀錄。

    | Feature group | Columns | Meaning |
    | --- | --- | --- |
    | Demographics | `age`, `sex` | 年齡與性別編碼 |
    | Chest pain / exercise response | `cp`, `exang`, `oldpeak`, `slope`, `thalach` | 胸痛類型、運動誘發心絞痛、ST depression、ST slope、最大心率 |
    | Resting / lab measurements | `trestbps`, `chol`, `fbs`, `restecg` | 靜息血壓、血清膽固醇、空腹血糖、靜息心電圖 |
    | Test-coded fields | `ca`, `thal` | fluoroscopy major vessels 數量與 thalassemia 類型編碼 |

    ---

    ## 2. Exploratory Data Analysis

    ### Class balance

    Class balance 是在看兩種答案的數量有沒有差太多。Negative class 指 no disease，positive class 指 disease。這份資料中 no disease 有 {negative_count} 筆，disease 有 {positive_count} 筆；比例約為 {negative_rate:.1%} vs {positive_rate:.1%}。

    為什麼要先看這個？如果資料裡 95% 都是 no disease，模型只要每次都猜 no disease，就能拿到很高 Accuracy，但那其實沒有真的學會抓 disease。這份資料兩類沒有嚴重失衡，所以 Accuracy 可以作為參考；但因為題目有醫療脈絡，仍然不能只看 Accuracy，也要看 Recall 和 AUC-ROC。

    {_figure_guide(
        "class_balance.png",
        "Class balance",
        "看兩個 bar 的高度：一個是 no disease，一個是 disease。高度越接近，代表兩類樣本數越接近。",
        "這張圖確認 no disease 與 disease 的樣本數接近，沒有需要額外做 extreme resampling 的狀況。後續使用 stratified train/test split 與 stratified 5-fold cross-validation，目的就是讓每個 split 都盡量維持這個 class ratio。",
        "Class balance 接近不代表模型一定準；它只代表 Accuracy 不會被單一大類別嚴重主導。"
    )}

    ### Missing values

    Missing values 是缺值，也就是某些欄位沒有資料。缺值集中在少數欄位：{missing_summary}。

    這裡不是只用直覺決定不刪資料，而是做一個 sensitivity experiment：比較目前的 **Pipeline imputation** 與 **Complete-case deletion**。Complete-case deletion 的意思是只要一筆資料有任何 input feature 缺值，就整列刪掉。

    實驗結果顯示，刪除缺值 rows 會把資料從 {missing_deletion["full_rows"]} 筆降到 {missing_deletion["complete_case_rows"]} 筆，總共刪除 {missing_deletion["dropped_rows"]} 筆；被刪掉的 rows 中 no disease 有 {missing_deletion["dropped_negative_count"]} 筆、disease 有 {missing_deletion["dropped_positive_count"]} 筆。完整資料的 disease rate 是 {missing_deletion["full_positive_rate"]:.1%}，刪除後 complete-case disease rate 是 {missing_deletion["complete_case_positive_rate"]:.1%}。

    模型表現上，Pipeline imputation 的最佳 5-fold CV AUC-ROC 是 {best_imputation["model"]} ({_score(best_imputation["roc_auc_mean"])} +/- {_score(best_imputation["roc_auc_std"])})；Complete-case deletion 的最佳 5-fold CV AUC-ROC 是 {best_complete_case["model"]} ({_score(best_complete_case["roc_auc_mean"])} +/- {_score(best_complete_case["roc_auc_std"])})。兩者差距不構成足夠理由去刪小資料集中的 rows，所以本報告保留所有 rows，並在 cross-validation fold 內做 imputation。

    所以這裡不刪資料，而是做 imputation，也就是補缺值。Numeric features 是像年齡、血壓這種數值欄位，使用 median，也就是中位數補值；categorical clinical codes 是像胸痛類型這種分類欄位，使用 most-frequent，也就是最常出現的類別補值。

    {_missing_value_experiment_table(missing_value_experiment)}

    {_figure_guide(
        "missing_values.png",
        "Missing values by feature",
        "橫軸是 feature 名稱，縱軸是缺值筆數。bar 越高，代表該欄位缺值越多。",
        "這張圖讓缺值處理決策可追溯。`ca` 與 `thal` 有少量缺值，其他欄位沒有缺值；這支持使用 fold 內 imputation，而不是刪除資料或在 cross-validation 前先偷看全資料統計量。",
        "它只顯示缺值數量，不解釋為什麼缺值，也不能證明缺值是隨機發生。"
    )}

    ### Numeric feature distributions

    Numeric features 是數值欄位，包含 `age`、`trestbps`、`chol`、`thalach`、`oldpeak`。這些欄位可以畫成分布圖，因為它們是連續或近似連續的數字。

    分布圖的用途是看 disease 和 no disease 兩群人的數值形狀是否不同。它不是在說「某個數字造成疾病」，而是在問：「這個欄位在兩群人之間有沒有長得不一樣？如果有，模型可能可以利用它做分類。」

    {_figure_guide(
        "feature_distributions.png",
        "Numeric feature distributions by class",
        "每個小圖是一個 numeric feature。看 disease 與 no disease 兩條分布曲線是否分開；重疊越多，代表單靠該 feature 越難分類。",
        "`thalach` 與 `oldpeak` 在 disease / no disease 之間有較明顯的分布差異，這表示它們可能提供分類訊號。`chol` 與 `trestbps` 的重疊較多，單獨使用時可能不夠有辨識力。由於這些是臨床量測，沒有外部規則時不應任意刪除 outliers。",
        "分布不同不等於因果關係，也不代表某個 feature 可以單獨診斷 heart disease。"
    )}

    ### Correlation heatmap

    Correlation 是相關性，意思是兩個欄位是否常常一起變動。Heatmap 是熱力圖，用顏色把很多 correlation 數字畫在同一張表上。

    這張圖用來快速檢查 feature 與 target、feature 與 feature 之間的線性關係。你可以把它當作 EDA 線索，但不能把它當作醫學因果證據。尤其 `cp`、`thal`、`slope` 等欄位是 encoded categorical values，也就是用數字代碼表示類別；這種數字大小不一定有真正的連續意義。

    從 target 欄位來看，與 disease label 正相關較明顯的 features 包含 {positive_correlation_summary}；負相關較明顯的是 {negative_correlation_summary}。這代表在這份資料中，exercise response 與 test-coded 欄位提供了比 `chol`、`fbs` 更明顯的分類線索。Feature 之間也有一些重疊訊號，例如 {pair_correlation_summary}，所以後面不能只靠單一欄位解釋模型，而要讓模型在一致 preprocessing 下共同比較。

    {_figure_guide(
        "correlation_heatmap.png",
        "Feature correlation heatmap",
        "橫軸與縱軸都是 features 或 target。每個格子是一對變數的 correlation：顏色越深代表關係越強，紅色和藍色代表方向不同，接近白色代表線性關係弱；對角線是自己和自己比較，可以忽略。",
        "這張圖能幫助找出可能與 target 相關的欄位，也能提醒哪些 features 可能重疊。具體來說，`thal`、`ca`、`exang`、`oldpeak`、`cp` 與 target 有較明顯正相關，`thalach` 與 target 有較明顯負相關；`chol` 和 `fbs` 的線性相關較弱，單靠它們通常不會是主要分類依據。",
        "Heatmap 只看線性相關，不代表因果。像 `cp`、`thal`、`slope` 是編碼類別，把它們當連續數字解讀會有風險。"
    )}

    ---

    ## 3. Data Preprocessing

    ### Pipeline design

    Preprocessing 是資料進模型前的整理。原始資料通常不能直接丟進模型，因為有缺值、類別欄位、不同量綱的數字。這份報告用 scikit-learn `Pipeline` 與 `ColumnTransformer` 統一處理，意思是所有模型都走同一套整理流程。

    這樣做有兩個目的。第一，五個模型比較才公平，因為它們吃到的資料處理方式相同。第二，降低 data leakage 風險。Data leakage 可以想成模型偷看到測試資料的資訊，分數會變得不真實。

    {_figure_guide(
        "preprocessing_pipeline.png",
        "Preprocessing pipeline",
        "由上到下看每一列：先 split，再處理缺值、類別編碼、數值標準化，最後用 leakage guard 確認這些步驟都在 Pipeline 裡。",
        "這張圖是整個資料處理契約：先做 stratified split，再在 pipeline 內完成 imputation、encoding、scaling 與 model fitting。重點是 preprocessing 不在 cross-validation 之前對全資料先 fit。",
        "它說明流程是否公平，不是模型表現結果；不能用它判斷哪個 classifier 比較好。"
    )}

    ### Missing values、outliers、feature engineering、normalization

    - Missing values: numeric 欄位用 median imputation；categorical clinical code 用 most-frequent imputation。
    - Outlier handling: 本次不做 automatic outlier removal。資料只有 {rows} 筆，且極端量測值可能有臨床意義；沒有 domain rule 時直接刪除會比保留更危險。
    - Feature engineering: 原始 `target` 被轉為 binary `heart_disease`；categorical clinical codes 經過 `OneHotEncoder(handle_unknown="ignore")`。
    - Normalization: numeric features 使用 `StandardScaler`，讓 SVM、KNN、Logistic Regression 不被不同量綱主導。
    - Split: holdout test size 為 20%，training rows {model_context["train_rows"]}，test rows {model_context["test_rows"]}，random seed {model_context["random_state"]}。

    ---

    ## 4. Algorithm Implementation & Tuning

    ### Five classifiers

    {_figure_guide(
        "algorithm_map.png",
        "Five classifiers compared",
        "看左邊模型家族，再看右邊一句話說明。每一列代表一種不同的學習假設：樹切分、森林投票、邊界分類、鄰近投票、線性機率模型。",
        "這張圖把五個 required classifiers 對應到它們的建模思路：tree、ensemble、margin、distance、linear baseline。報告比較的重點不是只找單一最高分，而是看不同 inductive bias 在同一份資料上的穩定性。",
        "它不是排名圖；模型名字出現在這裡只代表納入比較，不代表它表現較好。"
    )}

    | Model | Principle | Hyperparameter rationale |
    | --- | --- | --- |
    | Decision Tree | 用樹狀切分建立可解釋 baseline | `max_depth=4`，限制深度以降低小資料集 overfitting |
    | Random Forest | 多棵樹投票，降低單棵樹 variance | `n_estimators=300`、`min_samples_leaf=2`，提高穩定度 |
    | SVM (RBF) | 用 RBF kernel 建立非線性 decision boundary | `C=1.0`、`gamma="scale"`，作為保守標準 baseline |
    | KNN (`k=5`) | 以鄰近樣本投票分類 | `n_neighbors=5`，符合 PDF 指定 |
    | Logistic Regression | 線性 baseline，可解讀方向與權重 | `class_weight="balanced"`、`max_iter=2000`，避免 convergence 問題 |

    ### Code walkthrough

    - `src/heart_disease_prediction/data.py`: 讀取 UCI Cleveland raw file、轉換 binary target、輸出 dataset summary。
    - `src/heart_disease_prediction/preprocessing.py`: 定義 leakage-safe preprocessing。
    - `src/heart_disease_prediction/models.py`: 建立五個 required classifiers，執行 holdout metrics、ROC、confusion matrix payload、5-fold CV 與 permutation importance。
    - `src/heart_disease_prediction/figures.py`: 產生 EDA、ROC、confusion matrix、metric comparison、feature importance 圖。
    - `src/heart_disease_prediction/report.py`: 產生這份 Markdown report。

    ### Cross-validation analysis

    Cross-validation 是把資料輪流切開來檢查模型穩不穩。5-fold 的意思是把資料分成 5 份，跑 5 次；每次拿 4 份訓練，剩下 1 份驗證。最後把 5 次結果平均。

    這份報告把 5-fold cross-validation 當作主要模型排序依據，因為資料只有 303 筆。如果只切一次 train/test，結果很可能受抽樣運氣影響。所有模型都使用同一套 preprocessing、相同 scoring metrics 與同一個 random seed，所以比較基準一致。

    {_figure_guide(
        "cv_auc_comparison.png",
        "5-fold CV AUC comparison",
        "看 horizontal bar 的長度：越長代表平均 AUC-ROC 越高。黑色 error bar 代表 5 folds 之間的變動，越短代表結果越穩。",
        f"這張圖顯示 cross-validation AUC-ROC 排名。最佳模型是 {best_cv['model']}，平均 AUC-ROC 為 {_score(best_cv['roc_auc_mean'])}，標準差為 {_score(best_cv['roc_auc_std'])}。Random Forest 非常接近，表示非線性 ensemble 也有競爭力。",
        "AUC-ROC 是 ranking ability，不是固定 threshold 下的診斷正確率；資料小時也不能把 0.001 等級差距解讀成絕對優勢。"
    )}

    {_cv_table(cv_results)}

    ---

    ## 5. Results Evaluation & Visualization

    ### Holdout metric comparison

    Holdout test set 是一開始先留下來、不給模型訓練的一小部分資料。模型訓練完後，再用這批資料檢查它面對沒看過的資料時表現如何。

    這裡的數值不取代 cross-validation 排名，因為 holdout 只是一種切法，樣本也只有 {model_context["test_rows"]} 筆。不過它能補充說明 threshold-based metrics，也就是使用某個門檻後得到的 Precision、Recall 與 F1。

    {_figure_guide(
        "test_metric_comparison.png",
        "Holdout test metric comparison",
        "每個模型有多個 metric bars，縱軸是 0 到 1 的分數。不同顏色代表不同 metric；Accuracy、Precision、Recall、F1、AUC-ROC 回答的是不同問題，不能只挑最高的一根看。",
        f"這張圖比較五個模型在 holdout set 的 Accuracy、Precision、Recall、F1 與 AUC-ROC。最佳 holdout AUC-ROC 是 {best_test['model']} ({_score(best_test['roc_auc'])})；SVM 與 KNN 的 holdout accuracy 也很強，但整體推薦仍要以 cross-validation 穩定性為主。",
        "Holdout set 只有一次切分，結果比 cross-validation 更容易受抽樣影響；它是補充證據，不是唯一排名依據。"
    )}

    {_holdout_table(test_results)}

    ### ROC curves

    ROC curve 是在看「如果我把 disease 判定門檻調高或調低，模型表現會怎麼變」。模型常會先輸出一個 disease 機率或分數，threshold 決定幾分以上算 disease。

    ROC curve 比較的是不同 threshold 下的 true positive rate 與 false positive rate。True positive rate 可以理解成有病的人被抓到的比例；false positive rate 可以理解成沒病的人被誤報成有病的比例。醫療脈絡下 threshold 通常不能盲用 0.5，而要依照 false negative 與 false positive 的成本調整。

    {_figure_guide(
        "roc_curves.png",
        "ROC curves on holdout test set",
        "橫軸是 false positive rate，縱軸是 true positive rate。虛線接近隨機猜測；曲線越靠左上角越好，legend 裡的 AUC 越高代表整體排序能力越好。",
        "這張圖讓五個模型的 ranking ability 可以直接比較。曲線越接近左上角代表在多數 threshold 下能取得較好的 sensitivity/specificity tradeoff；Logistic Regression、SVM、Random Forest 與 KNN 都明顯優於 Decision Tree。",
        "ROC 不會自動告訴你該用哪個 threshold；medical screening 是否可接受仍要看 false negative 成本與外部驗證。"
    )}

    ### Confusion matrices

    Confusion matrix 是把模型的預測結果拆成四格看。它比單一分數更直覺，因為你可以看到模型到底錯在哪一類。

    四格的意思是：true negative 是沒病且猜沒病；false positive 是沒病卻猜有病；false negative 是有病卻猜沒病；true positive 是有病且猜有病。對 disease prediction 題目來說，false negative 通常需要特別小心，因為它代表可能漏掉 disease case；false positive 則可能造成不必要的追蹤檢查。

    {_figure_guide(
        "confusion_matrices.png",
        "Confusion matrices",
        "每個小矩陣是一個模型。縱軸是真實類別，橫軸是預測類別；對角線是預測正確，非對角線是錯誤。Disease 被預測成 No disease 就是 false negative。",
        "這張圖能看到每個模型實際錯在哪裡，而不是只看總分。若未來要設定 screening-oriented threshold，應優先檢查 false negative 數量是否可接受，再看 precision 是否仍能維持。",
        "這些錯誤數來自目前 holdout threshold 與小測試集；換 threshold 或換資料切分，矩陣可能改變。"
    )}

    ### Feature importance

    Feature importance 是在問：「模型做判斷時，最依賴哪些欄位？」這裡使用 Random Forest permutation importance。Permutation 的意思是把某個欄位的值打亂，讓它暫時失去原本資訊，再觀察模型分數下降多少。

    如果打亂某個 feature 後 AUC-ROC 掉很多，代表模型很依賴它。下降越多，該 feature 對目前 Random Forest 模型越重要。這不是醫學因果證明，也不能和 Logistic Regression coefficient 直接混為同一種證據。

    {_figure_guide(
        "feature_importance.png",
        "Random Forest permutation importance",
        "看每個 feature 的 bar 長度：把該欄位打亂後 AUC-ROC 掉越多，代表 Random Forest 越依賴它。Std 代表重複打亂時的重要性波動。",
        f"這張圖顯示目前 Random Forest workflow 最依賴的 features。前五名是 {top_feature_summary}。這些欄位能解釋模型行為，但仍需要外部資料與醫學專家驗證，不能直接當成臨床因果結論。",
        "Permutation importance 是模型行為解釋，不是醫學因果證明；也不能和 Logistic Regression coefficient 或 tree impurity importance 直接混成同一種證據。"
    )}

    {_importance_table(feature_importance)}

    ---

    ## 6. Conclusion & Business Insights

    ### Key findings

    - 5-fold CV AUC-ROC 最佳模型是 **{best_cv["model"]}**，平均 AUC-ROC 為 {_score(best_cv["roc_auc_mean"])}。
    - Random Forest 的 CV AUC-ROC 非常接近 Logistic Regression，代表非線性模型可作為第二參考模型。
    - Decision Tree 明顯落後，表示單棵淺樹雖然可解釋，但在這份資料上的 ranking ability 較弱。
    - Holdout 結果中，Logistic Regression 也有最高 AUC-ROC，但 holdout set 只有 {model_context["test_rows"]} 筆，不能單獨作為最終判斷。

    {_figure_guide(
        "recommendations.png",
        "Actionable recommendations",
        "把每一列當成一個落地原則看：模型使用邊界、風險檢查、治理、資料品質。這張圖是結論摘要，不是新的模型結果。",
        "這張圖把結論轉成可執行建議：模型只能作為 triage support 或課程比較工具；任何真實應用都需要外部驗證、資料品質追蹤與 domain review。",
        "這些是 coursework context 下的建議，不是臨床處置建議，也不能直接變成醫療流程。"
    )}

    ### Limitations

    - Dataset 很小，只有 {rows} 筆 Cleveland records。
    - 缺乏 external validation cohort，無法證明模型可泛化到其他醫院或族群。
    - 部分欄位是 encoded clinical categories，不應用一般連續變數方式過度解讀。
    - 本報告未做正式 hyperparameter search；目標是公平比較五個指定 classifiers 的穩定 baseline。
    - Feature importance 是 model-specific evidence，不是 causal medical evidence。

    ### Actionable recommendations

    1. **課程報告主模型使用 Logistic Regression。** 它在 5-fold CV AUC-ROC 排名第一，且比複雜模型更容易說明，是目前最穩健的 report baseline。
    2. **用 Random Forest 作為 secondary model review。** 它的 CV AUC-ROC 與 Logistic Regression 接近，且 permutation importance 能幫助說明哪些欄位影響模型。
    3. **不要盲用 default threshold。** 若使用情境偏 screening，應優先檢查 recall / false negatives；若 follow-up 成本高，則要同時看 precision。
    4. **保留完整 reproducibility trace。** 報告中的數字來自 `reports/cross_validation_metrics.csv`、`reports/test_metrics.csv` 與 `reports/random_forest_permutation_importance.csv`；圖表來自 `reports/figures/`。
    5. **任何真實部署前必須外部驗證。** 需要更大、更新、跨機構資料集，並由臨床專家定義 acceptable risk threshold。

    ## Reproducibility

    重新產生資料、CSV、圖表與 Markdown report：

    ```bash
    conda run -n heart-disease-prediction python src/heart_disease_topic2.py --generate-report
    ```

    主要輸出：

    - Markdown report: `reports/heart_disease_prediction_report.md`
    - Dataset summary: `reports/dataset_summary.json`
    - Cross-validation metrics: `reports/cross_validation_metrics.csv`
    - Holdout metrics: `reports/test_metrics.csv`
    - Missing-value strategy experiment: `reports/missing_value_strategy_experiment.csv`
    - Correlation summaries: `reports/target_correlations.csv`, `reports/feature_correlation_pairs.csv`
    - Feature importance: `reports/random_forest_permutation_importance.csv`
    - Figures: `reports/figures/`
    """
    report_path = REPORTS_DIR / "heart_disease_prediction_report.md"
    report_path.write_text(_clean_report(report), encoding="utf-8")
    return report_path
