"""
Group20 – Telco Customer Churn DataOps Prefect Flow

Extracted from the latest Jupyter notebook:
Group20_Telco_Customer_Churn_Prefect_Cloud_RunnerV2_API_Ready(1).ipynb

This module contains the scheduled Prefect flow and its tasks.
It does not start a local background runner when imported.

Expected repository layout:
    data/WA_Fn-UseC_-Telco-Customer-Churn.csv
    flows/telco_churn_flow.py
    outputs/                  (created automatically)

Deploy this flow through Prefect using:
    flows/telco_churn_flow.py:telco_churn_flow

Configure Prefect Cloud credentials in the deployment environment.
Do not hard-code API keys or tokens in this file.
"""

import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from prefect import flow, task, get_run_logger

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

@task(name="load-and-preprocess")
def prefect_preprocess_task():
    logger = get_run_logger()
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    data = pd.read_csv(DATA_PATH)
    data.columns = [c.strip() for c in data.columns]
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    missing_before = data.isna().sum().rename("missing_before").to_frame()
    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = data.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in numeric_cols:
        data[col] = data[col].fillna(data[col].median())
    for col in categorical_cols:
        if data[col].isna().any():
            modes = data[col].mode(dropna=True)
            data[col] = data[col].fillna(modes.iloc[0] if not modes.empty else "Unknown")
    data["ChurnFlag"] = data["Churn"].map({"Yes": 1, "No": 0})
    data["TenureGroup"] = pd.cut(data["tenure"], bins=[-1,12,24,48,72], labels=["0-12 months","13-24 months","25-48 months","49-72 months"])
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        std = data[col].std(ddof=0)
        data[col + "_scaled"] = (data[col] - data[col].mean()) / (std if std else 1)
    quality = missing_before.join(data.isna().sum().rename("missing_after"), how="outer").fillna(0).astype(int)
    BASE_DIR = Path(__file__).resolve().parent.parent
    OUTPUT_DIR = BASE_DIR / "outputs"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("BASE_DIR:", BASE_DIR)
    print("OUTPUT_DIR:", OUTPUT_DIR)
    print("OUTPUT_DIR exists:", OUTPUT_DIR.exists())

    data.to_csv(OUTPUT_DIR / "processed_telco_churn.csv", index=False)

    print("CSV created:", (OUTPUT_DIR / "processed_telco_churn.csv").exists())
    quality.to_csv(OUTPUT_DIR / "data_quality_report.csv")
    result = {"rows": int(len(data)), "columns": int(data.shape[1]), "missing_values_after": int(data.isna().sum().sum())}
    logger.info("Preprocessing completed: %s rows, %s columns", result["rows"], result["columns"])
    return result

@task(name="generate-eda-summary-and-artifacts")
def prefect_eda_task(prep_result):
    # Import the Prefect artifacts module in the task execution process.
    import prefect.artifacts as prefect_artifacts
    logger = get_run_logger()
    data = pd.read_csv(OUTPUT_DIR / "processed_telco_churn.csv")
    # Defensive compatibility: retain the original Churn label for EDA charts.
    if "Churn" not in data.columns and "ChurnFlag" in data.columns:
        data["Churn"] = data["ChurnFlag"].map({1: "Yes", 0: "No"})
    if "Churn" not in data.columns:
        raise KeyError("EDA requires 'Churn' or the derived 'ChurnFlag' column.")
    numeric = data.select_dtypes(include=np.number)
    corr = numeric.corr()
    corr.to_csv(OUTPUT_DIR / "numeric_correlation.csv")
    summary = {
        "project": "Group20 Telco Customer Churn", "status": "SUCCESS",
        "rows_processed": prep_result["rows"], "columns_processed": prep_result["columns"],
        "missing_values_after": prep_result["missing_values_after"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat()
    }
    (OUTPUT_DIR / "latest_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary_md = f"""# Group20 – Telco Customer Churn

## Pipeline execution summary

| Metric | Value |
|---|---:|
| Status | {summary['status']} |
| Rows processed | {summary['rows_processed']:,} |
| Columns processed | {summary['columns_processed']} |
| Missing values after preprocessing | {summary['missing_values_after']} |
| Execution time (UTC) | {summary['updated_at_utc']} |

EDA charts are saved locally. Only the pipeline summary and numeric correlation table are published as Prefect artifacts.
"""
    prefect_artifacts.create_markdown_artifact(markdown=summary_md, key="group20-telco-churn-summary", description="Telco churn pipeline execution summary")
    corr_table = corr.round(3).reset_index().rename(columns={"index": "Feature"})
    corr_table = corr_table.astype(object).where(pd.notna(corr_table), None)
    prefect_artifacts.create_table_artifact(table=corr_table.to_dict(orient="records"), key="group20-telco-churn-correlation", description="Numeric feature correlation matrix")

    # Save EDA charts locally; do not publish chart images as Prefect artifacts.
    def save_chart(fig, filename):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_DIR / filename, format="png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.countplot(data=data, x="Churn", ax=axes[0]); axes[0].set_title("Customer churn distribution")
    sns.histplot(data=data, x="tenure", hue="Churn", bins=25, kde=True, ax=axes[1]); axes[1].set_title("Tenure distribution by churn")
    fig.tight_layout(); save_chart(fig, "univariate_analysis.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.boxplot(data=data, x="Churn", y="MonthlyCharges", ax=axes[0]); axes[0].set_title("Monthly charges by churn")
    sns.countplot(data=data, x="Contract", hue="Churn", ax=axes[1]); axes[1].tick_params(axis="x", rotation=15); axes[1].set_title("Contract type vs churn")
    fig.tight_layout(); save_chart(fig, "bivariate_analysis.png")

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    ax.set_title("Numeric feature correlation"); fig.tight_layout(); save_chart(fig, "numeric_correlation_heatmap.png")

    # Categorical association heatmap (bias-corrected Cramér's V).
    categorical_cols = data.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != "customerID"]
    association = pd.DataFrame(index=categorical_cols, columns=categorical_cols, dtype=float)
    for c1 in categorical_cols:
        for c2 in categorical_cols:
            cross = pd.crosstab(data[c1], data[c2]); n = cross.to_numpy().sum()
            if n == 0 or min(cross.shape) < 2:
                association.loc[c1, c2] = np.nan; continue
            observed = cross.to_numpy()
            expected = observed.sum(axis=1, keepdims=True) @ observed.sum(axis=0, keepdims=True) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                chi2 = np.nansum((observed - expected) ** 2 / expected)
            phi2 = chi2 / n; r, k = observed.shape
            phi2_corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
            r_corr = r - ((r - 1) ** 2) / (n - 1); k_corr = k - ((k - 1) ** 2) / (n - 1)
            denom = min(k_corr - 1, r_corr - 1)
            association.loc[c1, c2] = np.sqrt(phi2_corr / denom) if denom > 0 else np.nan
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(association.astype(float), cmap="viridis", vmin=0, vmax=1, ax=ax)
    ax.set_title("Categorical association – Cramér's V"); fig.tight_layout()
    save_chart(fig, "categorical_association_heatmap.png")

    # Publish all four existing EDA chart files to Prefect Cloud
    import base64

    chart_files = [
        ("Customer churn and tenure distribution", "univariate_analysis.png"),
        ("Monthly charges and contract type vs churn", "bivariate_analysis.png"),
        ("Numeric feature correlation heatmap", "numeric_correlation_heatmap.png"),
        ("Categorical association heatmap", "categorical_association_heatmap.png"),
    ]

    chart_sections = ["# Group20 – Telco Customer Churn EDA Charts"]

    for title, filename in chart_files:
        image_path = OUTPUT_DIR / filename
        encoded_image = base64.b64encode(image_path.read_bytes()).decode("ascii")
        chart_sections.append(
            f"## {title}\n\n"
            f"![{title}](data:image/png;base64,{encoded_image})"
        )

    prefect_artifacts.create_markdown_artifact(
        markdown="\n\n".join(chart_sections),
        key="group20-telco-churn-eda-charts",
        description="Group20 Telco Customer Churn EDA visualisations"
    )

    logger.info("EDA charts saved locally; Prefect Cloud artifacts published: pipeline summary and numeric correlation table")
    return summary

@flow(name="group20-telco-churn-dataops", log_prints=True)
def telco_churn_flow():
    prep = prefect_preprocess_task()
    return prefect_eda_task(prep)
