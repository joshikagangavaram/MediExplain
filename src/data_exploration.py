from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart_disease.csv"
REPORTS_DIR = ROOT / "reports"
TARGET = "num"


def _format_table(frame: pd.DataFrame) -> str:
    return frame.to_string(index=True)


def run_eda(data_path: Path = DATA_PATH, reports_dir: Path = REPORTS_DIR) -> str:
    """Analyze the source CSV without changing, cleaning, or training on it."""
    data = pd.read_csv(data_path)
    if TARGET not in data.columns:
        raise ValueError(f"Expected original target column {TARGET!r} was not found.")
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    lines: list[str] = [
        "MediExplain — Exploratory Data Analysis",
        "=" * 46,
        f"Source: {data_path.relative_to(ROOT) if data_path.is_relative_to(ROOT) else data_path}",
        "No rows were dropped, no values were imputed, and the original target was not changed.",
        "No machine learning model was trained.",
        "",
        "A. DATASET OVERVIEW",
        "-" * 24,
        f"Shape: {data.shape[0]} rows × {data.shape[1]} columns",
        f"Columns: {', '.join(map(str, data.columns))}",
        "Data types:\n" + data.dtypes.to_string(),
        "\nFirst five records:\n" + data.head().to_string(index=False),
        "\nLast five records:\n" + data.tail().to_string(index=False),
        "",
        "B. DATA QUALITY",
        "-" * 20,
        "Missing values per column:\n" + data.isna().sum().to_string(),
        f"Duplicate records: {int(data.duplicated().sum())}",
        "Unique non-missing values per column:\n" + data.nunique(dropna=True).to_string(),
        "Distinct values (including missing) by column:",
    ]
    for column in data.columns:
        values = sorted(data[column].dropna().unique().tolist())
        lines.append(f"  {column}: {values}")

    # These are broad plausibility/domain checks, not medical judgments.
    domain_values = {
        "sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1},
        "restecg": {0, 1, 2}, "exang": {0, 1}, "slope": {1, 2, 3},
        "ca": {0, 1, 2, 3}, "thal": {3, 6, 7}, TARGET: {0, 1, 2, 3, 4},
    }
    lines.extend(["", "Domain checks (values outside the documented code set):"])
    for column, allowed in domain_values.items():
        if column in data:
            observed = set(data[column].dropna().unique().tolist())
            outside = sorted(observed - allowed)
            lines.append(f"  {column}: {outside if outside else 'none'}")

    # IQR flags are prompts to inspect, not proof of errors.
    numeric = data.select_dtypes(include="number")
    iqr_flags: dict[str, int] = {}
    for column in numeric.columns:
        series = numeric[column].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        iqr_flags[column] = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
    lines.append("Potential numerical outliers by the 1.5×IQR rule (review flags, not errors):\n" + pd.Series(iqr_flags).to_string())
    lines.append("Note: category labels are numeric codes. Missing `ca` and `thal` entries are shown as missing and kept as-is.")

    lines.extend([
        "", "C. STATISTICAL ANALYSIS", "-" * 25,
        "Numerical summary (mean, median, sample standard deviation, minimum, maximum):\n"
        + _format_table(numeric.agg(["mean", "median", "std", "min", "max"]).T),
        "\nNumerical distributions are saved as reports/numerical_distributions.png.",
        "",
        "D. VISUALISATIONS", "-" * 21,
        "Saved figures: target_class_distribution.png, age_distribution.png, cholesterol_distribution.png, resting_blood_pressure_distribution.png, correlation_heatmap.png, and feature_comparisons_by_target.png.",
        "Feature comparisons use age, cholesterol, resting blood pressure, and maximum heart rate (`thalach`) grouped by the original target code.",
        "",
        "E. TARGET ANALYSIS", "-" * 20,
        "The original target column is `num`, the dataset diagnosis label. UCI documents 0 as absence and values 1 through 4 as presence of heart disease. The values 1 through 4 are kept as supplied and are not described here as a severity ranking. The source column remains unchanged.",
        "For a later binary analysis, derive a separate column as: binary_target = (num >= 1).astype(int). This maps original 0 to 0 (no heart disease), and original values 1, 2, 3, or 4 to 1 (heart disease present). Keep `num` intact; this EDA does not create or save that derived column.",
        "Original target counts:\n" + data[TARGET].value_counts(dropna=False).sort_index().to_string(),
        "\nBeginner-friendly findings:\n" + (
            f"There are {len(data)} records and {data.shape[1]} columns. "
            f"{int((data[TARGET] == 0).sum())} records have target 0 and "
            f"{int((data[TARGET] >= 1).sum())} have target values 1?4. "
            f"The target is therefore unevenly split across these two groups. "
            f"The largest missing-value counts are ca ({int(data['ca'].isna().sum())}) "
            f"and thal ({int(data['thal'].isna().sum())}); no records were removed. "
            f"Cholesterol ranges from {data['chol'].min():g} to {data['chol'].max():g}; "
            "the high end is flagged for review by the IQR rule, which does not prove it is an error."
        ),
        "",
        "Beginner note: graphs and summary statistics describe this dataset. They do not diagnose a person or prove that a feature causes heart disease.",
    ])

    # Distribution panels for all numeric columns (codes are included as supplied).
    axes = numeric.hist(figsize=(15, 12), bins=20, edgecolor="white")
    plt.gcf().suptitle("Numerical feature distributions (including coded categories)", y=1.01)
    plt.gcf().tight_layout()
    plt.gcf().savefig(reports_dir / "numerical_distributions.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    plots = [
        (TARGET, "Target class distribution (original num values)", "Disease status code", "target_class_distribution.png", True),
        ("age", "Age distribution", "Age (years)", "age_distribution.png", False),
        ("chol", "Cholesterol distribution", "Cholesterol (mg/dl)", "cholesterol_distribution.png", False),
        ("trestbps", "Resting blood pressure distribution", "Resting blood pressure (mm Hg)", "resting_blood_pressure_distribution.png", False),
    ]
    for column, title, xlabel, filename, categorical in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        if categorical:
            order = sorted(data[column].dropna().unique())
            sns.countplot(data=data, x=column, order=order, ax=ax, color="steelblue")
            ax.set_ylabel("Number of records")
        else:
            sns.histplot(data=data, x=column, bins=20, kde=True, ax=ax, color="steelblue")
            ax.set_ylabel("Number of records")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        fig.tight_layout()
        fig.savefig(reports_dir / filename, dpi=150)
        plt.close(fig)

    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, cmap="vlag", center=0, annot=True, fmt=".2f", square=True, ax=ax)
    ax.set_title("Correlation heatmap (numeric columns)")
    fig.tight_layout()
    fig.savefig(reports_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    comparison_features = [c for c in ["age", "chol", "trestbps", "thalach"] if c in data]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, column in zip(axes.flat, comparison_features):
        sns.boxplot(data=data, x=TARGET, y=column, ax=ax, color="lightblue")
        ax.set_title(f"{column} by original target code")
        ax.set_xlabel("Original num code")
    fig.suptitle("Feature comparisons by target class", y=1.02)
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_comparisons_by_target.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = "\n".join(lines) + "\n"
    summary_path = reports_dir / "eda_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    return summary


def main() -> None:
    print(run_eda())


if __name__ == "__main__":
    main()
