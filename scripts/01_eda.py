import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attrition.config import PROJECT_ROOT, load_config
from attrition.data import clean, load_raw

config = load_config()
FIG = PROJECT_ROOT / config["output"]["figures_dir"]
FIG.mkdir(parents=True, exist_ok=True)
TARGET = config["data"]["target"]
OUT = PROJECT_ROOT / config["output"]["reports_dir"]
sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name: str) -> None:
    """Save a figure at report quality and close it."""
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("Saved figure:", name)


# 1. Overview
raw = load_raw(config)
n_rows, n_cols = raw.shape
num_cols = raw.select_dtypes("number").columns.tolist()
cat_cols = [c for c in raw.columns if c not in num_cols]
print(f"{n_rows} rows x {n_cols} columns ({len(num_cols)} numeric, {len(cat_cols)} text)")
print("Text columns:", ", ".join(cat_cols))

# 2. Data quality
print("Missing values:", int(raw.isna().sum().sum()))
print("Duplicate rows:", int(raw.duplicated().sum()))
print("EmployeeNumber unique:", raw["EmployeeNumber"].is_unique)
constant = [c for c in raw.columns if raw[c].nunique() == 1]
print("Constant columns (dropped):", ", ".join(constant))

# Outliers by the 1.5 x IQR rule on continuous columns (ordinal 1-4/1-5 scales excluded).
constant_numeric = [c for c in num_cols if raw[c].nunique() == 1]
ordinal = [c for c in num_cols if 1 < raw[c].nunique() <= 5]
continuous = [c for c in num_cols if c not in ordinal + constant_numeric + ["EmployeeNumber"]]
outlier_counts = {}
for c in continuous:
    q1, q3 = raw[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    n = int(((raw[c] < q1 - 1.5 * iqr) | (raw[c] > q3 + 1.5 * iqr)).sum())
    if n:
        outlier_counts[c] = n
print("Outliers (1.5 x IQR rule):", outlier_counts)
print("Ordinal scales stored as numbers:", ", ".join(ordinal))

df = clean(raw, config)

# 3. Target balance
counts = df[TARGET].value_counts().sort_index()
rate = df[TARGET].mean()
print(f"Stayed (0): {counts[0]}; Left (1): {counts[1]}; attrition rate {rate:.1%}")
# A model predicting 'stayed' for everyone would score this accuracy while finding no leavers.
print(f"Accuracy of always predicting 'stayed': {1 - rate:.1%}")

# 4. Attrition rate by category
cat_features = [
    "OverTime",
    "BusinessTravel",
    "Department",
    "JobRole",
    "MaritalStatus",
    "Gender",
    "EducationField",
]
rate_rows = []
for c in cat_features:
    g = df.groupby(c)[TARGET].agg(["mean", "size"]).sort_values("mean", ascending=False)
    for idx, (m, n) in g.iterrows():
        rate_rows.append({"feature": c, "value": str(idx), "rate": m, "n": int(n)})
rates = pd.DataFrame(rate_rows)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
for ax, c in zip(axes.flat, cat_features):
    sub = rates[rates.feature == c].sort_values("rate")
    ax.barh(sub["value"], sub["rate"] * 100, color="#4f81bd")
    ax.axvline(rate * 100, color="#c0504d", ls="--", lw=1)
    ax.set_title(c)
    ax.set_xlabel("Attrition rate (%)")
axes.flat[-1].axis("off")
axes.flat[-1].text(0.05, 0.5, f"Dashed line = overall\nattrition rate ({rate:.1%})", fontsize=11)
fig.suptitle("Attrition rate by categorical feature", fontsize=14)
save(fig, "fig02_attrition_by_category.png")

# 5. Numeric features and correlation with the target
numeric = df.select_dtypes("number").drop(columns=[TARGET])
corr_target = numeric.corrwith(df[TARGET]).sort_values()
corr = numeric.corr()
# Keep each pair once (upper triangle of the matrix), then keep the strong ones.
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
pairs = upper[upper.abs() >= 0.7].sort_values(ascending=False)
print("Highly correlated feature pairs (|r| >= 0.7):")
print(pairs)

# One table for the numeric columns: medians by outcome, correlation with leaving, outlier count.
numeric_summary = pd.DataFrame(
    {
        "median_stayed": df.groupby(TARGET)[numeric.columns].median().loc[0],
        "median_left": df.groupby(TARGET)[numeric.columns].median().loc[1],
        "correlation_with_leaving": corr_target,
        "outliers": pd.Series(outlier_counts),
    }
)
numeric_summary["outliers"] = numeric_summary["outliers"].fillna(0).astype(int)
numeric_summary.index.name = "feature"
numeric_summary.round(3).to_csv(OUT / "eda_numeric_summary.csv")
print(numeric_summary.round(3))

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    corr,
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    square=True,
    cbar_kws={"shrink": 0.7, "label": "Pearson r"},
    ax=ax,
)
ax.set_title("Correlation between numeric features")
save(fig, "fig04_correlation_heatmap.png")

# 7. Sensitive attributes (input to the fairness audit)
age_band = pd.cut(df["Age"], bins=[17, 29, 39, 49, 60], labels=["18-29", "30-39", "40-49", "50-60"])
# Gender and MaritalStatus are already in the table above; add the age bands.
g = df.groupby(age_band, observed=True)[TARGET].agg(["mean", "size"])
for idx, (m, n) in g.iterrows():
    rate_rows.append({"feature": "Age band", "value": str(idx), "rate": m, "n": int(n)})
print(f"Age range: {df['Age'].min()}-{df['Age'].max()}")

# Save tables
rates_out = pd.DataFrame(rate_rows)
rates_out["rate"] = rates_out["rate"].round(3)
rates_out.to_csv(OUT / "eda_attrition_rates.csv", index=False)
print(rates_out)
