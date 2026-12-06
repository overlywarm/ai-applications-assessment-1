import json
import logging
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attrition.config import PROJECT_ROOT
from attrition.data import clean, load_raw
from attrition.train import load_train_config, load_xy, split

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True
)
for noisy in ("mlflow", "alembic", "urllib3", "shap"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
monitor_logger = logging.getLogger("attrition.monitoring")

cfg = load_train_config()
SEED = cfg["data"]["random_state"]
OUT = PROJECT_ROOT / "reports"
FIG = PROJECT_ROOT / cfg["output"]["figures_dir"]
models_dir = PROJECT_ROOT / cfg["output"]["models_dir"]
sns.set_theme(style="whitegrid")


def age_band(age):
    """Decade bands, as in the fairness audit."""
    return pd.cut(
        age, bins=[17, 29, 39, 49, 60], labels=["18-29", "30-39", "40-49", "50-60"]
    ).astype(str)


# Load model and data
info = json.loads((models_dir / "best_model.json").read_text())
DROP = info["dropped_columns"]  # Gender, Age, MaritalStatus (fairness audit, option b)
with open(models_dir / "best_model.pkl", "rb") as f:  # our own artefact
    model = pickle.load(f)
X, y = load_xy(cfg)
X_train, X_test, y_train, y_test = split(X, y, cfg)  # same split as training
Xm_train, Xm_test = X_train.drop(columns=DROP), X_test.drop(columns=DROP)  # model inputs
cols = list(Xm_train.columns)
text_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(Xm_train[c])]
num_cols = [c for c in cols if c not in text_cols]
p_test = model.predict_proba(Xm_test)[:, 1]
p_all = model.predict_proba(X.drop(columns=DROP))[:, 1]
print(f"Flagged at 0.5 across the whole workforce: {int((p_all >= 0.5).sum())} of {len(X)}")
print(f"Model: {info['run_name']} ({len(cols)} input columns, excluding {', '.join(DROP)})")

# Global explanation: permutation importance on the test set.
perm = permutation_importance(
    model, Xm_test, y_test, n_repeats=5, random_state=SEED, scoring="roc_auc"
)
importance_df = pd.DataFrame(
    {
        "feature": cols,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }
).sort_values("importance_mean", ascending=False)
importance_df.to_csv(OUT / "feature_importance.csv", index=False)

# SHAP for every test employee (text columns are coded as integers for SHAP).
cats = {c: sorted(X[c].unique()) for c in text_cols}


def to_codes(frame):
    out = frame.copy()
    for c in text_cols:
        out[c] = out[c].map({v: i for i, v in enumerate(cats[c])}).astype(float)
    return out.astype(float)


def from_codes(arr):
    frame = pd.DataFrame(arr, columns=cols)
    for c in text_cols:
        frame[c] = frame[c].round().astype(int).map(dict(enumerate(cats[c])))
    for c in num_cols:
        frame[c] = frame[c].astype(Xm_train[c].dtype)
    return frame


def predict_leave(arr):
    return model.predict_proba(from_codes(arr))[:, 1]


explainer = shap.Explainer(
    predict_leave, to_codes(Xm_train.sample(n=100, random_state=SEED)), seed=SEED
)
shap_test = explainer(to_codes(Xm_test), silent=True)
sv = pd.DataFrame(shap_test.values, columns=cols, index=Xm_test.index)
base_value = float(np.mean(shap_test.base_values))
shap_global = sv.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")

top = importance_df.head(10)[::-1]
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#4f81bd")
ax.set_xlabel("Mean decrease in test ROC-AUC when the column is shuffled")
ax.set_title("Global feature importance (permutation importance)")
fig.tight_layout()
fig.savefig(FIG / "fig11_global_importance.png", dpi=200)
plt.close(fig)

print(importance_df.head(10))

# Proxy check: split the score gap between groups into one piece per column.
groupings = {
    "Age band": age_band(X_test["Age"]),
    "Marital status": X_test["MaritalStatus"],
    "Gender": X_test["Gender"],
}
rows = []
for gname, g in groupings.items():
    for level in sorted(g.unique()):
        m = (g == level).to_numpy()
        rows.append(
            {
                "grouping": gname,
                "group": level,
                "n": int(m.sum()),
                "mean_score": p_test[m].mean(),
                **{c: sv.loc[m, c].mean() for c in cols},
            }
        )
by_group = pd.DataFrame(rows)
by_group.to_csv(OUT / "shap_by_sensitive_group.csv", index=False)
# Which inputs explain the score gap between two groups (SHAP values add up to the score).
gap_rows = []
for gname, a, b in [
    ("Age band", "18-29", "50-60"),
    ("Marital status", "Single", "Married"),
    ("Gender", "Female", "Male"),
]:
    ga = by_group[(by_group.grouping == gname) & (by_group.group == a)].iloc[0]
    gb = by_group[(by_group.grouping == gname) & (by_group.group == b)].iloc[0]
    diff = (ga[cols] - gb[cols]).astype(float)
    total = ga["mean_score"] - gb["mean_score"]
    for f in diff.abs().sort_values(ascending=False).index[:4]:
        gap_rows.append(
            {
                "comparison": f"{a} vs {b}",
                "mean_score_first": round(ga["mean_score"], 3),
                "mean_score_second": round(gb["mean_score"], 3),
                "score_gap": round(total, 3),
                "feature": f,
                "contribution": round(diff[f], 3),
                "share_of_gap": round(diff[f] / total, 2),
            }
        )
gap_df = pd.DataFrame(gap_rows)
gap_df.to_csv(OUT / "shap_group_gap_contributions.csv", index=False)
print(gap_df)

top8 = list(shap_global.index[:8])
hm = by_group[by_group.grouping.isin(["Age band", "Marital status"])].set_index("group")[top8].T
lim = float(np.abs(hm.to_numpy()).max())
fig, ax = plt.subplots(figsize=(11, 5.8))
sns.heatmap(
    hm,
    annot=True,
    fmt="+.2f",
    cmap=sns.diverging_palette(250, 20, as_cmap=True),
    center=0,
    vmin=-lim,
    vmax=lim,
    linewidths=2,
    linecolor="white",
    cbar_kws={"label": "Mean SHAP contribution to the score"},
    ax=ax,
)
ax.axvline(4, color="#444", lw=1.5)
ax.set_xlabel("Age band (left) and marital status (right): NOT model inputs, shown for audit only")
ax.set_title(
    "Proxy check: how the top columns move the average score for each group (test set)", loc="left"
)
fig.tight_layout()
fig.savefig(FIG / "fig15_shap_by_group.png", dpi=200)
plt.close(fig)

# Choose employees
pred_df = X_test.copy()  # keeps Age etc. for context only (not model inputs)
pred_df["actual"] = y_test
pred_df["score"] = p_test
cases = {
    # The lowest- and highest-scoring employees.
    "low_risk": ("Lowest score (low-risk case)", pred_df["score"].idxmin()),
    "high_risk": ("Highest score (high-risk case)", pred_df["score"].idxmax()),
}

# Local explanations
RAISED, HIGH = 0.50, 0.70  # illustrative reviewer bands


def band(s):
    return "High" if s >= HIGH else "Raised" if s >= RAISED else "Not flagged"


fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, (case, (title, idx)) in zip(axes, cases.items()):
    tab = pd.DataFrame(
        {
            "feature": cols,
            "case_value": Xm_test.loc[idx, cols].to_numpy(),
            "shap_value": sv.loc[idx].to_numpy(),
        }
    )
    tab = tab.reindex(tab["shap_value"].abs().sort_values(ascending=False).index).head(8)
    tab.to_csv(OUT / f"local_explanation_{case}.csv", index=False)
    r = pred_df.loc[idx]
    outcome = "left" if r.actual == 1 else "stayed"
    print(f"{case}: test row {idx}, score {r.score:.3f} ({band(r.score)}), actually {outcome}")
    t = tab[::-1]
    ax.barh(
        [f"{f} = {v}" for f, v in zip(t.feature, t.case_value)],
        t.shap_value,
        color=["#c0504d" if s > 0 else "#4f81bd" for s in t.shap_value],
    )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(
        f"{title}\nscore {r.score:.2f} ({band(r.score)}), actually {outcome}", fontsize=10.5
    )
    ax.set_xlabel("SHAP contribution to the score\n(red raises it, blue lowers it)")
fig.suptitle(
    "Local explanations: why did the model give these two employees their score?", fontsize=13
)
fig.tight_layout()
fig.savefig(FIG / "fig12_local_explanations.png", dpi=200)
plt.close(fig)
print(f"SHAP base value (average score over the background): {base_value:.3f}")

# Main reasons for every flagged test employee, as a fixed sentence.
reason_rows = []
for idx in pred_df.index[pred_df["score"] >= RAISED]:
    contributions = sv.loc[idx].sort_values()
    higher = []
    for feature in contributions.index[::-1][:3]:
        if contributions[feature] > 0:
            higher.append(f"{feature} = {Xm_test.loc[idx, feature]}")
    lower = []
    for feature in contributions.index[:3]:
        if contributions[feature] < 0:
            lower.append(f"{feature} = {Xm_test.loc[idx, feature]}")
    risk_band = band(pred_df.loc[idx, "score"])
    note = (
        f"Risk band: {risk_band}. Main reasons the risk is higher: {'; '.join(higher) or 'none'}. "
        f"Main reasons the risk is lower: {'; '.join(lower) or 'none'}."
    )
    reason_rows.append({"row_index": idx, "risk_band": risk_band, "note": note})
flag_reasons = pd.DataFrame(reason_rows)
flag_reasons.to_csv(OUT / "flag_reasons.csv", index=False)
print(f"Reasons written for {len(flag_reasons)} flagged test employees")

# Register with MLflow
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

db = PROJECT_ROOT / "logs" / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{db}")
mlflow.set_registry_uri(f"sqlite:///{db}")
exp_name = "attrition-model-factory"
if mlflow.get_experiment_by_name(exp_name) is None:
    mlflow.create_experiment(
        exp_name, artifact_location=(PROJECT_ROOT / "logs" / "mlartifacts").as_uri()
    )
mlflow.set_experiment(exp_name)
registered_model_name = "EmployeeAttritionModel"
log = (
    pd.read_csv(PROJECT_ROOT / cfg["output"]["log_file"])
    .drop_duplicates("run_name", keep="last")
    .set_index("run_name")
)
sel = log.loc[info["run_name"]]

# An import/registration run for the existing trained artefact, not a new training run.
with mlflow.start_run(run_name="register_selected_model") as run:
    mlflow.log_params(
        {
            "source_run": info["run_name"],
            "model_path": "models/best_model.pkl",
            "target": "Attrition",
            "dropped_columns": ",".join(DROP),
            "C": model.named_steps["classifier"].C,
            "class_weight": "balanced",
            "default_threshold": info["default_threshold"],
            "oof_f1_threshold": info["oof_f1_threshold"],
        }
    )
    mlflow.log_metrics(
        {
            k: float(sel[k])
            for k in [
                "cv_pr_auc_mean",
                "cv_roc_auc_mean",
                "test_pr_auc",
                "test_roc_auc",
                "test_recall",
                "test_precision",
            ]
        }
    )
    for p in [
        "reports/feature_importance.csv",
        "reports/shap_by_sensitive_group.csv",
        "docs/fairness_audit.md",
    ]:
        mlflow.log_artifact(str(PROJECT_ROOT / p))
    # skops serialisation (safer to load than pickle)
    mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        serialization_format="skops",
        skops_trusted_types=["numpy.dtype"],
    )
    run_id = run.info.run_id
registered = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=registered_model_name)
client = MlflowClient()
client.set_registered_model_alias(registered_model_name, "challenger", registered.version)
version_tags = {
    "validation_status": "pending",
    "fairness_audit": "option_b_conditions_apply",
    "sensitive_inputs": "none (Gender, Age, MaritalStatus removed)",
    "known_weakness": "misses most leavers aged 50+",
    "scores_calibrated": "no",
}
for k, v in version_tags.items():
    client.set_model_version_tag(registered_model_name, registered.version, k, v)
print("Run ID:", run_id)
print("Registered version:", registered.version)

# Simulate future data by shifting a few features.
df = clean(load_raw())
future_df = df.sample(n=min(10000, len(df)), random_state=7).copy()
rng = np.random.default_rng(42)
flip = (future_df["OverTime"] == "No") & (rng.binomial(1, 0.20, len(future_df)) == 1)
future_df.loc[flip, "OverTime"] = "Yes"  # heavier workloads
future_df["DistanceFromHome"] = (
    (future_df["DistanceFromHome"] * rng.normal(1.30, 0.15, len(future_df))).round().clip(lower=1)
)
bump = rng.binomial(1, 0.60, len(future_df))  # promotion freeze
future_df["YearsSinceLastPromotion"] = np.minimum(
    future_df["YearsSinceLastPromotion"] + bump, future_df["YearsAtCompany"]
)
drop1 = rng.binomial(1, 0.30, len(future_df))  # falling job satisfaction
future_df["JobSatisfaction"] = (future_df["JobSatisfaction"] - drop1).clip(lower=1)
future_df["MonthlyIncome"] = (
    future_df["MonthlyIncome"] * rng.normal(1.03, 0.02, len(future_df))
).round()  # routine pay award
future_df.to_csv(OUT / "simulated_future_data.csv", index=False)
changes = pd.DataFrame(
    {
        "simulated change": [
            "20% of 'No' become 'Yes'",
            "x Normal(1.30, 0.15): office move",
            "+1 year for 60% (promotion freeze)",
            "-1 point for 30%",
            "x Normal(1.03, 0.02): pay award",
        ],
        "reference": [
            f"{(df.OverTime == 'Yes').mean():.1%} Yes",
            f"mean {df.DistanceFromHome.mean():.2f}",
            f"mean {df.YearsSinceLastPromotion.mean():.2f}",
            f"mean {df.JobSatisfaction.mean():.2f}",
            f"mean {df.MonthlyIncome.mean():,.0f}",
        ],
        "future": [
            f"{(future_df.OverTime == 'Yes').mean():.1%} Yes",
            f"mean {future_df.DistanceFromHome.mean():.2f}",
            f"mean {future_df.YearsSinceLastPromotion.mean():.2f}",
            f"mean {future_df.JobSatisfaction.mean():.2f}",
            f"mean {future_df.MonthlyIncome.mean():,.0f}",
        ],
    },
    index=[
        "OverTime",
        "DistanceFromHome",
        "YearsSinceLastPromotion",
        "JobSatisfaction",
        "MonthlyIncome",
    ],
)
print(changes)

# Drift comparison
THRESHOLD = 0.10


def drift_report(reference, current, threshold=THRESHOLD):
    """KS statistic for numeric columns; largest change in category share for text columns."""
    rows = []
    for feat in reference.columns:
        ref, cur = reference[feat].dropna(), current[feat].dropna()
        if pd.api.types.is_numeric_dtype(ref):
            stat, p_value = ks_2samp(ref, cur)
            method, note = "KS", ""
        else:
            counts = pd.concat(
                [ref.value_counts(), cur.value_counts()], axis=1, keys=["ref", "cur"]
            ).fillna(0)
            diff = counts["cur"] / counts["cur"].sum() - counts["ref"] / counts["ref"].sum()
            stat, p_value = float(diff.abs().max()), float(chi2_contingency(counts.to_numpy())[1])
            method, note = (
                "share change + chi-squared",
                f"biggest change: {diff.abs().idxmax()} {diff[diff.abs().idxmax()]:+.1%}",
            )
        rows.append(
            {
                "feature": feat,
                "method": method,
                "statistic": float(stat),
                "p_value": float(p_value),
                "drift_detected": bool(stat >= threshold),
                "model_input": feat not in DROP,
                "note": note,
            }
        )
    return pd.DataFrame(rows).sort_values("statistic", ascending=False)


feat_cols = [c for c in df.columns if c != "Attrition"]
drift_df = drift_report(df[feat_cols], future_df[feat_cols])
drift_df.to_csv(OUT / "drift_report.csv", index=False)

print(drift_df.head(8))

# Visualise drift
st = drift_df.set_index("feature").statistic
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
ax = axes[0, 0]
shares = pd.DataFrame(
    {
        "Reference": df.OverTime.value_counts(normalize=True),
        "Simulated future": future_df.OverTime.value_counts(normalize=True),
    }
).loc[["No", "Yes"]]
shares.plot.bar(ax=ax, rot=0, alpha=0.8)
ax.set_title(
    f"OverTime (share change {st['OverTime']:.2f}{', drift' if st['OverTime'] >= THRESHOLD else ''})"
)
ax.set_ylabel("Share of employees")
for ax, feat in zip(
    [axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]],
    ["YearsSinceLastPromotion", "DistanceFromHome", "JobSatisfaction", "MonthlyIncome"],
):
    lo, hi = pd.concat([df[feat], future_df[feat]]).quantile([0.01, 0.99])
    bins = (
        np.arange(lo - 0.5, hi + 1.5)
        if feat in ("JobSatisfaction", "YearsSinceLastPromotion")
        else np.linspace(lo, hi, 30)
    )
    ax.hist(df[feat].clip(lo, hi), bins=bins, alpha=0.5, label="Reference")
    ax.hist(future_df[feat].clip(lo, hi), bins=bins, alpha=0.5, label="Simulated future")
    ax.set_title(
        f"{feat} (KS {st[feat]:.2f}{', drift' if st[feat] >= THRESHOLD else ', within threshold'})"
    )
    ax.set_ylabel("Employees")
axes[0, 1].legend(fontsize=9)
axes[1, 2].axis("off")
fig.suptitle("Reference vs simulated future for the shifted columns", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "fig13_drift_distributions.png", dpi=200)
plt.close(fig)

# Only the columns that changed are drawn; the rest have a statistic of exactly 0.
fig, ax = plt.subplots(figsize=(9.5, 4))
d = drift_df[drift_df["statistic"] > 0].sort_values("statistic")
n_unchanged = int((drift_df["statistic"] == 0).sum())
ax.barh(
    d["feature"], d["statistic"], color=["#c0504d" if x else "#9aa5b1" for x in d.drift_detected]
)
ax.axvline(THRESHOLD, color="black", ls="--", lw=1, label=f"Threshold {THRESHOLD}")
ax.set_xlabel(
    "Drift statistic (KS for numbers; largest share change for text columns)\n"
    f"The other {n_unchanged} columns were unchanged (statistic 0) and are not shown"
)
ax.set_title("Drift report: simulated future vs reference (red = drift detected)")
ax.legend(loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "fig14_drift_report.png", dpi=200)
plt.close(fig)

# Retraining is requested when at least 2 model input columns drift.
TRIGGER_MIN_DRIFTED = 2
drifted = drift_df[drift_df.drift_detected & drift_df.model_input]
retraining_recommended = len(drifted) >= TRIGGER_MIN_DRIFTED
reason = (
    f"{len(drifted)} model input columns exceeded the drift threshold of {THRESHOLD} "
    f"({', '.join(drifted.feature) or 'none'}). The trigger requires at least {TRIGGER_MIN_DRIFTED}."
)
if retraining_recommended:
    monitor_logger.warning(
        "RETRAINING_REQUIRED | drifted_features=%s | %s", ",".join(drifted.feature), reason
    )
else:
    monitor_logger.info("NO_RETRAINING_REQUIRED | %s", reason)
decision = {
    "result": "RETRAINING_REQUIRED" if retraining_recommended else "NO_RETRAINING_REQUIRED",
    "drifted_features": drifted.feature.tolist(),
    "threshold": THRESHOLD,
    "trigger_min_drifted": TRIGGER_MIN_DRIFTED,
    "reason": reason,
    "labelled_data_ready": False,
    "next_step": "Investigate the drifted columns with HR. Retraining waits for labelled outcomes (who "
    "actually left); any retrained model is registered as a challenger and must pass "
    "evaluation, the fairness audit and human review before replacing the approved model.",
}
(OUT / "monitoring_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
print(decision["result"], "-", reason)
