import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attrition.config import PROJECT_ROOT
from attrition.train import build_pipeline, cv_folds, load_train_config, load_xy, split

cfg = load_train_config()
SEED = cfg["data"]["random_state"]
X, y = load_xy(cfg)
X_train, X_test, y_train, y_test = split(X, y, cfg)  # same split as training
models_dir = PROJECT_ROOT / cfg["output"]["models_dir"]
fig_dir = PROJECT_ROOT / cfg["output"]["figures_dir"]
SENS = cfg["sensitive_variant"]["drop"]  # Gender, Age, MaritalStatus
# Audit the best full-feature model and the same model without the sensitive inputs.
AUDITED = "logistic_regression_tuned"
MITIGATED = f"{AUDITED}_{cfg['sensitive_variant']['name']}"
log = (
    pd.read_csv(PROJECT_ROOT / cfg["output"]["log_file"])
    .drop_duplicates("run_name", keep="last")
    .set_index("run_name")
)
t_oof = float(log.loc[AUDITED, "oof_threshold"])
t_oof_mitigated = float(log.loc[MITIGATED, "oof_threshold"])
info = {"run_name": AUDITED}
THRESHOLDS = {"0.5 (default)": 0.5, f"{t_oof:g} (max F1, out-of-fold)": t_oof}


def load(name):
    with open(models_dir / f"{name}.pkl", "rb") as f:  # our own artefacts only
        return pickle.load(f)


best = load(AUDITED)
no_sens = load(MITIGATED)
prob_all = best.predict_proba(X_test)[:, 1]
prob_ns = no_sens.predict_proba(X_test.drop(columns=SENS))[:, 1]


# Age bands by decade, matching the EDA.
def age_band(a):
    return pd.cut(a, bins=[17, 29, 39, 49, 60], labels=["18-29", "30-39", "40-49", "50-60"]).astype(
        str
    )


GROUPINGS = {
    "Gender": X_test["Gender"],
    "Age band": age_band(X_test["Age"]),
    "MaritalStatus": X_test["MaritalStatus"],
}


def rates(yt, pred):
    """Fairness-relevant rates for one group."""
    tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    return {
        "flag_rate": pred.mean(),  # demographic parity quantity
        "recall": tp / (tp + fn) if tp + fn else np.nan,  # true positive rate (equal opportunity)
        "fnr": fn / (fn + tp) if fn + tp else np.nan,  # leavers missed
        "fpr": fp / (fp + tn) if fp + tn else np.nan,  # stayers wrongly flagged
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def group_table(prob, threshold, groups):
    """Per-group metrics on the test set."""
    yt = y_test.to_numpy()
    pred = (prob >= threshold).astype(int)
    rows = []
    for g in sorted(pd.unique(groups)):
        m = np.asarray(groups == g)
        rows.append(
            {
                "group": g,
                "n": int(m.sum()),
                "leavers": int(yt[m].sum()),
                "leave_rate": yt[m].mean(),
                **rates(yt[m], pred[m]),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def gaps(t):
    """Max minus min across groups."""
    return {k: float(t[k].max() - t[k].min()) for k in ["flag_rate", "recall", "fpr"]}


OUT = PROJECT_ROOT / "reports"
print(f"Model audited: {AUDITED} (all features). Compared with: {MITIGATED}.")
print(f"Test set: {len(y_test)} employees, {int(y_test.sum())} leavers.")

# 1. group metrics at both thresholds
all_tables = {}
metric_rows = []
gap_rows = []
for tname, t in THRESHOLDS.items():
    for gname, groups in GROUPINGS.items():
        tab = group_table(prob_all, t, groups)
        all_tables[(tname, gname)] = tab
        metric_rows.append(
            tab.reset_index().assign(model="with sensitive inputs", threshold=t, grouping=gname)
        )
        gap_rows.append(
            {"model": "with sensitive inputs", "threshold": t, "grouping": gname, **gaps(tab)}
        )

# 2. with vs without sensitive attributes
compare = {}
for gname in ["Gender", "Age band", "MaritalStatus"]:
    tab_wo = group_table(prob_ns, 0.5, GROUPINGS[gname])
    g_with = gaps(group_table(prob_all, 0.5, GROUPINGS[gname]))
    g_wo = gaps(tab_wo)
    compare[gname] = (g_with, g_wo)
    metric_rows.append(
        tab_wo.reset_index().assign(model="without sensitive inputs", threshold=0.5, grouping=gname)
    )
    gap_rows.append(
        {"model": "without sensitive inputs", "threshold": 0.5, "grouping": gname, **g_wo}
    )
    # The same model at its alternative threshold (max F1 on out-of-fold training predictions).
    tab_alt = group_table(prob_ns, t_oof_mitigated, GROUPINGS[gname])
    metric_rows.append(
        tab_alt.reset_index().assign(
            model="without sensitive inputs", threshold=t_oof_mitigated, grouping=gname
        )
    )
    gap_rows.append(
        {
            "model": "without sensitive inputs",
            "threshold": t_oof_mitigated,
            "grouping": gname,
            **gaps(tab_alt),
        }
    )

first_cols = ["model", "threshold", "grouping", "group"]
group_metrics = pd.concat(metric_rows, ignore_index=True)
group_metrics = group_metrics[
    first_cols + [c for c in group_metrics.columns if c not in first_cols]
]
group_metrics.round(3).to_csv(OUT / "fairness_group_metrics.csv", index=False)
gap_table = pd.DataFrame(gap_rows).rename(
    columns={"flag_rate": "flag_rate_gap", "recall": "recall_gap", "fpr": "fpr_gap"}
)
gap_table.round(3).to_csv(OUT / "fairness_gaps.csv", index=False)
print(gap_table.round(3))

# Proxy check: how well the other features predict each sensitive attribute.
X_ns_train = X_train.drop(columns=SENS)
proxy_targets = {
    "Age 18-29 vs older": (X_train["Age"] < 30).astype(int),
    "Age under 35 vs 35+": (X_train["Age"] < 35).astype(int),
    "Gender (male vs female)": (X_train["Gender"] == "Male").astype(int),
    "Single vs married/divorced": (X_train["MaritalStatus"] == "Single").astype(int),
}
proxy_auc = {}
for name, target in proxy_targets.items():
    pipe = build_pipeline("logistic_regression", {"max_iter": 1000}, X_ns_train, cfg)
    proxy_auc[name] = cross_val_score(
        pipe, X_ns_train, target, cv=cv_folds(cfg), scoring="roc_auc"
    ).mean()
proxy = pd.DataFrame(
    {
        "sensitive_attribute": list(proxy_auc),
        "cv_roc_auc_from_other_features": list(proxy_auc.values()),
    }
)
proxy.round(3).to_csv(OUT / "fairness_proxy_check.csv", index=False)
print(proxy.round(3))
corr = (
    X_train.select_dtypes("number")
    .drop(columns=["Age"])
    .corrwith(X_train["Age"])
    .sort_values(ascending=False)
)
print("Strongest correlations with Age (training set):")
print(corr.head(5).round(2))
mar_stock = pd.crosstab(X_train["MaritalStatus"], X_train["StockOptionLevel"], normalize="index")
print("Share of employees with StockOptionLevel 0, by MaritalStatus (training set):")
print(mar_stock[0].round(2))

# Group thresholds by age band, chosen on out-of-fold training predictions.
oof = cross_val_predict(
    build_pipeline(
        "logistic_regression", best.named_steps["classifier"].get_params(), X_train, cfg
    ),
    X_train,
    y_train,
    cv=cv_folds(cfg),
    method="predict_proba",
)[:, 1]
target_recall = ((oof >= 0.5) & (y_train == 1)).sum() / y_train.sum()
band_train = age_band(X_train["Age"])
group_t = {}
for b in sorted(band_train.unique()):
    m = (band_train == b).to_numpy() & (y_train == 1).to_numpy()
    # threshold = the (1 - target recall) quantile of this band's leaver scores
    group_t[b] = float(np.round(np.quantile(oof[m], 1 - target_recall), 3))
band_test = GROUPINGS["Age band"]
t_vec = band_test.map(group_t).to_numpy()
pred_mit = (prob_all >= t_vec).astype(int)
yt = y_test.to_numpy()
before = all_tables[(list(THRESHOLDS)[0], "Age band")]
after_rows = {
    b: rates(yt[(band_test == b).to_numpy()], pred_mit[(band_test == b).to_numpy()])
    for b in sorted(band_test.unique())
}
overall_before = rates(yt, (prob_all >= 0.5).astype(int))
overall_after = rates(yt, pred_mit)
print(f"Target recall (whole training set at 0.5, out-of-fold): {target_recall:.3f}")
threshold_rows = []
for b, r in after_rows.items():
    threshold_rows.append(
        {
            "age_band": b,
            "threshold": group_t[b],
            "recall_before": before.loc[b, "recall"],
            "recall_after": r["recall"],
            "fpr_before": before.loc[b, "fpr"],
            "fpr_after": r["fpr"],
            "flag_rate_before": before.loc[b, "flag_rate"],
            "flag_rate_after": r["flag_rate"],
        }
    )
threshold_rows.append(
    {
        "age_band": "All",
        "threshold": np.nan,
        "recall_before": overall_before["recall"],
        "recall_after": overall_after["recall"],
        "fpr_before": overall_before["fpr"],
        "fpr_after": overall_after["fpr"],
        "flag_rate_before": overall_before["flag_rate"],
        "flag_rate_after": overall_after["flag_rate"],
    }
)
age_thresholds = pd.DataFrame(threshold_rows)
age_thresholds.round(3).to_csv(OUT / "fairness_age_thresholds.csv", index=False)
print(age_thresholds.round(3))
print(
    f"Overall: false positives {overall_before['fp']} -> {overall_after['fp']}; "
    f"missed leavers {overall_before['fn']} -> {overall_after['fn']}; "
    f"precision {overall_before['precision']:.3f} -> {overall_after['precision']:.3f}"
)
# Note: this uses age directly, so it would need legal review before use.

# Figures
sns.set_theme(style="whitegrid")
t0 = list(THRESHOLDS)[0]
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharey="row")
for col, gname in enumerate(["Gender", "Age band", "MaritalStatus"]):
    tab = all_tables[(t0, gname)]
    for row, (k, label, colour) in enumerate(
        [
            ("fnr", "Missed leavers (false-negative rate)", "coral"),
            ("fpr", "Stayers wrongly flagged (false-positive rate)", "steelblue"),
        ]
    ):
        ax = axes[row, col]
        bars = ax.bar(tab.index, tab[k], color=colour)
        ax.bar_label(
            bars,
            labels=[
                f"{v:.2f}\n(n={int(n)}, {int(l)} left)"
                for v, n, l in zip(tab[k], tab["n"], tab["leavers"])
            ],
            fontsize=8,
            padding=2,
        )
        ax.set_ylim(0, 1.05)
        ax.set_title(gname if row == 0 else "")
        ax.set_ylabel(label if col == 0 else "")
fig.suptitle(
    "Error rates by group, audited model (all features), threshold 0.5 (test set)", fontsize=13
)
fig.tight_layout()
fig.savefig(fig_dir / "fig09_fairness_error_rates.png", dpi=200)
plt.close(fig)
