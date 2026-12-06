# Model Card

Based on the NHS England model card template.

## Specification

|  |  |
| ---- | ---- |
| **Description** | Scores each employee for risk of leaving so HR can offer a supportive conversation. |
| **Model type** | Logistic regression in a scikit-learn Pipeline. |
| **Developed by** | Project author. |
| **Status** | In development. Not in production. |
| **Version** | MLflow model `EmployeeAttritionModel`, version 1, alias `challenger`, tag `validation_status: pending`. |

## Intended Use

Decision support only. A flag leads to a supportive conversation, and a named HR reviewer decides whether to act on it.

Not to be used for pay, promotion, performance, redundancy, dismissal or hiring decisions, or for any automatic action. No flag does not mean someone will stay.

## Data

IBM HR Analytics Employee Attrition & Performance (Kaggle). 1,470 employees, 35 columns, 237 leavers (16.1%), no missing values. The data is fictional.

Split 80/20, stratified, seed 42: 1,176 training rows and 294 test rows.

Gender, Age and MaritalStatus are not inputs. They are kept only for the fairness audit.

## Methodology and Training

Logistic regression (C = 0.1, balanced class weights) on 27 inputs. Trained with `scripts/02_train.py`. It was compared with a random forest using 5-fold cross-validated PR-AUC and scored higher (0.614 against 0.546). All runs are in `logs/experiments.csv`.

## Evaluation and Performance

Test set, threshold 0.5.

| Metric | Value |
| ---- | ---- |
| CV PR-AUC | 0.614 ± 0.053 |
| Test PR-AUC | 0.592 |
| Test ROC-AUC | 0.796 |
| Recall | 0.660 (31 of 47 leavers) |
| Precision | 0.365 |
| F1 | 0.470 |
| TN / FP / FN / TP | 193 / 54 / 16 / 31 |

Results by group are in `docs/fairness_audit.md`.

## Explainability

- Global: permutation importance (`reports/feature_importance.csv`). OverTime matters most.
- Local: SHAP for the lowest- and highest-scoring test employees (`reports/local_explanation_low_risk.csv`, `reports/local_explanation_high_risk.csv`).
- Each flagged employee gets a risk band and main reasons (`reports/flag_reasons.csv`).

## Monitoring and Model Management

- Registered in MLflow (`logs/mlflow.db`). The run ID is in the MLflow UI.
- Drift is checked with the KS statistic for numbers and change in category share for text, threshold 0.10 (`reports/drift_report.csv`).
- Retraining is requested if 2 or more inputs drift (`reports/monitoring_decision.json`).
- A retrained model needs a new fairness audit and human approval before it replaces this one.

## Caveats and Limitations

- Misses most leavers aged 50–60.
- Scores are not probabilities.
- Fictional, small dataset with no dates.
- Drift was only tested on simulated data.
- Explanations show what the model uses, not why people leave.
