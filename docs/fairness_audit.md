# Fairness Audit

Numbers are from `scripts/04_fairness_audit.py`. Full tables are in `reports/fairness_*.csv`.

## Model Under Review

Logistic regression (C = 0.1, balanced class weights) using all 30 features, including Gender, Age and MaritalStatus. Threshold 0.5.

## Dataset

IBM HR Analytics Employee Attrition & Performance (Kaggle). Test set: 294 employees, 47 leavers.

## Groups Examined

| Grouping | Groups (size, leavers) |
| --- | --- |
| Gender | Female (116, 16); Male (178, 31) |
| Age band | 18–29 (68, 17); 30–39 (125, 14); 40–49 (67, 8); 50–60 (34, 8) |
| Marital status | Divorced (64, 4); Married (133, 18); Single (97, 25) |

## Metrics Computed

| Group | Leave rate | Flag rate | Recall | False-negative rate | False-positive rate |
| --- | --- | --- | --- | --- | --- |
| Female | 13.8% | 29.3% | 0.69 | 0.31 | 0.23 |
| Male | 17.4% | 28.1% | 0.68 | 0.32 | 0.20 |
| Age 18–29 | 25.0% | 44.1% | 0.82 | 0.18 | 0.31 |
| Age 30–39 | 11.2% | 31.2% | 0.79 | 0.21 | 0.25 |
| Age 40–49 | 11.9% | 14.9% | 0.50 | 0.50 | 0.10 |
| Age 50–60 | 23.5% | 14.7% | 0.38 | 0.62 | 0.08 |
| Divorced | 6.2% | 12.5% | 1.00 | 0.00 | 0.07 |
| Married | 13.5% | 24.1% | 0.56 | 0.44 | 0.19 |
| Single | 25.8% | 45.4% | 0.72 | 0.28 | 0.36 |

## Fairness Metric Selected

Recall gap between groups (equal opportunity). A flag leads to an offer of support, so leavers in every group should be equally likely to get one. The false-positive-rate gap is the second measure.

## Gap Value and Interpretation

| Grouping | Recall gap | False-positive-rate gap |
| --- | --- | --- |
| Gender | 0.010 | 0.033 |
| Age band | 0.449 | 0.237 |
| Marital status | 0.444 | 0.294 |

Gender is fine. Age is not: the model finds 82% of leavers aged 18–29 but only 38% of those aged 50–60. Single staff are wrongly flagged most often (0.36). The marital-status recall gap is based on only 4 divorced leavers.

## Likely Causes

Other columns give away age and marital status. StockOptionLevel is 0 for every single employee, and TotalWorkingYears follows Age (correlation 0.69). The remaining columns can predict "single" with ROC-AUC 0.94 and "aged 18–29" with 0.86. Younger and single staff also leave more often in this data, so some of the difference is real.

## Recommended Action

(b) Apply mitigation before deployment. Gender, Age and MaritalStatus were removed as inputs. That helped the false-positive gaps but not the recall gap:

| Grouping | Recall gap before → after | FPR gap before → after |
| --- | --- | --- |
| Gender | 0.010 → 0.042 | 0.033 → 0.070 |
| Age band | 0.449 → 0.411 | 0.237 → 0.159 |
| Marital status | 0.444 → 0.444 | 0.294 → 0.203 |

So the model should only be used if:

1. A flag only leads to a supportive conversation, never a pay, promotion or exit decision.
2. A named HR reviewer decides and can ignore any flag.
3. The model card says the model misses most older leavers.
4. The sensitive columns are stored separately and only used to re-run this audit.
5. The audit is re-run every time the model is retrained.

Separate thresholds per age band were also tried. Recall for ages 50–60 went from 0.38 to 0.75, but false positives went from 52 to 66 and it treats people differently by age, so it was not used.

## Known Limitations of This Audit

- Small groups: 8 leavers in each older age band and 4 divorced leavers.
- The data is fictional.
- Combined groups (for example older women) were not checked.
- Only threshold 0.5 is shown here.
