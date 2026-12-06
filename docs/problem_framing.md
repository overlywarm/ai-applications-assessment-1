# Problem Framing

## Prediction Task

Predict if an employee will leave (`Attrition` = Yes) using 27 fields from their HR record. It is binary classification. 237 of 1,470 employees left (16.1%), so the classes are imbalanced. The data is fictional.

## Likely Users of the Prediction

HR reviewers. They get a list of flagged employees each month and decide whether to offer a conversation. Line managers and employees are affected by what HR does with it.

## Potential Failure Modes

1. A leaver is not flagged (false negative), so they get no support. This happens most to older staff.
2. A stayer is flagged (false positive) and gets attention they did not need. This happens most to single staff.
3. A flag gets used for pay, promotion or dismissal. The model is not meant for that.

## Definition of Success

- Recall of at least 0.60 for leavers while flagging no more than 30% of staff.
- PR-AUC well above the 0.16 baseline.
- Recall gap of 0.20 or less between age bands and between marital-status groups.
- A reason given for every flag.
- Whole workforce scored in under a minute on one container.
