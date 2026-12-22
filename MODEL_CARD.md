# Model card

## Intended use

Educational research on historical Home Credit applications. Do not use for lending, eligibility or other consequential decisions.

## Model

Histogram gradient boosting, version bf5e5af170bf. The selected model uses raw probabilities because they had the lowest validation log loss. Input data includes application features and bureau aggregates. Gender, age and family status are excluded.

## Evaluation

Five-fold mean training ROC-AUC was 0.6830. The previously viewed holdout produced ROC-AUC 0.6896, average precision 0.1699, Brier score 0.0712 and log loss 0.2630. Recall at threshold 0.5 was 0.0004. Full group metrics and calibration comparisons appear in reports/full-comparison/results.json.

## Limitations

The holdout was inspected in multiple runs. A fresh independent evaluation is required. The threshold identifies very few positive cases. Historical selection bias and proxy effects can affect groups. Small groups are unreliable. Statistical fairness metrics do not establish legal compliance. SHAP contributions describe model outputs and do not establish causality.

## Monitoring

The included monitoring report is a random-split diagnostic on development data. Its reference sample comes from training, so its performance estimates can be optimistic. No production monitoring or temporal validation is established.
