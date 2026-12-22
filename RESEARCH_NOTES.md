# Research findings

## Data

The supplied application file contains 307,511 rows and 122 columns. Development data contains 246,008 applications with a target rate of 8.07%. The full-column EDA used all development rows for missingness and a deterministic 19,500-row sample for numerical distributions and correlations. COMMONAREA_AVG was 69.84% missing. EXT_SOURCE_3 had the largest absolute sample target correlation at −0.179. This external score was explored and excluded from the model inputs.

See [full EDA](reports/full-eda/eda.md), [summary](reports/full-eda/summary.json), and [data hashes](reports/data_manifest.json). The supplied bureau table was aggregated by current application ID using credits with negative relative start days. Previous application and installment files were unavailable for these runs.

## Comparison

The selected histogram gradient boosting model had mean five-fold ROC-AUC 0.6830. The complete comparison and calibration metrics are in [results](reports/full-comparison/results.json). Three Optuna trials tuned XGBoost using training folds. The best trial had mean CV ROC-AUC 0.6822. Its search suggested depth 4 and learning rate 0.02864.

The selected model’s holdout ROC-AUC was 0.6896, average precision 0.1699, Brier score 0.0712 and log loss 0.2630. At threshold 0.5, the confusion matrix was [[56537, 1], [4963, 2]]. Recall was approximately 0.0004. This threshold is unsuitable for identifying most positive cases.

Raw probabilities had the lowest validation log loss among raw, sigmoid and isotonic calibration for the selected model. The figures include calibration curves and SHAP explanations for the selected model. SHAP contributions describe model output, not causes.

## Validation caveat

The holdout was evaluated during the initial baseline and later comparison runs. Selection was based on training cross-validation, but the holdout has been viewed repeatedly. A fresh independent dataset is needed for an untouched confirmatory evaluation. Tuning and comparison share folds, so CV values can be optimistic. The separate boosting run had a parameter-mapping error when refitting its tuned XGBoost model. Its final holdout results are excluded. The training-fold Optuna objective used the intended max_depth mapping. The code now applies that mapping during refitting too. The selected histogram model came from the separate scikit-learn run and was unaffected.

## Fairness

The selected model excludes gender, age and family status. In the holdout, the gender audit included 20,940 M, 40,561 F and 2 XNA observations. The XNA estimate is too small to interpret. Mean scores were 0.0901 for M and 0.0760 for F, with observed positive rates of 0.1017 and 0.0699. The threshold of 0.5 selected only three cases overall, limiting interpretation of threshold-based group comparisons. Group results are descriptive and do not establish fairness or legal compliance. Proxy variables and selection bias remain concerns.

## Monitoring

The [model monitoring diagnostic](reports/monitoring-model/drift.html) compares two random development partitions of 5,000 rows each. It includes score drift and outcome metrics. The reference sample comes from training, so its performance may be optimistic. It is a pipeline check, not evidence of real-world temporal drift. Constant and empty reference columns were excluded from Evidently drift calculations. Production monitoring requires independently collected, governed observations and delayed outcome labels.
