# CreditRisk Research Lab

An educational credit-risk research system with a trained Home Credit model, a FastAPI service and a static analytics dashboard. It must not be used for lending decisions.

## Results

The selected histogram gradient boosting model achieved five-fold mean ROC-AUC of 0.6830 and holdout ROC-AUC of 0.6896. Holdout average precision was 0.1699, Brier score 0.0712 and log loss 0.2630. Recall at the illustrative 0.5 threshold was approximately 0.0004.

- [Full comparison and fairness results](reports/full-comparison/results.json)
- [Research findings and validation caveats](RESEARCH_NOTES.md)
- [Full-column EDA](reports/full-eda/eda.md)
- [Implementation status](STATUS.md)
- [Selected model SHAP beeswarm](reports/figures/hist_shap_beeswarm.png)
- [Selected model calibration curves](reports/figures/hist_calibration.png)
- [Random-split drift diagnostic](reports/monitoring-model/drift.html)

The holdout was viewed during earlier experiments. A fresh independent holdout is required for confirmatory evaluation.

## Architecture

~~~mermaid
flowchart LR
  A[Licensed application and bureau data] --> B[Decision-time features]
  B --> C[Customer splits]
  C --> D[Five-fold CV and Optuna]
  D --> E[Calibration and group audit]
  E --> F[Versioned model bundle]
  F --> G[FastAPI]
  G --> H[Static dashboard]
  D --> I[MLflow]
  J[DVC] --> A
  F --> K[SHAP figures]
~~~

## Data access

Obtain the [Home Credit Default Risk dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) after reviewing the competition rules. Place application_train.csv and bureau.csv in data/. Optional previous_application.csv and installments_payments.csv are supported. Raw files must remain private. DVC metadata and [SHA-256 hashes](reports/data_manifest.json) identify the supplied files.

## Local setup

Use Python 3.12 in a virtual environment.

~~~sh
python -m venv .venv
# Activate the virtual environment
python -m pip install -r requirements-research.txt
python -m creditlab.experiment --data data/application_train.csv --history-dir data --advanced --tune 3 --tune-model xgboost --mlflow
python -m creditlab.plots
python -m pytest -v
~~~

The full comparison can take considerable time and memory. The API prefers artifacts/selected/model.joblib when present, then artifacts/model.joblib from the training command. Set MODEL_PATH explicitly to choose a trusted bundle. For the recorded Windows Python 3.13 environment, use requirements-lock-windows-py313.txt. The initial scikit-learn run used pandas 3.1.2, and the serving environment used pandas 2.3.3.

~~~sh
python -m creditlab.start
# In another terminal
python -m http.server 8080 --directory frontend
~~~

Open http://localhost:8080 and http://localhost:8000/docs. Set frontend/config.js to the API URL for other environments. Chart.js loads from a pinned CDN.

## Methodology

A stratified 60/20/20 customer split reserves the holdout before development EDA. Validation is divided for calibration fitting and selection. Five-fold training CV selects by ROC-AUC. Optuna uses training folds. Shared tuning and comparison folds can produce optimistic CV estimates. Nested CV was omitted to limit computation. The reported holdout has already been inspected.

The comparison includes weighted and unweighted logistic regression, decision tree, random forest, extra trees, histogram gradient boosting, XGBoost, LightGBM and CatBoost. Calibration compares raw, sigmoid and isotonic probabilities using validation log loss. Average precision is reported as PR-AUC. The illustrative classification threshold is 0.5.

## Features and limitations

Features include application amounts, employment, household counts, categorical attributes and ratios with positive denominators. Positive employment-day sentinels become missing. Bureau credits and previous applications are aggregated using events before the current application. Installment payment delays require both relevant dates to precede the application. Confirm source availability before further use.

Gender, age and family status are excluded from model inputs. Income, education, housing and occupation can still act as proxies. Historical selection bias limits generalization. No chronological validation is claimed. SHAP values describe model outputs and do not establish causation.

## Fairness and loss scenarios

The audit reports group counts, selection rates, ROC-AUC, TPR, FPR, Brier score and mean probability. Small groups and intersections require further analysis. Statistical similarity does not establish legal compliance. ECL equals PD multiplied by LGD and EAD. Users supply loss and exposure assumptions for illustrative scenarios.

## EDA and monitoring

~~~sh
python -m creditlab.eda_full --data data/application_train.csv --output reports/new-eda
python -m creditlab.monitor --reference data/reference.csv --current data/current.csv
~~~

Monitoring generates an Evidently HTML report and summary. Set MONITORING_REPORT to the summary path to serve it. The included diagnostic uses random development partitions and provides no evidence of temporal drift. Add --model artifacts/selected/model.joblib to monitor prediction distributions and labeled outcomes.

## Tracking

MLflow can log runs with --mlflow or register a trusted bundle using creditlab.track. Configure MLFLOW_TRACKING_URI privately. After initializing Git, use dvc status to verify local data and dvc repro to run the configured pipeline. Configure only an authorized private DVC remote.

## API and deployment

GET /health, /model-info, /metrics, /fairness and /monitoring expose research aggregates. POST /predict and /explain accept validated application fields. POST /ecl and /ecl/sensitivity calculate user-supplied scenarios.

See [DEPLOYMENT.md](DEPLOYMENT.md) for Render and Vercel instructions. Public deployment and dashboard screenshots remain pending.
