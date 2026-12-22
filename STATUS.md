# Implementation status

| Phase | Status |
|---|---|
| 1 | Supplied application and bureau archives extracted and hashed. Optional previous application and installment archives were unavailable. |
| 2 | Full-column development EDA and bureau aggregation completed. Reports and figures saved. |
| 3 | Five-fold scikit-learn baseline and tree comparisons completed. |
| 4 | XGBoost, LightGBM and CatBoost CV completed. Three Optuna XGBoost trials completed. The refit parameter mapping was corrected after the run. |
| 5 | Selected histogram model calibrated and audited. SHAP plots and API explanations verified. ECL scenarios implemented. |
| 6 | Local MLflow registration, DVC data hashes and Evidently random-split diagnostic verified. No production drift data available. |
| 7 | Real selected model passed API prediction and explanation checks. |
| 8 | Static dashboard implemented and JavaScript parsed. In-app browser could not reach the local server, so visual verification and screenshots remain pending. |
| 9 | Ten pytest tests and Ruff checks passed. Docker and GitHub Actions remain unverified. |
| 10 | Deployment configurations and instructions prepared. GitHub, Render and Vercel publication require user authorization. No public URLs exist yet. |

## Resources

The isolated research environment and private MLflow/DVC stores are on D: under CreditRiskResearchLab-Environment-20261222. The project data/ directory is a junction to project-data on D:. The selected local model is artifacts/selected/model.joblib. Raw CSVs and model artifacts are excluded from Git.

## Remaining work

Verify the dashboard visually and capture screenshots in an environment that can reach the local API. Confirm deployment accounts, artifact hosting and any costs before publishing. Obtain a fresh independent holdout for confirmatory evaluation. Optional historical tables can be added when available.
