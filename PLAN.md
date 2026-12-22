# Implementation plan

1. Verify Kaggle access and schema. Record source, permissions, decision-time assumptions and limitations.
2. Build validated loading, customer splits, feature engineering and EDA with saved figures. Test schema and leakage boundaries.
3. Train logistic regression and tree baselines using five-fold stratified CV. Reserve a final holdout.
4. Compare boosting libraries and optimize within training folds using Optuna. Record configurations and seeds.
5. Fit calibration on separate validation data. Evaluate once on holdout. Audit groups, generate SHAP explanations and implement ECL scenarios.
6. Track experiments and artifacts with MLflow and DVC. Add drift reports and model card.
7. Serve a versioned, validated model through FastAPI with health and research endpoints.
8. Build responsive static HTML, CSS, JavaScript and Chart.js pages backed by the API.
9. Run unit and integration tests. Package in Docker and add GitHub Actions.
10. Document results and deployment. Obtain approval before external authorization or production deployment; verify both public services.

## Decisions
Use customer IDs only for grouping and joins. Keep demographics for auditing outside the model. No chronological split is claimed because the application table lacks a verified application timestamp. Start with application-time features; add historical aggregates only after availability checks. Use separate calibration and holdout partitions. No synthetic records are used for research results.
