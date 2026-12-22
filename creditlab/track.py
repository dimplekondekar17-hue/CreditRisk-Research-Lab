"""Log a trusted, existing research bundle to a local or configured MLflow store."""
import argparse
import json
from pathlib import Path
import joblib

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--register", help="Optional MLflow registered model name")
    args = p.parse_args()
    import mlflow
    import mlflow.sklearn
    bundle = joblib.load(args.model)
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    with mlflow.start_run() as run:
        mlflow.log_params({"version": bundle["version"], "winner": report["metrics"]["winner"],
                           "calibration": bundle["calibration"], "dataset_sha256": report["dataset_sha256"]})
        mlflow.log_metrics({k: v for k, v in report["metrics"]["holdout"].items()
                            if isinstance(v, (float, int))})
        mlflow.log_artifact(args.report)
        mlflow.log_artifact(args.model)
        mlflow.sklearn.log_model(bundle["pipeline"], name="pipeline", registered_model_name=args.register,
            skops_trusted_types=["numpy.dtype", "numpy.number",
                                 "sklearn.compose._column_transformer.make_column_selector",
                                 "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
        print("Logged run", run.info.run_id)

if __name__ == "__main__":
    main()
