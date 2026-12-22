"""Run only against licensed local Home Credit data."""
import argparse
import hashlib
import os
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss
from .data import load_applications, features, split_ids, add_history, SEED
from .model import pipeline, calibrators, calibrated, metrics

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def eda(frame, out):
    figs = out.parent / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    summary = {"rows": len(frame), "columns_loaded": len(frame.columns),
               "duplicate_rows": int(frame.duplicated().sum()),
               "target_rate": float(frame.TARGET.mean()),
               "dtypes": {k: str(v) for k,v in frame.dtypes.items()},
               "missing_fraction": frame.isna().mean().to_dict()}
    num = frame.select_dtypes(include="number").drop(columns=["SK_ID_CURR"], errors="ignore")
    num.describe(percentiles=[.01,.25,.5,.75,.99]).to_csv(out / "numeric_summary.csv")
    num.corr().to_csv(out / "correlation.csv")
    for name, series in [("target", frame.TARGET.value_counts().sort_index()),
                         ("missingness", frame.isna().mean().sort_values(ascending=False))]:
        fig, ax = plt.subplots(figsize=(10,4))
        series.plot.bar(ax=ax)
        fig.tight_layout()
        fig.savefig(figs / (name + ".png"))
        plt.close(fig)
    fig, ax = plt.subplots()
    frame.AMT_INCOME_TOTAL.clip(upper=frame.AMT_INCOME_TOTAL.quantile(.99)).hist(ax=ax, bins=50)
    ax.set_title("Income, capped at 99th percentile for display")
    fig.tight_layout()
    fig.savefig(figs / "income.png")
    plt.close(fig)
    dump(out / "eda.json", summary)
    lines = ["# Development-set EDA", "", f"Rows: {len(frame):,}. Loaded columns: {len(frame.columns)}.",
             f"Positive target rate: {frame.TARGET.mean():.2%}.",
             f"Exact duplicate rows: {frame.duplicated().sum():,}.",
             "Customer IDs are checked for uniqueness before splitting.",
             "", "## Missingness", "", "See eda.json and ../figures/missingness.png.",
             "", "## Interpretation", "",
             "Income is plotted with the upper tail capped for display only. Numeric quantiles and correlations are in the CSV reports.",
             "These observations describe the development sample. Associations do not establish causality."]
    (out / "eda.md").write_text("\n".join(lines), encoding="utf-8")
    cats = frame.select_dtypes(exclude="number")
    frame.isna().astype(int).corr().to_csv(out / "missingness_correlation.csv")
    for col in cats:
        cats[col].value_counts(dropna=False).to_csv(out / ("category_" + col + ".csv"))
    for col in ["NAME_CONTRACT_TYPE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"]:
        frame.groupby(col, dropna=False).TARGET.agg(["size", "mean"]).to_csv(out / ("target_by_" + col + ".csv"))
    for col in num.drop(columns=["TARGET"], errors="ignore"):
        lo, hi = num[col].quantile([.01, .99])
        summary.setdefault("tail_counts", {})[col] = int(((num[col] < lo) | (num[col] > hi)).sum())
    dump(out / "eda.json", summary)
    return summary

def candidates(advanced=False):
    models = {"logistic": LogisticRegression(max_iter=500, class_weight="balanced"),
              "logistic_unweighted": LogisticRegression(max_iter=500),
              "tree": DecisionTreeClassifier(max_depth=6, random_state=SEED, class_weight="balanced"),
              "forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=1, random_state=SEED, class_weight="balanced"),
              "extra": ExtraTreesClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=1, random_state=SEED, class_weight="balanced"),
              "hist": HistGradientBoostingClassifier(max_iter=150, random_state=SEED)}
    if advanced:
        from xgboost import XGBClassifier
        from lightgbm import LGBMClassifier
        from catboost import CatBoostClassifier
        models.update(xgboost=XGBClassifier(n_estimators=200, max_depth=4, n_jobs=1, random_state=SEED),
                      lightgbm=LGBMClassifier(n_estimators=200, verbosity=-1, n_jobs=1, random_state=SEED),
                      catboost=CatBoostClassifier(iterations=200, depth=5, verbose=False, thread_count=1, random_seed=SEED))
    return models

def search_params(trial, name):
    if name == "logistic":
        return {"C": trial.suggest_float("C", .001, 100, log=True)}
    if name == "hist":
        return {"learning_rate": trial.suggest_float("learning_rate", .02, .2, log=True),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
                "l2_regularization": trial.suggest_float("l2_regularization", .001, 10, log=True)}
    depth = trial.suggest_int("depth", 4, 8)
    rate = trial.suggest_float("learning_rate", .02, .2, log=True)
    if name == "catboost":
        return {"depth": depth, "learning_rate": rate}
    return {"max_depth": depth, "learning_rate": rate}

def audit(frame, p, threshold=.5):
    result = {}
    age = (-frame.DAYS_BIRTH / 365.25).floordiv(10) * 10
    for field, groups in {"CODE_GENDER": frame.CODE_GENDER.fillna("unknown"),
                          "age_decade": age.fillna(-1).astype(str)}.items():
        rows = []
        for group in groups.unique():
            mask = (groups == group).to_numpy()
            y = frame.TARGET.to_numpy()[mask]
            q = p[mask]
            pred = q >= threshold
            rows.append({"group": str(group), "n": len(y), "positive_rate": float(y.mean()),
                         "selection_rate": float(pred.mean()),
                         "roc_auc": float(roc_auc_score(y,q)) if len(np.unique(y)) == 2 else None,
                         "tpr": float(pred[y == 1].mean()) if (y == 1).any() else None,
                         "fpr": float(pred[y == 0].mean()) if (y == 0).any() else None,
                         "brier": float(brier_score_loss(y,q)),
                         "observed_rate": float(y.mean()),
                         "mean_probability": float(q.mean())})
        result[field] = rows
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--advanced", action="store_true")
    parser.add_argument("--models", help="Comma-separated candidate names for a limited run")
    parser.add_argument("--history-dir", help="Optional directory with pre-application history CSVs")
    parser.add_argument("--output-root", help="Directory for generated artifacts and reports")
    parser.add_argument("--tune", type=int, default=0, help="Optuna trials for logistic C")
    parser.add_argument("--tune-model", choices=["logistic", "hist", "xgboost", "lightgbm", "catboost"], default="logistic")
    parser.add_argument("--false-positive-cost", type=float)
    parser.add_argument("--false-negative-cost", type=float)
    parser.add_argument("--mlflow", action="store_true")
    args = parser.parse_args()
    args.data = str(Path(args.data).resolve())
    if args.history_dir:
        args.history_dir = str(Path(args.history_dir).resolve())
    if args.output_root:
        Path(args.output_root).mkdir(parents=True, exist_ok=True)
        os.chdir(args.output_root)
    if args.tune_model not in candidates(args.advanced):
        parser.error("Tuning this model requires --advanced")
    costs = (args.false_positive_cost, args.false_negative_cost)
    if any(c is not None and c < 0 for c in costs) or ((costs[0] is None) != (costs[1] is None)):
        parser.error("Provide both nonnegative error costs or neither")
    out = Path("reports/generated")
    out.mkdir(parents=True, exist_ok=True)
    frame = load_applications(args.data)
    source_columns = list(pd.read_csv(args.data, nrows=0).columns)
    if args.history_dir:
        frame = add_history(frame, args.history_dir)
    # Reserve holdout before EDA so exploratory decisions use development data only.
    train, valid, holdout = split_ids(frame)
    summary = eda(pd.concat([train, valid]), out)
    summary["source_columns"] = source_columns
    summary["source_dimensions"] = [len(frame), len(source_columns)]
    dump(out / "eda.json", summary)
    cal, select = train_test_split(valid, test_size=.5, stratify=valid.TARGET, random_state=SEED)
    x, y = features(train), train.TARGET
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores, models = {}, {}
    available = candidates(args.advanced)
    if args.models:
        requested = args.models.split(",")
        if any(name not in available for name in requested):
            parser.error("Unknown model in --models")
        available = {name: available[name] for name in requested}
    for name, estimator in available.items():
        print("Cross-validating", name, flush=True)
        model = pipeline(estimator)
        folds = cross_val_score(model, x, y, cv=cv, scoring="roc_auc", error_score="raise")
        scores[name] = {"cv_roc_auc": folds.tolist(), "mean": float(folds.mean()),
                        "parameters": str(estimator.get_params())}
        models[name] = estimator
        print(name, "mean ROC-AUC", round(float(folds.mean()), 4), flush=True)
    if args.tune:
        import optuna
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        def objective(trial):
            params = search_params(trial, args.tune_model)
            est = candidates(args.advanced)[args.tune_model].set_params(**params)
            model = pipeline(est)
            return cross_val_score(model, x, y, cv=cv, scoring="roc_auc", error_score="raise").mean()
        study.optimize(objective, n_trials=args.tune)
        best_config = search_params(optuna.trial.FixedTrial(study.best_params), args.tune_model)
        estimator = candidates(args.advanced)[args.tune_model].set_params(**best_config)
        tuned_name = args.tune_model + "_tuned"
        scores[tuned_name] = {"mean": study.best_value, "parameters": study.best_params,
                                    "trials": [{"number": t.number, "params": t.params, "value": t.value} for t in study.trials]}
        models[tuned_name] = estimator
    winner = max(scores, key=lambda k: scores[k]["mean"])
    model = pipeline(models[winner]).fit(x, y)
    cal_p = model.predict_proba(features(cal))[:,1]
    calibrations = calibrators(cal_p, cal.TARGET)
    sel_p = model.predict_proba(features(select))[:,1]
    cal_scores = {k: metrics(select.TARGET, calibrated(k, calibrations, sel_p))
                  for k in ["raw", "sigmoid", "isotonic"]}
    kind = min(cal_scores, key=lambda k: cal_scores[k]["log_loss"])
    raw = model.predict_proba(features(holdout))[:,1]
    p = calibrated(kind, calibrations, raw)
    m = metrics(holdout.TARGET, p)
    if costs[0] is not None:
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        m["illustrative_cost_per_case"] = (fp * costs[0] + fn * costs[1]) / len(p)
        m["error_cost_assumptions"] = {"false_positive": costs[0], "false_negative": costs[1]}
    m["calibration_error"] = float(sum(abs(p[b].mean() - holdout.TARGET.to_numpy()[b].mean()) * b.sum()
        for b in [((p >= i/10) & (p < (i+1)/10 if i < 9 else p <= 1)) for i in range(10)] if b.any()) / len(p))
    report = {"metrics": {"holdout": m, "comparison": scores, "calibration_selection": cal_scores,
                           "winner": winner, "threshold": .5},
              "fairness": audit(holdout, p), "monitoring": {"status": "Training reference only; no production observations"},
              "dataset_sha256": digest(args.data), "seed": SEED}
    fig, ax = plt.subplots()
    for k in ["raw", "sigmoid", "isotonic"]:
        q = calibrated(k, calibrations, raw)
        observed, predicted = calibration_curve(holdout.TARGET, q, n_bins=10)
        ax.plot(predicted, observed, marker="o", label=k)
    ax.plot([0,1],[0,1], "--", color="grey")
    ax.legend()
    ax.set(xlabel="Mean probability", ylabel="Observed rate")
    fig.savefig(out.parent / "figures" / "calibration.png")
    plt.close(fig)
    version = hashlib.sha256((report["dataset_sha256"] + winner + kind +
                              json.dumps(scores, sort_keys=True)).encode()).hexdigest()[:12]
    background = model.named_steps["prep"].transform(x.sample(min(100, len(x)), random_state=SEED))
    bundle = {"schema_version": 1, "version": version, "pipeline": model, "calibrators": calibrations,
              "background": background,
              "calibration": kind, "report": report}
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(bundle, "artifacts/model.joblib")
    dump(out / "results.json", report)
    (out / "model_card.md").write_text(
        f"# Research model card\n\nVersion: {version}\n\n"
        f"Selected model: {winner}. Calibration: {kind}.\n\n"
        f"Dataset SHA-256: {report['dataset_sha256']}\n\n"
        f"Holdout metrics\n\n```json\n{json.dumps(m, indent=2)}\n```\n\n"
        "Intended for educational research only. Historical selection bias and proxy effects "
        "limit interpretation. No temporal validation is established. Review the group audit "
        "in results.json. Do not use for lending decisions.\n", encoding="utf-8")
    if args.mlflow:
        import mlflow
        with mlflow.start_run():
            mlflow.log_params({"seed": SEED, "winner": winner, "calibration": kind,
                               "dataset_sha256": report["dataset_sha256"]})
            mlflow.log_metrics({k:v for k,v in m.items() if isinstance(v, (float,int))})
            mlflow.log_artifact(str(out / "results.json"))
            mlflow.log_artifact("artifacts/model.joblib")
            import mlflow.sklearn
            mlflow.sklearn.log_model(model, name="pipeline",
                registered_model_name=os.getenv("MLFLOW_REGISTERED_MODEL") or None,
                skops_trusted_types=["numpy.dtype", "numpy.number",
                                     "sklearn.compose._column_transformer.make_column_selector",
                                     "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
    print("Saved model", version, "and results in", out)

if __name__ == "__main__":
    main()
