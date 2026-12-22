"""Combine preplanned CV comparisons with the winning run's saved model."""
import argparse
import json
from pathlib import Path
import joblib

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selected-run", required=True)
    p.add_argument("--other-run", action="append", default=[])
    p.add_argument("--output", required=True, help="New directory for model and report")
    args = p.parse_args()
    selected = Path(args.selected_run)
    report = json.loads((selected / "reports/generated/results.json").read_text(encoding="utf-8"))
    comparison = dict(report["metrics"]["comparison"])
    for run in args.other_run:
        other = json.loads((Path(run) / "reports/generated/results.json").read_text(encoding="utf-8"))
        if other["dataset_sha256"] != report["dataset_sha256"] or other["seed"] != report["seed"]:
            raise ValueError("Runs must use the same data and split seed")
        for name, score in other["metrics"]["comparison"].items():
            if name in comparison and abs(comparison[name]["mean"] - score["mean"]) > 1e-8:
                raise ValueError(f"Inconsistent repeated candidate: {name}")
            comparison[name] = score
    winner = max(comparison, key=lambda name: comparison[name]["mean"])
    if winner != report["metrics"]["winner"]:
        raise ValueError("Selected run does not contain the overall CV winner")
    report["metrics"]["comparison"] = comparison
    report["validation_note"] = ("The holdout was previously evaluated in the baseline and comparison runs. "
        "Model selection uses training CV only. A new independent holdout is needed for fresh confirmation.")
    bundle = joblib.load(selected / "artifacts/model.joblib")
    bundle["report"] = report
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, out / "model.joblib")
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Selected", winner, "in", out)

if __name__ == "__main__":
    main()
