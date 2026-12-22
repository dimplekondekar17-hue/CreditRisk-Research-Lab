"""Compare two independently supplied datasets. No labels are required."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
from .data import features, load_applications, split_ids, add_history, SEED
from .model import calibrated, metrics

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference")
    p.add_argument("--current")
    p.add_argument("--split-source", help="Diagnostic random split of licensed application data")
    p.add_argument("--history-dir", help="Optional history directory for split-source")
    p.add_argument("--model", help="Trusted model bundle for prediction and outcome monitoring")
    p.add_argument("--output", default="reports/generated/monitoring")
    a = p.parse_args()
    from evidently import Dataset, Report
    from evidently.presets import DataDriftPreset
    if a.split_source:
        source = load_applications(a.split_source)
        if a.history_dir:
            source = add_history(source, a.history_dir)
        train, valid, _ = split_ids(source)
        ref_frame = train.sample(min(len(train), 5000), random_state=SEED)
        cur_frame = valid.sample(min(len(valid), 5000), random_state=SEED)
    elif a.reference and a.current:
        ref_frame = pd.read_csv(a.reference)
        cur_frame = pd.read_csv(a.current)
    else:
        p.error("Provide both --reference and --current, or --split-source")
    ref, cur = features(ref_frame), features(cur_frame)
    excluded = [col for col in ref if ref[col].nunique(dropna=True) < 2]
    drift_columns = [col for col in ref if col not in excluded]
    if not drift_columns:
        p.error("Reference data has no variable columns for drift analysis")
    report = Report([DataDriftPreset()])
    result = report.run(reference_data=Dataset.from_pandas(ref[drift_columns]),
                        current_data=Dataset.from_pandas(cur[drift_columns]))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    result.save_html(str(out / "drift.html"))
    stats = {}
    for col in ref:
        ref_values, cur_values = ref[col].dropna(), cur[col].dropna()
        row = {"reference_missing": float(ref[col].isna().mean()),
               "current_missing": float(cur[col].isna().mean())}
        if pd.api.types.is_numeric_dtype(ref[col]) and len(ref_values) and len(cur_values):
            test = ks_2samp(ref_values, cur_values)
            row.update(ks_statistic=float(test.statistic), p_value=float(test.pvalue))
        else:
            pa, pb = ref_values.value_counts(normalize=True).align(cur_values.value_counts(normalize=True), fill_value=0)
            row["total_variation"] = float(abs(pa-pb).sum() / 2)
        stats[col] = row
    summary = {"excluded_constant_or_empty": excluded,
        "mode": "random split diagnostic" if a.split_source else "supplied datasets",
        "reference_rows": len(ref), "current_rows": len(cur), "features": stats}
    if a.model:
        import joblib
        bundle = joblib.load(a.model)
        def predict(x):
            raw = bundle["pipeline"].predict_proba(x)[:, 1]
            return calibrated(bundle["calibration"], bundle["calibrators"], raw)
        rp, cp = predict(ref), predict(cur)
        test = ks_2samp(rp, cp)
        performance = {"model_version": bundle["version"], "reference_mean": float(rp.mean()),
            "current_mean": float(cp.mean()), "ks_statistic": float(test.statistic),
            "p_value": float(test.pvalue)}
        for label, frame, prob in [("reference", ref_frame, rp), ("current", cur_frame, cp)]:
            if "TARGET" in frame and set(frame.TARGET.dropna().unique()) == {0, 1} and frame.TARGET.notna().all():
                performance[label + "_metrics"] = metrics(frame.TARGET, prob)
        summary["prediction_monitoring"] = performance
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved", out / "drift.html")

if __name__ == "__main__":
    main()
