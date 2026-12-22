"""Profile all source columns on development customers only. Save aggregates only."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import load_applications, split_ids, SEED

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    figs = out / "figures"
    figs.mkdir()
    frame = load_applications(args.data)
    train, valid, _ = split_ids(frame)
    ids = set(train.SK_ID_CURR) | set(valid.SK_ID_CURR)
    missing = None
    samples = []
    rows = 0
    types = {}
    for i, chunk in enumerate(pd.read_csv(args.data, chunksize=25000, low_memory=False)):
        chunk = chunk.loc[chunk.SK_ID_CURR.isin(ids)]
        if chunk.empty:
            continue
        counts = chunk.isna().sum()
        missing = counts if missing is None else missing.add(counts, fill_value=0)
        rows += len(chunk)
        types.update({k: str(v) for k,v in chunk.dtypes.items()})
        samples.append(chunk.sample(min(1500, len(chunk)), random_state=SEED+i))
    sample = pd.concat(samples, ignore_index=True)
    missing_fraction = (missing / rows).sort_values(ascending=False)
    missing_fraction.to_csv(out / "missing_fraction.csv", header=["fraction"])
    numeric = sample.select_dtypes(include="number")
    numeric.describe(percentiles=[.01,.25,.5,.75,.99]).to_csv(out / "sample_numeric_summary.csv")
    corr = numeric.corr()
    corr.to_csv(out / "sample_correlations.csv")
    target_corr = corr["TARGET"].drop(labels=["TARGET", "SK_ID_CURR"], errors="ignore").dropna()
    top = target_corr.abs().nlargest(12).index
    fig, ax = plt.subplots(figsize=(9,5))
    target_corr.loc[top].sort_values().plot.barh(ax=ax, color="#159b88")
    ax.set_title("Largest absolute target correlations, development sample")
    fig.tight_layout()
    fig.savefig(figs / "target_correlations.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    missing_fraction.head(20).sort_values().plot.barh(ax=ax, color="#47769c")
    ax.set_title("Highest missing fractions, development customers")
    fig.tight_layout()
    fig.savefig(figs / "full_missingness.png")
    plt.close(fig)
    categories = {}
    for col in sample.select_dtypes(exclude="number"):
        categories[col] = {str(k): int(v) for k,v in sample[col].value_counts(dropna=False).head(12).items()}
    tails = {}
    for col in numeric.drop(columns=["SK_ID_CURR","TARGET"], errors="ignore"):
        lo, hi = numeric[col].quantile([.01,.99])
        tails[col] = int(((numeric[col] < lo) | (numeric[col] > hi)).sum())
    summary = {"development_rows": rows, "source_columns": len(types), "sample_rows": len(sample),
               "dtypes": types, "target_rate": float((train.TARGET.sum()+valid.TARGET.sum()) / rows),
               "sample_target_correlations": {k:float(v) for k,v in target_corr.loc[top].items()},
               "sample_category_counts": categories, "sample_tail_counts": tails}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (out / "eda.md").write_text(
        f"# Full-column development EDA\n\n{rows:,} development applications, {len(types)} source columns. "
        f"Target rate {summary['target_rate']:.2%}. Numerical distributions and correlations use a "
        f"deterministic chunk sample of {len(sample):,} rows. Missingness uses all development rows.\n\n"
        f"The most incomplete column is {missing_fraction.index[0]} "
        f"({missing_fraction.iloc[0]:.2%} missing). The largest absolute sample target correlation "
        f"is {top[0]} ({target_corr[top[0]]:.3f}). Correlations describe associations. "
        "Review quantiles and tail counts before interpreting extreme values.\n", encoding="utf-8")
    print("Saved development-only EDA to", out)

if __name__ == "__main__":
    main()
