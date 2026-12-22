"""Generate SHAP figures from a trusted saved model and its training background."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="artifacts/model.joblib")
    a = p.parse_args()
    import shap
    b = joblib.load(a.model)
    model = b["pipeline"]
    estimator = model.named_steps["model"]
    z = b["background"]
    explainer = shap.LinearExplainer(estimator, z) if hasattr(estimator, "coef_") else shap.TreeExplainer(estimator)
    values = np.asarray(explainer.shap_values(z))
    if values.ndim == 3:
        values = values[:,:,1]
    names = model.named_steps["prep"].get_feature_names_out()
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    for kind in ["bar", "dot"]:
        shap.summary_plot(values, z, feature_names=names, plot_type=kind, show=False)
        plt.tight_layout()
        plt.savefig(out / ("shap_" + kind + ".png"), bbox_inches="tight")
        plt.close()
    base = np.asarray(explainer.expected_value).reshape(-1)[-1]
    shap.plots.waterfall(shap.Explanation(values=values[0], base_values=base,
        data=z[0], feature_names=names), show=False)
    plt.savefig(out / "shap_waterfall.png", bbox_inches="tight")
    plt.close()

if __name__ == "__main__":
    main()
