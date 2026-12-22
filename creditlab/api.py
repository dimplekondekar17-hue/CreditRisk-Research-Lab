"""Research API. Startup requires a trusted local model artifact."""
import os
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict
from .data import features
from .model import calibrated, expected_loss
from .paths import model_path

logger = logging.getLogger("creditlab")

class Application(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    AMT_INCOME_TOTAL: float = Field(gt=0)
    AMT_CREDIT: float = Field(gt=0)
    AMT_ANNUITY: float | None = Field(default=None, gt=0)
    AMT_GOODS_PRICE: float | None = Field(default=None, gt=0)
    DAYS_EMPLOYED: float | None = None
    CNT_CHILDREN: float | None = Field(default=None, ge=0)
    CNT_FAM_MEMBERS: float | None = Field(default=None, gt=0)
    NAME_CONTRACT_TYPE: str | None = None
    NAME_INCOME_TYPE: str | None = None
    NAME_EDUCATION_TYPE: str | None = None
    NAME_HOUSING_TYPE: str | None = None
    OCCUPATION_TYPE: str | None = None
    BUREAU_COUNT: float | None = Field(default=None, ge=0)
    BUREAU_MEAN_DAYS: float | None = Field(default=None, lt=0)
    PREVIOUS_COUNT: float | None = Field(default=None, ge=0)
    PREVIOUS_MEAN_APPLICATION: float | None = Field(default=None, ge=0)
    INSTALLMENT_COUNT: float | None = Field(default=None, ge=0)
    INSTALLMENT_MEAN_DELAY: float | None = Field(default=None, ge=0)

class Scenario(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    pd: float = Field(ge=0, le=1)
    lgd: float = Field(ge=0, le=1)
    ead: float = Field(ge=0)

@asynccontextmanager
async def lifespan(app):
    path = model_path()
    if not path.is_file():
        raise RuntimeError(f"Required model artifact missing: {path}")
    bundle = joblib.load(path)
    if bundle.get("schema_version") != 1:
        raise RuntimeError("Incompatible model artifact")
    bundle["pipeline"].predict_proba(features(pd.DataFrame([Application(
        AMT_INCOME_TOTAL=1, AMT_CREDIT=1).model_dump()])))
    app.state.bundle = bundle
    yield

app = FastAPI(title="CreditRisk Research Lab", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in os.getenv(
    "CORS_ORIGINS", "http://localhost:8080").split(",") if x.strip()],
    allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/model-info")
def model_info():
    b = app.state.bundle
    return {"version": b["version"], "schema_version": b["schema_version"],
            "calibration": b["calibration"], "research_only": True}

@app.post("/predict")
def predict(payload: Application):
    b = app.state.bundle
    x = features(pd.DataFrame([payload.model_dump()]))
    raw = b["pipeline"].predict_proba(x)[:, 1]
    p = float(calibrated(b["calibration"], b["calibrators"], raw)[0])
    return {"default_probability": float(raw[0]), "calibrated_probability": p,
            "risk_category": "lower" if p < .1 else "moderate" if p < .25 else "higher",
            "model_version": b["version"],
            "disclaimer": "Research only. Categories are illustrative and cannot determine lending decisions."}

@app.post("/ecl")
def ecl(s: Scenario):
    return {"expected_loss": expected_loss(s.pd, s.lgd, s.ead), "illustrative": True}

class Sensitivity(BaseModel):
    pd: float = Field(ge=0, le=1)
    lgd: list[float] = Field(min_length=1, max_length=20)
    ead: list[float] = Field(min_length=1, max_length=20)

@app.post("/ecl/sensitivity")
def sensitivity(s: Sensitivity):
    try:
        return {"scenarios": [{"lgd": l, "ead": e, "expected_loss": expected_loss(s.pd, l, e)}
                              for l in s.lgd for e in s.ead], "illustrative": True}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

@app.get("/metrics")
def get_metrics():
    return app.state.bundle["report"]["metrics"]

@app.get("/fairness")
def fairness():
    return app.state.bundle["report"]["fairness"]

@app.get("/monitoring")
def monitoring():
    path = os.getenv("MONITORING_REPORT")
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    diagnostic = Path(__file__).with_name("monitoring_model.json")
    if not diagnostic.is_file():
        diagnostic = Path(__file__).with_name("monitoring_reference.json")
    if diagnostic.is_file():
        return json.loads(diagnostic.read_text(encoding="utf-8"))
    return app.state.bundle["report"].get("monitoring", {"status": "No monitoring run"})

@app.post("/explain")
def explain(payload: Application):
    b = app.state.bundle
    model = b["pipeline"]
    x = features(pd.DataFrame([payload.model_dump()]))
    prep = model.named_steps["prep"]
    estimator = model.named_steps["model"]
    z = prep.transform(x)
    if hasattr(z, "toarray"):
        z = z.toarray()
    import shap
    if hasattr(estimator, "coef_"):
        explainer = shap.LinearExplainer(estimator, b["background"])
    else:
        explainer = shap.TreeExplainer(estimator)
    values = np.asarray(explainer.shap_values(z))
    if values.ndim == 3:
        values = values[:, :, 1]
    values = values[0]
    names = prep.get_feature_names_out()
    items = sorted(zip(names, values), key=lambda t: abs(t[1]), reverse=True)
    return {"contributions": [{"feature": str(n), "value": float(v)} for n, v in items[:15]],
            "scale": "raw model output", "note": "SHAP contributions are not causal and may differ from calibrated probability."}
