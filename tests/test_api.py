"""API integration tests with synthetic, temporary unit artifacts."""
import os
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import joblib
from fastapi.testclient import TestClient
from creditlab.api import app
from creditlab.data import features
from creditlab.model import pipeline
from test_core import fixture

class ApiTests(unittest.TestCase):
    def test_endpoints(self):
        f = fixture()
        model = pipeline().fit(features(f), f.TARGET)
        bundle = {"schema_version": 1, "version": "unit-test", "pipeline": model,
                  "calibrators": {}, "calibration": "raw",
                  "background": model.named_steps["prep"].transform(features(f).iloc[:10]),
                  "report": {"metrics": {}, "fairness": {}, "monitoring": {}}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"model.joblib"
            joblib.dump(bundle, path)
            with patch.dict(os.environ, {"MODEL_PATH": str(path)}), TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/model-info").json()["version"], "unit-test")
                response = client.post("/predict", json={"AMT_INCOME_TOTAL": 100, "AMT_CREDIT": 50})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(0 <= response.json()["calibrated_probability"] <= 1)
                self.assertEqual(client.post("/predict", json={"AMT_CREDIT": -1}).status_code, 422)
                self.assertEqual(client.post("/ecl", json={"pd": .2, "lgd": .5, "ead": 100}).json()["expected_loss"], 10)
                self.assertEqual(client.post("/ecl/sensitivity", json={"pd": .2, "lgd": [.5], "ead": [100]}).status_code, 200)
                self.assertEqual(client.post("/ecl/sensitivity", json={"pd": .2, "lgd": [2], "ead": [100]}).status_code, 422)
                if importlib.util.find_spec("shap"):
                    explanation = client.post("/explain", json={"AMT_INCOME_TOTAL": 100, "AMT_CREDIT": 50})
                    self.assertEqual(explanation.status_code, 200)
                    self.assertTrue(explanation.json()["contributions"])
                for route in ["/metrics", "/fairness", "/monitoring"]:
                    self.assertEqual(client.get(route).status_code, 200)
    def test_missing_artifact(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"MODEL_PATH": str(Path(d)/"missing")}):
            with self.assertRaises(RuntimeError):
                with TestClient(app):
                    pass
