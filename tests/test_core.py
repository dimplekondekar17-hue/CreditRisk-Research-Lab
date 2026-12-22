"""Small synthetic unit fixtures only. These are not Home Credit records."""
import unittest
import tempfile
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from creditlab.data import features, split_ids, RAW
from creditlab.model import pipeline, calibrators, calibrated, metrics, expected_loss

def fixture(n=100):
    return pd.DataFrame({"SK_ID_CURR": np.arange(n), "TARGET": np.arange(n)%2,
        "CODE_GENDER": ["F"]*n, "AMT_INCOME_TOTAL": np.arange(n)+100.,
        "AMT_CREDIT": np.arange(n)+50., "DAYS_BIRTH": [-10000.]*n,
        "DAYS_EMPLOYED": [365243.]*n})

class CoreTests(unittest.TestCase):
    def test_features(self):
        x = features(fixture())
        self.assertNotIn("TARGET", x)
        self.assertTrue(x.DAYS_EMPLOYED.isna().all())
        self.assertTrue(np.isfinite(x.CREDIT_INCOME).all())
    def test_split(self):
        a,b,c = split_ids(fixture())
        self.assertFalse(set(a.SK_ID_CURR) & set(c.SK_ID_CURR))
        self.assertFalse(set(b.SK_ID_CURR) & set(c.SK_ID_CURR))
    def test_pipeline(self):
        f = fixture()
        m = pipeline().fit(features(f), f.TARGET)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"model.joblib"
            joblib.dump(m,p)
            prob = joblib.load(p).predict_proba(features(f))[:,1]
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())
        cs = calibrators(prob, f.TARGET)
        for k in ["raw","sigmoid","isotonic"]:
            self.assertTrue(0 <= metrics(f.TARGET, calibrated(k,cs,prob))["brier"] <= 1)
    def test_ecl(self):
        self.assertEqual(expected_loss(.2,.5,100),10)
        with self.assertRaises(ValueError):
            expected_loss(2,.5,100)

if __name__ == "__main__":
    unittest.main()
