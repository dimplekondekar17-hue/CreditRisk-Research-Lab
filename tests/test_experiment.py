"""End-to-end smoke test on synthetic unit fixtures, never research data."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from creditlab.data import RAW
from creditlab.experiment import main

class ExperimentTests(unittest.TestCase):
    def test_training_smoke(self):
        n = 120
        fixture = pd.DataFrame({c: np.ones(n) for c in RAW[:8]})
        for c in RAW[8:]:
            fixture[c] = "unit"
        fixture["DAYS_BIRTH"] = -10000
        fixture["DAYS_EMPLOYED"] = -100
        fixture["SK_ID_CURR"] = np.arange(n)
        fixture["TARGET"] = np.arange(n) % 2
        fixture["CODE_GENDER"] = "F"
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                fixture.to_csv("unit_fixture.csv", index=False)
                with patch.object(sys, "argv", ["experiment", "--data", "unit_fixture.csv"]), \
                     patch("creditlab.experiment.candidates", return_value={
                         "logistic": LogisticRegression(max_iter=100)}):
                    main()
                self.assertTrue(Path("artifacts/model.joblib").is_file())
                self.assertTrue(Path("reports/generated/results.json").is_file())
            finally:
                os.chdir(previous)
