"""Check the static client's API contract."""
import unittest
from pathlib import Path

class FrontendTests(unittest.TestCase):
    def test_routes_present(self):
        js = (Path(__file__).resolve().parents[1]/"frontend"/"app.js").read_text(encoding="utf-8")
        for route in ["/health", "/predict", "/explain", "/ecl", "/metrics", "/fairness", "/monitoring"]:
            self.assertIn(route, js)
