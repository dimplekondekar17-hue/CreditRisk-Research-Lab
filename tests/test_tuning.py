import unittest
from creditlab.experiment import search_params

class FixedSuggestions:
    def suggest_int(self, name, low, high):
        return 4
    def suggest_float(self, name, low, high, **kwargs):
        return .05

class TuningTests(unittest.TestCase):
    def test_boosting_depth_mapping(self):
        params = search_params(FixedSuggestions(), "xgboost")
        self.assertEqual(params["max_depth"], 4)
        self.assertNotIn("depth", params)
        self.assertEqual(search_params(FixedSuggestions(), "catboost")["depth"], 4)
