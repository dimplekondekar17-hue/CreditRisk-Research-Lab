"""Synthetic unit fixtures for decision-time aggregation."""
import tempfile
import unittest
from pathlib import Path
import pandas as pd
from creditlab.data import add_history

class HistoryTests(unittest.TestCase):
    def test_future_events_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            pd.DataFrame({"SK_ID_CURR":[1,1,2], "DAYS_CREDIT":[-10,5,-20]}).to_csv(Path(d)/"bureau.csv",index=False)
            pd.DataFrame({"SK_ID_CURR":[1,1], "DAYS_INSTALMENT":[-10,-5],
                "DAYS_ENTRY_PAYMENT":[-8,3]}).to_csv(Path(d)/"installments_payments.csv",index=False)
            result = add_history(pd.DataFrame({"SK_ID_CURR":[1,2]}),d)
            self.assertEqual(result.loc[0,"BUREAU_COUNT"],1)
            self.assertEqual(result.loc[0,"INSTALLMENT_MEAN_DELAY"],2)
