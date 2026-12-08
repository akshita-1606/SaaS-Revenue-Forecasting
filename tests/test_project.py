import unittest

import pandas as pd

from src.data_generator import generate_saas_data
from src.preprocessing import FEATURES, TARGET
from src.train_model import chronological_split, train_models


class RevenueIQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_saas_data(n_customers=20, n_months=8, random_state=7)

    def test_dataset_shape_columns_and_missing_values(self):
        self.assertEqual(len(self.data), 160)
        self.assertTrue({"customer_id", "month", *FEATURES, TARGET}.issubset(self.data.columns))
        self.assertTrue(self.data[["api_calls", "seat_utilization"]].isna().any().any())
        self.assertFalse(self.data[TARGET].isna().any())

    def test_default_dataset_has_at_least_one_thousand_records(self):
        self.assertGreaterEqual(len(generate_saas_data()), 1000)

    def test_chronological_split_keeps_months_in_order(self):
        train, test, cutoff = chronological_split(self.data, test_months=2)
        self.assertLess(train["month"].max(), cutoff)
        self.assertGreaterEqual(test["month"].min(), cutoff)

    def test_models_train_and_predict(self):
        bundle = train_models(self.data)
        self.assertEqual(len(bundle["models"]), 3)
        self.assertEqual(set(bundle["metrics"]["Model"]), set(bundle["models"]))
        self.assertTrue(bundle["metrics"][["MAE", "MSE", "RMSE", "R²"]].notna().all().all())
        sample = bundle["test_data"].iloc[[0]][FEATURES]
        for model in bundle["models"].values():
            self.assertEqual(len(model.predict(sample)), 1)


if __name__ == "__main__":
    unittest.main()
