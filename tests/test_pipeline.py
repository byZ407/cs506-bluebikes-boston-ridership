import unittest
import pandas as pd
from data.data_processing import clean_trips
from modeling.helpers import splits, winners


class PipelineTests(unittest.TestCase):
    def test_cleaning(self):
        trips = pd.DataFrame({
            "ride_id": ["a", "a", "b", "c"],
            "starttime": ["2022-01-01 10:00"] * 4,
            "stoptime": ["2022-01-01 11:00", "2022-01-01 11:00",
                         "2022-01-01 10:00", "2022-01-01 09:00"],
        })
        self.assertEqual(clean_trips(trips).ride_id.tolist(), ["a"])

    def test_time_split(self):
        data = pd.read_csv("data/processed/daily_features.csv")
        train, validation = splits(data)
        self.assertLess(train.date.max(), validation.date.min())
        self.assertLess(validation.date.max(), "2025-01-01")

    def test_selection(self):
        results = pd.DataFrame({"config_id": [0, 1], "model": ["model", "model"],
                                "MAE": [2, 3], "RMSE": [5, 4], "R2": [.2, .4]})
        self.assertEqual(winners(results).config_id.tolist(), [0, 1, 1])
