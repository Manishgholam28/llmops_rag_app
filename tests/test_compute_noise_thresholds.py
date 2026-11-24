import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings
from uuid import uuid4

from utils import compute_noise_thresholds as thresholds


class NoiseThresholdTests(unittest.TestCase):
    def test_sample_standard_deviation_aligns_metric_names(self):
        result = thresholds.calculate_noise_threshold(
            [{"recall": 1.0, "precision": 10.0},
             {"precision": 14.0, "recall": 3.0}]
        )
        self.assertAlmostEqual(result["recall"], math.sqrt(2))
        self.assertAlmostEqual(result["precision"], math.sqrt(8))

    def test_insufficient_runs_raise_without_numpy_warnings(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            for metrics in ([], [{"recall": 0.8}]):
                with self.subTest(metrics=metrics):
                    with self.assertRaisesRegex(ValueError, "At least two runs"):
                        thresholds.calculate_noise_threshold(metrics)

    def test_invalid_metrics_are_rejected(self):
        cases = [
            ([{}, {}], "no logged metrics"),
            ([{"recall": 0.8}, {"precision": 0.9}], "same metric names"),
            ([{"recall": float("nan")}, {"recall": 0.9}], "finite numbers"),
            ([{"recall": float("inf")}, {"recall": 0.9}], "finite numbers"),
        ]
        for metrics, message in cases:
            with self.subTest(metrics=metrics):
                with self.assertRaisesRegex(ValueError, message):
                    thresholds.calculate_noise_threshold(metrics)

    def test_save_creates_and_updates_without_losing_other_thresholds(self):
        path = Path(__file__).resolve().parent / f"thresholds-{uuid4().hex}.json"
        try:
            thresholds.save_thresholds(path, {"recall": 0.1})
            self.assertEqual(
                json.loads(path.read_text()), {"noise_threshold": {"recall": 0.1}}
            )
            path.write_text(json.dumps({
                "noise_threshold": {"recall": 0.1},
                "regression_thresholds": {"recall": 0.2},
            }))
            thresholds.save_thresholds(path, {"recall": 0.05})
            self.assertEqual(json.loads(path.read_text()), {
                "noise_threshold": {"recall": 0.05},
                "regression_thresholds": {"recall": 0.2},
            })
        finally:
            path.unlink(missing_ok=True)

    @patch.object(thresholds, "save_thresholds")
    @patch.object(thresholds, "get_metrics_from_runs", return_value=[])
    @patch.object(thresholds.mlflow, "get_experiment_by_name")
    @patch.object(thresholds.mlflow, "set_tracking_uri")
    @patch.object(thresholds.dagshub, "init")
    def test_no_matching_runs_report_phase_without_writing(
        self, init, set_uri, get_experiment, get_metrics, save
    ):
        get_experiment.return_value = SimpleNamespace(experiment_id="123")
        with self.assertRaisesRegex(ValueError, "phase='historical-threshold'"):
            thresholds.main("historical-threshold")
        get_metrics.assert_called_once_with(
            tag_name="historical-threshold", experiment_id="123"
        )
        save.assert_not_called()

    @patch.object(thresholds, "get_metrics_from_runs")
    @patch.object(thresholds.mlflow, "get_experiment_by_name", return_value=None)
    @patch.object(thresholds.mlflow, "set_tracking_uri")
    @patch.object(thresholds.dagshub, "init")
    def test_missing_experiment_is_reported(
        self, init, set_uri, get_experiment, get_metrics
    ):
        with self.assertRaisesRegex(ValueError, "experiment 'rag-app' was not found"):
            thresholds.main()
        get_metrics.assert_not_called()

    @patch("builtins.print")
    @patch.object(thresholds, "save_thresholds")
    @patch.object(thresholds, "get_metrics_from_runs")
    @patch.object(thresholds.mlflow, "get_experiment_by_name")
    @patch.object(thresholds.mlflow, "set_tracking_uri")
    @patch.object(thresholds.dagshub, "init")
    def test_selected_runs_produce_saved_thresholds(
        self, init, set_uri, get_experiment, get_metrics, save, print_message
    ):
        get_experiment.return_value = SimpleNamespace(experiment_id="123")
        get_metrics.return_value = [{"recall": 1.0}, {"recall": 3.0}]
        thresholds.main("noise-threshold")
        init.assert_called_once()
        get_metrics.assert_called_once_with(
            tag_name="noise-threshold", experiment_id="123"
        )
        save.assert_called_once()
        self.assertEqual(save.call_args.args[0], thresholds.THRESH_PATH)
        self.assertAlmostEqual(save.call_args.args[1]["recall"], math.sqrt(2))


if __name__ == "__main__":
    unittest.main()
