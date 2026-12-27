"""Offline external proxy tests using native file formats and deterministic forecasts."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from olivia_lab import external


class LastWindow(unittest.TestCase):
    def test_lengths(self):
        for name, freq, expected in [("sensor", "10min", 48), ("weather", "1H", 48),
                                     ("sensor", "10s", 60), ("m4_yearly", "YE-DEC", 6),
                                     ("sales", "W-SUN", 8), ("m4_monthly", "M", 18)]:
            self.assertEqual(external.short_horizon(name, freq), expected)
        self.assertEqual(external.head_for(48), 96)
        self.assertEqual(external.head_for(97), 192)
        with self.assertRaises(ValueError):
            external.head_for(721)

    def test_no_lookahead_missing_and_partial_batch(self):
        x = np.array([[0, 2, np.nan, 1, 3], [np.nan, 0, 0, 0, np.nan],
                      [np.nan, np.nan, np.nan, 1, 0], [3, 4, 5, np.nan, np.nan]])
        seen = []

        def predict(history, head):
            self.assertEqual(head, 96)
            seen.append(history.copy())
            z = np.zeros((len(history), head))
            z[:, 2:] = 10000  # Cropping uses only the first two predictions.
            return z
        score = external.score([{"target": x}], 2, predict, batch=3)
        self.assertEqual(score["channels"], 4)
        self.assertEqual(score["no_history"], 1)
        self.assertEqual(score["no_target"], 1)
        self.assertEqual(score["windows"], 2)
        self.assertEqual(score["scored_values"], 3)
        self.assertEqual(score["padded_steps"], 2 * 509)
        np.testing.assert_array_equal(seen[0][0, -3:], [-1, 1, 1])
        self.assertAlmostEqual(score["smape_pct"], 100 / 3)
        self.assertAlmostEqual(score["nrmse"], np.sqrt(4 / 3) / (4 / 3))
        x[0, -2:] = 12345
        external.score([{"target": x}], 2, predict, batch=3)
        np.testing.assert_array_equal(seen[0], seen[1])

    def test_zero_scale_and_short_inputs(self):
        score = external.score([{"target": [0., 0., 0.]}, {"target": [0.]}],
                               2, lambda x, h: np.zeros((len(x), h)))
        self.assertEqual(score["smape_pct"], 0)
        self.assertIsNone(score["nrmse"])
        self.assertEqual(score["no_history"], 1)

    def test_gluonts_native_test_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "solar_nips"
            (folder / "test").mkdir(parents=True)
            (folder / "metadata.json").write_text(json.dumps(dict(freq="h", prediction_length=24)))
            with gzip.open(folder / "test" / "data.json.gz", "wt") as f:
                f.write(json.dumps(dict(target=list(range(40)))) + "\n")
            (name, freq, h, rows), = external.sources(Path(temp), "gluonts", folder)
            self.assertEqual((name, freq, h), ("solar_nips", "h", 24))
            self.assertEqual(next(rows)["target"][-1], 39)

    def test_gift_cli_scores_every_frequency_and_reuses(self):
        from datasets import Dataset
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src = root / "source.pt"
            src.write_bytes(b"stub for a mocked predictor")

            def create(repo_id, local_dir, **options):
                for freq in ["5T", "H"]:
                    ds = Dataset.from_dict({"freq": [freq], "target": [[list(range(64))] * 2]})
                    ds.save_to_disk(str(Path(local_dir) / "bizitobs_l2c" / freq))

            def fake_predict(xs, head):
                return np.zeros((len(xs), head))

            args = ["--root", temp, "--source", str(src), "--device", "cpu",
                    "--group", "gift", "--only", "bizitobs_l2c"]
            with patch("huggingface_hub.snapshot_download", side_effect=create), \
                    patch("olivia_lab.external.predictor", return_value=fake_predict):
                external.main(args)
            with patch("olivia_lab.external.score", side_effect=AssertionError("repeated evaluation")):
                external.main(args)
            path, = (root / "external_scores").rglob("*.json")
            results = json.loads(path.read_text())["results"]
            self.assertEqual([r["frequency"] for r in results], ["5T", "H"])
            self.assertEqual([r["scored_values"] for r in results], [96, 96])
