"""Synthetic, CPU-only coverage and comparison tests."""
import csv
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from olivia_lab import data, experiment
from exp19_export import CONTROLS, SEEDS, TARGET, export


def synthetic():
    records = []
    for dataset, h, seed in product(data.DATASETS, experiment.HORIZONS, SEEDS):
        cohort = {"ETTh2": "pilot_panel", "ETTm2": "related"}.get(dataset, "replication")
        panel = data.PANELS[dataset]
        windows = (1000-h+1)*panel.channels
        meta = dict(dataset=dataset, horizon=h, seed=seed, variant="baseline", setting="full",
                    cohort=cohort, period="test", start=512, end=1512, windows=windows,
                    samples_per_hour=60//panel.minutes, batch=2048, epoch=2)
        base = 2 + SEEDS.index(seed) + experiment.HORIZONS.index(h)
        scores = {name: dict(mse=base, mae=1, var_abs=base-1, scalars=h*windows)
                  for name in CONTROLS}
        scores[TARGET] = dict(mse=2, mae=0.5, var_abs=1.75, scalars=h*windows)
        records.append(dict(meta=meta, rule={}, scores=scores, fit_sha=str(len(records)),
                            origin="synthetic"))
    return records


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out, self.records = Path(temp.name), synthetic()

    def test_complete(self):
        with ZipFile(export(self.out, self.records, {"a": 7})) as z:
            def rows(name):
                return list(csv.DictReader(z.read(name+".csv").decode().splitlines()))
            self.assertEqual(json.loads(z.read("manifest.json")), {"a": 7})
            self.assertEqual(json.loads(z.read("records.json")), self.records)
            self.assertEqual(len(rows("scores")), 420)
            self.assertEqual(len(rows("paired")), 336)
            summary, balanced = rows("summary"), rows("balanced")
            self.assertEqual(len(summary), 112)
            self.assertEqual(len(balanced), 28)
            cell = next(r for r in summary if r["horizon"] == "96" and r["control"] == "global_blend")
            self.assertEqual(cell["contrast"], "primary")
            self.assertAlmostEqual(float(cell["gain_pct_mse"]), 100/3)
            self.assertEqual(float(cell["gain_pct_mae"]), 50)
            self.assertEqual(cell["wins_mse"], "2")
            self.assertAlmostEqual(float(balanced[0]["mean_control_mse"]), 4.5)
            self.assertAlmostEqual(float(balanced[0]["sd_delta_mse"]), 1)
            self.assertEqual(balanced[0]["wins_mse"], "11")
            self.assertEqual(balanced[0]["seed_wins_mse"], "3")

    def test_reject_bad_coverage(self):
        for rows in (self.records[1:], self.records[1:]+[self.records[-1]]):
            with self.assertRaises(ValueError):
                export(self.out, rows, {})
        self.records[0]["scores"]["global_blend"]["scalars"] -= 1
        with self.assertRaises(ValueError):
            export(self.out, self.records, {})
        self.assertFalse((self.out/"results.zip").exists())

    def test_reject_mixed_periods_and_keep_existing_archive_on_failure(self):
        previous = export(self.out, self.records, {})
        original = previous.read_bytes()
        with self.assertRaises(ValueError):
            export(self.out, self.records, {"bad": float("nan")})
        self.records[0]["meta"]["period"] = "another"
        with self.assertRaises(ValueError):
            export(self.out, self.records, {})
        self.assertEqual(previous.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
