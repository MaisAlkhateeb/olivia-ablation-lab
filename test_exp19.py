"""CPU-only protocol tests with generated receipts and mocked network calls."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile
import csv
import io

import exp19 as e


def fake_fit(spec, path, *args):
    path.mkdir(parents=True, exist_ok=True)
    weights = {}
    for i in (1, 2):
        name = f"epoch{i}.pt"
        (path/name).write_text(str(i))
        weights[name] = e.digest(path/name)
    history = [dict(mse=1/(1+i), recon=1, epoch=i) for i in range(3)]
    counts = e.data.window_counts(spec["dataset"], spec["horizon"])
    e.write_json(path/"fit.json", dict(spec=spec, history=history, weights=weights,
                 selected=e.metrics.select(history), coefficients=[.5]*4,
                 train_windows=counts["train"], val_windows=counts["val"]))


def fake_rule(name, h):
    return dict(horizon=h, samples_per_hour=e.period(name, h)["samples_per_hour"],
                validation_windows=e.data.window_counts(name, h)["val"],
                weights=dict(global_blend=[.5], band_blend=[.5]*3,
                             exp19_regularize_low=[.25, .5, .5]))


def fake_scores(meta):
    return {k:dict(mse=.2, mae=.3, scalars=meta["windows"]*meta["horizon"], var_abs=.11)
            for k in e.METHODS}


class GridTests(TestCase):
    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        root = self.root = Path(ctx.enter_context(TemporaryDirectory()))
        self.out = root/e.OUTPUT
        self.hashes = {}
        for name in e.data.DATASETS:
            panel = e.data.dataset_path(root, name)
            panel.parent.mkdir(exist_ok=True)
            panel.write_text("fixture"+name)
            self.hashes[name] = e.digest(panel)
        self.env = {"device":"cuda"}
        project = root/"studies/pilot192"
        path = project/e.PILOT
        spec = e.spec_for(("ETTh2", 192, 2021), self.env, self.hashes["ETTh2"])
        fake_fit(spec, path)
        entry = dict(path=e.PILOT, fit_sha=e.digest(path/"fit.json"))
        e.write_json(project/"lock.json", dict(entries=[entry]))
        entry.update({k:spec[k] for k in ("dataset","horizon","setting","seed","variant","batch")})
        entry.update(e.fs.period("ETTh2", 192), epoch=2)
        ctx.enter_context(patch.object(e, "read_pilot", return_value=(
            entry, fake_rule("ETTh2", 192), fake_scores(entry), e.digest(project/"lock.json"))))
        self.fit = ctx.enter_context(patch.object(e.ex, "fit_one", side_effect=fake_fit))
        ctx.enter_context(patch.object(e.data, "make_dataset", return_value=None))
        self.val, self.test = [], []
        def score(root, state, path, meta, rule=None):
            self.assertNotIn(e.PILOT, str(path))
            if rule is None:
                self.assertFalse((self.out/"lock.json").exists())
                self.val.append(path)
                return fake_rule(meta["dataset"], meta["horizon"])
            self.assertEqual(len(e.ex.read(self.out/"lock.json")["rules"]), 84)
            self.test.append(path)
            return fake_scores(meta)
        self.collect = ctx.enter_context(patch.object(e, "collect", side_effect=score))
        ctx.enter_context(patch("builtins.print"))

    def execute(self):
        return e.execute(self.root, "fake", self.env, self.hashes)

    def test_whole_grid_and_reentry(self):
        result = self.execute()
        self.assertEqual((self.fit.call_count, len(self.val), len(self.test)), (83, 83, 83))
        with ZipFile(result) as z:
            rows = list(csv.DictReader(io.StringIO(z.read("scores.csv").decode())))
            self.assertEqual(len(rows), 420)
            self.assertEqual(sum(r["origin"]=="saved_frequency" for r in rows), 5)
            self.assertEqual({r["cohort"] for r in rows if r["dataset"]=="ETTm2"}, {"related"})
        # Simulate interruption after the scoring phase but before export.
        result.unlink()
        self.execute()
        self.assertEqual((self.fit.call_count, len(self.val), len(self.test)), (83, 83, 83))
        self.assertTrue(result.exists())

    def test_external_reuse_and_interruption(self):
        key = ("ETTh1", 192, 2022)
        path = self.root/"studies/panels192"/e.relative(*key)
        fake_fit(e.spec_for(key, self.env, self.hashes["ETTh1"]), path)
        before = e.digest(path/"fit.json")
        original = self.collect.side_effect
        def interrupted(*args, **kw):
            if len(self.test) == 3:
                raise RuntimeError("interrupted")
            return original(*args, **kw)
        self.collect.side_effect = interrupted
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.execute()
        self.assertFalse((self.out/"results.zip").exists())
        self.collect.side_effect = original
        self.execute()
        self.assertEqual((self.fit.call_count, len(self.val), len(self.test)), (82, 83, 83))
        self.assertEqual(before, e.digest(path/"fit.json"))

    def test_mismatch_stops_before_training(self):
        p = self.root/"studies/pilot192"/e.PILOT/"epoch1.pt"
        p.write_text("changed")
        with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
            self.execute()
        self.fit.assert_not_called()

    def test_prior_test_flag(self):
        test = self.root/"studies/earlier/ETTh1/h96/full/s2021/adaptive/test.json"
        e.write_json(test, {})
        self.assertEqual(e.cohorts(self.root)["ETTh1"], "previously_tested")
        self.assertEqual(e.cohorts(self.root)["ETTh2"], "pilot_panel")
        self.assertEqual(e.cohorts(self.root)["ETTm2"], "related")

    def test_missing_tune(self):
        with self.assertRaisesRegex(ValueError, "Missing tuned"):
            e.preflight(self.root)
        self.fit.assert_not_called()


if __name__ == "__main__":
    main()
