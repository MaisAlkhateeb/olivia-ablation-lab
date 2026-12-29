"""CPU-only equivalence tests with the original pilot on synthetic forecasts."""
import json
import unittest

import numpy as np

from exp19_math import Calibration, Evaluation, CONTROLS, TARGET
from olivia_lab.frequency import FrequencyCalibration
from olivia_lab.frequency_study import Evaluation as PilotEvaluation


class Experiment19MathTests(unittest.TestCase):
    def test_identical_to_pilot(self):
        rng = np.random.default_rng(2021)
        for h in (96, 192, 336, 720):
            for rate in (1, 4, 6):
                with self.subTest(h=h, rate=rate):
                    new, old = Calibration(h, rate), FrequencyCalibration(h, rate)
                    for size in (7, 3, 1):
                        batch = rng.normal(size=(3, size, h)).astype("float32")
                        new.update(*batch)
                        old.update(*batch)
                    rule = json.loads(json.dumps(new.freeze(), allow_nan=False))
                    reference = old.freeze()
                    keep = ("global_blend", "band_blend", TARGET)
                    self.assertEqual(rule, dict(
                        horizon=h, samples_per_hour=rate, validation_windows=11,
                        weights={k: reference["weights"][k] for k in keep}))
                    new_eval, old_eval = Evaluation(rule), PilotEvaluation(reference)
                    for size in (5, 2):
                        batch = rng.normal(size=(3, size, h))
                        new_eval.update(*batch)
                        old_eval.update(*batch)
                    expected = old_eval.finish(7)
                    self.assertEqual(new_eval.finish(7),
                                     {k: expected[k] for k in (*CONTROLS, TARGET)})

    def test_regularize_before_clipping(self):
        d = np.ones((3, 192))
        cal = Calibration(192)
        cal.update(1.5*d, 0*d, d)
        weights = cal.freeze()["weights"]
        np.testing.assert_allclose(weights["band_blend"], [1., 0., 0.])
        np.testing.assert_allclose(weights[TARGET], [.75, 0., 0.])

    def test_validation_and_coverage(self):
        z = np.zeros((2, 96))
        cal = Calibration(96)
        with self.assertRaises(ValueError):
            cal.freeze()
        with self.assertRaises(ValueError):
            cal.update(z.T, z.T, z.T)
        cal.update(z, z, z)
        rule = cal.freeze()
        self.assertEqual(rule["weights"][TARGET], [0., 0., 0.])
        with self.assertRaises(ValueError):
            cal.update(z, z, z)
        evaluator = Evaluation(rule)
        rule["weights"][TARGET][0] = np.nan
        with self.assertRaises(ValueError):
            Evaluation(rule)
        with self.assertRaises(ValueError):
            evaluator.update(z.T, z.T, z.T)
        evaluator.update(z, z, z)
        with self.assertRaises(ValueError):
            evaluator.finish(3)
        self.assertEqual(evaluator.finish(2)[TARGET]["mse"], 0.)


if __name__ == "__main__":
    unittest.main()
