"""Synthetic checks for the post-fit ablations, requiring neither GPU nor data."""
import json
import unittest

import numpy as np

from olivia_lab.frequency import METHODS, FrequencyCalibration, corrections
from olivia_lab.metrics import Calibration, components


def fit(y, z, t, rate=1, batch=8):
    cal = FrequencyCalibration(y.shape[1], rate)
    for i in range(0, len(y), batch):
        sl = slice(i, i + batch)
        cal.update(y[sl], z[sl], t[sl])
    return json.loads(json.dumps(cal.freeze(), allow_nan=False))


class FrequencyTests(unittest.TestCase):
    def test_streaming_controls_and_fixed_rule(self):
        rng = np.random.default_rng(2021)
        y, z, t = rng.normal(size=(3, 27, 192))
        ref = Calibration()
        ref.update(y, z, t)
        rule = fit(y, z, t)
        direct = fit(y, z, t, batch=27)
        self.assertEqual(rule["validation_windows"], 27)
        self.assertEqual(rule["adaptive_cuts"], direct["adaptive_cuts"])
        for key in METHODS:
            np.testing.assert_allclose(rule["weights"][key], direct["weights"][key], atol=1e-11)
        # Apply validation weights to unrelated forecasts, with no target input.
        delta = rng.normal(size=(13, 192))
        got = dict(corrections(rule, delta))
        self.assertEqual(tuple(got), METHODS)
        global_weight, *bands = ref.freeze()
        np.testing.assert_allclose(got["global_blend"], global_weight * delta)
        np.testing.assert_allclose(got["band_blend"],
                                   np.einsum("k,kij->ij", bands, components(delta)), atol=1e-12)

    def test_physical_cutoffs_and_low_frequency_ablations(self):
        for rate in (1, 4, 6):
            # Exact 12 h and 48 h tones must both fall in the middle band.
            hours = np.arange(96 * rate)[None, :] / rate
            slow = 1 + np.cos(2 * np.pi * hours / 96)
            middle = np.cos(2 * np.pi * hours / 48) + np.cos(2 * np.pi * hours / 12)
            fast = np.cos(2 * np.pi * hours / 4)
            d = slow + middle + fast
            y = 1.6 * slow + .4 * middle + .2 * fast
            rule = fit(y, np.zeros_like(d), d, rate)
            got = dict(corrections(rule, d))
            rest = .4 * middle + .2 * fast
            np.testing.assert_allclose(got["band_blend"], slow + rest, atol=1e-12)
            np.testing.assert_allclose(got["exp18_freeze_low"], rest, atol=1e-12)
            # Ridge must act before clipping the unconstrained value 1.6.
            np.testing.assert_allclose(got["exp19_regularize_low"], .8 * slow + rest,
                                       atol=1e-12)

    def test_adaptive_partition_recovery_even_and_odd(self):
        rng = np.random.default_rng(23)
        for h in (95, 96):
            d = rng.normal(size=(20, h))
            gain = np.repeat([.1, .85, .3], [6, 9, h // 2 + 1 - 15])
            y = np.fft.irfft(np.fft.rfft(d) * gain, n=h)
            rule = fit(y, np.zeros_like(d), d)
            self.assertEqual(rule["adaptive_cuts"], [6, 15])
            got = dict(corrections(rule, d))
            np.testing.assert_allclose(got["exp20_adaptive_bands"], y, atol=1e-12)
            self.assertGreater(np.mean((got["band_blend"] - y)**2), 1e-4)

    def test_multiscale_partial_last_block(self):
        d = np.random.default_rng(10).normal(size=(8, 106))

        def block_means(n):
            blocks = np.split(d, np.arange(n, d.shape[1], n), axis=1)
            return np.hstack([np.broadcast_to(x.mean(axis=1, keepdims=True), x.shape)
                              for x in blocks])

        a, b = block_means(48), block_means(12)
        y = .35 * a + .85 * (b - a) + .05 * (d - b)
        rule = fit(y, np.zeros_like(d), d)
        np.testing.assert_allclose(rule["weights"]["exp21_multiscale"], [.35, .85, .05])
        np.testing.assert_allclose(dict(corrections(rule, d))["exp21_multiscale"], y, atol=1e-12)

    def test_lead_weights_and_box_constraints(self):
        d = np.random.default_rng(18).normal(size=(20, 192))
        target = np.array([[.1, .2, .6], [0, .6, 1], [.8, .4, .9], [.2, .05, .35]])
        bands = np.stack(components(d))
        y = np.einsum("ik,kni->ni", np.repeat(target, 48, axis=0), bands)
        rule = fit(y, np.zeros_like(d), d)
        np.testing.assert_allclose(rule["weights"]["exp22_lead_bands"], target, atol=1e-12)
        np.testing.assert_allclose(dict(corrections(rule, d))["exp22_lead_bands"], y, atol=1e-12)
        # Drive two weights outside the box. Check constrained SSE optimality
        # by the sign of the derivative at each active constraint.
        y = -bands[0] + 1.5 * bands[1] + .3 * bands[2]
        rule = fit(y, np.zeros_like(d), d)
        pred = dict(corrections(rule, d))["exp22_lead_bands"]
        for k, w in enumerate(np.asarray(rule["weights"]["exp22_lead_bands"])):
            sl = slice(k * 48, (k + 1) * 48)
            grad = np.einsum("kij,ij->k", bands[:, :, sl], (pred - y)[:, sl])
            self.assertTrue((grad[w < 1] >= -1e-9).all())
            self.assertTrue((grad[w > 0] <= 1e-9).all())

    def test_degenerate_and_invalid_inputs(self):
        z = np.zeros((2, 192))
        rule = fit(z + 1, z, z)
        for key, out in corrections(rule, z + 1):
            np.testing.assert_array_equal(out, z, err_msg=key)
        self.assertRaises(ValueError, FrequencyCalibration, 47, 4)
        cal = FrequencyCalibration(192)
        self.assertRaises(ValueError, cal.freeze)
        self.assertRaises(ValueError, cal.update, z, z, z + np.nan)
        self.assertRaises(ValueError, cal.update, z[:, :32], z[:, :32], z[:, :32])
        cal.update(z, z, z)
        cal.freeze()
        self.assertRaises(ValueError, cal.update, z, z, z)
        self.assertRaises(ValueError, dict, corrections(rule, z[:, :32]))
        rule["weights"]["exp22_lead_bands"][0][0] = 1.1
        self.assertRaises(ValueError, dict, corrections(rule, z))

    def test_constant_correction_keeps_unobserved_bands_off(self):
        z = np.zeros((12, 93))
        y = np.random.default_rng(14).normal(size=z.shape)
        rule = fit(y, z, z + 1)
        w = np.asarray(rule["weights"]["exp22_lead_bands"])
        np.testing.assert_array_equal(w[:, 1:], 0.)


if __name__ == "__main__":
    unittest.main()
