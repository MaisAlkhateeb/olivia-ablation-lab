"""Streaming Experiment 19 and four matched controls, using the pilot equations."""
import numpy as np

from olivia_lab.frequency import _bands, _fixed_cuts, _weights
from olivia_lab.metrics import Calibration as PilotControls, Scores, residuals

TARGET = "exp19_regularize_low"
CONTROLS = ("zero", "forecast", "global_blend", "band_blend")


class Calibration:
    """Fit on validation windows only. Accumulators are independent of panel size."""

    def __init__(self, horizon, samples_per_hour=1):
        self.cuts = _fixed_cuts(horizon, samples_per_hour)
        self.h, self.rate = int(horizon), int(samples_per_hour)
        self.windows = 0
        self.frozen = False
        self.control = PilotControls()
        self.dot = np.zeros(self.h // 2 + 1)
        self.energy = np.zeros_like(self.dot)
        # Undo one-sided rFFT multiplicity, keeping DC and Nyquist single.
        self.mult = np.full_like(self.dot, 2.)
        self.mult[0] = 1.
        if self.h % 2 == 0:
            self.mult[-1] = 1.

    def update(self, y, zero, tuned):
        if self.frozen:
            raise ValueError("Calibration is frozen")
        e, d = residuals(y, zero, tuned)
        if e.shape[1] != self.h or not len(e):
            raise ValueError("Wrong forecast length or empty validation batch")
        self.control.update(y, zero, tuned)
        de = np.fft.rfft(d, norm="ortho")
        ee = np.fft.rfft(e, norm="ortho")
        self.dot += self.mult * (ee.conj() * de).real.sum(axis=0)
        self.energy += self.mult * (np.abs(de) ** 2).sum(axis=0)
        self.windows += len(e)

    def freeze(self):
        if not self.windows:
            raise ValueError("No validation windows")
        total = self.energy.sum()
        dot = np.add.reduceat(self.dot, [0, *self.cuts])
        energy = np.add.reduceat(self.energy, [0, *self.cuts])
        global_weight, *fixed = self.control.freeze()
        # Match the hourly pilot exactly. Else use 12 and 48 hours in physical time.
        if self.rate != 1:
            fixed = _weights(dot, energy, total).tolist()
        # The penalty doubles the slow denominator BEFORE clipping to [0, 1].
        slow = _weights(dot / [2., 1., 1.], energy, total)[0]
        weights = {"global_blend": [global_weight], "band_blend": fixed,
                   TARGET: [float(slow), *fixed[1:]]}
        self.frozen = True
        return dict(horizon=self.h, samples_per_hour=self.rate,
                    validation_windows=self.windows, weights=weights)


class Evaluation:
    """Accumulate matched scores with a read-only copy of the calibrated weights."""

    def __init__(self, rule):
        self.h = rule["horizon"]
        self.cuts = _fixed_cuts(self.h, rule["samples_per_hour"])
        self.weights = {}
        for name, size in (("global_blend", 1), ("band_blend", 3), (TARGET, 3)):
            a = np.array(rule["weights"][name], dtype=float, copy=True)
            if a.shape != (size,) or not np.all((0 <= a) & (a <= 1)):
                raise ValueError("Invalid coefficients for " + name)
            a.setflags(write=False)
            self.weights[name] = a
        self.scores = {name: Scores() for name in (*CONTROLS, TARGET)}

    def update(self, y, zero, tuned):
        e, d = residuals(y, zero, tuned)
        if e.shape[1] != self.h or not len(e):
            raise ValueError("Wrong forecast length or empty evaluation batch")
        self.scores["zero"].update(e)
        self.scores["forecast"].update(e - d)
        self.scores["global_blend"].update(e - d * self.weights["global_blend"][0])
        bands = _bands(np.fft.rfft(d, norm="ortho"), self.h, self.cuts)
        for name in ("band_blend", TARGET):
            self.scores[name].update(e - np.einsum("k,kij->ij", self.weights[name], bands))

    def finish(self, windows):
        if any(s.n != windows * self.h for s in self.scores.values()):
            raise ValueError("Incomplete test coverage")
        return {name: s.result() for name, s in self.scores.items()}
