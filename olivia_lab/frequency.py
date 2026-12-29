"""Streaming validation calibration of Olivia's *forecast correction*.

For validation residual e = y - zero and correction d = tuned - zero, solve
min ||e - sum_j a_j P_j d||^2 with 0 <= a_j <= 1. Orthogonal components
need only dot products and energies. Restricting the loss to a subset of
leads breaks orthogonality, so experiment 22 retains the full Gram matrix.
Test inference takes only the frozen JSON rule and d, never target values.
"""
from itertools import product

import numpy as np

from .metrics import Calibration, residuals


METHODS = ("global_blend", "band_blend", "exp18_freeze_low",
           "exp19_regularize_low", "exp20_adaptive_bands",
           "exp21_multiscale", "exp22_lead_bands")


def _fixed_cuts(h, rate):
    """The middle band includes both endpoints, periods 12 through 48 hours."""
    if (not isinstance(h, (int, np.integer)) or not isinstance(rate, (int, np.integer))
            or rate < 1 or h < 12 * rate):
        raise ValueError("Need integer samples per hour >= 1 and at least 12 forecast hours")
    # First middle and first fast rFFT bins. For <=48 h the slow band is DC only.
    return ((h - 1) // (48 * rate) + 1, h // (12 * rate) + 1)


def _bands(spectrum, h, cuts):
    bins = np.arange(spectrum.shape[1])
    labels = np.searchsorted(cuts, bins, side="right")
    return np.stack([np.fft.irfft(spectrum * (labels == j), n=h, norm="ortho")
                     for j in range(3)])


def _scales(d, rate):
    """Nested projections onto block means, anchored at lead 1.

    The final partial block uses its actual length, preserving nesting without
    padding. The two differences are orthogonal to the coarser projections.
    """
    def means(hours):
        width = hours * rate
        starts = np.arange(0, d.shape[1], width)
        sizes = np.minimum(width, d.shape[1] - starts)
        averages = np.add.reduceat(d, starts, axis=1) / sizes
        return np.repeat(averages, sizes, axis=1)

    coarse, medium = means(48), means(12)
    return np.stack((coarse, medium - coarse, d - medium))


def _quarters(h):
    edges = np.linspace(0, h, 5, dtype=int)
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def _weights(dot, energy, total):
    return np.divide(dot, energy, out=np.zeros_like(dot),
                     where=energy > np.finfo(float).eps * total).clip(0, 1)


def _adaptive(dot, energy, fixed):
    """Validation SSE search over every pair of nonempty contiguous cuts."""
    # Parseval lets us score O(H^2) partitions with O(1) work per candidate.
    i, j = np.triu_indices(len(dot) - 1, k=1)
    i, j = i + 1, j + 1

    def segments(values):
        s = np.r_[0., values.cumsum()]
        return np.stack((s[i], s[j] - s[i], s[-1] - s[j]), axis=1)

    c, q = segments(dot), segments(energy)
    a = _weights(c, q, energy.sum())
    gain = (a * (2 * c - a * q)).sum(axis=1)
    # Prefer the fixed cuts in a numerical tie, then the earliest pair.
    best = np.flatnonzero(np.isclose(gain, gain.max(), rtol=1e-12, atol=0))
    ties = best[(i[best] == fixed[0]) & (j[best] == fixed[1])]
    k = ties[0] if len(ties) else best[0]
    return [int(i[k]), int(j[k])], a[k].tolist()


def _joint(gram, dot):
    """Exact three-variable box least squares, including singular faces."""
    # Ignore roundoff-only bands. On a constant validation correction, for
    # example, a tiny FFT artifact cannot identify a nonzero fast-band weight.
    supported = np.diag(gram) > np.finfo(float).eps * gram.trace()
    choices = [(None, 0., 1.) if ok else (0.,) for ok in supported]
    best = np.zeros(3)
    gain = 0.
    for face in product(*choices):
        free = np.array([x is None for x in face])
        a = np.array([0. if x is None else x for x in face])
        if free.any():
            a[free] = np.linalg.lstsq(gram[np.ix_(free, free)],
                                      (dot - gram @ a)[free], rcond=None)[0]
        if np.any((a < 0) | (a > 1)):
            continue
        improvement = a @ (2 * dot - gram @ a)
        if improvement > gain:
            best, gain = a, improvement
    return best


class FrequencyCalibration:
    """Feed matching validation matrices [window, lead], then freeze once."""

    def __init__(self, horizon, samples_per_hour=1):
        self.cuts = _fixed_cuts(horizon, samples_per_hour)
        self.h, self.rate = int(horizon), int(samples_per_hour)
        self.windows = 0
        self.frozen = False
        self.control = Calibration()
        self.dot = np.zeros(self.h // 2 + 1)
        self.energy = np.zeros_like(self.dot)
        self.scale_dot = np.zeros(3)
        self.scale_energy = np.zeros(3)
        self.gram = np.zeros((4, 3, 3))
        self.rhs = np.zeros((4, 3))

    def update(self, y, zero, tuned):
        if self.frozen:
            raise ValueError("Calibration is frozen")
        e, d = residuals(y, zero, tuned)
        if e.shape[1] != self.h or not len(e):
            raise ValueError("Wrong forecast length or empty validation batch")
        self.control.update(y, zero, tuned)
        de = np.fft.rfft(d, norm="ortho")
        ee = np.fft.rfft(e, norm="ortho")
        # Real signals have mirrored spectra except for DC and even-H Nyquist.
        multiplicity = np.full(de.shape[1], 2.)
        multiplicity[0] = 1
        if self.h % 2 == 0:
            multiplicity[-1] = 1
        self.dot += multiplicity * (ee.conj() * de).real.sum(axis=0)
        self.energy += multiplicity * (np.abs(de) ** 2).sum(axis=0)

        scales = _scales(d, self.rate)
        self.scale_dot += np.einsum("kij,ij->k", scales, e)
        self.scale_energy += np.einsum("kij,kij->k", scales, scales)
        bands = _bands(de, self.h, self.cuts)
        for j, leads in enumerate(_quarters(self.h)):
            x = bands[:, :, leads]
            self.gram[j] += np.einsum("aij,bij->ab", x, x)
            self.rhs[j] += np.einsum("aij,ij->a", x, e[:, leads])
        self.windows += len(e)

    def freeze(self):
        if not self.windows:
            raise ValueError("No validation windows")
        total = self.energy.sum()
        dot = np.add.reduceat(self.dot, [0, *self.cuts])
        energy = np.add.reduceat(self.energy, [0, *self.cuts])
        global_weight, *fixed = self.control.freeze()
        # Original metrics.Calibration uses 12/48 *samples*. Keep it exactly
        # on hourly panels and convert to physical hours on sub-hourly ones.
        if self.rate != 1:
            fixed = _weights(dot, energy, total).tolist()
        # Experiment 19 adds ||a_slow P_slow d||^2 to the validation SSE.
        # This doubles the denominator BEFORE clipping and leaves other bands alone.
        regularized = _weights(dot / [2., 1., 1.], energy, total)
        adaptive_cuts, adaptive = _adaptive(self.dot, self.energy, self.cuts)
        weights = {
            "global_blend": [global_weight],
            "band_blend": fixed,
            "exp18_freeze_low": [0., *fixed[1:]],
            "exp19_regularize_low": [float(regularized[0]), *fixed[1:]],
            "exp20_adaptive_bands": adaptive,
            "exp21_multiscale": _weights(self.scale_dot, self.scale_energy, total).tolist(),
            "exp22_lead_bands": [_joint(g, b).tolist() for g, b in zip(self.gram, self.rhs)],
        }
        self.frozen = True
        return dict(horizon=self.h, samples_per_hour=self.rate, validation_windows=self.windows,
                    weights=weights, adaptive_cuts=adaptive_cuts)


def corrections(rule, delta):
    """Yield (method, correction). Add the correction to the zero-shot forecast."""
    h, rate = rule["horizon"], rule["samples_per_hour"]
    fixed = _fixed_cuts(h, rate)
    d = np.asarray(delta, dtype=float)
    if d.ndim != 2 or d.shape[1] != h or not np.isfinite(d).all():
        raise ValueError("Expected finite [window, lead] corrections matching the rule")
    cuts = rule["adaptive_cuts"]
    if (len(cuts) != 2 or not all(isinstance(x, int) for x in cuts)
            or not 0 < cuts[0] < cuts[1] <= h // 2):
        raise ValueError("Invalid adaptive frequency boundaries")
    w = {}
    for name in METHODS:
        shape = (1,) if name == "global_blend" else (4, 3) if name == "exp22_lead_bands" else (3,)
        a = np.asarray(rule["weights"][name], dtype=float)
        if a.shape != shape or not np.all((0 <= a) & (a <= 1)):
            raise ValueError("Invalid coefficients for " + name)
        w[name] = a

    yield "global_blend", d * w["global_blend"][0]
    spec = np.fft.rfft(d, norm="ortho")
    bands = _bands(spec, h, fixed)
    for name in ("band_blend", "exp18_freeze_low", "exp19_regularize_low"):
        yield name, np.einsum("k,kij->ij", w[name], bands)
    a = np.repeat(w["exp20_adaptive_bands"], np.diff([0, *cuts, spec.shape[1]]))
    yield "exp20_adaptive_bands", np.fft.irfft(spec * a, n=h, norm="ortho")
    yield "exp21_multiscale", np.einsum("k,kij->ij", w["exp21_multiscale"], _scales(d, rate))
    out = np.empty_like(d)
    for a, leads in zip(w["exp22_lead_bands"], _quarters(h)):
        out[:, leads] = np.einsum("k,kij->ij", a, bands[:, :, leads])
    yield "exp22_lead_bands", out
