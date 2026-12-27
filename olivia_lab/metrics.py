"""Streaming, paired scores. All sums use float64. Frequencies are in samples."""
import numpy as np


def components(a):
    h = a.shape[-1]
    k = np.arange(h // 2 + 1)
    spec = np.fft.rfft(a, axis=-1, norm="ortho")
    masks = (48*k < h, (48*k >= h) & (12*k <= h), 12*k > h)
    return [np.fft.irfft(spec*m, n=h, axis=-1, norm="ortho") for m in masks]


def residuals(y, zero, tuned):
    if y.shape != zero.shape or y.shape != tuned.shape or y.ndim != 2:
        raise ValueError("Expect matching [window, lead] matrices")
    e = np.subtract(y, zero, dtype=np.float64)
    d = np.subtract(tuned, zero, dtype=np.float64)
    if not np.isfinite(e).all() or not np.isfinite(d).all():
        raise ValueError("Nonfinite forecast")
    return e, d


class Calibration:
    """Call update on validation only. Store four cross products and norms."""
    def __init__(self):
        self.dot = np.zeros(4)
        self.norm = np.zeros(4)

    def update(self, y, zero, tuned):
        e, d = residuals(y, zero, tuned)
        for i, (eb, db) in enumerate(zip([e]+components(e), [d]+components(d))):
            self.dot[i] += (eb*db).sum()
            self.norm[i] += (db*db).sum()

    def freeze(self):
        a = np.divide(self.dot, self.norm, out=np.zeros(4),
                      where=self.norm > np.finfo(float).eps * self.norm[0])
        return a.clip(0, 1).tolist()


class Scores:
    def __init__(self):
        self.n = self.sse = self.sae = 0

    def update(self, e):
        self.n += e.size
        self.sse += float(np.square(e, dtype=np.float64).sum())
        self.sae += float(np.abs(e).sum(dtype=np.float64))

    def result(self):
        if self.n == 0 or not np.isfinite(self.sse):
            raise ValueError("No valid observations")
        mse, mae = self.sse/self.n, self.sae/self.n
        return dict(mse=mse, mae=mae, var_abs=mse-mae**2, scalars=self.n)


class Paired:
    """Run on ordered channel-major windows without holding the full prediction matrix."""
    def __init__(self, h, channels, origins, rule):
        self.h, self.origins, self.rule = h, origins, np.asarray(rule)
        if self.rule.shape != (4,) or not np.all((self.rule >= 0) & (self.rule <= 1)):
            raise ValueError("Invalid frozen coefficients")
        self.pos = 0
        self.scores = {s: Scores() for s in ("zero","trained","global_blend","band_blend")}
        self.lead, self.channel, self.band = np.zeros(h), np.zeros(channels), np.zeros(3)
        self.energy = self.cross = 0.
        self.by_origin = np.zeros(origins)

    def update(self, y, zero, tuned):
        e, d = residuals(y, zero, tuned)
        if e.shape[1] != self.h:
            raise ValueError("Wrong forecast length")
        change = d*d - 2*e*d
        self.energy += float((d*d).sum())
        self.cross += float((-2*e*d).sum())
        self.lead += change.sum(0)
        idx = np.arange(self.pos, self.pos+len(y))
        np.add.at(self.channel, idx//self.origins, change.sum(1))
        np.add.at(self.by_origin, idx%self.origins, change.sum(1))
        self.pos += len(y)
        mix = e.copy()
        for i, (eb, db) in enumerate(zip(components(e),components(d))):
            self.band[i] += (db*db - 2*eb*db).sum()
            mix -= self.rule[i+1]*db
        for method, err in zip(self.scores, (e, e-d, e-self.rule[0]*d, mix)):
            self.scores[method].update(err)

    def result(self):
        if self.pos != self.origins*len(self.channel):
            raise ValueError("Incomplete evaluation coverage")
        n = self.pos*self.h
        scores = {k:v.result() for k,v in self.scores.items()}
        delta = scores["trained"]["mse"] - scores["zero"]["mse"]
        for a in (self.lead, self.channel, self.band, self.by_origin,
                  np.array([self.energy, self.cross])):
            np.testing.assert_allclose(a.sum()/n, delta, atol=1e-10, rtol=1e-7)
        detail = dict(delta_mse=delta, correction_energy=self.energy/n, cross_term=self.cross/n,
                      lead_contribution=(self.lead/n).tolist(),
                      channel_contribution=(self.channel/n).tolist(),
                      band_contribution=(self.band/n).tolist())
        return scores, detail


def select(history):
    """All selectors see the SAME complete validation windows. Earliest epoch wins ties."""
    if len(history) < 2 or [r["epoch"] for r in history] != list(range(len(history))):
        raise ValueError("Need epoch zero and one or more trained states")
    if not all(np.isfinite([r["mse"],r["recon"]]).all() for r in history):
        raise ValueError("Invalid validation score")
    return {"joint": min(history[1:],key=lambda r:r["mse"]+r["recon"])["epoch"],
            "forecast": min(history[1:],key=lambda r:r["mse"])["epoch"],
            "fallback": min(history,key=lambda r:r["mse"])["epoch"]}
