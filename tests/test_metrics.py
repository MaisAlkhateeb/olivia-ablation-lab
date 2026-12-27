import unittest
import numpy as np
from olivia_lab.metrics import Calibration, Paired, select
from olivia_lab.bootstrap import verify


class MetricTests(unittest.TestCase):
    def test_upstream(self):
        verify()

    def test_selector(self):
        h = [dict(epoch=i, mse=m, recon=r) for i,(m,r) in enumerate([(1,4),(2,3),(3,1)])]
        self.assertEqual(select(h), dict(joint=2,forecast=1,fallback=0))

    def test_streaming(self):
        rng = np.random.default_rng(11)
        y, z = rng.normal(size=(2, 21, 96))
        train = z+2*(y-z)
        c = Calibration()
        for s in (slice(0,9),slice(9,None)):
            c.update(y[s],z[s],train[s])
        np.testing.assert_allclose(c.freeze(), [.5]*4)
        p = Paired(96, 3, 7, c.freeze())
        for i in range(0,21,4):
            p.update(y[i:i+4],z[i:i+4],train[i:i+4])
        scores, diag = p.result()
        self.assertLess(scores["band_blend"]["mse"], 1e-20)
        self.assertAlmostEqual(scores["trained"]["mse"], np.mean((train-y)**2))
        self.assertAlmostEqual(diag["delta_mse"],0.)

    def test_degenerate(self):
        z = np.ones((2,96))
        c = Calibration()
        c.update(z,z,z)
        self.assertEqual(c.freeze(), [0.]*4)
        self.assertRaises(ValueError, Paired(96,1,2,c.freeze()).result)
