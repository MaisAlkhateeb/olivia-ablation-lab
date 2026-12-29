"""No GPU, network, pilot data or model weights are needed for these checks."""
import csv
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from olivia_lab import frequency_study as fs
from olivia_lab.bootstrap import digest, write_json
from olivia_lab.experiment import lab_revision, read
from olivia_lab.metrics import Calibration, select


class Chronology(unittest.TestCase):
    def test_validation_then_fresh_prediction_stream(self):
        # Replace only the neural forward pass and data access. The stored
        # validation control, correction calibration and scoring are real.
        val, test = np.random.default_rng(45).normal(size=(2,3,11,192))
        control = Calibration()
        control.update(*val)
        item = dict(path="arm", horizon=192, seed=1, variant="baseline",
                    epoch=2, samples_per_hour=1, windows=11)
        calls = []

        def forward(zero,model,ds,h,bs,device,collector):
            for pos in range(0,len(ds),bs):
                collector.update(*ds[pos:pos+bs].transpose(1,0,2))

        def split(root,item,validation):
            calls.append(validation)
            return (val if validation else test).transpose(1,0,2)

        fake = SimpleNamespace(seed_all=lambda *_:None,model=lambda *_:object(),
                               restore=lambda net,p:self.assertEqual(p.name,"epoch2.pt"))
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"olivia_lab.model":fake}), \
                patch.object(fs,"configure"), patch.object(fs,"dataset",split), \
                patch.object(fs.experiment,"pairs",forward):
            root = Path(temp)
            write_json(root/"arm"/"fit.json",dict(spec=dict(eval_batch=5),
                       val_windows=11, coefficients=control.freeze()))
            rule = fs.run_one(root,root,item,None,"cpu")
            self.assertEqual(calls,[True])
            scores = fs.run_one(root,root,item,None,"cpu",rule)
            self.assertEqual(calls,[True,False])
            self.assertAlmostEqual(scores["zero"]["mse"],np.mean((test[0]-test[1])**2))
            self.assertEqual(len(scores),9)

    def test_tail_endpoints_and_channels(self):
        p = fs.period("ETTh2", 192)
        self.assertEqual((p["start"],p["end"],p["windows"]), (14400,17420,19803))
        x = np.arange(17420)[:,None] + 100000*np.arange(7)
        class TrainingScaler:
            def transform(self, a):
                return a - 10
        ds = fs.Tail(x,TrainingScaler(),14400,17420,192)
        self.assertEqual(len(ds),19803)
        self.assertEqual(ds[0][0][-1,0],14399-10)
        self.assertEqual(ds[0][1][0,0],14400-10)
        self.assertEqual(ds[2829][1][0,0],114400-10)
        self.assertEqual(ds[len(ds)-1][1][-1,0],617419-10)
        self.assertRaises(IndexError,ds.__getitem__,len(ds))
        self.assertRaises(ValueError,fs.period,"ETTm2",192)
        for name in ("ETTh1","Electricity","Weather","ETTm1"):
            self.assertEqual(fs.period(name,192)["windows"],fs.data.window_counts(name,192)["test"])

    def test_scoring_includes_partial_batch(self):
        rng = np.random.default_rng(1234)
        y, z, t = rng.normal(size=(3,13,192))
        cal = fs.FrequencyCalibration(192)
        cal.update(y[:6],z[:6],t[:6])
        rule = cal.freeze()
        ev = fs.Evaluation(rule)
        ev.update(y[6:11],z[6:11],t[6:11])
        self.assertRaises(ValueError,ev.finish,7)
        ev.update(y[11:],z[11:],t[11:])
        scores = ev.finish(7)
        self.assertEqual(set(scores),set(fs.ALL))
        w = rule["weights"]["global_blend"][0]
        error = y[6:] - (z[6:] + w*(t[6:]-z[6:]))
        self.assertAlmostEqual(scores["global_blend"]["mse"], np.mean(error**2))
        self.assertAlmostEqual(scores["global_blend"]["mae"], np.mean(abs(error)))


class FrozenStudy(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.src = self.root/"studies"/"pilot192"
        self.out = self.root/"frequency"/"pilot192"
        self.register("ETTh2")
        self.calls = []
        for name, fake in (("preflight",lambda *args:None), ("run_one", self.predict)):
            mock = patch.object(fs,name,fake)
            mock.start()
            self.addCleanup(mock.stop)

    def register(self,name):
        rel = name+"/h192/full/s2021/baseline"
        self.fit = self.src/rel/"fit.json"
        spec = dict(dataset=name,horizon=192,setting="full",variant="baseline",
                    seed=2021,batch=2048,source="test",code=lab_revision())
        hist = [dict(epoch=0,mse=.3,recon=.2),dict(epoch=1,mse=.2,recon=.1)]
        write_json(self.fit,dict(spec=spec,history=hist,selected=select(hist)))
        write_json(self.src/"lock.json",dict(source="test",code=lab_revision(),
                   entries=[dict(path=rel,fit_sha=digest(self.fit))]))

    def predict(self,root,project,item,state,device,rule=None):
        self.calls.append("fit rule" if rule is None else "test")
        if rule is None:
            return {"placeholder":1}
        self.assertEqual(rule,{"placeholder":1})
        return {k:dict(mse=.50 if k=="global_blend" else .40,mae=.3,
                       scalars=item["windows"]*192) for k in fs.ALL}

    def stage(self, name):
        fs.execute(name,self.root,"pilot192")

    def test_lock_and_reuse(self):
        # Existing pilot test receipts must be ignored, never updated.
        old = self.fit.with_name("test.json")
        old.write_text("pilot test")
        self.assertRaises(ValueError,self.stage,"test")
        self.stage("calibrate")
        self.stage("calibrate")
        self.assertFalse((self.out/"scores.csv").exists())
        self.assertRaises(FileNotFoundError,self.stage,"report")
        self.stage("test")
        self.stage("test")
        self.stage("report")
        self.assertEqual(self.calls,["fit rule","test"])
        self.assertEqual(old.read_text(),"pilot test")
        with (self.out/"paired.csv").open() as f:
            pairs = [r for r in csv.DictReader(f) if r["control"]=="global_blend"]
        self.assertEqual(len(pairs),6)
        self.assertAlmostEqual(float(pairs[-1]["gain_pct_mse"]),20)
        with ZipFile(self.out/"results.zip") as z:
            self.assertEqual(set(z.namelist()),{"scores.csv","summary.csv","paired.csv","lock.json"})

    def test_tamper_and_contamination(self):
        self.stage("calibrate")
        lock = self.out/"lock.json"
        frozen = read(lock)
        next(iter(frozen["rules"].values()))["placeholder"] = 2
        write_json(lock,frozen)
        self.assertRaises(ValueError,self.stage,"test")
        self.fit.write_text("{}")
        self.assertRaises(ValueError,self.stage,"plan")
        self.register("ETTh1")
        self.fit.with_name("test.json").write_text("{}")
        self.assertRaises(ValueError,self.stage,"plan")
        self.assertEqual(self.calls,["fit rule"])


if __name__ == "__main__":
    unittest.main()
