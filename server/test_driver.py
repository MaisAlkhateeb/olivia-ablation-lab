"""Run from the project root with python3 -m unittest server.test_driver."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from server import driver as d


class ServerDriver(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        base = patch.object(d,"BASE",self.root)
        base.start()
        self.addCleanup(base.stop)
        self.job = self.root/"job"
        self.job.mkdir()
        self.config = dict(model="original",study="pilot192",existing=False,
            settings="full",datasets="ETTh2",seeds="2021",variants="baseline,lambda_010",
            batch=2048,eval_batch=512,horizons="192",attempt=1,card=dict(index="1",name="test",uuid="GPU-test"))
        self.env = patch.dict(d.os.environ,{})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_gpu_allocation(self):
        def fake(cmd,text):
            return "GPU-A\n" if "compute-apps" in cmd[1] else "0, GPU-A, test, 20480, 0\n1, GPU-B, test, 9216, 0\n"
        with patch.object(d.subprocess,"check_output",fake):
            d.os.environ.pop("CUDA_VISIBLE_DEVICES",None)
            cards = d.inventory()
            self.assertEqual(d.choose(cards,"auto")["index"],"1")
            self.assertRaises(RuntimeError,d.choose,cards,"0")
            d.os.environ["CUDA_VISIBLE_DEVICES"]="0"
            self.assertRaises(RuntimeError,d.choose,d.inventory(),"auto")

    def test_no_accidental_restart(self):
        with d.acquire():
            self.assertRaises(RuntimeError,d.acquire)
        with d.acquire():
            pass

    def commands(self, action):
        calls = []
        with patch.object(d,"run",lambda *a,**k:calls.append(list(map(str,a)))), patch.object(d,"bootstrap"):
            d.execute(self.config,self.job,action)
        return calls

    def test_fresh(self):
        commands = self.commands("start")
        self.assertTrue(any("olivia_lab.source" in c and "500" in c for c in commands))
        self.assertTrue(any("fit" in c for c in commands))
        self.assertFalse(any("test" in c or "lock" in c for c in commands))
        self.assertEqual(d.read(self.job/"fitted.json"),self.config)

    def test_existing(self):
        self.config["existing"] = True
        self.assertRaises(ValueError,d.source_args,self.config)
        path = self.root/"import/tuned.pth"
        path.parent.mkdir()
        path.touch()
        cmds = self.commands("start")
        self.assertFalse(any("olivia_lab.source" in c for c in cmds))
        self.assertTrue(any("fit" in c and str(path) in c for c in cmds))

    def test_lock_then_evaluate(self):
        self.assertEqual([c[4] for c in self.commands("finish") if "olivia_lab.experiment" in c],["lock","test"])
        lock = self.root/"runs/original/studies/pilot192/lock.json"
        lock.parent.mkdir(parents=True)
        lock.touch()
        self.assertEqual([c[4] for c in self.commands("finish") if "olivia_lab.experiment" in c],["test"])

    def test_archive(self):
        study = self.root/"study"
        study.mkdir()
        (study/"validation.csv").touch()
        (study/"weights.pt").touch()
        (study/"fit.json").touch()
        d.package(self.job,study)
        with ZipFile(self.job/"results.zip") as f:
            self.assertEqual(sorted(f.namelist()),["fit.json","validation.csv"])

    def test_smoke(self):
        commands = self.commands("smoke")
        self.assertTrue(any("olivia_lab.smoke" in c for c in commands))
        self.assertFalse(any("fit" in c or "olivia_lab.source" in c for c in commands))
