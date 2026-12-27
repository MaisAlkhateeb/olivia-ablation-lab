import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json

from olivia_lab.bootstrap import checkpoint, digest, activate
from olivia_lab.experiment import effective_batch, controls, main


class TestPolicy(unittest.TestCase):
    def test_batch(self):
        self.assertEqual(effective_batch(651,2048,"few"),217)
        self.assertEqual(effective_batch(4500,2048,"full"),2048)
        self.assertEqual(controls(["pool_multiscale","pool_64"]),["baseline","pool_64","pool_multiscale"])
        self.assertRaises(ValueError,effective_batch,0,2048,"few")

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"state.pt"
            file.write_bytes(b"state")
            (file.parent/"done.json").write_text(json.dumps(dict(weights=file.name,sha256=digest(file))))
            self.assertEqual(checkpoint(d)[0],file)
            file.write_bytes(b"changed")
            self.assertRaises(ValueError,checkpoint,d)


class MiniTest(unittest.TestCase):
    def test_pipeline(self):
        """Real Olivia classes with fewer layers, smaller transforms and artificial splits."""
        import torch
        from olivia_lab import data, model
        activate()
        from models.Olivia import Model
        torch.set_num_threads(1)
        cfg = SimpleNamespace(head_type="prediction",data="CI",c_in=1,seq_len=128,
                pred_len=96,label_len=48,patch_len=32,stride=32,d_model=256,e_layers=1,
                d_layers=1,domain_len=32,horizon_lengths=[1,96])
        splits = []
        class Toy:
            n_timepoint = 3
            n_var = 2
            def __init__(self,flag):
                splits.append(flag)
                g = torch.Generator().manual_seed(["train","val","test"].index(flag))
                self.x = torch.randn(6,128,1,generator=g)
                self.y = torch.randn(6,144,1,generator=g)
            def __len__(self):
                return 6
            def __getitem__(self,i):
                return self.x[i], self.y[i], 0, 0
        def build(h,state,device):
            net = Model(cfg)
            model.restore(net,state)
            return net.to(device)
        with tempfile.TemporaryDirectory() as folder, patch.object(data,"make_dataset",
                lambda root,name,flag,*args:Toy(flag)), patch.object(model,"model",build), patch.object(
                data,"prepare",lambda r,n:{"sha256":digest(data.dataset_path(r,n))}):
            root = Path(folder)
            source = root/"init.pt"
            torch.save(Model(cfg).state_dict(),source)
            csv = data.dataset_path(root,"ETTh2")
            csv.parent.mkdir()
            csv.write_text("toy experiment")
            args = ["--root",folder,"--source",str(source),"--device","cpu",
                    "--horizons","96","--batch","3","--eval-batch","4",
                    "--variants","lambda_010","pool_multiscale"]
            main(["fit"]+args)
            main(["fit"]+args)
            main(["lock"]+args)
            self.assertNotIn("test",splits)
            self.assertRaises(ValueError,main,["fit"]+args)
            main(["test"]+args)
            self.assertEqual(splits.count("test"),1)
            self.assertEqual(len(list(root.rglob("test.json"))),4)
            from olivia_lab.report import report
            records = report(root/"studies"/"pilot")
            self.assertTrue(records)
            csv.write_text("tamper")
            self.assertRaises(ValueError,main,["test"]+args)
