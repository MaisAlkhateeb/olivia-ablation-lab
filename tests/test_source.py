"""Offline tests for data selection, provenance, checkpoint conversion and recovery."""
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from olivia_lab import source as s


class SourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_manifest_and_commands(self):
        specs = list(s.downloads())
        self.assertEqual(len({name for name, *_ in specs}), 45)
        self.assertTrue(all(len(h) == 64 for _, _, h, _ in specs))
        self.assertEqual(s.WIND_RANGE[1] - s.WIND_RANGE[0] + 1, 7_397_147 * 4)
        plain = sum(n for _, _, n in s.FAMILIES.values()) + 7_397_147
        npz = sum(np.prod(d) for d, _ in s.PEMS.values())
        self.assertEqual((plain + npz, plain + npz // 3), s.TOTALS)
        self.assertEqual(s.flags("pretrain", 2048)["is_training"], 0)
        self.assertEqual(s.flags("tune", 2048)["learning_rate"], 0.0008)
        self.assertEqual(s.flags("tune", 2048)["batch_size"], 2048)
        self.assertIn("_Olivia_CL_UTSD_", str(s.weight(self.root, "pretrain")))

    def test_range_and_cached_hash(self):
        for status, content in [(206, b"345"), (200, b"01234567")]:
            resp = io.BytesIO(content)
            resp.status = status
            out = io.BytesIO()
            s.stream(resp, out, (3, 5))
            self.assertEqual(out.getvalue(), b"345")
        path = self.root / "cached"
        path.write_bytes(b"verified")
        with patch("urllib.request.urlopen", side_effect=AssertionError("Must use cache")):
            s.fetch(self.root, (path.name, [], s.sha(path), None))

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"), "requires pyarrow")
    def test_arrow_exact_id_excludes_short_wind(self):
        import pyarrow as pa
        family = next(iter(s.FAMILIES))
        data = pa.table({"item_id": [family + "_0_1", "Energy_wind_4_seconds_dataset_0_0"],
                         "target": [[1., 2.], [9.]]})
        with pa.ipc.new_stream(str(self.root / "1g_16.arrow"), data.schema) as stream:
            stream.write_table(data)
        with patch.object(s, "PARTS", {16: "fixture"}):
            groups = s.read_groups(self.root)
        self.assertEqual(list(groups), [family])
        np.testing.assert_array_equal(groups[family][0][1], [1., 2.])

    def test_reuse_and_tampering(self):
        manifest = self.root / "records/dataset.json"
        s.record(manifest, dict(example=True))
        prior = None
        for stage in ("pretrain", "tune"):
            folder = self.root / "source_b2048" / stage
            folder.mkdir(parents=True)
            saved = folder / "weights.pth"
            saved.write_bytes(stage.encode())
            s.record(folder / "done.json", dict(commit=s.COMMIT, stage=stage, source_batch=2048,
                     data_sha256=s.sha(manifest), input_weights_sha256=prior,
                     weights=saved.name, sha256=s.sha(saved)))
            prior = s.sha(saved)
        with patch.object(s, "prepare", side_effect=AssertionError("Unwanted reconstruction")):
            s.main(["--root", str(self.root), "--stage", "all"])
        (self.root / "source_b2048/pretrain/weights.pth").write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            s.existing(self.root, 2048, "tune")

    def test_log_requires_complete_epochs(self):
        log = self.root / "run.log"
        line = "Epoch: {}, Steps: 11295 | Train Loss: 2.4000000 Vali Loss: 2.1800000\n"
        log.write_text(line.format(1))
        with self.assertRaises(ValueError):
            s.validate_log(log, "tune", 11295)
        log.write_text(line.format(1) + line.format(2))
        self.assertEqual(len(s.validate_log(log, "tune", 11295)), 2)
        log.write_text(line.format(1) + line.format(2).replace("2.1800000", "nan"))
        with self.assertRaises(ValueError):
            s.validate_log(log, "tune", 11295)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class SourceTorchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_compatibility_and_patches(self):
        import torch
        from olivia_lab.recovery import install
        src, dst = self.root / "src.pth", self.root / "dst.pth"
        state = {"W_pos": torch.ones(1), "ortho_trans.v": torch.randn(3, 3)}
        torch.save(state, src)
        s.convert_prefix(src, dst)
        for name, tensor in state.items():
            self.assertTrue(torch.equal(s.load(dst)["module." + name], tensor))
        self.assertEqual(len(install(s.verify(), self.root / "copy", ["x.npy"])), 3)
        s.verify()

    def test_interrupt_resume_matches_native_shuffle_and_adamw(self):
        import torch
        from torch.utils.data import DataLoader
        from olivia_lab.recovery import Recovery

        def training(folder, recover, stop_at=None):
            torch.manual_seed(2021)
            net = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout(0.5), torch.nn.Linear(3, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=0.001)
            loader = DataLoader(torch.arange(46).reshape(-1, 2).float(), batch_size=4,
                                shuffle=True, drop_last=True)
            stop = SimpleNamespace(best_score=None, counter=0, early_stop=False, val_loss_min=np.inf)
            if recover:
                r = Recovery(net, opt, SimpleNamespace(lradj="type1"), stop, loader, folder, 2)
            step = r.step if recover else 0
            for epoch in range(r.start if recover else 0, 2):
                total = torch.tensor(r.sum if recover and epoch == r.start else 0.)
                for i, x in (r.batches(epoch) if recover else enumerate(loader)):
                    opt.zero_grad()
                    loss = net(x).square().mean()
                    loss.backward()
                    opt.step()
                    step += 1
                    total += loss.detach()
                    if recover:
                        r.update(epoch, i + 1, step, total)
                    if step == stop_at:
                        return
                stop.best_score, stop.val_loss_min = -np.float32(1.), np.float32(1.)
                torch.save(net.state_dict(), folder / "checkpoint.pth")
                if recover:
                    r.validated(epoch, step, 1.)
            return torch.cat([p.data.flatten() for p in net.parameters()])

        with patch.dict(os.environ, OLIVIA_RECOVERY_ID="run1", OLIVIA_RECOVER_EVERY="1"):
            expected = training(self.root, False)
            training(self.root, True, stop_at=7)
            slots = list((self.root / "recovery").glob("slot_*.json"))
            latest = max(slots, key=lambda p: json.loads(p.read_text())["serial"])
            latest.with_suffix(".pt").write_bytes(b"torn write")
            actual = training(self.root, True)
            self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
