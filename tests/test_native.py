"""Check native commands, dropped tails and receipts without contacting a service."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from olivia_lab import native as n


class NativeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "ETTh2.csv"
        self.state = self.root / "source.pth"
        self.path.write_text("CSV fixture")
        self.state.write_bytes(b"checkpoint")
        self.few = n.protocol("ETTh2", "few", 720, 2048, n.digest(self.state), n.digest(self.path))

    def test_matrix_and_coverage(self):
        self.assertEqual(len(n.data.DATASETS), 7)
        for name in n.data.DATASETS:
            for setting in n.SETTINGS:
                for h in n.HORIZONS:
                    cfg = n.protocol(name, setting, h, 2048, "s", "d")
                    self.assertGreater(cfg["scored"], 0)
                    self.assertEqual(cfg["scored"] % cfg["batch"], 0)
                    self.assertLess(cfg["available"] - cfg["scored"], cfg["batch"])
        self.assertEqual(self.few["batch"], 217)
        self.assertEqual((self.few["scored"], self.few["available"]), (14973, 15127))
        with self.assertRaises(ValueError):
            n.protocol("ETTh2", "zero", 192, 100_000, "s", "d")

    def test_launcher_flags(self):
        for setting in n.SETTINGS:
            cfg = dict(self.few, setting=setting)
            cmd = n.command(self.root, self.path, cfg)
            opts = dict(zip(cmd[3::2], cmd[4::2]))
            self.assertEqual(opts["--data"], "CI")
            self.assertEqual(opts["--is_training"], str(int(setting != "zero")))
            self.assertEqual(opts["--is_zeroshot"], str(int(setting == "zero")))
            self.assertEqual(opts["--percent"], "10" if setting == "few" else "100")
            self.assertEqual(opts["--pred_len"], "720")
            self.assertEqual(opts["--train_test"], "0")
            self.assertIn("_UTSD_" if setting == "zero" else "_CI_", str(n.output_weight(self.root, cfg)))

    @staticmethod
    def log():
        return ("Epoch: 1, Steps: 3 | Train Loss: 0.5 Vali Loss: 0.6\n"
                "Epoch: 2, Steps: 3 | Train Loss: 0.4 Vali Loss: 0.5\n"
                "test shape: (69, 217, 720, 1) (69, 217, 720, 1)\n"
                "test shape: (14973, 720, 1) (14973, 720, 1)\n"
                "mse:0.42, mae:0.43\n")

    def test_bad_log_rejected(self):
        log = self.root / "run.log"
        for before, after in [("14973", "14972"), ("Steps: 3", "Steps: 4"), ("0.42", "nan")]:
            log.write_text(self.log().replace(before, after))
            with self.assertRaises(ValueError):
                n.parse_log(log, self.few)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_receipt_and_no_overwrite(self):
        def fixture(cmd, job, env):
            (job / "run.log").write_text(self.log())
            saved = n.output_weight(job, self.few)
            saved.parent.mkdir(parents=True)
            saved.write_bytes(b"finetuned")

        def run(cfg):
            return n.run_one(self.root, n.verify(), self.path, self.state, cfg, 1)

        with patch("torch.cuda.is_available", return_value=True), patch(
                "torch.cuda.get_device_name", return_value="fixture"), patch.object(
                n, "load", return_value={}), patch.object(n, "execute", side_effect=fixture) as execute:
            first = run(self.few)
            self.assertEqual(run(self.few), first)
            self.assertEqual(execute.call_count, 1)
            path = self.root / "native/ETTh2/few/h720_b217/done.json"
            self.assertEqual(json.loads(path.read_text()), first)
            self.assertEqual(first["mse"], .42)
            with self.assertRaises(ValueError):
                run(dict(self.few, source="different"))
            (path.parent / first["weights"]).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                run(self.few)


if __name__ == "__main__":
    unittest.main()
