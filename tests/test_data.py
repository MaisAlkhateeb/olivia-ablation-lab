"""All fixtures are generated offline. No test hits Zenodo, Hugging Face or GitHub."""
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from olivia_lab import data


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "input"
        self.input.mkdir()

    def test_registry(self):
        self.assertEqual(len(data.resolve("paper")), 6)
        self.assertNotIn("ETTm1", data.resolve("paper"))
        self.assertEqual(data.resolve(["all", "ETTh2"]), data.DATASETS)
        self.assertEqual(data.resolve(["weather", "ettH1"]), ("Weather", "ETTh1"))
        self.assertEqual(len(set(data.GIFT_ALL)), 28)
        self.assertEqual(len(data.GIFT), 7)
        self.assertEqual(len(data.GLUONTS), 6)
        with self.assertRaises(ValueError):
            data.resolve(["../../etc"])
        with self.assertRaises(ValueError):
            data.prepare_external(self.root, "gift", ["../etc"])

    def test_counts(self):
        self.assertEqual(data.window_counts("ETTh2", 192)["test"], 18823)
        self.assertEqual(data.window_counts("ETTh2", 720, 10),
                         {"train": 651, "val": 15127, "test": 15127})
        self.assertEqual(data.split_lengths("ETTm2"), (34560, 11520, 11520))
        for name in ("Weather", "Traffic", "Electricity"):
            self.assertEqual(sum(data.split_lengths(name)), data.PANELS[name].rows)
        for name in data.DATASETS:
            for h in [96, 192, 336, 720]:
                self.assertGreater(min(data.window_counts(name, h, 10).values()), 0)

    def test_original_loader_and_cache(self):
        from olivia_lab.bootstrap import activate
        activate()
        start = datetime(2016, 7, 1)
        with (self.input / "ETTh2.csv").open("w") as f:
            f.write("date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT\n")
            for j in range(17420):
                f.write(f"{start + timedelta(hours=j)},{j},{-j},1,2,3,4,5\n")
        m = data.prepare(self.root, "ETTh2", self.input)
        self.assertFalse(m["matches_reference_sha256"])
        self.assertEqual(m, data.prepare(self.root, "ETTh2"))
        train = data.make_dataset(self.root, "ETTh2", "train", 720, 10)
        self.assertEqual(len(train), 651)
        self.assertEqual(train.scaler.mean_[0], 4319.5)  # Full train portion, even in 10% mode.
        self.assertEqual(train[0][0].shape, (512, 1))
        self.assertEqual(train[0][1].shape, (48+720, 1))
        self.assertEqual(train[0][0][1, 0], train[1][0][0, 0])
        self.assertEqual(train[0][0][0, 0], -train[train.n_timepoint][0][0, 0])
        test = data.make_dataset(self.root, "ETTh2", "test", 192)
        self.assertEqual(len(test), 18823)
        data.dataset_path(self.root, "ETTh2").write_text("tampered")
        with self.assertRaises(ValueError):
            data.prepare(self.root, "ETTh2")

    def test_invalid_import(self):
        file = self.input / "weather.csv"
        with patch.dict(data.PANELS, Weather=data.Panel(file.name, 1, 1, 10)):
            for body in ("date,x\n2020-01-01,NaN\n", "date,x\n", "date,x,x\n2020-01-01,0,0\n"):
                file.write_text(body)
                with self.assertRaises(ValueError):
                    data.prepare(self.root, "Weather", self.input)
            self.assertFalse(data.dataset_path(self.root, "Weather").exists())
            (self.input / "dup").mkdir()
            (self.input / "dup/weather.csv").write_text("date,x\n2020-01-01,0\n")
            with self.assertRaises(ValueError):
                data.prepare(self.root, "Weather", self.input)

    def test_monash_gluonts_conversion(self):
        from gluonts.dataset.common import load_datasets
        tsf = self.input / "series.tsf"
        tsf.write_text("@attribute series_name string\n@attribute start_timestamp date\n"
                       "@frequency half_hourly\n@missing false\n@equallength true\n@data\n"
                       "T1:2014-01-01 00-00-00:" + ",".join(str(n) for n in range(60)) + "\n")
        out = self.root / "out"
        data._convert_monash(tsf, out, "30min", 48, 1)
        archive = load_datasets(metadata=out, train=out/"train", test=out/"test")
        self.assertEqual(archive.metadata.prediction_length, 48)
        self.assertEqual(len(next(iter(archive.train))["target"]), 12)
        self.assertEqual(len(next(iter(archive.test))["target"]), 60)

    def test_gift_frequencies_and_reuse(self):
        from datasets import Dataset, load_from_disk

        def download(repo_id, local_dir, **kw):
            self.assertEqual(repo_id, "Salesforce/GiftEval")
            self.assertEqual(kw["revision"], data.GIFT_REV)
            for sub in ["5T", "H"]:
                dataset = Dataset.from_dict({"target": [[1., 2., 3.]]})
                dataset.save_to_disk(str(Path(local_dir)/"bizitobs_l2c"/sub))

        with patch("huggingface_hub.snapshot_download", side_effect=download) as call:
            path, = data.prepare_external(self.root, "gift", ["bizitobs_l2c"])
            data.prepare_external(self.root, "gift-all", ["bizitobs_l2c"])
            call.assert_called_once()
        names = data.gift_paths(self.root, "bizitobs_l2c")
        self.assertEqual([p.name for p in names], ["5T", "H"])
        self.assertEqual(len(load_from_disk(str(names[1]))), 1)
        self.assertEqual(json.loads((path/"olivia_source.json").read_text())["revision"], data.GIFT_REV)
        (names[0]/"state.json").write_text('{"broken": true}')
        with self.assertRaises(ValueError):
            data.prepare_external(self.root, "gift", ["bizitobs_l2c"])


if __name__ == "__main__":
    unittest.main()
