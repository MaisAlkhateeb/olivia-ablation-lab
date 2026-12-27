"""Download or import the Olivia TSLib panels, and optional external benchmarks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

ETT_REV = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
PILE_REV = "2cc8d1cff846915f9f35020ccdec2f4a6c4da630"
GIFT_REV = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
_ETT = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{ETT_REV}/ETT-small"
_PILE = f"https://huggingface.co/datasets/AutonLab/Timeseries-PILE/resolve/{PILE_REV}/forecasting/autoformer"


@dataclass(frozen=True)
class Panel:
    filename: str
    rows: int
    channels: int
    minutes: int
    sha256: str | None = None

    @property
    def url(self):
        base = _ETT if self.filename.startswith("ETT") else _PILE
        return f"{base}/{self.filename}"


PANELS = {
    "ETTh1": Panel("ETTh1.csv", 17420, 7, 60),
    "ETTh2": Panel("ETTh2.csv", 17420, 7, 60, "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"),
    "ETTm1": Panel("ETTm1.csv", 69680, 7, 15),
    "ETTm2": Panel("ETTm2.csv", 69680, 7, 15),
    "Weather": Panel("weather.csv", 52696, 21, 10),
    "Electricity": Panel("electricity.csv", 26304, 321, 60, "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad"),
    "Traffic": Panel("traffic.csv", 17544, 862, 60, "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16"),
}
DATASETS = tuple(PANELS)
PAPER_DATASETS = tuple(n for n in DATASETS if n != "ETTm1")
GIFT = ("M_DENSE", "LOOP_SEATTLE", "SZ_TAXI", "bizitobs_application",
        "bizitobs_l2c", "bizitobs_service", "jena_weather")
GIFT_ALL = GIFT + (
    "bitbrains_fast_storage", "bitbrains_rnd", "car_parts_with_missing",
    "covid_deaths", "electricity", "ett1", "ett2", "hierarchical_sales",
    "hospital", "kdd_cup_2018_with_missing", "m4_daily", "m4_hourly", "m4_monthly",
    "m4_quarterly", "m4_weekly", "m4_yearly", "restaurant", "saugeenday",
    "solar", "temperature_rain_with_missing", "us_births",
)
GLUONTS = ("solar_nips", "elecdemand", "fred_md", "wiki2000_nips", "m4_hourly", "oikolab_weather")
EXTERNAL = {"gift": GIFT, "gift-all": GIFT_ALL, "gluonts": GLUONTS}


def resolve(names):
    """Return canonical dataset names. 'paper' selects the six in Tables 9 and 12."""
    if isinstance(names, str):
        names = [names]
    aliases = {n.lower(): (n,) for n in DATASETS}
    aliases.update(all=DATASETS, paper=PAPER_DATASETS)
    try:
        return tuple(dict.fromkeys(n for name in names for n in aliases[name.lower()]))
    except KeyError as e:
        raise ValueError(f"Unknown panel {e.args[0]!r}. Choose from {DATASETS}, all or paper.") from e


def dataset_path(root, name):
    return Path(root) / "benchmarks" / PANELS[name].filename


def split_lengths(name):
    """Train, validation and test target lengths before windowing."""
    if name.startswith("ETTh"):
        return 8640, 2880, 2880
    if name.startswith("ETTm"):
        return 34560, 11520, 11520
    n = PANELS[name].rows
    train, test = int(n * 0.7), int(n * 0.2)
    return train, n - train - test, test


def window_counts(name, horizon, percent=100):
    """Exact channel-independent example counts for context 512 and stride 1."""
    if not 1 <= percent <= 100 or horizon < 1:
        raise ValueError("Expected a positive horizon and training percent in [1,100]")
    train, val, test = split_lengths(name)
    spans = ((train - 512) * percent // 100, val, test)
    return {s: PANELS[name].channels * max(0, n - horizon + 1)
            for s, n in zip(("train", "val", "test"), spans)}


def _hash(path, digest=None):
    digest = digest or hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url, target):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "olivia-ablation-lab/1.0"}),
                         timeout=120) as response, target.open("wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
                if response.headers.get("Content-Length") and f.tell() != int(response.headers["Content-Length"]):
                    raise IOError("Truncated download")
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _inspect(path, name):
    spec = PANELS[name]
    n = gaps = 0
    last = None
    with path.open(newline="", encoding="utf-8-sig") as f:
        table = csv.reader(f)
        header = next(table, [])
        if (len(header) != spec.channels + 1 or header[0] != "date"
                or len(set(header)) != len(header) or "" in header):
            raise ValueError(f"{name}: expected date followed by {spec.channels} distinct columns")
        if name.startswith("ETT") and header[1:] != ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]:
            raise ValueError(f"{name}: unexpected ETT variable order")
        for n, row in enumerate(table, 1):
            if len(row) != len(header) or not all(math.isfinite(float(v)) for v in row[1:]):
                raise ValueError(f"{name}: wrong width or nonfinite value at CSV line {n+1}")
            stamp = datetime.fromisoformat(row[0])
            if last is not None and (stamp - last).total_seconds() != spec.minutes * 60:
                gaps += 1
            last = stamp
    if n != spec.rows or (gaps and name.startswith("ETT")):
        raise ValueError(f"{name}: expected {spec.rows} rows, got {n} with {gaps} irregular intervals")
    return {"columns": header[1:], "rows": n, "step_minutes": spec.minutes,
            "irregular_intervals": gaps, "split_lengths": list(split_lengths(name))}


def _local_file(folder, spec):
    folder = Path(folder)
    found = [p for p in folder.rglob("*.csv") if p.name.lower() == spec.filename.lower()
             and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(folder.resolve())]
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {spec.filename} under {folder}. Found {len(found)}")
    return found[0]


def prepare(root, name, source_dir=None):
    """Stage one panel and verify its hash on every reuse. No implicit data replacement."""
    spec = PANELS[name]
    dest = dataset_path(root, name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    record = dest.with_suffix(".json")
    if dest.is_symlink() or record.is_symlink():
        raise ValueError(f"Refusing linked cache entry for {name}")
    if dest.exists() or record.exists():
        if not (dest.is_file() and record.is_file()):
            raise ValueError(f"Incomplete {name} cache at {dest.parent}. Move the partial entry aside first.")
        result = json.loads(record.read_text())
        if result["sha256"] != _hash(dest) or result["name"] != name or result["filename"] != spec.filename:
            raise ValueError(f"Modified {name} data or manifest. Use a new root.")
        if source_dir is not None and result["sha256"] != _hash(_local_file(source_dir, spec)):
            raise ValueError(f"Imported {name} differs from cache. Use a new root.")
        return result
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        pending = Path(temp) / spec.filename
        if source_dir is None:
            _download(spec.url, pending)
        else:
            shutil.copyfile(_local_file(source_dir, spec), pending)
        sha = _hash(pending)
        matched = None if spec.sha256 is None else sha == spec.sha256
        if source_dir is None and matched is False:
            raise ValueError(f"Unexpected SHA-256 for downloaded {name}")
        result = {"name": name, "filename": spec.filename, "sha256": sha,
                  "source": spec.url if source_dir is None else "local import",
                  "matches_reference_sha256": matched, **_inspect(pending, name)}
        pending_record = Path(temp) / record.name
        pending_record.write_text(json.dumps(result, indent=2) + "\n")
        pending.rename(dest)
        pending_record.rename(record)
    return result


def make_dataset(root, name, flag, horizon, percent=100):
    """Use after prepare() and adding the pinned Olivia directory to sys.path."""
    from data_provider.data_loader_benchmark import CIDatasetBenchmark
    n = window_counts(name, horizon, percent)[flag]
    if not n:
        raise ValueError(f"No windows for {name} {flag} at H={horizon}, percent={percent}")
    path = dataset_path(root, name)
    result = CIDatasetBenchmark(root_path=str(path.parent), data_path=path.name, flag=flag,
                                size=[512, 48, horizon], percent=percent, timeenc=1, scale=True,
                                is_pretraining=0)
    if len(result) != n or result.n_var != PANELS[name].channels:
        raise ValueError(f"Unexpected {name} shape or split, {len(result)} examples vs {n} expected")
    return result


# The pinned GluonTS release has no recipes for these two Table 2 datasets.
# Published provider checksums are used only for accidental corruption detection.
_MONASH = {
    "elecdemand": ("3903233", "95d9cc74fc0bed3e20f71286802f676f", "30min", 48, 1),
    "oikolab_weather": ("5184708", "40675cede7f925e3f0734ccd813f761b", "h", 48, 8),
}


def _convert_monash(tsf, output, freq, horizon, count):
    from gluonts.dataset.common import MetaData, TrainDatasets
    from gluonts.dataset.jsonl import JsonLinesWriter
    from gluonts.dataset.repository._tsf_datasets import TSFReader, convert_data, metadata
    _, series = TSFReader(tsf).read()
    if len(series) != count or any(len(y["target"]) <= horizon for y in series):
        raise ValueError("Invalid number of Monash series or insufficient history")
    train, test = convert_data(series, horizon, default_start_timestamp="1970-01-01")
    info = MetaData(**metadata(cardinality=count, freq=freq, prediction_length=horizon))
    TrainDatasets(metadata=info, train=train, test=test).save(
        path_str=str(output), writer=JsonLinesWriter(), overwrite=False)


def _monash(name, temp):
    record, checksum, freq, horizon, n = _MONASH[name]
    url = f"https://zenodo.org/records/{record}/files/{name}_dataset.zip"
    archive = temp / "monash.zip"
    _download(url, archive)
    if _hash(archive, hashlib.md5(usedforsecurity=False)) != checksum:
        raise ValueError(f"Provider checksum mismatch for {name}")
    with zipfile.ZipFile(archive) as z:
        members = [i for i in z.infolist() if i.filename.lower().endswith(".tsf")]
        if len(members) != 1 or members[0].file_size > 100_000_000:
            raise ValueError("Expected one Monash TSF file")
        tsf = temp / "input.tsf"
        tsf.write_bytes(z.read(members[0]))
    _convert_monash(tsf, temp / name, freq, horizon, n)
    return {"source": url, "archive_sha256": _hash(archive), "holdout": horizon}


def _gift_folders(folder):
    return sorted(p.parent for p in folder.rglob("state.json")
                  if (p.parent / "dataset_info.json").is_file() and any(p.parent.glob("*.arrow")))


def gift_paths(root, name):
    """Return each load_from_disk directory, including available frequency variants."""
    if name not in GIFT_ALL:
        raise ValueError(name)
    return _gift_folders(Path(root) / "external" / "gift" / name)


def _external_files(folder):
    return {p.relative_to(folder).as_posix(): _hash(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p != folder / "olivia_source.json"}


def prepare_external(root, group, names=None):
    """Native formats are separate from CI data. Never train or mix them into UTSD."""
    allowed = EXTERNAL[group]
    names = allowed if names is None else ([names] if isinstance(names, str) else tuple(names))
    if not names or any(n not in allowed for n in names):
        raise ValueError(f"Use a nonempty subset of {allowed!r} for {group}")
    gift = group.startswith("gift")
    base = Path(root) / "external" / ("gift" if gift else "gluonts")
    base.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        path = base / name
        out.append(path)
        if path.exists():
            info = json.loads((path / "olivia_source.json").read_text())
            if info["files"] != _external_files(path) or (gift and info["revision"] != GIFT_REV):
                raise ValueError(f"Unexpected {name} data or revision in {path}")
            continue
        with tempfile.TemporaryDirectory(dir=base) as td:
            temp = Path(td)
            part = temp / name
            if gift:
                from huggingface_hub import snapshot_download
                snapshot_download("Salesforce/GiftEval", repo_type="dataset", revision=GIFT_REV,
                                  local_dir=td, allow_patterns=[name + "/*"], max_workers=4)
                if not _gift_folders(part):
                    raise ValueError(f"No Hugging Face dataset found for {name}")
                info = {"source": "Salesforce/GiftEval", "revision": GIFT_REV}
            else:
                import gluonts
                from gluonts.dataset.repository.datasets import materialize_dataset
                if name in _MONASH:
                    info = _monash(name, temp)
                else:
                    materialize_dataset(name, path=temp)
                    info = {"source": "gluonts.dataset.repository/" + name}
                info["gluonts"] = gluonts.__version__
                if not (part / "metadata.json").is_file() or not all(
                        (part / s).is_dir() and any((part / s).iterdir()) for s in ("train", "test")):
                    raise ValueError(f"Incomplete GluonTS dataset {name}")
            info.update(name=name, files=_external_files(part))
            (part / "olivia_source.json").write_text(json.dumps(info, indent=2) + "\n")
            part.rename(path)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", help="Panel names, paper (six) or all (seven)")
    p.add_argument("--source-dir", type=Path, help="Import panel CSVs from this tree instead of downloading")
    p.add_argument("--external", choices=(*EXTERNAL, "both"), help="both = seven Table 8 and six Table 2 names")
    p.add_argument("--only", nargs="+", help="Optional subset for one external collection")
    args = p.parse_args()
    if args.only and args.external in (None, "both"):
        p.error("--only requires a single external collection")
    if args.source_dir and not args.datasets and args.external:
        p.error("--source-dir only applies to panel CSVs. Provide --datasets.")
    for name in resolve(args.datasets or ([] if args.external else ["ETTh2"])):
        m = prepare(args.root, name, args.source_dir)
        print(name, m["rows"], "x", len(m["columns"]), m["sha256"], m["source"])
        if m["matches_reference_sha256"] is False:
            print("  WARNING: local bytes differ from the reference. Keep this run separate.")
        if m["irregular_intervals"]:
            print("  Irregular time intervals preserved:", m["irregular_intervals"])
    if args.external:
        for group in (("gift", "gluonts") if args.external == "both" else (args.external,)):
            for path in prepare_external(args.root, group, args.only):
                print(group, path.name, path)


if __name__ == "__main__":
    main()
