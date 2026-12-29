"""Publish one complete Experiment 19 grid. No pooling across datasets."""
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from olivia_lab import data, experiment, report
from olivia_lab.bootstrap import write_json
from exp19_math import CONTROLS, TARGET

SEEDS = (2021, 2022, 2023)
METHODS = (*CONTROLS, TARGET)
META = ("dataset", "horizon", "setting", "seed", "variant", "batch", "epoch",
        "period", "start", "end", "windows", "samples_per_hour", "cohort")


def _rows(records):
    grid = list(product(data.DATASETS, experiment.HORIZONS, SEEDS))
    index = {}
    for record in records:
        m = record["meta"]
        index[m["dataset"], m["horizon"], m["seed"]] = record
    if (len(records) != len(grid) or set(index) != set(grid)
            or len({r["fit_sha"] for r in records if r["fit_sha"]}) != len(grid)):
        raise ValueError("Expected 84 distinct baseline fits in the specified grid")
    raw, pairs, panels, counts = [], [], {}, {}
    for key in grid:
        dataset, h, _ = key
        rec = index[key]
        m = {field: rec["meta"][field] for field in META}
        m.update(origin=rec["origin"], fit_sha=rec["fit_sha"])
        panel = tuple(m[k] for k in ("period", "start", "end", "samples_per_hour", "cohort"))
        n = m["windows"]
        if (m["setting"] != "full" or m["variant"] != "baseline"
                or panels.setdefault(dataset, panel) != panel
                or n <= 0 or counts.setdefault((dataset, h), n) != n):
            raise ValueError(f"Unmatched baseline or period at {key}")
        scores = rec["scores"]
        for method in METHODS:
            v = scores.get(method, {})
            if (v.get("scalars") != n*h or not isfinite(v.get("var_abs", float("nan")))
                    or any(k not in v or not isfinite(v[k]) or v[k] < 0 for k in ("mse", "mae"))):
                raise ValueError(f"Missing or invalid scores at {key} for {method}")
            raw.append(dict(m, method=method, epoch=0 if method == "zero" else m["epoch"],
                            mse=v["mse"], mae=v["mae"], scalars=v["scalars"], var_abs=v["var_abs"]))
        for control in CONTROLS:
            pairs.append(report.compare(m, TARGET, scores[TARGET], control, scores[control],
                                        "primary" if control == "global_blend" else "secondary"))
    return raw, pairs


def _summary(pairs, balanced=False):
    """Each seed gets equal weight. Average horizons within seed before computing SD."""
    fields = ("dataset", "cohort", "period", "setting", "variant", "method", "control", "contrast")
    if not balanced:
        fields += ("horizon",)
    groups = {}
    for pair in pairs:
        key = tuple(pair[k] for k in fields)
        groups.setdefault(key, []).append(pair)
    rows = []
    for key, cells in groups.items():
        row = dict(zip(fields, key))
        row.update(seeds=len(SEEDS), horizons=len(cells)//len(SEEDS), pairs=len(cells))
        for metric in ("mse", "mae"):
            value = mean(p[metric] for p in cells)
            base = mean(p["control_"+metric] for p in cells)
            changes = [mean(p["delta_"+metric] for p in cells if p["seed"] == seed)
                       for seed in SEEDS]
            row["mean_"+metric] = value
            row["mean_control_"+metric] = base
            row["gain_pct_"+metric] = 100*(base-value)/base if base else None
            row["mean_delta_"+metric] = mean(changes)
            row["sd_delta_"+metric] = stdev(changes)
            row["wins_"+metric] = sum(p["delta_"+metric] < 0 for p in cells)
            row["seed_wins_"+metric] = sum(x < 0 for x in changes)
        rows.append(row)
    return rows


def export(out: Path, records: list[dict], manifest: dict) -> Path:
    """Positive gain means lower error. A failed export leaves the previous ZIP intact."""
    scores, pairs = _rows(records)
    out.mkdir(exist_ok=True, parents=True)
    destination = out/"results.zip"
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        write_json(stage/"manifest.json", manifest)
        write_json(stage/"records.json", records)
        report.write(stage/"scores.csv", scores)
        report.write(stage/"paired.csv", pairs)
        report.write(stage/"summary.csv", _summary(pairs))
        report.write(stage/"balanced.csv", _summary(pairs, balanced=True))
        files = sorted(stage.iterdir())
        archive = stage/"results.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.name)
        archive.replace(destination)
    return destination
