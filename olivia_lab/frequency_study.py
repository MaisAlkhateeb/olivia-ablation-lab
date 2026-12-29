"""Calibrate, lock and evaluate experiments 18–22 on an existing locked study.

Never fit a network or write to the input study. The ETTh2 target interval is
strictly later than the original benchmark. Other panels require unused tests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from . import data, experiment, report
from .bootstrap import activate, checkpoint, digest, write_json
from .experiment import read
from .frequency import FrequencyCalibration, METHODS, corrections
from .metrics import Scores, residuals, select
from .variants import configure, VARIANTS


ALL = ("zero", "forecast", *METHODS)
CONTROLS = ("global_blend", "band_blend", "zero", "forecast")


def period(name, h):
    """Zero-based half-open target interval. Context may precede the interval."""
    panel = data.PANELS[name]
    train, val, test = data.split_lengths(name)
    if name == "ETTm2":
        raise ValueError("ETTm2 overlaps the ETTh2 transformer. Use a different panel.")
    if name == "ETTh2":
        label, start, end = "post_pilot", train + val + test, panel.rows
    else:
        label, start, end = "standard_test", train + val, train + val + test
    if h not in experiment.HORIZONS or end - start < h:
        raise ValueError("Unsupported horizon or too few targets")
    return dict(period=label, start=start, end=end, windows=(end-start-h+1)*panel.channels,
                samples_per_hour=60 // panel.minutes)


class Tail:
    """Channel-major rolling windows with a training-only scaler."""
    def __init__(self, values, scaler, start, end, horizon):
        if not (512 <= start <= end-horizon and end <= len(values)):
            raise ValueError("Invalid chronological holdout")
        self.x = scaler.transform(values[start-512:end])
        self.h = horizon
        self.n_timepoint = end - start - horizon + 1
        self.n_var = self.x.shape[1]

    def __len__(self):
        return self.n_var * self.n_timepoint

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        c, j = divmod(i, self.n_timepoint)
        seq = self.x[j:j+512+self.h, c:c+1]
        # experiment.xy consumes x and the final h labels, ignoring both marks.
        return seq[:512], seq[512:], 0, 0


def dataset(root, item, validation):
    name, h = item["dataset"], item["horizon"]
    if validation or name != "ETTh2":
        return data.make_dataset(root, name, "val" if validation else "test", h)
    import pandas as pd
    scaler = data.make_dataset(root, name, "val", h).scaler
    values = pd.read_csv(data.dataset_path(root, name)).iloc[:, 1:].values
    return Tail(values, scaler, item["start"], item["end"], h)


class Evaluation:
    """Every method sees the same predictions and complete window stream."""
    def __init__(self, rule):
        self.rule = rule
        self.scores = {m: Scores() for m in ALL}

    def update(self, y, zero, tuned):
        err, delta = residuals(y, zero, tuned)
        self.scores["zero"].update(err)
        self.scores["forecast"].update(err - delta)
        for method, change in corrections(self.rule, delta):
            self.scores[method].update(err - change)

    def finish(self, windows):
        if any(s.n != windows*self.rule["horizon"] for s in self.scores.values()):
            raise ValueError("Incomplete test coverage")
        return {name: score.result() for name, score in self.scores.items()}


def plan(project):
    lock = read(project/"lock.json")
    if lock["code"] != experiment.lab_revision():
        raise ValueError("Use the lab revision that produced the fits")
    entries, seen = [], set()
    for ref in lock["entries"]:
        rel = ref["path"]
        if not re.fullmatch(r"[A-Za-z0-9_]+/h[0-9]+/(full|few)/s[0-9]+/[a-z0-9_]+", rel) or rel in seen:
            raise ValueError("Invalid or duplicate fit path")
        seen.add(rel)
        path = project/rel
        if digest(path/"fit.json") != ref["fit_sha"]:
            raise ValueError(f"Changed locked fit {rel}")
        fit = read(path/"fit.json")
        s = fit["spec"]
        name, h = s["dataset"], s["horizon"]
        if (s["variant"] not in VARIANTS or s["source"] != lock["source"]
                or s["code"] != lock["code"] or select(fit["history"]) != fit["selected"]
                or rel != f"{name}/h{h}/{s['setting']}/s{s['seed']}/{s['variant']}"):
            raise ValueError(f"Inconsistent fit {rel}")
        if name != "ETTh2" and (path/"test.json").exists():
            raise ValueError(f"{rel} has already been tested. Reserve a fresh panel.")
        meta = {k:s[k] for k in ("dataset","horizon","setting","seed","variant","batch")}
        entries.append(dict(**ref, **meta, **period(name,h), epoch=fit["selected"]["forecast"]))
    if not entries:
        raise ValueError("Empty study")
    return dict(input_sha=digest(project/"lock.json"), source=lock["source"],
                modules={m:digest(Path(__file__).with_name(m+".py"))
                         for m in ("frequency","frequency_study","report")},
                methods=list(ALL), entries=entries)


def preflight(root, project, grid, source, device):
    import torch
    activate()
    state, sha = checkpoint(source or root/"source_b2048"/"tune"/"done.json")
    if sha != grid["source"]:
        raise ValueError("Wrong tuned source")
    env = dict(torch=str(torch.__version__), python=platform.python_version(), device=device,
               gpu=torch.cuda.get_device_name() if device=="cuda" else None)
    hashes = {}
    for item in grid["entries"]:
        path = project/item["path"]
        fit = read(path/"fit.json")
        spec = fit["spec"]
        name = item["dataset"]
        if name not in hashes:
            hashes[name] = digest(data.dataset_path(root,name))
        if (spec["environment"] != env or spec["data"] != hashes[name]
                or f"epoch{item['epoch']}.pt" not in fit["weights"]):
            raise ValueError(f"Environment, data or checkpoint mismatch in {path}")
        experiment.check_record(path, fit, spec)
    return state


def run_one(root, project, item, state, device, rule=None):
    from .model import model, restore, seed_all
    path = project/item["path"]
    fit = read(path/"fit.json")
    h, seed = item["horizon"], item["seed"]
    seed_all(seed)
    zero, net = model(h,state,device), model(h,state,device)
    configure(net,h,item["variant"],seed)
    restore(net, path/f"epoch{item['epoch']}.pt")
    ds = dataset(root,item,validation=rule is None)
    expected = fit["val_windows"] if rule is None else item["windows"]
    if len(ds) != expected:
        raise ValueError("Unexpected data split")
    collector = (FrequencyCalibration(h,item["samples_per_hour"]) if rule is None
                 else Evaluation(rule))
    experiment.pairs(zero,net,ds,h,fit["spec"]["eval_batch"],device,collector)
    if rule is not None:
        return collector.finish(expected)
    result = collector.freeze()
    if result["validation_windows"] != expected:
        raise ValueError("Incomplete validation coverage")
    # The pilot control must be reproduced before any test access.
    weights = result["weights"]
    actual = weights["global_blend"] + (weights["band_blend"] if item["samples_per_hour"]==1 else [])
    np.testing.assert_allclose(actual,fit["coefficients"][:len(actual)],rtol=1e-5,atol=1e-7)
    return result


def export(out, entries, lock_sha):
    raw, paired = [], []
    for item in entries:
        rec = read(out/item["path"]/"scores.json")
        results = rec["scores"]
        if (rec["lock_sha"] != lock_sha or rec["path"] != item["path"] or set(results) != set(ALL)
                or any(v["scalars"] != item["windows"]*item["horizon"] for v in results.values())):
            raise ValueError("Incomplete or stale test scores")
        meta = {k:v for k,v in item.items() if k not in ("path","fit_sha")}
        for method in ALL:
            raw.append(dict(**meta, method=method, **results[method]))
            for other in CONTROLS:
                if method == other or method in ("zero","forecast"):
                    continue
                paired.append(report.compare(meta,method,results[method],other,results[other],
                                             "primary" if other=="global_blend" else "secondary"))
    for name, rows in (("scores",raw),("paired",paired),("summary",report.summarize(paired))):
        tmp = out/(name+".tmp")
        report.write(tmp,rows)
        os.replace(tmp,out/(name+".csv"))
    with ZipFile(out/"results.tmp", "w", ZIP_DEFLATED) as z:
        for filename in ("lock.json", "scores.csv", "paired.csv", "summary.csv"):
            z.write(out/filename,filename)
    os.replace(out/"results.tmp",out/"results.zip")
    print(f"{len(entries)} matched fits, {len(raw)} scores. Reports saved in {out}")


def rules_sha(rules):
    encoded = json.dumps(rules, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def execute(action, root, study, source=None, device="cuda"):
    if not re.fullmatch(r"[A-Za-z0-9_-]+",study):
        raise ValueError("Invalid study name")
    project, out = root/"studies"/study, root/"frequency"/study
    grid = plan(project)
    entries = grid["entries"]
    if action == "plan":
        print("No training. Matched methods:", *ALL)
        for item in entries:
            print(item["path"],item["period"],f"[{item['start']}, {item['end']})",item["windows"],"windows")
        print(len(entries),"fits,",len(entries)*len(ALL),"score rows. Output:",out)
        return
    lock = out/"lock.json"
    if action == "calibrate" and not lock.exists():
        if out.exists() and any(out.iterdir()):
            raise ValueError("Unexpected files without a frequency lock")
        state = preflight(root,project,grid,source,device)
        rules = {}
        for item in entries:
            print("Calibrating on validation",item["path"],flush=True)
            rules[item["path"]] = run_one(root,project,item,state,device)
        write_json(lock,dict(grid=grid,rules=rules,rules_sha=rules_sha(rules),numpy=np.__version__))
        print("Frozen",lock)
        return
    if not lock.exists():
        raise ValueError("Run calibrate before testing")
    frozen = read(lock)
    if (frozen["grid"] != grid or frozen["numpy"] != np.__version__
            or frozen["rules_sha"] != rules_sha(frozen["rules"])
            or set(frozen["rules"]) != {e["path"] for e in entries}):
        raise ValueError("Study or code changed since calibration")
    if action == "calibrate":
        print("Already calibrated",lock)
        return
    lock_sha = digest(lock)
    if action == "test":
        state = preflight(root,project,grid,source,device)
        for item in entries:
            path = item["path"]
            dest = out/path/"scores.json"
            if dest.exists():
                if read(dest)["lock_sha"] != lock_sha:
                    raise ValueError("Different calibration for saved result")
                print("Reused",path)
                continue
            scores = run_one(root,project,item,state,device,frozen["rules"][path])
            write_json(dest,dict(lock_sha=lock_sha,path=path,scores=scores))
            print("Scored",path,flush=True)
    export(out,entries,lock_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","calibrate","test","report"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--study",default="pilot192",help="Name of the existing locked input study")
    parser.add_argument("--source",type=Path,help="Tuned checkpoint or receipt used by the study")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    execute(**vars(parser.parse_args()))
