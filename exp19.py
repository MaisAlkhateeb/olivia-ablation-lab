"""Experiment 19 replication. Use exp19_launch.py for locked access to physical GPU 1."""
import csv
from dataclasses import asdict
import hashlib
import io
from itertools import product
import json
from pathlib import Path
import platform
from zipfile import ZipFile

import numpy as np

from olivia_lab import data, experiment as ex, frequency_study as fs, metrics
from olivia_lab.bootstrap import activate, checkpoint, digest, write_json
from exp19_export import SEEDS, METHODS, export
from exp19_math import Calibration, Evaluation, TARGET

PILOT = "ETTh2/h192/full/s2021/baseline"
PILOT_SHA = {"lock.json": "c1ecfe570275454b7e072090bd485efa1da1f7cde746d0f79f9ebc66aeff9a8f",
             "scores.csv": "c0b4c3b38ae42417db7142963b709656c00854ea1485473a7702d74313d8cc3a"}
SOURCE = "4a3c9462f4d71e9d51e7a2f486b836b35421af2b99fde4b662be1ef506015325"
OUTPUT = "exp19/all_v1"
GRID = tuple(product(data.resolve("all"), ex.HORIZONS, SEEDS))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def relative(name, h, seed):
    return f"{name}/h{h}/full/s{seed}/baseline"


def period(name, h):
    # ETTm2 measures the pilot transformer. Its standard split is descriptive only.
    if name == "ETTm2":
        train, val, test = data.split_lengths(name)
        return dict(cohort="related", period="standard_test", start=train+val,
                    end=train+val+test, windows=data.window_counts(name, h)["test"],
                    samples_per_hour=4)
    return dict(cohort="pilot_panel" if name == "ETTh2" else "replication",
                **fs.period(name, h))


def cohorts(root):
    """Conservatively flag the whole panel if any of its test periods was inspected here."""
    labels = {n: period(n, 192)["cohort"] for n in data.DATASETS}
    for name in data.DATASETS:
        if labels[name] == "replication" and (
            any((root/"studies").glob(f"*/{name}/h*/*/s*/*/test.json"))
            or any((root/"frequency").glob(f"*/{name}/h*/*/s*/*/scores.json"))
        ):
            labels[name] = "previously_tested"
    return labels


def subset(rule):
    return dict(horizon=rule["horizon"], samples_per_hour=rule["samples_per_hour"],
                validation_windows=rule["validation_windows"],
                weights={k: rule["weights"][k] for k in ("global_blend", "band_blend", TARGET)})


def read_pilot(archive):
    """Use the exact completed export, even if the individual score files were archived."""
    with ZipFile(archive) as z:
        files = {name:z.read(name) for name in PILOT_SHA}
    require(all(hashlib.sha256(files[k]).hexdigest() == v for k, v in PILOT_SHA.items()),
            "Unexpected pilot192 lock or scores. Preserve the original export.")
    lock = json.loads(files["lock.json"])
    rows = list(csv.DictReader(io.StringIO(files["scores.csv"].decode("utf8"))))
    grid = lock["grid"]
    entry, = [i for i in grid["entries"] if i["path"] == PILOT]
    require(grid["source"] == SOURCE and len(rows) == 153 and
            fs.rules_sha(lock["rules"]) == lock["rules_sha"], "Pilot provenance mismatch")
    scores = {}
    for r in rows:
        if r["variant"] == "baseline" and r["method"] in METHODS:
            require(all(str(value) == r[k] for k, value in entry.items()
                        if k not in ("path", "fit_sha")), "Wrong pilot cell")
            scores[r["method"]] = dict(mse=float(r["mse"]), mae=float(r["mae"]),
                                        var_abs=float(r["var_abs"]), scalars=int(r["scalars"]))
    require(set(scores) == set(METHODS), "Incomplete pilot controls")
    return entry, subset(lock["rules"][PILOT]), scores, grid["input_sha"]


def preflight(root):
    """Check the original source and pilot without invoking any preparation or fit."""
    activate()
    tune = root/"source_b2048/tune/done.json"
    require(tune.is_file() and ex.read(tune).get("stage", "tune") == "tune",
            "Missing tuned source receipt. No source jobs will be started.")
    state, sha = checkpoint(tune)
    require(sha == SOURCE, "Pilot tuned source differs. Stopping.")
    entry, _, _, parent_sha = read_pilot(root/"frequency/pilot192/results.zip")
    project = root/"studies/pilot192"
    require(digest(project/"lock.json") == parent_sha and
            digest(project/PILOT/"fit.json") == entry["fit_sha"], "Changed pilot lock or fit")
    require(len(GRID) == len(set(GRID)) == 84, "Unexpected grid")
    cached = sum(bool(candidates(root, relative(*key))) for key in GRID)
    print(f"Exp19 | 7 panels x 4 horizons x 3 seeds = 84 full-shot baseline cells. "
          f"{cached} with fit receipts to verify. At most {84-cached} new downstream fits.")
    print("Reuse tuned source and completed ETTh2 / 192 / 2021. No source training.")
    return state, sha


def candidates(root, rel):
    local = root/OUTPUT/"fits"/rel
    external = sorted(p.parent for p in (root/"studies").glob("*/"+rel+"/fit.json"))
    if rel == PILOT:
        return [root/"studies/pilot192"/rel]
    return ([local] if (local/"fit.json").is_file() else []) + external


def spec_for(key, env, data_sha):
    name, h, seed = key
    spec = dict(dataset=name, horizon=h, setting="full", seed=seed, variant="baseline",
                control=asdict(ex.VARIANTS["baseline"]), lr=0.0008, epochs=2,
                requested_batch=2048, batch=2048, eval_batch=512, commit=ex.COMMIT,
                source=SOURCE, code=ex.lab_revision(), data=data_sha, environment=env)
    return json.loads(json.dumps(spec))


def verify_fit(path, spec):
    fit = ex.read(path/"fit.json")
    ex.check_record(path, fit, spec)
    counts = data.window_counts(spec["dataset"], spec["horizon"])
    require(fit["selected"] == metrics.select(fit["history"]) and len(fit["history"]) == 3
            and fit["val_windows"] == counts["val"] and fit["train_windows"] == counts["train"]
            and set(fit["weights"]) == {"epoch1.pt", "epoch2.pt"}, f"Incomplete fit at {path}")
    return fit


def choose_fit(root, rel, spec):
    """Fail on conflicts, never substitute a fresh fit when a receipt is invalid."""
    paths = candidates(root, rel)
    dest = root/OUTPUT/"fits"/rel
    if not paths:
        require(not (dest/"fit.json").exists(), "Invalid local fit")
        for p in (root/"studies").glob("*/"+rel):
            if any(p.iterdir()):
                raise ValueError(f"Unfinished external fit at {p}. Inspect it before continuing.")
        return dest
    matches = [p for p in paths if ex.read(p/"fit.json")["spec"] == spec]
    require(matches and len({digest(p/"fit.json") for p in matches}) == 1,
            f"Conflicting or incompatible fit for {rel}. No automatic retraining.")
    path = matches[0]
    verify_fit(path, spec)
    if path != dest:
        lock = path.parents[4]/"lock.json"
        if lock.is_file():
            ref, = [r for r in ex.read(lock)["entries"] if r["path"] == rel]
            require(ref["fit_sha"] == digest(path/"fit.json"), "Modified external fit")
    return path


def prior(root, rel, fit_sha, meta):
    """Read matched calibration and scores from an earlier frequency study, if present."""
    if rel == PILOT:
        entry, rule, scores, _ = read_pilot(root/"frequency/pilot192/results.zip")
        require(entry["fit_sha"] == fit_sha and all(meta[k] == entry[k] for k in meta
                                                  if k != "cohort"), "Pilot selection changed")
        return rule, scores
    found_rule = None
    for path in sorted((root/"frequency").glob("*/lock.json")):
        lock = ex.read(path)
        grid = lock["grid"]
        for entry in grid["entries"]:
            if entry["path"] != rel or entry["fit_sha"] != fit_sha:
                continue
            require(grid["source"] == SOURCE and fs.rules_sha(lock["rules"]) == lock["rules_sha"]
                    and all(meta[k] == entry[k] for k in meta if k != "cohort"),
                    f"Incompatible previous frequency study at {path}")
            rule = subset(lock["rules"][rel])
            require(found_rule is None or rule == found_rule, "Conflicting saved rules")
            found_rule = rule
            result = path.parent/rel/"scores.json"
            if result.exists():
                r = ex.read(result)
                require(r["lock_sha"] == digest(path) and r["path"] == rel, "Stale frequency result")
                return rule, {k: r["scores"][k] for k in METHODS}
            require(not (path.parent/"results.zip").exists(), "Recover previous scores.json first")
    return found_rule, None


def collect(root, state, path, meta, rule=None):
    from olivia_lab.model import model, restore, seed_all
    h, seed = meta["horizon"], meta["seed"]
    seed_all(seed)
    zero, net = model(h, state, "cuda"), model(h, state, "cuda")
    ex.configure(net, h, "baseline", seed)
    restore(net, path/f"epoch{meta['epoch']}.pt")
    ds = fs.dataset(root, meta, validation=rule is None)
    if rule is None:
        collector = Calibration(h, meta["samples_per_hour"])
    else:
        require(len(ds) == meta["windows"], "Unexpected holdout length")
        collector = Evaluation(rule)
    ex.pairs(zero, net, ds, h, 512, "cuda", collector)
    return collector.freeze() if rule is None else collector.finish(meta["windows"])


def bind(path, content):
    if path.exists():
        require(ex.read(path) == content, f"Frozen input changed at {path}")
    else:
        write_json(path, content)


def execute(root, state, env, hashes):
    out = root/OUTPUT
    manifest = dict(source=SOURCE, code=ex.lab_revision(), environment=env, data=hashes,
                    pilot_sha=PILOT_SHA, numpy=np.__version__, methods=list(METHODS),
                    modules={f:digest(Path(__file__).with_name(f)) for f in
                             ("exp19.py", "exp19_math.py", "exp19_export.py")},
                    primary="global_blend", target=TARGET, cohort_by_dataset=cohorts(root))
    jobs = []
    locked = (out/"lock.json").exists()
    # Inspect *every* stored receipt before submitting the first missing fit.
    for key in GRID:
        rel = relative(*key)
        spec = spec_for(key, env, hashes[key[0]])
        path = choose_fit(root, rel, spec)
        cell = out/"cells"/rel
        require(locked or not (cell/"scores.json").exists(), "Scores without grid lock "+rel)
        require(not (locked or (cell/"rule.json").exists() or (cell/"scores.json").exists())
                or (path/"fit.json").is_file(), "Missing frozen fit "+rel)
        require(not (locked or (cell/"scores.json").exists()) or (cell/"rule.json").is_file(),
                "Missing frozen rule "+rel)
        jobs.append((rel, spec, path, cell))
    manifest["fits"] = {r: str(p.relative_to(root)) for r, _, p, _ in jobs}
    require(not locked or (out/"manifest.json").exists(), "Lock present without manifest")
    bind(out/"manifest.json", manifest)
    frozen = {}
    for i, (rel, spec, path, cell) in enumerate(jobs, 1):
        print(f"[{i}/84] Fit and calibration | {rel}", flush=True)
        if not (path/"fit.json").exists():
            require(path == out/"fits"/rel and rel != PILOT and not locked, "Refusing external write")
            name, h = spec["dataset"], spec["horizon"]
            ex.fit_one(spec, path, state, data.make_dataset(root, name, "train", h),
                       data.make_dataset(root, name, "val", h), "cuda")
        fit = verify_fit(path, spec)
        sha = digest(path/"fit.json")
        meta = {k:spec[k] for k in ("dataset", "horizon", "setting", "seed", "variant", "batch")}
        meta.update(period(spec["dataset"], spec["horizon"]), epoch=fit["selected"]["forecast"])
        meta["cohort"] = manifest["cohort_by_dataset"][spec["dataset"]]
        old_rule, _ = prior(root, rel, sha, meta)
        if (cell/"rule.json").exists():
            rule = ex.read(cell/"rule.json")["rule"]
            require(old_rule is None or rule == old_rule, "Saved calibration changed")
        elif old_rule is not None:
            rule = old_rule
        else:
            rule = collect(root, state, path, meta)
        require(rule["validation_windows"] == fit["val_windows"] and
                (rule["horizon"], rule["samples_per_hour"]) ==
                (meta["horizon"], meta["samples_per_hour"]), "Invalid validation coverage")
        Evaluation(rule)
        weights = rule["weights"]
        actual = weights["global_blend"] + (weights["band_blend"] if meta["samples_per_hour"] == 1 else [])
        np.testing.assert_allclose(actual, fit["coefficients"][:len(actual)], rtol=1e-5, atol=1e-7)
        bind(cell/"rule.json", dict(meta=meta, fit_sha=sha, rule=rule, rule_sha=fs.rules_sha(rule)))
        frozen[rel] = digest(cell/"rule.json")
    bind(out/"lock.json", dict(manifest_sha=digest(out/"manifest.json"), rules=frozen))
    lock_sha = digest(out/"lock.json")
    print("All 84 selections and calibration rules locked.", flush=True)
    records = []
    checked = set()
    for i, (rel, spec, path, cell) in enumerate(jobs, 1):
        require(digest(cell/"rule.json") == frozen[rel], "Changed calibration")
        r = ex.read(cell/"rule.json")
        require(digest(path/"fit.json") == r["fit_sha"], "Changed fit receipt")
        result = cell/"scores.json"
        if not result.exists():
            _, scores = prior(root, rel, r["fit_sha"], r["meta"])
            origin = "saved_frequency"
            if scores is None:
                name = spec["dataset"]
                if name not in checked:
                    require(digest(data.dataset_path(root, name)) == spec["data"], "Panel changed "+name)
                    checked.add(name)
                verify_fit(path, spec)
                scores = collect(root, state, path, r["meta"], r["rule"])
                origin = "new_scores"
            write_json(result, dict(lock_sha=lock_sha, path=rel, origin=origin, scores=scores,
                                    scores_sha=fs.rules_sha(scores)))
        saved = ex.read(result)
        require(saved["path"] == rel and saved["lock_sha"] == lock_sha
                and saved["scores_sha"] == fs.rules_sha(saved["scores"]), "Stale result at "+rel)
        records.append(dict(**r, scores=saved["scores"], origin=saved["origin"]))
        print(f"[{i}/84] {saved['origin']} | {rel}", flush=True)
    return export(out, records, dict(**manifest, lock_sha=lock_sha))


def run(root):
    import torch
    state, _ = preflight(root)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one visible CUDA card")
    env = dict(torch=str(torch.__version__), python=platform.python_version(), device="cuda",
               gpu=torch.cuda.get_device_name(0))
    print("Checking panel caches and fetching missing datasets.", flush=True)
    hashes = {name:data.prepare(root, name)["sha256"] for name in data.DATASETS}
    return execute(root, state, env, hashes)
