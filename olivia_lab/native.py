"""Optional reproduction of the authors' GPU launcher, including dropped test tails."""
import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

from . import data
from .bootstrap import COMMIT, checkpoint, digest, verify, write_json
from .experiment import HORIZONS, effective_batch
from .source import execute, flags, load, validate_log, weight

SETTINGS = ("zero", "few", "full")


def protocol(name, setting, h, batch, source_hash, data_hash):
    counts = data.window_counts(name, h, 10 if setting == "few" else 100)
    bs = batch if setting == "zero" else effective_batch(counts["train"], batch, setting)
    required = ["test"] if setting == "zero" else ["train", "val", "test"]
    if bs < 1 or min(counts[k] for k in required) < bs:
        raise ValueError(f"Empty native batch for {name}/{setting}/{h}: {counts}, batch={bs}")
    return dict(dataset=name, setting=setting, horizon=h, batch=bs,
                source=source_hash, data=data_hash, commit=COMMIT,
                scored=counts["test"] // bs * bs, available=counts["test"])


def command(upstream, path, cfg):
    z = cfg["setting"] == "zero"
    options = flags("tune", cfg["batch"])
    options.update(model_id=cfg["dataset"], data="CI", data_path=path.name,
                   root_path=str(path.parent), is_training=int(not z), is_zeroshot=int(z),
                   percent=10 if cfg["setting"] == "few" else 100,
                   head_type="prediction", pred_len=cfg["horizon"])
    return [sys.executable, "-u", str(upstream / "run.py")] + [
        arg for k, v in options.items() for arg in ("--" + k, str(v))]


def output_weight(job, cfg):
    original = weight(job, "tune")
    if cfg["setting"] == "zero":
        return original
    label = original.parent.name.replace("_UTSD_", "_CI_").replace("_pl96_", f"_pl{cfg['horizon']}_")
    return job / "checkpoints" / label / "checkpoint.pth"


def parse_log(log, cfg):
    text = log.read_text()
    # The first shape line is 4-D. Verify the final flattened predictions AND targets.
    shapes = re.findall(r"test shape:\s*\((\d+), (\d+), 1\)\s*\((\d+), (\d+), 1\)", text)
    expected = (cfg["scored"], cfg["horizon"]) * 2
    if len(shapes) != 1 or tuple(map(int, shapes[0])) != expected:
        raise ValueError(f"Unexpected test coverage in {log}")
    matches = re.findall(r"^mse:([^,]+),\s*mae:(\S+)", text, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous native metrics in {log}")
    mse, mae = map(float, matches[0])
    if not all(math.isfinite(x) and x >= 0 for x in (mse, mae)):
        raise ValueError(f"Invalid metrics in {log}")
    if cfg["setting"] != "zero":
        frac = 10 if cfg["setting"] == "few" else 100
        n = data.window_counts(cfg["dataset"], cfg["horizon"], frac)["train"]
        validate_log(log, "tune", n // cfg["batch"])
    return mse, mae


def run_one(root, repo, path, state, cfg, attempt):
    folder = root / "native" / cfg["dataset"] / cfg["setting"] / f"h{cfg['horizon']}_b{cfg['batch']}"
    done = folder / "done.json"
    if done.exists():
        rec = json.loads(done.read_text())
        if rec["config"] != cfg:
            raise ValueError(f"Incompatible inputs for {done}. Use a separate root.")
        saved, sha = checkpoint(done)
        log = saved.parents[2] / "run.log"
        if (sha != cfg["source"] and cfg["setting"] == "zero") or (
                parse_log(log, cfg) != (rec["mse"], rec["mae"])):
            raise ValueError(f"Incompatible result for {done}")
        print("Reusing", done, flush=True)
        return rec
    job = folder / f"attempt_{attempt:02d}"
    if job.exists():
        raise FileExistsError(f"Preserving {job}. Choose another --attempt for a fresh run.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Native Olivia loads weights on CUDA. Use a GPU for this protocol.")
    job.mkdir(parents=True)
    cmd = command(repo, path, cfg)
    write_json(job / "configuration.json", dict(config=cfg, command=cmd,
               torch=str(torch.__version__), gpu=torch.cuda.get_device_name(0)))
    initial = weight(job, "tune")
    initial.parent.mkdir(parents=True)
    shutil.copyfile(state, initial)
    if digest(initial) != cfg["source"]:
        raise ValueError("Source checkpoint changed during staging")
    tensors = load(initial)
    if any(k.startswith("module.") for k in tensors):
        raise ValueError("The original downstream launcher needs a trusted single-GPU tuned state dict")
    del tensors
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    execute(cmd, job, env)
    mse, mae = parse_log(job / "run.log", cfg)
    saved = output_weight(job, cfg)
    load(saved)
    if digest(initial) != cfg["source"] or digest(path) != cfg["data"]:
        raise ValueError("Native run inputs changed")
    if done.exists():
        raise FileExistsError(f"Another session finished {done}. Check both attempts.")
    rec = dict(config=cfg, mse=mse, mae=mae, weights=str(saved.relative_to(folder)), sha256=digest(saved))
    write_json(done, rec)
    print("Verified", done, "| MSE", mse, "| MAE", mae, flush=True)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--source", type=Path, help="Trusted tuned done.json, directory or plain state dict")
    p.add_argument("--datasets", nargs="+", default=["ETTh2"], help="Panel names, paper or all")
    p.add_argument("--settings", nargs="+", choices=SETTINGS, default=list(SETTINGS))
    p.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS, default=list(HORIZONS))
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--attempt", type=int, default=1)
    a = p.parse_args(argv)
    if min(a.batch, a.attempt) < 1:
        p.error("Batch and attempt must be positive")
    root = a.root.expanduser().resolve()
    repo = verify()
    state, source_hash = checkpoint(a.source or root / "source_b2048/tune/done.json")
    for name in data.resolve(a.datasets):
        meta = data.prepare(root, name)
        path = data.dataset_path(root, name)
        for setting in dict.fromkeys(a.settings):
            for h in dict.fromkeys(a.horizons):
                cfg = protocol(name, setting, h, a.batch, source_hash, meta["sha256"])
                run_one(root, repo, path, state, cfg, a.attempt)


if __name__ == "__main__":
    main()
