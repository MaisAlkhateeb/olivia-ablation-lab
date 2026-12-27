"""Optional last-window, zero-adaptation proxies, separate from all CI scores."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from . import data
from .bootstrap import COMMIT, activate, checkpoint, digest, write_json


def short_horizon(name, freq):
    """GIFT short-term lengths. Units are samples, including subhourly series."""
    token = re.sub(r"^[0-9]+", "", str(freq).upper().strip().split("-")[0])
    token = {"Y": "A", "YE": "A", "YS": "A", "AS": "A", "QE": "Q", "QS": "Q",
             "ME": "M", "MS": "M", "MIN": "T"}.get(token, token)
    lengths = ({"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
               if name.startswith("m4_") else {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60})
    if token not in lengths:
        raise ValueError(f"Unknown GIFT frequency {freq} in {name}")
    return lengths[token]


def head_for(horizon):
    for h in (1, 96, 192, 336, 720):
        if 0 < horizon <= h:
            return h
    raise ValueError("Forecast length must be between 1 and 720")


def history(x):
    """Transform only available history, before any access to the held-out suffix."""
    past = np.asarray(x[-512:], dtype=np.float64)
    mask = np.isfinite(past)
    if not mask.any():
        return None
    mu = past[mask].mean()
    sd = past[mask].std() or 1.0
    # Left pad and replace leading gaps with the observed mean, then forward-fill.
    known = np.maximum.accumulate(np.where(mask, np.arange(1, past.size+1), 0))
    padded = np.zeros(512, dtype=np.float32)
    padded[-past.size:] = (np.r_[mu, past][known] - mu) / sd
    return padded, mu, sd, 512 - past.size, int((~mask).sum())


def score(rows, horizon, predict, batch=128):
    """Predict accepts a B x 512 array and dedicated head length. Return raw-unit scores."""
    head = head_for(horizon)
    if batch <= 0:
        raise ValueError("Expected positive batch")
    counts = dict(entries=0, channels=0, windows=0, no_history=0, no_target=0, padded_steps=0,
                  filled_steps=0, scored_values=0, missing_targets=0)
    queue = []
    sse = magnitude = smape_sum = 0.0

    def flush():
        nonlocal sse, magnitude, smape_sum
        if not queue:
            return
        xs, means, scales, ys = map(np.stack, zip(*queue))
        out = np.asarray(predict(xs, head), dtype=np.float64)
        if out.shape != (len(xs), head) or not np.isfinite(out).all():
            raise ValueError("Expected a finite [batch, head] forecast")
        pred = out[:, :horizon] * scales[:, None] + means[:, None]
        valid = np.isfinite(ys)
        y, p = ys[valid], pred[valid]
        err = np.abs(p - y)
        denom = np.abs(p) + np.abs(y)
        sse += float(err @ err)
        magnitude += float(np.abs(y).sum())
        smape_sum += float(np.divide(200 * err, denom, out=np.zeros_like(err), where=denom > 0).sum())
        counts["scored_values"] += y.size
        counts["windows"] += len(xs)
        queue.clear()

    for row in rows:
        counts["entries"] += 1
        values = np.asarray(row["target"])
        if values.ndim not in (1, 2):
            raise ValueError("Expected [time] or [channels, time] targets")
        for channel in np.atleast_2d(values):
            counts["channels"] += 1
            past = history(channel[:-horizon])
            if past is None:
                counts["no_history"] += 1
                continue
            target = np.asarray(channel[-horizon:], dtype=np.float64).copy()
            counts["missing_targets"] += int((~np.isfinite(target)).sum())
            if not np.isfinite(target).any():
                counts["no_target"] += 1
                continue
            x, mu, sd, pad, filled = past
            counts["padded_steps"] += pad
            counts["filled_steps"] += filled
            queue.append((x, mu, sd, target))
            if len(queue) >= batch:
                flush()
    flush()
    n = counts["scored_values"]
    return dict(**counts, horizon=horizon, head=head,
                nrmse=math.sqrt(sse / n) / (magnitude / n) if n and magnitude else None,
                smape_pct=smape_sum / n if n else None)


def sources(root, group, folder):
    """Yield folder label, frequency, horizon, and a stream of native target rows."""
    if group == "gluonts":
        from gluonts.dataset.jsonl import JsonLinesFile
        info = json.loads((folder / "metadata.json").read_text())
        files = [p for p in sorted((folder / "test").rglob("*"))
                 if p.is_file() and any(p.name.endswith(s) for s in JsonLinesFile.SUFFIXES)]
        if not files:
            raise ValueError(f"Expected GluonTS JSON Lines test entries in {folder}")
        rows = (entry for file in files for entry in JsonLinesFile(file))
        yield folder.name, info["freq"], int(info["prediction_length"]), rows
    else:
        from datasets import load_from_disk
        paths = data.gift_paths(root, folder.name)
        if not paths:
            raise ValueError(f"No GIFT collections in {folder}")
        for path in paths:
            ds = load_from_disk(str(path))
            frequencies = ds.unique("freq")
            if len(frequencies) != 1:
                raise ValueError(f"Expected one frequency per GIFT folder in {path}")
            freq = str(frequencies[0])
            rows = ds.select_columns(["target"]).with_format("numpy")
            yield path.relative_to(folder.parent).as_posix(), freq, short_horizon(folder.name, freq), rows


def predictor(state, device):
    import torch
    from .model import model, forward, seed_all
    seed_all(2021)
    net = None
    current = None

    @torch.no_grad()
    def predict(x, h):
        nonlocal net, current
        if current != h:
            net = model(h, state, device).eval()
            current = h
        p, _ = forward(net, torch.from_numpy(x).unsqueeze(-1).to(device), h)
        return p.cpu().numpy()
    return predict


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--source", type=Path)
    p.add_argument("--group", choices=data.EXTERNAL, required=True)
    p.add_argument("--only", nargs="+")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args(argv)
    names = args.only or data.EXTERNAL[args.group]
    if args.batch <= 0 or not set(names) <= set(data.EXTERNAL[args.group]):
        p.error("Choose a positive batch and valid dataset names for this group")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU or specify --device cpu.")
    activate()
    state, sha = checkpoint(args.source or args.root / "source_b2048" / "tune" / "done.json")
    predict = predictor(state, args.device)
    family = "gluonts" if args.group == "gluonts" else "gift"
    for name in names:
        folder, = data.prepare_external(args.root, args.group, [name])
        conf = dict(protocol="external_last_window_v1", family=family, name=name, upstream=COMMIT,
                    source_sha256=sha, manifest_sha256=digest(folder / "olivia_source.json"),
                    code={s: digest(Path(__file__).with_name(s + ".py"))
                          for s in ("external", "data", "model", "bootstrap")},
                    batch=args.batch, device=args.device, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name() if args.device == "cuda" else None)
        key = hashlib.sha256(json.dumps(conf, sort_keys=True).encode()).hexdigest()
        out = args.root / "external_scores" / family / name / (key + ".json")
        if out.exists():
            record = json.loads(out.read_text())
            if record["config"] != conf:
                raise ValueError("External score provenance mismatch")
            print("Reused", out)
        else:
            results = [dict(dataset=label, frequency=freq, **score(rows, h, predict, args.batch))
                       for label, freq, h, rows in sources(args.root, args.group, folder)]
            record = dict(config=conf, results=results)
            write_json(out, record)
            print("Saved", out)
        for r in record["results"]:
            print("Last-window proxy", r["dataset"], r["frequency"], "H", r["horizon"],
                  "windows", r["windows"], "NRMSE", r["nrmse"], "sMAPE %", r["smape_pct"])


if __name__ == "__main__":
    main()
