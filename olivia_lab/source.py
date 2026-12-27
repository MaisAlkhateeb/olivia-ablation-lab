"""Reconstruct the eleven source groups and run the pinned single-GPU Olivia stages."""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bootstrap import COMMIT, UPSTREAM, checkpoint, digest as sha, verify

HF_REV = "7326ff5f4578da73d843fd675d760c6c6054017f"
HF_ROOT = f"https://huggingface.co/datasets/thuml/UTSD/resolve/{HF_REV}"
# Only the shards containing the selected item families are needed.
PARTS = {
    16: "c31d14f5fd57090322377ba98f0cd31051346af2cf9496b325a4b9c3e750873b",
    17: "1c97a8455ea388d5c66a315ecfb235e65118ddaa0636be790b92edb813842255",
    39: "98d8427f338e6fa3ac1c07111ccc5b9e0624b21c4561cb853a53a5481761e10b",
    41: "d394deb167f0a7450cfcbbd2c91464864892de49744133184cd0bed4a745373e",
    42: "21251558c4463dc46949a496557d1a09419454d7f42002c6bcc89f97adcc35cb",
    43: "35a2eb761c4c31a86b9e0133f669d1606518fecee4aa2b0c72c82295a40fd8ae",
    44: "91eb7ed193135edc77d2862659fe19faf858af992977a59009d5b89d1c6684e1",
    45: "d45144119d47258b4d067ede9be13201c7f6612f845ea179bef78383f4374bb7",
    46: "c6a9d8bbf55a848974f336c1a755fe03a7e7abb034947612fde9fbbb48b8e803",
    47: "2c631c304e83f668d136462de0597c4b7971550976ece49be078e9d9cf56b7e0",
    48: "8893789de14db7836ccd276b682c48393ffec05637d419301a17eec5dae63a51",
    49: "bc435e1507c57235b3304d8ee91db40d11020999ad515b66e28f656c35c5f130",
    50: "a259890f2e7202185c048d5e7a6a6e091ba3093ac3e74c993f13347fcab84ac7",
    51: "386383638bf35ecfc0a158e04df3b411758aeddcbf7fe7b97bfa5ff509cef2bf",
    52: "4d084eb509475f93dd3a20dcee416b3f7c7a36bbc918b0cc58ff521aab21a686",
    53: "ad82c3319c2da170e9a03ee7d0b7004585ae08a29642022b8e28bb0bcfed559a",
    54: "ff5cc2990562a540f26fc4c3dbcbcf22249296d9111c185f145dde85dc7612a5",
    55: "668b909c6e2e658c1b68b9374a08be8c6cfd10c20bb5623f4341bd96c052bac1",
    56: "be12aff665e85717cbeaa4183546d10d2866b1a900475a1c60154882cbf3582c",
    57: "375ad981c93a5127aa2a1497a7dafc43dfcbadb02efdaa2e330f4238a1c84a68",
    58: "c780a3fe26436b800e63e071b036a5a6a308c2e2cbeb0b21b66e7c0e455b2a5a",
    59: "4557aa72ecc8770bc230c1028cee10e20acddfe4b6feb8885076a46bd5590e05",
    60: "b3b753f34a42f751b0114a7b4d47625df1e7597096e362000aa1ac751ede869a",
    61: "28d58c6faebc7422e25af27bd96e17f4a1e4ae8bfac10251188525d388f8352b",
    62: "1fbe41131546ececc32ea116899476f04a9d2f2229baf0c46f3ed1239abafb82",
    63: "37fa33f97600734d284c7c72712a2ebab64fc9f42212ee14059830d0715a5dd2",
    64: "6305b0293bf860bef54d2ffe1662abd7bbc7c487c416c9b90a5420b2db662be9",
    65: "a73fef89e323d5f62a46442adb62145bb02df9bd2ed780e4109d4413a14a1027",
    66: "05be234948f307747d751cf97f192e04237fe115622109efeba35dfa4b868502",
    67: "f52430f13103ce5ac528342683a43d385e1553e5b9d0e8f51041a2db5bb8ec28",
    68: "ae114315bab35d86920ab3cb7cd30339b40ef80d43d299e0abfe741f6c447a5c",
    69: "a62b250e9bd03a00382461f677f11ccbc932359dcdcf24ef8c35a7c5110b6ca5",
    70: "8a55b250c6df7435581ddfcd487356215ebb748c801aa6849e5c6f21eb397cb9",
    71: "fd4173ff773a6d41be9e8e02eb2d516e383abd56f2671d10a31ba4a32a3ef218",
    72: "6b503f8adcb728dc06629bb34a3a323dfb5361c06e575988a2a961d020fdcfa0",
    73: "16eedf41c67d57690a0938f3acbadbacfd62fb7c3fe29fe1d50596550edac134",
    74: "19190952259e67b91f69307f16de07676a61f4dc9e1575cf0270514123529c9c",
    75: "67a4a1a3cf61ca49f09da65ff8a5dfb6eb2aa3f7532342995beb8643907bf419",
    76: "492da74b33bc04e8cc1ef2e2186d020d747792062921cceba1d17eb7d0b2a47f",
    77: "0e11dbe7ce381e9ffaccd39b6e29128a2595582e330649fc654c1d82dd600a6d",
    78: "982e13a9e25deb9f5f3eac2bf43f8f4936212078a7da09733230901d2036cab7",
    79: "78ff47d3ed0fc8aa2c2760743e24d50ff83c439a17ad6b6461c6ef38e8c1b01d",
}
# UTSD item family -> saved name, number of independent series, raw values
FAMILIES = {
    "Health_PigCVP": ("PigCVP", 312, 624_000),
    "Nature_kdd_cup_2018_dataset_without_missing_values": ("KDD_Cup_2018", 270, 2_942_364),
    "Nature_temperature_rain_dataset_without_missing_values": ("Temperature_Rain", 32_072, 23_252_200),
    "Nature_sunspot_dataset_without_missing_values": ("Sunspot", 1, 73_924),
    "Nature_saugeenday_dataset": ("Saugeen_River_Flow", 1, 23_741),
    "Environment_BeijingPM25Quality": ("Beijing_PM25", 9, 3_664_656),
    "Energy_australian_electricity_demand_dataset": ("Australian_Electricity_Demand", 5, 1_155_264),
    "Transport_pedestrian_counts_dataset": ("Pedestrian_Counts", 66, 3_132_346),
}
WIND_HASH = "14a1788b62c15e7c349766da706fa40785cecaaac7cf31ace9eee98ee89b4afc"
WIND_RANGE = (834110932, 863699519)  # inclusive bytes of the full UTSD-12G record
PEMS = {
    "PEMS04": ((16992, 307, 3), "95a3c9b720fffdb85f0330d09bfab41b0b3cad0ca86c0d7d5f3accacb4ac999a"),
    "PEMS08": ((17856, 170, 3), "e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075"),
}
TOTALS = (67_021_834, 50_517_706)
TRAIN_WINDOWS = {"pretrain": 25_288_695, "tune": 23_133_644}
EPOCHS = {"pretrain": 10, "tune": 2}


def record(path, obj):
    # Keep the previous manifest serialization so existing runs can be verified.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def downloads():
    for i, h in PARTS.items():
        yield f"1g_{i:02d}.arrow", [f"{HF_ROOT}/UTSD-1G/data-{i:05d}-of-00080.arrow"], h, None
    yield "Wind.f32", [f"{HF_ROOT}/UTSD-12G/data-00078-of-00080.arrow"], WIND_HASH, WIND_RANGE
    for name, (_, h) in PEMS.items():
        yield name + ".npz", [
            f"https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/main/data/{name}/{name}.npz",
            "https://raw.githubusercontent.com/RuiAN77/CastorTS/"
            f"34647731061742af4c9454f8b77c97466f67d6a3/code%20%26%20data/dataset/pretrain/transport/{name.lower()}/{name}.npz",
        ], h, None


def stream(response, out, bounds):
    if bounds is None:
        shutil.copyfileobj(response, out, 1 << 20)
        return
    lo, hi = bounds
    if response.status == 200:  # Server ignored the Range header.
        left = lo
        while left:
            chunk = response.read(min(1 << 20, left))
            if not chunk:
                raise ValueError("Truncated wind shard")
            left -= len(chunk)
    elif response.status != 206:
        raise ValueError(f"Unexpected range status {response.status}")
    data = response.read(hi - lo + 1)
    if len(data) != hi - lo + 1:
        raise ValueError("Truncated Wind value array")
    out.write(data)


def fetch(cache, spec):
    name, urls, expected, bounds = spec
    path = cache / name
    if path.is_file() and sha(path) == expected:
        return
    for attempt in range(4):
        tmp = None
        try:
            headers = {"Accept-Encoding": "identity"}
            if bounds is not None:
                headers["Range"] = f"bytes={bounds[0]}-{bounds[1]}"
            req = urllib.request.Request(urls[attempt % len(urls)], headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, tempfile.NamedTemporaryFile(
                dir=cache, delete=False
            ) as out:
                tmp = Path(out.name)
                stream(resp, out, bounds)
            if sha(tmp) != expected:
                raise ValueError(f"Unexpected SHA-256 for {name}")
            tmp.replace(path)
            print("Verified", name, flush=True)
            return
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed to verify {name} in {cache}") from exc
            time.sleep(2 ** attempt)
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


def read_groups(cache):
    import pyarrow as pa

    groups = defaultdict(list)
    for i in PARTS:
        with pa.memory_map(str(cache / f"1g_{i:02d}.arrow"), "r") as mm:
            for batch in pa.ipc.open_stream(mm):
                for j, item in enumerate(batch.column("item_id").to_pylist()):
                    key = item.rsplit("_", 2)[0]
                    if key in FAMILIES:
                        values = batch.column("target")[j].values.to_numpy(zero_copy_only=False)
                        groups[key].append((item, np.array(values, dtype=np.float32, copy=True)))
    return groups


def build(cache, dest):
    """Write one matrix per family and length. Never concatenate series end to end."""
    groups = read_groups(cache)
    counts = {}

    def save_series(title, items, size, total):
        if len(items) != size or len({k for k, _ in items}) != size or sum(x.size for _, x in items) != total:
            raise ValueError(f"Unexpected or duplicated series in {title}")
        matrix = defaultdict(list)
        for item, x in sorted(items):
            if x.ndim != 1 or not np.isfinite(x).all():
                raise ValueError(f"Invalid series {item}")
            matrix[len(x)].append(x)
        for n, cols in sorted(matrix.items()):
            np.save(dest / f"{title}_{n}.npy", np.column_stack(cols), allow_pickle=False)
        counts[title] = [total, total]

    for key, (title, size, total) in FAMILIES.items():
        save_series(title, groups[key], size, total)
    wind = np.fromfile(cache / "Wind.f32", dtype="<f4")
    save_series("Wind", [("Energy_wind_4_seconds_dataset_0_0", wind)], 1, 7_397_147)
    for name, (shape, _) in PEMS.items():
        path = cache / (name + ".npz")
        with np.load(path, allow_pickle=False) as npz:
            x = npz["data"]
            if x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid source {name}")
            counts[name] = [x.size, x[:, :, 0].size]
        shutil.copyfile(path, dest / path.name)
    raw, used = map(int, np.sum(list(counts.values()), axis=0))
    if len(counts) != 11 or (raw, used) != TOTALS:
        raise ValueError("Source totals do not match the reconstruction")
    return dict(counts=counts, files={p.name: sha(p) for p in dest.iterdir()}, raw=raw, used=used)


def check_corpus(dest, stats):
    if (stats["raw"], stats["used"]) != TOTALS or len(stats["counts"]) != 11:
        raise ValueError("Unrecognized dataset manifest")
    if {p.name for p in dest.iterdir()} != set(stats["files"]):
        raise ValueError(f"Unexpected files in {dest}. Select a new --work directory.")
    for name, h in stats["files"].items():
        if sha(dest / name) != h:
            raise ValueError(f"{name} changed. Select a new --work directory to reconstruct.")


def prepare(manifest, cache, work):
    work.mkdir(parents=True, exist_ok=True)
    dest = work / "table7_v1"
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    if dest.exists():
        if previous is None:
            raise ValueError(f"No manifest for {dest}. Select a new --work directory.")
        check_corpus(dest, previous)
        return dest
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda spec: fetch(cache, spec), downloads()))
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        staging = Path(scratch) / "rebuilt"
        staging.mkdir()
        stats = build(cache, staging)
        if previous is not None and previous != stats:
            raise ValueError("Existing source manifest differs. Choose a new --root.")
        if previous is None:
            record(manifest, stats)
        staging.rename(dest)
    return dest


def counts(dest, batch):
    """Mirror UTSDDatasetBenchmark split arithmetic before reserving a GPU."""
    windows = {k: dict(train=0, val=0) for k in EPOCHS}
    for path in dest.iterdir():
        if path.suffix == ".npz":
            n, channels, _ = PEMS[path.stem][0]
        else:
            n, channels = np.load(path, mmap_mode="r", allow_pickle=False).shape
        train, test = int(n * 0.9), int(n * (1 - 0.9) / 2)
        for k, h in (("pretrain", 96), ("tune", 720)):
            windows[k]["train"] += max(0, train - 512 - h + 1) * channels
            windows[k]["val"] += max(0, n - train - test - h + 1) * channels
    for k, sizes in windows.items():
        if sizes["train"] != TRAIN_WINDOWS[k] or min(sizes.values()) < batch:
            raise ValueError(f"{k} windows differ from reference or too few for one batch: {sizes}")
        sizes["steps"] = sizes["train"] // batch
        sizes["updates"] = sizes["steps"] * EPOCHS[k]
    return windows


def flags(stage, batch):
    pre = stage == "pretrain"
    return dict(task_name="long_term_forecast", model="Olivia_CL" if pre else "Olivia",
                model_id="UTSD", data="UTSD", data_path="unused.npy",
                is_pretraining=int(pre), is_training=int(not pre), is_zeroshot=0,
                train_test=0, percent=100, features="M", freq="h", head_type="pretrain",
                seq_len=512, label_len=48, pred_len=96, patch_len=64, stride=64,
                c_in=1, d_model=256, n_heads=16, e_layers=3, d_layers=3, d_ff=256,
                domain_len=128, embed="timeF", num_workers=0, batch_size=batch,
                pretrain_epochs=10, train_epochs=2, learning_rate=0.001 if pre else 0.0008,
                patience=10, itr=1, weight_decay=0.1, adam_beta1=0.9, adam_beta2=0.95)


def weight(job, stage):
    model = "Olivia_CL" if stage == "pretrain" else "Olivia"
    label = f"long_term_forecast_{model}_UTSD_ftM_sl512_ll48_pl96_pl64_dm256_nh16_el3_dl3_df256_fc1_ebtimeF_dtTrue_0"
    return job / "checkpoints" / label / "checkpoint.pth"


def load(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if not state or not all(torch.is_tensor(t) and torch.isfinite(t).all() for t in state.values()):
        raise ValueError(f"Invalid weights at {path}")
    return state


def convert_prefix(source, target):
    """The one-GPU writer omits module. but the UTSD constructor expects it."""
    import torch

    state = load(source)
    if not {"W_pos", "ortho_trans.v"} <= state.keys() or any(k.startswith("module.") for k in state):
        raise ValueError("Unexpected single-GPU pretrain state")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save({"module." + k: t for k, t in state.items()}, tmp)
    copy = load(tmp)
    if len(copy) != len(state) or not all(torch.equal(t, copy["module." + k]) for k, t in state.items()):
        raise ValueError("Tensor values changed during key conversion")
    tmp.replace(target)


def existing(root, batch, stage):
    """Validate both generation and historical notebook receipts, recursively."""
    path = root / f"source_b{batch}" / stage / "done.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Complete {stage} first.")
    rec = json.loads(path.read_text())
    expected = dict(commit=COMMIT, stage=stage, source_batch=batch, data_sha256=sha(root / "records/dataset.json"))
    if stage == "tune":
        expected["input_weights_sha256"] = existing(root, batch, "pretrain")[1]
    if any(rec.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Incompatible stage, code, input weights or manifest in {path}")
    return checkpoint(path)


def execute(cmd, job, env):
    print(shlex.join(cmd), flush=True)
    start = time.monotonic()
    with (job / "run.log").open("a", encoding="utf8") as out:
        out.write("\n" + shlex.join(cmd) + "\n")
        with subprocess.Popen(cmd, cwd=job, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    print(line.rstrip(), flush=True)
            except BaseException:
                proc.terminate()
                raise
            if proc.wait() != 0:
                raise RuntimeError(f"Training stopped. Inspect {job / 'run.log'}.")
    return round(time.monotonic() - start, 2)


def validate_log(log, stage, steps):
    pattern = r"Epoch: (\d+), Steps: (\d+) \| Train Loss: (\S+) Vali Loss: (\S+)"
    history = {}
    for ep, n, train, val in re.findall(pattern, log.read_text()):
        if int(n) != steps or not all(math.isfinite(float(x)) for x in (train, val)):
            raise ValueError(f"Unexpected training step count or nonfinite loss in {log}")
        history[int(ep)] = dict(train=float(train), val=float(val))
    if set(history) != set(range(1, EPOCHS[stage] + 1)):
        raise ValueError(f"Missing epoch summaries in {log}")
    return history


def launch(args, stage, corpus, sizes, scratch):
    import torch

    folder = args.root / f"source_b{args.batch_size}" / stage
    job = folder / f"attempt_{args.attempt:02d}"
    cfg = job / "configuration.json"
    recover = args.recover_every
    if job.exists() and (not recover or not cfg.is_file()):
        raise FileExistsError(f"{job} is preserved. Use a fresh --attempt or restore the prior recovery options.")
    spec = flags(stage, args.batch_size)
    data_hash = sha(args.root / "records/dataset.json")
    order = next(os.walk(corpus))[2]
    old = json.loads(cfg.read_text()) if cfg.exists() else None
    if old is not None:
        if sorted(order) != sorted(old.get("file_order", [])):
            raise ValueError("Unexpected source file set")
        order = old["file_order"]

    repo = args.upstream
    patches = {}
    if recover:
        from .recovery import install
        repo = scratch / stage
        patches = install(args.upstream, repo, order)
    runtime = dict(python=platform.python_version(), torch=str(torch.__version__),
                   cuda=torch.version.cuda, numpy=np.__version__, device=torch.cuda.get_device_name(0))
    config = dict(stage=stage, commit=COMMIT, horizon=96, data_sha256=data_hash, file_order=order,
                  source_batch=args.batch_size, source_revision=HF_REV, flags=spec, patches=patches,
                  recover_every=recover, hardware=runtime, sizes=sizes, source_script_sha256=sha(__file__))
    if stage == "tune":
        prior, config["input_weights_sha256"] = existing(args.root, args.batch_size, "pretrain")
    if old is not None and old != config:
        raise ValueError("Source configuration changed. Restore the prior settings or choose a new --attempt.")
    if old is None:
        job.mkdir(parents=True)
        record(cfg, config)
    if stage == "tune":
        convert_prefix(prior, weight(job, "pretrain"))
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
               OLIVIA_RECOVERY_ID=sha(cfg), OLIVIA_RECOVER_EVERY=str(recover))
    cmd = [sys.executable, "-u", str(repo / "run.py"), "--root_path", str(corpus)]
    cmd += [v for k, x in spec.items() for v in ("--" + k, str(x))]
    duration = execute(cmd, job, env)
    history = validate_log(job / "run.log", stage, sizes["steps"])
    saved = weight(job, stage)
    load(saved)
    if (folder / "done.json").exists():
        raise FileExistsError("Another process completed this run")
    config.update(weights=str(saved.relative_to(folder)), sha256=sha(saved),
                  run=dict(command=cmd, last_session_seconds=duration, history=history))
    record(folder / "done.json", config)
    print("Verified", stage, existing(args.root, args.batch_size, stage)[0], flush=True)


def run(args):
    verify(args.upstream)
    todo = []
    if args.stage == "tune":
        existing(args.root, args.batch_size, "pretrain")
    for stage in EPOCHS:
        if args.stage not in (stage, "all"):
            continue
        done = args.root / f"source_b{args.batch_size}" / stage / "done.json"
        if done.exists():
            print("Reusing", stage, existing(args.root, args.batch_size, stage)[0], flush=True)
        else:
            todo.append(stage)
    if not todo and args.stage != "prepare":
        return
    if todo:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Training needs CUDA. Use --stage prepare for CPU-only data setup.")
    manifest = args.root / "records/dataset.json"
    corpus = prepare(manifest, args.cache, args.work)
    sizes = counts(corpus, args.batch_size)
    print("Verified 11 source groups", corpus, "| raw and loader totals", TOTALS, flush=True)
    print(json.dumps(sizes, indent=2), flush=True)
    with tempfile.TemporaryDirectory(dir=args.work) as scratch:
        for stage in todo:
            launch(args, stage, corpus, sizes[stage], Path(scratch))


def main(argv=None):
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "pretrain", "tune", "all"], required=True)
    parser.add_argument("--root", type=Path, required=True, help="Persistent experiment directory")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--cache", type=Path, help="Verified source downloads, default ROOT/source_cache")
    parser.add_argument("--work", type=Path, help="Local staging, default ROOT/source_work")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--attempt", type=int, default=1, help="New number for a fresh attempt of an incomplete stage")
    parser.add_argument("--recover-every", type=int, default=0, metavar="N",
                        help="Opt-in modified source copy with periodic recovery every N updates")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.attempt) < 1 or args.recover_every < 0:
        parser.error("Batch size and attempt must be positive. Recovery interval must be nonnegative.")
    args.root = args.root.expanduser().resolve()
    args.upstream = args.upstream.expanduser().resolve()
    args.work = (args.work or args.root / "source_work").expanduser().resolve()
    args.cache = (args.cache or args.root / "source_cache").expanduser().resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    # A local lock also works when persistent storage does not implement flock.
    key = hashlib.sha256(str(args.root).encode()).hexdigest()
    with (Path(tempfile.gettempdir()) / f"olivia-{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
