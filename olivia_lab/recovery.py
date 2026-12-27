"""Optional single-process source recovery. Installed in a disposable upstream copy only."""
import hashlib
import json
import math
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(data, path):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    h = digest(tmp)
    tmp.replace(path)
    if digest(path) != h:
        raise OSError("Checkpoint failed verification")
    return h


def rng_state():
    kind, keys, pos, normal, cache = np.random.get_state()
    return dict(py=random.getstate(), numpy=(kind, keys.tolist(), pos, normal, cache),
                cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["py"])
    kind, keys, pos, normal, cache = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype="uint32"), pos, normal, cache))
    torch.set_rng_state(state["cpu"])
    if state["gpu"] is not None:
        torch.cuda.set_rng_state(state["gpu"])


class IndexBatches:
    """Match torch 2.1.2 RandomSampler's first draw and avoid a 25M-element Python list."""
    def __init__(self, loader, start, seed):
        if (loader.num_workers or loader.generator is not None or not loader.drop_last
                or not isinstance(loader.sampler, RandomSampler) or loader.sampler.replacement
                or loader.sampler.generator is not None or len(loader.sampler) != len(loader.dataset)):
            raise ValueError("Expected a shuffled single-process loader with drop_last=True")
        self.n, self.size = len(loader.dataset), loader.batch_size
        self.start, self.seed = start, seed

    def __len__(self):
        return self.n // self.size - self.start

    def __iter__(self):
        if self.seed is None:
            self.seed = int(torch.empty((), dtype=torch.int64).random_().item())
        g = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(self.n, generator=g)
        for i in range(self.start, self.n // self.size):
            yield order[i * self.size:(i + 1) * self.size].tolist()


class Recovery:
    """Alternate two state files. Never mix inputs, code, options or shuffle order."""
    def __init__(self, model, optim, scheduler, stop, loader, path, epochs):
        self.run = os.environ["OLIVIA_RECOVERY_ID"]
        self.every = int(os.environ["OLIVIA_RECOVER_EVERY"])
        self.model, self.optim, self.stop = model, optim, stop
        if scheduler.lradj != "type1":
            raise ValueError("Only the pinned no-op step schedule is supported")
        self.loader, self.total, self.epochs = loader, len(loader), epochs
        self.best = Path(path) / "checkpoint.pth"
        self.dir = self.best.parent / "recovery"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.start = self.first = self.step = self.serial = 0
        self.sum, self.seed = 0.0, None
        state = self.latest()
        if state is None:
            return
        self.start, self.first = state["epoch"], state["cursor"]
        self.step, self.serial = state["step"], state["serial"]
        if not (0 <= self.start <= epochs and 0 <= self.first <= self.total
                and self.step == self.start * self.total + self.first <= epochs * self.total
                and state["batches"] == self.total and (not self.first or state["seed"] is not None)):
            raise ValueError("Inconsistent recovery cursor")
        model.load_state_dict(state["model"], strict=True)
        optim.load_state_dict(state["optimizer"])
        for k, v in state["stop"].items():
            setattr(stop, k, v)
        if state["best"] is not None:
            save(state["best"], self.best)
        self.sum, self.seed, self.rng = state["sum"], state["seed"], state["rng"]
        restore_rng(self.rng)
        print(f"Recovered after {self.step:,} updates", flush=True)

    def latest(self):
        records = []
        for meta in self.dir.glob("slot_*.json"):
            try:
                info = json.loads(meta.read_text())
                if info["id"] != self.run:
                    raise RuntimeError(f"Incompatible run in {meta}")
                records.append((int(info["serial"]), meta.with_suffix(".pt"), info["sha256"]))
            except (ValueError, KeyError, OSError) as exc:
                print("Unreadable recovery record", meta, exc)
        for serial, path, sha in sorted(records, reverse=True):
            try:
                if digest(path) != sha:
                    raise ValueError("Checkpoint digest mismatch")
                state = torch.load(path, weights_only=True, map_location="cpu")
                if state["serial"] != serial or state["id"] != self.run:
                    raise ValueError("Checkpoint identity mismatch")
                return state
            except Exception as exc:
                print("Invalid recovery slot", path, exc)
        if list(self.dir.glob("slot_*.json")):
            raise ValueError("No verified recovery slot. Inspect files before selecting a new --attempt.")
        return None

    def batches(self, epoch):
        first = self.first if epoch == self.start else 0
        if first == self.total:
            return iter(())  # Validation still pending.
        self.indices = IndexBatches(self.loader, first, self.seed if first else None)
        iterator = iter(DataLoader(self.loader.dataset, batch_sampler=self.indices,
                                   collate_fn=self.loader.collate_fn, num_workers=0))
        if first:
            restore_rng(self.rng)  # Undo extra base seed consumed at reconnect.
        return enumerate(iterator, start=first)

    def update(self, epoch, cursor, step, running):
        if step == 1 or step % self.every == 0 or cursor == self.total:
            self.persist(epoch, cursor, step, float(running.item()), self.indices.seed)

    def validated(self, epoch, step, loss):
        if not math.isfinite(float(loss)):
            raise ValueError("Nonfinite validation loss")
        self.persist(epoch + 1, 0, step, 0.0, None)

    def persist(self, epoch, cursor, step, total_loss, seed):
        if not math.isfinite(total_loss) or step != epoch * self.total + cursor:
            raise ValueError("Nonfinite training loss or invalid recovery cursor")
        best = None
        if self.stop.best_score is not None:
            best = torch.load(self.best, map_location="cpu", weights_only=True)
        stop = {}
        for key in ("counter", "best_score", "early_stop", "val_loss_min"):
            value = getattr(self.stop, key)
            stop[key] = value.item() if isinstance(value, np.generic) else value
        self.serial += 1
        state = dict(id=self.run, serial=self.serial, epoch=epoch, cursor=cursor, step=step,
                     batches=self.total, seed=seed, sum=total_loss, rng=rng_state(),
                     model=self.model.state_dict(), optimizer=self.optim.state_dict(),
                     stop=stop, best=best)
        path = self.dir / f"slot_{self.serial % 2}.pt"
        h = save(state, path)
        if self.serial == 1:
            if torch.load(path, map_location="cpu", weights_only=True)["id"] != self.run:
                raise ValueError("Recovery read-back failed")
        info = dict(id=self.run, serial=self.serial, sha256=h, step=step, epoch=epoch,
                    cursor=cursor, best_loss=stop["val_loss_min"] if best is not None else None)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, allow_nan=False))
        tmp.replace(path.with_suffix(".json"))
        print(f"Saved {step:,} updates in {path.name}", flush=True)


def install(upstream, dest, order):
    """Add recovery hooks to both source loops without changing the verified checkout."""
    whitelist = json.loads(Path(__file__).with_name("upstream.json").read_text())
    for rel, h in whitelist.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(upstream / rel, target)
        if digest(target) != h:
            raise ValueError(f"Unexpected upstream version for {rel}")

    def replace(s, old, new, n=2):
        if s.count(old) != n:
            raise ValueError(f"Unexpected source at {old}")
        return s.replace(old, new)

    xp = dest / "exp" / "exp_long_term_forecasting.py"
    raw = xp.read_text()
    start, end = raw.index("    def pretrain(self,"), raw.index("    def test(self,")
    src = raw[start:end]
    for epochs in ("pretrain_epochs", "train_epochs"):
        pattern = r"        global_step = 0\s+for epoch in range\(self.args." + epochs + r"\):"
        src, n = re.subn(pattern, f"""        from _olivia_resume import Recovery
        recovery = Recovery(self.model, model_optim, scheduler, early_stopping, train_loader,
                            path, self.args.{epochs})
        global_step = recovery.step
        for epoch in range(recovery.start, self.args.{epochs}):""", src)
        if n != 1:
            raise ValueError(f"Unexpected source loop for {epochs}")
    src = replace(src, "            self.model.train()", """            if epoch == recovery.start:
                loss_val.fill_(recovery.sum)
                count.fill_(recovery.first)
            self.model.train()""")
    src = replace(src, "in enumerate(train_loader):", "in recovery.batches(epoch):")
    src = replace(src, "loss_val += loss\n", "loss_val += loss.detach()\n")
    src = replace(src, "                global_step += 1",
                  "                global_step += 1\n                recovery.update(epoch, i+1, global_step, loss_val)")
    src = replace(src, "            early_stopping(vali_loss, self.model, path)",
                  "            early_stopping(vali_loss, self.model, path)\n            recovery.validated(epoch, global_step, vali_loss)")
    src = replace(src, "torch.load(best_model_path, map_location='cuda')",
                  "torch.load(best_model_path, map_location=self.device, weights_only=True)")
    xp.write_text("# Modified for source-stage recovery and detached loss logs.\n" + raw[:start] + src + raw[end:])
    dp = dest / "data_provider" / "data_loader_benchmark.py"
    line = "        for root, dirs, files in os.walk(self.root_path):"
    body = replace(dp.read_text(), line, line + f"""
            ordered = {order!r}
            if dirs or sorted(files) != sorted(ordered):
                raise ValueError("Unexpected source file set")
            files = ordered""", 1)
    dp.write_text("# Modified for stable file order across sessions.\n" + body)
    module = dest / "_olivia_resume.py"
    shutil.copyfile(__file__, module)
    for path in (xp, dp, module):
        compile(path.read_text(), str(path), "exec")
    return {p.relative_to(dest).as_posix(): digest(p) for p in (xp, dp, module)}
