"""Fit without test access, freeze a study, then evaluate only its listed runs."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import time

from .bootstrap import PROJECT, COMMIT, activate, checkpoint, digest, write_json
from .variants import VARIANTS, configure

HORIZONS = (96,192,336,720)


def controls(names):
    ordered = []
    def add(name):
        spec = VARIANTS[name]
        if spec.parent and spec.parent not in ordered:
            add(spec.parent)
        if name not in ordered:
            ordered.append(name)
    for name in (VARIANTS if names == ["all"] else names):
        add(name)
    return ordered


def effective_batch(n, requested, mode):
    if n < 1 or requested < 1:
        raise ValueError("Invalid training window count or batch size")
    if n >= requested:
        return requested
    if n == 651 and requested == 2048 and mode == "few":
        return 217  # Original ETTh2/ETTh1 720-hour recovery protocol.
    return n


def lab_revision():
    return hashlib.sha256("".join(digest(PROJECT/"olivia_lab"/f"{f}.py") for f in
        ("bootstrap","experiment","variants","data","metrics","model")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def data_batches(ds, bs, seed=None):
    import torch
    gen = torch.Generator().manual_seed(seed if seed is not None else 0)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=seed is not None,
                   drop_last=seed is not None, num_workers=0, generator=gen)


def xy(batch, h, device):
    x,y,_,_ = batch
    return x.float().to(device), y[:,-h:,0].float().to(device)


def validate(net, val, h, bs, device):
    import torch
    from .model import forward
    from .metrics import Scores
    net.eval()
    prediction, reconstruction = Scores(), Scores()
    with torch.no_grad():
        for batch in data_batches(val, bs):
            x,y = xy(batch,h,device)
            pred,rec = forward(net,x,h)
            prediction.update((y.double()-pred.double()).cpu().numpy())
            reconstruction.update((x.double()-rec.double()).cpu().numpy())
    return dict(**prediction.result(), recon=reconstruction.result()["mse"])


def pairs(zero, net, ds, h, bs, device, collector):
    import torch
    from .model import forward
    zero.eval()
    net.eval()
    with torch.no_grad():
        for batch in data_batches(ds, bs):
            x,y = xy(batch,h,device)
            z = forward(zero,x,h)[0]
            f = z if zero is net else forward(net,x,h)[0]
            collector.update(y.cpu().numpy(),z.cpu().numpy(),f.cpu().numpy())


def fit_one(spec, path, state, train, val, device):
    """Train one model, save epochs and fit coefficients on the validation split."""
    import torch
    from .model import model, seed_all, restore, forward
    from .metrics import Calibration, select
    if (path/"fit.json").is_file():
        record = read(path/"fit.json")
        check_record(path, record, spec)
        print("Reused",path,flush=True)
        return
    path.mkdir(parents=True,exist_ok=True)
    if (path/"config.json").exists() and read(path/"config.json") != spec:
        raise ValueError("Incomplete run has a different configuration. Use a new study.")
    write_json(path/"config.json",spec)
    h, seed, bs = spec["horizon"], spec["seed"], spec["eval_batch"]
    seed_all(seed)
    zero = model(h,state,device).eval()
    net = model(h,state,device)
    ctl = configure(net,h,spec["variant"],seed)
    opt = ctl.optimizer(lr=spec["lr"])
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    history = [dict(epoch=0, **validate(zero,val,h,bs,device))]
    weights = {}
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, spec["epochs"]+1):
        start = time.perf_counter()
        step_seed = seed + epoch
        seed_all(step_seed)
        net.train()
        sums = defaultdict(float)
        loader = data_batches(train,spec["batch"],step_seed)
        for step,batch in enumerate(loader,1):
            x,y = xy(batch,h,device)
            opt.zero_grad(set_to_none=True)
            f,r = forward(net,x,h)
            log = ctl.backward((f-y).square().mean(), (r-x).square().mean())
            opt.step()
            for k,v in log.items():
                sums[k] += v
            if step%100 == 0:
                print(f"{path.name} E{epoch} {step}/{len(loader)} loss {log['loss']:.6f}",flush=True)
        elapsed = time.perf_counter()-start
        record = dict(epoch=epoch, train_seconds=elapsed,
                      train_mean={k:v/len(loader) for k,v in sums.items()},
                      **validate(net,val,h,bs,device))
        history.append(record)
        file = path/f"epoch{epoch}.pt"
        tmp = file.with_suffix(".tmp")
        torch.save(net.state_dict(), tmp)
        os.replace(tmp, file)
        weights[file.name] = digest(file)
        print(path, "epoch",epoch,"validation MSE",round(record["mse"],7),flush=True)
    choice = select(history)
    restore(net, path/f"epoch{choice['forecast']}.pt")
    c = Calibration()
    pairs(zero, net, val, h, bs, device, c)
    write_json(path/"fit.json", dict(spec=spec, history=history, selected=choice, weights=weights,
           coefficients=c.freeze(),trainable=trainable,train_windows=len(train), val_windows=len(val),
           steps_per_epoch=len(loader), peak_mib=torch.cuda.max_memory_allocated()/2**20
           if device.startswith("cuda") else None))


def check_record(path, record, spec):
    if record["spec"] != spec:
        raise ValueError(f"Configuration mismatch in {path}. Choose a new --study.")
    for filename, sha in record["weights"].items():
        if digest(path/filename) != sha:
            raise ValueError(f"Checkpoint changed in {path}")


def evaluate_one(path, state, test, device, entry):
    from .model import model, seed_all, restore
    from .metrics import Paired
    name = path/"fit.json"
    if digest(name) != entry["fit_sha"]:
        raise ValueError("Frozen selection has changed")
    record = read(name)
    s = record["spec"]
    check_record(path,record,s)
    if (path/"test.json").exists():
        if read(path/"test.json")["fit_sha"] != entry["fit_sha"]:
            raise ValueError("Stale test record")
        print("Reused test",path,flush=True)
        return
    seed_all(s["seed"])
    h = s["horizon"]
    zero = model(h,state,device).eval()
    net = model(h,state,device)
    configure(net,h,s["variant"],s["seed"])
    sel = record["selected"]
    by_epoch = {}
    # All methods were specified before test access. Never re-fit coefficients here.
    for epoch in sorted(set(sel.values()) - {0}):
        restore(net, path/f"epoch{epoch}.pt")
        p = Paired(h,test.n_var,test.n_timepoint,record["coefficients"])
        pairs(zero, net, test, h, s["eval_batch"], device, p)
        scores, detail = p.result()
        by_epoch[epoch] = scores["trained"]
        if epoch == sel["forecast"]:
            main = scores
            diagnostics = detail
    by_epoch[0] = main["zero"]
    final = {k:by_epoch[v] for k,v in sel.items()}
    final.update({k:main[k] for k in ("zero","global_blend","band_blend")})
    write_json(path/"test.json",dict(fit_sha=entry["fit_sha"],scores=final,windows=len(test),
                                    diagnostics=diagnostics))
    print(path, "test MSE", {k:round(v["mse"],6) for k,v in final.items()},flush=True)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["plan","fit","lock","test"])
    p.add_argument("--root",type=Path,default=Path("runs"))
    p.add_argument("--study",default="pilot")
    p.add_argument("--source",type=Path,help="Tuned done.json, directory or trusted plain state dict")
    p.add_argument("--datasets",nargs="+",default=["ETTh2"])
    p.add_argument("--horizons",type=int,nargs="+",choices=HORIZONS,default=[192])
    p.add_argument("--settings",nargs="+",choices=["few","full"],default=["full"])
    p.add_argument("--seeds",type=int,nargs="+",default=[2021])
    p.add_argument("--variants",nargs="+",default=["baseline"],choices=[*VARIANTS,"all"])
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--eval-batch",type=int,default=512)
    p.add_argument("--lr",type=float,default=0.0008)
    p.add_argument("--epochs",type=int,choices=[1,2],default=2)
    p.add_argument("--device",default="cuda",choices=["cpu","cuda"])
    a = p.parse_args(argv)
    if not a.study.replace("_","").replace("-","").isalnum():
        p.error("Use letters, numbers, hyphens or underscores for --study.")
    if min(a.batch,a.eval_batch,a.lr) <= 0 or min(a.seeds)<0 or max(a.seeds)>2**32-4:
        p.error("Invalid batch, learning rate or seed.")
    if "all" in a.variants and len(a.variants)>1:
        p.error("Use all alone.")
    for key in ("datasets","horizons","settings","seeds","variants"):
        if len(set(vars(a)[key])) != len(vars(a)[key]):
            p.error("Duplicate "+key)
    return a


def main(argv=None):
    from . import data
    a = parse(argv)
    project = a.root/"studies"/a.study
    lock = project/"lock.json"
    if a.action != "test":
        datasets = data.resolve(a.datasets)
        variants = controls(a.variants)
        grid = list(itertools.product(datasets,a.horizons,a.settings,a.seeds))
        print(f"{len(grid)*len(variants)} training jobs including automatic parent controls")
        for name in variants:
            v = VARIANTS[name]
            print(f"{name:<19} vs {v.parent or 'zero':<18} {v.description}")
        if a.action == "plan":
            return
        if lock.exists():
            raise ValueError("Study already locked. Use test or start a new --study.")
    import torch
    activate()
    state, sha = checkpoint(a.source or a.root/"source_b2048"/"tune"/"done.json")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU or specify --device cpu.")
    env = dict(torch=str(torch.__version__),python=platform.python_version(), device=a.device,
               gpu=torch.cuda.get_device_name() if a.device=="cuda" else None)
    code = lab_revision()
    if a.action == "test":
        plan = read(lock)
        if plan["source"] != sha or plan["code"] != code:
            raise ValueError("Use the exact frozen code and tuned source.")
        previous = None
        for entry in plan["entries"]:
            path = project/entry["path"]
            s = read(path/"fit.json")["spec"]
            key = s["dataset"],s["horizon"]
            if s["environment"] != env:
                raise ValueError("Frozen environment differs from this runtime.")
            if key != previous:
                if digest(data.dataset_path(a.root,key[0])) != s["data"]:
                    raise ValueError("Dataset changed")
                test = data.make_dataset(a.root,key[0],"test",key[1])
                previous = key
            evaluate_one(path,state,test,a.device,entry)
        return
    common = dict(source=sha, code=code, environment=env, requested_batch=a.batch,
                  eval_batch=a.eval_batch, lr=a.lr, epochs=a.epochs)
    meta = project/"study.json"
    if meta.exists() and read(meta) != common:
        raise ValueError("Inconsistent study settings. Use a fresh --study.")
    if not meta.exists():
        write_json(meta,common)
    entries = []
    active = None
    for name,h,setting,seed in grid:
        if active != (name,h,setting):
            dataset_sha = data.prepare(a.root,name)["sha256"]
            train = data.make_dataset(a.root,name,"train",h,10 if setting=="few" else 100)
            val = data.make_dataset(a.root,name,"val",h)
            active = (name,h,setting)
        for variant in variants:
            path = project/name/f"h{h}"/setting/f"s{seed}"/variant
            spec = dict(dataset=name,horizon=h,setting=setting,seed=seed,variant=variant,
                control=asdict(VARIANTS[variant]),lr=a.lr,epochs=a.epochs,requested_batch=a.batch,
                batch=effective_batch(len(train),a.batch,setting),eval_batch=a.eval_batch,
                commit=COMMIT,source=sha,code=code,data=dataset_sha,environment=env)
            spec = json.loads(json.dumps(spec))
            if a.action == "fit":
                fit_one(spec,path,state,train,val,a.device)
            else:
                record = read(path/"fit.json")
                check_record(path,record,spec)
                entries.append(dict(path=path.relative_to(project).as_posix(),
                                    fit_sha=digest(path/"fit.json")))
    if a.action == "lock":
        write_json(lock,dict(source=sha,code=code,entries=entries))
        print("Frozen",lock,len(entries),"jobs. No test windows read.")


if __name__ == "__main__":
    main()
