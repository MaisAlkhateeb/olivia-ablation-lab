"""Linux control process. Requires only the standard library of Python 3.8+."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parents[1]
BASE = Path.home()/"Mais"/"Olivia_Server"
ENV = BASE/"env311"
PY = ENV/"bin"/"python"
WHEEL = "torch @ https://download.pytorch.org/whl/cu118/torch-2.1.2%2Bcu118-cp311-cp311-linux_x86_64.whl"
VALID_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
GRID = ("variants","datasets","horizons","settings","seeds")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n")
    part.replace(path)


def identity():
    h = hashlib.sha256()
    for rel in sorted((CODE/"server/files.txt").read_text().splitlines()):
        h.update(rel.encode()+b"\0")
        h.update(hashlib.sha256((CODE/rel).read_bytes()).digest())
    return h.hexdigest()


def run(*cmd, cwd=CODE):
    print("+", *cmd, flush=True)
    subprocess.run(list(map(str,cmd)),cwd=cwd,check=True)


def inventory():
    def query(kind, fields):
        out = subprocess.check_output(["nvidia-smi","--query-"+kind+"="+fields,
                                       "--format=csv,noheader,nounits"],text=True)
        return list(csv.reader(out.splitlines(),skipinitialspace=True))
    allowed = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = allowed.split(",") if allowed is not None else None
    used = {r[0].strip() for r in query("compute-apps","gpu_uuid") if r}
    rows = []
    for i,uuid,name,free,load in query("gpu","index,uuid,name,memory.free,utilization.gpu"):
        if ids is not None and not any(i==a or (a.startswith("GPU-") and uuid.startswith(a)) for a in ids):
            continue
        rows.append(dict(index=i,uuid=uuid,name=name,free=int(free),load=int(load),busy=uuid in used))
    return rows


def choose(gpus, gpu):
    idle = [r for r in gpus if not r["busy"] and r["load"]==0
            and (gpu=="auto" or gpu==r["index"])]
    if not idle:
        raise RuntimeError("No idle visible GPU matched. Check nvidia-smi and your allocation, then retry.")
    return max(idle,key=lambda x:x["free"])


def bootstrap():
    uv = shutil.which("uv")
    if not uv and (Path.home()/".local/bin/uv").is_file():
        uv = str(Path.home()/".local/bin/uv")
    private = BASE/"tools"/"bin"/"uv"
    if not uv and not private.is_file():
        candidates = [sys.executable]+[str(Path.home()/d/"bin/python") for d in
            ("miniconda3","anaconda3","miniforge3","mambaforge")]+["/usr/bin/python3"]
        for python in candidates:
            if Path(python).is_file() and subprocess.run([python,"-m","pip","--version"],
                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
                run(python,"-m","pip","install","--disable-pip-version-check","--target",
                    BASE/"tools","--upgrade","uv==0.8.22")
                break
        else:
            raise RuntimeError("Install uv or make Python with pip available for SSH commands, then retry.")
    uv = uv or str(private)
    if not PY.is_file():
        run(uv,"venv","--python","3.11",ENV)
    stamp = ENV/"olivia.ready"
    req = hashlib.sha256((CODE/"requirements.txt").read_bytes()+WHEEL.encode()).hexdigest()
    if not stamp.is_file() or stamp.read_text().strip()!=req:
        run(uv,"pip","install","--python",PY,WHEEL,"-r","requirements.txt")
        stamp.write_text(req)
    run(PY,"-m","olivia_lab.bootstrap")
    run(PY,"-m","unittest","discover","-v")


def grid_args(c):
    args = ["--study",c["study"],"--batch",str(c["batch"]),"--eval-batch",str(c["eval_batch"])]
    for key in GRID:
        args.extend(["--"+key.replace("_","-"), *c[key].split(",")])
    return args


def source_args(c):
    if not c["existing"]:
        return []
    base = BASE/"import"
    receipt, weights = base/"tune"/"done.json",base/"tuned.pth"
    if receipt.is_file()==weights.is_file():
        raise ValueError("Provide exactly one trusted import, either import/tune/done.json with its weights or import/tuned.pth.")
    if receipt.exists() and read(receipt).get("stage")!="tune":
        raise ValueError("Use the tuned source model, not a downstream checkpoint.")
    return ["--source",str(receipt if receipt.exists() else weights)]


def prepare_project(c):
    if c["model"]=="original":
        return CODE
    dest = BASE/"grouped"/identity()
    if not dest.exists():
        run(PY,"-m","olivia_lab.branch","--dest",dest)
    if not (dest/"architecture.json").is_file():
        raise RuntimeError("Incomplete grouped project")
    run(PY,"-m","olivia_lab.bootstrap",cwd=dest)
    return dest


def execute(c, job, action):
    os.environ.update(CUDA_VISIBLE_DEVICES=c["card"]["uuid"],CUDA_DEVICE_ORDER="PCI_BUS_ID",
        OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",PYTHONNOUSERSITE="1",PYTORCH_NVML_BASED_CUDA_CHECK="0",
        MPLBACKEND="Agg",UV_HTTP_TIMEOUT="600",UV_HTTP_RETRIES="3")
    for key in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","RANK","WORLD_SIZE","LOCAL_RANK"):
        os.environ.pop(key,None)
    print("GPU", c["card"]["index"], c["card"]["name"], "study",c["study"],flush=True)
    bootstrap()
    run(PY,"-c",'''import torch
assert torch.__version__=="2.1.2+cu118" and torch.cuda.device_count()==1
x=torch.randn((128,128),device="cuda")
assert (x@x).isfinite().all() and torch.fft.rfft(x).isfinite().all()
print(torch.__version__,torch.cuda.get_device_name(0))''')
    code = prepare_project(c)
    root = BASE/"runs"/c["model"]
    study = root/"studies"/c["study"]
    src = source_args(c)
    def lab(module,*args):
        run(PY,"-u","-m","olivia_lab."+module,*args,cwd=code)
    args = grid_args(c)
    common = ["--root",root,"--study",c["study"]]
    if action=="finish":
        if not (study/"lock.json").exists():
            lab("experiment","lock","--root",root,*args,*src)
        lab("experiment","test",*common,*src)
        lab("report",*common)
        return
    lab("experiment","plan",*args)
    lab("data","--root",root,"--datasets",*c["datasets"].split(","))
    # Check model execution with two real training windows before long jobs.
    lab("smoke","--root",root,"--device","cuda","--variants","baseline","lambda_010",*src)
    if action=="smoke":
        return
    if not src:
        lab("source","--root",root,"--stage","all","--cache",BASE/"source_cache",
            "--batch-size","2048","--recover-every","500","--attempt",c["attempt"])
    lab("experiment","fit","--root",root,*args,*src)
    lab("report",*common)
    save(job/"fitted.json",c)
    print("Validation ready. Review validation.csv before Finish.",flush=True)


def worker(job, action):
    state = read(job/"task.json")
    try:
        execute(state["config"],job,action)
    except BaseException:
        traceback.print_exc()
        save(job/"status.json",dict(state="failed",action=action,log=state["log"]))
        return 1
    save(job/"status.json",dict(state="complete",action=action,log=state["log"]))
    print("Completed",action,flush=True)
    return 0


def acquire():
    fd = (BASE/"worker.lock").open("a")
    try:
        fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        raise RuntimeError("An Olivia job is already running. Check Status.")
    return fd


def active(st):
    if st.get("state")!="running":
        return st["state"]
    try:
        os.kill(st["pid"],0)
        return "running"
    except ProcessLookupError:
        return "interrupted"


def launch(a,job,study):
    with acquire() as fd:
        if a.action=="finish":
            c = read(job/"fitted.json")
            if c["release"] != identity():
                raise ValueError("The fitted source release has changed")
        else:
            if a.action=="start" and (study/"lock.json").exists():
                raise ValueError("Already locked. Run Finish or choose another study.")
            c = {k:v for k,v in vars(a).items() if k not in ("action","gpu")}
            c["release"] = identity()
            if (job/"fitted.json").exists():
                old = read(job/"fitted.json")
                for key in ("release","batch","eval_batch","existing"):
                    if old[key]!=c[key]:
                        raise ValueError("Use a different study for a change to "+key)
            source_args(c)
        cards = inventory()
        if a.gpu=="auto" and (job/"task.json").exists():
            prior = read(job/"task.json")["config"]["card"]
            if any(r["uuid"]==prior["uuid"] for r in cards):
                cards = [r for r in cards if r["uuid"]==prior["uuid"]]
        c["card"] = choose(cards,a.gpu)
        job.mkdir(exist_ok=True,parents=True)
        link = job/"code"
        if link.is_symlink():
            if (job/"code").resolve()!=CODE and identity()!=read(job/"task.json")["config"]["release"]:
                raise ValueError("Study already uses another release. Choose another study.")
        elif link.exists():
            raise ValueError("Unexpected code directory")
        else:
            link.symlink_to(CODE,target_is_directory=True)
        log = job/(time.strftime("%Y%m%d-%H%M%S")+"-"+a.action+"-"+str(os.getpid())+".log")
        save(job/"task.json",dict(config=c,log=log.name))
        with log.open("x") as out:
            proc = subprocess.Popen([sys.executable,"-u",str(CODE/"server/driver.py"),"_worker",
                    "--study",a.study,"--model",a.model],stdin=subprocess.DEVNULL,
                    stdout=out,stderr=subprocess.STDOUT,start_new_session=True,
                    pass_fds=(fd.fileno(),),cwd=CODE)
            save(job/"status.json",dict(state="running",action=a.action,log=log.name,pid=proc.pid))
            save(job/"go.json",dict(pid=proc.pid,action=a.action))
        print("Launched",a.action,"on GPU",c["card"]["index"],c["card"]["name"],"PID",proc.pid)
        print("Log",log)
        print("You can now close the SSH connection. Use Status to check progress.")


def package(job,study):
    with acquire():
        paths = list(study.glob("*.csv"))
        if not paths:
            raise RuntimeError("No completed validation or test report available yet.")
        paths += [p for p in study.rglob("*.json") if p.name in
                  ("fit.json","study.json","test.json","lock.json")]
        tmp = job/"results.part"
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                archive.write(path,path.relative_to(study))
            if (job/"fitted.json").is_file():
                archive.write(job/"fitted.json","server-settings.json")
        tmp.replace(job/"results.zip")
        print("Packaged reports and receipts",job/"results.zip")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","start","status","log","finish","download","plan","smoke","_worker"])
    p.add_argument("--study",default="pilot192")
    p.add_argument("--model",choices=["original","grouped"],default="original")
    p.add_argument("--gpu",default="auto")
    p.add_argument("--variants",default="baseline,lambda_010")
    p.add_argument("--datasets",default="ETTh2")
    p.add_argument("--horizons",default="192")
    p.add_argument("--seeds",default="2021")
    p.add_argument("--settings",default="full")
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--eval-batch",type=int,default=512)
    p.add_argument("--attempt",type=int,default=1)
    p.add_argument("--existing",action="store_true")
    a = p.parse_args()
    if not VALID_ID.fullmatch(a.study) or not re.fullmatch("auto|[0-9]+",a.gpu):
        p.error("Invalid study or GPU")
    if a.existing and a.model!="original":
        p.error("The grouped model requires fresh source training.")
    BASE.mkdir(parents=True,exist_ok=True)
    job = BASE/"jobs"/a.model/a.study
    study = BASE/"runs"/a.model/"studies"/a.study
    if a.action=="_worker":
        for _ in range(100):
            if (job/"go.json").is_file():
                go = read(job/"go.json")
                if go["pid"]==os.getpid():
                    return worker(job,go["action"])
            time.sleep(.1)
        raise RuntimeError("No launch receipt")
    if a.action=="check":
        print("Linux server",os.uname().nodename,os.uname().machine,"user",Path.home().name)
        print("Workspace",BASE,"free GiB",shutil.disk_usage(BASE).free//2**30)
        print("Source release",identity())
        if sys.version_info>=(3,11):
            run(sys.executable,"-m","olivia_lab.bootstrap")
        print("Visible GPUs, including existing compute processes")
        cards = inventory()
        for row in cards:
            print(row["index"],row["name"],row["free"],"MiB free,",row["load"],"% utilization, compute busy:",row["busy"])
        if not cards:
            raise RuntimeError("No visible NVIDIA GPUs")
        return
    if a.action in ("start","smoke","plan"):
        # Verify all names before the first model or data download.
        run(sys.executable,"-m","olivia_lab.experiment","plan",*grid_args(vars(a)))
        if a.action=="plan":
            return
    if a.action=="finish" and not (job/"fitted.json").is_file():
        raise RuntimeError("No successful fit yet. Check Status before Finish.")
    if a.action in ("start","smoke","finish"):
        return launch(a,job,study)
    if a.action=="download":
        return package(job,study)
    st = read(job/"status.json")
    print(a.study,st["action"],active(st), "GPU",read(job/"task.json")["config"]["card"]["index"])
    print("Study",study)
    if a.action=="status":
        for stage in ("pretrain","tune"):
            receipt = BASE/"runs"/a.model/"source_b2048"/stage/"done.json"
            if receipt.exists():
                print("Source stage saved",stage)
        print("Saved downstream fits",sum(1 for _ in study.rglob("fit.json")),
              "tests",sum(1 for _ in study.rglob("test.json")))
    log = job/st["log"]
    run("tail","-n","35",*(["-f"] if a.action=="log" else []),log)


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
