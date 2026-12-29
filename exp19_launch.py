"""Server2 Experiment 19 launcher. Use env311/bin/python -I -B -u exp19_launch.py plan|start|status."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = Path.home()/"Mais"/"Olivia_Server"
CODE = HERE if (HERE/"olivia_lab").is_dir() else BASE/"releases/frequency-6fca7603ff51"
RELEASE = "fe6b54005c0832ff378f421ed7b6bfe077beda539e811e0fb4b9273423b119a9"
ROOT = BASE/"runs/original"
OUT = ROOT/"exp19/all_v1"
ZIP = OUT/"results.zip"
LOG = BASE/"exp19_gpu1.log"
PID = BASE/"exp19_gpu1.pid"

# Isolated mode omits the script directory. Use only this overlay and its pinned release.
sys.path[:0] = [str(HERE), str(CODE)]
from server import driver


def complete():
    if ZIP.is_file():
        print("COMPLETE", ZIP)
        return True
    return False


def status():
    cells = OUT/"cells"
    for label, name in (("Calibration", "rule.json"), ("Scores", "scores.json")):
        print(label, sum(p.is_file() for p in cells.rglob(name)), "/ 84")
    if complete():
        return
    try:
        pid = int(PID.read_text())
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        if os.fsencode(HERE/"exp19_launch.py") in cmd and b"_worker" in cmd:
            print("Running on physical GPU 1, PID", pid)
        else:
            print("Worker no longer active")
    except (OSError, ValueError):
        print("No active Experiment 19 worker detected")
    print("Log", LOG)
    if LOG.is_file():
        with LOG.open("rb") as f:
            f.seek(max(0, LOG.stat().st_size-8192))
            lines = f.read().decode(errors="replace").splitlines()[-12:]
            print("\n".join(line for line in lines if not line.startswith("COMPLETE ")))


def select_gpu():
    card = driver.choose(driver.inventory(), "1")
    uuid = card["uuid"]
    if not uuid.startswith("GPU-") or len(uuid) <= 4 or "," in uuid:
        raise RuntimeError("Invalid physical GPU 1 UUID")
    return uuid


def worker(fd):
    # Reassert the inherited lock on the same open file description. Keep fd open to exit.
    if not os.path.samestat(os.fstat(fd), (BASE/"worker.lock").stat()):
        raise RuntimeError("Missing shared worker lock")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(fd, False)
    if complete():
        return
    if select_gpu() != os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Physical GPU 1 selection changed")
    PID.write_text(str(os.getpid()))
    try:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), "Experiment 19, physical GPU 1, PID", os.getpid())
        import exp19
        exp19.run(ROOT)
        if not complete():
            raise RuntimeError("Worker returned without results.zip")
    finally:
        PID.unlink(missing_ok=True)


def start():
    if complete():
        return
    # Uses BASE/worker.lock and LOCK_EX | LOCK_NB, shared with the previous Olivia jobs.
    with driver.acquire() as lock:
        if complete():
            return
        import exp19
        exp19.preflight(ROOT)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=select_gpu())
        fd = lock.fileno()
        with LOG.open("a") as log:
            p = subprocess.Popen(
                [sys.executable, "-I", "-B", "-u", str(HERE/"exp19_launch.py"), "_worker", str(fd)],
                cwd=HERE, env=env, start_new_session=True, pass_fds=(fd,),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        print("Submitted on physical GPU 1, PID", p.pid, "| Log", LOG, flush=True)
        try:
            rc = p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            print("Worker is active. You can close PowerShell.")
            return
        if rc or not complete():
            raise RuntimeError(f"Worker stopped during startup (exit {rc}). Check {LOG}")


def main():
    os.umask(0o077)
    if driver.CODE != CODE.resolve() or driver.identity() != RELEASE:
        raise RuntimeError("Expected the unmodified frequency-6fca7603ff51 release")
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "RANK", "WORLD_SIZE", "LOCAL_RANK"):
        os.environ.pop(key, None)
    os.environ.update(PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg",
                      CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTORCH_NVML_BASED_CUDA_CHECK="0")
    match sys.argv[1:]:
        case ["plan"]:
            import exp19
            exp19.preflight(ROOT)
            complete()
        case ["start"]:
            start()
        case ["status"]:
            status()
        case ["_worker", fd]:
            worker(int(fd))
        case _:
            raise SystemExit("Usage: exp19_launch.py plan|start|status")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
