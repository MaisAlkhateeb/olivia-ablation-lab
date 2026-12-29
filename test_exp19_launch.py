"""Exercise the isolated launcher against a simulated server and a no-training worker."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

HERE = Path(__file__).resolve().parent

FAKE_GPU = """#!/bin/sh
case "$1" in
    --query-compute-apps=*) if [ "$BUSY" = 1 ]; then echo GPU-test1; fi ;;
    --query-gpu=*) echo '0,GPU-test0,Mock,11000,0'
                   echo '1,GPU-test1,Mock,9500,0' ;;
    *) exit 1 ;;
esac
"""
FAKE_EXP19 = """
import os, time, sys
from zipfile import ZipFile

def preflight(root):
    if not (root/'ready').is_file():
        raise ValueError('missing source')
    print('plan verified')
    return {}, 'sha'

def run(root):
    assert sys.flags.isolated and sys.flags.dont_write_bytecode
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-test1'
    assert 'RANK' not in os.environ
    assert os.getsid(0) == os.getpid()
    assert os.readlink('/proc/self/fd/0') == '/dev/null'
    print('isolated GPU 1', file=sys.stderr)
    if os.environ.get('FAIL'):
        raise RuntimeError('worker failed')
    out = root/'exp19/all_v1'
    out.mkdir(parents=True)
    for i in range(300):
        if (root/'go').exists():
            with ZipFile(out/'results.zip', 'x'):
                pass
            return
        time.sleep(.05)
    raise RuntimeError('mock timeout')
"""


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = Path(temp.name)
        self.base = home/"Mais/Olivia_Server"
        self.root = self.base/"runs/original"
        self.root.mkdir(parents=True)
        (self.root/"ready").touch()
        (self.base/"releases").mkdir()
        (self.base/"releases/frequency-6fca7603ff51").symlink_to(HERE, target_is_directory=True)
        self.script = home/"exp19_launch.py"
        shutil.copyfile(HERE/self.script.name, self.script)
        (home/"exp19.py").write_text(FAKE_EXP19)
        (home/"nvidia-smi").write_text(FAKE_GPU)
        (home/"nvidia-smi").chmod(0o700)
        self.env = dict(os.environ, HOME=str(home), PATH=str(home)+":/usr/bin:/bin",
                        RANK="2", CUDA_VISIBLE_DEVICES="0,1", BUSY="0", FAIL="")

    def invoke(self, action, ok=True, **extra):
        p = subprocess.run([sys.executable, "-I", "-B", "-u", self.script, action],
                           capture_output=True, text=True, env={**self.env, **extra}, timeout=8)
        self.assertEqual(p.returncode == 0, ok, p.stdout+p.stderr)
        return p.stdout+p.stderr

    def test_detached_worker_and_duplicate_start(self):
        self.assertIn("plan verified", self.invoke("plan"))
        self.assertIn("Worker is active", self.invoke("start"))
        try:
            self.assertIn("already running", self.invoke("start", ok=False))
            status = self.invoke("status")
            self.assertIn("Running on physical GPU 1", status)
            self.assertIn("isolated GPU 1", status)
            self.assertNotIn("COMPLETE", status)
        finally:
            (self.root/"go").touch()
        for _ in range(100):
            if not (self.base/"exp19_gpu1.pid").exists():
                break
            time.sleep(.05)
        self.assertIn("COMPLETE", self.invoke("status"))
        self.assertIn("COMPLETE", self.invoke("start", BUSY="1"))
        self.assertEqual((self.base/"exp19_gpu1.log").read_text().count("isolated GPU 1"), 1)

    def test_preflight_and_allocation(self):
        self.assertIn("No idle", self.invoke("start", ok=False, CUDA_VISIBLE_DEVICES="0"))
        self.assertIn("No idle", self.invoke("start", ok=False, BUSY="1"))
        (self.root/"ready").unlink()
        self.assertIn("missing source", self.invoke("start", ok=False))
        self.assertFalse((self.base/"exp19_gpu1.log").exists())

    def test_startup_failure(self):
        self.assertIn("stopped during startup", self.invoke("start", ok=False, FAIL="1"))
        self.assertIn("worker failed", self.invoke("status"))
        self.assertNotIn("COMPLETE", self.invoke("status"))


if __name__ == "__main__":
    unittest.main()
