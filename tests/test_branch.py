from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from olivia_lab.branch import create, TAG, TARGET
from olivia_lab.bootstrap import verify, MANIFEST, digest


class Architecture(unittest.TestCase):
    def test_separate_project(self):
        with tempfile.TemporaryDirectory() as base:
            fork = Path(base)/"grouped"
            create(fork)
            changed = [k for k,v in MANIFEST.items() if digest(fork/"upstream"/k)!=v]
            self.assertEqual(changed,[TARGET])
            self.assertRaises(ValueError,create,fork)
            proc = subprocess.run([sys.executable,"-c",'''
import torch
from olivia_lab.bootstrap import activate, COMMIT
activate()
from layers.Attention import HarmonicAttention
torch.manual_seed(7)
a = HarmonicAttention(256,16)
z = torch.randn(2,8,256,requires_grad=True)
y, w = a(z)
assert y.shape==z.shape and torch.isfinite(y).all()
assert torch.linalg.matrix_rank(w[0,0])>1
y.square().mean().backward()
assert z.grad is not None and torch.isfinite(z.grad).all()
print(COMMIT)
'''],cwd=fork,text=True,check=True,stdout=subprocess.PIPE)
            self.assertIn(TAG,proc.stdout)
        verify()
