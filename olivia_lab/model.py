"""Downstream model setup shared by the benchmark and optional zero-shot adapters."""
from types import SimpleNamespace
import random
import numpy as np
import torch
from .bootstrap import activate

HEADS = [1, 96, 192, 336, 720]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def model(horizon, state=None, device="cpu"):
    activate()
    from models.Olivia import Model
    cfg = SimpleNamespace(head_type="prediction", data="CI", c_in=1, seq_len=512,
        pred_len=horizon, label_len=48, patch_len=64, stride=64, d_model=256, e_layers=3,
        d_layers=3, domain_len=128, horizon_lengths=HEADS)
    net = Model(cfg)
    if state is not None:
        restore(net, state)
    return net.to(device)


def restore(net, path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if all(k.startswith("module.") for k in sd):
        sd = {k[7:]:v for k,v in sd.items()}
    net.load_state_dict(sd, strict=True)


def forward(net, x, h):
    # Pinned Olivia only reads x_enc. Never pass future observations to the network.
    ys, rec = net(x, None, None, None)
    return ys[HEADS.index(h)][:,-h:,0], rec
