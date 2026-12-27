"""Check one update on the full production model using real ETTh2 training windows."""
from pathlib import Path
import argparse
import gc
import torch
from .bootstrap import activate, checkpoint
from .data import make_dataset, prepare
from .model import forward, model, seed_all
from .variants import VARIANTS, configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("runs"))
    p.add_argument("--source",type=Path)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--variants",nargs="+",choices=["all",*VARIANTS],default=["baseline","lambda_010"])
    a = p.parse_args()
    activate()
    torch.set_num_threads(1)
    prepare(a.root,"ETTh2")
    state = checkpoint(a.source)[0] if a.source else None
    ds = make_dataset(a.root,"ETTh2","train",192)
    x,y,_,_ = torch.utils.data.default_collate([ds[0],ds[ds.n_timepoint+1]])
    x,y = x.float().to(a.device), y[:,-192:,0].float().to(a.device)
    seed_all(2021)
    zero = model(192,state,a.device)
    with torch.no_grad():
        ref = forward(zero.eval(),x,192)[0].detach().clone()
    del zero
    for name in (VARIANTS if "all" in a.variants else a.variants):
        seed_all(2021)
        net = model(192,state,a.device)
        ctl = configure(net,192,name)
        opt = ctl.optimizer()
        with torch.no_grad():
            torch.testing.assert_close(forward(net.eval(),x,192)[0],ref,rtol=1e-5,atol=1e-5)
        pred,rec = forward(net.train(),x,192)
        ctl.backward((pred-y).square().mean(),(rec-x).square().mean())
        opt.step()
        with torch.no_grad():
            output = forward(net.eval(),x,192)[0]
            if not torch.isfinite(output).all() or torch.equal(ref,output):
                raise RuntimeError(f"{name} produced nonfinite or unchanged forecasts")
        print(name, "OK", flush=True)
        del net,ctl,opt,pred,rec,output
        gc.collect()
    print("Integration check only. Two training windows. No benchmark results saved.")


if __name__ == "__main__":
    main()
