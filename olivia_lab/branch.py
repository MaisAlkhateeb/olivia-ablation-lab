"""Make a separate project to test one architectural change from initialization."""
import argparse
import json
import shutil
from pathlib import Path
from .bootstrap import PROJECT, COMMIT, MANIFEST, verify, digest, write_json

TAG = "+local.grouped-query.v1"
TARGET = "layers/Attention.py"
BEFORE = "q_ini = Z.mean(dim=1, keepdim=True).expand(B, M, D)"
AFTER = """# Local experiment. Average contiguous equal-size token groups.
        if L % M:
            raise ValueError("Grouped queries require a multiple of M tokens")
        q_ini = Z.reshape(B, M, L // M, D).mean(dim=2)"""


def create(dest):
    dest = Path(dest).resolve()
    if dest.is_relative_to(PROJECT) or dest.exists() or TAG in COMMIT:
        raise ValueError("Choose a new directory outside the original project.")
    src = verify()
    original = (src/TARGET).read_text()
    if original.count(BEFORE)!=1:
        raise ValueError("Unexpected original attention implementation")
    dest.mkdir(parents=True)
    for rel in [*["upstream/"+k for k in MANIFEST],
                *["olivia_lab/"+p.name for p in (PROJECT/"olivia_lab").glob("*.py")],
                "requirements.txt","references/etth2_historical.csv","references/olivia_tslib.csv"]:
        target = dest/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PROJECT/rel,target)
    mod = dest/"upstream"/TARGET
    mod.write_text(original.replace(BEFORE,AFTER))
    altered = digest(mod)
    write_json(dest/"olivia_lab/upstream.json",{**MANIFEST,TARGET:altered})
    bootstrap = dest/"olivia_lab/bootstrap.py"
    txt = bootstrap.read_text().replace(f'COMMIT = "{COMMIT}"',f'COMMIT = "{COMMIT+TAG}"')
    if COMMIT+TAG not in txt:
        raise RuntimeError("Missing local revision tag")
    bootstrap.write_text(txt)
    write_json(dest/"architecture.json",dict(base=COMMIT,local_revision=COMMIT+TAG,path=TARGET,
               original_sha=MANIFEST[TARGET],modified_sha=altered,before=BEFORE,after=AFTER))
    print("Separate grouped-query experiment generated in",dest)
    print("Train fresh source weights using a new root. Use the baseline arm here.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest",required=True,type=Path)
    create(p.parse_args().dest)
