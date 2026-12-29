"""Build the portable PowerShell upload from the four tracked Experiment 19 modules."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import zlib

HERE = Path(__file__).resolve().parent
FILES = ("exp19.py", "exp19_math.py", "exp19_export.py", "exp19_launch.py")
STUB = '''"""Install only Experiment 19 into a separate release on the existing Olivia server.
Use python3 -I -B - start (or plan/status) with this ASCII file on standard input.
No credentials, model weights, data, or previous results are included.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zlib

SHA = "__SHA__"
DATA = (
__DATA__
)


def main():
    os.umask(0o077)
    action = sys.argv[1:] or ["start"]
    if action not in (["start"], ["status"], ["plan"]):
        raise SystemExit("Use start, plan or status.")
    base = Path.home() / "Mais/Olivia_Server"
    python = base / "env311/bin/python"
    parent = base / "releases"
    dest = parent / "exp19-all-v1"
    if not python.is_file() or not (parent/"frequency-6fca7603ff51/server/driver.py").is_file():
        raise SystemExit("Existing Olivia env311 or frequency release missing. No changes made.")
    raw = zlib.decompress(base64.b64decode(DATA, validate=True))
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise SystemExit("Incomplete transfer. No changes made.")
    files = json.loads(raw)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            folder = Path(tmp)/"release"
            folder.mkdir()
            for name, content in files.items():
                (folder/name).write_bytes(content.encode("utf8"))
            folder.rename(dest)
    if dest.is_symlink() or set(p.name for p in dest.iterdir()) != set(files):
        raise SystemExit("Unexpected installation in " + str(dest))
    for name, content in files.items():
        path = dest/name
        if path.is_symlink() or path.read_bytes() != content.encode("utf8"):
            raise SystemExit("Installed code differs. Nothing was overwritten.")
    print("Verified Experiment 19 release", dest, flush=True)
    os.execv(str(python), [str(python), "-I", "-B", "-u", str(dest/"exp19_launch.py")] + action)


if __name__ == "__main__":
    main()
'''


def build():
    raw = json.dumps({k: (HERE/k).read_text(encoding="utf8") for k in FILES},
                     sort_keys=True, ensure_ascii=True).encode("ascii")
    data = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    chunks = "\n".join("    "+repr(s) for s in textwrap.wrap(data, 88))
    return STUB.replace("__SHA__", hashlib.sha256(raw).hexdigest()).replace("__DATA__", chunks)


if __name__ == "__main__":
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else "Olivia_Exp19_GPU1.py")
    with dest.open("xb") as f:
        f.write(build().encode("ascii"))
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)
