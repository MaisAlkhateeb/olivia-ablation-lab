"""Verify the original Olivia distribution before importing any of its code."""
from pathlib import Path
import sys
import hashlib
import json
import os
import tempfile

COMMIT = "a7fffbfdf2ad98f661e0a652021b97b36e8496ea"
PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / "upstream"
MANIFEST = json.loads(Path(__file__).with_name("upstream.json").read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(upstream=UPSTREAM):
    path = Path(upstream).resolve()
    for f, ref in MANIFEST.items():
        if digest(path/f) != ref:
            raise ValueError(f"Upstream content mismatch for {f}. Restore commit {COMMIT}.")
    return path


def activate(upstream=UPSTREAM):
    path = verify(upstream)
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def checkpoint(path):
    """Resolve a trusted source manifest or a user-supplied plain state dict."""
    path = Path(path).expanduser().resolve(strict=True)
    if path.is_dir():
        path = path / "done.json"
    if path.suffix != ".json":
        return path, digest(path)
    rec = json.loads(path.read_text())
    target = (path.parent / rec["weights"]).resolve(strict=True)
    if not target.is_relative_to(path.parent) or digest(target) != rec["sha256"]:
        raise ValueError(f"Unexpected checkpoint path or digest in {path}")
    if rec.get("commit", COMMIT) != COMMIT:
        raise ValueError("Source commit mismatch")
    return target, rec["sha256"]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    data = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


if __name__ == "__main__":
    print(f"Verified {len(MANIFEST)} files from TSTS13/Olivia @ {COMMIT} in {verify()}")
