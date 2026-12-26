"""Prepare an isolated LA runtime using existing public data and a local read-only index."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def install(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not target.is_file() or target.is_symlink() or digest(source) != digest(target):
            raise SystemExit(f"Local file differs. Move it aside before preparing again: {target}")
        return
    with source.open("rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
        return h.hexdigest()


if __name__ == "__main__":
    os.chdir(ROOT)
    for name in ("catalog.json", "chicago_cause_enums.json", "topic_vectors.npz"):
        install(ROOT / "resources" / name, DATA / name)
    if not (DATA / "evidence.sqlite").is_file():
        subprocess.run([sys.executable, "build_evidence.py"], check=True)
    from tools.codebuild_fingerprint import code_build
    build, missing = code_build(ROOT)
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    print("Local build", build)
