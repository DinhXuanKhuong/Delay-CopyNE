"""Install wheelhouse without network. Call before importing runner/numpy/torch."""

import hashlib
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def install_offline(wheelhouse, target="/kaggle/working/copyne_addons", strict=True):
    wheelhouse = Path(wheelhouse).resolve()
    target = Path(target).resolve()
    info = json.loads((wheelhouse / "environment.json").read_text())
    req = Path(__file__).resolve().parent.parent / "requirements.txt"
    if info.get("requirements_sha256") != hashlib.sha256(req.read_bytes()).hexdigest():
        raise RuntimeError(
            "Wheelhouse requirements differ. Rebuild with this package tools/prepare_wheels.py; v2 wheelhouse lacks Qwen dependencies."
        )
    assert info.get("complete"), (
        "Wheel preparation incomplete; rerun prepare_wheels.py online."
    )
    fp = info["fingerprint"]
    assert fp["python_abi"] == sys.implementation.cache_tag, (
        "Python ABI differs; rebuild wheelhouse in the target Kaggle environment."
    )
    assert fp["system"] == platform.system() and fp["machine"] == platform.machine(), (
        "Platform differs"
    )
    if strict and not info["includes_torch"]:
        for name in ["torch", "torchaudio"]:
            assert metadata.version(name) == fp[name], (
                f"{name} differs from captured Kaggle image; rebuild wheels online for this image."
            )
    for name, digest in info["wheels_sha256"].items():
        path = wheelhouse / name
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024**2), b""):
                h.update(block)
        assert h.hexdigest() == digest, "Wheel hash mismatch: " + name
    target.mkdir(parents=True, exist_ok=True)
    marker = target / "copyne_environment_digest.txt"
    digest = hashlib.sha256((wheelhouse / "environment.json").read_bytes()).hexdigest()
    if not marker.exists() or marker.read_text() != digest:
        if marker.exists():
            raise RuntimeError(
                "Target contains a different environment. Use another install target."
            )
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(wheelhouse),
                "--target",
                str(target),
                "--no-deps",
                "-r",
                str(wheelhouse / "requirements.lock"),
            ]
        )
        marker.write_text(digest)
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    current = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if str(target) not in current:
        os.environ["PYTHONPATH"] = str(target) + (
            os.pathsep + os.environ["PYTHONPATH"]
            if os.environ.get("PYTHONPATH")
            else ""
        )
    importlib.invalidate_caches()
    return target
