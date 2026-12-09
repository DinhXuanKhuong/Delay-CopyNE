"""Run once on ONLINE Kaggle. Build jieba as a wheel, download all add-on deps."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig


def fingerprint():
    info = {
        "python": platform.python_version(),
        "python_abi": sys.implementation.cache_tag,
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": sysconfig.get_platform(),
    }
    for name in ["torch", "torchaudio"]:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = None
    return info


def prepare(output, include_torch=False, torch_index_url=None):
    from packaging.utils import parse_wheel_filename

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = fingerprint()
    manifest = output / "environment.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        assert old["fingerprint"] == env, (
            "Different Python/torch environment: choose a new wheelhouse directory."
        )
    req = Path(__file__).resolve().parents[1] / "requirements.txt"
    constraints = output / "base-constraints.txt"
    # Preserve numeric/compiled libraries already supplied by Kaggle.
    preserve = [
        "numpy",
        "pandas",
        "packaging",
        "protobuf",
        "PyYAML",
        "cffi",
        "tqdm",
        "regex",
        "python-dateutil",
        "scipy",
    ]
    pinned = []
    for name in preserve:
        try:
            pinned.append(name + "==" + metadata.version(name))
        except metadata.PackageNotFoundError:
            pass
    constraints.write_text("\n".join(pinned) + "\n")
    manifest.write_text(json.dumps({"fingerprint": env, "complete": False}, indent=2))
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--wheel-dir",
            str(output),
            "-r",
            str(req),
            "-c",
            str(constraints),
        ]
    )
    if include_torch:
        assert env["torch"] and env["torchaudio"], (
            "torch/torchaudio must exist in the online environment"
        )
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--only-binary=:all:",
            "--dest",
            str(output),
            "torch==" + env["torch"],
            "torchaudio==" + env["torchaudio"],
        ]
        if torch_index_url:
            cmd += ["--extra-index-url", torch_index_url]
        subprocess.check_call(cmd)
    wheels = sorted(output.glob("*.whl"))
    lock = {}
    hashes = {}
    for path in wheels:
        name, version, _, _ = parse_wheel_filename(path.name)
        if str(name) in lock and lock[str(name)] != str(version):
            raise ValueError(
                "Multiple versions in wheelhouse: "
                + str(name)
                + ". Use a new clean directory."
            )
        lock[str(name)] = str(version)
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024**2), b""):
                h.update(block)
        hashes[path.name] = h.hexdigest()
    (output / "requirements.lock").write_text(
        "\n".join(f"{k}=={v}" for k, v in sorted(lock.items())) + "\n"
    )
    data = {
        "fingerprint": env,
        "complete": True,
        "includes_torch": include_torch,
        "requirements_sha256": hashlib.sha256(req.read_bytes()).hexdigest(),
        "wheels_sha256": hashes,
        "note": "Default wheelhouse contains add-ons and their dependencies; Kaggle torch/torchaudio/CUDA remain preinstalled.",
    }
    manifest.write_text(json.dumps(data, indent=2))
    print("WHEELHOUSE READY:", output, "wheels:", len(wheels), flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-torch", action="store_true")
    parser.add_argument("--torch-index-url")
    args = parser.parse_args()
    prepare(args.output, args.include_torch, args.torch_index_url)
