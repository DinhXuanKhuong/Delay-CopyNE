"""GPU scheduler: disjoint balanced utterance shards, arbitrary 1..4 CUDA GPUs."""

import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from .config import load_config
from .session import atomic_json
from .semantic import embedding_identity, resolve_model_path


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def prepare(cfg):

    ns = {
        "Path": Path,
        "TEST_SPLIT": cfg["split"],
        "MAX_SAMPLES": cfg["max_samples"],
        "CHECKPOINT": Path(cfg["checkpoint"]),
        "CODE_ROOT": Path(cfg["code_root"]),
        "AISHELL_ROOT": Path(cfg["audio_root"]),
        "MIN_NE_LENGTH": cfg["min_ne_length"],
    }
    rt = Path(__file__).parent / "runtime"
    for name in ["metadata", "pool"]:
        p = rt / (name + ".py")
        exec(compile(p.read_text(), str(p), "exec"), ns)
    for field, key in [
        ("checkpoint", "CHECKPOINT"),
        ("code_root", "CODE_ROOT"),
        ("audio_root", "AISHELL_ROOT"),
    ]:
        cfg[field] = str(ns[key])
    package_hash = hashlib.sha256()
    for path in sorted(Path(__file__).parent.rglob("*.py")):
        package_hash.update(str(path.relative_to(Path(__file__).parent)).encode())
        package_hash.update(path.read_bytes())
    model_source_hash = hashlib.sha256()
    for path in sorted(Path(cfg["code_root"]).rglob("*.py")):
        model_source_hash.update(str(path.relative_to(cfg["code_root"])).encode())
        model_source_hash.update(path.read_bytes())
    embedding_sha = None
    if any(e["semantic"]["enabled"] for e in cfg["experiments"]):
        cfg["embedding"]["model_path"] = str(
            resolve_model_path(cfg["embedding"]["model_path"])
        )
        embedding_sha = embedding_identity(cfg["embedding"], ns["full_pool"])
    content_cfg = {
        k: v
        for k, v in cfg.items()
        if k
        not in ["output_root", "resume_from", "gpu_ids", "max_workers", "allow_cpu"]
    }
    versions = {}
    for package in [
        "torch",
        "torchaudio",
        "numpy",
        "pandas",
        "jieba",
        "pypinyin",
        "typeguard",
        "transformers",
        "safetensors",
        "tokenizers",
    ]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    manifest = {
        "version": "delay-semantic-v1",
        "embedding_sha256": embedding_sha,
        "config": content_cfg,
        "runtime_sha256": package_hash.hexdigest(),
        "model_source_sha256": model_source_hash.hexdigest(),
        "checkpoint": sha_file(cfg["checkpoint"]),
        "metadata": sha_file(ns["DATA_META"]),
        "dictionary": sha_file(ns["DICT_FILE"]),
        "model_config": sha_file(ns["CONFIG_FILE"]),
        "cmvn": sha_file(ns["CMVN_FILE"]),
        "vocab_files": {
            p.name: sha_file(p)
            for p in [
                Path(cfg["code_root"]) / "data_to_upload/multi_char.vocab",
                Path(cfg["code_root"]) / "data_to_upload/aishell_vocab/char.vocab",
            ]
            if p.exists()
        },
        "keys": [r["key"] for r in ns["rows"]],
        "audio_inventory": hashlib.sha256(
            json.dumps(
                [
                    (r["key"], Path(r["_wav"]).name, Path(r["_wav"]).stat().st_size)
                    for r in ns["rows"]
                ]
            ).encode()
        ).hexdigest(),
        "versions": versions,
    }
    run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    directory = Path(cfg["output_root"]) / run_id
    directory.mkdir(parents=True, exist_ok=True)
    if cfg["resume_from"]:
        old = Path(cfg["resume_from"])
        assert json.loads((old / "manifest.json").read_text()) == manifest, (
            "Resume manifest differs"
        )
        if old.resolve() != directory.resolve():
            shutil.copytree(old, directory, dirs_exist_ok=True)
    if (directory / "manifest.json").exists():
        assert json.loads((directory / "manifest.json").read_text()) == manifest
    atomic_json(directory / "manifest.json", manifest)
    atomic_json(directory / "config_resolved.json", cfg)
    return cfg, directory, ns["rows"]


def choose_gpus(cfg):
    import torch

    n = torch.cuda.device_count()
    ids = (
        list(range(min(cfg["max_workers"], n)))
        if cfg["gpu_ids"] == "auto"
        else list(cfg["gpu_ids"])
    )
    assert len(ids) == len(set(ids)) and all(
        isinstance(i, int) and 0 <= i < n for i in ids
    ), "Invalid gpu_ids"
    if not ids:
        if not cfg["allow_cpu"]:
            raise RuntimeError(
                "No CUDA GPU: select Kaggle accelerator or set allow_cpu=True for debugging."
            )
        return [None]
    if len(ids) > cfg["max_workers"]:
        raise ValueError("gpu_ids exceeds max_workers")
    return ids


def launch(cfg, directory, rows):
    started = time.monotonic()
    import torch

    devices = choose_gpus(cfg)
    bins = [[] for _ in devices]
    loads = [0] * len(devices)
    for row in sorted(rows, key=lambda r: (-Path(r["_wav"]).stat().st_size, r["key"])):
        j = min(range(len(loads)), key=lambda i: loads[i])
        bins[j].append(row["key"])
        loads[j] += Path(row["_wav"]).stat().st_size ** 2
    device_info = [
        {
            "logical_id": d,
            "name": torch.cuda.get_device_name(d) if d is not None else "cpu",
        }
        for d in devices
    ]
    hardware = {
        "embedding_dtype": cfg["embedding"]["dtype"],
        "tf32": cfg["tf32"],
        "devices": device_info,
        "worker_count": sum(bool(b) for b in bins),
        "dtype": "float32",
        "started_epoch_s": time.time(),
    }
    atomic_json(directory / "hardware.json", hardware)
    with (directory / "hardware_history.jsonl").open("a") as f:
        f.write(json.dumps(hardware) + "\n")
    if any(e["semantic"]["enabled"] for e in cfg["experiments"]):
        cache = directory / "entity_embeddings.npy"
        pool = (
            json.loads((directory / "dictionary.json").read_text())
            if (directory / "dictionary.json").exists()
            else None
        )
        if pool is None:
            # Official dictionary path, resolved during prepare; never derive from labels.
            root = Path(cfg["code_root"]) / "data_to_upload/aishell_vocab"
            filename = (
                "dev_ne.vocab" if cfg["split"].startswith("dev") else "test_ne.vocab"
            )
            pool = json.loads((root / filename).read_text())
        entities = [e for e, i in sorted(pool.items(), key=lambda pair: pair[1])]
        payload = directory / "embedding_payload.json"
        atomic_json(
            payload,
            {
                "embedding": cfg["embedding"],
                "pool": entities,
                "destination": str(cache),
                "device": "cuda:0" if devices[0] is not None else "cpu",
            },
        )
        env = os.environ.copy()
        visible = env.get("CUDA_VISIBLE_DEVICES")
        tokens = [x.strip() for x in visible.split(",")] if visible else None
        device = devices[0]
        env["CUDA_VISIBLE_DEVICES"] = (
            "" if device is None else (tokens[device] if tokens else str(device))
        )
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        print(
            "Preparing shared entity embeddings (once per run manifest)...", flush=True
        )
        subprocess.check_call(
            [sys.executable, "-m", "copyne_runner.semantic", "--payload", str(payload)],
            env=env,
        )
    print("Workers:", device_info, flush=True)
    children = []
    last = 0
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        tokens = [x.strip() for x in visible.split(",")] if visible else None
        for wid, (device, keys) in enumerate(zip(devices, bins)):
            if not keys:
                continue
            wd = directory / "workers" / str(wid)
            wd.mkdir(parents=True, exist_ok=True)
            status = wd / "status.json"
            if status.exists():
                status.unlink()
            payload = {
                "worker": wid,
                "keys": keys,
                "config": cfg,
                "run_dir": str(directory),
                "status": str(status),
                "cuda": device is not None,
            }
            atomic_json(wd / "payload.json", payload)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = (
                "" if device is None else (tokens[device] if tokens else str(device))
            )
            env.update(
                OMP_NUM_THREADS=str(cfg["cpu_threads_per_worker"]),
                MKL_NUM_THREADS=str(cfg["cpu_threads_per_worker"]),
                OPENBLAS_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
            )
            package_root = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = package_root + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
            log = (wd / "worker.log").open("w")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "copyne_runner.worker",
                    str(wd / "payload.json"),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            children.append((proc, log, status, wd))
        while True:
            states = []
            all_done = True
            for proc, log, status, wd in children:
                obj = (
                    json.loads(status.read_text())
                    if status.exists()
                    else {"state": "starting", "done": 0}
                )
                states.append(obj)
                if obj["state"] == "error" or proc.poll() not in (None, 0):
                    raise RuntimeError(
                        obj.get("error", (wd / "worker.log").read_text()[-16000:])
                    )
                if obj["state"] != "complete":
                    all_done = False
                if proc.poll() == 0 and obj["state"] != "complete":
                    raise RuntimeError(
                        "Worker ended without complete status: " + str(wd)
                    )
            if time.monotonic() - last > 20:
                print(
                    "Wall minutes:",
                    round((time.monotonic() - started) / 60, 1),
                    "progress:",
                    [
                        (s.get("worker"), s["state"], s.get("done"), s.get("total"))
                        for s in states
                    ],
                    flush=True,
                )
                last = time.monotonic()
            if all_done:
                break
            time.sleep(1)
    finally:
        for proc, log, status, wd in children:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            log.close()
    return time.monotonic() - started


def run(config):
    cfg = load_config(config)
    cfg, directory, rows = prepare(cfg)
    from .report import export_report

    try:
        wall = launch(cfg, directory, rows)
        atomic_json(
            directory / "execution.json", {"wall_seconds": wall, "complete": True}
        )
    except BaseException:
        atomic_json(
            directory / "execution.json",
            {"complete": False, "error": traceback.format_exc()},
        )
        export_report(cfg, directory, rows)
        raise
    report = export_report(cfg, directory, rows)
    print("RUN_DIR:", directory, "\nREPORT:", report, flush=True)
    return directory
