"""Fail early on Kaggle before long evaluation; no model weights are loaded."""

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copyne_runner.config import load_config
from copyne_runner.semantic import resolve_model_path
from copyne_runner.paths import resolve_path


def check(cfg):
    import torch
    import torchaudio
    from transformers import AutoConfig, AutoTokenizer
    from packaging.version import Version

    if Version(metadata.version("transformers")) < Version("4.51.0"):
        raise RuntimeError("Qwen3 requires transformers>=4.51.0")
    devices = [
        {
            "id": i,
            "name": torch.cuda.get_device_name(i),
            "vram_GiB": round(
                torch.cuda.get_device_properties(i).total_memory / 1024**3, 1
            ),
        }
        for i in range(torch.cuda.device_count())
    ]
    if not devices and not cfg["allow_cpu"]:
        raise RuntimeError("No CUDA GPUs visible")
    from copyne_runner.runner import choose_gpus

    selected = choose_gpus(cfg)
    for key in ["checkpoint", "code_root", "audio_root"]:
        cfg[key] = str(resolve_path(cfg[key], must_be_dir=key != "checkpoint"))
    if any(e["semantic"]["enabled"] for e in cfg["experiments"]):
        root = resolve_model_path(cfg["embedding"]["model_path"])
        model_cfg = AutoConfig.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        if model_cfg.model_type != "qwen3":
            raise ValueError(
                f"Expected qwen3 embedding backbone, got {model_cfg.model_type}"
            )
        AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        if (
            not any(root.glob("*.safetensors"))
            and not (root / "pytorch_model.bin").exists()
        ):
            raise FileNotFoundError("No model weights in " + str(root))
        if cfg["embedding"]["dtype"] == "bfloat16":
            for device in selected:
                if device is not None:
                    with torch.cuda.device(device):
                        if not torch.cuda.is_bf16_supported():
                            raise RuntimeError("BF16 unsupported; choose float16")
    report = {
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "transformers": metadata.version("transformers"),
        "devices": devices,
        "selected": selected,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    check(load_config(p.parse_args().config))
