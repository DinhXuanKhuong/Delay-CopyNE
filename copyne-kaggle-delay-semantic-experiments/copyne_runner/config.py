"""User-facing settings. Unknown keys fail to prevent silent ablation mistakes."""

import copy
import json
from pathlib import Path

DEFAULT_EXPERIMENT = {
    "name": "DELAY_SEMANTIC",
    "mode": "stream",
    "copy_threshold": 0.9,
    "delay": {
        "enabled": True,
        "hold_tokens": 3,
        "stable_updates": 2,
        "copy_boundary_protection": False,
    },
    "semantic": {
        "enabled": True,
        "query_source": "committed",
        "tentative_source": "previous",
        "concat_separator": " ",
        "refresh_every_chunks": 1,
        "selection_mode": "top_k",
        "score_threshold": 0.6,
        "min_keep": 0,
        "min_committed_words": 4,
        "decay_every_words": 4,
        "keep_ratio": 0.5,
        "min_k": 100,
        "max_k": None,
        "refresh_every_words": 2,
        "query_window_words": 64,
    },
}
EMBEDDING_CONFIG = {
    "model_path": "/kaggle/input/models/khngxuninh/qwen3-embedding-0-6/transformers/default/1",
    "dtype": "bfloat16",
    "batch_size": 64,
    "max_length": 256,
    "attention": "sdpa",
    "instruction": "Given a partially transcribed utterance, retrieve named entities relevant to its topic and likely continuation.",
    "descriptions_path": None,
}
DEFAULT_CONFIG = {
    "checkpoint": "/kaggle/input/datasets/tranphungdinh/pretrain-conformer/copyne_multi_beta1/avg.model",
    "code_root": "/kaggle/input/datasets/tranphungdinh/copyne-main-code/copyne_code",
    "audio_root": "/kaggle/input/datasets/hanlieli/dataaishell/data_aishell",
    "split": "test_addne",
    "max_samples": None,
    "output_root": "/kaggle/working/copyne_delay_semantic_experiments",
    "resume_from": None,
    "gpu_ids": "auto",
    "max_workers": 4,
    "allow_cpu": False,
    "cpu_threads_per_worker": 1,
    "beam_size": 10,
    "chunk_seconds": 2.0,
    "seed": 777,
    "fbank_dither": 0.1,
    "min_ne_length": 2,
    "compute_commit_lag": True,
    "save_decision_trace": False,
    "bootstrap_repeats": 2000,
    "tf32": False,
    "embedding": EMBEDDING_CONFIG,
    "experiments": [DEFAULT_EXPERIMENT],
}


def merge(base, update, where="config"):
    out = copy.deepcopy(base)
    for k, v in update.items():
        if k not in out:
            raise ValueError(f"Unknown key: {where}.{k}")
        out[k] = (
            merge(out[k], v, where + "." + k)
            if isinstance(out[k], dict) and isinstance(v, dict)
            else copy.deepcopy(v)
        )
    return out


def load_config(value):
    raw = (
        json.loads(Path(value).read_text())
        if isinstance(value, (str, Path))
        else copy.deepcopy(value)
    )
    cfg = merge(DEFAULT_CONFIG, {k: v for k, v in raw.items() if k != "experiments"})
    cfg["experiments"] = [
        merge(DEFAULT_EXPERIMENT, e, "experiment")
        for e in raw.get("experiments", [DEFAULT_EXPERIMENT])
    ]

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    for k in ["allow_cpu", "compute_commit_lag", "save_decision_trace", "tf32"]:
        require(type(cfg[k]) is bool, k + " must be bool")
    for k in [
        "max_workers",
        "cpu_threads_per_worker",
        "beam_size",
        "bootstrap_repeats",
        "min_ne_length",
    ]:
        require(type(cfg[k]) is int and cfg[k] >= 1, k + " must be a positive integer")
    require(
        cfg["gpu_ids"] == "auto" or isinstance(cfg["gpu_ids"], list),
        "gpu_ids must be auto or list",
    )
    require(
        cfg["split"] in ("dev_addne", "dev-ne", "test_addne", "test-ne"),
        "Invalid split",
    )
    require(
        cfg["max_samples"] is None
        or type(cfg["max_samples"]) is int
        and cfg["max_samples"] >= 1,
        "Invalid max_samples",
    )
    require(
        cfg["chunk_seconds"] > 0 and cfg["fbank_dither"] >= 0,
        "Invalid acoustic parameters",
    )
    emb = cfg["embedding"]
    require(
        emb["dtype"] in ("float32", "float16", "bfloat16"), "Invalid embedding dtype"
    )
    require(
        emb["attention"] in ("sdpa", "eager", "flash_attention_2"),
        "Invalid embedding attention",
    )
    for k in ["batch_size", "max_length"]:
        require(type(emb[k]) is int and emb[k] >= 1, "Invalid embedding " + k)
    names = []
    for e in cfg["experiments"]:
        require(
            bool(e["name"]) and all(ch.isalnum() or ch in "_-" for ch in e["name"]),
            "Invalid experiment name",
        )
        require(
            e["mode"] in ("stream", "offline") and 0 <= e["copy_threshold"] < 1,
            "Invalid decoding settings",
        )
        d, m = e["delay"], e["semantic"]
        for x in [d, m]:
            require(type(x["enabled"]) is bool, "enabled must be bool")
        for k in ["copy_boundary_protection"]:
            require(type(d[k]) is bool, k + " must be bool")
        for k in ["hold_tokens", "stable_updates"]:
            require(
                type(d[k]) is int and d[k] >= (1 if k == "stable_updates" else 0),
                "Invalid delay " + k,
            )
        for k in [
            "min_committed_words",
            "refresh_every_chunks",
            "decay_every_words",
            "min_k",
            "refresh_every_words",
            "query_window_words",
        ]:
            require(type(m[k]) is int and m[k] >= 1, "Invalid semantic " + k)
        require(
            m["max_k"] is None or type(m["max_k"]) is int and m["max_k"] >= m["min_k"],
            "max_k must be None or an integer >= min_k",
        )
        require(
            m["query_source"] in ("committed", "committed_concat_ne", "tentative"),
            "Invalid semantic query_source",
        )
        require(
            m["tentative_source"] in ("previous", "current_probe"),
            "Invalid tentative_source",
        )
        require(
            isinstance(m["concat_separator"], str), "concat_separator must be string"
        )
        require(
            m["selection_mode"] in ("top_k", "threshold", "hybrid"),
            "Invalid semantic selection_mode",
        )
        require(
            type(m["score_threshold"]) in (int, float)
            and -1 <= m["score_threshold"] <= 1,
            "score_threshold must be a finite cosine value in [-1,1]",
        )
        require(
            type(m["min_keep"]) is int and m["min_keep"] >= 0,
            "min_keep must be a nonnegative integer",
        )
        require(0 < m["keep_ratio"] <= 1, "keep_ratio must be in (0,1]")
        require(
            e["mode"] != "offline" or not (d["enabled"] or m["enabled"]),
            "Offline requires delay and semantic disabled",
        )
        names.append(e["name"])
    require(
        bool(names) and len(names) == len(set(names)),
        "Experiment names must be nonempty and unique",
    )
    return cfg


def effective_experiment(e):
    """Normalize inactive knobs so equivalent experiments share predictions on resume."""
    e = copy.deepcopy(e)
    if not e["semantic"]["enabled"]:
        e["semantic"] = {"enabled": False}
    if not e["delay"]["enabled"]:
        e["delay"] = {"enabled": False}
    e.pop("name", None)
    return e
