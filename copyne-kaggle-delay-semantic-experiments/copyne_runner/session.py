"""One model/context per isolated GPU process, shared across clips and experiments."""

import collections
import gc
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import unicodedata

from .semantic import SemanticRetriever
from .audit import score_shortlists
from .config import effective_experiment


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class Session:
    def __init__(self, cfg, run_dir, keys):
        import numpy as np
        import pandas as pd
        import torch

        self.cfg = cfg
        self.run_dir = Path(run_dir)
        ns = {
            "__name__": "copyne_worker_runtime",
            "Path": Path,
            "sys": sys,
            "os": os,
            "json": json,
            "random": random,
            "re": __import__("re"),
            "math": math,
            "hashlib": hashlib,
            "time": time,
            "gc": gc,
            "unicodedata": unicodedata,
            "np": np,
            "pd": pd,
            "Counter": collections.Counter,
            "defaultdict": collections.defaultdict,
            "CHECKPOINT": cfg["checkpoint"],
            "CODE_ROOT": cfg["code_root"],
            "AISHELL_ROOT": cfg["audio_root"],
            "TEST_SPLIT": cfg["split"],
            "MAX_SAMPLES": cfg["max_samples"],
            "MIN_NE_LENGTH": cfg["min_ne_length"],
            "CPU_THREADS_PER_WORKER": cfg["cpu_threads_per_worker"],
            "RANDOM_SEED": cfg["seed"],
            "FBANK_DITHER": cfg["fbank_dither"],
            "BEAM_SIZE": cfg["beam_size"],
            "CHUNK_SECONDS": cfg["chunk_seconds"],
            "SAVE_DECISION_TRACE": cfg["save_decision_trace"],
            "TF32": cfg["tf32"],
        }
        torch.set_num_interop_threads(1)
        rt = Path(__file__).parent / "runtime"
        # The author's model APIs use globals; every process gets its own namespace.
        for name in [
            "metadata",
            "pool",
            "load",
            "features",
            "engine",
            "driver",
            "metrics",
            "align",
            "lag",
        ]:
            path = rt / (name + ".py")
            exec(compile(path.read_text(), str(path), "exec"), ns)
            if name == "metadata":
                assigned = set(keys)
                ns["rows"] = [r for r in ns["rows"] if r["key"] in assigned]
        ns["SEMANTIC_RETRIEVER"] = (
            SemanticRetriever(
                cfg["embedding"],
                self.run_dir / "entity_embeddings.npy",
                ns["DEVICE"],
                ns["full_pool"],
            )
            if any(e["semantic"]["enabled"] for e in cfg["experiments"])
            else None
        )
        self.ns = ns
        self.rows = {r["key"]: r for r in ns["rows"]}
        assert set(self.rows) == set(keys)
        atomic_json(
            self.run_dir / "dictionary.json",
            {e: i for i, e in enumerate(ns["full_pool"])},
        )

    def run_audio(self, key, experiments):
        ns = self.ns
        row = self.rows[key]
        features = None
        pending = []
        records = {}
        for e in experiments:
            signature = hashlib.sha256(
                json.dumps(effective_experiment(e), sort_keys=True).encode()
            ).hexdigest()[:20]
            stem = hashlib.sha256(key.encode()).hexdigest()[:24]
            dest = self.run_dir / "records" / signature / (stem + ".json")
            if dest.exists():
                saved = json.loads(dest.read_text())
                records[e["name"]] = {**saved, "condition": e["name"], "experiment": e}
                continue
            if features is None:
                features = ns["get_audio_features"](row["_wav"])
                if ns["DEVICE"].type == "cuda":
                    features = features.pin_memory()
            obj, trace, events = ns["evaluate_audio"](features, e)
            # Persist predictions BEFORE any oracle reference alignment or shortlist audit.
            raw_path = self.run_dir / "raw_predictions" / signature / (stem + ".json")
            atomic_json(raw_path, {"key": key, **obj})
            pending.append((e, obj, trace, events, dest, signature, stem))
        scored_pending = []
        # All requested predictions exist before labels are read by scoring.
        for e, obj, trace, events, dest, signature, stem in pending:
            counts, details = ns["score_utterance"](
                row, obj["prediction"], ns["full_pool"]
            )
            used = (
                set(range(len(ns["full_pool"])))
                if obj["used_ne_ids"] is None
                else set(obj["used_ne_ids"])
            )
            eligible = [a for a in row["_ne"] if a["text"] in ns["pool_index"]]
            record = {
                "key": key,
                "reference": row["txt"],
                "experiment": e,
                **obj,
                **counts,
                "entity_details": details,
                "dictionary_gt_mentions": len(eligible),
                "all_gt_mentions": len(row["_ne"]),
                "union_candidate_hits": sum(
                    ns["pool_index"][a["text"]] in used for a in eligible
                ),
                "copy_event_count": len(obj["copy_events"]),
                "copied_NE_absent_ref": sum(
                    ns["norm_text"](ns["full_pool"][x["copy_id"]])
                    not in ns["norm_text"](row["txt"])
                    for x in obj["copy_events"]
                ),
                "dictionary_size": len(ns["full_pool"]),
                "semantic_enabled": e["semantic"]["enabled"],
                "oracle_alignment_available": False,
                "device_name": ns["torch"].cuda.get_device_name(ns["DEVICE"])
                if ns["DEVICE"].type == "cuda"
                else "cpu",
                "worker_pid": os.getpid(),
            }
            if self.cfg["save_decision_trace"]:
                tp = self.run_dir / "traces" / signature / (stem + ".json.gz")
                tp.parent.mkdir(parents=True, exist_ok=True)
                with gzip.open(tp, "wt", encoding="utf-8") as f:
                    json.dump(trace, f, ensure_ascii=False)
                record["trace_file"] = str(tp.relative_to(self.run_dir))
            scored_pending.append((e, record, events, dest, signature, stem))
        pending = scored_pending
        # Reference data is used only after every newly requested prediction has been emitted.
        times = None
        needs_oracle = self.cfg["compute_commit_lag"]
        if pending and needs_oracle:
            if features is None:
                features = ns["get_audio_features"](row["_wav"])
                if ns["DEVICE"].type == "cuda":
                    features = features.pin_memory()
            scored = [x[1] for x in pending]
            times = ns["score_commit_lag"](row, features, scored)
        for e, record, events, dest, signature, stem in pending:
            record["oracle_alignment_available"] = times is not None
            # Labels enter membership scoring only after all predictions exist.
            record.update(score_shortlists(events, row["_ne"], ns["pool_index"]))
            ep = self.run_dir / "shortlist_events" / signature / (stem + ".jsonl.gz")
            ep.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(ep, "wt", encoding="utf-8") as f:
                for event in events:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
            record["shortlist_events_file"] = str(ep.relative_to(self.run_dir))
            atomic_json(dest, record)
            records[e["name"]] = {**record, "condition": e["name"], "experiment": e}
        return records
