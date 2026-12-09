"""Hypothesis-based retrieval. No ground truth enters the prediction API."""

import hashlib
import json
import math
import os
from pathlib import Path
import unicodedata


def committed_words(text):
    # Same deterministic Chinese segmenter as evaluation, including Latin words.
    import jieba

    return [
        w
        for w in jieba.cut(text, HMM=False)
        if any(
            not c.isspace() and not unicodedata.category(c).startswith(("P", "S"))
            for c in w
        )
    ]


def shortlist_budget(n, word_count, cfg):
    if word_count < cfg["min_committed_words"]:
        return n
    stage = 1 + (word_count - cfg["min_committed_words"]) // cfg["decay_every_words"]
    budget = max(cfg["min_k"], math.ceil(n * cfg["keep_ratio"] ** stage))
    cap = n if cfg["max_k"] is None else min(n, cfg["max_k"])
    return min(cap, budget)


def resolve_model_path(value):
    path = Path(value)
    if (path / "config.json").is_file():
        return path.resolve()
    # Kaggle mounts models with or without the /models/ owner prefix.
    root = Path("/kaggle/input")
    candidates = list(path.rglob("config.json")) if path.is_dir() else []
    if not candidates and root.exists():
        candidates = [
            p
            for p in root.rglob("config.json")
            if "qwen3" in str(p).lower() and "embedding" in str(p).lower()
        ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Set embedding.model_path to the model folder containing config.json: {value}; candidates={candidates}"
        )
    return candidates[0].parent.resolve()


def embedding_identity(cfg, pool):
    """Hash local model artifacts so replacing weights invalidates resume and cache."""
    root = resolve_model_path(cfg["model_path"])
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        h.update(str(path.relative_to(root)).encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(8 * 1024**2), b""):
                h.update(block)
    descriptions = None
    if cfg["descriptions_path"]:
        descriptions = Path(cfg["descriptions_path"]).read_text(encoding="utf-8")
    h.update(
        json.dumps(
            {"config": cfg, "pool": pool, "descriptions": descriptions},
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    )
    return h.hexdigest()


class QwenEmbedder:
    def __init__(self, cfg, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.cfg = cfg
        self.device = torch.device(device)
        dtype = (
            getattr(torch, cfg["dtype"])
            if self.device.type == "cuda"
            else torch.float32
        )
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "Embedding BF16 is unsupported on this GPU; set embedding.dtype=float16 or float32"
            )
        path = resolve_model_path(cfg["model_path"])
        self.tokenizer = AutoTokenizer.from_pretrained(
            path,
            padding_side="left",
            truncation_side="left",
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model = (
            AutoModel.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                torch_dtype=dtype,
                attn_implementation=cfg["attention"],
            )
            .to(self.device)
            .eval()
        )

    def encode(self, texts):
        torch = self.torch
        parts = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.cfg["batch_size"]):
                batch = self.tokenizer(
                    texts[start : start + self.cfg["batch_size"]],
                    padding=True,
                    truncation=True,
                    max_length=self.cfg["max_length"],
                    return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**batch, use_cache=False).last_hidden_state
                # Left padding means the last position is the last non-padding token.
                pooled = torch.nn.functional.normalize(
                    hidden[:, -1].float(), p=2, dim=1
                )
                if not torch.isfinite(pooled).all():
                    raise RuntimeError("Non-finite Qwen embeddings")
                parts.append(pooled)
        return torch.cat(parts)

    def query(self, text):
        return self.encode([f"Instruct: {self.cfg['instruction']}\nQuery:{text}"])[0]


def build_entity_cache(cfg, pool, destination, device):
    import numpy as np

    destination = Path(destination)
    if destination.exists():
        vectors = np.load(destination, mmap_mode="r", allow_pickle=False)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(pool)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid entity embedding cache: " + str(destination))
        return
    descriptions = {}
    if cfg["descriptions_path"]:
        descriptions = json.loads(
            Path(cfg["descriptions_path"]).read_text(encoding="utf-8")
        )
        if not isinstance(descriptions, dict) or not all(
            isinstance(v, str) for v in descriptions.values()
        ):
            raise ValueError("Descriptions must be JSON {entity: description}")
        unknown = descriptions.keys() - set(pool)
        if unknown:
            raise ValueError("Descriptions contain entities outside the dictionary")
    texts = [
        f"{entity}: {descriptions[entity]}" if descriptions.get(entity) else entity
        for entity in pool
    ]
    encoder = QwenEmbedder(cfg, device)
    vectors = encoder.encode(texts).cpu().numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("wb") as f:
        np.save(f, vectors, allow_pickle=False)
    temporary.replace(destination)


def select_by_score(scores, budget, cfg):
    """Threshold is absolute cosine, inclusive at T; min_keep is an explicit backfill.

    top_k: budget only. threshold: no scheduled cap. hybrid: threshold then cap.
    The returned IDs are global and sorted for stable context row ordering.
    """
    import torch

    if scores.ndim != 1 or scores.numel() == 0 or not torch.isfinite(scores).all():
        raise ValueError("Expected a nonempty finite cosine score vector")
    n = scores.numel()
    if not 1 <= budget <= n:
        raise ValueError("Invalid semantic budget")
    order = torch.argsort(scores, descending=True, stable=True)
    mode = cfg["selection_mode"]
    cap = n if mode == "threshold" else budget
    passed = None
    floor_added = 0
    if mode == "top_k":
        selected = order[:cap]
    else:
        eligible = order[scores[order] >= cfg["score_threshold"]]
        passed = eligible.numel()
        floor = min(cfg["min_keep"], cap)
        count = min(cap, max(passed, floor))
        # Because eligible is a prefix of descending order, this retains every
        # passing item up to cap, then backfills only if fewer than floor pass.
        selected = order[:count]
        floor_added = max(0, count - passed)
    return sorted(selected.cpu().tolist()), {
        "threshold_pass_count": passed,
        "minimum_backfill_count": floor_added,
        "max_cosine": float(scores[order[0]]),
        "min_selected_cosine": float(scores[selected[-1]])
        if selected.numel()
        else None,
    }


class SemanticRetriever:
    """One Qwen instance per GPU worker; immutable entity embeddings shared by clips."""

    def __init__(self, cfg, cache_path, device, pool=None):
        import numpy as np
        import torch

        self.encoder = QwenEmbedder(cfg, device)
        self.vectors = torch.as_tensor(
            np.load(cache_path, allow_pickle=False), device=device
        )
        self.torch = torch
        self.pool = pool
        if pool is not None and len(pool) != len(self.vectors):
            raise ValueError("Entity pool/cache size mismatch")

    def score(self, query, cfg=None):
        with self.torch.inference_mode():
            if cfg is not None and cfg["query_source"] == "committed_concat_ne":
                if self.pool is None:
                    raise ValueError("Concat retrieval requires the full entity pool")
                # One contextual query per NE, paired ONLY with that NE vector.
                # Bound GPU temporary memory by embedding.batch_size, not N x N.
                pieces = []
                batch_size = self.encoder.cfg["batch_size"]
                for start in range(0, len(self.pool), batch_size):
                    entities = self.pool[start : start + batch_size]
                    texts = [
                        f"Instruct: {self.encoder.cfg['instruction']}\nQuery:"
                        + query
                        + cfg["concat_separator"]
                        + entity
                        for entity in entities
                    ]
                    queries = self.encoder.encode(texts)
                    pieces.append(
                        (self.vectors[start : start + len(entities)] * queries).sum(-1)
                    )
                scores = self.torch.cat(pieces)
            else:
                scores = self.vectors @ self.encoder.query(query)
            if not self.torch.isfinite(scores).all():
                raise RuntimeError("Non-finite semantic scores")
        return scores

    def rank(self, query, k):
        scores = self.score(query)
        return sorted(
            self.torch.argsort(scores, descending=True, stable=True)[:k].cpu().tolist()
        )

    def select(self, query, budget, cfg):
        return select_by_score(self.score(query, cfg), budget, cfg)


class ShortlistState:
    """Per utterance/condition. Rank ALL entities on refresh, allowing re-entry."""

    def __init__(self, n, cfg, retriever):
        self.n, self.cfg, self.retriever = n, cfg, retriever
        self.ids = list(range(n))
        self.last_word_count = 0
        self.last_query = None
        self.budget = n
        self.count_high_water = 0
        self.selection_info = {}
        self.chunk_index = -1
        self.last_refresh_chunk = -1

    def update(self, committed_text, tentative_text=""):
        self.chunk_index += 1
        words = committed_words(committed_text)
        # Segmentation at a newly extended boundary can merge words. A high-water
        # count keeps the budget non-increasing even in that case.
        self.count_high_water = max(self.count_high_water, len(words))
        count = self.count_high_water
        mode = self.cfg["selection_mode"]
        budget = (
            self.n if mode == "threshold" else shortlist_budget(self.n, count, self.cfg)
        )
        import jieba

        source = self.cfg["query_source"]
        query_text = tentative_text if source == "tentative" else committed_text
        spans = [
            (word, start, end)
            for word, start, end in jieba.tokenize(query_text, HMM=False)
            if any(
                not c.isspace() and not unicodedata.category(c).startswith(("P", "S"))
                for c in word
            )
        ]
        query = (
            query_text[spans[-self.cfg["query_window_words"]][1] :]
            if len(spans) >= self.cfg["query_window_words"]
            else query_text
        )
        ready = count >= self.cfg["min_committed_words"]
        retrieval_enabled = (
            ready and bool(spans) and (mode != "top_k" or budget < self.n)
        )
        # An empty tentative query has no semantic evidence. Restore full pool,
        # rather than freezing a stale shortlist or embedding an empty string.
        before_ids = set(self.ids)
        empty_reset = source == "tentative" and not spans
        if empty_reset:
            self.ids = list(range(self.n))
            self.last_query = None
            self.selection_info = {}
        refresh = retrieval_enabled and (
            self.last_query is None
            or budget != self.budget
            or (
                query != self.last_query
                and (
                    self.chunk_index - self.last_refresh_chunk
                    >= self.cfg["refresh_every_chunks"]
                    if source == "tentative"
                    else count - self.last_word_count >= self.cfg["refresh_every_words"]
                )
            )
        )
        reentered = sorted(set(self.ids) - before_ids) if empty_reset else []
        if refresh:
            if mode == "top_k" and source != "committed_concat_ne":
                selected = self.retriever.rank(query, budget)
                self.selection_info = {}
            else:
                selected, self.selection_info = self.retriever.select(
                    query, budget, self.cfg
                )
            cap = self.n if mode == "threshold" else budget
            minimum = cap if mode == "top_k" else min(self.cfg["min_keep"], cap)
            if (
                not minimum <= len(selected) <= cap
                or len(set(selected)) != len(selected)
                or any(i < 0 or i >= self.n for i in selected)
            ):
                raise ValueError("Retriever returned invalid global IDs")
            reentered = sorted(set(selected) - set(self.ids))
            self.ids = selected
            self.last_word_count, self.last_query = count, query
            self.last_refresh_chunk = self.chunk_index
        self.budget = budget
        return self.ids, {
            "query_source": source,
            "tentative_source": self.cfg["tentative_source"]
            if source == "tentative"
            else None,
            "empty_query_full_dictionary": empty_reset,
            "selection_mode": mode,
            "score_threshold": self.cfg["score_threshold"] if mode != "top_k" else None,
            **self.selection_info,
            "committed_words": len(words),
            "budget_words": count,
            "requested_k": None if mode == "threshold" and ready else budget,
            "refreshed": refresh,
            "reentered_ids": reentered,
            "query": query if refresh else None,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", required=True)
    args = parser.parse_args()
    payload = json.loads(Path(args.payload).read_text())
    build_entity_cache(
        payload["embedding"], payload["pool"], payload["destination"], payload["device"]
    )
