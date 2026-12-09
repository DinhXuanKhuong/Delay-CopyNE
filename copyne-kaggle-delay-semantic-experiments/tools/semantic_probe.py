"""Inspect Qwen semantic candidates for manually supplied committed prefixes."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copyne_runner.config import load_config
from copyne_runner.semantic import QwenEmbedder, ShortlistState, SemanticRetriever


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dictionary",
        help="JSON entity->ID, defaults to official CopyNE split dictionary",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        required=True,
        help="Committed text; repeat in chronological order",
    )
    parser.add_argument(
        "--condition", help="Experiment name; defaults to first semantic condition"
    )
    parser.add_argument(
        "--tentative", action="append", help="Tentative text paired with each --prefix"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--show", type=int, default=15)
    parser.add_argument("--output", default="/kaggle/working/semantic_probe.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    dictionary = (
        Path(args.dictionary)
        if args.dictionary
        else Path(cfg["code_root"])
        / "data_to_upload/aishell_vocab"
        / ("dev_ne.vocab" if cfg["split"].startswith("dev") else "test_ne.vocab")
    )
    mapping = json.loads(dictionary.read_text())
    pool = [e for e, i in sorted(mapping.items(), key=lambda x: x[1])]
    if set(mapping.values()) != set(range(len(pool))):
        raise ValueError("Dictionary IDs must be contiguous from zero")
    embedder = QwenEmbedder(cfg["embedding"], args.device)
    descriptions = {}
    if cfg["embedding"]["descriptions_path"]:
        descriptions = json.loads(
            Path(cfg["embedding"]["descriptions_path"]).read_text()
        )
    docs = [f"{e}: {descriptions[e]}" if descriptions.get(e) else e for e in pool]
    vectors = embedder.encode(docs)

    class Retriever(SemanticRetriever):
        scores = None

        def __init__(self):
            self.encoder, self.vectors, self.pool, self.torch = (
                embedder,
                vectors,
                pool,
                torch,
            )

        def score(self, query, cfg=None):
            self.scores = super().score(query, cfg)
            return self.scores

    retriever = Retriever()
    semantic = next(
        e["semantic"]
        for e in cfg["experiments"]
        if e["semantic"]["enabled"]
        and (args.condition is None or e["name"] == args.condition)
    )
    if args.tentative is not None and len(args.tentative) != len(args.prefix):
        parser.error("Pass exactly one --tentative per --prefix")
    if semantic["query_source"] == "tentative" and args.tentative is None:
        parser.error("Tentative mode needs --tentative text for each --prefix")
    state = ShortlistState(len(pool), semantic, retriever)
    events = []
    previous = ""
    for prefix, tentative in zip(
        [""] + args.prefix, [""] + (args.tentative or [""] * len(args.prefix))
    ):
        if not prefix.startswith(previous):
            raise ValueError("Each prefix must extend the previous committed prefix")
        previous = prefix
        ids, event = state.update(prefix, tentative)
        top = []
        if retriever.scores is not None:
            top = sorted(ids, key=lambda i: (-float(retriever.scores[i]), i))[
                : args.show
            ]
        obj = {
            "committed": prefix,
            "tentative": tentative,
            "active_count": len(ids),
            "top_entities": [
                {"id": i, "entity": pool[i], "cosine": float(retriever.scores[i])}
                for i in top
            ],
            **event,
        }
        events.append(obj)
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(events, ensure_ascii=False, indent=2))
    print("Saved:", destination)


if __name__ == "__main__":
    main()
