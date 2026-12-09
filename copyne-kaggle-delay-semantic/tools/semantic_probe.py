"""Inspect Qwen semantic candidates for manually supplied committed prefixes."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copyne_runner.config import load_config
from copyne_runner.semantic import QwenEmbedder, ShortlistState, select_by_score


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

    class Retriever:
        scores = None

        def rank(self, query, k):
            self.scores = vectors @ embedder.query(query)
            return sorted(
                torch.argsort(self.scores, descending=True, stable=True)[:k]
                .cpu()
                .tolist()
            )

        def select(self, query, budget, cfg):
            self.scores = vectors @ embedder.query(query)
            return select_by_score(self.scores, budget, cfg)

    retriever = Retriever()
    semantic = next(
        e["semantic"] for e in cfg["experiments"] if e["semantic"]["enabled"]
    )
    state = ShortlistState(len(pool), semantic, retriever)
    events = []
    previous = ""
    for prefix in [""] + args.prefix:
        if not prefix.startswith(previous):
            raise ValueError("Each prefix must extend the previous committed prefix")
        previous = prefix
        ids, event = state.update(prefix)
        top = []
        if retriever.scores is not None:
            top = sorted(ids, key=lambda i: (-float(retriever.scores[i]), i))[
                : args.show
            ]
        obj = {
            "committed": prefix,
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
