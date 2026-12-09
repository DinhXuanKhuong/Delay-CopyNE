"""Regression tests for query sources, causal probes and simplified delay."""

import json
from pathlib import Path

import pytest
import torch

from copyne_runner.config import load_config
from copyne_runner.semantic import SemanticRetriever, ShortlistState, select_by_score
from test_pipeline import driver_fixture


def settings(**update):
    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(
        min_committed_words=1,
        min_k=1,
        max_k=1,
        refresh_every_words=1,
        selection_mode="hybrid",
        **update,
    )
    return cfg


class Scorer:
    def __init__(self):
        self.queries = []

    def select(self, query, budget, cfg):
        self.queries.append(query)
        values = [0.9, 0.1] if len(self.queries) % 2 else [0.1, 0.9]
        return select_by_score(torch.tensor(values), budget, cfg)


def test_tentative_refresh_without_new_commits_reentry_and_empty_reset():
    cfg = settings(query_source="tentative")
    r = Scorer()
    s = ShortlistState(2, cfg, r)
    assert s.update("", "Đinh Xuân")[0] == [0, 1]  # committed warmup
    assert not r.queries
    assert s.update("Tôi tên là", "Đinh Xuân")[0] == [0]
    ids, event = s.update("Tôi tên là", "Xuân Khương")
    assert ids == [1] and event["reentered_ids"] == [1]
    assert r.queries == ["Đinh Xuân", "Xuân Khương"]
    ids, event = s.update("Tôi tên là", "")
    assert ids == [0, 1] and event["empty_query_full_dictionary"]
    assert not event["refreshed"]
    assert s.update("Tôi tên là", "Xuân Khương")[1]["refreshed"]


def test_tentative_refresh_interval_is_in_chunks():
    cfg = settings(query_source="tentative", refresh_every_chunks=2)
    r = Scorer()
    s = ShortlistState(2, cfg, r)
    assert s.update("hello", "first")[1]["refreshed"]
    assert not s.update("hello", "second")[1]["refreshed"]
    assert s.update("hello", "third")[1]["refreshed"]
    assert r.queries == ["first", "third"]


def test_concat_uses_diagonal_cosines_batches_and_all_entities():
    class Encoder:
        cfg = {"batch_size": 2, "instruction": "retrieve"}
        calls = []

        def encode(self, texts):
            self.calls.append(texts)
            # Each query differs; cross products would give a different ranking.
            table = {"a": [0.6, 0.8], "b": [1.0, 0.0], "c": [0.0, 1.0]}
            return torch.tensor([table[t[-1]] for t in texts])

        def query(self, text):
            return torch.tensor([1.0, 0.0])

    r = SemanticRetriever.__new__(SemanticRetriever)
    r.encoder, r.torch, r.pool = Encoder(), torch, ["a", "b", "c"]
    r.vectors = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    cfg = settings(query_source="committed_concat_ne", score_threshold=0.5)
    assert torch.allclose(r.score("Tôi tên là", cfg), torch.tensor([0.6, 0.0, 0.8]))
    assert [len(batch) for batch in r.encoder.calls] == [2, 1]
    assert [t for batch in r.encoder.calls for t in batch] == [
        "Instruct: retrieve\nQuery:Tôi tên là " + e for e in r.pool
    ]
    ids, event = r.select("Tôi tên là", 1, cfg)
    assert ids == [2] and event["threshold_pass_count"] == 2
    cfg["query_source"] = "committed"
    assert torch.allclose(r.score("Tôi tên là", cfg), torch.tensor([1.0, 0.0, 0.6]))


def test_concat_topk_uses_paired_selection_api():
    cfg = settings(query_source="committed_concat_ne")
    cfg["selection_mode"] = "top_k"
    r = Scorer()  # deliberately no rank method
    state = ShortlistState(2, cfg, r)
    assert state.update("hello")[0] == [0]
    ids, event = state.update("hello world")
    assert ids == [1] and event["reentered_ids"] == [1]


@pytest.mark.parametrize(
    "source,delay,counts",
    [
        ("previous", True, [1, 1, 1]),
        ("previous", False, [1, 1, 1]),
        ("current_probe", True, [2, 2, 2]),
        ("current_probe", False, [2, 2, 2]),
    ],
)
def test_driver_tentative_source_causality_and_optional_probe(source, delay, counts):
    ns, e, r, calls = driver_fixture()
    e["delay"].update(enabled=delay, hold_tokens=1, stable_updates=1)
    e["semantic"].update(
        query_source="tentative",
        tentative_source=source,
        selection_mode="hybrid",
        min_k=1,
        max_k=1,
    )
    scorer = Scorer()

    # Fixture has ten entities; match its size while retaining query inspection.
    def select(query, budget, cfg):
        scorer.queries.append(query)
        return [0], {}

    scorer.select = select
    ns["SEMANTIC_RETRIEVER"] = scorer
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert len(calls) == sum(counts)
    assert result["tentative_probe_decodes"] == (3 if source == "current_probe" else 0)
    assert events[0]["active_count"] == 10
    if source == "current_probe":
        assert all(ev["tentative_before"] == "hello world " for ev in events)
        assert [ev["active_count"] for ev in events] == [10, 1, 1]
        assert all(calls[2 * i][-1] == calls[2 * i + 1][-1] for i in range(3))
    elif delay:
        assert [ev["tentative_before"] for ev in events] == ["", "world ", "world "]
        assert scorer.queries == ["world "]
    else:
        assert not scorer.queries and all(ev["active_count"] == 10 for ev in events)
    assert all(c["probe_s"] <= c["compute_s"] for c in trace["chunks"])


@pytest.mark.parametrize("revise", [False, True])
def test_partial_copy_provenance_survives_only_unchanged_suffix(revise):
    ns, e, r, calls = driver_fixture(False)
    e["delay"].update(hold_tokens=1, stable_updates=1, copy_boundary_protection=False)

    def decode(
        model, enc, mask, ctx_ids, ctx_emb, pool, symbols, beam, threshold, committed
    ):
        if not committed:
            return [1, 2], [{"start": 0, "end": 2, "copy_id": 0, "token_id": None}]
        return [1, 1 if revise else 2, 1], [
            {"start": len(committed), "end": 3, "copy_id": None, "token_id": 1}
        ]

    ns["decode_cached"] = decode
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert result["commits"][0]["end"] == 1  # actual split across copy boundary
    assert result["copy_events"] == ([] if revise else [{"start": 0, "end": 2, "copy_id": 0}])
    e["delay"]["copy_boundary_protection"] = True
    protected, _, _ = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert len(protected["commits"]) == 1  # blocked until final flush


@pytest.mark.parametrize(
    "bad",
    [
        {"query_source": "reference"},
        {"tentative_source": "future"},
        {"refresh_every_chunks": 0},
        {"concat_separator": None},
    ],
)
def test_invalid_query_config(bad):
    with pytest.raises(ValueError):
        load_config({"experiments": [{"semantic": bad}]})


@pytest.mark.parametrize(
    "key", ["acoustic_guard", "acoustic_guard_tokens", "protect_open_prefix"]
)
def test_removed_guards_are_rejected(key):
    with pytest.raises(ValueError, match="Unknown key"):
        load_config({"experiments": [{"delay": {key: False}}]})


def test_notebook_and_all_presets_are_valid():
    root = Path(__file__).resolve().parents[1]
    for p in (root / "configs").glob("*.json"):
        cfg = load_config(p)
        assert all(
            set(e["delay"])
            == {"enabled", "hold_tokens", "stable_updates", "copy_boundary_protection"}
            for e in cfg["experiments"]
        )
    notebook = json.loads((root / "copyne-kaggle.ipynb").read_text())
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{i}", "exec")


def test_notebook_config_cell_executes_and_exposes_variant_switches(tmp_path):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "copyne-kaggle.ipynb").read_text())
    code = "".join(notebook["cells"][4]["source"])
    code = code.replace(
        'Path("/kaggle/working/copyne_semantic_config.json")',
        f"Path({str(tmp_path / 'config.json')!r})",
    )
    namespace = {
        "Path": Path,
        "json": json,
        "PROJECT_DIR": root,
        "PRESET": "query_ablation_smoke",
    }
    exec(compile(code, "notebook_config", "exec"), namespace)
    cfg = load_config(namespace["CONFIG_PATH"])
    assert len(cfg["experiments"]) == 6
    assert all(
        e["delay"]["hold_tokens"] == 3
        and e["delay"]["stable_updates"] == 2
        and e["delay"]["copy_boundary_protection"] is False
        for e in cfg["experiments"]
    )
    assert {e["semantic"]["query_source"] for e in cfg["experiments"]} == {
        "committed",
        "committed_concat_ne",
        "tentative",
    }
    from copyne_runner.report import comparison_pairs

    pairs = {(a["name"], b["name"]) for a, b in comparison_pairs(cfg["experiments"])}
    assert ("COMMITTED_DELAY", "CONCAT_DELAY") in pairs
    assert ("TENTATIVE_PREVIOUS_DELAY", "TENTATIVE_PROBE_DELAY") in pairs
