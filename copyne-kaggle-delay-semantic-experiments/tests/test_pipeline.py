import ast
import gzip
import json
from pathlib import Path
import types
import unicodedata

import pytest
import torch

from copyne_runner.config import load_config
from copyne_runner.semantic import ShortlistState, shortlist_budget, committed_words

ROOT = Path(__file__).resolve().parents[1]


def runtime():
    ns = {}
    for name in ["engine", "driver"]:
        p = ROOT / "copyne_runner/runtime" / f"{name}.py"
        exec(compile(p.read_text(), str(p), "exec"), ns)
    return ns


class Retriever:
    def __init__(self):
        self.queries = []

    def rank(self, query, k):
        self.queries.append(query)
        return list(range(k)) if len(self.queries) == 1 else list(range(10 - k, 10))


def test_schedule_reentry_reset_and_no_query_without_commits():
    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(
        min_committed_words=2, decay_every_words=2, min_k=2, refresh_every_words=1
    )
    retriever = Retriever()
    state = ShortlistState(10, cfg, retriever)
    assert state.update("")[0] == list(range(10))
    assert not retriever.queries
    first, event = state.update("hello world")
    assert len(first) == 5 and event["refreshed"]
    assert state.update("hello world")[1]["refreshed"] is False
    second, event = state.update("hello world today")
    assert len(second) == 5 and event["reentered_ids"]
    assert len(state.update("hello world today again")[0]) == 3
    assert ShortlistState(10, cfg, retriever).update("")[0] == list(range(10))


def test_schedule_boundaries_and_small_dictionary():
    cfg = load_config({})["experiments"][0]["semantic"]
    assert [shortlist_budget(1000, n, cfg) for n in [0, 3, 4, 7, 8, 12, 16, 100]] == [
        1000,
        1000,
        500,
        500,
        250,
        125,
        100,
        100,
    ]
    assert shortlist_budget(7, 100, cfg) == 7
    assert len(committed_words("今天北京天气很好")) > 1


def test_query_preserves_spaces_and_repeated_window():
    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(
        min_committed_words=1,
        decay_every_words=1,
        min_k=1,
        refresh_every_words=1,
        query_window_words=2,
    )
    r = Retriever()
    s = ShortlistState(10, cfg, r)
    s.update("hello hello")
    s.update("hello hello hello")
    assert r.queries == [
        "hello hello",
        "hello hello",
    ]  # identical query, smaller budget still refreshes
    assert len(s.ids) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"pruning": {"enabled": True}},
        {"verifier": {"enabled": True}},
        {"experiments": [{"semantic": {"min_k": 0}}]},
        {"experiments": [{"semantic": {"keep_ratio": 0}}]},
        {"experiments": [{"semantic": {"keep_ratio": 1.1}}]},
        {"experiments": [{"mode": "offline"}]},
        {"experiments": []},
        {"experiments": [{"name": "A"}, {"name": "A"}]},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        load_config(bad)


def test_delay_stability_holdback_and_optional_copy_boundary():
    ns = runtime()
    path = [{"copy_id": 0, "start": 1, "end": 4}]
    args = ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [2] * 6, path, 3, 2, 99)
    assert ns["commit_cut"](*args)[0] == 3
    assert ns["commit_cut"](*args, copy_boundary_protection=True)[0] == 1
    assert ns["commit_cut"](*args, final=True, copy_boundary_protection=True)[0] == 6
    assert ns["commit_cut"]([1, 8, 3, 4, 5, 6], args[1], [2] * 6, [], 3, 2, 99)[0] == 1
    assert "DelayLexicon" not in ns and "protect_open_entity_prefix" not in ns


def driver_fixture(semantic=True):
    ns = runtime()
    cfg = load_config({})
    e = cfg["experiments"][0]
    e["delay"].update(copy_boundary_protection=False, hold_tokens=0, stable_updates=1)
    e["semantic"].update(
        enabled=semantic,
        min_committed_words=1,
        decay_every_words=1,
        min_k=1,
        refresh_every_words=1,
    )
    retriever = Retriever()
    calls = []

    def decode(
        model, enc, mask, ctx_ids, ctx_emb, pool, symbols, beam, threshold, committed
    ):
        calls.append((ctx_ids.clone(), ctx_emb.clone(), list(pool), list(committed)))
        # New hypothesis grows by one whole two-token copy action each chunk.
        ids = list(committed) + [1, 2]
        return ids, [
            {
                "copy_id": 0,
                "token_id": None,
                "start": len(committed),
                "end": len(ids),
                "fallback_full": False,
            }
        ]

    ns.update(
        DEVICE=torch.device("cpu"),
        FRAME_SHIFT=10.0,
        FRAME_LENGTH=25.0,
        CHUNK_SECONDS=1.0,
        BEAM_SIZE=2,
        SAVE_DECISION_TRACE=True,
        SEMANTIC_RETRIEVER=retriever,
        full_pool=[str(i) for i in range(10)],
        render_symbols={1: "hello ", 2: "world "},
        full_ctx_ids=torch.arange(20).reshape(10, 2),
        full_ctx_emb=torch.arange(33).reshape(11, 3).float(),
        model=types.SimpleNamespace(eos=99),
        decode_cached=decode,
        encode_received=lambda feat: (
            torch.zeros(1, 5, 3),
            torch.ones(1, 1, 5, dtype=torch.bool),
        ),
        feature_endpoints=lambda *args: [50, 100, 150],
    )
    return ns, e, retriever, calls


def test_driver_physical_slice_null_global_ids_commit_and_causality():
    ns, e, r, calls = driver_fixture()
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert [ev["active_count"] for ev in events] == [10, 3, 1]
    assert [len(x[2]) for x in calls] == [10, 3, 1]
    for ctx_ids, ctx_emb, pool, committed in calls:
        assert len(ctx_emb) == len(ctx_ids) + 1
        assert torch.equal(ctx_emb[-1], ns["full_ctx_emb"][-1])
    assert calls[0][-1] == [] and calls[1][-1] == [1, 2]
    assert events[0]["committed_before"] == ""
    assert r.queries[0] == "hello world "
    assert [ev["copy_id"] for ev in result["copy_events"]] == [0, 0, 9]
    assert (
        result["commits"][-1]["end"] == 6 and result["prediction"] == "hello world " * 3
    )
    assert result["semantic_refreshes"] == 2


def test_delay_full_avoids_retriever_and_matches_full_context():
    ns, e, r, calls = driver_fixture(False)
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert not r.queries
    assert all(ev["active_count"] == 10 for ev in events)
    assert all(torch.equal(c[0], ns["full_ctx_ids"]) for c in calls)
    assert result["mean_active_ne"] == 10


def test_patched_hooks_restore_on_error_and_force_only_committed_tokens():
    ns = runtime()

    class Decoder:
        def forward_one_step(self, *args, **kw):
            return torch.zeros(2, 7), None

    class Model:
        vocab_size = 5
        sos = 4
        eos = 4

        def __init__(self):
            self.decoder = Decoder()

        def _forward_encoder(self, *args, **kw):
            raise AssertionError("Should use cached encoder")

        def batch_build_hyps(self, *args, **kw):
            return None

    m = Model()
    originals = (m._forward_encoder, m.decoder.forward_one_step, m.batch_build_hyps)
    with pytest.raises(RuntimeError, match="simulated"):
        with ns["patched_decode"](
            m,
            "cached",
            "mask",
            torch.zeros(3, 2),
            torch.tensor([[1], [2]]),
            [2],
            {},
            ["a", "b"],
            {},
        ):
            assert m._forward_encoder() == ("cached", "mask")
            lp, _ = m.decoder.forward_one_step(
                None, None, torch.tensor([[4], [4]]), None
            )
            assert lp[:, 2].tolist() == [0, 0] and torch.isneginf(lp[:, 0]).all()
            lp, _ = m.decoder.forward_one_step(
                None, None, torch.tensor([[4, 2], [4, 2]]), None
            )
            assert torch.equal(lp, torch.zeros_like(lp))
            raise RuntimeError("simulated")
    assert originals == (
        m._forward_encoder,
        m.decoder.forward_one_step,
        m.batch_build_hyps,
    )


def test_report_and_posthoc_gt_audit(tmp_path):
    from copyne_runner.session import Session
    from copyne_runner.report import export_report

    ns, e, r, calls = driver_fixture()
    ns.update(unicodedata=unicodedata, MIN_NE_LENGTH=2, jieba=__import__("jieba"))
    p = ROOT / "copyne_runner/runtime/metrics.py"
    exec(compile(p.read_text(), str(p), "exec"), ns)
    ns["get_audio_features"] = lambda _: torch.zeros(150, 80)
    ns["pool_index"] = {v: i for i, v in enumerate(ns["full_pool"])}
    row = {"key": "clip", "txt": "hello world", "_ne": [], "_wav": "fake.wav"}
    session = Session.__new__(Session)
    session.cfg = load_config(
        {"compute_commit_lag": False, "bootstrap_repeats": 3, "experiments": [e]}
    )
    session.run_dir = tmp_path
    session.ns = ns
    session.rows = {"clip": row}
    session.run_audio("clip", [e])
    summary = export_report(session.cfg, tmp_path, [row])
    assert summary.is_file()
    event_path = next((tmp_path / "shortlist_events").rglob("*.gz"))
    with gzip.open(event_path, "rt") as f:
        events = [json.loads(line) for line in f]
    assert events[-1]["active_ids"] == [9]
    assert events[-1]["gt_eligible_count"] == 0
    count = len(calls)
    session.run_audio("clip", [e])
    assert len(calls) == count
    status = json.loads((tmp_path / "completion_status.json").read_text())
    assert status["requested_subset_complete"]


def test_tiny_real_qwen_pooling_without_pretrained_weights(tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from copyne_runner.semantic import QwenEmbedder

    tokenizer = Tokenizer(
        WordLevel({"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]"
    )
    tokenizer.save_pretrained(tmp_path)
    config = transformers.Qwen3Config(
        vocab_size=4,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    model = transformers.Qwen3Model(config).eval()
    model.save_pretrained(tmp_path)
    cfg = load_config({})["embedding"]
    cfg.update(model_path=str(tmp_path), dtype="float32", batch_size=2)
    embedder = QwenEmbedder(cfg, "cpu")
    together = embedder.encode(["hello", "hello world"])
    alone = embedder.encode(["hello"])
    assert together.shape == (2, 32)
    assert torch.allclose(together[0], alone[0], atol=1e-5)
    assert torch.allclose(together.norm(dim=-1), torch.ones(2), atol=1e-6)


def test_author_beam_search_with_copy_spans_and_prefix_replay():
    """Optional integration with the actual author source, without loading weights."""
    import os
    from typing import Optional, List

    value = os.environ.get("COPYNE_AUTHOR_SOURCE")
    if not value:
        pytest.skip(
            "Set COPYNE_AUTHOR_SOURCE to the author wenet/transformer/asr_model.py"
        )
    tree = ast.parse(Path(value).read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ASRModel"
    )
    methods = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("copy_recognize", "batch_build_hyps")
    ]

    def pad(tensors, padding_value):
        shape = [max(t.shape[i] for t in tensors) for i in range(tensors[0].ndim)]
        out = tensors[0].new_full((len(tensors), *shape), padding_value)
        for i, t in enumerate(tensors):
            out[(i, *[slice(0, n) for n in t.shape])] = t
        return out

    def mask_scores(scores, flag):
        scores = scores.masked_fill(flag.expand_as(scores), -float("inf"))
        scores[:, 0] = scores[:, 0].masked_fill(flag[:, 0], 0)
        return scores

    def mask_preds(preds, flag, eos):
        return preds.masked_fill(flag.expand_as(preds), eos)

    scope = {
        "torch": torch,
        "Optional": Optional,
        "List": List,
        "pad": pad,
        "subsequent_mask": lambda n: torch.ones(n, n, dtype=torch.bool).tril(),
        "mask_finished_scores": mask_scores,
        "mask_finished_preds": mask_preds,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), value, "exec"), scope)

    class Decoder:
        def forward_one_step(
            self, memory, memory_mask, tgt, tgt_mask, cache=None, context=None, **kw
        ):
            logits = torch.full((len(tgt), 5 + context.shape[0] - 1), -10.0)
            if tgt.shape[1] == 1:
                if context.shape[0] >= 3:
                    logits[:, 6] = -0.1
                logits[:, 1] = -0.5
            else:
                logits[:, 4] = -0.2
                logits[:, 1] = -2.0
            return logits, []

    model = types.SimpleNamespace(vocab_size=5, sos=4, eos=4, decoder=Decoder())
    enc = torch.zeros(1, 8, 3)
    mask = torch.ones(1, 1, 8, dtype=torch.bool)
    model._forward_encoder = lambda *args, **kw: (enc, mask)
    model.copy_recognize = types.MethodType(scope["copy_recognize"], model)
    model.batch_build_hyps = types.MethodType(scope["batch_build_hyps"], model)
    ctx_ids = torch.tensor([[1, -1], [2, 3]])
    ctx_emb = torch.zeros(3, 3)
    native, _ = model.copy_recognize(
        enc, torch.tensor([8]), beam_size=2, context=ctx_emb, context_tensor=ctx_ids
    )
    ns = runtime()
    ids, path = ns["decode_cached"](
        model, enc, mask, ctx_ids, ctx_emb, ["a", "bc"], {}, 2, 0.9
    )
    assert ids == [2, 3] == ns["trim_ids"](native[0].tolist(), 4)
    assert path[0]["copy_id"] == 1 and path[0]["end"] == 2
    ids, replayed = ns["decode_cached"](
        model, enc, mask, ctx_ids[:1], ctx_emb[:2], ["a"], {}, 2, 0.9, [2, 3]
    )
    assert ids == [
        2,
        3,
    ]  # committed entity can disappear from the new chunk's dictionary
    assert all(action["copy_id"] is None for action in replayed)
    ids, path = ns["decode_cached"](
        model, enc, mask, ctx_ids[:0], ctx_emb[-1:], [], {}, 2, 0.9
    )
    assert ids == [1] and all(action["copy_id"] is None for action in path)


def test_four_gpu_launch_isolates_visible_devices(tmp_path, monkeypatch):
    import copyne_runner.runner as runner

    cfg = load_config(
        {"experiments": [{"name": "DELAY_FULL", "semantic": {"enabled": False}}]}
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "L4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B,GPU-C,GPU-D")
    calls = []

    class Process:
        def __init__(self, args, env, stdout, stderr):
            payload = json.loads(Path(args[-1]).read_text())
            Path(payload["status"]).write_text(
                json.dumps({"state": "complete", "done": len(payload["keys"])})
            )
            calls.append((payload, env))

        def poll(self):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", Process)
    rows = []
    for i in range(8):
        path = tmp_path / f"{i}.wav"
        path.write_bytes(b"0" * (i + 1))
        rows.append({"key": str(i), "_wav": str(path)})
    runner.launch(cfg, tmp_path, rows)
    assert len(calls) == 4
    assert [env["CUDA_VISIBLE_DEVICES"] for payload, env in calls] == [
        "GPU-A",
        "GPU-B",
        "GPU-C",
        "GPU-D",
    ]
    keys = [k for payload, env in calls for k in payload["keys"]]
    assert sorted(keys) == [str(i) for i in range(8)]
    hardware = json.loads((tmp_path / "hardware.json").read_text())
    assert hardware["worker_count"] == 4


def test_scoring_waits_for_all_predictions(tmp_path):
    from copyne_runner.session import Session

    ns, e, r, calls = driver_fixture(False)
    ns.update(unicodedata=unicodedata, MIN_NE_LENGTH=2, jieba=__import__("jieba"))
    path = ROOT / "copyne_runner/runtime/metrics.py"
    exec(compile(path.read_text(), str(path), "exec"), ns)
    original = ns["score_utterance"]

    def score(*args):
        assert len(list((tmp_path / "raw_predictions").rglob("*.json"))) == 2
        return original(*args)

    ns["score_utterance"] = score
    ns["get_audio_features"] = lambda _: torch.zeros(150, 80)
    ns["pool_index"] = {v: i for i, v in enumerate(ns["full_pool"])}
    row = {"key": "clip", "txt": "hello world", "_ne": [], "_wav": "fake.wav"}
    e2 = json.loads(json.dumps(e))
    e2.update(name="SECOND", copy_threshold=0.8)
    session = Session.__new__(Session)
    session.cfg = load_config({"compute_commit_lag": False, "experiments": [e, e2]})
    session.run_dir = tmp_path
    session.ns = ns
    session.rows = {"clip": row}
    session.run_audio("clip", [e, e2])


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("top_k", [0, 1]),
        ("threshold", [0, 1, 2]),
        ("hybrid", [0, 1]),
    ],
)
def test_absolute_cosine_threshold_and_topk_cap(mode, expected):
    from copyne_runner.semantic import select_by_score

    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(selection_mode=mode, score_threshold=0.6, min_keep=0)
    ids, info = select_by_score(torch.tensor([0.9, 0.8, 0.6, 0.59, -0.2]), 2, cfg)
    assert ids == expected
    assert info["threshold_pass_count"] == (None if mode == "top_k" else 3)
    assert info["minimum_backfill_count"] == 0


def test_threshold_empty_and_explicit_minimum_backfill():
    from copyne_runner.semantic import select_by_score

    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(selection_mode="threshold", score_threshold=0.6, min_keep=0)
    ids, info = select_by_score(torch.tensor([0.59, 0.4]), 2, cfg)
    assert ids == [] and info["min_selected_cosine"] is None
    cfg["min_keep"] = 1
    ids, info = select_by_score(torch.tensor([0.4, 0.59]), 2, cfg)
    assert ids == [1] and info["minimum_backfill_count"] == 1
    cfg.update(selection_mode="hybrid", min_keep=5)
    ids, info = select_by_score(torch.tensor([0.4, 0.59]), 1, cfg)
    assert ids == [1]  # the explicit minimum never exceeds the hybrid cap


def test_threshold_refreshes_even_when_dictionary_smaller_than_min_k():
    from copyne_runner.semantic import select_by_score

    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(
        selection_mode="threshold",
        min_committed_words=1,
        refresh_every_words=1,
        score_threshold=0.6,
    )

    class Scorer:
        calls = 0

        def select(self, query, budget, cfg):
            self.calls += 1
            values = [0.7, 0.1] if self.calls == 1 else [0.1, 0.7]
            return select_by_score(torch.tensor(values), budget, cfg)

    r = Scorer()
    state = ShortlistState(2, cfg, r)
    assert state.update("")[0] == [0, 1]
    ids, event = state.update("hello")
    assert ids == [0] and event["requested_k"] is None
    ids, event = state.update("hello world")
    assert ids == [1] and event["reentered_ids"] == [1]


def test_driver_null_only_context_after_strict_threshold():
    ns, e, r, calls = driver_fixture()
    from copyne_runner.semantic import select_by_score

    e["semantic"].update(selection_mode="threshold", score_threshold=0.6, min_keep=0)

    class EmptyRetriever:
        def select(self, query, budget, cfg):
            return select_by_score(torch.zeros(10), budget, cfg)

    ns["SEMANTIC_RETRIEVER"] = EmptyRetriever()
    original = ns["decode_cached"]

    def decode(model, enc, mask, ctx_ids, ctx_emb, pool, *args):
        if pool:
            return original(model, enc, mask, ctx_ids, ctx_emb, pool, *args)
        assert ctx_ids.shape == (0, 2) and ctx_emb.shape == (1, 3)
        assert torch.equal(ctx_emb[0], ns["full_ctx_emb"][-1])
        committed = args[-1]
        return list(committed) + [1], [
            {
                "copy_id": None,
                "token_id": 1,
                "start": len(committed),
                "end": len(committed) + 1,
                "fallback_full": False,
            }
        ]

    ns["decode_cached"] = decode
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert [event["active_count"] for event in events] == [10, 0, 0]
    assert len(result["copy_events"]) == 1 and result["commits"][-1]["end"] == 4


@pytest.mark.parametrize(
    "settings",
    [
        {"score_threshold": float("nan")},
        {"score_threshold": 1.01},
        {"score_threshold": -0.01 - 1},
        {"score_threshold": True},
        {"min_keep": -1},
        {"selection_mode": "percentile"},
    ],
)
def test_invalid_threshold_configuration(settings):
    with pytest.raises(ValueError):
        load_config({"experiments": [{"semantic": settings}]})


def test_fixed_300_budget_after_warmup_and_optional_decay_cap():
    cfg = load_config({})["experiments"][0]["semantic"]
    cfg.update(min_k=300, max_k=300)
    assert [shortlist_budget(1000, w, cfg) for w in [0, 3, 4, 8, 16, 100]] == [
        1000,
        1000,
        300,
        300,
        300,
        300,
    ]
    assert shortlist_budget(20, 4, cfg) == 20
    cfg["min_k"] = 100
    assert [shortlist_budget(1000, w, cfg) for w in [4, 8, 16]] == [300, 250, 100]


@pytest.mark.parametrize("cap", [0, -1, 1.5, 99])
def test_invalid_max_k(cap):
    with pytest.raises(ValueError):
        load_config({"experiments": [{"semantic": {"max_k": cap}}]})


@pytest.mark.parametrize("n_entities", [0, 1])
def test_empty_shortlist_disables_native_copy_reduction_and_restores_hooks(n_entities):
    """Match the failing all_att[:, :-1].max(-1) operation in the Kaggle log."""
    ns = runtime()

    class Decoder:
        calls = []

        def forward_one_step(
            self,
            memory,
            memory_mask,
            tgt,
            tgt_mask,
            cache=None,
            context=None,
            copy_forward=True,
            **kwargs,
        ):
            self.calls.append(copy_forward)
            attention = torch.ones(len(tgt), context.shape[0])
            if copy_forward:
                attention[:, :-1].max(-1)  # raises on the unpatched null-only input
            return torch.zeros(len(tgt), 5 + n_entities), cache

    decoder = Decoder()
    model = types.SimpleNamespace(
        decoder=decoder,
        vocab_size=5,
        eos=4,
        sos=4,
        _forward_encoder=lambda *args: None,
        batch_build_hyps=lambda *args: None,
    )
    ids = torch.ones(n_entities, 2, dtype=torch.long)
    embeddings = torch.zeros(n_entities + 1, 3)
    target = torch.tensor([[4], [4]])
    original = decoder.forward_one_step
    if n_entities == 0:
        with pytest.raises(IndexError, match="non-zero size"):
            original(None, None, target, None, context=embeddings, copy_forward=True)
    with ns["patched_decode"](
        model, None, None, embeddings, ids, [2], {}, ["entity"] * n_entities, {}
    ):
        result, cache = decoder.forward_one_step(
            None, None, target, None, context=embeddings, copy_forward=True
        )
        assert decoder.calls[-1] is (n_entities > 0)
        assert result[:, 2].tolist() == [0, 0]
        assert torch.isneginf(result[:, 0]).all()
    assert decoder.forward_one_step == original


@pytest.mark.parametrize("concat", [True, False])
def test_author_decoder_and_simple_attention_with_empty_shortlist(concat):
    """Exercise native forward_one_step and native attention, not simulated scores."""
    import os, math
    from typing import Optional, List, Tuple

    decoder_path = os.environ.get("COPYNE_AUTHOR_DECODER_SOURCE")
    attention_path = os.environ.get("COPYNE_AUTHOR_CONTEXT_SOURCE")
    if not decoder_path or not attention_path:
        pytest.skip("Set COPYNE_AUTHOR_DECODER_SOURCE and COPYNE_AUTHOR_CONTEXT_SOURCE")
    decoder_tree = ast.parse(Path(decoder_path).read_text())
    decoder_cls = next(
        n
        for n in decoder_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "ContextualTransformerDecoder"
    )
    forward = next(
        n
        for n in decoder_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "forward_one_step"
    )
    attention_tree = ast.parse(Path(attention_path).read_text())
    attention_cls = next(
        n
        for n in attention_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "SimpleAttention"
    )
    scope = {
        "torch": torch,
        "nn": torch.nn,
        "math": math,
        "Optional": Optional,
        "List": List,
        "Tuple": Tuple,
    }
    exec(
        compile(
            ast.Module(body=[attention_cls, forward], type_ignores=[]),
            decoder_path,
            "exec",
        ),
        scope,
    )

    class Embedding(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(5, 8)

        def forward(self, tgt):
            return self.embedding(tgt), None

    decoder = torch.nn.Module()
    decoder.embed = Embedding()
    decoder.decoders = torch.nn.ModuleList([])
    decoder.normalize_before = False
    decoder.contextual_att = True
    decoder.concat = concat
    decoder.use_output_layer = True
    decoder.conatt = scope["SimpleAttention"](att_dim=8, decoder_dim=8, cocoder_dim=8)
    decoder.output_layer = torch.nn.Linear(16 if concat else 8, 5)
    decoder.forward_one_step = types.MethodType(scope["forward_one_step"], decoder)
    ns = runtime()
    enc = torch.zeros(1, 8, 8)
    mask = torch.ones(1, 1, 8, dtype=torch.bool)
    null = torch.randn(1, 8)
    empty_ids = torch.empty(0, 2, dtype=torch.long)
    target = torch.tensor([[4], [4]])
    model = types.SimpleNamespace(
        decoder=decoder,
        vocab_size=5,
        sos=4,
        eos=4,
        _forward_encoder=lambda *args: (enc, mask),
        batch_build_hyps=lambda *args: None,
    )
    with torch.inference_mode():
        with pytest.raises(IndexError, match="non-zero size"):
            decoder.forward_one_step(
                enc, mask, target, None, context=null, copy_forward=True
            )
        expected, expected_cache = decoder.forward_one_step(
            enc, mask, target, None, context=null, copy_forward=False
        )
        with ns["patched_decode"](model, enc, mask, null, empty_ids, [], {}, [], {}):
            actual, actual_cache = decoder.forward_one_step(
                enc, mask, target, None, context=null, copy_forward=True
            )
            assert actual.shape == (2, 5) and torch.isfinite(actual).all()
            assert torch.equal(actual, expected) and actual_cache == expected_cache
            assert torch.allclose(actual.exp().sum(-1), torch.ones(2))
        # Nonempty dictionaries continue through the author's original copy branch.
        embeddings = torch.cat([torch.randn(1, 8), null])
        ids = torch.tensor([[1, 2]])
        expected, _ = decoder.forward_one_step(
            enc,
            mask,
            target,
            None,
            context=embeddings,
            copy_forward=True,
            copy_threshold=0.8,
        )
        with ns["patched_decode"](
            model, enc, mask, embeddings, ids, [], {}, ["NE"], {}
        ):
            actual, _ = decoder.forward_one_step(
                enc,
                mask,
                target,
                None,
                context=embeddings,
                copy_forward=True,
                copy_threshold=0.8,
            )
            assert torch.equal(actual, expected)
        # Uniform attention gives real-NE probability 0.5, below threshold 0.9.
        # Native copy branch must retain exactly the vocabulary distribution.
        for param in decoder.conatt.parameters():
            param.zero_()
        vocab, _ = decoder.forward_one_step(
            enc, mask, target, None, context=embeddings, copy_forward=False
        )
        with ns["patched_decode"](
            model, enc, mask, embeddings, ids, [], {}, ["NE"], {}
        ):
            ordinary, _ = decoder.forward_one_step(
                enc,
                mask,
                target,
                None,
                context=embeddings,
                copy_forward=True,
                copy_threshold=0.9,
            )
        assert torch.allclose(ordinary[:, :5], vocab)
        assert torch.isfinite(ordinary[:, :5]).all()
        assert torch.isneginf(ordinary[:, 5:]).all()


def test_semantic_immediate_commits_every_chunk_without_using_delay_guards():
    ns, e, r, calls = driver_fixture()
    e["delay"].update(
        enabled=False,
        hold_tokens=100,
        stable_updates=100,
        copy_boundary_protection=True,
    )

    def unexpected(*args, **kwargs):
        raise AssertionError("Delay guard must be disabled")

    ns["commit_cut"] = unexpected
    ns["DelayLexicon"] = unexpected
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert [ev["end"] for ev in result["commits"]] == [2, 4, 6]
    assert [len(call[-1]) for call in calls] == [0, 2, 4]
    assert [ev["active_count"] for ev in events] == [10, 3, 1]
    assert result["semantic_refreshes"] == 2 and len(r.queries) == 2
    assert all(chunk["tentative"] == "" for chunk in trace["chunks"])


def test_semantic_with_delay_waits_for_stability_and_final_flush():
    ns, e, r, calls = driver_fixture()
    e["delay"].update(
        enabled=True,
        hold_tokens=100,
        stable_updates=100,
        copy_boundary_protection=False,
    )
    result, trace, events = ns["evaluate_audio"](torch.zeros(150, 80), e)
    assert len(result["commits"]) == 1
    assert result["commits"][0]["received_s"] == events[-1]["received_s"]
    assert all(call[-1] == [] for call in calls)
    assert not r.queries and all(ev["active_count"] == 10 for ev in events)


def test_four_condition_report_includes_gt_entities_and_matched_delay_pairs(tmp_path):
    from copyne_runner.session import Session
    from copyne_runner.report import export_report
    import pandas as pd

    ns, e, r, calls = driver_fixture()
    ns.update(unicodedata=unicodedata, MIN_NE_LENGTH=2, jieba=__import__("jieba"))
    p = ROOT / "copyne_runner/runtime/metrics.py"
    exec(compile(p.read_text(), str(p), "exec"), ns)
    ns["get_audio_features"] = lambda _: torch.zeros(150, 80)
    ns["full_pool"] = ["hello"] + [str(i) for i in range(1, 10)]
    ns["pool_index"] = {word: i for i, word in enumerate(ns["full_pool"])}
    row = {
        "key": "clip",
        "txt": "hello world",
        "_wav": "fake.wav",
        "_ne": [{"text": "hello", "type": "PLACE", "start": 0, "end": 4}],
    }
    experiments = []
    for name, delay, semantic in [
        ("STREAM_FULL", False, False),
        ("DELAY_FULL", True, False),
        ("SEMANTIC_IMMEDIATE", False, True),
        ("SEMANTIC_DELAY", True, True),
    ]:
        exp = json.loads(json.dumps(e))
        exp["name"] = name
        exp["delay"]["enabled"] = delay
        exp["semantic"]["enabled"] = semantic
        experiments.append(exp)
    session = Session.__new__(Session)
    session.cfg = load_config(
        {
            "experiments": experiments,
            "compute_commit_lag": False,
            "bootstrap_repeats": 5,
        }
    )
    session.run_dir = tmp_path
    session.ns = ns
    session.rows = {"clip": row}
    session.run_audio("clip", session.cfg["experiments"])
    export_report(session.cfg, tmp_path, [row])
    summary = pd.read_csv(tmp_path / "gt_ne_pruning_summary.csv")
    assert len(summary) == 4
    assert (
        summary.loc[
            summary["condition"] == "STREAM_FULL", "GT_excluded_pruning_refreshes_%"
        ]
        .isna()
        .all()
    )
    assert "gt_shortlist_checks_pruning_refresh" in summary
    entities = pd.read_csv(tmp_path / "gt_ne_pruning_entities.csv")
    assert set(entities["entity"]) == {"hello"}
    assert entities.loc[
        entities["condition"] == "SEMANTIC_IMMEDIATE", "ever_excluded"
    ].all()
    events = pd.read_csv(tmp_path / "gt_ne_pruning_events.csv.gz")
    assert len(events) == 12 and "gt_excluded_entities" in events
    pairs = pd.read_csv(tmp_path / "ablation_comparisons.csv")
    matched = pairs[
        (pairs["baseline"] == "SEMANTIC_IMMEDIATE")
        & (pairs["condition"] == "SEMANTIC_DELAY")
    ]
    assert len(matched) == 1 and matched.iloc[0]["N_paired_audio"] == 1
    bootstrap = pd.read_csv(tmp_path / "paired_bootstrap.csv")
    assert (
        len(
            bootstrap[
                (bootstrap["baseline"] == "SEMANTIC_IMMEDIATE")
                & (bootstrap["condition"] == "SEMANTIC_DELAY")
            ]
        )
        == 3
    )


def test_refresh_saved_gt_audit_without_inference_or_changing_source(tmp_path):
    from copyne_runner.session import Session, atomic_json
    from copyne_runner.posthoc import refresh_gt_audit
    from copyne_runner.audit import COUNT_COLUMNS
    import pandas as pd

    ns, e, r, calls = driver_fixture()
    ns.update(unicodedata=unicodedata, MIN_NE_LENGTH=2, jieba=__import__("jieba"))
    path = ROOT / "copyne_runner/runtime/metrics.py"
    exec(compile(path.read_text(), str(path), "exec"), ns)
    ns["get_audio_features"] = lambda _: torch.zeros(150, 80)
    ns["full_pool"] = ["hello"] + [str(i) for i in range(1, 10)]
    ns["pool_index"] = {word: i for i, word in enumerate(ns["full_pool"])}
    row = {
        "key": "clip",
        "txt": "hello world",
        "_wav": "fake.wav",
        "_ne": [{"text": "hello", "type": "PLACE", "start": 0, "end": 4}],
    }
    source = tmp_path / "old"
    output = tmp_path / "audit"
    session = Session.__new__(Session)
    session.cfg = load_config({"experiments": [e], "compute_commit_lag": False})
    session.run_dir = source
    session.ns = ns
    session.rows = {"clip": row}
    session.run_audio("clip", [e])
    atomic_json(source / "config_resolved.json", session.cfg)
    atomic_json(source / "dictionary.json", ns["pool_index"])
    atomic_json(source / "manifest.json", {"keys": ["clip"]})
    legacy_cfg = json.loads((source / "config_resolved.json").read_text())
    for exp in legacy_cfg["experiments"]:
        exp["delay"].pop("copy_boundary_protection", None)
        exp["delay"].update(
            acoustic_guard=True, acoustic_guard_tokens=1, protect_open_prefix=True
        )
    atomic_json(source / "config_resolved.json", legacy_cfg)
    # Simulate an older record that has no expanded audit fields.
    record_path = next((source / "records").rglob("*.json"))
    record = json.loads(record_path.read_text())
    for key in COUNT_COLUMNS + ["gt_ne_audit_entities"]:
        record.pop(key, None)
    atomic_json(record_path, record)
    before = {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    call_count = len(calls)
    result = refresh_gt_audit(source, output)
    assert len(calls) == call_count and result.is_file()
    assert before == {
        p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()
    }
    entities = pd.read_csv(output / "gt_ne_pruning_entities.csv")
    assert entities.iloc[0]["entity"] == "hello" and entities.iloc[0]["ever_excluded"]
    events = pd.read_csv(output / "gt_ne_pruning_events.csv.gz")
    assert events.iloc[-1]["gt_excluded_fraction"] == 1
    assert (
        json.loads((output / "audit_provenance.json").read_text())["inference_rerun"]
        is False
    )
