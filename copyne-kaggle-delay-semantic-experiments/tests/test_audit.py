import copy
from pathlib import Path

import pytest

from copyne_runner.audit import score_shortlists, audit_rates
from copyne_runner.config import load_config, effective_experiment
from copyne_runner.report import comparison_pairs


def event(active, refreshed=False, t=0, n=3):
    return {
        "active_ids": active,
        "active_count": len(active),
        "dictionary_size": n,
        "refreshed": refreshed,
        "received_s": t,
        "chunk_index": t,
    }


def test_gt_loss_counts_repeated_mentions_ood_refresh_and_reentry():
    events = [
        event([0, 1, 2]),
        event([0], True, 1),
        event([0], False, 2),
        event([1], True, 3),
        event([0, 1, 2], True, 4),
    ]
    mentions = [{"text": x} for x in ["北京", "北京", "上海", "未知"]]
    result = score_shortlists(events, mentions, {"北京": 0, "上海": 1, "广州": 2})
    rates = audit_rates([result])
    assert rates["GT_excluded_per_chunk_%"] == 30
    assert rates["GT_excluded_reduced_chunks_%"] == 50
    assert rates["GT_excluded_refreshes_%"] == pytest.approx(100 * 2 / 6)
    assert rates["GT_excluded_pruning_refreshes_%"] == 50
    assert rates["GT_NE_ever_excluded_%"] == 100
    assert rates["GT_pruned_audio_with_any_loss_%"] == 100
    assert rates["GT_reduced_chunks_with_any_loss_%"] == 100
    assert result["gt_eligible_unique"] == 2 and result["gt_ood_unique"] == 1
    assert result["audit_pruning_refreshes"] == 2
    assert events[1]["gt_excluded_entities"] == ["上海"]
    assert events[3]["gt_excluded_ids"] == [0]
    assert events[4]["gt_excluded_fraction"] == 0
    details = {e["entity"]: e for e in result["gt_ne_audit_entities"]}
    assert details["北京"]["mention_count"] == 2
    assert details["北京"]["recovered_after_exclusion"]
    assert details["上海"]["first_excluded_received_s"] == 1
    assert details["未知"]["eligible_in_dictionary"] is False
    assert details["未知"]["ever_excluded"] is None


def test_audit_aggregates_counts_instead_of_averaging_rates():
    pool = {"北京": 0, "上海": 1, "广州": 2}
    a = score_shortlists(
        [event([0], True), event([1], True)], [{"text": "北京"}, {"text": "上海"}], pool
    )
    b = score_shortlists([event([1], True)], [{"text": "北京"}], pool)
    result = audit_rates([a, b])
    assert result["gt_shortlist_excluded_pruning_refresh"] == 3
    assert result["gt_shortlist_checks_pruning_refresh"] == 5
    assert result["GT_excluded_pruning_refreshes_%"] == 60  # not (50+100)/2


@pytest.mark.parametrize("mentions", [[], [{"text": "未知"}]])
def test_no_eligible_gt_has_no_false_zero_rate(mentions):
    events = [event([], True)]
    result = score_shortlists(events, mentions, {"北京": 0, "上海": 1, "广州": 2})
    rates = audit_rates([result])
    assert all(value is None for key, value in rates.items() if key.endswith("_%"))
    assert events[0]["gt_excluded_fraction"] is None
    assert result["gt_ne_ever_excluded_unique"] == 0


def test_full_dictionary_does_not_dilute_pruning_only_rate():
    full = [event([0, 1, 2], False, t) for t in range(10)]
    events = full + [event([], True, 10)]
    result = score_shortlists(
        events, [{"text": "北京"}], {"北京": 0, "上海": 1, "广州": 2}
    )
    rates = audit_rates([result])
    assert rates["GT_excluded_per_chunk_%"] == pytest.approx(100 / 11)
    assert rates["GT_excluded_pruning_refreshes_%"] == 100
    baseline = score_shortlists(
        full, [{"text": "北京"}], {"北京": 0, "上海": 1, "广州": 2}
    )
    assert audit_rates([baseline])["GT_excluded_per_chunk_%"] == 0
    assert audit_rates([baseline])["GT_excluded_pruning_refreshes_%"] is None


def test_empty_event_list_has_no_pruning_denominator():
    record = score_shortlists([], [{"text": "北京"}], {"北京": 0})
    assert record["audit_chunks"] == 0 and record["gt_eligible_unique"] == 1
    assert audit_rates([record])["GT_NE_ever_excluded_%"] is None


def test_semantic_without_delay_is_valid_and_inactive_guards_have_same_identity():
    a = load_config({"experiments": [{"delay": {"enabled": False}}]})["experiments"][0]
    assert a["semantic"]["enabled"] and not a["delay"]["enabled"]
    b = copy.deepcopy(a)
    b["delay"].update(hold_tokens=99, stable_updates=20, copy_boundary_protection=False)
    assert effective_experiment(a) == effective_experiment(b)
    with pytest.raises(ValueError):
        load_config({"experiments": [{"mode": "offline", "delay": {"enabled": False}}]})


def test_presets_and_direct_delay_comparison_pairs():
    path = Path(__file__).resolve().parents[1] / "configs/delay_ablation_smoke.json"
    cfg = load_config(path)
    assert cfg["max_samples"] == 16 and len(cfg["experiments"]) == 4
    pairs = {(a["name"], b["name"]) for a, b in comparison_pairs(cfg["experiments"])}
    assert ("SEMANTIC_IMMEDIATE", "SEMANTIC_DELAY") in pairs
    assert ("DELAY_FULL", "SEMANTIC_DELAY") in pairs
    assert len(pairs) == 5
    a, b = cfg["experiments"][2:]
    assert a["semantic"] == b["semantic"]
    assert (
        a["semantic"]["score_threshold"] == 0.8
        and a["semantic"]["min_k"] == a["semantic"]["max_k"] == 300
    )
