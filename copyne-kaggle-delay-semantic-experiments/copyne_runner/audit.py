"""Post-prediction GT membership audit. This module never selects candidates."""

from collections import Counter


RATE_COLUMNS = {
    "GT_excluded_per_chunk_%": ("gt_shortlist_excluded", "gt_shortlist_checks"),
    "GT_excluded_reduced_chunks_%": (
        "gt_shortlist_excluded_reduced",
        "gt_shortlist_checks_reduced",
    ),
    "GT_excluded_refreshes_%": (
        "gt_shortlist_excluded_refresh",
        "gt_shortlist_checks_refresh",
    ),
    "GT_excluded_pruning_refreshes_%": (
        "gt_shortlist_excluded_pruning_refresh",
        "gt_shortlist_checks_pruning_refresh",
    ),
    "GT_reduced_chunks_with_any_loss_%": (
        "gt_reduced_chunks_with_loss",
        "gt_reduced_chunks_with_gt",
    ),
    "GT_NE_ever_excluded_%": (
        "gt_ne_ever_excluded_unique",
        "gt_eligible_unique_pruned_audio",
    ),
    "GT_pruned_audio_with_any_loss_%": ("gt_any_loss_audio", "gt_pruned_audio"),
}
COUNT_COLUMNS = sorted(
    {key for pair in RATE_COLUMNS.values() for key in pair}
    | {
        "gt_eligible_unique",
        "gt_ood_unique",
        "gt_all_unique",
        "gt_eligible_audio",
        "audit_chunks",
        "audit_reduced_chunks",
        "audit_refreshes",
        "audit_pruning_refreshes",
    }
)


def audit_rates(records):
    """Micro-aggregate raw counts; never average percentages or invent zero denominators."""
    counts = {key: sum(record[key] for record in records) for key in COUNT_COLUMNS}
    rates = {
        name: 100 * counts[num] / counts[den] if counts[den] else None
        for name, (num, den) in RATE_COLUMNS.items()
    }
    return {**counts, **rates}


def score_shortlists(events, mentions, pool_index):
    """Annotate actual chunk lists AFTER all predictions; repeated mentions count once by ID.

    Eligible GT = scored entity text already present in the original dictionary.
    OOD is reported separately. Loss concerns whole-utterance GT, not onset timing.
    """
    inverse = {idx: text for text, idx in pool_index.items()}
    mention_counts = Counter(mention["text"] for mention in mentions)
    gt_ids = {pool_index[text] for text in mention_counts if text in pool_index}
    ood = sorted(set(mention_counts) - pool_index.keys())
    counters = {key: 0 for key in COUNT_COLUMNS}
    counters.update(
        gt_eligible_unique=len(gt_ids),
        gt_ood_unique=len(ood),
        gt_all_unique=len(mention_counts),
        gt_eligible_audio=int(bool(gt_ids)),
    )
    ever_excluded = set()
    history = {idx: [] for idx in gt_ids}
    for event in events:
        active = set(event["active_ids"])
        if not active <= inverse.keys() or len(active) != event["active_count"]:
            raise ValueError("Invalid active global IDs in shortlist audit")
        lost = gt_ids - active
        reduced = len(active) < len(pool_index)
        refreshed = bool(event["refreshed"])
        pruning_refresh = reduced and refreshed
        event.update(
            shortlist_reduced=reduced,
            pruning_refresh=pruning_refresh,
            gt_eligible_ids=sorted(gt_ids),
            gt_eligible_entities=[inverse[i] for i in sorted(gt_ids)],
            gt_ood_entities=ood,
            gt_excluded_ids=sorted(lost),
            gt_excluded_entities=[inverse[i] for i in sorted(lost)],
            gt_excluded_count=len(lost),
            gt_eligible_count=len(gt_ids),
            gt_excluded_fraction=len(lost) / len(gt_ids) if gt_ids else None,
            gt_any_excluded=bool(lost) if gt_ids else None,
        )
        for suffix, included in [
            ("", True),
            ("_reduced", reduced),
            ("_refresh", refreshed),
            ("_pruning_refresh", pruning_refresh),
        ]:
            if included:
                counters["gt_shortlist_excluded" + suffix] += len(lost)
                counters["gt_shortlist_checks" + suffix] += len(gt_ids)
        counters["audit_chunks"] += 1
        counters["audit_reduced_chunks"] += int(reduced)
        counters["audit_refreshes"] += int(refreshed)
        counters["audit_pruning_refreshes"] += int(pruning_refresh)
        counters["gt_reduced_chunks_with_gt"] += int(reduced and bool(gt_ids))
        counters["gt_reduced_chunks_with_loss"] += int(reduced and bool(lost))
        ever_excluded |= lost
        for idx in gt_ids:
            history[idx].append((idx in lost, reduced, refreshed, event["received_s"]))
    pruned = bool(counters["audit_reduced_chunks"])
    counters.update(
        gt_ne_ever_excluded_unique=len(ever_excluded),
        gt_eligible_unique_pruned_audio=len(gt_ids) if pruned else 0,
        gt_pruned_audio=int(pruned and bool(gt_ids)),
        gt_any_loss_audio=int(bool(ever_excluded)),
    )
    details = []
    for text in sorted(mention_counts):
        idx = pool_index.get(text)
        checks = history.get(idx, [])
        first = next((j for j, check in enumerate(checks) if check[0]), None)
        details.append(
            {
                "entity": text,
                "gt_id": idx,
                "mention_count": mention_counts[text],
                "eligible_in_dictionary": idx is not None,
                "all_chunk_checks": len(checks),
                "reduced_chunk_checks": sum(check[1] for check in checks),
                "excluded_chunk_checks": sum(check[0] for check in checks),
                "excluded_reduced_chunk_checks": sum(
                    check[0] and check[1] for check in checks
                ),
                "ever_excluded": first is not None if idx is not None else None,
                "first_excluded_received_s": checks[first][3]
                if first is not None
                else None,
                "recovered_after_exclusion": any(
                    not check[0] for check in checks[first + 1 :]
                )
                if first is not None
                else False
                if idx is not None
                else None,
                "present_in_last_shortlist": not checks[-1][0] if checks else None,
            }
        )
    return {**counters, "gt_ne_audit_entities": details}
