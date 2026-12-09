"""Corpus metrics, paired bootstrap, per-step oracle audit and streaming reports."""

import csv
import gzip
from itertools import combinations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .error_analysis import enrich_record, export_components
from .config import effective_experiment
from .audit import audit_rates, COUNT_COLUMNS, RATE_COLUMNS
from .session import atomic_json


def aggregate(records):
    assert records

    def total(k):
        return sum(r[k] for r in records)

    def pct(a, b):
        return 100 * total(a) / total(b) if total(b) else None

    return {
        "N_audio": len(records),
        "CER_%": pct("char_err", "char_ref"),
        "WER_jieba_%": pct("word_err", "word_ref"),
        "NE_CER_%": pct("ne_err", "ne_ref_chars"),
        "NE_exact_recall_%": pct("ne_exact_mentions", "ne_ref_mentions"),
        "SER_%": 100 * total("sent_err") / len(records),
        "spurious_audio_%": 100 * total("has_spurious_mention") / len(records),
        "spurious_avg_n": total("distractor_mentions") / len(records),
        "mean_decode_s": total("elapsed_s") / len(records),
        "compute_RTF": total("elapsed_s") / max(total("duration_s"), 1e-9),
        "mean_active_NE": total("active_ne_sum") / max(total("decision_count"), 1),
        "mean_shortlist_reduction_%": 100
        * (
            1
            - total("active_ne_sum")
            / max(sum(r["dictionary_size"] * r["decision_count"] for r in records), 1)
        ),
        "fallback_decision_%": pct("fallback_count", "decision_count"),
        "candidate_union_recall_%_optimistic": pct(
            "union_candidate_hits", "dictionary_gt_mentions"
        ),
        "dictionary_coverage_%": pct("dictionary_gt_mentions", "all_gt_mentions"),
        "copied_NE_absent_ref_%": pct("copied_NE_absent_ref", "copy_event_count"),
        "mean_revised_tokens": total("revised_tokens") / len(records),
        "semantic_retrieval_s": total("semantic_retrieval_s"),
        "semantic_refreshes": total("semantic_refreshes"),
        "tentative_probe_s": sum(r.get("tentative_probe_s", 0) for r in records),
        "tentative_probe_decodes": sum(
            r.get("tentative_probe_decodes", 0) for r in records
        ),
        "mean_shortlist_per_chunk": total("shortlist_chunk_sum")
        / max(total("n_chunks"), 1),
        **audit_rates(records),
        **{
            k: total(k)
            for k in [
                "char_S",
                "char_D",
                "char_I",
                "char_ref",
                "char_err",
                "ne_S",
                "ne_D",
                "ne_I",
                "ne_ref_chars",
                "ne_err",
            ]
        },
        **{
            prefix + "_" + op + "_rate_%": pct(prefix + "_" + op, den)
            for prefix, den in [("char", "char_ref"), ("ne", "ne_ref_chars")]
            for op in ["S", "D", "I"]
        },
        "timing_includes_encoder_cache": any(r["cache_enabled"] for r in records),
    }


def comparison_pairs(experiments):
    """First-condition baselines plus matched toggles of delay/semantic."""
    pairs = [(experiments[0], e) for e in experiments[1:]]
    seen = {(a["name"], b["name"]) for a, b in pairs}
    for a, b in combinations(experiments, 2):
        left, right = effective_experiment(a), effective_experiment(b)
        matched = False
        for component in ["delay", "semantic"]:
            x = {k: v for k, v in left.items() if k != component}
            y = {k: v for k, v in right.items() if k != component}
            if x == y and a[component]["enabled"] != b[component]["enabled"]:
                matched = True
        # Also compare query variants directly at matched decoder/delay settings.
        if a["semantic"]["enabled"] and b["semantic"]["enabled"]:
            x, y = effective_experiment(a), effective_experiment(b)
            for value in (x, y):
                for key in ("query_source", "tentative_source"):
                    value["semantic"].pop(key, None)
            matched = matched or x == y
        if matched and (a["name"], b["name"]) not in seen:
            pairs.append((a, b))
            seen.add((a["name"], b["name"]))
    return pairs


def export_gt_audit(records_by_name, directory, summaries, event_reader=None):
    directory = Path(directory)
    if event_reader is None:

        def event_reader(record):
            with gzip.open(
                directory / record["shortlist_events_file"], "rt", encoding="utf-8"
            ) as stream:
                for line in stream:
                    yield json.loads(line)

    summary_columns = [
        "condition",
        "N_audio",
        "N_requested",
        "requested_subset_complete",
        "delay_enabled",
        "semantic_enabled",
        "semantic_query_source",
        "semantic_tentative_source",
        "semantic_selection_mode",
        "semantic_score_threshold",
        *COUNT_COLUMNS,
        *RATE_COLUMNS,
    ]
    pd.DataFrame(summaries).reindex(columns=summary_columns).to_csv(
        directory / "gt_ne_pruning_summary.csv", index=False, encoding="utf-8-sig"
    )
    audio_rows = []
    entity_rows = []
    fields = [
        "condition",
        "key",
        "chunk_index",
        "received_s",
        "refreshed",
        "shortlist_reduced",
        "pruning_refresh",
        "active_count",
        "dictionary_size",
        "committed_before",
        "tentative_before",
        "query_source",
        "tentative_source",
        "probe_s",
        "query",
        "gt_eligible_count",
        "gt_excluded_count",
        "gt_excluded_fraction",
        "gt_any_excluded",
        "gt_excluded_ids",
        "gt_excluded_entities",
        "gt_ood_entities",
    ]
    # Stream the flat event CSV: avoid retaining all chunk rows or active IDs in RAM.
    with gzip.open(
        directory / "gt_ne_pruning_events.csv.gz", "wt", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, records in records_by_name.items():
            for record in records:
                audio_rows.append(
                    {
                        "condition": name,
                        "key": record["key"],
                        "delay_enabled": record["experiment"]["delay"]["enabled"],
                        "semantic_enabled": record["experiment"]["semantic"]["enabled"],
                        **audit_rates([record]),
                    }
                )
                entity_rows.extend(
                    {"condition": name, "key": record["key"], **entity}
                    for entity in record["gt_ne_audit_entities"]
                )
                for event in event_reader(record):
                    row = {field: event.get(field) for field in fields}
                    row.update(condition=name, key=record["key"])
                    for field, value in row.items():
                        if isinstance(value, (list, dict)):
                            row[field] = json.dumps(value, ensure_ascii=False)
                    writer.writerow(row)
    pd.DataFrame(
        audio_rows,
        columns=[
            "condition",
            "key",
            "delay_enabled",
            "semantic_enabled",
            *COUNT_COLUMNS,
            *RATE_COLUMNS,
        ],
    ).to_csv(
        directory / "gt_ne_pruning_per_audio.csv", index=False, encoding="utf-8-sig"
    )
    entity_columns = [
        "condition",
        "key",
        "entity",
        "gt_id",
        "mention_count",
        "eligible_in_dictionary",
        "all_chunk_checks",
        "reduced_chunk_checks",
        "excluded_chunk_checks",
        "excluded_reduced_chunk_checks",
        "ever_excluded",
        "first_excluded_received_s",
        "recovered_after_exclusion",
        "present_in_last_shortlist",
    ]
    pd.DataFrame(entity_rows, columns=entity_columns).to_csv(
        directory / "gt_ne_pruning_entities.csv", index=False, encoding="utf-8-sig"
    )


def export_report(cfg, directory, rows):
    directory = Path(directory)
    requested = {r["key"] for r in rows}
    row_index = {r["key"]: r for r in rows}
    records_by_name = {}
    summaries = []
    audio_rows = []
    entity_rows = []
    event_index = []
    for experiment in cfg["experiments"]:
        name = experiment["name"]
        signature = hashlib.sha256(
            json.dumps(effective_experiment(experiment), sort_keys=True).encode()
        ).hexdigest()[:20]
        records = []
        for p in sorted((directory / "records" / signature).glob("*.json")):
            r = json.loads(p.read_text())
            if r["key"] in requested:
                records.append(
                    {**enrich_record(r, row_index.get(r["key"])), "condition": name}
                )
        records_by_name[name] = records
        if not records:
            continue
        complete = len(records) == len(requested)
        summary = {
            "condition": name,
            **aggregate(records),
            "N_requested": len(rows),
            "requested_subset_complete": complete,
            "full_test_complete": cfg["split"].startswith("test")
            and cfg["max_samples"] is None
            and complete,
            "delay_enabled": experiment["delay"]["enabled"],
            "semantic_enabled": experiment["semantic"]["enabled"],
            "semantic_query_source": experiment["semantic"]["query_source"]
            if experiment["semantic"]["enabled"]
            else None,
            "semantic_tentative_source": experiment["semantic"]["tentative_source"]
            if experiment["semantic"]["enabled"]
            and experiment["semantic"]["query_source"] == "tentative"
            else None,
            "semantic_selection_mode": experiment["semantic"]["selection_mode"],
            "semantic_score_threshold": experiment["semantic"]["score_threshold"]
            if experiment["semantic"]["enabled"]
            and experiment["semantic"]["selection_mode"] != "top_k"
            else None,
            "semantic_min_keep": experiment["semantic"]["min_keep"],
            "semantic_min_k": experiment["semantic"]["min_k"],
            "semantic_max_k": experiment["semantic"]["max_k"],
        }
        lag = np.asarray([x for r in records for x in r.get("commit_lags_s", [])])
        summary.update(
            commit_lag_mean_s=float(lag.mean()) if len(lag) else None,
            commit_lag_p50_s=float(np.median(lag)) if len(lag) else None,
            commit_lag_p95_s=float(np.percentile(lag, 95)) if len(lag) else None,
            commit_lag_aligned_characters=len(lag),
        )
        summaries.append(summary)
        with (directory / f"predictions_{name}.jsonl").open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                audio_rows.append(
                    {k: v for k, v in record.items() if not isinstance(v, (list, dict))}
                )
                entity_rows.extend(
                    {"condition": name, **e} for e in record["entity_details"]
                )
                if record.get("shortlist_events_file"):
                    event_index.append(
                        {
                            "condition": name,
                            "key": record["key"],
                            "path": record["shortlist_events_file"],
                            "events": record["n_chunks"],
                        }
                    )
    frame = pd.DataFrame(summaries)
    if len(frame):
        baseline_name = cfg["experiments"][0]["name"]
        baseline = next((r for r in summaries if r["condition"] == baseline_name), None)
        if baseline is not None:
            for metric in ["CER_%", "WER_jieba_%", "NE_CER_%"]:
                frame["delta_" + metric + "_pp_vs_" + baseline_name] = (
                    frame[metric] - baseline[metric]
                    if baseline[metric] is not None
                    else None
                )
    frame.to_csv(directory / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audio_rows).to_csv(
        directory / "per_audio_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(entity_rows).to_csv(
        directory / "per_entity_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(event_index).to_csv(
        directory / "shortlist_event_index.csv", index=False, encoding="utf-8-sig"
    )
    export_gt_audit(records_by_name, directory, summaries)
    # Include matched delay toggles, not just comparisons with the first condition.
    paired = []
    comparisons = []
    rng = np.random.default_rng(cfg["seed"])
    for base_experiment, candidate_experiment in comparison_pairs(cfg["experiments"]):
        baseline_name = base_experiment["name"]
        name = candidate_experiment["name"]
        base = {r["key"]: r for r in records_by_name[baseline_name]}
        candidate = {r["key"]: r for r in records_by_name[name]}
        keys = sorted(base.keys() & candidate.keys())
        if not keys:
            continue
        before = aggregate([base[k] for k in keys])
        after = aggregate([candidate[k] for k in keys])
        row = {
            "baseline": baseline_name,
            "condition": name,
            "N_paired_audio": len(keys),
            "baseline_delay_enabled": base_experiment["delay"]["enabled"],
            "condition_delay_enabled": candidate_experiment["delay"]["enabled"],
            "baseline_semantic_enabled": base_experiment["semantic"]["enabled"],
            "condition_semantic_enabled": candidate_experiment["semantic"]["enabled"],
        }
        for metric in [
            "CER_%",
            "WER_jieba_%",
            "NE_CER_%",
            "compute_RTF",
            "mean_active_NE",
            "commit_lag_mean_s",
            "GT_excluded_pruning_refreshes_%",
            "GT_NE_ever_excluded_%",
        ]:
            if metric == "commit_lag_mean_s":

                def mean_lag(records):
                    values = [
                        value
                        for record in records
                        for value in record.get("commit_lags_s", [])
                    ]
                    return float(np.mean(values)) if values else None

                b = mean_lag([base[k] for k in keys])
                c = mean_lag([candidate[k] for k in keys])
            else:
                b, c = before[metric], after[metric]
            row["baseline_" + metric] = b
            row["condition_" + metric] = c
            row["delta_" + metric] = c - b if b is not None and c is not None else None
        comparisons.append(row)
        for metric, err, den in [
            ("CER_%", "char_err", "char_ref"),
            ("WER_jieba_%", "word_err", "word_ref"),
            ("NE_CER_%", "ne_err", "ne_ref_chars"),
        ]:
            x = np.asarray([candidate[k][err] - base[k][err] for k in keys])
            d = np.asarray([base[k][den] for k in keys])
            if not d.sum():
                continue
            values = []
            for _ in range(cfg["bootstrap_repeats"]):
                ix = rng.integers(0, len(keys), len(keys))
                denom = d[ix].sum()
                if denom:
                    values.append(100 * x[ix].sum() / denom)
            if not values:
                continue
            low, high = np.percentile(values, [2.5, 97.5])
            paired.append(
                {
                    "condition": name,
                    "baseline": baseline_name,
                    "metric": metric,
                    "N_paired_audio": len(keys),
                    "delta_pp": 100 * x.sum() / d.sum(),
                    "CI95_low_pp": low,
                    "CI95_high_pp": high,
                }
            )
    comparison_columns = [
        "baseline",
        "condition",
        "N_paired_audio",
        "baseline_delay_enabled",
        "condition_delay_enabled",
        "baseline_semantic_enabled",
        "condition_semantic_enabled",
    ]
    frame_comparisons = pd.DataFrame(comparisons)
    if frame_comparisons.empty:
        frame_comparisons = pd.DataFrame(columns=comparison_columns)
    frame_comparisons.to_csv(
        directory / "ablation_comparisons.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        paired,
        columns=[
            "condition",
            "baseline",
            "metric",
            "N_paired_audio",
            "delta_pp",
            "CI95_low_pp",
            "CI95_high_pp",
        ],
    ).to_csv(directory / "paired_bootstrap.csv", index=False)
    status = {
        "requested_audio": len(rows),
        "conditions": {name: len(recs) for name, recs in records_by_name.items()},
        "requested_subset_complete": all(
            len(recs) == len(rows) for recs in records_by_name.values()
        ),
        "full_test_complete": cfg["split"].startswith("test")
        and cfg["max_samples"] is None
        and all(len(recs) == len(rows) for recs in records_by_name.values()),
    }
    atomic_json(directory / "completion_status.json", status)
    text = "\n\n".join(
        [
            "CopyNE delay + semantic shortlist",
            json.dumps(status, ensure_ascii=False),
            frame.to_string(index=False),
            "GT membership audit: gt_ne_pruning_summary.csv, per_audio.csv, entities.csv, and events.csv.gz.",
            "GT_excluded_pruning_refreshes_% counts unique eligible GT IDs at refreshed, reduced lists only. Reused lists and full warmup chunks are excluded from this rate.",
            "GT exclusion is a post-hoc whole-utterance diagnostic; includes future/already spoken entities, not onset recall. OOD GT is separate. Zero denominators are N/A.",
            "Matched semantic/delay comparisons use only shared completed audio, including delay ON vs OFF with the same pruning config. See ablation_comparisons.csv and paired_bootstrap.csv.",
            "Delay disabled = immediate irreversible commit per chunk; not offline decoding.",
            "Physical NE tensor slicing; CopyNE FP32; elapsed includes encoder, semantic query/retrieval, slicing, decode and in-memory traces.",
            "Elapsed excludes model loads, entity precomputation, feature extraction, post-hoc scoring and report export.",
        ]
    )
    (directory / "summary_metrics.txt").write_text(text, encoding="utf-8")
    export_components(records_by_name, directory)
    cols = [
        c
        for c in [
            "condition",
            "CER_%",
            "char_S",
            "char_D",
            "char_I",
            "NE_CER_%",
            "ne_S",
            "ne_D",
            "ne_I",
            "GT_excluded_pruning_refreshes_%",
            "GT_NE_ever_excluded_%",
            "delay_enabled",
        ]
        if c in frame
    ]
    print(frame[cols].to_string(index=False), flush=True)
    return directory / "summary_metrics.csv"
