"""Re-audit saved shortlist membership without model, audio, checkpoint or GPU."""

import gzip
import json
from pathlib import Path

from .audit import score_shortlists, audit_rates
from .config import load_config
from .report import export_gt_audit
from .session import atomic_json


def refresh_gt_audit(run_dir, output_dir):
    source = Path(run_dir).resolve()
    destination = Path(output_dir).resolve()
    if destination == source:
        raise ValueError(
            "Choose a separate output folder; original run files are preserved"
        )
    raw = json.loads((source / "config_resolved.json").read_text(encoding="utf-8"))
    # Legacy guard keys are irrelevant to a saved-membership-only audit. Keep
    # prediction config validation strict; migrate only this read-only tool.
    for experiment in raw.get("experiments", []):
        for key in ("acoustic_guard", "acoustic_guard_tokens", "protect_open_prefix"):
            experiment.get("delay", {}).pop(key, None)
    cfg = load_config(raw)
    pool_index = json.loads((source / "dictionary.json").read_text(encoding="utf-8"))
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    requested = set(manifest["keys"])
    records_by_name = {e["name"]: [] for e in cfg["experiments"]}

    def read_events(record):
        with gzip.open(
            source / record["shortlist_events_file"], "rt", encoding="utf-8"
        ) as stream:
            events = [json.loads(line) for line in stream]
        return events

    def mentions(record):
        details = record.get("entity_details", [])
        if record.get("ne_ref_mentions", 0) and not details:
            raise ValueError("Missing saved GT spans for " + record["key"])
        if details and "reference" not in record:
            raise ValueError("Missing saved reference for " + record["key"])
        return [
            {"text": record["reference"][int(entity["start"]) : int(entity["end"]) + 1]}
            for entity in details
        ]

    def scored_events(record):
        events = read_events(record)
        score_shortlists(events, mentions(record), pool_index)
        return events

    for path in sorted((source / "records").glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        name = record["experiment"]["name"]
        if name not in records_by_name or record["key"] not in requested:
            continue
        record.update(
            score_shortlists(read_events(record), mentions(record), pool_index)
        )
        records_by_name[name].append(record)
    if not any(records_by_name.values()):
        raise ValueError(
            "No completed records found; copy records/ and shortlist_events/ with the run"
        )
    summaries = []
    for experiment in cfg["experiments"]:
        records = records_by_name[experiment["name"]]
        if not records:
            continue
        summaries.append(
            {
                "condition": experiment["name"],
                "N_audio": len(records),
                "N_requested": len(requested),
                "requested_subset_complete": len(records) == len(requested),
                "delay_enabled": experiment["delay"]["enabled"],
                "semantic_enabled": experiment["semantic"]["enabled"],
                "semantic_query_source": experiment["semantic"]["query_source"],
                "semantic_tentative_source": experiment["semantic"]["tentative_source"],
                "semantic_selection_mode": experiment["semantic"]["selection_mode"],
                "semantic_score_threshold": experiment["semantic"]["score_threshold"]
                if experiment["semantic"]["enabled"]
                and experiment["semantic"]["selection_mode"] != "top_k"
                else None,
                **audit_rates(records),
            }
        )
    destination.mkdir(parents=True, exist_ok=True)
    export_gt_audit(records_by_name, destination, summaries, event_reader=scored_events)
    atomic_json(
        destination / "audit_provenance.json",
        {
            "source_run": str(source),
            "inference_rerun": False,
            "requested_audio": len(requested),
            "completed_records": {
                name: len(records) for name, records in records_by_name.items()
            },
            "definition": "Whole-utterance GT ID membership, scored after saved predictions; no onset alignment",
        },
    )
    return destination / "gt_ne_pruning_summary.csv"
