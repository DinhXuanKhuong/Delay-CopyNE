"""Compatibility columns for the original modular v2 report."""


def audit_summary(records):
    keys={k for r in records for k in r.get('pruning_audit',{})}
    out={k:sum(r.get('pruning_audit',{}).get(k,0) for r in records) for k in keys}
    rates={'gt_pruned_all_steps_%':('utterance_gt_pruned','utterance_gt_checks'),
        'gt_pruned_masked_steps_%':('masked_gt_pruned','masked_gt_checks'),
        'gt_pruned_best_path_%':('best_gt_pruned','best_gt_checks'),
        'gt_pruned_at_onset_%':('onset_gt_pruned','onset_gt_checks'),
        'gt_pruned_at_onset_best_path_%':('best_onset_gt_pruned','best_onset_gt_checks'),
        'gt_pruned_at_heard_onset_%':('heard_onset_gt_pruned','heard_onset_gt_checks'),
        'gt_pruned_at_heard_onset_best_path_%':('best_heard_onset_gt_pruned','best_heard_onset_gt_checks'),
        'steps_any_gt_pruned_%':('events_any_gt_pruned','events_with_gt')}
    for label,(a,b) in rates.items():out[label]=100*out.get(a,0)/out[b] if out.get(b,0) else None
    out['audio_oracle_aligned_utterances']=sum(r.get('oracle_alignment_available',False) for r in records)
    return out
