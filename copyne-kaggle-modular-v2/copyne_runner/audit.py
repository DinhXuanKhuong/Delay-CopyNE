"""Post-hoc oracle diagnostics. No reference enters inference/selector/verifier."""
import gzip
import json
from pathlib import Path


def score_events(events,row,pool,prefix_align,normalize,cfg,reference_end_times=None):
    index={e:i for i,e in enumerate(pool)}
    entities=[]
    for number,e in enumerate(row['_ne']):
        if e['text'] not in index:continue  # OOD is reported separately, never counted as pruned.
        a=len(normalize(row['txt'][:e['start']]))
        b=len(normalize(row['txt'][:e['end']+1]))
        entities.append({'mention_id':number,'id':index[e['text']],'text':e['text'],'start':a,'stop':b})
    ids={e['id'] for e in entities};ref=normalize(row['txt']);positions={}
    totals={k:0 for k in ['events','masked_events','best_path_events','events_with_gt','events_any_gt_pruned',
        'utterance_gt_checks','utterance_gt_pruned','masked_gt_checks','masked_gt_pruned',
        'best_gt_checks','best_gt_pruned','onset_gt_checks','onset_gt_pruned',
        'best_onset_gt_checks','best_onset_gt_pruned','heard_onset_gt_checks','heard_onset_gt_pruned',
        'best_heard_onset_gt_checks','best_heard_onset_gt_pruned','onset_position_ambiguous_events']}
    for ev in events:
        active=ev['active_ids'];active_set=None if active is None else set(active)
        removed=set() if active_set is None else ids-active_set
        masked=ev['active_count']<len(pool);best=ev['on_best_path']
        prefix=normalize(ev['prefix'])
        if prefix not in positions:
            positions[prefix]=prefix_align(prefix,ref,slack=0)[0]
        pos=positions[prefix];tol=cfg['onset_alignment_tolerance']
        onset=[e for e in entities if abs(e['start']-pos)<=tol]
        # Only count entity onsets near the aligned prefix boundary; not every future NE.
        onset_removed=[e for e in onset if e['id'] in removed]
        heard=[]
        if reference_end_times is not None:
            for e in onset:
                if e['stop']>e['start'] and e['stop']<=len(reference_end_times) and reference_end_times[e['stop']-1]<=ev['received_s']:
                    heard.append(e)
        heard_removed=[e for e in heard if e['id'] in removed]
        totals['events']+=1;totals['masked_events']+=int(masked);totals['best_path_events']+=int(best)
        totals['events_with_gt']+=int(bool(ids));totals['events_any_gt_pruned']+=int(bool(removed))
        totals['utterance_gt_checks']+=len(ids);totals['utterance_gt_pruned']+=len(removed)
        if masked:totals['masked_gt_checks']+=len(ids);totals['masked_gt_pruned']+=len(removed)
        if best:totals['best_gt_checks']+=len(ids);totals['best_gt_pruned']+=len(removed)
        totals['onset_gt_checks']+=len(onset);totals['onset_gt_pruned']+=len(onset_removed)
        totals['heard_onset_gt_checks']+=len(heard);totals['heard_onset_gt_pruned']+=len(heard_removed)
        totals['onset_position_ambiguous_events']+=int(len(onset)>1)
        if best:
            totals['best_onset_gt_checks']+=len(onset);totals['best_onset_gt_pruned']+=len(onset_removed)
            totals['best_heard_onset_gt_checks']+=len(heard);totals['best_heard_onset_gt_pruned']+=len(heard_removed)
        ev.update(reference_boundary_estimate=pos,gt_in_dictionary_count=len(ids),gt_pruned_count=len(removed),
            gt_pruned_fraction=len(removed)/len(ids) if ids else None,gt_pruned_ids=sorted(removed),
            onset_gt_mentions=len(onset),onset_gt_pruned=len(onset_removed),
            onset_gt_pruned_mentions=onset_removed,
            heard_onset_gt_mentions=len(heard),heard_onset_gt_pruned=len(heard_removed),
            oracle_audio_alignment_available=reference_end_times is not None,mask_reduced_dictionary=masked)
    return totals


def save_events(path,events,keep_active_ids=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as f:
        for event in events:
            obj=event if keep_active_ids else {k:v for k,v in event.items() if k!='active_ids'}
            f.write(json.dumps(obj,ensure_ascii=False)+'\n')
    tmp.replace(path)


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
