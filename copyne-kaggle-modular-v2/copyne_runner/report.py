"""Corpus metrics, paired bootstrap, per-step oracle audit and streaming reports."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .audit import audit_summary
from .error_analysis import enrich_record,export_components,component_rows
from .config import effective_experiment
from .session import atomic_json

def aggregate(records):
    assert records
    def total(k):return sum(r[k] for r in records)
    def pct(a,b):return 100*total(a)/total(b) if total(b) else None
    return {'N_audio':len(records),'CER_%':pct('char_err','char_ref'),
        'WER_jieba_%':pct('word_err','word_ref'),'NE_CER_%':pct('ne_err','ne_ref_chars'),
        'NE_exact_recall_%':pct('ne_exact_mentions','ne_ref_mentions'),
        'SER_%':100*total('sent_err')/len(records),
        'spurious_audio_%':100*total('has_spurious_mention')/len(records),
        'spurious_avg_n':total('distractor_mentions')/len(records),
        'mean_decode_s':total('elapsed_s')/len(records),
        'compute_RTF':total('elapsed_s')/max(total('duration_s'),1e-9),
        'mean_active_NE':total('active_ne_sum')/max(total('decision_count'),1),
        'mean_pruning_%':100*(1-total('active_ne_sum')/max(sum(r['dictionary_size']*r['decision_count'] for r in records),1)),
        'fallback_decision_%':pct('fallback_count','decision_count'),
        'candidate_union_recall_%_optimistic':pct('union_candidate_hits','dictionary_gt_mentions'),
        'dictionary_coverage_%':pct('dictionary_gt_mentions','all_gt_mentions'),
        'copied_NE_absent_ref_%':pct('copied_NE_absent_ref','copy_event_count'),
        'mean_revised_tokens':total('revised_tokens')/len(records),
        **{'ctc_verifier_'+k:sum(r.get('ctc_verifier_'+k,0) for r in records) for k in ['checked','penalized','unknown']},
        **{k:total(k) for k in ['char_S','char_D','char_I','char_ref','char_err','ne_S','ne_D','ne_I','ne_ref_chars','ne_err']},
        **{prefix+'_'+op+'_rate_%':pct(prefix+'_'+op,den) for prefix,den in [('char','char_ref'),('ne','ne_ref_chars')] for op in ['S','D','I']},
        'timing_includes_encoder_cache':any(r['cache_enabled'] for r in records)}

def export_report(cfg,directory,rows):
    directory=Path(directory);requested={r['key'] for r in rows};row_index={r['key']:r for r in rows};records_by_name={};summaries=[]
    audio_rows=[];entity_rows=[];audit_rows=[];event_index=[]
    for experiment in cfg['experiments']:
        name=experiment['name']
        signature=hashlib.sha256(json.dumps(effective_experiment(experiment),sort_keys=True).encode()).hexdigest()[:20]
        records=[]
        for p in sorted((directory/'records'/signature).glob('*.json')):
            r=json.loads(p.read_text())
            if r['key'] in requested:records.append({**enrich_record(r,row_index.get(r['key'])),'condition':name})
        records_by_name[name]=records
        if not records:continue
        complete=len(records)==len(requested)
        summary={'condition':name,**aggregate(records),'N_requested':len(rows),
            'requested_subset_complete':complete,'full_test_complete':cfg['split'].startswith('test') and cfg['max_samples'] is None and complete,
            'pruning_enabled':experiment['pruning']['enabled'],'delay_enabled':experiment['delay']['enabled'],
            'verifier_enabled':experiment['verifier']['enabled'],'top_k':experiment['pruning']['top_k'],
            'budget_mode':experiment['pruning']['budget_mode']}
        lag=np.asarray([x for r in records for x in r.get('commit_lags_s',[])])
        summary.update(commit_lag_mean_s=float(lag.mean()) if len(lag) else None,
            commit_lag_p50_s=float(np.median(lag)) if len(lag) else None,
            commit_lag_p95_s=float(np.percentile(lag,95)) if len(lag) else None,
            commit_lag_aligned_characters=len(lag))
        audit=audit_summary(records);summary.update({k:v for k,v in audit.items() if k.endswith('_%')})
        audit_rows.append({'condition':name,**audit,'scope':cfg['audit']['scope'],'N_audio':len(records)})
        summaries.append(summary)
        with (directory/f'predictions_{name}.jsonl').open('w',encoding='utf-8') as f:
            for record in records:
                f.write(json.dumps(record,ensure_ascii=False)+'\n')
                audio_rows.append({k:v for k,v in record.items() if not isinstance(v,(list,dict))})
                entity_rows.extend({'condition':name,**e} for e in record['entity_details'])
                if record.get('pruning_events_file'):
                    event_index.append({'condition':name,'key':record['key'],'path':record['pruning_events_file'],
                        'events':record['pruning_audit'].get('events',0)})
    frame=pd.DataFrame(summaries)
    if len(frame):
        baseline_name=cfg['experiments'][0]['name']
        baseline=next((r for r in summaries if r['condition']==baseline_name),None)
        if baseline is not None:
            for metric in ['CER_%','WER_jieba_%','NE_CER_%']:
                frame['delta_'+metric+'_pp_vs_'+baseline_name]=(frame[metric]-baseline[metric] if baseline[metric] is not None else None)
    frame.to_csv(directory/'summary_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(audio_rows).to_csv(directory/'per_audio_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(entity_rows).to_csv(directory/'per_entity_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(audit_rows).to_csv(directory/'pruning_audit_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(event_index).to_csv(directory/'pruning_event_index.csv',index=False,encoding='utf-8-sig')
    # Pair every condition with the first configured baseline on the shared completed audio set.
    paired=[];baseline_name=cfg['experiments'][0]['name'];base={r['key']:r for r in records_by_name[baseline_name]}
    rng=np.random.default_rng(cfg['seed'])
    for name,records in records_by_name.items():
        if name==baseline_name:continue
        candidate={r['key']:r for r in records};keys=sorted(base.keys()&candidate.keys())
        if not keys:continue
        for metric,err,den in [('CER_%','char_err','char_ref'),('WER_jieba_%','word_err','word_ref'),('NE_CER_%','ne_err','ne_ref_chars')]:
            x=np.asarray([candidate[k][err]-base[k][err] for k in keys]);d=np.asarray([base[k][den] for k in keys])
            if not d.sum():continue
            values=[]
            for _ in range(cfg['bootstrap_repeats']):
                ix=rng.integers(0,len(keys),len(keys));denom=d[ix].sum()
                if denom:values.append(100*x[ix].sum()/denom)
            low,high=np.percentile(values,[2.5,97.5])
            paired.append({'condition':name,'baseline':baseline_name,'metric':metric,'N_paired_audio':len(keys),
                'delta_pp':100*x.sum()/d.sum(),'CI95_low_pp':low,'CI95_high_pp':high})
    pd.DataFrame(paired).to_csv(directory/'paired_bootstrap.csv',index=False)
    status={'requested_audio':len(rows),'conditions':{name:len(recs) for name,recs in records_by_name.items()},
        'requested_subset_complete':all(len(recs)==len(rows) for recs in records_by_name.values()),
        'full_test_complete':cfg['split'].startswith('test') and cfg['max_samples'] is None and all(len(recs)==len(rows) for recs in records_by_name.values())}
    atomic_json(directory/'completion_status.json',status)
    text='\n\n'.join(['CopyNE modular ablations',json.dumps(status,ensure_ascii=False),frame.to_string(index=False),
        'GT pruning audit:',pd.DataFrame(audit_rows).to_string(index=False),
        'NE-pruning audit is post-hoc. Whole-utterance GT rates include future/previous entities; onset rates use approximate reference-prefix alignment.',
        'Heard-onset rates additionally use full-audio forced CTC alignment after predictions. They are diagnostics, not exact ground-truth boundary labels.',
        'Delay disabled = immediate irreversible commit per received chunk. It is not offline decoding and not unrestricted hypothesis revision.',
        'Dense dictionary attention, FP32; timing includes audit collection, excludes post-hoc oracle scoring and report export.'])
    (directory/'summary_metrics.txt').write_text(text,encoding='utf-8')
    export_components(records_by_name,directory)
    cols=[c for c in ['condition','CER_%','char_S','char_D','char_I','NE_CER_%','ne_S','ne_D','ne_I'] if c in frame]
    print(frame[cols].to_string(index=False),flush=True)
    return directory/'summary_metrics.csv'

