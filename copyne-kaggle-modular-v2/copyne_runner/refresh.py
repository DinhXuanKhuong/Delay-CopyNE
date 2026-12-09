"""Regenerate S/D/I reports from existing records/JSONL/CSVs without model/audio/GPU."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
from .error_analysis import enrich_record,export_components,component_rows


def parse_scalar(value):
    if value=='':return None
    if value in ('True','False'):return value=='True'
    try:return int(value)
    except ValueError:pass
    try:return float(value)
    except ValueError:return value


def read_csv(path):
    string_keys={'key','condition','type','gold_entity','projected_entity','prediction','reference','device_name','pruning_events_file'}
    with Path(path).open(encoding='utf-8-sig') as f:
        return [{k:(v if k in string_keys else parse_scalar(v)) for k,v in r.items()} for r in csv.DictReader(f)]


def annotation_rows(path,min_length):
    out={}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            r=json.loads(line);entities=[]
            for category,start,end in r.get('ne_lst',[]):
                start,end=int(start),int(end);text=r['txt'][start:end+1]
                if len(text)>=min_length:entities.append({'type':category,'start':start,'end':end,'text':text})
            r['_ne']=entities;out[r['key']]=r
    return out


def refresh_existing_report(run_dir,output_dir=None,annotation_file=None):
    import pandas as pd
    source=Path(run_dir).resolve();output=Path(output_dir or source/'reports_v2').resolve()
    if source==output:raise ValueError('Use a different output directory; preserve original reports.')
    output.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((source/'config_resolved.json').read_text()) if (source/'config_resolved.json').exists() else {}
    references={};annotation_path=None
    if annotation_file:annotation_path=Path(annotation_file)
    elif cfg.get('code_root') and cfg.get('split'):
        guess=Path(cfg['code_root'])/'data_to_upload/aishell_dataset'/(cfg['split']+'.json')
        if guess.exists():annotation_path=guess
    if annotation_path is not None:references=annotation_rows(annotation_path,cfg.get('min_ne_length',2))
    records={};source_kind=None
    predictions=sorted(source.glob('predictions_*.jsonl'))
    if predictions:
        for path in predictions:
            name=path.stem[len('predictions_'):]
            with path.open(encoding='utf-8') as f:records[name]=[json.loads(line) for line in f if line.strip()]
        source_kind='predictions_jsonl'
    elif (source/'records').is_dir() and cfg.get('experiments'):
        from .config import effective_experiment
        for experiment in cfg['experiments']:
            signature=hashlib.sha256(json.dumps(effective_experiment(experiment),sort_keys=True).encode()).hexdigest()[:20]
            records[experiment['name']]=[json.loads(path.read_text()) for path in sorted((source/'records'/signature).glob('*.json'))]
        source_kind='records_json'
    elif (source/'per_audio_metrics.csv').exists() and (source/'per_entity_metrics.csv').exists():
        entities={}
        for item in read_csv(source/'per_entity_metrics.csv'):
            entities.setdefault((item['condition'],item['key']),[]).append(item)
        for item in read_csv(source/'per_audio_metrics.csv'):
            item['entity_details']=entities.get((item['condition'],item['key']),[])
            records.setdefault(item['condition'],[]).append(item)
        source_kind='per_audio_and_entity_csv'
    else:
        raise FileNotFoundError('Need predictions_*.jsonl, or records/ + config_resolved.json, or BOTH per_audio_metrics.csv and per_entity_metrics.csv. The two aggregate summary CSVs cannot recover S/D/I counts.')
    if not any(records.values()):raise ValueError('No saved per-audio records found')
    # Preserve experiment order when the config exists, for readable side-by-side tables.
    order=[e['name'] for e in cfg.get('experiments',[]) if e['name'] in records]
    order += [name for name in records if name not in order]
    records={name:records[name] for name in order}
    for name,items in records.items():
        enriched=[]
        for item in items:
            key=item['key'];row=references.get(key)
            if row is None and item.get('reference') and all('start' in e and 'end' in e for e in item.get('entity_details',[])):
                row={'key':key,'txt':item['reference'],'_ne':[{'text':e['gold_entity'],'type':e['type'],'start':int(e['start']),'end':int(e['end'])} for e in item['entity_details']]}
            enriched.append({**enrich_record(item,row),'condition':name})
        records[name]=enriched
    old_summary={r['condition']:r for r in read_csv(source/'summary_metrics.csv')} if (source/'summary_metrics.csv').exists() else {}
    summaries=[];per_audio=[];per_entity=[]
    for name,items in records.items():
        if not items:continue
        summary=dict(old_summary.get(name,{'condition':name}))
        if 'N_audio' in summary and int(summary['N_audio'])!=len(items):
            raise ValueError('Saved summary/audio record count differs for '+name+'. Use the complete original result folder.')
        summary['N_audio']=len(items)
        for row in component_rows(name,items):
            if row['scope'] in ('ALL','NE_PROJECTED'):
                prefix,metric=('char','CER_%') if row['scope']=='ALL' else ('ne','NE_CER_%')
                if summary.get(metric) is not None and row['error_rate_%'] is not None and abs(float(summary[metric])-row['error_rate_%'])>1e-8:
                    raise ValueError('Recovered component rate differs from original '+metric+' for '+name)
                summary[metric]=row['error_rate_%']
                summary['char_ref' if prefix=='char' else 'ne_ref_chars']=row['ref_units']
                summary['char_err' if prefix=='char' else 'ne_err']=row['errors']
                for op in ['S','D','I']:
                    summary[prefix+'_'+op]=row[op];summary[prefix+'_'+op+'_rate_%']=row[op+'_rate_%']
        summaries.append(summary)
        for item in items:
            per_audio.append({k:v for k,v in item.items() if not isinstance(v,(dict,list))})
            per_entity.extend({'condition':name,**e} for e in item['entity_details'])
    pd.DataFrame(summaries).to_csv(output/'summary_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(per_audio).to_csv(output/'per_audio_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(per_entity).to_csv(output/'per_entity_metrics.csv',index=False,encoding='utf-8-sig')
    for filename in ['pruning_audit_summary.csv','paired_bootstrap.csv']:
        if (source/filename).exists():shutil.copyfile(source/filename,output/filename)
    export_components(records,output)
    info={'source_run_dir':str(source),'source_kind':source_kind,'annotation_file':str(annotation_path) if annotation_path else None,
          'model_or_gpu_inference_run':False,'global_region_scoring_audio_count':{n:sum('global_ne_ref_chars' in r for r in rs) for n,rs in records.items()},
          'note':'Original completeness/audit/CI fields were retained where available. Only reporting/scoring components were added; original inference files were not modified.'}
    (output/'report_refresh_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print('REPORT ONLY — no model/audio/GPU inference. Output:',output,flush=True)
    return output
