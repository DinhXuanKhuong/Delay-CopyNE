"""User-facing settings. Unknown keys fail to prevent silent ablation mistakes."""
import copy
import json
from pathlib import Path

DEFAULT_EXPERIMENT={
    'name':'TRIAL31','mode':'stream',
    'pruning':{'enabled':True,'top_k':32,'budget_mode':'phonetic','phone_margin':.5,
               'rescue_k':0,'max_prefix':3,'alignment_slack':1,'min_phone_match':1,
               'fallback':'full'},
    'verifier':{'enabled':True,'weight':3.,'margin':-4.},
    'delay':{'enabled':True,'hold_tokens':3,'stable_updates':2,
             'acoustic_guard':True,'acoustic_guard_tokens':1,'protect_open_prefix':True},
    'copy_threshold':.98,
}
DEFAULT_CONFIG={
    'checkpoint':'/kaggle/input/datasets/tranphungdinh/pretrain-conformer/copyne_multi_beta1/avg.model',
    'code_root':'/kaggle/input/datasets/tranphungdinh/copyne-main-code/copyne_code',
    'audio_root':'/kaggle/input/datasets/hanlieli/dataaishell/data_aishell',
    'split':'test_addne','max_samples':None,'output_root':'/kaggle/working/copyne_modular',
    'resume_from':None,'gpu_ids':'auto','max_workers':4,'allow_cpu':False,
    'cpu_threads_per_worker':1,'beam_size':10,'chunk_seconds':2.,'seed':777,
    'ctc_beam_size':5,'ctc_frame_topk':8,'fbank_dither':.1,'min_ne_length':2,
    'compute_commit_lag':True,'save_decision_trace':False,'bootstrap_repeats':2000,
    'audit':{'enabled':True,'scope':'all_beams','save_events':True,
             'save_active_ids':False,'onset_alignment_tolerance':1},
    'experiments':[DEFAULT_EXPERIMENT],
}

def merge(base,update,where='config'):
    out=copy.deepcopy(base)
    for k,v in update.items():
        if k not in out:raise ValueError(f'Unknown key: {where}.{k}')
        out[k]=merge(out[k],v,where+'.'+k) if isinstance(out[k],dict) and isinstance(v,dict) else copy.deepcopy(v)
    return out

def load_config(value):
    raw=json.loads(Path(value).read_text()) if isinstance(value,(str,Path)) else copy.deepcopy(value)
    cfg=merge(DEFAULT_CONFIG,{k:v for k,v in raw.items() if k!='experiments'})
    cfg['experiments']=[merge(DEFAULT_EXPERIMENT,e,'experiment') for e in raw.get('experiments',[DEFAULT_EXPERIMENT])]
    assert all(type(cfg[k]) is bool for k in ['allow_cpu','compute_commit_lag','save_decision_trace'])
    assert all(type(cfg['audit'][k]) is bool for k in ['enabled','save_events','save_active_ids'])
    assert cfg['split'] in ('dev_addne','dev-ne','test_addne','test-ne')
    assert all(type(cfg[k]) is int for k in ['max_workers','cpu_threads_per_worker','beam_size','ctc_beam_size','ctc_frame_topk','seed','bootstrap_repeats','min_ne_length'])
    assert cfg['max_workers']>=1 and cfg['cpu_threads_per_worker']>=1
    assert cfg['max_samples'] is None or cfg['max_samples']>=1
    assert cfg['beam_size']>=1 and cfg['chunk_seconds']>0
    assert cfg['ctc_beam_size']>=1 and cfg['ctc_frame_topk']>=1 and cfg['bootstrap_repeats']>=1
    assert cfg['audit']['scope'] in ('all_beams','best_path')
    assert cfg['audit']['onset_alignment_tolerance']>=0
    names=[]
    for e in cfg['experiments']:
        assert e['name'] and all(ch.isalnum() or ch in '_-' for ch in e['name'])
        assert e['mode'] in ('stream','offline') and 0<=e['copy_threshold']<1
        p,d,v=e['pruning'],e['delay'],e['verifier']
        assert all(type(x['enabled']) is bool for x in [p,d,v])
        assert type(d['acoustic_guard']) is bool and type(d['protect_open_prefix']) is bool
        assert all(type(p[k]) is int for k in ['top_k','rescue_k','max_prefix','alignment_slack','min_phone_match'])
        assert all(type(d[k]) is int for k in ['hold_tokens','stable_updates','acoustic_guard_tokens'])
        assert p['top_k']>=1 and p['rescue_k']>=0 and p['max_prefix']>=1
        assert p['budget_mode'] in ('phonetic','exact') and p['fallback'] in ('full','attention')
        assert p['phone_margin']>=0 and p['alignment_slack']>=0 and p['min_phone_match']>=1
        assert d['hold_tokens']>=0 and d['stable_updates']>=1 and d['acoustic_guard_tokens']>=0
        assert v['weight']>=0
        if p['enabled'] and p['budget_mode']=='exact' and p['fallback']!='attention':
            raise ValueError('exact budget requires fallback=attention: full fallback would exceed K')
        if e['mode']=='offline' and d['enabled']:
            raise ValueError('Set delay.enabled=False for mode=offline; delay has no offline meaning')
        names.append(e['name'])
    assert names and len(names)==len(set(names)), 'Experiment names must be unique'
    return cfg


def effective_experiment(e):
    """Normalize inactive knobs so equivalent experiments share predictions on resume."""
    e=copy.deepcopy(e)
    if not e['pruning']['enabled']:e['pruning']={'enabled':False}
    if not e['verifier']['enabled'] or not e['verifier']['weight']:e['verifier']={'enabled':False}
    if not e['delay']['enabled']:e['delay']={'enabled':False}
    e.pop('name',None)
    return e
