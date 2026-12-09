"""Settings shared by the offline baseline and all streaming conditions."""
import copy
import json
from pathlib import Path


DEFAULT_CONFIG = {
    'checkpoint': '/kaggle/input/datasets/tranphungdinh/pretrain-conformer/copyne_multi_beta1/avg.model',
    'code_root': '/kaggle/input/datasets/tranphungdinh/copyne-main-code/copyne_code',
    'audio_root': '/kaggle/input/datasets/hanlieli/dataaishell/data_aishell',
    'split': 'test_addne',
    'chunk_ms': [200, 300, 500, 1000],
    'max_samples': None,
    'output_root': '/kaggle/working/copyne_streaming_benchmark',
    'resume_from': None,
    'gpu_ids': 'auto',
    'max_workers': 4,
    'allow_cpu': False,
    'cpu_threads_per_worker': 1,
    'beam_size': 10,
    'copy_threshold': 0.9,
    'seed': 777,
    'fbank_dither': 0.1,
    'min_ne_length': 2,
    'compute_commit_lag': True,
    'save_decision_trace': False,
    'bootstrap_repeats': 2000,
}


def load_config(value):
    raw = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    unknown = raw.keys() - DEFAULT_CONFIG.keys()
    if unknown:
        raise ValueError(f'Unknown config fields: {sorted(unknown)}')
    cfg = {**copy.deepcopy(DEFAULT_CONFIG), **raw}
    if cfg['split'] not in ('test_addne', 'test-ne', 'dev_addne', 'dev-ne'):
        raise ValueError('Invalid AISHELL split')
    chunks = cfg['chunk_ms']
    if not isinstance(chunks, list) or not chunks or any(type(ms) is not int or ms <= 0 for ms in chunks):
        raise ValueError('chunk_ms must be a nonempty list of positive integers')
    if len(chunks) != len(set(chunks)):
        raise ValueError('chunk_ms entries must be unique')
    positive = ['max_workers', 'cpu_threads_per_worker', 'beam_size', 'min_ne_length', 'bootstrap_repeats']
    if cfg['max_samples'] is not None:
        positive.append('max_samples')
    for key in positive:
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('allow_cpu', 'compute_commit_lag', 'save_decision_trace'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be a boolean')
    if type(cfg['seed']) is not int or not 0 <= cfg['seed'] < 2**32:
        raise ValueError('seed must be an integer in [0, 2**32)')
    if not 0 <= cfg['copy_threshold'] < 1 or not 0 <= cfg['fbank_dither'] < float('inf'):
        raise ValueError('Expected 0 <= copy_threshold < 1 and finite, nonnegative fbank_dither')
    cfg['experiments'] = [
        {'name': 'OFFLINE_ORIGINAL', 'mode': 'offline', 'chunk_ms': None},
        *({'name': f'STREAM_{ms}MS', 'mode': 'stream', 'chunk_ms': ms} for ms in chunks),
    ]
    return cfg
