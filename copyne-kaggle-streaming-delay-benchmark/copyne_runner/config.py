"""Configurable settings for multi-chunk streaming + modular-v2 delay benchmarks."""
import copy
import hashlib
import json
import math
from pathlib import Path


DEFAULT_DELAY_PARAMS = {
    'hold_tokens': 3,
    'stable_updates': 2,
    'acoustic_guard': True,
    'acoustic_guard_tokens': 1,
    'protect_open_prefix': True,
    'open_prefix_max_prefix': 3,
}

DEFAULT_DELAY = {
    'enabled': True,
    **DEFAULT_DELAY_PARAMS,
}

DEFAULT_CONFIG = {
    'checkpoint': '/kaggle/input/datasets/tranphungdinh/pretrain-conformer/copyne_multi_beta1/avg.model',
    'code_root': '/kaggle/input/datasets/tranphungdinh/copyne-main-code/copyne_code',
    'audio_root': '/kaggle/input/datasets/hanlieli/dataaishell/data_aishell',
    'split': 'test_addne',
    'max_samples': None,
    'output_root': '/kaggle/working/copyne_streaming_delay_benchmark',
    'resume_from': None,
    'gpu_ids': 'auto',
    'max_workers': 4,
    'allow_cpu': False,
    'cpu_threads_per_worker': 1,
    'seed': 777,
    'fbank_dither': 0.1,
    'min_ne_length': 2,
    'compute_commit_lag': True,
    'save_decision_trace': False,
    'bootstrap_repeats': 2000,
    # Easy tuning knobs for grid generation:
    'chunk_ms': [200, 300, 500, 1000],
    'include_offline': True,
    'include_immediate': True,
    'include_delay': True,
    'beam_size': 10,
    'copy_threshold': 0.9,
    'delay': copy.deepcopy(DEFAULT_DELAY_PARAMS),
    'delay_profiles': None,
    'experiments': None,
    'baseline': None,
}

EXPERIMENT_ALLOWED_KEYS = {'name', 'mode', 'chunk_ms', 'beam_size', 'copy_threshold', 'delay'}


def _is_int(value):
    return type(value) is int


def _is_bool(value):
    return type(value) is bool


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _validate_name(name, where):
    if not isinstance(name, str) or not name or not all(ch.isalnum() or ch in '_-' for ch in name):
        raise ValueError(f'{where} must be a non-empty alphanumeric/_/- string, got {name!r}')


def _validate_delay_params(params, where='delay', allow_enabled=False):
    if not isinstance(params, dict):
        raise ValueError(f'{where} must be a dict')
    allowed = set(DEFAULT_DELAY_PARAMS.keys()) | ({'enabled'} if allow_enabled else set())
    unknown = set(params.keys()) - allowed
    if unknown:
        raise ValueError(f'Unknown keys in {where}: {sorted(unknown)}')
    if allow_enabled and 'enabled' in params and not _is_bool(params['enabled']):
        raise ValueError(f'{where}.enabled must be a boolean')
    for key in ('acoustic_guard', 'protect_open_prefix'):
        if key in params and not _is_bool(params[key]):
            raise ValueError(f'{where}.{key} must be a boolean')
    for key in ('hold_tokens', 'acoustic_guard_tokens'):
        if key in params and (not _is_int(params[key]) or params[key] < 0):
            raise ValueError(f'{where}.{key} must be an integer >= 0')
    for key in ('stable_updates', 'open_prefix_max_prefix'):
        if key in params and (not _is_int(params[key]) or params[key] < 1):
            raise ValueError(f'{where}.{key} must be an integer >= 1')


def _validate_experiment(exp, where='experiment'):
    if not isinstance(exp, dict):
        raise ValueError(f'{where} must be a dict')
    unknown = set(exp.keys()) - EXPERIMENT_ALLOWED_KEYS
    if unknown:
        raise ValueError(f'Unknown keys in {where}: {sorted(unknown)}')
    _validate_name(exp.get('name'), f'{where}.name')
    mode = exp.get('mode')
    if mode not in ('offline', 'stream'):
        raise ValueError(f"{where}.mode must be 'offline' or 'stream', got {mode!r}")
    chunk_ms = exp.get('chunk_ms')
    if mode == 'offline':
        if chunk_ms is not None:
            raise ValueError(f'{where}.chunk_ms must be None when mode=offline')
    else:
        if not _is_int(chunk_ms) or chunk_ms <= 0:
            raise ValueError(f'{where}.chunk_ms must be a positive integer when mode=stream')
    beam_size = exp.get('beam_size')
    if not _is_int(beam_size) or beam_size < 1:
        raise ValueError(f'{where}.beam_size must be a positive integer')
    copy_threshold = exp.get('copy_threshold')
    if not _is_number(copy_threshold) or not (0.0 <= copy_threshold < 1.0):
        raise ValueError(f'{where}.copy_threshold must satisfy 0 <= copy_threshold < 1')
    _validate_delay_params(exp.get('delay'), f'{where}.delay', allow_enabled=True)
    if mode == 'offline' and exp['delay']['enabled']:
        raise ValueError(f'{where}: delay.enabled must be False when mode=offline')


def _build_grid_experiments(cfg):
    if not (cfg['include_offline'] or cfg['include_immediate'] or cfg['include_delay']):
        raise ValueError('At least one of include_offline, include_immediate, include_delay must be True')
    chunks = cfg['chunk_ms']
    if cfg['include_immediate'] or cfg['include_delay']:
        if not isinstance(chunks, list) or not chunks or any(not _is_int(ms) or ms <= 0 for ms in chunks):
            raise ValueError('chunk_ms must be a non-empty list of positive integers')
        if len(chunks) != len(set(chunks)):
            raise ValueError('chunk_ms entries must be unique')

    experiments = []
    if cfg['include_offline']:
        experiments.append({
            'name': 'OFFLINE_ORIGINAL',
            'mode': 'offline',
            'chunk_ms': None,
            'beam_size': cfg['beam_size'],
            'copy_threshold': cfg['copy_threshold'],
            'delay': {'enabled': False, **copy.deepcopy(cfg['delay'])},
        })

    if cfg['include_immediate']:
        for ms in chunks:
            experiments.append({
                'name': f'STREAM_{ms}MS_IMMEDIATE',
                'mode': 'stream',
                'chunk_ms': ms,
                'beam_size': cfg['beam_size'],
                'copy_threshold': cfg['copy_threshold'],
                'delay': {'enabled': False, **copy.deepcopy(cfg['delay'])},
            })

    if cfg['include_delay']:
        profiles = cfg['delay_profiles']
        if profiles is None:
            for ms in chunks:
                experiments.append({
                    'name': f'STREAM_{ms}MS_DELAY',
                    'mode': 'stream',
                    'chunk_ms': ms,
                    'beam_size': cfg['beam_size'],
                    'copy_threshold': cfg['copy_threshold'],
                    'delay': {'enabled': True, **copy.deepcopy(cfg['delay'])},
                })
        else:
            if not isinstance(profiles, list) or not profiles:
                raise ValueError('delay_profiles must be None or a non-empty list of dicts')
            seen_profiles = set()
            parsed_profiles = []
            for idx, prof in enumerate(profiles):
                if not isinstance(prof, dict):
                    raise ValueError(f'delay_profiles[{idx}] must be a dict')
                pname = prof.get('name')
                _validate_name(pname, f'delay_profiles[{idx}].name')
                if pname in seen_profiles:
                    raise ValueError(f'Duplicate delay_profiles name: {pname}')
                seen_profiles.add(pname)
                overrides = {k: v for k, v in prof.items() if k != 'name'}
                _validate_delay_params(overrides, f'delay_profiles[{idx}]', allow_enabled=False)
                merged_delay = {'enabled': True, **copy.deepcopy(cfg['delay']), **copy.deepcopy(overrides)}
                _validate_delay_params(merged_delay, f'delay_profiles[{idx}]', allow_enabled=True)
                parsed_profiles.append((pname, merged_delay))
            for ms in chunks:
                for pname, merged_delay in parsed_profiles:
                    experiments.append({
                        'name': f'STREAM_{ms}MS_DELAY_{pname}',
                        'mode': 'stream',
                        'chunk_ms': ms,
                        'beam_size': cfg['beam_size'],
                        'copy_threshold': cfg['copy_threshold'],
                        'delay': copy.deepcopy(merged_delay),
                    })
    return experiments


def _build_custom_experiments(raw_experiments, cfg):
    if not isinstance(raw_experiments, list) or not raw_experiments:
        raise ValueError('experiments must be None or a non-empty list of dicts')
    experiments = []
    for idx, item in enumerate(raw_experiments):
        if not isinstance(item, dict):
            raise ValueError(f'experiments[{idx}] must be a dict')
        unknown = set(item.keys()) - EXPERIMENT_ALLOWED_KEYS
        if unknown:
            raise ValueError(f'Unknown keys in experiments[{idx}]: {sorted(unknown)}')
        mode = item.get('mode', 'stream')
        raw_delay = item.get('delay')
        if raw_delay is not None and not isinstance(raw_delay, dict):
            raise ValueError(f'experiments[{idx}].delay must be a dict')
        default_enabled = False if mode == 'offline' else True
        merged_delay = {
            'enabled': default_enabled,
            **copy.deepcopy(cfg['delay']),
            **copy.deepcopy(raw_delay or {}),
        }
        exp = {
            'name': item.get('name'),
            'mode': mode,
            'chunk_ms': item.get('chunk_ms', None),
            'beam_size': item.get('beam_size', cfg['beam_size']),
            'copy_threshold': item.get('copy_threshold', cfg['copy_threshold']),
            'delay': merged_delay,
        }
        _validate_experiment(exp, f'experiments[{idx}]')
        experiments.append(exp)
    return experiments


def load_config(value):
    raw = json.loads(Path(value).read_text(encoding='utf-8')) if isinstance(value, (str, Path)) else copy.deepcopy(value)
    if not isinstance(raw, dict):
        raise ValueError('Config must be a dict or path to a JSON object')
    unknown = set(raw.keys()) - set(DEFAULT_CONFIG.keys())
    if unknown:
        raise ValueError(f'Unknown config fields: {sorted(unknown)}')

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    for key, val in raw.items():
        if key == 'delay':
            if not isinstance(val, dict):
                raise ValueError('delay must be a dict')
            _validate_delay_params(val, 'delay', allow_enabled=False)
            cfg['delay'] = {**copy.deepcopy(DEFAULT_DELAY_PARAMS), **copy.deepcopy(val)}
        else:
            cfg[key] = copy.deepcopy(val)

    _validate_delay_params(cfg['delay'], 'delay', allow_enabled=False)

    if cfg['split'] not in ('test_addne', 'test-ne', 'dev_addne', 'dev-ne'):
        raise ValueError(f"Invalid AISHELL split: {cfg['split']!r}")

    for key in ('allow_cpu', 'compute_commit_lag', 'save_decision_trace',
                'include_offline', 'include_immediate', 'include_delay'):
        if not _is_bool(cfg[key]):
            raise ValueError(f'{key} must be a boolean')

    positive = ['max_workers', 'cpu_threads_per_worker', 'beam_size', 'min_ne_length', 'bootstrap_repeats']
    if cfg['max_samples'] is not None:
        positive.append('max_samples')
    for key in positive:
        if not _is_int(cfg[key]) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')

    if not _is_int(cfg['seed']) or not (0 <= cfg['seed'] < 2**32):
        raise ValueError('seed must be an integer in [0, 2**32)')
    if not _is_number(cfg['copy_threshold']) or not (0.0 <= cfg['copy_threshold'] < 1.0):
        raise ValueError('copy_threshold must satisfy 0 <= copy_threshold < 1')
    if not _is_number(cfg['fbank_dither']) or cfg['fbank_dither'] < 0.0:
        raise ValueError('fbank_dither must be finite and nonnegative')

    if raw.get('experiments') is not None:
        experiments = _build_custom_experiments(raw['experiments'], cfg)
    else:
        experiments = _build_grid_experiments(cfg)

    names = [e['name'] for e in experiments]
    if len(names) != len(set(names)):
        raise ValueError(f'Experiment names must be unique: {names}')
    cfg['experiments'] = experiments

    if cfg['baseline'] is None:
        cfg['baseline'] = names[0]
    elif cfg['baseline'] not in names:
        raise ValueError(f"baseline {cfg['baseline']!r} not found in experiments: {names}")

    return cfg


def effective_experiment(experiment):
    """Canonical experiment identity: drops name and inactive delay knobs."""
    e = copy.deepcopy(experiment)
    e.pop('name', None)
    d = e['delay']
    if not d['enabled']:
        e['delay'] = {'enabled': False}
    else:
        norm = {
            'enabled': True,
            'hold_tokens': d['hold_tokens'],
            'stable_updates': d['stable_updates'],
            'acoustic_guard': d['acoustic_guard'],
            'protect_open_prefix': d['protect_open_prefix'],
        }
        if d['acoustic_guard']:
            norm['acoustic_guard_tokens'] = d['acoustic_guard_tokens']
        if d['protect_open_prefix']:
            norm['open_prefix_max_prefix'] = d['open_prefix_max_prefix']
        e['delay'] = norm
    return e


def experiment_signature(experiment):
    identity = effective_experiment(experiment)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()[:20]


def format_experiments_table(cfg):
    """Return a compact, readable table of all resolved conditions for notebook preview."""
    resolved = cfg if isinstance(cfg.get('experiments'), list) and cfg['experiments'] else load_config(cfg)
    headers = ['condition', 'mode', 'chunk_ms', 'delay', 'hold', 'stable', 'ac_guard', 'open_pfx', 'beam', 'copy_th']
    rows = []
    for e in resolved['experiments']:
        d = e['delay']
        on = d['enabled']
        rows.append([
            e['name'],
            e['mode'],
            '-' if e['chunk_ms'] is None else str(e['chunk_ms']),
            'ON' if on else 'OFF',
            str(d['hold_tokens']) if on else '-',
            str(d['stable_updates']) if on else '-',
            f"ON(-{d['acoustic_guard_tokens']})" if on and d['acoustic_guard'] else ('OFF' if on else '-'),
            f"ON(p{d['open_prefix_max_prefix']})" if on and d['protect_open_prefix'] else ('OFF' if on else '-'),
            str(e['beam_size']),
            f"{e['copy_threshold']:.2f}",
        ])
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = '  '.join('-' * w for w in widths)
    lines = [
        '  '.join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        sep,
        *('  '.join(r[i].ljust(widths[i]) for i, h in enumerate(headers)) for r in rows),
    ]
    return '\n'.join(lines)
