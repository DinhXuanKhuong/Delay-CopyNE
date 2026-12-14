"""One checkpoint and context dictionary per isolated GPU worker."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
from .config import experiment_signature
from .delay import PhoneticLexicon, apply_delay_policy, count_revised_tokens


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


class Session:
    def __init__(self, cfg, run_dir, keys):
        import torch
        from .chunking import arrivals, frames_at

        self.cfg = cfg
        self.run_dir = Path(run_dir)
        ns = {
            '__name__': 'copyne_worker_runtime',
            'Path': Path,
            'sys': sys,
            'itertools': itertools,
            'arrivals': arrivals,
            'frames_at': frames_at,
            'PhoneticLexicon': PhoneticLexicon,
            'apply_delay_policy': apply_delay_policy,
            'count_revised_tokens': count_revised_tokens,
            'CHECKPOINT': cfg['checkpoint'],
            'CODE_ROOT': cfg['code_root'],
            'AISHELL_ROOT': cfg['audio_root'],
            'TEST_SPLIT': cfg['split'],
            'MAX_SAMPLES': cfg['max_samples'],
            'MIN_NE_LENGTH': cfg['min_ne_length'],
            'CPU_THREADS_PER_WORKER': cfg['cpu_threads_per_worker'],
            'RANDOM_SEED': cfg['seed'],
            'FBANK_DITHER': cfg['fbank_dither'],
            'BEAM_SIZE': cfg['beam_size'],
            'COPY_THRESHOLD': cfg['copy_threshold'],
            'SAVE_DECISION_TRACE': cfg['save_decision_trace'],
        }
        torch.set_num_interop_threads(1)
        assigned = set(keys)
        runtime = Path(__file__).parent / 'runtime'
        for name in ('metadata', 'pool', 'load', 'features', 'engine', 'driver', 'metrics', 'align', 'lag'):
            path = runtime / f'{name}.py'
            exec(compile(path.read_text(encoding='utf-8'), str(path), 'exec'), ns)
            if name == 'metadata':
                ns['rows'] = [row for row in ns['rows'] if row['key'] in assigned]
        self.ns = ns
        self.rows = {row['key']: row for row in ns['rows']}
        assert set(self.rows) == assigned
        self.device_name = torch.cuda.get_device_name(ns['DEVICE']) if ns['DEVICE'].type == 'cuda' else 'cpu'
        atomic_json(self.run_dir / 'dictionary.json', ns['pool_index'])

    def run_audio(self, key, experiments):
        ns = self.ns
        row = self.rows[key]
        audio = None
        pending = []
        stem = hashlib.sha256(key.encode()).hexdigest()[:24]
        for experiment in experiments:
            signature = experiment_signature(experiment)
            dest = self.run_dir / 'records' / signature / f'{stem}.json'
            if dest.exists():
                continue
            if audio is None:
                audio = ns['get_audio_features'](row['_wav'])
            prediction, trace = ns['evaluate_audio'](*audio, experiment)
            raw_path = self.run_dir / 'raw_predictions' / signature / f'{stem}.json'
            atomic_json(raw_path, {'key': key, **prediction})
            if self.cfg['save_decision_trace']:
                trace_path = self.run_dir / 'traces' / signature / f'{stem}.json.gz'
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = trace_path.with_suffix('.tmp')
                with gzip.open(tmp, 'wt', encoding='utf-8') as file:
                    json.dump(trace, file, ensure_ascii=False)
                tmp.replace(trace_path)
                prediction['trace_file'] = str(trace_path.relative_to(self.run_dir))
            pending.append((experiment, dest, prediction))

        if not pending:
            return
        # References enter scoring only after newly requested predictions are written.
        records = [self.score(row, experiment, prediction) for experiment, _, prediction in pending]
        alignment = None
        if self.cfg['compute_commit_lag']:
            alignment = ns['score_commit_lag'](row, audio[0], records)
        for (_, dest, _), record in zip(pending, records):
            record['oracle_alignment_available'] = alignment is not None
            atomic_json(dest, record)

    def score(self, row, experiment, prediction):
        ns = self.ns
        counts, details = ns['score_utterance'](row, prediction['prediction'], ns['full_pool'])
        eligible = sum(entity['text'] in ns['pool_index'] for entity in row['_ne'])
        copies = prediction['copy_events']
        reference_text = ns['norm_text'](row['txt'])
        return {
            'key': row['key'],
            'reference': row['txt'],
            'mode': experiment['mode'],
            'chunk_ms': experiment['chunk_ms'],
            'delay_enabled': experiment['delay']['enabled'],
            'beam_size': experiment['beam_size'],
            'copy_threshold': experiment['copy_threshold'],
            **prediction,
            **counts,
            'entity_details': details,
            'dictionary_gt_mentions': eligible,
            'all_gt_mentions': len(row['_ne']),
            'union_candidate_hits': eligible if prediction['decision_count'] else 0,
            'copy_event_count': len(copies),
            'copied_NE_absent_ref': sum(
                ns['norm_text'](ns['full_pool'][action['copy_id']]) not in reference_text for action in copies
            ),
            'dictionary_size': len(ns['full_pool']),
            'device_name': self.device_name,
            'worker_pid': os.getpid(),
        }
