"""Unit tests for copyne-kaggle-streaming-delay-benchmark (no torch/pypinyin/jieba required)."""
import ast
import itertools
import json
from pathlib import Path
import tempfile
import time
import types
import unittest
import numpy as np
import pandas as pd

from copyne_runner.chunking import arrivals, frames_at
from copyne_runner.config import (
    DEFAULT_CONFIG,
    effective_experiment,
    experiment_signature,
    format_experiments_table,
    load_config,
)
from copyne_runner.delay import (
    PhoneticLexicon,
    apply_delay_policy,
    avoid_split,
    commit_cut,
    count_revised_tokens,
    protect_open_entity_prefix,
)
from copyne_runner.report import export_report


ROOT = Path(__file__).resolve().parent.parent


def stub_phones(text):
    """Deterministic character-level syllable stub for offline testing without pypinyin."""
    return tuple(frozenset([ch.lower()]) for ch in text if not ch.isspace())


class TestConfig(unittest.TestCase):
    def test_all_presets_load(self):
        preset_dir = ROOT / 'configs'
        presets = sorted(preset_dir.glob('*.json'))
        self.assertEqual(
            [p.name for p in presets],
            ['benchmark_delay.json', 'delay_only_chunks.json', 'delay_sweep.json', 'quick_smoke.json'],
        )
        for preset in presets:
            cfg = load_config(preset)
            self.assertTrue(cfg['experiments'])
            self.assertIn(cfg['baseline'], [e['name'] for e in cfg['experiments']])
            table = format_experiments_table(cfg)
            self.assertIn(cfg['experiments'][0]['name'], table)

    def test_default_grid_conditions(self):
        cfg = load_config({})
        names = [e['name'] for e in cfg['experiments']]
        self.assertEqual(
            names,
            [
                'OFFLINE_ORIGINAL',
                'STREAM_200MS_IMMEDIATE',
                'STREAM_300MS_IMMEDIATE',
                'STREAM_500MS_IMMEDIATE',
                'STREAM_1000MS_IMMEDIATE',
                'STREAM_200MS_DELAY',
                'STREAM_300MS_DELAY',
                'STREAM_500MS_DELAY',
                'STREAM_1000MS_DELAY',
            ],
        )
        self.assertEqual(cfg['baseline'], 'OFFLINE_ORIGINAL')

    def test_delay_profiles_inheritance(self):
        cfg = load_config({
            'chunk_ms': [300, 500],
            'include_offline': False,
            'include_immediate': False,
            'include_delay': True,
            'delay': {'hold_tokens': 3, 'stable_updates': 2, 'acoustic_guard': True, 'acoustic_guard_tokens': 1},
            'delay_profiles': [
                {'name': 'FAST', 'hold_tokens': 1},
                {'name': 'NOGUARD', 'acoustic_guard': False},
            ],
        })
        by_name = {e['name']: e for e in cfg['experiments']}
        self.assertEqual(
            list(by_name.keys()),
            ['STREAM_300MS_DELAY_FAST', 'STREAM_300MS_DELAY_NOGUARD', 'STREAM_500MS_DELAY_FAST', 'STREAM_500MS_DELAY_NOGUARD'],
        )
        self.assertEqual(by_name['STREAM_300MS_DELAY_FAST']['delay']['hold_tokens'], 1)
        self.assertEqual(by_name['STREAM_300MS_DELAY_FAST']['delay']['stable_updates'], 2)
        self.assertTrue(by_name['STREAM_300MS_DELAY_FAST']['delay']['acoustic_guard'])
        self.assertFalse(by_name['STREAM_500MS_DELAY_NOGUARD']['delay']['acoustic_guard'])
        self.assertEqual(by_name['STREAM_500MS_DELAY_NOGUARD']['delay']['hold_tokens'], 3)

    def test_custom_experiments_and_validation(self):
        cfg = load_config({
            'experiments': [
                {'name': 'OFF', 'mode': 'offline', 'chunk_ms': None, 'delay': {'enabled': False}},
                {'name': 'S400', 'mode': 'stream', 'chunk_ms': 400, 'beam_size': 6, 'copy_threshold': 0.95,
                 'delay': {'enabled': True, 'hold_tokens': 2}},
            ],
            'baseline': 'OFF',
        })
        self.assertEqual(len(cfg['experiments']), 2)
        self.assertEqual(cfg['experiments'][1]['beam_size'], 6)
        self.assertEqual(cfg['experiments'][1]['delay']['hold_tokens'], 2)
        self.assertEqual(cfg['experiments'][1]['delay']['stable_updates'], DEFAULT_CONFIG['delay']['stable_updates'])

        invalid_cases = [
            {'unknown_key': 1},
            {'delay': {'unknown_delay_key': 1}},
            {'chunk_ms': [300, 300]},
            {'chunk_ms': [True]},
            {'beam_size': True},
            {'copy_threshold': 1.0},
            {'include_offline': False, 'include_immediate': False, 'include_delay': False},
            {'baseline': 'DOES_NOT_EXIST'},
            {'experiments': [{'name': 'BAD', 'mode': 'offline', 'chunk_ms': None, 'delay': {'enabled': True}}]},
            {'experiments': [{'name': 'BAD', 'mode': 'offline', 'chunk_ms': 200, 'delay': {'enabled': False}}]},
            {'experiments': [{'name': 'BAD', 'mode': 'stream', 'chunk_ms': None}]},
            {'experiments': [
                {'name': 'DUP', 'mode': 'stream', 'chunk_ms': 200},
                {'name': 'DUP', 'mode': 'stream', 'chunk_ms': 300},
            ]},
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    load_config(bad)

    def test_effective_experiment_signature_normalization(self):
        e1 = {
            'name': 'IMM_A',
            'mode': 'stream',
            'chunk_ms': 500,
            'beam_size': 10,
            'copy_threshold': 0.9,
            'delay': {'enabled': False, 'hold_tokens': 2, 'stable_updates': 2,
                      'acoustic_guard': True, 'acoustic_guard_tokens': 1,
                      'protect_open_prefix': True, 'open_prefix_max_prefix': 3},
        }
        e2 = {
            'name': 'IMM_B',
            'mode': 'stream',
            'chunk_ms': 500,
            'beam_size': 10,
            'copy_threshold': 0.9,
            'delay': {'enabled': False, 'hold_tokens': 9, 'stable_updates': 5,
                      'acoustic_guard': False, 'acoustic_guard_tokens': 4,
                      'protect_open_prefix': False, 'open_prefix_max_prefix': 7},
        }
        self.assertEqual(effective_experiment(e1), effective_experiment(e2))
        self.assertEqual(experiment_signature(e1), experiment_signature(e2))

        d1 = {
            **e1,
            'name': 'D1',
            'delay': {'enabled': True, 'hold_tokens': 3, 'stable_updates': 2,
                      'acoustic_guard': False, 'acoustic_guard_tokens': 1,
                      'protect_open_prefix': False, 'open_prefix_max_prefix': 3},
        }
        d2 = {
            **e1,
            'name': 'D2',
            'delay': {'enabled': True, 'hold_tokens': 3, 'stable_updates': 2,
                      'acoustic_guard': False, 'acoustic_guard_tokens': 9,
                      'protect_open_prefix': False, 'open_prefix_max_prefix': 8},
        }
        self.assertEqual(experiment_signature(d1), experiment_signature(d2))


class TestChunking(unittest.TestCase):
    def test_partial_final_chunk_and_zero_new_frames_edge_case(self):
        # 16 kHz, frame_length=400 (25ms), frame_shift=160 (10ms)
        pts = list(arrivals(16020, 16000, 400, 160, 1000))
        self.assertEqual(pts, [(16000, 98), (16020, 98)])
        self.assertEqual(frames_at(16020, 400, 160), 98)

        pts_off = list(arrivals(16020, 16000, 400, 160, None))
        self.assertEqual(pts_off, [(16020, 98)])


class TestDelayPolicy(unittest.TestCase):
    def test_commit_cut_stability_holdback_and_copy_span(self):
        # Chunk 1: first time seeing [1,2,3,4,5], all ages become 1 < stable_updates(2) -> cut=0
        cut, ages = commit_cut([1, 2, 3, 4, 5], [], [], [], hold_tokens=2, stable_updates=2)
        self.assertEqual(cut, 0)
        self.assertEqual(ages, [1, 1, 1, 1, 1])

        # Chunk 2: prefix [1,2,3,4] stable (age 2), hold_tokens=2 on len 6 -> cut=4,
        # but a copy span [3, 5) straddles 4 -> pulled back to 3.
        path = [{'start': 3, 'end': 5, 'copy_id': 7, 'token_id': None}]
        cut, ages = commit_cut([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5], ages, path, hold_tokens=2, stable_updates=2)
        self.assertEqual(cut, 3)
        self.assertEqual(ages, [2, 2, 2, 2, 2, 1])

    def test_open_prefix_and_avoid_split(self):
        # Entity "ABCD" in lexicon; tentative suffix "AB" starting at index 1 should protect index 1.
        lexicon = PhoneticLexicon(['ABCD', 'XYZ'], max_prefix=3, phone_fn=stub_phones)
        render = {1: 'Z', 2: 'A', 3: 'B'}
        ids = [1, 2, 3]
        cut = protect_open_entity_prefix(ids, cut=3, already_committed=0, render_symbols=render, lexicon=lexicon)
        self.assertEqual(cut, 1)

        # If a copy span covers [0, 2) and open-prefix pulled cut to 1, avoid_split pulls it back to 0.
        path = [{'start': 0, 'end': 2, 'copy_id': 0, 'token_id': None}]
        self.assertEqual(avoid_split(cut, path, committed=0), 0)

    def test_apply_delay_policy_full_sequence(self):
        lexicon = PhoneticLexicon(['BCDE'], max_prefix=3, phone_fn=stub_phones)
        render = {1: 'A', 2: 'B', 3: 'C', 4: 'X'}
        delay_cfg = {
            'enabled': True,
            'hold_tokens': 1,
            'stable_updates': 2,
            'acoustic_guard': True,
            'acoustic_guard_tokens': 1,
            'protect_open_prefix': True,
            'open_prefix_max_prefix': 3,
        }
        # Stable prefix [1,2,3], hold_tokens=1 on len 4 -> 3; acoustic_guard(4-1=3) -> 3;
        # suffix starting at 1 is "BCX" (not prefix of BCDE), so cut stays 3;
        # suffix starting at 1 when ids=[1,2,3] is "BC" (prefix of BCDE), so cut pulled to 1!
        cut, _ = apply_delay_policy(
            ids=[1, 2, 3],
            previous=[1, 2, 3],
            ages=[1, 1, 1],
            path=[],
            committed_len=0,
            delay_cfg=delay_cfg,
            final=False,
            guard_count=4,
            render_symbols=render,
            lexicon=lexicon,
        )
        self.assertEqual(cut, 1)

        # Immediate mode commits all immediately.
        imm_cut, _ = apply_delay_policy(
            ids=[1, 2, 3],
            previous=[],
            ages=[],
            path=[],
            committed_len=0,
            delay_cfg={**delay_cfg, 'enabled': False},
            final=False,
        )
        self.assertEqual(imm_cut, 3)

        # Final chunk flushes all.
        fin_cut, _ = apply_delay_policy(
            ids=[1, 2, 3],
            previous=[1, 2, 3],
            ages=[1, 1, 1],
            path=[],
            committed_len=1,
            delay_cfg=delay_cfg,
            final=True,
        )
        self.assertEqual(fin_cut, 3)

    def test_count_revised_tokens(self):
        self.assertEqual(count_revised_tokens([1, 2, 3], []), 0)
        self.assertEqual(count_revised_tokens([1, 2, 3, 4], [1, 2, 3]), 0)
        self.assertEqual(count_revised_tokens([1, 2, 9, 4], [1, 2, 3, 5]), 2)


class _FakeTensor:
    """Minimal tensor stub supporting slicing, copy_, argmax, tolist, unsqueeze, new_full."""

    def __init__(self, arr):
        self.arr = np.asarray(arr)

    @property
    def shape(self):
        return self.arr.shape

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, item):
        return _FakeTensor(self.arr[item])

    def __setitem__(self, key, value):
        self.arr[key] = value

    def copy_(self, other, non_blocking=False):
        self.arr[...] = other.arr
        return self

    def unsqueeze(self, dim):
        return _FakeTensor(np.expand_dims(self.arr, axis=dim))

    def to(self, device, non_blocking=False):
        return self

    def clone(self):
        return _FakeTensor(self.arr.copy())

    def argmax(self, dim):
        return _FakeTensor(self.arr.argmax(axis=dim))

    def cpu(self):
        return self

    def tolist(self):
        return self.arr.tolist()

    def new_full(self, shape, fill_value, dtype=None):
        return _FakeTensor(np.full(shape, fill_value))


class TestDriverSimulation(unittest.TestCase):
    def _load_driver_namespace(self, decode_outputs, ctc_greedy_seq):
        driver_src = (ROOT / 'copyne_runner/runtime/driver.py').read_text(encoding='utf-8')
        fake_torch = types.SimpleNamespace(
            inference_mode=lambda: (lambda fn: fn),
            int32='int32',
            empty_like=lambda x, device=None: _FakeTensor(np.zeros_like(x.arr)),
            cuda=types.SimpleNamespace(synchronize=lambda dev: None),
        )
        call_idx = {'i': 0}

        class FakeCTC:
            def log_softmax(self, enc):
                # Build fake logits (1, T, V=5) matching ctc_greedy_seq[call_idx]
                seq = ctc_greedy_seq[min(call_idx['i'], len(ctc_greedy_seq) - 1)]
                logits = np.full((1, len(seq), 5), -10.0, dtype=np.float32)
                for t, tok in enumerate(seq):
                    logits[0, t, tok] = 0.0
                return _FakeTensor(logits)

        fake_model = types.SimpleNamespace(
            encoder=types.SimpleNamespace(embed=types.SimpleNamespace(right_context=6)),
            ctc=FakeCTC(),
            eos=4,
            blank_id=0,
            _forward_encoder=lambda speech, lengths, **kw: (speech, lengths),
        )

        def fake_decode_native(enc, enc_mask, committed, beam_size=None, copy_threshold=None):
            ids, path = decode_outputs[call_idx['i']]
            call_idx['i'] += 1
            self.assertEqual(ids[:len(committed)], committed)
            return ids, path

        ns = {
            'torch': fake_torch,
            'DEVICE': types.SimpleNamespace(type='cpu'),
            'FRAME_LENGTH': 25.0,
            'FRAME_SHIFT': 10.0,
            'SAVE_DECISION_TRACE': True,
            'model': fake_model,
            'full_pool': ['ABCD'],
            'render_symbols': {1: 'A', 2: 'B', 3: 'C', 5: 'D'},
            'arrivals': arrivals,
            'frames_at': frames_at,
            'PhoneticLexicon': lambda pool, max_prefix=3: PhoneticLexicon(pool, max_prefix=max_prefix, phone_fn=stub_phones),
            'apply_delay_policy': apply_delay_policy,
            'count_revised_tokens': count_revised_tokens,
            'decode_native': fake_decode_native,
            'itertools': itertools,
            'time': time,
        }
        exec(compile(driver_src, 'driver.py', 'exec'), ns)
        return ns

    def test_delay_flushes_on_zero_new_frame_final_chunk_and_no_double_copy(self):
        # 16020 samples @ 16kHz with 500ms chunks -> arrivals:
        # chunk 0: 8000 samples -> 48 frames (decoded)
        # chunk 1: 16000 samples -> 98 frames (decoded)
        # chunk 2 (final): 16020 samples -> 98 frames (NO new frames -> flush!)
        features = _FakeTensor(np.zeros((98, 80), dtype=np.float32))
        decode_outputs = [
            # Chunk 0: tentative [1, 2, 3] with copy [1, 3)
            ([1, 2, 3], [
                {'start': 0, 'end': 1, 'copy_id': None, 'token_id': 1},
                {'start': 1, 'end': 3, 'copy_id': 0, 'token_id': None},
            ]),
            # Chunk 1: revised token 2->5, hypothesis [1, 2, 5] with copy [1, 3)
            ([1, 2, 5], [
                {'start': 0, 'end': 1, 'copy_id': None, 'token_id': 1},
                {'start': 1, 'end': 3, 'copy_id': 0, 'token_id': None},
            ]),
        ]
        # CTC greedy has 3 non-blank tokens
        ctc_seq = [[0, 1, 0, 2, 0, 3], [0, 1, 0, 2, 0, 3]]
        ns = self._load_driver_namespace(decode_outputs, ctc_seq)
        exp = {
            'name': 'STREAM_500MS_DELAY',
            'mode': 'stream',
            'chunk_ms': 500,
            'beam_size': 10,
            'copy_threshold': 0.9,
            'delay': {
                'enabled': True,
                'hold_tokens': 2,
                'stable_updates': 2,
                'acoustic_guard': True,
                'acoustic_guard_tokens': 1,
                'protect_open_prefix': False,
                'open_prefix_max_prefix': 3,
            },
        }
        result, trace = ns['evaluate_audio'](features, 16020, 16000, exp)
        self.assertEqual(result['prediction'], 'ABD')
        self.assertEqual(result['n_chunks'], 3)
        self.assertEqual(result['n_decodes'], 2)
        self.assertEqual(result['revised_tokens'], 1)
        # Copy event [1, 3) must be recorded ONCE (at final flush), never double-counted.
        self.assertEqual(result['copy_events'], [{'start': 1, 'end': 3, 'copy_id': 0}])
        # Chunk 1 commits token 0 at t=1.0s; chunk 2 (final flush) commits tokens [1, 3) at t=16020/16000.
        self.assertEqual(len(result['commits']), 2)
        self.assertEqual(result['commits'][0], {'received_s': 1.0, 'start': 0, 'end': 1})
        self.assertEqual(result['commits'][1], {'received_s': 16020 / 16000, 'start': 1, 'end': 3})
        self.assertEqual(trace['chunks'][-1]['committed'], 'ABD')
        self.assertEqual(trace['chunks'][-1]['tentative'], '')


class TestReport(unittest.TestCase):
    def test_export_report_and_paired_delay_vs_immediate(self):
        cfg = load_config({
            'chunk_ms': [500],
            'include_offline': True,
            'include_immediate': True,
            'include_delay': True,
            'bootstrap_repeats': 50,
            'seed': 123,
        })
        rows = [
            {'key': 'utt1', 'txt': '北京天安门', '_ne': [{'type': 'LOC', 'start': 0, 'end': 1, 'text': '北京'}]},
            {'key': 'utt2', 'txt': '上海浦东', '_ne': [{'type': 'LOC', 'start': 0, 'end': 1, 'text': '上海'}]},
        ]

        def make_rec(key, ref, pred, char_err, ne_err, elapsed, lag_vals, revised, exp):
            return {
                'key': key,
                'reference': ref,
                'prediction': pred,
                'mode': exp['mode'],
                'chunk_ms': exp['chunk_ms'],
                'delay_enabled': exp['delay']['enabled'],
                'beam_size': exp['beam_size'],
                'copy_threshold': exp['copy_threshold'],
                'elapsed_s': elapsed,
                'duration_s': 2.0,
                'copy_events': [],
                'char_token_map': list(range(len(pred))),
                'n_chunks': 1 if exp['mode'] == 'offline' else 4,
                'n_decodes': 1 if exp['mode'] == 'offline' else 4,
                'commits': [],
                'decision_count': len(pred),
                'active_ne_sum': 10 * len(pred),
                'fallback_count': 0,
                'reentries': 0,
                'revised_tokens': revised,
                'cache_enabled': False,
                'ctc_verifier_checked': 0,
                'ctc_verifier_penalized': 0,
                'ctc_verifier_unknown': 0,
                'char_S': char_err,
                'char_D': 0,
                'char_I': 0,
                'char_ref': len(ref),
                'char_err': char_err,
                'word_S': char_err,
                'word_D': 0,
                'word_I': 0,
                'word_ref': 2,
                'word_err': char_err,
                'ne_S': ne_err,
                'ne_D': 0,
                'ne_I': 0,
                'ne_err': ne_err,
                'ne_ref_chars': 2,
                'ne_ref_mentions': 1,
                'ne_exact_mentions': int(ne_err == 0),
                'sent_err': int(char_err > 0),
                'distractor_mentions': 0,
                'has_spurious_mention': 0,
                'global_ne_S': ne_err,
                'global_ne_D': 0,
                'global_ne_I': 0,
                'global_non_ne_S': max(0, char_err - ne_err),
                'global_non_ne_D': 0,
                'global_non_ne_I': 0,
                'global_ne_ref_chars': 2,
                'global_non_ne_ref_chars': len(ref) - 2,
                'entity_details': [{
                    'key': key, 'type': 'LOC', 'mention_index': 0, 'start': 0, 'end': 1,
                    'gold_entity': ref[:2], 'projected_entity': pred[:2],
                    'ne_S': ne_err, 'ne_D': 0, 'ne_I': 0, 'ne_errors': ne_err,
                    'ne_chars': 2, 'ne_exact': ne_err == 0,
                }],
                'dictionary_gt_mentions': 1,
                'all_gt_mentions': 1,
                'union_candidate_hits': 1,
                'copy_event_count': 0,
                'copied_NE_absent_ref': 0,
                'dictionary_size': 10,
                'commit_lags_s': lag_vals,
                'oracle_alignment_available': True,
            }

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            for exp in cfg['experiments']:
                sig = experiment_signature(exp)
                rec_dir = run_dir / 'records' / sig
                rec_dir.mkdir(parents=True, exist_ok=True)
                for row in rows:
                    if exp['mode'] == 'offline':
                        rec = make_rec(row['key'], row['txt'], row['txt'], 0, 0, 0.2, [1.5, 1.0], 0, exp)
                    elif not exp['delay']['enabled']:
                        rec = make_rec(row['key'], row['txt'], '错' + row['txt'][1:], 1, 1, 0.4, [0.2, 0.3], 0, exp)
                    else:
                        rec = make_rec(row['key'], row['txt'], row['txt'], 0, 0, 0.45, [0.7, 0.8], 2, exp)
                    (rec_dir / f"{row['key']}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding='utf-8')

            summary_path = export_report(cfg, run_dir, rows)
            self.assertTrue(summary_path.is_file())
            summary = pd.read_csv(summary_path)
            self.assertEqual(list(summary['condition']), ['OFFLINE_ORIGINAL', 'STREAM_500MS_IMMEDIATE', 'STREAM_500MS_DELAY'])
            self.assertEqual(list(summary['delay_enabled']), [False, False, True])
            self.assertTrue(pd.isna(summary.loc[1, 'delay_hold_tokens']))
            self.assertEqual(summary.loc[2, 'delay_hold_tokens'], 3)
            self.assertEqual(summary.loc[2, 'mean_revised_tokens'], 2.0)

            pdi = pd.read_csv(run_dir / 'paired_delay_vs_immediate.csv')
            self.assertEqual(len(pdi), 3)  # CER, WER, NE_CER
            self.assertTrue((pdi['chunk_ms'] == 500).all())
            self.assertTrue((pdi['delta_pp'] < 0).all())  # Delay improved over immediate
            self.assertTrue((pdi['delta_commit_lag_mean_s'] > 0).all())

            pb = pd.read_csv(run_dir / 'paired_bootstrap.csv')
            self.assertTrue(len(pb) > 0)
            self.assertTrue((run_dir / 'completion_status.json').is_file())
            self.assertTrue((run_dir / 'summary_metrics.txt').is_file())


class TestNotebookValidity(unittest.TestCase):
    def test_notebook_json_and_python_cells(self):
        nb_path = ROOT / 'copyne-kaggle-streaming-delay.ipynb'
        nb = json.loads(nb_path.read_text(encoding='utf-8'))
        self.assertEqual(nb['nbformat'], 4)
        code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
        self.assertGreaterEqual(len(code_cells), 3)
        for idx, cell in enumerate(code_cells):
            src = ''.join(cell['source'])
            ast.parse(src, filename=f'cell_{idx}')


if __name__ == '__main__':
    unittest.main()
