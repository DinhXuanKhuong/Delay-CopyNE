import os, json, random, re, math, hashlib, time, gc, unicodedata
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

# Kaggle có thể tự chuyển /kaggle/input/datasets/... thành /kaggle/input/<slug>/...
def resolve_path(path, must_be_dir=False):
    path = Path(path)
    if path.exists() and path.is_dir() == must_be_dir:
        return path.resolve()
    parts = path.parts
    if '/kaggle/input' in str(path):
        # fallback: cùng các thành phần đuôi, chỉ khác mount prefix
        for n in (4, 3, 2):
            suffix = Path(*parts[-n:])
            for candidate in Path('/kaggle/input').glob('**/' + str(suffix)):
                if candidate.exists() and candidate.is_dir() == must_be_dir:
                    print('Fallback path:', path, '->', candidate)
                    return candidate.resolve()
    raise FileNotFoundError(f'Không tìm thấy {path}. Hãy Attach datasets và kiểm tra mount path Kaggle.')

CHECKPOINT = resolve_path(CHECKPOINT, must_be_dir=False)
CODE_ROOT  = resolve_path(CODE_ROOT, must_be_dir=True)
AISHELL_ROOT = resolve_path(AISHELL_ROOT, must_be_dir=True)
# Nếu CODE_ROOT chứa một thư mục con code thực sự:
if not (CODE_ROOT / 'wenet' / 'transformer' / 'asr_model.py').exists():
    matches = list(CODE_ROOT.rglob('wenet/transformer/asr_model.py'))
    assert len(matches) == 1, f'Không xác định được code root: {matches[:5]}'
    CODE_ROOT = matches[0].parents[2]
assert (CODE_ROOT / 'utils' / 'process.py').exists()

DATA_META = CODE_ROOT / 'data_to_upload' / 'aishell_dataset' / (TEST_SPLIT + '.json')
DICT_FILE = CODE_ROOT / 'data_to_upload' / 'aishell_vocab' / ('dev_ne.vocab' if TEST_SPLIT.startswith('dev') else 'test_ne.vocab')
CONFIG_FILE = CODE_ROOT / 'conf' / 'copyne-conformer.yaml'
CMVN_FILE = CODE_ROOT / 'data_to_upload' / 'aishell1_global_cmvn_mel80'
for name, path in [('evaluation annotations', DATA_META), ('NE dict', DICT_FILE),
                    ('config', CONFIG_FILE), ('CMVN', CMVN_FILE)]:
    assert path.is_file(), f'Missing {name}: {path}'

with DATA_META.open(encoding='utf-8') as f:
    rows = [json.loads(line) for line in f if line.strip()]
assert rows and len({x['key'] for x in rows}) == len(rows)
if MAX_SAMPLES is not None:
    assert MAX_SAMPLES >= 1
    rng_select = random.Random(2026)
    indices = sorted(rng_select.sample(range(len(rows)), k=min(len(rows), MAX_SAMPLES)))
    rows = [rows[i] for i in indices]
print('Checkpoint:', CHECKPOINT)
print('Source:', CODE_ROOT)
print('AISHELL:', AISHELL_ROOT)
print('Split:', TEST_SPLIT, ' | N =', len(rows))
