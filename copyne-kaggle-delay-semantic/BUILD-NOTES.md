# Validation record — 2026-11-26

- Isolated CPU test environment in `/tmp`, no changes to the user's Python environment.
- Python 3.12.15, PyTorch 2.15.0+cpu, Transformers 4.57.6, pytest 9.2.0.
- 53 tests passed with the optional upstream CopyNE beam/copy integration enabled. Standalone suite: 50 pass + 3 optional source tests skipped.
- Qwen integration test uses a tiny randomly initialized Qwen3Model and local tokenizer; it validates batching, last-token pooling, padding independence and normalized vectors. It does not validate the pretrained 0.6B retrieval quality.
- Upstream ASRModel source: https://github.com/zsLin177/CopyNE/blob/main/wenet/transformer/asr_model.py
- SHA256 of upstream source used in the integration test: `152cdf3b2b1e405af1d37ac96dc122112e78380ee6b4a6c4e9678af488f34ce7`.
- The source integration extracts author beam/copy methods; acoustic/decoder scores are synthetic. The native model architecture and real checkpoint are validated only when loading the attached Kaggle source/checkpoint.
- Scheduler tests simulate four visible GPU IDs and verify process environment isolation and disjoint audio shards. No GPU workload was executed locally.
- Parsed every Python file and notebook code cell; validated all six JSON presets. Ruff F checks passed for ordinary Python modules/tools/tests. Runtime fragments intentionally share a per-worker namespace to preserve the v2 model adapter.
- One dependency deprecation warning from jieba's use of `pkg_resources`; requirements include compatible setuptools `<81`.
- No local CopyNE/Qwen pretrained weights or Kaggle L4 devices were available. CER, NE-CER, peak GPU memory and throughput remain unmeasured. Start with the notebook smoke preset.
- New code does not include binary wheels or model weights. Build a new wheelhouse on the target Kaggle Python/CUDA image before offline use.

## Threshold extension

Added opt-in absolute cosine threshold and hybrid threshold/top-K modes. Existing presets retain top_k behavior. Tests cover inclusive T, exact top-K cap, strict empty shortlist with null-only context, explicit minimum backfill and its cap, refresh on small dictionaries, re-entry, invalid/non-finite thresholds, and the author beam builder with a zero-row entity token tensor. No real pretrained threshold calibration or GPU accuracy benchmark was performed.

Added optional max_k cap. min_k=max_k=300 gives a fixed budget of min(300,N) after warmup; hybrid applies T on top without backfilling unless min_keep is explicitly set. Five additional tests check fixed/capped budgets and invalid caps.

## 2.0.1 — Empty shortlist regression fix

The Kaggle traceback exposed a gap in earlier coverage: the synthetic decoder accepted null-only context but native ContextualTransformerDecoder.copy_forward=True calls max() over zero real entities. The adapter now calls the native vocabulary branch with copy_forward=False only for an empty context token tensor. Nonempty context is unchanged; threshold/min_keep remain unchanged.

Added two standalone cases for the exact failing reduction and two optional native decoder + SimpleAttention cases (concat on/off). These reproduce the original exception, verify the patched result equals native non-copy log probabilities and caches, preserve forced commits/hook cleanup, and compare the nonempty copy branch unchanged. Current total: 42 passing CPU cases with all optional source tests enabled. This is not a real checkpoint/GPU evaluation.

Dependencies/requirements are unchanged, so the existing working wheelhouse remains usable. Runtime manifest hash changes; restart with new code and resume_from=None instead of mixing old records.

Native decoder source SHA256: `b9bbdc62b01a61a1e661c12096bce3a44d81e41969cb41143664b69589c8e11f`.

Native contextual_encoder source SHA256: `34dafc0518d792efc9f0b55c5705313097dc380ed56b3cbf871273f49c812efd`.

## 2.1.0 — GT audit and independent delay toggle

Removed the config restriction that semantic requires delay. The existing immediate-commit branch is now selectable with semantic ON; tests assert every hypothesis is committed per chunk and holdback/stability/acoustic/open-prefix delay guards are not called. Existing delay-ON behavior, causal committed-only retrieval and the 2.0.1 null-only fix remain.

GT audits now provide chunk/reduced/refresh/pruning-refresh scopes, raw counters, micro rates, any-loss audio/utterance-entity statistics, OOD separation, repeated-mention deduplication, per-entity exclusion/re-entry and streamed flat event CSV. Tests verify denominators, no-GT N/A, full warmup exclusion, null-only loss, and paired matched-delay report output. Added a post-hoc tool to re-audit old completed records without inference or modifying source files.

New smoke/full 2x2 presets use hybrid T=0.8, fixed K=300 and min_keep=0. Direct matched delay/semantic comparisons are added to report/paired bootstrap using only completed common audio. Notebook preserves condition toggles and preset semantics. Requirements unchanged; no wheelhouse rebuild needed. Current validation is CPU/synthetic plus optional native source methods, not a real Kaggle benchmark.
