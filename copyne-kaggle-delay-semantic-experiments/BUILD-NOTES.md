# Validation record — 2026-11-27

Version: `3.0.0-semantic-experiments`. Parent: `copyne-kaggle-delay-semantic/` (2.1.0-delay-audit). The parent folder is preserved; this package is standalone.

## Implemented

- Delay: stability + holdback 3 ASR tokens, optional copy-boundary protection OFF by default. Removed acoustic and phonetic open-prefix guards from runtime and inference schema.
- Three query sources: committed, committed_concat_ne (batched paired cosines over the full dictionary), tentative. Tentative source: previous hypothesis by default, optional current audio probe + main decode.
- Tentative refresh cadence works without new committed words. Empty tentative restores the full dictionary; warmup/budget still use committed words. Full-pool retrieval allows re-entry.
- Copy provenance survives partial commits when boundary protection is disabled, but is discarded if the uncommitted suffix is revised.
- Notebook exposes parameters and per-condition overrides, explains all selector/query modes, costs, truncation, fallback, presets and offline setup. New single-variant and six-condition smoke/full presets.
- Reports expose query/tentative source and probe cost; matched query variants are compared directly. Posthoc audit migrates legacy guard config locally without changing source runs.
- Requirements unchanged. No pretrained weights or binary wheels included; reuse a working compatible wheelhouse or build one on the target Kaggle image.

## Validation performed

**72 tests passed** in an isolated Python 3.12.15 environment in `/tmp`, PyTorch 2.15.0+cpu, Transformers 4.57.6. This includes:

- Inherited scoring, GT exclusion audit, four-worker scheduling/shard isolation, checkpoint-independent prefix replay, null-only context, reports and read-only re-audit tests.
- New stability/holdback/copy toggle tests, paired concat scoring and bounded batch calls, tentative refresh/re-entry/empty reset, previous/current probe with delay ON/OFF, causal probe inputs and timing, partial-copy provenance including revised suffix, strict removed-key rejection, preset validation and execution of the notebook config cell.
- A tiny randomly initialized real Qwen3Model with local tokenizer validates Qwen loading/pooling/batching. This does not measure pretrained embedding quality.
- Optional native CopyNE tests were enabled against public upstream source methods: ASRModel beam/copy methods, ContextualTransformerDecoder.forward_one_step, SimpleAttention. The acoustic tensors and test weights/scores are synthetic; this is not full checkpoint inference.
- Native decoder tests confirm null-only shortlist takes the vocabulary branch, nonempty contexts retain the native branch, and below-copy-threshold NE attention produces the normal vocabulary distribution with copy actions at negative infinity (concat ON/OFF).
- Every Python file and notebook code cell parsed; every JSON preset validated. Ruff F checks passed for regular modules/tools/tests. Runtime fragments intentionally share the author's per-worker namespace.

Optional native test invocation (download source files separately):

```bash
COPYNE_AUTHOR_SOURCE=/path/to/asr_model.py \
COPYNE_AUTHOR_DECODER_SOURCE=/path/to/decoder.py \
COPYNE_AUTHOR_CONTEXT_SOURCE=/path/to/contextual_encoder.py \
python -m pytest -q tests
```

Upstream source is not shipped in this package. Source locations and SHA256 used for this validation:

- https://github.com/zsLin177/CopyNE/blob/main/wenet/transformer/asr_model.py
  - SHA256: `152cdf3b2b1e405af1d37ac96dc122112e78380ee6b4a6c4e9678af488f34ce7`
- https://github.com/zsLin177/CopyNE/blob/main/wenet/transformer/decoder.py
  - SHA256: `b9bbdc62b01a61a1e661c12096bce3a44d81e41969cb41143664b69589c8e11f`
- https://github.com/zsLin177/CopyNE/blob/main/model/contextual_encoder.py
  - SHA256: `34dafc0518d792efc9f0b55c5705313097dc380ed56b3cbf871273f49c812efd`

## Limits

No local pretrained CopyNE/Qwen weights or Kaggle L4 devices were available. Real CER/NE-CER, retrieval calibration, GPU memory, throughput and end-to-end offline Kaggle execution remain unmeasured. Begin with a smoke preset and actual mounted resources. Concat embeds one query per dictionary entity and may be expensive; current_probe adds one decode per chunk, including warmup/final. Both costs are included in elapsed_s/compute RTF. Jieba emits existing pkg_resources/deprecation/syntax warnings in the CPU dependency environment.

This package preserves the AISHELL Chinese checkpoint/vocabulary and jieba WER. Vietnamese examples describe retrieval inputs, not support for Vietnamese ASR from the inherited checkpoint.
