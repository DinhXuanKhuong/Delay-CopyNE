"""Native CopyNE beam adapter and unchanged v2 delay helpers."""

import math
import types
import contextlib
import itertools
import time
import hashlib
from functools import lru_cache
import numpy as np
import torch
from pypinyin import pinyin, Style


@lru_cache(maxsize=50000)
def phones(text):
    """Tone-free syllables. Heteronyms retained, without exponential expansion."""
    return tuple(
        frozenset(x)
        for x in pinyin(
            text,
            style=Style.NORMAL,
            heteronym=True,
            errors=lambda s: list(s),
            strict=False,
        )
    )


class DelayLexicon:
    """Full-dictionary phonetic index used ONLY by the unchanged delay prefix guard."""

    def __init__(self, pool, max_prefix=3):
        self.max_prefix = max_prefix
        self.entity_phones = [phones(w) for w in pool]
        self.postings = {}
        for idx, ph in enumerate(self.entity_phones):
            for j, opts in enumerate(ph[:max_prefix]):
                for syllable in opts:
                    self.postings.setdefault((j, syllable), set()).add(idx)


@contextlib.contextmanager
def patched_decode(
    model,
    encoder_out,
    encoder_mask,
    ctx_emb,
    ctx_ids,
    committed_ids,
    id_to_token,
    pool,
    collector,
):
    """Use the author's beam/copy implementation with reversible runtime hooks.
    Dictionary tensors are already physically sliced, with null at the last row.
    Recompute from SOS whenever encoder memory changes. No source or weight edits.
    """
    dec = model.decoder
    originals = (model._forward_encoder, dec.forward_one_step, model.batch_build_hyps)
    old_encoder, old_step, old_build = originals
    histories = None
    final_real = None
    score_hist = None
    step_logp = None
    context_lengths = ctx_ids.ne(-1).sum(-1).detach().cpu().tolist()

    def cached_encoder(self, *args, **kwargs):
        return encoder_out, encoder_mask

    def step(
        self, memory, memory_mask, tgt, tgt_mask, cache=None, context=None, **kwargs
    ):
        nonlocal step_logp
        i = tgt.shape[1] - 1
        forced = i < len(committed_ids)
        # The author's copy branch reduces max() over non-null attention rows.
        # With an empty shortlist that axis has length zero. The native vocabulary
        # branch uses the same hidden state, null context and decoder cache, and
        # avoids both that reduction and all entity copy actions.
        if ctx_ids.shape[0] == 0:
            kwargs["copy_forward"] = False
        logp, new_cache = old_step(
            memory, memory_mask, tgt, tgt_mask, cache, context, **kwargs
        )
        if forced:
            logp = torch.full_like(logp, -float("inf"))
            logp[:, committed_ids[i]] = 0.0
        step_logp = logp
        return logp, new_cache

    def build(
        self,
        best_k_pred,
        best_hyps_index,
        real_hyps,
        real_len,
        step,
        context_tensor,
        n_c,
    ):
        nonlocal histories, final_real, score_hist
        count = real_hyps.shape[0]
        if histories is None:
            histories = [[] for _ in range(count)]
        if score_hist is None:
            score_hist = [0.0] + [-math.inf] * (count - 1)
        last_tokens = real_hyps.gather(1, (real_len - 1).unsqueeze(1)).squeeze(1)
        ancestors, choices, lens, lasts = (
            torch.stack((best_hyps_index, best_k_pred, real_len, last_tokens))
            .detach()
            .cpu()
            .tolist()
        )
        chosen_costs = (
            step_logp[best_hyps_index, best_k_pred].detach().float().cpu().tolist()
        )
        new_hist = []
        new_scores = []
        for parent, choice, chosen_cost in zip(ancestors, choices, chosen_costs):
            hist = histories[parent]
            # Original beam emits an already-selected entity over later token steps at zero cost.
            expand = lens[parent] == step
            finished = lasts[parent] == model.eos and lens[parent] > 1
            cost = 0.0 if not expand or finished else chosen_cost
            new_scores.append(score_hist[parent] + cost)
            if expand and not finished and step - 1 >= len(committed_ids):
                active = {"active_ids": None, "fallback_full": False}
                copied = choice - n_c if choice >= n_c else None
                end = step if copied is None else step - 1 + context_lengths[copied]
                entry = {
                    "start": step - 1,
                    "end": end,
                    "copy_id": copied,
                    "token_id": None if copied is not None else choice,
                    **active,
                }
                hist = hist + [entry]
            new_hist.append(hist)
        histories = new_hist
        score_hist = new_scores
        result = old_build(
            best_k_pred, best_hyps_index, real_hyps, real_len, step, context_tensor, n_c
        )
        final_real = result[0]
        collector["_histories"] = histories
        collector["_scores"] = score_hist
        collector["_real"] = final_real
        return result

    try:
        model._forward_encoder = types.MethodType(cached_encoder, model)
        dec.forward_one_step = types.MethodType(step, dec)
        model.batch_build_hyps = types.MethodType(build, model)
        yield
    finally:
        model._forward_encoder, dec.forward_one_step, model.batch_build_hyps = originals


def trim_ids(xs, eos):
    out = []
    for x in xs:
        x = int(x)
        if x == eos or x == -1:
            break
        out.append(x)
    return out


@torch.inference_mode()
def decode_cached(
    model,
    enc,
    encmask,
    ctx_ids,
    ctx_emb,
    pool,
    id_to_token,
    beam_size,
    copy_threshold,
    committed=(),
):
    collector = {}
    with patched_decode(
        model,
        enc,
        encmask,
        ctx_emb,
        ctx_ids,
        list(committed),
        id_to_token,
        pool,
        collector,
    ):
        # _forward_encoder is cached; placeholder speech never reaches the acoustic encoder.
        hyp, score = model.copy_recognize(
            enc.new_zeros((1, 1, 1)),
            torch.ones(1, dtype=torch.int32, device=enc.device),
            beam_size=beam_size,
            context=ctx_emb,
            context_tensor=ctx_ids,
            copy_threshold=copy_threshold,
        )
    out = trim_ids(hyp[0].tolist(), model.eos)
    assert out[: len(committed)] == list(committed), "Decoder violated committed prefix"
    scores = collector.get("_scores", [])
    if scores:
        b = max(range(len(scores)), key=scores.__getitem__)
        assert math.isclose(scores[b], float(score[0]), rel_tol=2e-4, abs_tol=2e-3), (
            "Beam score trace mismatch"
        )
        assert trim_ids(collector["_real"][b, 1:].tolist(), model.eos) == out
        path = collector["_histories"][b]
    else:
        path = []
    return out, path


def commit_cut(
    current, previous, ages, path, hold_tokens, stable_updates, eos, final=False
):
    """Longest stable common prefix, minus holdback; never split a copy action."""
    newages = []
    equal = True
    for i, tok in enumerate(current):
        equal = equal and i < len(previous) and tok == previous[i]
        newages.append((ages[i] + 1) if equal and i < len(ages) else 1)
    if final:
        return len(current), newages
    cut = 0
    for age in newages:
        if age < stable_updates:
            break
        cut += 1
    cut = min(cut, max(0, len(current) - hold_tokens))
    for item in path:
        if item["copy_id"] is not None and item["start"] < cut < item["end"]:
            cut = item["start"]
    return cut, newages


def feature_endpoints(
    n_frames, frame_shift_ms, frame_length_ms, chunk_seconds, min_frames=40
):
    duration = ((n_frames - 1) * frame_shift_ms + frame_length_ms) / 1000.0
    points = []
    for t in np.arange(chunk_seconds, duration, chunk_seconds):
        n = int(math.floor((t * 1000 - frame_length_ms) / frame_shift_ms)) + 1
        if n >= min_frames and (not points or n > points[-1]):
            points.append(min(n, n_frames))
    if not points or points[-1] != n_frames:
        points.append(n_frames)
    return points


def protect_open_entity_prefix(ids, cut, already_committed, render_symbols, lexicon):
    """Do not commit through a tentative suffix that could still grow into a longer NE.
    Same dictionary-derived guard for FULL and DYNAMIC; uses no reference labels.
    A heuristic, since tentative tokens themselves may contain recognition errors.
    """
    max_len = max(map(len, lexicon.entity_phones), default=0)
    for start in range(max(already_committed, len(ids) - max_len), cut):
        text = "".join(render_symbols.get(int(x), "") for x in ids[start:])
        ph = phones(text)
        if not ph:
            continue
        candidate = None
        for j, opts in enumerate(ph[: lexicon.max_prefix]):
            hits = set()
            for v in opts:
                hits |= lexicon.postings.get((j, v), set())
            candidate = hits if candidate is None else candidate & hits
            if not candidate:
                break
        for idx in candidate or ():
            target = lexicon.entity_phones[idx]
            if len(ph) < len(target) and all(a & b for a, b in zip(ph, target)):
                return start
    return cut
