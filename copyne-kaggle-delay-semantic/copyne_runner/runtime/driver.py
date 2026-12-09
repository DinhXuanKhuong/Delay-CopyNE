"""Inference reads features/config only. GT audit runs separately after predictions."""

LEXICON_CACHE = {}
from copyne_runner.semantic import ShortlistState


def cuda_sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def ids_text(ids):
    return "".join(render_symbols.get(int(i), "淦") for i in ids)


def char_token_map(ids):
    return [j for j, tok in enumerate(ids) for _ in render_symbols.get(int(tok), "淦")]


@torch.inference_mode()
def encode_received(feat):
    if DEVICE.type == "cuda" and not feat.is_pinned():
        feat = feat.pin_memory()
    speech = feat.unsqueeze(0).to(DEVICE, non_blocking=True)
    lengths = torch.tensor([len(feat)], dtype=torch.int32, device=DEVICE)
    return model._forward_encoder(
        speech,
        lengths,
        decoding_chunk_size=-1,
        num_decoding_left_chunks=-1,
        simulate_streaming=False,
    )


def avoid_split(cut, path, committed):
    # Recheck AFTER all guards, including open-entity-prefix protection.
    while True:
        new = cut
        for action in path:
            if action["copy_id"] is not None and action["start"] < new < action["end"]:
                new = action["start"]
        new = max(new, committed)
        if new == cut:
            return cut
        cut = new


@torch.inference_mode()
def evaluate_audio(features, experiment):
    mode = experiment["mode"]
    dl = experiment["delay"]
    semantic = experiment["semantic"]
    nframes = len(features)
    duration = ((nframes - 1) * FRAME_SHIFT + FRAME_LENGTH) / 1000.0
    endpoints = (
        [nframes]
        if mode == "offline"
        else feature_endpoints(nframes, FRAME_SHIFT, FRAME_LENGTH, CHUNK_SECONDS)
    )
    committed = []
    previous = []
    ages = []
    commits = []
    copies = []
    chunks = []
    trace = []
    elapsed = 0.0
    active_sum = decisions = fallbacks = revisions = 0
    used = set()
    ever = set()
    previous_active = set()
    reentries = 0
    retrieval_s = 0.0
    selection_events = []
    shortlist = (
        ShortlistState(len(full_pool), semantic, SEMANTIC_RETRIEVER)
        if semantic["enabled"]
        else None
    )
    context_cache = None
    context_ids = None
    lexicon = None
    if dl["enabled"] and dl["protect_open_prefix"]:
        if "full" not in LEXICON_CACHE:
            LEXICON_CACHE["full"] = DelayLexicon(full_pool, max_prefix=3)
        lexicon = LEXICON_CACHE["full"]
    for chunk_index, end in enumerate(endpoints):
        final = end == nframes
        received = ((end - 1) * FRAME_SHIFT + FRAME_LENGTH) / 1000.0
        cuda_sync()
        started = time.perf_counter()
        enc, mask = encode_received(features[:end])
        # ONLY previously committed words enter retrieval. No current tentative prefix.
        cuda_sync()
        retrieval_started = time.perf_counter()
        if shortlist is not None:
            active_ids, selection = shortlist.update(ids_text(committed))
        else:
            active_ids = list(range(len(full_pool)))
            selection = {
                "committed_words": None,
                "budget_words": None,
                "requested_k": len(full_pool),
                "refreshed": False,
                "reentered_ids": [],
                "query": None,
            }
        cuda_sync()
        retrieval_cost = time.perf_counter() - retrieval_started
        retrieval_s += retrieval_cost
        # Cache selected tensors across chunks until membership changes.
        if context_ids != active_ids:
            context_ids = list(active_ids)
            if len(active_ids) == len(full_pool):
                context_cache = (full_ctx_ids, full_ctx_emb, full_pool)
            else:
                index = torch.tensor(active_ids, device=DEVICE, dtype=torch.long)
                ctx_ids = full_ctx_ids.index_select(0, index)
                ctx_emb = torch.cat(
                    [full_ctx_emb.index_select(0, index), full_ctx_emb[-1:]], dim=0
                )
                context_cache = (ctx_ids, ctx_emb, [full_pool[i] for i in active_ids])
        ctx_ids, ctx_emb, pool = context_cache
        selection_events.append(
            {
                "chunk_index": chunk_index,
                "received_s": received,
                "committed_before": ids_text(committed),
                "active_ids": list(active_ids),
                "active_count": len(active_ids),
                "dictionary_size": len(full_pool),
                "retrieval_s": retrieval_cost,
                **selection,
            }
        )
        guard_count = None
        lp = None
        if mode == "stream" and dl["enabled"] and dl["acoustic_guard"] and not final:
            lp = model.ctc.log_softmax(enc)[0].clone()
            lp[:, model.eos] = -float("inf")
            greedy = lp.argmax(-1).cpu().tolist()
            guard_count = sum(x != model.blank_id for x, _ in itertools.groupby(greedy))
        ids, path = decode_cached(
            model,
            enc,
            mask,
            ctx_ids,
            ctx_emb,
            pool,
            render_symbols,
            BEAM_SIZE,
            experiment["copy_threshold"],
            committed,
        )
        # Decoder copy IDs are local to this chunk. Remap BEFORE commit tracing/scoring.
        for action in path:
            if action["copy_id"] is not None:
                action["copy_id"] = active_ids[action["copy_id"]]
            action["active_ids"] = (
                active_ids if len(active_ids) < len(full_pool) else None
            )
        assert ids[: len(committed)] == committed
        if final or not dl["enabled"]:
            cut = len(ids)
            newages = [1] * len(ids)
        else:
            cut, newages = commit_cut(
                ids,
                previous,
                ages,
                path,
                dl["hold_tokens"],
                dl["stable_updates"],
                model.eos,
            )
            if dl["acoustic_guard"]:
                cut = min(cut, max(0, guard_count - dl["acoustic_guard_tokens"]))
            if dl["protect_open_prefix"]:
                cut = protect_open_entity_prefix(
                    ids, cut, len(committed), render_symbols, lexicon
                )
            cut = avoid_split(cut, path, len(committed))
        cut = max(cut, len(committed))
        common = 0
        for a, b in zip(ids, previous):
            if a != b:
                break
            common += 1
        revisions += max(0, len(previous) - common)
        old = len(committed)
        if cut > old:
            commits.append({"received_s": received, "start": old, "end": cut})
            copies.extend(
                {"start": a["start"], "end": a["end"], "copy_id": a["copy_id"]}
                for a in path
                if a["copy_id"] is not None and old <= a["start"] and a["end"] <= cut
            )
        committed = ids[:cut]
        previous = ids
        ages = newages
        # Membership is fixed for all decisions in a chunk; account once instead
        # of rebuilding a potentially large Python set at every token.
        chunk_decisions = sum(action["token_id"] != model.eos for action in path)
        now = set(active_ids) if chunk_decisions else set()
        decisions += chunk_decisions
        active_sum += len(active_ids) * chunk_decisions
        reentries += len((now & ever) - previous_active)
        ever |= now
        previous_active = now
        used |= now
        if SAVE_DECISION_TRACE:
            trace.extend(
                {**a, "received_s": received, "chunk_index": chunk_index} for a in path
            )
        cuda_sync()
        cost = time.perf_counter() - started
        elapsed += cost
        chunks.append(
            {
                "received_s": received,
                "frames_received": end,
                "committed": ids_text(committed),
                "tentative": ids_text(ids[cut:]),
                "active_mean": float(len(active_ids)) if chunk_decisions else None,
                "compute_s": cost,
                "shortlist_size": len(active_ids),
                "retrieval_s": retrieval_cost,
            }
        )
        del enc, mask, lp
    assert committed == ids
    result = {
        "prediction": ids_text(ids),
        "elapsed_s": elapsed,
        "duration_s": duration,
        "copy_events": copies,
        "char_token_map": char_token_map(ids),
        "n_chunks": len(endpoints),
        "commits": commits,
        "active_ne_sum": active_sum,
        "decision_count": decisions,
        "mean_active_ne": active_sum / max(1, decisions),
        "used_ne_ids": None if len(used) == len(full_pool) else sorted(used),
        "fallback_count": fallbacks,
        "reentries": reentries,
        "revised_tokens": revisions,
        "cache_enabled": False,
        "semantic_retrieval_s": retrieval_s,
        "semantic_refreshes": sum(e["refreshed"] for e in selection_events),
        "shortlist_chunk_sum": sum(e["active_count"] for e in selection_events),
    }
    return result, {"chunks": chunks, "decisions": trace}, selection_events
