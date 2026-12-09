"""Inference reads features/config only. GT audit runs separately after predictions."""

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
    pending_copies = []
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
    for chunk_index, end in enumerate(endpoints):
        final = end == nframes
        received = ((end - 1) * FRAME_SHIFT + FRAME_LENGTH) / 1000.0
        cuda_sync()
        started = time.perf_counter()
        enc, mask = encode_received(features[:end])
        # Retrieval is causal: previous hypothesis or a probe on received audio only.
        tentative = previous[len(committed) :]
        probe_s = 0.0
        probe_active_ids = None
        if (
            shortlist is not None
            and semantic["query_source"] == "tentative"
            and semantic["tentative_source"] == "current_probe"
        ):
            cuda_sync()
            probe_started = time.perf_counter()
            probe_active_ids = list(shortlist.ids)
            index = torch.tensor(probe_active_ids, device=DEVICE, dtype=torch.long)
            probe_ids = full_ctx_ids.index_select(0, index)
            probe_emb = torch.cat(
                [full_ctx_emb.index_select(0, index), full_ctx_emb[-1:]], dim=0
            )
            probe_hyp, _ = decode_cached(
                model,
                enc,
                mask,
                probe_ids,
                probe_emb,
                [full_pool[i] for i in probe_active_ids],
                render_symbols,
                BEAM_SIZE,
                experiment["copy_threshold"],
                committed,
            )
            assert probe_hyp[: len(committed)] == committed
            tentative = probe_hyp[len(committed) :]
            cuda_sync()
            probe_s = time.perf_counter() - probe_started
            del probe_ids, probe_emb
        tentative_text = ids_text(tentative)
        cuda_sync()
        retrieval_started = time.perf_counter()
        if shortlist is not None:
            active_ids, selection = shortlist.update(
                ids_text(committed), tentative_text
            )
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
                "tentative_before": tentative_text,
                "probe_s": probe_s,
                "probe_active_ids": probe_active_ids,
                "active_ids": list(active_ids),
                "active_count": len(active_ids),
                "dictionary_size": len(full_pool),
                "retrieval_s": retrieval_cost,
                **selection,
            }
        )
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
                copy_boundary_protection=dl["copy_boundary_protection"],
            )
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
        # With boundary protection OFF a copy action may be committed in pieces.
        # Carry its provenance until the complete span is committed, and discard
        # it if the uncommitted suffix is revised. Do not count probe copy actions.
        candidates = pending_copies + [
            {
                "start": a["start"],
                "end": a["end"],
                "copy_id": a["copy_id"],
                "tokens": ids[a["start"] : a["end"]],
            }
            for a in path
            if a["copy_id"] is not None and a["start"] >= old
        ]
        pending_copies = []
        for action in candidates:
            start, stop = action["start"], action["end"]
            if ids[start:stop] != action["tokens"]:
                continue
            if stop <= cut:
                copies.append({k: action[k] for k in ("start", "end", "copy_id")})
            elif start < cut:
                pending_copies.append(action)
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
                "probe_s": probe_s,
                "shortlist_size": len(active_ids),
                "retrieval_s": retrieval_cost,
            }
        )
        del enc, mask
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
        "tentative_probe_s": sum(c["probe_s"] for c in chunks),
        "tentative_probe_decodes": sum(
            e["probe_active_ids"] is not None for e in selection_events
        ),
        "semantic_refreshes": sum(e["refreshed"] for e in selection_events),
        "shortlist_chunk_sum": sum(e["active_count"] for e in selection_events),
    }
    return result, {"chunks": chunks, "decisions": trace}, selection_events
