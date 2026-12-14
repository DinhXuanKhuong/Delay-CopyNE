"""Run native CopyNE beam search on pre-encoded chunk features and observe copy actions."""


@torch.inference_mode()
def decode_native(enc, enc_mask, committed, beam_size=None, copy_threshold=None):
    beam = BEAM_SIZE if beam_size is None else beam_size
    threshold = COPY_THRESHOLD if copy_threshold is None else copy_threshold
    original_encoder = model._forward_encoder
    original_step = model.decoder.forward_one_step
    original_build = model.batch_build_hyps
    steps = []

    def cached_encoder(*args, **kwargs):
        return enc, enc_mask

    def replay(memory, memory_mask, tgt, tgt_mask, cache=None, context=None, **kwargs):
        logp, new_cache = original_step(memory, memory_mask, tgt, tgt_mask, cache, context, **kwargs)
        index = tgt.shape[1] - 1
        if index < len(committed):
            logp = torch.full_like(logp, -float('inf'))
            logp[:, committed[index]] = 0.
        return logp, new_cache

    def observe(predictions, parents, hyps, lengths, step, context_tensor, vocab_size):
        if step > len(committed):
            # Keep ancestry on the GPU until native beam search returns.
            steps.append((parents, predictions, lengths))
        return original_build(predictions, parents, hyps, lengths, step, context_tensor, vocab_size)

    try:
        model._forward_encoder = cached_encoder
        model.batch_build_hyps = observe
        if committed:
            model.decoder.forward_one_step = replay
        hyp, _ = model.copy_recognize(
            enc.new_zeros((1, 1, 1)),
            torch.ones(1, dtype=torch.int32, device=enc.device),
            beam_size=beam,
            context=full_ctx_emb,
            context_tensor=full_ctx_ids,
            decoding_chunk_size=-1,
            num_decoding_left_chunks=-1,
            simulate_streaming=False,
            copy_threshold=threshold,
        )
    finally:
        model._forward_encoder = original_encoder
        model.batch_build_hyps = original_build
        if committed:
            model.decoder.forward_one_step = original_step

    ids = []
    for token in hyp[0].tolist():
        if token in (-1, model.eos):
            break
        ids.append(token)
    if ids[:len(committed)] != committed:
        raise RuntimeError('CopyNE returned a different committed prefix')

    # Native topk keeps beams sorted by score and max() selects the first tie.
    # With one utterance the returned winner therefore occupies beam row zero.
    path = []
    winner = 0
    if steps:
        ancestry = torch.stack([torch.stack(column) for column in zip(*steps)], dim=1).tolist()
        for index in range(len(ancestry) - 1, -1, -1):
            parents, predictions, lengths = ancestry[index]
            choice = predictions[winner]
            winner = parents[winner]
            start = len(committed) + index
            if lengths[winner] != start + 1 or start >= len(ids):
                continue
            copy_id = choice - model.vocab_size if choice >= model.vocab_size else None
            end = start + (context_lengths[copy_id] if copy_id is not None else 1)
            if end > len(ids):
                raise RuntimeError('CopyNE returned an incomplete copy action')
            path.append({
                'start': start,
                'end': end,
                'copy_id': copy_id,
                'token_id': None if copy_id is not None else choice,
            })
    return ids, path[::-1]
