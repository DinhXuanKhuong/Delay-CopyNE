"""Offline decoding and immediate-commit streaming on received prefixes."""


@torch.inference_mode()
def encode_received(feat):
    speech = feat.unsqueeze(0).to(DEVICE, non_blocking=True)
    lengths = torch.tensor([len(feat)], dtype=torch.int32, device=DEVICE)
    return model._forward_encoder(
        speech, lengths, decoding_chunk_size=-1,
        num_decoding_left_chunks=-1, simulate_streaming=False,
    )


def ids_text(ids):
    return ''.join(render_symbols.get(token, '淦') for token in ids)


@torch.inference_mode()
def evaluate_audio(features, num_samples, sample_rate, experiment):
    offline = experiment['mode'] == 'offline'
    frame_length = int(FRAME_LENGTH * sample_rate / 1000)
    frame_shift = int(FRAME_SHIFT * sample_rate / 1000)
    if frames_at(num_samples, frame_length, frame_shift) != len(features):
        raise RuntimeError('Audio length differs from complete Kaldi frame count')
    min_frames = model.encoder.embed.right_context + 1
    if len(features) < min_frames:
        raise ValueError(f'CopyNE needs at least {min_frames} fbank frames')
    points = arrivals(num_samples, sample_rate, frame_length, frame_shift, experiment['chunk_ms'])

    committed, commits, copies, chunks, trace = [], [], [], [], []
    elapsed = 0.
    decisions = transferred = processed = 0
    speech = None
    for index, (samples, end) in enumerate(points):
        received = samples / sample_rate
        cost = 0.
        decoded = end >= min_frames and end > transferred
        if decoded:
            started = time.perf_counter()
            if speech is None:
                speech = torch.empty_like(features, device=DEVICE)
            speech[transferred:end].copy_(features[transferred:end], non_blocking=True)
            transferred = end
            ids, path = decode_native(speech[:end].unsqueeze(0), committed)
            if DEVICE.type == 'cuda':
                torch.cuda.synchronize(DEVICE)
            cost = time.perf_counter() - started
            elapsed += cost
            processed += 1

            old = len(committed)
            if len(ids) > old:
                commits.append({'received_s': received, 'start': old, 'end': len(ids)})
            copies.extend(action for action in path if action['copy_id'] is not None)
            decisions += len(path)
            committed = ids
            if SAVE_DECISION_TRACE:
                trace.extend({**action, 'received_s': received, 'chunk_index': index} for action in path)
        chunks.append({'received_s': received, 'frames_received': end, 'decoded': decoded,
                       'compute_s': cost})
        if SAVE_DECISION_TRACE:
            chunks[-1]['committed'] = ids_text(committed)

    result = {
        'prediction': ids_text(committed),
        'elapsed_s': elapsed,
        'duration_s': num_samples / sample_rate,
        'copy_events': copies,
        'char_token_map': [index for index, token in enumerate(committed) for _ in ids_text([token])],
        'n_chunks': len(chunks),
        'n_decodes': processed,
        'commits': commits,
        'decision_count': decisions,
        'active_ne_sum': len(full_pool) * decisions,
        'fallback_count': 0,
        'reentries': 0,
        'revised_tokens': 0,
        'cache_enabled': False,
        'ctc_verifier_checked': 0,
        'ctc_verifier_penalized': 0,
        'ctc_verifier_unknown': 0,
    }
    return result, {'chunks': chunks, 'decisions': trace}
