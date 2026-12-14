"""Offline decoding, immediate streaming, and modular-v2 delayed streaming on received prefixes."""

LEXICON_CACHE = {}


def cuda_sync():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(DEVICE)


@torch.inference_mode()
def encode_speech(speech):
    lengths = speech.new_full((1,), speech.shape[1], dtype=torch.int32)
    return model._forward_encoder(
        speech,
        lengths,
        decoding_chunk_size=-1,
        num_decoding_left_chunks=-1,
        simulate_streaming=False,
    )


@torch.inference_mode()
def encode_received(feat):
    speech = feat.unsqueeze(0).to(DEVICE, non_blocking=True)
    return encode_speech(speech)


def ids_text(ids):
    return ''.join(render_symbols.get(int(token), '淦') for token in ids)


@torch.inference_mode()
def evaluate_audio(features, num_samples, sample_rate, experiment):
    frame_length = int(FRAME_LENGTH * sample_rate / 1000)
    frame_shift = int(FRAME_SHIFT * sample_rate / 1000)
    if frames_at(num_samples, frame_length, frame_shift) != len(features):
        raise RuntimeError('Audio length differs from complete Kaldi frame count')
    min_frames = model.encoder.embed.right_context + 1
    if len(features) < min_frames:
        raise ValueError(f'CopyNE needs at least {min_frames} fbank frames')

    points = list(arrivals(num_samples, sample_rate, frame_length, frame_shift, experiment['chunk_ms']))
    dl = experiment['delay']
    beam_size = experiment['beam_size']
    copy_threshold = experiment['copy_threshold']

    # Build/fetch phonetic lexicon once outside inference timing.
    lexicon = None
    if dl['enabled'] and dl['protect_open_prefix']:
        max_prefix = dl['open_prefix_max_prefix']
        if max_prefix not in LEXICON_CACHE:
            LEXICON_CACHE[max_prefix] = PhoneticLexicon(full_pool, max_prefix=max_prefix)
        lexicon = LEXICON_CACHE[max_prefix]

    committed = []
    previous = []
    ages = []
    last_path = []
    commits = []
    copies = []
    chunks = []
    trace = []
    elapsed = 0.0
    decisions = transferred = processed = revisions = 0
    speech = None

    for index, (samples, end) in enumerate(points):
        is_final = index == len(points) - 1
        received = samples / sample_rate
        cost = 0.0
        guard_count = None
        decoded = end >= min_frames and end > transferred

        if decoded:
            cuda_sync()
            started = time.perf_counter()
            if speech is None:
                speech = torch.empty_like(features, device=DEVICE)
            speech[transferred:end].copy_(features[transferred:end], non_blocking=True)
            transferred = end

            enc, enc_mask = encode_speech(speech[:end].unsqueeze(0))
            lp = None
            if experiment['mode'] == 'stream' and dl['enabled'] and dl['acoustic_guard'] and not is_final:
                lp = model.ctc.log_softmax(enc)[0].clone()
                lp[:, model.eos] = -float('inf')
                greedy = lp.argmax(-1).cpu().tolist()
                guard_count = sum(x != model.blank_id for x, _ in itertools.groupby(greedy))

            ids, path = decode_native(
                enc,
                enc_mask,
                committed,
                beam_size=beam_size,
                copy_threshold=copy_threshold,
            )
            cut, newages = apply_delay_policy(
                ids=ids,
                previous=previous,
                ages=ages,
                path=path,
                committed_len=len(committed),
                delay_cfg=dl,
                final=is_final,
                guard_count=guard_count,
                render_symbols=render_symbols,
                lexicon=lexicon,
            )
            revisions += count_revised_tokens(ids, previous)

            old = len(committed)
            if cut > old:
                commits.append({'received_s': received, 'start': old, 'end': cut})
                copies.extend(
                    {'start': a['start'], 'end': a['end'], 'copy_id': a['copy_id']}
                    for a in path
                    if a['copy_id'] is not None and old <= a['start'] and a['end'] <= cut
                )
            committed = ids[:cut]
            previous = ids
            ages = newages
            last_path = path
            decisions += len(path)

            cuda_sync()
            cost = time.perf_counter() - started
            elapsed += cost
            processed += 1

            if SAVE_DECISION_TRACE:
                trace.extend({**action, 'received_s': received, 'chunk_index': index} for action in path)
            del enc, enc_mask, lp
        elif is_final and len(previous) > len(committed):
            # Flush uncommitted tentative tokens if trailing samples produced no new Kaldi frame.
            old = len(committed)
            cut = len(previous)
            commits.append({'received_s': received, 'start': old, 'end': cut})
            copies.extend(
                {'start': a['start'], 'end': a['end'], 'copy_id': a['copy_id']}
                for a in last_path
                if a['copy_id'] is not None and old <= a['start'] and a['end'] <= cut
            )
            committed = list(previous)

        chunk_entry = {
            'received_s': received,
            'frames_received': end,
            'decoded': decoded,
            'compute_s': cost,
        }
        if SAVE_DECISION_TRACE:
            chunk_entry['committed'] = ids_text(committed)
            chunk_entry['tentative'] = ids_text(previous[len(committed):])
            chunk_entry['guard_count'] = guard_count
        chunks.append(chunk_entry)

    if committed != previous:
        raise RuntimeError('Uncommitted tokens remain at end of utterance')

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
        'revised_tokens': revisions,
        'cache_enabled': False,
        'ctc_verifier_checked': 0,
        'ctc_verifier_penalized': 0,
        'ctc_verifier_unknown': 0,
    }
    return result, {'chunks': chunks, 'decisions': trace}
