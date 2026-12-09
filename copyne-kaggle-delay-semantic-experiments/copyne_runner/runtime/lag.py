@torch.inference_mode()
def score_commit_lag(row, feat, records):
    # Called only after all compared predictions are written. Labels enter scoring only.
    ref = norm_text(row["txt"])
    if any(ch not in symbols for ch in ref):
        return None
    enc, _ = encode_received(feat)
    lp = model.ctc.log_softmax(enc)[0]
    ends = ctc_reference_endframes(lp, [symbols[c] for c in ref], model.blank_id)
    if ends is None:
        return None
    rate = int(model.encoder.embed.subsampling_rate)
    right = int(model.encoder.embed.right_context)
    times = [
        (min(len(feat) - 1, t * rate + right) * FRAME_SHIFT + FRAME_LENGTH) / 1000
        for t in ends
    ]
    for rec in records:
        raw = rec["prediction"]
        norm_to_raw = [i for i, ch in enumerate(raw) if norm_text(ch)]
        commit_times = {
            i: ev["received_s"]
            for ev in rec["commits"]
            for i in range(ev["start"], ev["end"])
        }
        pairs = levenshtein_alignment(ref, norm_text(raw))[1]
        ri = hi = 0
        lags = []
        for a, b in pairs:
            if a is not None and b is not None and a == b:
                token_index = rec["char_token_map"][norm_to_raw[hi]]
                if token_index in commit_times:
                    lags.append(commit_times[token_index] - times[ri])
            ri += int(a is not None)
            hi += int(b is not None)
        rec["commit_lags_s"] = lags

    return times
