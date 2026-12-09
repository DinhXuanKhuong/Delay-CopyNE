def ctc_reference_endframes(lp, labels, blank=0):
    # Viterbi over [blank,y1,blank,y2,...]; handles repeated reference labels.
    lp = lp.detach().float().cpu().numpy()
    T, V = lp.shape
    if not labels:
        return []
    seq = [blank]
    for x in labels:
        seq.extend([x, blank])
    S = len(seq)
    prev = np.full(S, -np.inf)
    prev[0] = lp[0, blank]
    if S > 1:
        prev[1] = lp[0, seq[1]]
    back = np.zeros((T, S), dtype=np.int8)
    seq = np.asarray(seq, dtype=np.int64)
    can_skip = np.zeros(S, dtype=bool)
    can_skip[2:] = (seq[2:] != blank) & (seq[2:] != seq[:-2])
    for t in range(1, T):
        one = np.concatenate(([-np.inf], prev[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], prev[:-2]))
        two[~can_skip] = -np.inf
        choices = np.stack((prev, one, two))
        jump = choices.argmax(axis=0)
        back[t] = jump
        prev = choices[jump, np.arange(S)] + lp[t, seq]
    end = S - 1 if prev[-1] >= prev[-2] else S - 2
    if not np.isfinite(prev[end]):
        return None
    ends = [None] * len(labels)
    for t in range(T - 1, -1, -1):
        if end % 2 == 1 and ends[end // 2] is None:
            ends[end // 2] = t
        end -= int(back[t, end])
    return ends if all(x is not None for x in ends) else None
