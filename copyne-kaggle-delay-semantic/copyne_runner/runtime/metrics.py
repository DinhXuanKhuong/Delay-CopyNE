def norm_text(s):
    # Loại spaces/punctuation, bảo toàn thứ tự kí tự Chinese; áp dụng y hệt cho GT/hyp.
    return "".join(
        ch
        for ch in str(s)
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def levenshtein_alignment(a, b):
    """Return (S,D,I), aligned [(ref_char|None, hyp_char|None), ...]."""
    a, b = list(a), list(b)
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    pairs, S, D, I = [], 0, 0, 0
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                S += 1
            pairs.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            D += 1
            pairs.append((a[i - 1], None))
            i -= 1
        else:
            I += 1
            pairs.append((None, b[j - 1]))
            j -= 1
    pairs.reverse()
    assert S + D + I == dp[n][m]
    return (S, D, I), pairs


def ne_projection(row, aligned_pairs, entity):
    ref = row["txt"]
    # orig start/end -> normalized char positions; Chinese AISHELL thường không có spaces.
    a = len(norm_text(ref[: entity["start"]]))
    b = len(norm_text(ref[: entity["end"] + 1])) - 1
    if b < a:
        return ""
    char_alignment_indices = [
        i for i, (rc, hc) in enumerate(aligned_pairs) if rc is not None
    ]
    return "".join(
        (hc or "")
        for rc, hc in aligned_pairs[
            char_alignment_indices[a] : char_alignment_indices[b] + 1
        ]
    )


def count_spurious_dict_mentions(context, reference, predicted):
    # O(len(pred)*max_entity_length), không duyệt hàng nghìn item FULL trên từng output.
    vocab = set(context)
    reference = norm_text(reference)
    predicted = norm_text(predicted)
    max_len = min(len(predicted), max(map(len, context)))
    negatives_found = set()
    for i in range(len(predicted)):
        for j in range(i + MIN_NE_LENGTH, min(len(predicted), i + max_len) + 1):
            t = predicted[i:j]
            if t in vocab and t not in reference:
                negatives_found.add(t)
    return len(negatives_found)


def global_alignment_regions(row, aligned_pairs):
    """Partition global character errors by union of scored NE reference spans.
    Insertions strictly INSIDE a NE span belong to NE; NE-boundary insertions are outside.
    This does not redefine projected NE-CER and does not double-count overlapping spans.
    """
    reference = norm_text(row["txt"])
    spans = [
        (
            len(norm_text(row["txt"][: e["start"]])),
            len(norm_text(row["txt"][: e["end"] + 1])),
        )
        for e in row["_ne"]
    ]
    mask = [any(a <= i < b for a, b in spans) for i in range(len(reference))]
    out = {
        f"global_{scope}_{op}": 0
        for scope in ["ne", "non_ne"]
        for op in ["S", "D", "I"]
    }
    pos = 0
    for a, b in aligned_pairs:
        if a is None:
            inside = any(start < pos < stop for start, stop in spans)
            op = "I"
        else:
            inside = mask[pos]
            op = "D" if b is None else "S" if a != b else None
            pos += 1
        if op:
            out[f"global_{'ne' if inside else 'non_ne'}_{op}"] += 1
    out["global_ne_ref_chars"] = sum(mask)
    out["global_non_ne_ref_chars"] = len(mask) - sum(mask)
    return out


def score_utterance(row, predicted, context):
    reference = norm_text(row["txt"])
    hyp = norm_text(predicted)
    (cs, cd, ci), aligned = levenshtein_alignment(reference, hyp)
    wref = list(jieba.cut(reference, HMM=False))
    whyp = list(jieba.cut(hyp, HMM=False))
    ws, wd, wi = levenshtein_alignment(wref, whyp)[0]
    detail = []
    ne_err, ne_char_total, ne_exact = 0, 0, 0
    ne_s = ne_d = ne_i = 0
    for mention_index, ent in enumerate(row["_ne"]):
        gt_ne = norm_text(ent["text"])
        aligned_ne = ne_projection(row, aligned, ent)
        es, ed, ei = levenshtein_alignment(gt_ne, aligned_ne)[0]
        errors = es + ed + ei
        ne_s += es
        ne_d += ed
        ne_i += ei
        ne_err += errors
        ne_char_total += len(gt_ne)
        ne_exact += int(aligned_ne == gt_ne)
        detail.append(
            {
                "key": row["key"],
                "type": ent["type"],
                "mention_index": mention_index,
                "start": ent["start"],
                "end": ent["end"],
                "gold_entity": gt_ne,
                "projected_entity": aligned_ne,
                "ne_S": es,
                "ne_D": ed,
                "ne_I": ei,
                "ne_errors": errors,
                "ne_chars": len(gt_ne),
                "ne_exact": aligned_ne == gt_ne,
            }
        )
    distractor_mentions = count_spurious_dict_mentions(context, reference, hyp)
    counts = {
        "char_S": cs,
        "char_D": cd,
        "char_I": ci,
        "char_ref": len(reference),
        "char_err": cs + cd + ci,
        "word_S": ws,
        "word_D": wd,
        "word_I": wi,
        "word_ref": len(wref),
        "word_err": ws + wd + wi,
        "ne_S": ne_s,
        "ne_D": ne_d,
        "ne_I": ne_i,
        "ne_err": ne_err,
        "ne_ref_chars": ne_char_total,
        "ne_ref_mentions": len(detail),
        "ne_exact_mentions": ne_exact,
        "sent_err": int(reference != hyp),
        "distractor_mentions": distractor_mentions,
        "has_spurious_mention": int(distractor_mentions > 0),
    }
    counts.update(global_alignment_regions(row, aligned))
    return counts, detail
