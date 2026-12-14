"""Modular-v2 delay commit policy: stability, holdback, acoustic guard, and open-prefix guard."""
from functools import lru_cache


@lru_cache(maxsize=50000)
def phones(text):
    """Tone-free syllables. Heteronyms retained without exponential expansion."""
    from pypinyin import Style, pinyin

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


class PhoneticLexicon:
    """Lightweight dictionary phonetic index for open-entity-prefix protection."""

    def __init__(self, pool, max_prefix=3, phone_fn=phones):
        self.max_prefix = int(max_prefix)
        self.phone_fn = phone_fn
        self.entity_phones = [phone_fn(w) for w in pool]
        self.max_entity_len = max(map(len, self.entity_phones), default=0)
        self.postings = {}
        for idx, ph in enumerate(self.entity_phones):
            for j, opts in enumerate(ph[:self.max_prefix]):
                for syllable in opts:
                    self.postings.setdefault((j, syllable), set()).add(idx)


def commit_cut(current, previous, ages, path, hold_tokens, stable_updates, final=False):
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
        if item['copy_id'] is not None and item['start'] < cut < item['end']:
            cut = item['start']
    return cut, newages


def protect_open_entity_prefix(ids, cut, already_committed, render_symbols, lexicon):
    """Do not commit through a tentative suffix that could still grow into a longer NE."""
    max_len = lexicon.max_entity_len
    for start in range(max(already_committed, len(ids) - max_len), cut):
        text = ''.join(render_symbols.get(int(x), '') for x in ids[start:])
        ph = lexicon.phone_fn(text)
        if not ph:
            continue
        candidate = None
        for j, opts in enumerate(ph[:lexicon.max_prefix]):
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


def avoid_split(cut, path, committed):
    """Recheck after all guards so a commit cut never splits a copy span."""
    while True:
        new = cut
        for action in path:
            if action['copy_id'] is not None and action['start'] < new < action['end']:
                new = action['start']
        new = max(new, committed)
        if new == cut:
            return cut
        cut = new


def apply_delay_policy(
    ids,
    previous,
    ages,
    path,
    committed_len,
    delay_cfg,
    final=False,
    guard_count=None,
    render_symbols=None,
    lexicon=None,
):
    """Compute the new commit boundary and token stability ages for one decoded chunk."""
    if final or not delay_cfg['enabled']:
        cut = len(ids)
        newages = [1] * len(ids)
    else:
        cut, newages = commit_cut(
            ids,
            previous,
            ages,
            path,
            delay_cfg['hold_tokens'],
            delay_cfg['stable_updates'],
            final=False,
        )
        if delay_cfg['acoustic_guard']:
            if guard_count is None:
                raise RuntimeError('acoustic_guard is enabled but guard_count was not computed')
            cut = min(cut, max(0, guard_count - delay_cfg['acoustic_guard_tokens']))
        if delay_cfg['protect_open_prefix']:
            if lexicon is None or render_symbols is None:
                raise RuntimeError('protect_open_prefix is enabled but lexicon/render_symbols are missing')
            cut = protect_open_entity_prefix(ids, cut, committed_len, render_symbols, lexicon)
        cut = avoid_split(cut, path, committed_len)
    cut = max(cut, committed_len)
    return cut, newages


def count_revised_tokens(ids, previous):
    """Count how many previously decoded tokens changed at this chunk update."""
    common = 0
    for a, b in zip(ids, previous):
        if a != b:
            break
        common += 1
    return max(0, len(previous) - common)
