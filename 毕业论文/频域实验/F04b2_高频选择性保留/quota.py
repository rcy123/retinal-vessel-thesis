"""Fixed-budget pixel diagnostic on changes to M, for either mask convention."""

import numpy as np


def quota(base, high, w, u, m, refs):
    """Rank additions high-first, removals low-first. No labels enter the ranking."""
    base, high = np.asarray(base, dtype=bool), np.asarray(high, dtype=bool)
    fields = {'line': np.asarray(w), 'radial': np.asarray(u), 'center': np.asarray(m)}
    if base.ndim != 2 or any(x.shape != base.shape for x in (high, *fields.values(), *refs)):
        raise ValueError('Expected matching 2-D masks, scores and references')

    rows = [dict(reader=i, budget=0, line_correct=0, radial_correct=0,
                 center_correct=0, random_correct=0.) for i in range(1, len(refs)+1)]
    for category, changed, positive in [('add', high & ~base, True), ('drop', base & ~high, False)]:
        # C-order indices plus stable sorting preserve row-major ties in either direction.
        index = np.flatnonzero(changed)
        n = len(index)
        budget = n // 2
        selected = {}
        for name, field in fields.items():
            score = field.ravel()[index]
            if not np.isfinite(score).all():
                raise ValueError(f'Nonfinite {name} score at a candidate pixel')
            selected[name] = np.argsort(-score if positive else score, kind='stable')[:budget]

        for row, ref in zip(rows, refs):
            valid = np.asarray(ref, dtype=bool).ravel()[index] == positive
            possible = int(np.count_nonzero(valid))
            correct = {name: int(np.count_nonzero(valid[ids])) for name, ids in selected.items()}
            correct['random'] = budget * possible / n if n else 0.
            row['budget'] += budget
            row[category+'_n'] = n
            row[category+'_budget'] = budget
            row[category+'_all_correct'] = possible
            for name, count in correct.items():
                key = name+'_correct'
                row[key] += count
                row[category+'_'+key] = count

    for row in rows:
        for ref in ('random', 'center', 'radial'):
            row['line_vs_'+ref] = row['line_correct'] - row[ref+'_correct']
        row['accuracy_gain'] = row['line_vs_random']/row['budget'] if row['budget'] else 0.
    return rows
