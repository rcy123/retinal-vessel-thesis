"""Read only the frozen F04b native DRIVE pairs and F04 exploratory targets."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
F04B = HERE.parent / 'F04b_尺度模拟与纠错空间'
DEFAULT_CACHE = F04B / '.cache'
# Upstream modules insert their own directories. Keep this experiment first
# for subsequent imports (notably plot.py, verify.py and summarize.py).
_original_path = sys.path.copy()
try:
    sys.path.insert(0, str(F04B))
    from measure import checked_source, geometry, matched, obs
    from make_views import F04, GROUPS, KS, check_inputs
    from prepare import F02, F03, checked, load_target, read_json, sha256_file
    from objectives import read_rows
finally:
    sys.path[:] = _original_path

TARGETS = ('CHASEDB1', 'STARE')
METRICS = ('thin_dice', 'skel_precision', 'skel_recall', 'cl_dice', 'f1')


def dependency_hashes():
    """Verify upstream provenance and collect relative-path SHA-256 values."""
    pinned = {
        F04B / 'results/manifest.json': '09301a304d3b9f354c613686bf17a7d05a54eb562ead28558602c5e6b2080254',
        F02 / 'results/audit.json': '2a2d10af9ee4fdad6be7f9a7478329ce0a1d9d6b120706a323a6f01925bcd0c1',
        F03 / 'results/CHASEDB1_bands/audit.json': 'c55e52ab46fbf430e350d15f8f4bc5a81b12ef269d2ee4820e81f2b75dbbb79d',
        F03 / 'results/STARE_bands/audit.json': 'ac32ed1d568e5cad71b24a8be77bd6d355e42ac9b632a4335d9beda314c13260',
    }
    check_inputs()  # F04b validates the pinned F04 code and results, including its scores.
    manifest = read_json(F04B / 'results/manifest.json')
    for name in ('scores.csv', 'views.json'):
        pinned[F04B / 'results' / name] = manifest['files_sha256'][name]
    for name in ('make_views.py', 'measure.py', 'objectives.py', 'oracle.py'):
        pinned[F04B / name] = manifest['code_sha256'][name]
    for path, expected in pinned.items():
        checked(sha256_file(path) == expected, f'Changed upstream input: {path.name}')
    paths = [*pinned, F04 / 'results/manifest.json', F04 / 'results/preparation.json',
             F04 / 'results/scores.csv', F04 / 'prepare.py', F04 / 'source_diagnostics.py',
             F03 / 'inputs.py', F02 / 'mechanism.py', HERE.parent / 'F01_频带贡献分解/band_probe.py',
             HERE.parents[1] / '路线复核_20261228/evaluate.py', HERE.parents[1] / '路线复核_20261228/boundary.py']
    return {p.relative_to(HERE.parents[1]).as_posix(): sha256_file(p) for p in paths}


def cases(dataset, cache=DEFAULT_CACHE):
    """Yield one view pair per record. Keep reader labels separate from predictions."""
    checked(dataset in ('DRIVE', *TARGETS), f'Unsupported dataset: {dataset}')
    dependency_hashes()
    if dataset == 'DRIVE':
        cache = Path(cache)
        expected = read_json(F04B / 'results/views.json')
        actual = read_json(cache / 'views.json')
        for name in ('images', 'folds', 'groups', 'scales', 'dimensions'):
            checked(actual[name] == expected[name], f'F04b cache mismatch: {name}')
        index = GROUPS.index('native')
        for sid, record in checked_source(cache):
            for j, k in enumerate(KS):
                yield dict(dataset=dataset, image_id=sid, subject=sid, k=float(k),
                           a=record['a'][index, j].astype(np.float32),
                           b=record['b'][index, j].astype(np.float32),
                           fov=record['fov'].astype(bool, copy=False),
                           refs=(record['gt'].astype(bool, copy=False),))
        return

    expected = read_json(F04 / 'results/preparation.json')['targets'][dataset]
    target = load_target(dataset, with_labels=True)
    checked(target['cache_sha256'] == expected['cache_sha256'] and target['k'] == expected['k']
            and target['ids'] == expected['image_ids'], f'F04 target mismatch: {dataset}')
    for i, sid in enumerate(target['ids']):
        yield dict(dataset=dataset, image_id=str(sid), subject=str(target['subs'][i]), k=float(target['k']),
                   a=target['a'][i].astype(np.float32), b=target['b'][i].astype(np.float32),
                   fov=target['fov'][i], refs=tuple(reader[i] for reader in target['gt']))


def reference_checks(scores):
    """Check 432 unique historical conditions × 5 metrics. Reject missing anchors."""
    expected = {}
    for r in read_rows(F04B / 'results/scores.csv'):
        if r['simulation'] == 'native' and (r['arm'] == 'highB' or
                                            (r['arm'] in ('M', 'B') and r['mode'] == 'fixed')):
            sid = r['image_id']
            expected['DRIVE', sid, sid, float(r['k']), 1, r['arm'], r['mode']] = r
    targets = read_json(F04 / 'results/preparation.json')['targets']
    for r in read_rows(F04 / 'results/scores.csv'):
        if r['arm'] in ('M', 'B'):
            ds = r['dataset']
            expected[ds, r['image_id'], r['subject'], targets[ds]['k'], int(r['reader']), r['arm'], 'fixed'] = r
    checked(len(expected) == 432, 'Incomplete historical references')
    counts = dict.fromkeys(('DRIVE', *TARGETS), 0)
    max_error = 0.
    for r in scores:
        ds, arm, mode = r['dataset'], r['arm'], r['mode']
        if not ((arm in ('M', 'B') and mode == 'fixed') or (ds == 'DRIVE' and arm == 'highB')):
            continue
        key = (ds, r['image_id'], r['subject'], float(r['k']), int(r['reader']), arm, mode)
        checked(key in expected, f'Duplicate or unexpected anchor: {key}')
        old = expected.pop(key)
        for m in METRICS:
            error = abs(float(r[m]) - float(old[m]))
            checked(error < 1e-12, f'Anchor mismatch {key} {m}: {error}')
            max_error = max(max_error, error)
        counts[ds] += 1
    checked(not expected, f'Missing {len(expected)} historical conditions')
    return dict(rows=sum(counts.values()), by_dataset=counts,
                values=sum(counts.values())*len(METRICS), max_abs_error=max_error)
