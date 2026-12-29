"""Aggregate over scales within an image; bootstrap paired image/subject differences."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import tempfile

import numpy as np

from make_views import (BASE, F04, GROUPS, HERE, KS, OLD_LOSS, PLAN, SOURCE_IDS,
                        check_inputs, checked, read_json, sha256_file)
from measure import METRICS, dump, read_rows, save_table
from plot import plot

ARMS = (('A', 'fixed'), ('B', 'fixed'), ('B', 'equal'), ('highB', 'fixed'), ('highB', 'equal'))
ORACLE = ('f1_space', 'f1_band', 'f1_gain', 'both_wrong', 'extra_fn', 'extra_fp',
          'extra_total', 'disagree', 'a_correct', 'b_correct', 'fov_pixels')
AVG = 'mean_over_k'
SCALES = (*KS, AVG)


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    checked(v.ndim == 1 and np.isfinite(v).all(), 'Invalid paired vector')
    n = len(v)
    samples = np.random.default_rng(0).integers(0, n, size=(5000, n))
    lo, hi = np.percentile(v[samples].mean(axis=1), [2.5, 97.5])
    return dict(n=n, mean=float(v.mean()), lo=float(lo), hi=float(hi),
                positive=int((v > 0).sum()), negative=int((v < 0).sum()), tied=int((v == 0).sum()))


def block(values, scale):
    return values.mean(axis=1) if scale == AVG else values[:, KS.index(scale)]


def source_stats(scores):
    idx = {(r['simulation'], r['image_id'], float(r['k']), r['arm'], r['mode']):r for r in scores}
    checked(len(idx) == len(scores) == 1080, 'score coverage')
    metrics = (*METRICS, 'positive')
    def array(group, arm, mode):
        return np.array([[[float(idx[group, sid, k, arm, mode][m]) for m in metrics]
                          for k in KS] for sid in SOURCE_IDS])
    result, shifts = [], []
    for arm, mode in ARMS:
        changes = {g: array(g, arm, mode) - array(g, 'M', 'fixed') for g in GROUPS}
        for g in GROUPS:
            for k in SCALES:
                for j, m in enumerate(metrics):
                    key = dict(simulation=g, k=k, arm=arm, ref='M', mode=mode, metric=m)
                    v = block(changes[g], k)[:, j]
                    result.append(dict(**key, **stats(v)))
                    if g != 'down':
                        shifts.append(dict(**key, baseline_group='down',
                                           **stats(v - block(changes['down'], k)[:, j])))
    return result, shifts


def oracle_stats(rows):
    idx = {(r['simulation'], r['image_id'], float(r['k'])): r for r in rows}
    checked(len(idx) == len(rows) == 180, 'oracle coverage')
    result = []
    for g in GROUPS:
        for field in ORACLE:
            v = np.array([[float(idx[g, sid, k][field]) for k in KS] for sid in SOURCE_IDS])
            for scale in SCALES:
                result.append(dict(simulation=g, k=scale, metric=field, **stats(block(v, scale))))
    return result


def objectives(rows):
    results = []
    for g in GROUPS:
        group = [r for r in rows if r['simulation'] == g]
        checked([int(r['batch']) for r in group] == list(range(1, 501)), 'batch coverage')
        for loss in ('', '_bce', '_dice_loss'):
            a, b, m = (np.array([float(r[arm+loss]) for r in group]) for arm in ('A', 'B', 'M'))
            results.append(dict(simulation=g, loss=loss[1:] or 'total', batches=len(group),
                                A=a.mean(), B=b.mean(), M=m.mean(), B_minus_M=(b-m).mean(),
                                B_lower=int((b < m).sum()), M_lower=int((m < b).sum()), tied=int((m == b).sum())))
    return results


def target_stats():
    # Existing first-reader scores only, aggregated within subject for CHASEDB1.
    rows = read_rows(F04 / 'results/scores.csv')
    results = []
    for ds, n, count in [('CHASEDB1', 14, 2), ('STARE', 20, 1)]:
        pairs = defaultdict(dict)
        for r in rows:
            if r['dataset'] == ds and r['reader'] == '1' and r['arm'] in ('B', 'M'):
                pairs[r['subject'], r['image_id']][r['arm']] = np.array([float(r[m]) for m in METRICS])
        grouped = defaultdict(list)
        for (subject, _), pair in pairs.items():
            grouped[subject].append(pair['B']-pair['M'])
        checked(len(grouped) == n and all(len(x) == count for x in grouped.values()), 'target grouping')
        v = np.array([np.mean(grouped[subject], axis=0) for subject in sorted(grouped)])
        for i, m in enumerate(METRICS):
            results.append(dict(dataset=ds, reader=1, arm='B', ref='M', mode='fixed', metric=m, **stats(v[:, i])))
    return results


def diagnosis(paired):
    means = {(r['simulation'], r['k'], r['mode'], r['metric']): r['mean'] for r in paired if r['arm'] == 'B'}
    diagnosis = {}
    for g in GROUPS:
        checks = {}
        for scale, mode in [(AVG, 'fixed'), (KS[0], 'fixed'), (KS[-1], 'fixed'), (AVG, 'equal')]:
            values = {m: means[g, scale, mode, m] for m in ('thin_dice', 'skel_precision', 'cl_dice')}
            failed = [m for m, value in values.items() if (value <= 0 if m == 'thin_dice' else value >= 0)]
            checks[f'{mode}_{scale}'] = dict(values=values, failed=failed, passed=not failed)
        diagnosis[g] = dict(matched_mean=checks['fixed_mean_over_k']['passed'],
                            stable=all(r['passed'] for r in checks.values()), checks=checks)
    return diagnosis


def summarize(measures, out):
    check_inputs()
    meta = read_json(measures / 'measurement.json')
    for name, sha in meta['code'].items():
        checked(sha256_file(HERE / name) == sha, f'Rerun measurements after changing {name}')
    for name in ('scores.csv', 'oracle.csv', 'batches.csv', 'views.json', 'measurement.json'):
        shutil.copyfile(measures / name, out / name)
    paired, shifts = source_stats(read_rows(out / 'scores.csv'))
    for name, results in [('paired', paired), ('shifts', shifts),
                          ('oracle_summary', oracle_stats(read_rows(out / 'oracle.csv'))),
                          ('objective_summary', objectives(read_rows(out / 'batches.csv'))),
                          ('targets', target_stats())]:
        save_table(out / (name + '.csv'), results)
    plot(paired, out / 'native.svg')
    status = diagnosis(paired)
    dump(out / 'diagnosis.json', status)
    for name, diag in status.items():
        print(name, 'matched_mean', diag['matched_mean'], 'stable', diag['stable'])
    manifest = dict(design_sha256=PLAN, f04_manifest_sha256=BASE, f04_objective_sha256=OLD_LOSS,
                    code_sha256={p.name:sha256_file(p) for p in sorted(HERE.glob('*.py'))},
                    files_sha256={p.name:sha256_file(p) for p in sorted(out.iterdir())})
    dump(out / 'manifest.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--measures', type=Path, default=HERE / '.cache/measures')
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='f04b_results_') as temp:
        stage = Path(temp) / 'results'
        stage.mkdir()
        summarize(args.measures, stage)
        stage.rename(out)
