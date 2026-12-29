"""Audit published F04b tables without needing images; optionally check cached inputs."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
F04 = ROOT.parent / 'F04_自适应频域融合'
SIMS = ('down', 'native', 'up')
KS = ('1.44', '1.96', '2.56')
IDS = tuple(map(str, range(21, 41)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify_stats(row, values):
    a = np.array(values)
    n = len(a)
    assert n == int(row['n']) and abs(a.mean() - float(row['mean'])) < 1e-12
    assert list(map(int, (row['positive'], row['negative'], row['tied']))) == [
        int(sum(a > 0)), int(sum(a < 0)), int(sum(a == 0))]
    resampled = np.random.default_rng(0).choice(a, (5000, n), replace=True)
    endpoints = np.quantile(resampled.mean(axis=1), [.025, .975])
    assert np.allclose(endpoints, [float(row['lo']), float(row['hi'])], rtol=0, atol=1e-12)


def check_results(out):
    manifest = json.loads((out / 'manifest.json').read_text())
    for key, path in [('code_sha256', ROOT), ('files_sha256', out)]:
        for name, expected in manifest[key].items():
            assert digest(path / name) == expected, name
    assert digest(ROOT / '研究方案.md') == manifest['design_sha256']
    assert digest(F04 / 'results/manifest.json') == manifest['f04_manifest_sha256']
    assert digest(F04 / 'posthoc/objective.csv') == manifest['f04_objective_sha256']
    circles = ET.parse(out / 'native.svg').findall('.//{*}circle')
    assert sum(float(c.attrib['cy']) >= 228 for c in circles) == 18  # exclude legend
    scores = read(out / 'scores.csv')
    idx = {(r['simulation'], r['image_id'], r['k'], r['arm'], r['mode']):r for r in scores}
    assert len(idx) == len(scores) == 1080
    for (g, sid, k, arm, mode), row in idx.items():
        if mode == 'equal':
            assert row['positive'] == idx[g, sid, k, 'M', 'fixed']['positive']
            assert 0 < int(row['used']) <= int(row['tied'])
        if arm == 'A' and g != 'down':
            previous = SIMS[SIMS.index(g)-1]
            for m in ('thin_dice', 'skel_precision', 'skel_recall', 'f1', 'cl_dice', 'positive'):
                assert row[m] == idx[previous, sid, k, 'B', 'fixed'][m]
    bounds = read(out / 'oracle.csv')
    oracle = {(r['simulation'], r['image_id'], r['k']):r for r in bounds}
    assert len(bounds) == len(oracle) == 180
    for r in bounds:
        assert int(r['a_correct'])+int(r['b_correct']) == int(r['disagree'])
        assert int(r['extra_fn'])+int(r['extra_fp']) == int(r['extra_total']) <= int(r['both_wrong'])
        assert 0 <= float(r['f1_space']) <= float(r['f1_band']) <= 1
        assert abs(float(r['f1_band'])-float(r['f1_space'])-float(r['f1_gain'])) < 1e-12
    for file, count in [('paired', 360), ('shifts', 240), ('oracle_summary', 132)]:
        table = read(out / (file+'.csv'))
        assert len(table) == count
        for row in table:
            metric, sim = row['metric'], row['simulation']
            scales = KS if row['k'] == 'mean_over_k' else [row['k']]

            def value(g, sid, k):
                if file == 'oracle_summary':
                    return float(oracle[g, sid, k][metric])
                a = idx[g, sid, k, row['arm'], row['mode']]
                b = idx[g, sid, k, 'M', 'fixed']
                return float(a[metric]) - float(b[metric])

            def one_image(g, sid):
                return sum(value(g, sid, k) for k in scales) / len(scales)

            verify_stats(row, [one_image(sim, sid)-(one_image('down', sid) if file == 'shifts' else 0.)
                               for sid in IDS])
    old = read(F04 / 'results/source_paired.csv')
    paired = read(out / 'paired.csv')
    for row in old:
        scale = row['scale'].replace('image_mean_over_k', 'mean_over_k')
        match, = [r for r in paired if (r['k'], r['mode'], r['metric'], r['simulation'], r['arm'])
                  == (scale, row['mode'], row['metric'], 'down', 'highB')]
        assert all(abs(float(row[m])-float(match[m])) < 1e-12 for m in ('mean', 'lo', 'hi'))
    diag = json.loads((out / 'diagnosis.json').read_text())
    for g in SIMS:
        statuses = []
        for mode, k in [('fixed','mean_over_k'), ('fixed','1.44'), ('fixed','2.56'), ('equal','mean_over_k')]:
            effects = {r['metric']:float(r['mean']) for r in paired if
                       (r['simulation'], r['arm'], r['mode'], r['k']) == (g, 'B', mode, k)}
            passed = effects['thin_dice'] > 0 and effects['cl_dice'] < 0 and effects['skel_precision'] < 0
            assert passed == diag[g]['checks'][mode+'_'+k]['passed']
            statuses.append(passed)
        assert diag[g]['matched_mean'] == statuses[0] and diag[g]['stable'] == all(statuses)
    target = read(out / 'targets.csv')
    target_scores = read(F04 / 'results/scores.csv')
    assert len(target) == 10
    for row in target:
        grouped = defaultdict(list)
        for r in target_scores:
            if r['dataset'] == row['dataset'] and r['reader'] == '1' and r['arm'] in ('B', 'M'):
                grouped[r['subject']].append(float(r[row['metric']]) * (1 if r['arm']=='B' else -1))
        verify_stats(row, [sum(grouped[key])*2/len(grouped[key]) for key in sorted(grouped)])
    batches = read(out / 'batches.csv')
    ref = read(F04 / 'posthoc/objective.csv')
    assert len(batches) == 1500
    for g in SIMS:
        part = [r for r in batches if r['simulation']==g]
        assert list(map(lambda r:int(r['batch']), part)) == list(range(1,501))
        for i, r in enumerate(part):
            for arm in 'ABM':
                assert abs(float(r[arm]) - (float(r[arm+'_bce']) + float(r[arm+'_dice_loss']))/2) < 1e-6
                if g == 'down':
                    assert all(abs(float(r[arm+s])-float(ref[i][arm+s])) < 1e-6 for s in ('','_bce','_dice_loss'))
        for row in read(out / 'objective_summary.csv'):
            if row['simulation'] != g:
                continue
            suffix = '' if row['loss']=='total' else '_'+row['loss']
            for arm in 'ABM':
                assert abs(float(row[arm])-np.mean([float(r[arm+suffix]) for r in part])) < 1e-12
            assert int(row['B_lower']) == sum(float(r['B'+suffix]) < float(r['M'+suffix]) for r in part)
    print('OK: hashes, 1080 scores, 180 bounds, 742 paired summaries, 1500 batches, F04 anchors and decision')


def check_cache(out, cache):
    from measure import checked_source
    from oracle import oracle_bounds
    assert digest(cache / 'views.json') == digest(out / 'views.json')
    oracle = {(r['simulation'],r['image_id'],r['k']):r for r in read(out / 'oracle.csv')}
    for sid, d in checked_source(cache):
        for i, g in enumerate(SIMS):
            for j, k in enumerate(KS):
                r = oracle[g, sid, k]
                found = oracle_bounds(d['a'][i,j], d['b'][i,j], d['gt'], d['fov'])
                assert all(abs(float(r[m])-value) < 1e-12 for m, value in found.items())
    print('OK: 20 cache digests, paired views and all per-image oracle bounds')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=ROOT / 'results')
    parser.add_argument('--cache', type=Path)
    args = parser.parse_args()
    check_results(args.results)
    if args.cache:
        check_cache(args.results, args.cache)
