"""Independently verify F04's paired aggregation and frozen screening rule."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
GROUP = ('dataset', 'reader', 'family', 'mode', 'candidate', 'ref')
METRICS = ('thin_dice', 'f1', 'cl_dice')
IMAGES_PER_SUBJECT = {'CHASEDB1': 2, 'STARE': 1}
SUBJECT_COUNTS = {'CHASEDB1': 14, 'STARE': 20}


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return tuple(row[column] for column in GROUP)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def check(path):
    scores = read(path / 'scores.csv')
    subjects = read(path / 'subject.csv')
    image = read(path / 'differences.csv')
    pairs = read(path / 'paired.csv')
    primary = read(path / 'primary.csv')
    assert {r['dataset'] for r in scores} == set(SUBJECT_COUNTS)
    assert {r['reader'] for r in scores} == {'1', '2'}
    counts = Counter((r['dataset'], r['reader'], r['arm']) for r in scores)
    for (dataset, _, _), count in counts.items():
        assert count == SUBJECT_COUNTS[dataset] * IMAGES_PER_SUBJECT[dataset]
    arm_set = {'A', 'B', 'M', 'split', 'cal', 'spatial', 'tied', 'band', 'switch', 'physical',
               'global', 'tied_g', 'band_g'}
    for dataset in SUBJECT_COUNTS:
        for reader in ('1', '2'):
            assert arm_set <= {arm for ds, ref, arm in counts if ds == dataset and ref == reader}
    units = defaultdict(list)
    for row in image:
        units[key(row), row['subject']].append(row)
    vectors = defaultdict(dict)
    fields = sorted({r['metric'] for r in pairs})
    for row in subjects:
        group, subject = key(row), row['subject']
        data = units.pop((group, subject))
        assert len(data) == len({r['image_id'] for r in data}) == IMAGES_PER_SUBJECT[group[0]]
        values = np.array([float(row[name]) for name in fields])
        expected = np.mean([[float(r[name]) for name in fields] for r in data], axis=0)
        close(values, expected)
        assert subject not in vectors[group]
        vectors[group][subject] = values
    assert not units
    paired_index = {}
    for row in pairs:
        group, metric = key(row), row['metric']
        values = vectors[group]
        x = np.array([values[subject][fields.index(metric)] for subject in sorted(values)])
        assert len(x) == int(row['n']) == SUBJECT_COUNTS[group[0]]
        close(float(row['mean']), x.mean())
        assert tuple(map(int, (row['positive'], row['negative'], row['tied']))) == (
            int((x > 0).sum()), int((x < 0).sum()), int((x == 0).sum()))
        assert float(row['lo']) <= float(row['hi'])
        assert (group, metric) not in paired_index
        paired_index[group, metric] = row
    tests = []
    passed = True
    expected = {(dataset, ref, metric) for dataset in SUBJECT_COUNTS
                for ref in ('tied', 'M') for metric in METRICS}
    assert len(primary) == 12
    assert len([row for row in pairs if row['p'] != '']) == 12
    for row in primary:
        group, metric = key(row), row['metric']
        dataset, reader, _, mode, candidate, ref = group
        assert reader == '1' and mode == 'fixed' and candidate == 'band'
        expected.remove((dataset, ref, metric))
        for field in ('mean', 'lo', 'hi', 'p', 'p_holm'):
            close(float(row[field]), float(paired_index[group, metric][field]))
        values = vectors[group]
        x = np.array([values[subject][fields.index(metric)] for subject in sorted(values)])
        n = len(x)
        pick = np.random.default_rng(0).integers(0, n, size=(5000, n))
        close([float(row['lo']), float(row['hi'])], np.percentile(x[pick].mean(axis=1), [2.5, 97.5]))
        nonzero = x[x != 0]
        p = float(wilcoxon(nonzero, alternative='two-sided', method='auto').pvalue) if nonzero.size else 1.
        close(float(row['p']), p)
        tests.append((p, float(row['p_holm'])))
        mean = float(row['mean'])
        passed &= mean > 0 if metric == 'thin_dice' else mean >= 0
    assert not expected
    adjusted = 0.
    for i, (p, reported) in enumerate(sorted(tests)):
        adjusted = max(adjusted, min(1., p * (len(tests) - i)))
        close(reported, adjusted)
    gate = json.loads((path / 'gate.json').read_text(encoding='utf-8'))
    assert gate['passed'] is passed
    print(f'Passed: {len(scores)} image scores, {len(image)} image differences, {len(subjects)} '
          f'subject differences, {len(pairs)} paired summaries, 12 bootstrap/Wilcoxon/Holm checks.')
    print(f'Frozen candidate gate: {passed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, nargs='?', default=HERE / 'results')
    check(parser.parse_args().results)
