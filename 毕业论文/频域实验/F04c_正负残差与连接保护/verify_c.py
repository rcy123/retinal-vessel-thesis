"""Recheck F04c choices and intervention records from published tables only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / 'F04b2_高频选择性保留'
DESIGN = '6b6f4b9107dc19cf010d88b2f4feb63194e0ce7fef68e9bf4b3c6ca51f86e36a'
DRIVE = tuple(map(str, range(21, 41)))
SCALES = ('1.44', '1.96', '2.56')
METRICS = ('thin_dice', 'f1', 'cl_dice', 'skel_precision', 'skel_recall')
ANCHORS = (*METRICS, 'eq_dice', 'area', 'far_both')
RULES = [f'{a}_{d}_{p}{m}' for a, d, p, m in
         product(('free','attach'), ('free','core'), (1,2), (1,2))]
BASIC = ('A','B','highB','split','line')
BOTH = ('selected','spatial','matched','raw','same','center','guard','rank','legacy_same','no_core')
FIXED = (*BOTH,'plus','minus','no_refill')
UNPROTECTED = ('raw','legacy_same','rank')
IDENT = ('dataset','image_id','subject','k')
CONTROL = ('available_add','available_drop','requested_add','requested_drop','added',
           'removed','skipped','replays','protected','budget_gap')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_files(directory, hashes):
    for file, expected in hashes.items():
        assert digest(directory / file) == expected, file


def unique(rows, keys):
    data = {tuple(row[k] for k in keys): row for row in rows}
    assert len(data) == len(rows), ('duplicate', keys)
    return data


def close(a, b):
    assert abs(float(a)-float(b)) < 1e-12, (a, b)


def provenance(src, data):
    frozen, audit = load(src/'frozen.json'), load(data/'audit.json')
    assert frozen['design'] == digest(ROOT/'研究方案.md') == DESIGN
    assert frozen['rule'] == audit['rule']
    assert audit['frozen'] == digest(src/'frozen.json')
    assert audit['script'] == digest(ROOT/'evaluate_c.py')
    assert set(frozen['code']) == {'edits.py','connectivity.py','source_choice.py'}
    assert set(frozen['files']) == {'source.csv','ranking.csv','leave_one.csv'}
    assert set(audit['files']) == {'scores.csv','connectivity.csv'}
    check_files(ROOT, frozen['code'])
    check_files(src, frozen['files'])
    check_files(data, audit['files'])
    deps = frozen['dependencies']
    assert len(deps) == 22
    for name, expected in deps.items():
        base = ROOT.parent if name.startswith(PREV.name+'/') else ROOT.parents[1]
        assert digest(base/name) == expected, name
    for d, name in [('results','manifest.json'),('posthoc','audit.json')]:
        meta = load(PREV/d/name)
        check_files(PREV, meta['code'])
        check_files(PREV/d, meta['results'])
    print('OK: frozen design, source and evaluation fingerprints,',
          len(deps), 'upstream hashes and F04b2 manifests')
    return frozen, audit


def source_grid(src, frozen):
    rows = unique(read(src/'source.csv'), ('image_id','k','rule'))
    assert set(rows) == set(product(DRIVE, SCALES, RULES))
    stats = {}
    for name in RULES:
        for sid in DRIVE:
            triplet = [rows[sid,k,name] for k in SCALES]
            for r in triplet:
                assert r['protected'] == '1' and r['replays'] == '0'
                assert int(r['requested_add']) == int(r['available_add'])*int(name[-2])//4
                assert int(r['requested_drop']) == int(r['available_drop'])*int(name[-1])//4
                assert 0 <= int(r['added']) <= int(r['requested_add'])
                if name.startswith('free_'):
                    assert r['added'] == r['requested_add']
                assert int(r['removed'])+int(r['budget_gap']) == int(r['requested_drop'])
                assert int(r['skipped'])+int(r['removed']) <= int(r['available_drop'])
            stats[sid,name] = {m:math.fsum(float(r['d_'+m]) for r in triplet)/3
                               for m in METRICS}

    def ranking(omit=None):
        keep = [i for i in DRIVE if i != omit]
        candidates = []
        for name in RULES:
            vals = {m:math.fsum(stats[i,name][m] for i in keep)/len(keep) for m in METRICS}
            primary = [vals[m] for m in METRICS[:3]]
            candidates.append(dict(rule=name, worst=min(primary), total=sum(primary),
                                   constraints=2-name.split('_').count('free'), **vals))
        return sorted(candidates, key=lambda x:(-x['worst'],-x['total'],x['constraints'],x['rule']))

    def check(expected, row):
        assert row['rule'] == expected['rule']
        for m in ('worst','total','constraints',*METRICS):
            close(row[m],expected[m])

    ranked = ranking()
    for expected, row in zip(ranked, read(src/'ranking.csv'), strict=True):
        check(expected, row)
    assert ranked[0]['rule'] == frozen['rule']
    assert (ranked[0]['worst'] > 0) == frozen['source_positive']
    omitted = unique(read(src/'leave_one.csv'), ('omit',))
    assert set(omitted) == {(i,) for i in DRIVE}
    winners = Counter()
    for sid in DRIVE:
        top = ranking(sid)[0]
        check(top, omitted[sid,])
        winners[top['rule']] += 1
    assert winners == frozen['loo_winners']
    print('OK: 960 source rows, 16 ranked rules, selected', frozen['rule'],
          'worst mean', ranked[0]['worst'], 'leave-one-out winners', dict(winners))
    return rows


def previous(scores, audit):
    checked, largest = 0, 0.
    for folder, arms in [('results',dict(M='M', B='B', line='line', highB='highB')),
                         ('posthoc',dict(line_rank='rank', same_rank='legacy_same'))]:
        for row in read(PREV/folder/'scores.csv'):
            if row['arm'] not in arms:
                continue
            key = tuple(row[k] for k in (*IDENT,'reader','mode')) + (arms[row['arm']],)
            current = scores[key]
            for m in ANCHORS:
                err = abs(float(row[m])-float(current[m]))
                assert err < 1e-12, (key, m, err)
                largest = max(largest, err)
                checked += 1
    assert checked == audit['anchors']['n'] == 13728
    close(largest, audit['anchors']['max_abs_error'])
    print('OK: F04b2 reference values', checked, 'maximum error', largest)


def coverage(scores, logs):
    groups = defaultdict(lambda:defaultdict(set))
    cases = {k[:4] for k in logs}
    for ds, sid, person, scale in cases:
        groups[ds][person].add((sid,scale))
    assert set(groups) == {'DRIVE','CHASEDB1','STARE'} and len(cases)==108
    assert groups['DRIVE'] == {i:{(i,k) for k in SCALES} for i in DRIVE}
    for ds, n, eyes in [('CHASEDB1',14,2), ('STARE',20,1)]:
        assert len(groups[ds]) == n and all(len(g)==eyes for g in groups[ds].values())
        assert len({sid for g in groups[ds].values() for sid,_ in g}) == n*eyes
    expected_scores, expected_logs = set(), set()
    for case in cases:
        for mode, arms in [('fixed',FIXED), ('equal',BOTH)]:
            expected_logs.update(case+(mode,a) for a in arms)
            methods = (*BASIC,*arms,'M') if mode=='fixed' else (*BASIC,*arms)
            for reader in (('1',) if case[0]=='DRIVE' else ('1','2')):
                expected_scores.update(case+(reader,mode,a) for a in methods)
    assert set(scores) == expected_scores and len(scores) == 5304
    assert set(logs) == expected_logs and len(logs) == 2484
    print('OK: 108 inputs (20 x 3, 14 x 2, 20), 5304 scores, 2484 deletion records')


def check_interventions(scores, logs, source, winner):
    totals = defaultdict(Counter)
    for key, r in logs.items():
        ds, sid, person, scale, mode, arm = key
        case = key[:4]
        counts = {k:int(v) for k,v in r.items() if k not in (*IDENT,'mode','arm')}
        assert min(counts.values()) >= 0
        plus, minus = counts['added'], counts['removed']
        skip = counts['skipped']
        protected = arm not in UNPROTECTED
        assert counts['protected'] == int(protected)
        if protected:
            assert counts['split_components']==counts['extra_fragments']==counts['lost_pairs']==0
        else:
            assert skip == 0
            assert (counts['split_components']>0) == (counts['lost_pairs']>0)
            assert counts['split_components'] <= counts['extra_fragments']
        assert plus <= min(counts['requested_add'],counts['available_add'])
        assert minus <= counts['requested_drop']
        assert minus+skip <= counts['available_drop']
        parent = 'B' if arm in ('matched','spatial') else 'highB'
        default = arm in ('rank','guard','legacy_same')
        pa, pd = (2,2) if default else (int(winner[-2]),int(winner[-1]))
        if arm=='matched':
            sel = logs[case+(mode,'selected')]
            assert r['requested_add']==sel['added'] and r['requested_drop']==sel['removed']
        else:
            assert counts['requested_add']==counts['available_add']*pa//4
            assert counts['requested_drop']==counts['available_drop']*pd//4
        if mode=='equal':
            assert plus==minus and r['available_add']==r['available_drop'] and not counts['budget_gap']
        else:
            assert counts['replays']==0
            assert minus+counts['budget_gap']==(0 if arm=='plus' else counts['requested_drop'])
            if arm=='minus':
                assert plus==0
            if arm=='no_refill':
                assert counts['budget_gap']==skip
            elif protected and counts['budget_gap']:
                assert minus+skip==counts['available_drop']
        for reader in (('1',) if ds=='DRIVE' else ('1','2')):
            before = scores[case+(reader,'fixed','M')]
            target = scores[case+(reader,mode,parent)]
            row = scores[case+(reader,mode,arm)]
            assert int(target['area'])-int(before['area']) == counts['available_add']-counts['available_drop']
            assert int(row['area'])-int(before['area'])==plus-minus
            assert 0 <= int(row['correct_add']) <= plus and 0 <= int(row['correct_drop']) <= minus
            fixed_parent = ('selected' if arm in ('raw','same','plus','no_refill','no_core')
                            else 'guard' if arm in ('legacy_same','rank') else None)
            if mode=='fixed' and fixed_parent:
                # Pixel identity is checked when masks exist in evaluate_c.py.
                # The recorded evidence can only check counts and label hits.
                assert logs[case+(mode,fixed_parent)]['added']==r['added']
                assert scores[case+(reader,mode,fixed_parent)]['correct_add']==row['correct_add']
            if ds=='DRIVE' and mode=='fixed' and arm in ('selected','guard'):
                ref = source[sid,scale,winner if arm=='selected' else 'free_free_22']
                assert all(ref[m]==r[m] for m in CONTROL)
                for m in METRICS:
                    close(float(row[m])-float(before[m]),ref['d_'+m])
        totals[mode,arm].update(counts)
    equal = 0
    for key, row in scores.items():
        if key[-2]=='equal':
            assert row['area']==scores[key[:5]+('fixed','M')]['area']
            equal += 1
    assert equal==2340
    print('OK: equal-area rows',equal,'fixed additions and hit counts, source deltas and budgets')
    for mode in ('fixed','equal'):
        for arm in ('selected','raw','guard','rank'):
            s = totals[mode,arm]
            print(mode,arm,*(f'{k}={s[k]}' for k in
                              ('removed','skipped','split_components','lost_pairs','vanished_components')))


def verify(src, data):
    frozen, audit = provenance(src, data)
    source = source_grid(src, frozen)
    scores = unique(read(data/'scores.csv'), (*IDENT,'reader','mode','arm'))
    logs = unique(read(data/'connectivity.csv'), (*IDENT,'mode','arm'))
    coverage(scores, logs)
    previous(scores, audit)
    check_interventions(scores, logs, source, frozen['rule'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'source')
    parser.add_argument('--data', type=Path, default=ROOT/'.cache')
    args = parser.parse_args()
    verify(args.source, args.data)
