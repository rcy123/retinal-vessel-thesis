"""Verify published F04b2 tables using only their numeric records and checksums."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
N = {'DRIVE': 20, 'CHASEDB1': 14, 'STARE': 20}
TARGETS = ('CHASEDB1', 'STARE')
ARMS = ('B', 'highB', 'line', 'uniform', 'radial', 'spatial')
PAIRS = [(a, 'M') for a in ARMS] + [('line', a) for a in ARMS if a != 'line']
CASE = ('dataset', 'image_id', 'subject', 'k')
GROUP = ('dataset', 'reader', 'mode', 'scale')


def key(row, fields):
    return tuple(row[f] for f in fields)


def close(a, b):
    assert abs(float(a)-float(b)) < 1e-10, (a, b)


def table(path, fields):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {key(r, fields): r for r in rows}
    assert len(index) == len(rows), f'Duplicates in {path.name}'
    return index


def provenance(out):
    manifest = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    audit = json.loads((out/'audit.json').read_text(encoding='utf-8'))
    assert manifest['design'] == audit['design'] == hashlib.sha256((ROOT/'研究方案.md').read_bytes()).hexdigest()
    for path, hashes in ((ROOT, manifest['code']), (out, manifest['results']), (ROOT, audit['source_code'])):
        for name, expected in hashes.items():
            assert hashlib.sha256((path/name).read_bytes()).hexdigest() == expected, name
    assert audit['anchors']['values'] == 2160 and audit['anchors']['max_abs_error'] < 1e-12


def budget(row, high):
    for part, n, good in [('add', 'added', 'correct_add'), ('drop', 'removed', 'correct_drop')]:
        total, hits = int(high[n]), int(high[good])
        b = total // 2
        assert (total, hits, b) == tuple(int(row[part+'_'+s]) for s in ('n','all_correct','budget'))
        assert 0 <= hits <= total
        expected = hits*b/total if total else 0.
        close(row[part+'_random_correct'], expected)
        for arm in ('line','radial','center'):
            count = int(row[part+'_'+arm+'_correct'])
            assert max(0, b+hits-total) <= count <= min(hits,b)
        row[part+'_advantage'] = int(row[part+'_line_correct']) - expected
    for name in ('budget','line_correct','center_correct','radial_correct','random_correct'):
        close(row[name], float(row['add_'+name])+float(row['drop_'+name]))
    for arm in ('random','center','radial'):
        close(row['line_vs_'+arm], int(row['line_correct'])-float(row[arm+'_correct']))
    b = int(row['budget'])
    close(row['accuracy_gain'], float(row['line_vs_random'])/b if b else 0.)


def reconstruct(out, metrics, quota_metrics):
    gates = table(out/'gates.csv', CASE)
    scores = table(out/'scores.csv', CASE+('reader','arm','mode'))
    quotas = table(out/'selection.csv', CASE+('reader','mode'))
    assert (len(gates), len(scores), len(quotas)) == (108,2028,312)
    delta, selected = defaultdict(list), defaultdict(list)
    for ident, gate in gates.items():
        ds, sid, subject, k = ident
        if ds == 'DRIVE':
            assert sid == subject and 21 <= int(sid) <= 40 and k in ('1.44','1.96','2.56')
        if ds == 'CHASEDB1':
            assert sid in (f'Image_{subject}L', f'Image_{subject}R')
        amount, uniform = float(gate['line_l1']), float(gate['uniform_l1'])
        rel = abs(amount-uniform)/max(amount,1e-12)
        assert rel < 1e-5 and 0 <= float(gate['c']) <= 1.
        close(gate['l1_rel_error'], rel)
        for reader in (('1',) if ds == 'DRIVE' else ('1','2')):
            base = scores[ident+(reader,'M','fixed')]
            for mode in ('fixed','equal'):
                arms = {a:scores[ident+(reader,a,mode)] for a in ARMS}
                arms['M'] = base
                for arm, r in arms.items():
                    assert int(r['area'])-int(base['area']) == int(r['added'])-int(r['removed'])
                    if mode == 'equal' and arm != 'M':
                        assert r['area'] == base['area'] and 0 < int(r['used']) <= int(r['tied'])
                    else:
                        assert float(r['cutoff']) == .5
                q = quotas[ident+(reader,mode)]
                budget(q, arms['highB'])
                for scale in (('all',k) if ds == 'DRIVE' else ('all',)):
                    group = ds, reader, mode, scale
                    selected[group+(subject,)].append([float(q[m]) for m in quota_metrics])
                    for a,b in PAIRS:
                        delta[group+(a,b,subject)].append([float(arms[a][m])-float(arms[b][m]) for m in metrics])
    return delta, selected


def verify_table(raw, units, summary, metrics):
    assert set(raw) == set(units)
    groups = defaultdict(dict)
    for ident, rows in raw.items():
        ds, _, _, scale = ident[:4]
        assert len(rows) == (3 if ds=='DRIVE' and scale=='all' else 2 if ds=='CHASEDB1' else 1)
        values = np.mean(rows, axis=0)
        np.testing.assert_allclose(values, [float(units[ident][m]) for m in metrics], rtol=0, atol=1e-12)
        groups[ident[:-1]][ident[-1]] = values
    assert len(summary) == len(groups)*len(metrics)
    for group, people in groups.items():
        n = N[group[0]]
        assert len(people) == n
        x = np.array([people[s] for s in sorted(people)])
        draws = np.random.default_rng(0).choice(n, size=(5000,n))
        intervals = np.quantile(x[draws].mean(axis=1), [.025,.975], axis=0)
        for j, m in enumerate(metrics):
            record = summary[group+(m,)]
            assert int(record['n']) == n
            v = x[:,j]
            close(record['mean'], v.mean())
            close(record['lo'], intervals[0,j])
            close(record['hi'], intervals[1,j])
            assert tuple(int(record[z]) for z in ('positive','negative','tied')) == (
                sum(v>0), sum(v<0), sum(v==0))
    return groups


def primary_tests(out, groups, pairs, metrics):
    tests = table(out/'primary.csv', GROUP+('arm','ref','metric'))
    assert len(tests) == 8
    ps = []
    for ds in TARGETS:
        for ref in ('uniform','spatial'):
            group = (ds,'1','fixed','all','line',ref)
            for m in ('thin_dice','cl_dice'):
                item = group+(m,)
                row = tests[item]
                assert all(row[k] == value for k,value in pairs[item].items())
                x = np.array([v[metrics.index(m)] for v in groups[group].values()])
                p = wilcoxon(x, alternative='two-sided', zero_method='wilcox').pvalue if np.any(x) else 1.
                close(row['p'], p)
                ps.append((p, float(row['p_holm'])))
    p, adjusted = np.array(sorted(ps)).T
    np.testing.assert_allclose(adjusted, np.minimum(1., np.maximum.accumulate(p*np.arange(8,0,-1))),
                               rtol=0, atol=1e-12)


def decisions(out, pairs, selected):
    result = json.loads((out/'decision.json').read_text(encoding='utf-8'))
    both = {'thin_dice':'>0','cl_dice':'>0'}
    rules = {
        'replication': ('highB','M',dict(thin_dice='>0',cl_dice='<0',skel_precision='<0')),
        'location': ('line','uniform',both), 'frequency': ('line','spatial',both),
        'practical': ('line','M',dict(thin_dice='>0',cl_dice='>=0',f1='>=0')),
        'quota': (None,None,dict(line_vs_random='>0',line_vs_center='>0'))}
    assert set(rules) == set(result['checks'])
    outcomes = {}
    for name, (a,b,signs) in rules.items():
        check = result['checks'][name]
        criteria = {(r['dataset'],r['metric']):r for r in check['criteria']}
        domains = N if name == 'replication' else TARGETS
        assert len(criteria) == len(check['criteria']) == len(domains)*len(signs)
        for ds in domains:
            group = ds,'1','fixed','all'
            for metric, sign in signs.items():
                row = criteria[ds,metric]
                assert row['sign'] == sign and row.get('arm') == a and row.get('ref') == b
                source = selected[group+(metric,)] if a is None else pairs[group+(a,b,metric)]
                value = float(source['mean'])
                close(row['value'], value)
                assert row['passed'] == {'>0':value>0, '<0':value<0, '>=0':value>=0}[sign]
        outcomes[name] = all(r['passed'] for r in criteria.values())
        assert outcomes[name] == check['passed']
    assert result['candidate_passed'] == all(outcomes[n] for n in ('location','frequency','practical'))
    print('Decision checks', outcomes)


def verify(out):
    provenance(out)
    units = table(out/'subjects.csv', GROUP+('arm','ref','subject'))
    quota_units = table(out/'quota_subjects.csv', GROUP+('subject',))
    pairs = table(out/'paired.csv', GROUP+('arm','ref','metric'))
    selection = table(out/'quota_summary.csv', GROUP+('metric',))
    metrics = list(next(iter(units.values())))[7:]
    qmetrics = list(next(iter(quota_units.values())))[5:]
    assert (len(pairs),len(selection)) == (2112,208)
    raw, qraw = reconstruct(out, metrics, qmetrics)
    groups = verify_table(raw, units, pairs, metrics)
    verify_table(qraw, quota_units, selection, qmetrics)
    primary_tests(out, groups, pairs, metrics)
    decisions(out, pairs, selection)
    print('OK: checksums, 108 gates, 2028 scores, 312 quotas, 2320 summaries and 8 Holm tests')


def verify_posthoc(out, post):
    audit = json.loads((post/'audit.json').read_text(encoding='utf-8'))
    assert audit['plan'] == hashlib.sha256((ROOT/'事后核验方案.md').read_bytes()).hexdigest()
    for folder, label in [(out,'inputs'), (post,'results'), (ROOT,'code')]:
        for name, expected in audit[label].items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == expected
    fields = CASE+('reader','mode')
    q = table(out/'selection.csv', fields)
    main = table(out/'scores.csv', fields+('arm',))
    scores = table(post/'scores.csv', fields+('arm',))
    units = table(post/'subjects.csv', GROUP+('arm','ref','subject'))
    pairs = table(post/'paired.csv', GROUP+('arm','ref','metric'))
    assert (len(scores),len(pairs)) == (1248, 960)
    measures = list(next(iter(units.values())))[7:]
    data = defaultdict(list)
    n = 0
    for ident, counts in q.items():
        ds, sid, sub, k, reader, mode = ident
        avg = main[ident[:-1]+('fixed','M')]
        refs = dict(M=avg, highB=main[ident+('highB',)])
        line = scores[ident+('line_rank',)]
        for which in ('line','center','radial','same'):
            name = which+'_rank'
            arm = scores[ident+(name,)]
            assert int(arm['added']) == int(counts['add_budget'])
            assert int(arm['removed']) == int(counts['drop_budget'])
            assert int(arm['area'])-int(avg['area']) == int(arm['added'])-int(arm['removed'])
            if which != 'same':
                for sign in ('add','drop'):
                    assert arm['correct_'+sign] == counts[sign+'_'+which+'_correct']
                    n += 1
            else:
                assert line['correct_add']==arm['correct_add']
            if which != 'line':
                refs[name] = arm
        for ref, old in refs.items():
            for scale in (('all',k) if ds=='DRIVE' else ('all',)):
                key = ds,reader,mode,scale,'line_rank',ref,sub
                data[key].append([float(line[m])-float(old[m]) for m in measures])
    assert n == audit['quota_checks'] == 1872
    verify_table(data, units, pairs, measures)
    print('OK: 1248 post-hoc scores, 1872 matched counts, 960 paired statistics')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, default=ROOT/'results')
    parser.add_argument('--posthoc', type=Path)
    args = parser.parse_args()
    verify(args.directory)
    if args.posthoc:
        verify_posthoc(args.directory,args.posthoc)
