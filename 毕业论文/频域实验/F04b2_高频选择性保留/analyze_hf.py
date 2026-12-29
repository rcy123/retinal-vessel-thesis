"""Pair F04b2 contrasts by image, average within subject, then bootstrap."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import scipy
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
TARGETS = ('CHASEDB1', 'STARE')
N = {'DRIVE': 20, 'CHASEDB1': 14, 'STARE': 20}
ARMS = ('B', 'highB', 'line', 'uniform', 'radial', 'spatial')
PAIRS = [(a, 'M') for a in ARMS] + [('line', a) for a in ARMS if a != 'line']
MET = ('thin_dice','skel_precision','skel_recall','cl_dice','f1','eq_dice',
       'skel_uncovered','far_both','area','skeleton','added','removed')
SEL = ('budget','line_correct','radial_correct','center_correct','random_correct',
       'line_vs_random','line_vs_center','line_vs_radial','accuracy_gain',
       'add_advantage','drop_advantage','add_budget','drop_budget')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def paired(rows, columns, contrast):
    """All paired data first enter as one record per image, condition and label."""
    groups = defaultdict(lambda:defaultdict(list))
    for row in rows:
        ds = row['dataset']
        keys = (ds, int(row['reader']), row['mode'], *(row[k] for k in contrast))
        v = [float(row[k]) for k in columns]
        groups[keys+('all',)][row['subject']].append(v)
        if ds == 'DRIVE':
            groups[keys+(row['k'],)][row['subject']].append(v)
    table, units, tests = [], [], []
    for keys, unit in groups.items():
        ds, reader, mode, *labels, scale = keys
        ids = sorted(unit)
        size = 3 if ds == 'DRIVE' and scale == 'all' else 2 if ds == 'CHASEDB1' else 1
        if len(unit) != N[ds] or any(len(v) != size for v in unit.values()):
            raise ValueError(keys)
        x = np.array([np.mean(unit[sid], axis=0) for sid in ids])
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite observations')
        header = dict(dataset=ds, reader=reader, mode=mode, scale=scale, **dict(zip(contrast, labels)))
        units.extend(dict(**header, subject=sid, **dict(zip(columns, row))) for sid, row in zip(ids, x))
        indices = np.random.default_rng(0).integers(0, len(x), (5000, len(x)))
        # Use resampling multiplicities so that the same draw is paired across all endpoints.
        counts = np.array([np.bincount(r, minlength=len(x)) for r in indices])
        low, high = np.percentile(counts @ x / len(x), [2.5,97.5], axis=0)
        for j, field in enumerate(columns):
            a = x[:, j]
            record = dict(**header, metric=field, n=len(a), mean=a.mean(), lo=low[j], hi=high[j],
                          positive=int((a>0).sum()), negative=int((a<0).sum()), tied=int((a==0).sum()))
            table.append(record)
            if (ds in TARGETS and reader==1 and mode=='fixed' and labels in
                    (['line','uniform'],['line','spatial']) and field in ('thin_dice','cl_dice')):
                p = float(wilcoxon(a, alternative='two-sided', zero_method='wilcox', method='auto').pvalue
                          if np.any(a) else 1.)
                tests.append(dict(**record, p=p, p_holm=None))
    return table, units, tests


def differences(rows):
    fields = ('dataset','image_id','subject','k','reader')
    idx = defaultdict(dict)
    for r in rows:
        key = tuple(r[k] for k in fields)
        slot = r['arm'], r['mode']
        if slot in idx[key]:
            raise ValueError('duplicate')
        idx[key][slot] = r
    if len(idx) != 156:
        raise ValueError('Incomplete cases')
    result = []
    for keys, methods in idx.items():
        for mode in ('fixed','equal'):
            for arm, ref in PAIRS:
                lhs, rhs = methods[arm, mode], methods[ref, mode if ref != 'M' else 'fixed']
                d = {m:float(lhs[m])-float(rhs[m]) for m in MET}
                if mode == 'equal' and d['area'] != 0:
                    raise ValueError('Equal-area discrepancy')
                result.append(dict(**dict(zip(fields,keys)), mode=mode, arm=arm, ref=ref, **d))
    return result


def decide(pairs, selection):
    values = {(r['dataset'], r['arm'], r['ref'], r['metric']):float(r['mean'])
              for r in pairs if r['reader']==1 and r['scale']=='all' and r['mode']=='fixed'}
    picks = {(r['dataset'], r['metric']):float(r['mean']) for r in selection
             if r['reader']==1 and r['scale']=='all' and r['mode']=='fixed'}
    def group(rows):
        return dict(passed=all(r['passed'] for r in rows), criteria=rows)
    def test(arm, ref, rules, domains=TARGETS):
        rows = []
        for ds in domains:
            for metric, sign in rules.items():
                v = values[ds,arm,ref,metric]
                ok = {'>':v>0,'<':v<0,'>=':v>=0}[sign]
                rows.append(dict(dataset=ds, arm=arm, ref=ref, metric=metric,
                                 sign=sign+'0', value=v, passed=ok))
        return group(rows)
    both = dict(thin_dice='>',cl_dice='>')
    checks = dict(
        replication=test('highB','M',dict(thin_dice='>',skel_precision='<',cl_dice='<'),N),
        location=test('line','uniform',both),
        frequency=test('line','spatial',both),
        practical=test('line','M',dict(thin_dice='>',cl_dice='>=',f1='>=')),
        quota=group([dict(dataset=ds,metric=m,sign='>0',value=picks[ds,m],passed=picks[ds,m]>0)
                     for ds in TARGETS for m in ('line_vs_random','line_vs_center')]))
    return dict(candidate_passed=all(checks[k]['passed'] for k in ('location','frequency','practical')),
                checks=checks)


def summarize(cache, out):
    meta = json.loads((cache/'audit.json').read_text(encoding='utf-8'))
    if sha(HERE/'研究方案.md') != meta['design']:
        raise ValueError('Plan changed')
    for name, expected in meta['source_code'].items():
        if sha(HERE/name)!=expected:
            raise ValueError(name)
    for name in ('scores.csv','gates.csv','selection.csv','audit.json'):
        shutil.copyfile(cache/name, out/name)
    result = differences(read(out/'scores.csv'))
    pairs, units, tests = paired(result, MET, ('arm','ref'))
    if len(tests) != 8:
        raise ValueError('Incomplete Holm family')
    adj = 0.
    for i, r in enumerate(sorted(tests, key=lambda row:row['p'])):
        adj = max(adj,(8-i)*r['p'])
        r['p_holm'] = min(1.,adj)
    quota_rows = read(out/'selection.csv')
    for row in quota_rows:
        for prefix in ('add','drop'):
            row[prefix+'_advantage'] = float(row[prefix+'_line_correct'])-float(row[prefix+'_random_correct'])
    selected, q_units, _ = paired(quota_rows, SEL, ())
    write(out/'paired.csv',pairs)
    write(out/'subjects.csv',units)
    write(out/'primary.csv',tests)
    write(out/'quota_summary.csv',selected)
    write(out/'quota_subjects.csv',q_units)
    decision = decide(pairs, selected)
    dump(out/'decision.json',decision)
    print({k:check['passed'] for k,check in decision['checks'].items()})
    print(len(units),'subject contrasts',len(pairs),'paired metrics',len(selected),'quota summaries')
    dump(out/'manifest.json',dict(scipy=scipy.__version__,design=meta['design'],
                                   code={p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
                                   results={p.name:sha(p) for p in sorted(out.iterdir())}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE/'.cache')
    parser.add_argument('--out', type=Path, default=HERE/'results')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='hf_analysis_') as tmp:
        stage = Path(tmp)/'data'
        stage.mkdir()
        summarize(args.cache, stage)
        stage.rename(out)
