"""F04c: image differences, subject summaries, Holm family and frozen decision."""
from pathlib import Path
import argparse
from collections import defaultdict
import json
import shutil

import numpy as np
from scipy.stats import wilcoxon
from evaluate_c import METRICS, PAIRS, anchors
from source_choice import ROOT, read, write, dump, sha, stage, chosen, ensure, MET
from analyze_hf import paired


def contrast(scores):
    index = defaultdict(dict)
    fields = ('dataset','image_id','subject','k','reader')
    for r in scores:
        methods = index[tuple(r[k] for k in fields)]
        key = r['arm'],r['mode']
        ensure(key not in methods,'duplicate observation')
        methods[key] = r
    ensure(len(index)==156 and all(len(v)==34 for v in index.values()), 'coverage')
    rows = []
    for key, methods in index.items():
        for mode in ('fixed','equal'):
            for a,b in PAIRS:
                if mode=='equal' and ({a,b}&{'plus','minus','no_refill'}):
                    continue
                l,r = (methods[(m,'fixed' if m=='M' else mode)] for m in (a,b))
                values = {m:float(l[m])-float(r[m]) for m in METRICS}
                if mode=='equal':
                    ensure(values['area']==0,'changed budget')
                rows.append(dict(**dict(zip(fields,key)),mode=mode,arm=a,ref=b,**values))
    return rows


def primary(stats, subjects):
    tests = []
    for row in stats:
        if (row['arm']=='selected' and row['ref'] in ('M','spatial') and row['metric'] in MET
                and row['mode']=='fixed' and row['dataset']!='DRIVE' and row['reader']==1):
            values = np.array([x[row['metric']] for x in subjects
                               if all(row[k]==x[k] for k in ('dataset','arm','ref','mode','reader','scale'))])
            ensure(len(values)==row['n'], 'units')
            p = float(wilcoxon(values,alternative='two-sided',zero_method='wilcox',method='auto').pvalue
                      if np.any(values) else 1.)
            passed = row['mean']>0 if row['metric']=='thin_dice' else row['mean']>=0
            tests.append(dict(**row,p=p,p_holm=None,passed=bool(passed)))
    ensure(len(tests)==12,'test family')
    running = 0
    for j,r in enumerate(sorted(tests,key=lambda r:r['p'])):
        running=max(running,min(1.,(len(tests)-j)*r['p']))
        r['p_holm']=running
    return tests


def connection_table(logs):
    groups = defaultdict(list)
    for r in logs:
        groups[r['dataset'],r['mode'],r['arm']].append(r)
    rows = []
    for (ds,mode,name),block in groups.items():
        sums={k:sum(int(x[k]) for x in block) for k in
              ('added','removed','skipped','split_components','extra_fragments','vanished_components',
               'lost_pairs','retained_pairs','budget_gap','replays')}
        rows.append(dict(dataset=ds,mode=mode,arm=name,views=len(block),
                         views_split=sum(int(x['split_components'])>0 for x in block),
                         views_veto=sum(int(x['skipped'])>0 for x in block),**sums))
    return rows


def summarize(folder,cache,source):
    rule=chosen(source)
    meta=json.loads((cache/'audit.json').read_text(encoding='utf-8'))
    ensure(meta['frozen']==sha(source/'frozen.json') and meta['rule']==rule.name
           and meta['script']==sha(ROOT/'evaluate_c.py'),'changed protocol')
    for name,ref in meta['files'].items():
        ensure(sha(cache/name)==ref,name)
        shutil.copyfile(cache/name,folder/name)
    shutil.copyfile(cache/'audit.json',folder/'audit.json')
    scores=read(folder/'scores.csv')
    stats,people,_ = paired(contrast(scores), METRICS, ('arm','ref'))
    tests=primary(stats,people)
    full=all(r['passed'] for r in tests)
    verdict=dict(rule=rule.name,passed=full,passed_checks=sum(r['passed'] for r in tests),
                 failed=[f"{r['dataset']}:{r['ref']}:{r['metric']}" for r in tests if not r['passed']],
                 action='repeat_seeds' if full else 'retain_M')
    write(folder/'paired.csv',stats)
    write(folder/'subjects.csv',people)
    write(folder/'primary.csv',tests)
    write(folder/'component_totals.csv',connection_table(read(folder/'connectivity.csv')))
    dump(folder/'decision.json',verdict)
    print(len(stats),'summaries',len(people),'paired observations',verdict)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'source')
    p.add_argument('--cache',type=Path,default=ROOT/'.cache')
    p.add_argument('--out',type=Path,default=ROOT/'results')
    a=p.parse_args()
    stage(a.out,summarize,a.cache,a.source)
