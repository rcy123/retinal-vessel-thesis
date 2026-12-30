"""Verify the published, aggregated effects and locked decision without any model files."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from verify_c import ROOT, read, load, digest, check_files, verify, unique
N = {'DRIVE':20, 'CHASEDB1':14, 'STARE':20}
TRIO = ('thin_dice','f1','cl_dice')


def approx(x,y):
    assert abs(float(x)-float(y)) < 1e-11, (x,y)


def check_contrasts():
    out = ROOT/'results'
    by_id = unique(read(out/'scores.csv'), ('dataset','reader','mode','arm','subject','image_id','k'))
    dimensions = ('dataset','reader','mode','scale','arm','ref')
    units = unique(read(out/'subjects.csv'),(*dimensions,'subject'))
    table = unique(read(out/'paired.csv'),(*dimensions,'metric'))
    assert len(units)==7400 and len(table)==6400
    fields = list(next(iter(units.values())))[7:]
    people = defaultdict(list)
    data = defaultdict(dict)
    for ds,r,mode,arm,sub,sid,k in by_id:
        if arm=='M':
            people[ds,sub].append((sid,k))
    for key, row in units.items():
        ds,r,mode,scale,arm,ref,sub = key
        cases = sorted({obs for obs in people[ds,sub] if scale=='all' or obs[1]==scale})
        assert len(cases)==(2 if ds=='CHASEDB1' else 3 if ds=='DRIVE' and scale=='all' else 1)

        def values(label):
            m = 'fixed' if label=='M' else mode
            return np.array([[float(by_id[ds,r,m,label,sub,sid,k][col]) for col in fields]
                             for sid,k in cases])
        v = np.mean(values(arm)-values(ref),axis=0)
        np.testing.assert_allclose(v,[float(row[f]) for f in fields],rtol=0,atol=1e-12)
        data[key[:-1]][sub]=v
    assert len(data)*len(fields)==len(table)
    for k, block in data.items():
        n = N[k[0]]
        assert len(block)==n
        x = np.array([block[t] for t in sorted(block)])
        draws = np.random.default_rng(0).choice(n,size=(5000,n))
        lo,hi = np.quantile(x[draws].mean(axis=1), [.025,.975], axis=0)
        for j, metric in enumerate(fields):
            record = table[k+(metric,)]
            assert int(record['n'])==n
            y = x[:,j]
            approx(record['mean'],y.mean())
            approx(record['lo'],lo[j])
            approx(record['hi'],hi[j])
            assert tuple(int(record[t]) for t in ('positive','negative','tied'))==(
                (y>0).sum(),(y<0).sum(),(y==0).sum())
    tests = unique(read(out/'primary.csv'),(*dimensions,'metric'))
    errors, probabilities = set(), []
    assert len(tests)==12
    for ds in ('CHASEDB1','STARE'):
        for base in ('M','spatial'):
            group=ds,'1','fixed','all','selected',base
            for metric in TRIO:
                row=tests[group+(metric,)]
                assert all(row[k]==v for k,v in table[group+(metric,)].items())
                v=np.asarray([x[fields.index(metric)] for x in data[group].values()])
                p=wilcoxon(v,alternative='two-sided',zero_method='wilcox').pvalue if v.any() else 1.
                approx(p,row['p'])
                probabilities.append((p,float(row['p_holm'])))
                ok=v.mean()>0 if metric=='thin_dice' else v.mean()>=0
                assert str(ok)==row['passed']
                if not ok:
                    errors.add(f'{ds}:{base}:{metric}')
    p,adjusted=np.array(sorted(probabilities)).T
    np.testing.assert_allclose(adjusted,np.minimum(1,np.maximum.accumulate(p*np.arange(12,0,-1))),atol=1e-12)
    verdict=load(out/'decision.json')
    assert set(verdict['failed'])==errors and verdict['passed_checks']==12-len(errors)
    assert verdict['passed']==(not errors) and errors and verdict['action']=='retain_M'
    assert verdict['rule']==load(ROOT/'source/frozen.json')['rule']
    print('OK: 7400 subject pairs, 6400 effects, 12 tests and decision')


def stress_and_rescue():
    s=ROOT/'stress'
    audit=load(s/'audit.json')
    assert audit['script_sha256']==digest(ROOT/'stress.py')
    assert audit['inputs_sha256']==digest(ROOT/'stability_inputs.json')
    assert audit['frozen_sha256']==digest(ROOT/'source/frozen.json')
    assert load(ROOT/'stability_inputs.json')['code_sha256']==digest(ROOT/'stability_inputs.py')
    check_files(s,audit['files'])
    scores=read(s/'scores.csv')
    assert len(scores)==3360
    values=defaultdict(list)
    for r in scores:
        k=tuple(r[x] for x in ('dataset','model','reader','arm','subject'))
        values[k].append(r)
    keys=('dataset','model','reader','arm','ref','metric')
    table=unique(read(s/'paired.csv'),keys)
    assert len(table)==672
    for (ds,model,reader,arm,base,field),r in table.items():
        ids={k[-1] for k in values if k[0]==ds}
        assert len(ids)==N[ds]
        def vec(a):
            return np.array([np.mean([float(z[field]) for z in values[ds,model,reader,a,sid]]) for sid in sorted(ids)])
        delta=vec(arm)-vec(base)
        approx(delta.mean(), r['mean'])
        assert (delta>0).sum()==int(r['positive']) and (delta<0).sum()==int(r['negative'])
    assert all(int(r['split_components'])==0 for r in read(s/'connectivity.csv'))
    rescue=load(ROOT/'rescue/audit.json')
    assert rescue['script']==digest(ROOT/'rescue.py')
    check_files(ROOT/'rescue',rescue['outputs'])
    check_files(ROOT/'results',rescue['inputs'])
    for r in read(ROOT/'rescue/summary.csv'):
        if r['dataset']!='DRIVE':
            assert int(r['protected_split_components'])==0
            if r['protected']=='selected':
                assert r['changed_cases']==r['skipped']=='0'
    history=load(ROOT/'history/audit.json')
    assert history['code_sha256']==digest(ROOT/'historical.py')
    assert history['scores_sha256']==digest(ROOT/'results/scores.csv')
    check_files(ROOT.parents[1],history['upstream_sha256'])
    comparison=read(ROOT/'history/comparison.csv')
    assert len(comparison)==506 and all(x['dominates_both']=='False' for x in comparison)
    print('OK: 672 stress contrasts, rescue counts and 506 historical comparisons')


def deployment():
    old=unique(read(ROOT/'results/scores.csv'),('dataset','reader','mode','arm','image_id','k'))
    reference={(ds,sid,reader):r for (ds,reader,mode,arm,sid,k),r in old.items()
               if ds!='DRIVE' and arm=='M' and mode=='fixed'}
    d=ROOT/'deployment'
    rt=read(d/'runtime.csv')
    meta=load(d/'deployment.json')
    assert len(rt)==48
    assert sum(int(r['mask_difference']) for r in rt)==meta['changed_pixels']
    real=unique(read(d/'metrics.csv'),('dataset','image_id','reader'))
    assert len(real)==96
    for key,r in real.items():
        for m in TRIO:
            approx(float(r[m])-float(reference[key][m]),r['d_'+m])
    for m in TRIO:
        approx(max(abs(float(r['d_'+m])) for r in real.values()),meta['max_metric_change'][m])
    baseline=unique(read(ROOT/'results/primary.csv'),('dataset','ref','metric'))
    predictions=read(ROOT/'replay/scores.csv')
    assert len(predictions)==144
    for r in predictions:
        if r['arm']=='M':
            for m in TRIO:
                approx(r[m],real[r['dataset'],r['image_id'],'1'][m])
    decisions=unique(read(ROOT/'replay/directions.csv'),('dataset','ref','metric'))
    assert set(decisions)==set(baseline)
    for key,row in decisions.items():
        ds,ref,m=key
        arms=defaultdict(list)
        for x in predictions:
            if x['dataset']==ds:
                arms[x['arm']].append(float(x[m]))
        actual = np.mean(arms['selected'])-np.mean(arms[ref])
        approx(row['rgb'],actual)
        approx(row['archived'],baseline[key]['mean'])
        passed=actual>0 if m=='thin_dice' else actual>=0
        assert str(passed)==row['passed']==baseline[key]['passed'] and row['agrees']=='True'
    print('OK: 48 RGB replays, 96 metrics records, 12/12 screening directions reproduced')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    verify(ROOT/'source',ROOT/'results')
    check_contrasts()
    stress_and_rescue()
    deployment()
    if (ROOT/'manifest.json').exists():
        check_files(ROOT,load(ROOT/'manifest.json')['files'])
        print('OK: published file digests')
