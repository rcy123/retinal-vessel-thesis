"""Frozen F04c interventions, including traceable connectivity checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import time

import cv2
import numpy as np

from edits import Inputs, Pool, Rule, PREV
from connectivity import split_audit
from source_choice import (DS, MET, EXTRA, ROOT, DEFAULT_CACHE, cases, chosen, ensure, stage,
                           sha, write, read, dump, geometry, distance, pred, measures)
from mechanism import components, structure

BASIC = ('M','A','B','highB','split','line')
PAIRS = [('selected',b) for b in ('M','spatial','matched','raw','same','center','guard','highB',
                                 'split','line','A','B','rank','no_refill','plus','minus','no_core')]
PAIRS += [('guard','rank'),('rank','legacy_same'),('guard','M'),('rank','M'),('M','A'),('M','B'),
          ('M','split'),('spatial','M'),('plus','M'),('minus','M'),('no_refill','raw')]
ATTACHED = ('selected','guard','rank','raw','same','no_refill','spatial','matched','legacy_same',
            'center','plus','minus','no_core')
METRICS = (*MET,*EXTRA,'eq_dice','far_both','area','skeleton','split_groups','merge_groups',
           'restored_groups','unmerged_groups','skel_uncovered','correct_add','correct_drop')


def edits_for(pool, spatial, rule):
    p = pool.apply
    result = p(rule)
    yield 'selected', result
    n = result[-1]
    yield 'spatial', spatial.apply(rule)
    yield 'matched', spatial.apply(rule,count=(n['added'],n['removed']))
    yield 'raw', p(rule,protect=False)
    yield 'same', p(rule,same=True)
    yield 'center', p(rule,center=True)
    yield 'guard', p(Rule())
    yield 'rank', p(Rule(),protect=False)
    yield 'legacy_same', p(Rule(),protect=False,same=True)
    yield 'no_core', p(Rule(rule.attach,False,rule.plus,rule.minus))
    if pool.mode=='fixed':
        yield 'plus', p(rule,operation='plus')
        yield 'minus', p(rule,operation='minus')
        yield 'no_refill', p(rule,refill=False)


def evaluate(sample, rule):
    ds, sid, k, fov = (sample[t] for t in ('dataset','image_id','k','fov'))
    scale = 1. if ds=='DRIVE' else k
    header = dict(dataset=ds,image_id=sid,subject=sample['subject'],k=k)
    x = Inputs(sample['a'],sample['b'],fov)
    base = x.base
    old = SimpleNamespace(mask=base,cc=components(base))
    geoms = [geometry(g,fov,scale) for g in sample['refs']]
    truth = [components(gm[0]) for gm in geoms]
    remote = distance(np.logical_or.reduce([gm[0] for gm in geoms])) > 2*scale
    scores, audit = [], []

    def measure(mask,arm,mode):
        ensure(not np.any(mask & ~fov),'Outside field')
        if mode=='equal':
            ensure(mask.sum()==base.sum(),'Area not matched')
        now = pred(mask,remote)
        now.cc = components(mask)
        for reader,(gm,cc) in enumerate(zip(geoms,truth),1):
            values = measures(now,gm)
            graph = structure(old,now,cc)
            scores.append(dict(**header,reader=reader,mode=mode,arm=arm,
                               correct_add=int((mask & ~base & gm[0]).sum()),
                               correct_drop=int((base & ~mask & ~gm[0]).sum()),
                               skel_uncovered=int((now.sk & ~gm[0]).sum()),**values,**graph))

    for mode in ('fixed','equal'):
        for name in BASIC:
            if name!='M' or mode=='fixed':
                measure(x.binary(name,mode),name,mode)
        pool = Pool(x,'highB',mode)
        spatial = Pool(x,'B',mode)
        saved = {}
        for arm,(mask,before,info) in edits_for(pool,spatial,rule):
            if arm in ('selected','guard'):
                saved[arm] = before
            if arm in ('raw','same','plus','no_refill','no_core') and mode=='fixed':
                ensure(np.array_equal(before,saved['selected']),'Changed positive selection')
            if arm in ('legacy_same','rank') and mode=='fixed':
                ensure(np.array_equal(before,saved['guard']),'Changed legacy additions')
            ensure(np.count_nonzero(mask & ~base)==info['added']
                   and np.count_nonzero(base & ~mask)==info['removed'],'intervention counts')
            diag = split_audit(before,mask)
            if info['protected']:
                ensure(diag['split_components']==diag['lost_pairs']==0,'Protected split')
            audit.append(dict(**header,mode=mode,arm=arm,**info,**diag))
            measure(mask,arm,mode)
    return scores,audit


def anchors(scores):
    key = lambda r: (r['dataset'],str(r['image_id']),float(r['k']),int(r['reader']),r['mode'],r['arm'])
    prior = {key(r):r for r in read(PREV/'results/scores.csv') if r['arm'] in BASIC}
    for r in read(PREV/'posthoc/scores.csv'):
        if r['arm'] in ('line_rank','same_rank'):
            r['arm'] = {'line_rank':'rank','same_rank':'legacy_same'}[r['arm']]
            prior[key(r)] = r
    total, err = 0,0.
    for r in scores:
        if r['arm'] in ('M','B','highB','line','rank','legacy_same'):
            prev = prior.pop(key(r))
            for m in (*MET,*EXTRA,'eq_dice','far_both','area'):
                err = max(err,abs(r[m]-float(prev[m])))
                total += 1
    ensure(not prior and total==156*11*8 and err < 1e-12,'Anchor mismatch')
    return dict(n=total,max_abs_error=err)


def run(out,folder,cache,workers):
    cv2.setNumThreads(1)
    rule = chosen(folder)
    scores,logs = [],[]
    times = {}
    def append(future):
        s,a = future.result()
        scores.extend(s)
        logs.extend(a)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ds in DS:
            start = time.perf_counter()
            live = deque()
            for i,row in enumerate(cases(ds,cache),1):
                live.append(pool.submit(evaluate,row,rule))
                if len(live)>=workers*2:
                    append(live.popleft())
                if i%10==0:
                    print(ds,i,'pairs started',flush=True)
            while live:
                append(live.popleft())
            times[ds]=time.perf_counter()-start
            print(ds,round(times[ds],2),'s',len(scores),'scores',flush=True)
    ensure(len(scores)==156*34 and len(logs)==108*23,'Coverage')
    check = anchors(scores)
    print(check)
    write(out/'scores.csv',scores)
    write(out/'connectivity.csv',logs)
    dump(out/'audit.json',dict(rule=rule.name,frozen=sha(folder/'frozen.json'),script=sha(Path(__file__)),
        workers=workers,seconds=times,anchors=check,files={p.name:sha(p) for p in out.glob('*.csv')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--source',type=Path,default=ROOT/'source')
    p.add_argument('--out',type=Path,default=ROOT/'.cache')
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    stage(a.out,run,a.source,a.cache,a.workers)
