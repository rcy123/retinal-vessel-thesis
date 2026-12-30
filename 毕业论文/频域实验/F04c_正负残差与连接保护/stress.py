"""Stress test one frozen F04c rule across five P2 folds and two trained configurations."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

from source_choice import (ROOT, chosen, cases, geometry, pred, measures, distance,
                           ensure, stage, read, write, dump, sha)
from edits import Inputs, Pool
from connectivity import split_audit
from stability_inputs import DEFAULT_CACHE, DEFAULT_REPORT, FOLDS, CONTROLS, TARGETS, views, ROUTE

METRICS = ('thin_dice','cl_dice','f1','skel_precision','skel_recall','eq_dice')
PAIRS = (('selected','M'), ('selected','spatial'), ('M','A'), ('M','B'))
ARMS = ('M','A','B','selected','spatial')
MODELS = (*FOLDS,*CONTROLS)


def annotation(case):
    gm = [geometry(g,case['fov'],case['k']) for g in case['refs']]
    remote = distance(gm[0][0] | gm[1][0]) > 2*case['k']
    return case['image_id'],(case['subject'],case['fov'],gm,remote)


def score(record, model, ds, refs, rule):
    sid = record['image_id']
    subject, fov, geoms, remote = refs[sid]
    x = Inputs(record['a'],record['b'],fov)
    masks = {arm:x.binary(arm,'fixed') for arm in ('M','A','B')}
    scores, audits = [], []
    header = dict(dataset=ds, model=model, image_id=sid, subject=subject)
    for arm, field in [('selected','highB'),('spatial','B')]:
        mask, before, log = Pool(x,field).apply(rule)
        check = split_audit(before,mask)
        ensure(check['split_components']==check['lost_pairs']==0, 'Unexpected disconnection')
        audits.append(dict(**header,arm=arm,**log,**check))
        masks[arm] = mask
    for arm, mask in masks.items():
        ensure(not np.any(mask & ~fov),'Outside field of view')
        p = pred(mask,remote)
        for reader,geom in enumerate(geoms,1):
            metrics = measures(p,geom)
            scores.append(dict(**header,reader=reader,arm=arm,
                               **{k:float(metrics[k]) for k in METRICS}))
    return scores, audits


def statistics(scores):
    groups = defaultdict(list)
    for row in scores:
        groups[row['dataset'],row['model'],row['reader'],row['subject'],row['arm']].append(
            [float(row[k]) for k in METRICS])
    units, averages, pairs = [], [], []
    for ds in TARGETS:
        ids = sorted({r['subject'] for r in scores if r['dataset']==ds})
        n = len(ids)
        count = 2 if ds=='CHASEDB1' else 1
        ensure(n==(14 if count==2 else 20),'Subject count')
        for model in MODELS:
            for reader in (1,2):
                header = dict(dataset=ds,model=model,reader=reader)
                values = {}
                for arm in ARMS:
                    block = np.array([groups[ds,model,reader,sid,arm] for sid in ids])
                    ensure(block.shape==(n,count,len(METRICS)) and np.isfinite(block).all(),'Subject coverage')
                    x = values[arm] = block.mean(axis=1)
                    units.extend(dict(**header,subject=sid,arm=arm,**dict(zip(METRICS,v)))
                                 for sid,v in zip(ids,x))
                    averages.append(dict(**header,arm=arm,n=n,**dict(zip(METRICS,x.mean(axis=0)))))
                for arm, ref in PAIRS:
                    d = values[arm]-values[ref]
                    for metric,v in zip(METRICS,d.T):
                        pairs.append(dict(**header,arm=arm,ref=ref,metric=metric,n=n,mean=v.mean(),
                                          positive=int((v>0).sum()),negative=int((v<0).sum()),
                                          tied=int((v==0).sum())))
    return units, averages, pairs


def run(out, cache, report, workers):
    start = time.perf_counter()
    cv2.setNumThreads(1)
    rule = chosen(ROOT/'source')
    upstream = json.loads(report.read_text(encoding='utf-8'))
    ensure(upstream['inputs']==json.loads((cache/'index.json').read_text(encoding='utf-8')),
           'Stability cache differs from its audit')
    ensure(upstream['code_sha256']==sha(ROOT/'stability_inputs.py'),'Changed stability code')
    old = ROUTE/'controls_image.csv'
    ensure(sha(old)==upstream['controls']['controls_image_sha256'],'Historical scores changed')
    reference = {(r['dataset'],r['image_id'],int(r['reader']),r['arm'].removesuffix('mix')):r
                 for r in read(old) if r['arm'] in ('L0mix','M2mix') and r['mode']=='fixed'}
    scores, audits = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ds in TARGETS:
            refs = dict(pool.map(annotation,cases(ds)))
            ensure(list(refs)==upstream['inputs'][ds]['ids'],'Reference order')
            for model in MODELS:
                def evaluate(row):
                    return score(row,model,ds,refs,rule)
                for items, checks in pool.map(evaluate,views(ds,model,cache)):
                    scores.extend(items)
                    audits.extend(checks)
                print(ds,model,len(scores),'cumulative scores',flush=True)
    ensure(len(scores)==3360 and len(audits)==672,'Incomplete stress test')
    anchors, error = 0, 0.
    for r in scores:
        if r['model'] in CONTROLS and r['arm']=='M':
            ref = reference.pop((r['dataset'],r['image_id'],r['reader'],r['model']))
            ensure(ref['subject']==r['subject'],'Reference subject')
            anchors += len(METRICS)
            error = max(error,*(abs(r[m]-float(ref[m])) for m in METRICS))
    ensure(not reference and anchors==1152 and error<1e-12,'L0/M2 score discrepancy')
    units, averages, pairs = statistics(scores)
    for name, table in [('scores',scores),('connectivity',audits),('subjects',units),
                        ('macro',averages),('paired',pairs)]:
        write(out/(name+'.csv'),table)
    dump(out/'audit.json',dict(rule=rule.name,seconds=time.perf_counter()-start,workers=workers,
                               frozen_sha256=sha(ROOT/'source/frozen.json'),inputs_sha256=sha(report),
                               script_sha256=sha(Path(__file__)),anchor_values=anchors,max_error=error,
                               files={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    print('Historical values checked',anchors,'max error',error,'paired rows',len(pairs))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    cli.add_argument('--report',type=Path,default=DEFAULT_REPORT)
    cli.add_argument('--out',type=Path,default=ROOT/'stress')
    cli.add_argument('--workers',type=int,default=3)
    args = cli.parse_args()
    stage(args.out,run,args.cache,args.report,args.workers)
