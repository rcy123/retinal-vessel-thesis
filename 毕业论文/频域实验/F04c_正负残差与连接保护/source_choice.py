"""Select a single rule on the DRIVE development set before exploratory scoring."""
from collections import Counter
from pathlib import Path
import json
import tempfile
import argparse
import time

import cv2
import numpy as np

from edits import Inputs, Pool, RULES, PREV
from run_hf import cases, geometry, pred, measures, distance, dependency_hashes, DEFAULT_CACHE
from analyze_hf import sha, read, write, dump

ROOT = Path(__file__).resolve().parent
DESIGN = '6b6f4b9107dc19cf010d88b2f4feb63194e0ce7fef68e9bf4b3c6ca51f86e36a'
MET = ('thin_dice','f1','cl_dice')
EXTRA = ('skel_precision','skel_recall')
DS = ('DRIVE','CHASEDB1','STARE')


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def upstream():
    ensure(sha(ROOT/'研究方案.md')==DESIGN, 'Changed plan')
    dep = dependency_hashes()
    for folder, name in [('results','manifest.json'), ('posthoc','audit.json')]:
        path = PREV / folder / name
        ref = json.loads(path.read_text(encoding='utf-8'))
        for kind, base in [('code',PREV),('results',PREV/folder)]:
            for file, expected in ref[kind].items():
                ensure(sha(base/file)==expected, f'Changed F04b2 {file}')
        dep[f'{PREV.name}/{folder}/{name}'] = sha(path)
    return dep


def rank(table, omit=None):
    values = []
    for name, rule in RULES.items():
        by_id = []
        for sid in map(str,range(21,41)):
            if sid != omit:
                vals = [r for r in table if r['image_id']==sid and r['rule']==name]
                ensure(len(vals)==3, 'source counts')
                by_id.append(np.mean([[float(r['d_'+m]) for m in MET+EXTRA] for r in vals],axis=0))
        means = np.mean(by_id,axis=0)
        values.append(dict(rule=name,worst=min(means[:3]),total=sum(means[:3]),
                           constraints=int(rule.attach)+int(rule.core),**dict(zip(MET+EXTRA,means))))
    return sorted(values,key=lambda r:(-r['worst'],-r['total'],r['constraints'],r['rule']))


def select(dest,cache):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    dep = upstream()
    rows = []
    refs = {(r['image_id'],float(r['k'])):r for r in read(PREV/'results/scores.csv')
            if r['dataset']=='DRIVE' and r['mode']=='fixed' and r['arm']=='M'}
    for sample in cases('DRIVE',cache):
        sid, k, fov = sample['image_id'],sample['k'],sample['fov']
        gm = geometry(sample['refs'][0],fov,1.)
        remote = distance(gm[0]) > 2.
        inputs = Inputs(sample['a'],sample['b'],fov)
        pool = Pool(inputs)
        base = measures(pred(inputs.base,remote),gm)
        ensure(all(abs(base[m]-float(refs[sid,k][m]))<1e-12 for m in MET+EXTRA), 'Changed M')
        for name, rule in RULES.items():
            mask,_,log = pool.apply(rule)
            metrics = measures(pred(mask,remote),gm)
            rows.append(dict(image_id=sid, k=k,rule=name,**log,
                             **{'d_'+m:metrics[m]-base[m] for m in MET+EXTRA}))
        if len(rows)%240==0:
            print(len(rows),'source rows',flush=True)
    ensure(len(rows)==960,'grid size')
    table = rank(rows)
    loo = [dict(omit=sid,**rank(rows,sid)[0]) for sid in map(str,range(21,41))]
    write(dest/'source.csv',rows)
    write(dest/'ranking.csv',table)
    write(dest/'leave_one.csv',loo)
    result = dict(rule=table[0]['rule'],loo_winners=dict(Counter(r['rule'] for r in loo)),
                  source_positive=bool(table[0]['worst']>0),design=DESIGN,seconds=time.perf_counter()-start,
                  code={name:sha(ROOT/name) for name in ('edits.py','source_choice.py','connectivity.py')},
                  files={p.name:sha(p) for p in dest.glob('*.csv')},dependencies=dep)
    dump(dest/'frozen.json',result)
    print(table[0],result['loo_winners'])


def chosen(folder):
    meta = json.loads((folder/'frozen.json').read_text(encoding='utf-8'))
    ensure(meta['design']==DESIGN and meta['dependencies']==upstream(), 'Different dependency')
    for root,key in ((folder,'files'),(ROOT,'code')):
        for file,expected in meta[key].items():
            ensure(sha(root/file)==expected,'Fingerprint differs '+file)
    ensure(rank(read(folder/'source.csv'))[0]['rule']==meta['rule'],'Rule mismatch')
    return RULES[meta['rule']]


def stage(out,func,*args):
    out=out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='f04c_') as temp:
        folder=Path(temp)/'staging'
        folder.mkdir()
        func(folder,*args)
        folder.rename(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--out',type=Path,default=ROOT/'source')
    a=p.parse_args()
    stage(a.out,select,a.cache)
