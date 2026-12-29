"""Post-hoc: map the original half-budget rankings back to segmentation masks."""
import argparse
from pathlib import Path
import tempfile
import json

import cv2
import numpy as np

from analyze_hf import MET, read, paired, write, dump, sha
from run_hf import (DEFAULT_CACHE, DATASETS, HERE, cases, maps, geometry, matched,
                    pred, measures, distance, checked)


def rank_changes(candidates, support, positive):
    ids = np.flatnonzero(candidates)
    v = support.flat[ids]
    order = np.lexsort((ids, -v if positive else v))
    return ids[order[:len(ids)//2]]


def analyse(cache, frozen, out):
    cv2.setNumThreads(1)
    plan = sha(HERE / '事后核验方案.md')
    checked(plan == '224260aed19db528bcf951b4d95c8943c711f6efacd38403ea166dd2a8833c07', 'Plan changed')
    audit = json.loads((frozen/'audit.json').read_text(encoding='utf-8'))
    for p, fingerprint in audit['source_code'].items():
        checked(sha(HERE/p) == fingerprint, p)
    inputs = {p:sha(frozen/p) for p in ['scores.csv','selection.csv','audit.json']}
    def key(r):
        return (r['dataset'],r['image_id'],float(r['k']),int(r['reader']),r['mode'])
    picks = {key(r):r for r in read(frozen/'selection.csv')}
    old = {(*key(r),r['arm']):r for r in read(frozen/'scores.csv')}
    scores, changes = [], []
    checks = 0
    for dataset in DATASETS:
        for case in cases(dataset,cache):
            sid, k, fov = case['image_id'], case['k'], case['fov']
            values, weights, _ = maps(case['a'],case['b'],fov)
            base = (values['M']>=.5) & fov
            fields = dict(line_rank=weights['line'], center_rank=values['M'],
                          radial_rank=weights['radial'], same_rank=weights['line'])
            scale = 1. if dataset=='DRIVE' else k
            geoms = [geometry(gt,fov,scale) for gt in case['refs']]
            remote = distance(np.logical_or.reduce([gm[0] for gm in geoms])) > 2*scale
            for mode in ('fixed','equal'):
                high = ((values['highB']>=.5)&fov if mode=='fixed'
                        else matched(values['highB'],fov,int(base.sum()))[0])
                plus, minus = high & ~base, base & ~high
                arms = {}
                for name, support in fields.items():
                    add = rank_changes(plus,support,True)
                    drop = rank_changes(minus,support,name=='same_rank')
                    b = base.copy()
                    b.flat[add], b.flat[drop] = True, False
                    obj = pred(b,remote)
                    if mode=='equal':
                        checked(obj.count == int(base.sum()), 'Area changed')
                    for reader, gm in enumerate(geoms,1):
                        ident = dict(dataset=dataset,image_id=sid,subject=case['subject'],
                                     k=k,reader=reader,mode=mode)
                        q = picks[key(ident)]
                        ca = int(gm[0].flat[add].sum())
                        cd = int(len(drop)-gm[0].flat[drop].sum())
                        for category, index, correct in [('add',add,ca),('drop',drop,cd)]:
                            checked(len(index) == int(q[category+'_budget']), 'Budget changed')
                            if name != 'same_rank':
                                source = name.removesuffix('_rank')
                                checked(correct == int(q[f'{category}_{source}_correct']), 'Quota changed')
                                checks += 1
                        record = dict(**ident,arm=name,added=len(add),removed=len(drop),
                                      correct_add=ca,correct_drop=cd,skel_uncovered=int((obj.sk&~gm[0]).sum()),
                                      **measures(obj,gm))
                        scores.append(record)
                        arms[reader,name] = record
                for reader in range(1,len(geoms)+1):
                    r = arms[reader,'line_rank']
                    ds, image, kk, nr, ranking = key(r)
                    refs = {'M':old[ds,image,kk,nr,'fixed','M'], 'highB':old[ds,image,kk,nr,ranking,'highB']}
                    refs.update({name:arms[reader,name] for name in fields if name!='line_rank'})
                    for label, ref in refs.items():
                        changes.append(dict(dataset=dataset,image_id=sid,subject=case['subject'],
                                            k=k,reader=reader,mode=mode,arm='line_rank',ref=label,
                                            **{m:float(r[m])-float(ref[m]) for m in MET}))
        print(dataset, len(scores), 'cumulative scores', flush=True)
    checked(len(scores)==1248 and checks==1872, 'Missing records')
    summary, units, _ = paired(changes, MET, ('arm','ref'))
    for name, rows in [('scores',scores),('subjects',units),('paired',summary)]:
        write(out/(name+'.csv'),rows)
    dump(out/'audit.json',dict(plan=plan,quota_checks=checks,inputs=inputs,
                               code={f:sha(HERE/f) for f in ('posthoc_hf.py','analyze_hf.py')},
                               results={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    print(checks, 'counts verified,', len(summary),'paired statistics')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    parser.add_argument('--frozen',type=Path,default=HERE/'results')
    parser.add_argument('--out',type=Path,default=HERE/'posthoc')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='hf_posthoc_') as tmp:
        stage = Path(tmp)/'data'
        stage.mkdir()
        analyse(args.cache,args.frozen,stage)
        stage.rename(out)
