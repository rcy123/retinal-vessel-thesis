"""Re-evaluate the 12 locked screening directions from RGB, not archived probabilities."""
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from source_choice import ROOT, chosen, read, write, dump, stage, MET, ensure, geometry, measures, pred
from prepare import load_target, scales
from infer_final import prepare_runtime, predict_views
from edits import Inputs, Pool
from solution import segment


def replay(folder, source, results, device):
    rule = chosen(source)
    previous = read(results/'primary.csv')
    runtime = prepare_runtime(device)
    rows = []
    for ds in ('CHASEDB1','STARE'):
        t = load_target(ds, with_labels=True)
        for i, sid in enumerate(t['ids']):
            fov = t['fov'][i]
            a,b = predict_views(t['rgb'][i],scales(ds)['A'],runtime)
            x = Inputs(a,b,fov)
            masks = {'M':segment(a,b,fov), 'spatial':Pool(x,'B').apply(rule)[0],
                     'selected':Pool(x).apply(rule)[0]}
            gm = geometry(t['gt'][0][i],fov,t['k'])
            for arm, mask in masks.items():
                val = measures(pred(mask,np.zeros_like(fov)),gm)
                rows.append(dict(dataset=ds,subject=t['subs'][i],image_id=sid,arm=arm,
                                 **{m:val[m] for m in MET}))
            if i % 5 == 0:
                print(ds,sid,flush=True)
    data = []
    for r in previous:
        ds, metric, other = r['dataset'], r['metric'], r['ref']
        group = defaultdict(list)
        for v in rows:
            if v['dataset']==ds and v['arm'] in (other,'selected'):
                group[v['subject']].append(v[metric]*(1 if v['arm']=='selected' else -1))
        ensure(len(group)==int(r['n']),'unit mismatch')
        avg = float(np.mean([2*np.mean(v) for v in group.values()]))
        passed = avg>0 if metric=='thin_dice' else avg>=0
        data.append(dict(dataset=ds,ref=other,metric=metric,archived=float(r['mean']),
                         rgb=avg,shift=avg-float(r['mean']),passed=passed,agrees=str(passed)==r['passed']))
    write(folder/'scores.csv',rows)
    write(folder/'directions.csv',data)
    dump(folder/'status.json',dict(agrees=sum(r['agrees'] for r in data),passed=sum(r['passed'] for r in data)))
    print('Screening directions reproduced',sum(r['agrees'] for r in data),len(data))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'source')
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'replay')
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    a=p.parse_args()
    stage(a.out,replay,a.source,a.results,a.device)
