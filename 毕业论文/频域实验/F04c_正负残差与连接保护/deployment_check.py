"""Check all frozen masks and replay the final P2 inference end-to-end."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch

from source_choice import chosen, ROOT, read, write, dump, ensure, stage, geometry, pred, measures, distance, MET
from prepare import load_target, scales
from infer_final import prepare_runtime, predict_views
from solution import segment
from edits import apply_mask


def elapsed(start):
    return (time.perf_counter()-start)*1000


def run(folder,source,results,device):
    decision = json.loads((results/'decision.json').read_text(encoding='utf-8'))
    ensure(decision['action']=='retain_M','Review the model decision')
    selection = chosen(source)
    old = {(r['dataset'],r['image_id'],int(r['reader'])):r for r in read(results/'scores.csv')
           if r['arm']=='M' and r['mode']=='fixed'}
    rows, metrics = [], []
    start = time.perf_counter()
    runtime = prepare_runtime(device)
    load_ms = elapsed(start)
    for ds in ('CHASEDB1','STARE'):
        batch = load_target(ds, with_labels=True)
        scale = scales(ds)['A']
        if device=='cuda':
            torch.cuda.synchronize()
        predict_views(batch['rgb'][0],scale,runtime)
        if device=='cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        for j,sid in enumerate(batch['ids']):
            field = batch['fov'][j]
            pa, pb = [batch[t][j].astype(np.float32) for t in ('a','b')]
            gold = ((pa+pb)*.5>=.5) & field
            ensure(np.array_equal(segment(pa,pb,field),gold), 'Archived pair mismatch')
            t = time.perf_counter()
            a,b = predict_views(batch['rgb'][j],scale,runtime)
            decision_start = time.perf_counter()
            out = segment(a,b,field)
            if device=='cuda':
                torch.cuda.synchronize()
            total_ms = elapsed(t)
            fusion_ms = elapsed(decision_start)
            t = time.perf_counter()
            protected = apply_mask(a,b,field,selection)
            alt_ms = elapsed(t)
            ensure(protected.shape==out.shape, 'Incorrect alternative output grid')
            ma,mb = (float(np.abs(x-y).max()) for x,y in ((a,pa),(b,pb)))
            ensure(max(ma,mb)<.002,'Changed probability maps')
            rows.append(dict(dataset=ds,image_id=sid,subject=batch['subs'][j],scale_a=scale,
                             scale_b=scale**.5,max_error_a=ma,max_error_b=mb,
                             mask_difference=int((out^gold).sum()),positive=int(out.sum()),
                             total_ms=total_ms,fusion_ms=fusion_ms,alternative_fusion_ms=alt_ms,
                             peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else ''))
            gm = [geometry(labels[j],field,batch['k']) for labels in batch['gt']]
            remote = distance(gm[0][0]|gm[1][0])>2*batch['k']
            for reader,g in enumerate(gm,1):
                stored = old[ds,sid,reader]
                fresh = measures(pred(out,remote),g)
                reference = measures(pred(gold,remote),g)
                ensure(all(abs(reference[m]-float(stored[m]))<1e-12 for m in MET),'Stored scores changed')
                metrics.append(dict(dataset=ds,image_id=sid,subject=batch['subs'][j],reader=reader,
                                    **{m:fresh[m] for m in MET},
                                    **{'d_'+m:fresh[m]-reference[m] for m in MET}))
            if (j+1)%5 == 0:
                print(ds,j+1,flush=True)
        data = [r for r in rows if r['dataset']==ds]
        print(ds,'different pixels',sum(r['mask_difference'] for r in data),
              'mean total ms',np.mean([r['total_ms'] for r in data]),flush=True)
    ensure(len(rows)==48 and len(metrics)==96, 'Missing cases')
    write(folder/'runtime.csv',rows)
    write(folder/'metrics.csv',metrics)
    dump(folder/'deployment.json',dict(device=device,load_ms=load_ms,torch=str(torch.__version__),
                                     changed_images=sum(r['mask_difference']>0 for r in rows),
                                     changed_pixels=sum(r['mask_difference'] for r in rows),
                                     max_metric_change={m:max(abs(r['d_'+m]) for r in metrics) for m in MET}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'source')
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'deployment')
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    a=p.parse_args()
    stage(a.out,run,a.source,a.results,a.device)
