"""F03 P2-only inference. No target labels used in prediction."""
import os
import sys
import json
import math
import hashlib
import time
import csv
from pathlib import Path
import numpy as np
import cv2

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'F01_频带贡献分解'))
from band_probe import K,OLD
from boundary import DATA, discover, load_rgb
from evaluate import DOMAINS, RUN, CACHE, ROOT
from planb_supp_12 import load_fold_models, infer_scaled
import torch

TARGETS=('CHASEDB1','STARE')
NEW=('diam_mid','k08_A','k08_B','k12_A','k12_B')
LOCAL=Path(os.getenv('F03_MAPS',HERE/'.cache')).resolve()
WEIGHTS=RUN/'p2_scale_u03_16'


def sha(file):
    h=hashlib.sha256()
    with file.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):
            h.update(part)
    return h.hexdigest()


def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def write(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def scales(ds):
    assert ds in TARGETS
    s=float(DOMAINS[ds][0])
    d={'CHASEDB1':.5844,'STARE':.8629}[ds]
    result=dict(native=1.,diam=d,A=s,B=math.sqrt(s),half=.5,q3=.75,diam_mid=math.sqrt(d))
    for mult,prefix in [(.8,'k08'),(1.2,'k12')]:
        result[prefix+'_A']=1/(mult*K[ds])
        result[prefix+'_B']=math.sqrt(result[prefix+'_A'])
    return result


def file_for(ds,key):
    assert ds in TARGETS
    if key in NEW:
        return LOCAL/f'{ds}_{key}.npy'
    if key in ('B','half','q3'):
        suffix='mid' if key=='B' else key
        return CACHE/f'{ds}_P2_{suffix}.npy'
    return RUN/'p2_cross'/'P2'/ds/f's_{scales(ds)[key]:.4f}'/'probs_ens.npz'


def dims(h,w,s):
    hh,ww=[max(16,round(v*s)) for v in (h,w)]
    count=lambda v:1+math.ceil((max(v,128)-128)/64)
    return hh,ww,count(hh)*count(ww)


def generate():
    assert __debug__
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    LOCAL.mkdir(parents=True,exist_ok=True)
    cfg,models,states,info=load_fold_models(WEIGHTS,device)
    assert (cfg.infer.patch_size,cfg.infer.stride)==(128,64)
    wh=[sha(WEIGHTS/('fold_'+str(j))/v['ckpt_file']) for j,v in enumerate(info)]
    run=dict(device=device,torch=str(torch.__version__),opencv=cv2.__version__,numpy=np.__version__,
             gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,config=info,weights_sha256=wh)
    print('device',device,run['gpu'],flush=True)
    for ds in TARGETS:
        scale=scales(ds)
        idx=discover(DATA,ds)
        ids=sorted(idx.ids())
        assert len(ids)==DOMAINS[ds][1]
        rgb=[load_rgb(idx.get(i).image) for i in ids]
        with np.load(file_for(ds,'A')) as z:
            assert list(z['image_ids'])==ids
            ref=z['probs'][0].astype('f')
        for old in ('B','half','q3'):
            meta=json.loads(file_for(ds,old).with_suffix('.json').read_text())
            assert meta['config']==info and abs(meta['s']-scale[old])<1e-10
        check=infer_scaled(models,states,cfg,[rgb[0]],scale['A'],device)[0]
        delta=np.abs(check.astype('f2').astype('f')-ref)
        print('anchor',ds,ids[0],float(delta.mean()),float(delta.max()),flush=True)
        assert delta.mean()<1e-5 and delta.max()<.002
        common=dict(dataset=ds,image_ids=ids,input_shape=list(rgb[0].shape[:2]),
                    rgb_sha256=hashlib.sha256(b''.join(im.tobytes() for im in rgb)).hexdigest(),
                    anchor_mae=float(delta.mean()),anchor_max=float(delta.max()),**run)
        for key in NEW:
            path=file_for(ds,key)
            desc=path.with_suffix('.json')
            s=scale[key]
            if desc.exists():
                old=json.loads(desc.read_text())
                assert old['sha256']==sha(path) and old['weights_sha256']==wh
                assert old['s']==s and old['image_ids']==ids and old['rgb_sha256']==common['rgb_sha256']
                print('reuse',ds,key,flush=True)
                continue
            assert not path.exists()
            if device=='cuda':
                torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            p=infer_scaled(models,states,cfg,rgb,s,device)
            elapsed=time.perf_counter()-start
            assert p.shape==(len(ids),*ref.shape) and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            with path.open('xb') as fp:
                np.save(fp,p.astype('f2'))
            meta=dict(**common,key=key,s=s,dimensions=dims(*ref.shape,s),elapsed=elapsed,
                      peak_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,sha256=sha(path))
            desc.write_text(json.dumps(meta,indent=2),encoding='utf8')
            print(ds,key,round(s,6),meta['dimensions'],round(elapsed,2),'seconds',flush=True)


if __name__=='__main__':
    generate()
