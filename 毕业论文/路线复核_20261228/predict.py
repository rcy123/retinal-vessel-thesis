"""Generate paired five-fold scores without modifying the framework. Only non-blind RGBs are loaded."""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = Path(os.environ.get("UDGW_ROOT") or PROJECT / "udgw-framework").expanduser().resolve()
RUN = ROOT / "runs"
CACHE = HERE / "cache"
DOMAINS = {"CHASEDB1": ("0.3896", 28), "STARE": ("0.6712", 20)}

_local_data = PROJECT / "data"
_legacy_data = ROOT.parent / "paper" / "VesselSeg-Pytorch-master" / "dataset"
_default_data = _legacy_data if not _local_data.is_dir() and _legacy_data.is_dir() else _local_data
DATA = Path(os.environ.get("UDGW_DATA_ROOT") or _default_data).expanduser().resolve()

def prep():
    for name in ("src","tools"): sys.path.insert(0,str(ROOT/name))
def main():
    prep()
    import torch,cv2
    from planb_supp_12 import load_fold_models, infer_scaled
    from udgw.data import discover, load_rgb
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    print(device,torch.cuda.get_device_name(0) if device=='cuda' else 'cpu',flush=True)
    CACHE.mkdir(exist_ok=True)
    meta=json.loads((RUN/"planb/m2_full/m2_full_results.json").read_text(encoding="utf8"))
    imgs={}
    for ds,(s,n) in DOMAINS.items():
        idx=discover(DATA,ds)
        ids=sorted(idx.ids())
        with np.load(RUN/f"p2_cross/P2/{ds}/s_{s}/probs_ens.npz") as z:
            assert ids==list(z["image_ids"]) and len(ids)==n
        imgs[ds]=[load_rgb(idx.get(i).image) for i in ids]
    t0=time.time()
    for model,folder,modes in [('M2','m2_x12',['full','mid','one']),('P2','p2_scale_u03_16',['mid'])]:
        cfg,ml,st,info=load_fold_models(RUN/folder,device)
        print(model,cfg.infer.patch_size,cfg.infer.stride,flush=True)
        for mode in modes:
            for ds,(sc,n) in DOMAINS.items():
                name=f'{ds}_{model}_{mode}'
                dest=CACHE/f'{name}.npy'
                if dest.exists() and dest.with_suffix('.json').exists(): continue
                k=float(meta["datasets"][ds]["k_phys"])
                s=float(sc) if mode=='full' else math.sqrt(float(sc))
                kv=None if model=='P2' else (1.0 if mode=='one' else s*k)
                print(name,round(s,6),kv,flush=True)
                tt=time.time()
                ens=infer_scaled(ml,st,cfg,imgs[ds],s,device,k_values=None if kv is None else [kv]*n)
                assert np.isfinite(ens).all() and ens.min()>=0 and ens.max()<=1
                np.save(dest,ens.astype(np.float16))
                rec=dict(ds=ds,n=n,model=model,mode=mode,s=s,k=kv,config=info,elapsed=time.time()-tt,device=device)
                dest.with_suffix('.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
                print(name,'saved',round(time.time()-tt,2),'total',round(time.time()-t0,1),flush=True)
        del ml,st
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__': main()
