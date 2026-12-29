from predict import *
def main():
    prep()
    import torch,cv2
    from planb_supp_12 import load_fold_models, infer_scaled
    from udgw.data import discover, load_rgb
    torch.set_num_threads(2); cv2.setNumThreads(1)
    device="cuda" if torch.cuda.is_available() else "cpu"
    data=Path(os.environ.get("UDGW_DATA_ROOT",ROOT.parent/"paper"/"VesselSeg-Pytorch-master"/"dataset"))
    CACHE.mkdir(exist_ok=True)
    for model,folder,modes in [('L0','s2a_l0_maxpool',['mid','const']),('P2','p2_scale_u03_16',['const'])]:
        cfg,ml,st,info=load_fold_models(RUN/folder,device)
        for ds,(sc,n) in DOMAINS.items():
            idx=discover(data,ds)
            ids=sorted(idx.ids())
            with np.load(RUN/f"p2_cross/P2/{ds}/s_{sc}/probs_ens.npz") as z:
                assert ids==list(z["image_ids"]) and len(ids)==n
            rgb=[load_rgb(idx.get(i).image) for i in ids]
            for mode in modes:
                dest=CACHE/f'{ds}_{model}_{mode}.npy'
                if dest.exists() and dest.with_suffix('.json').exists():continue
                t=time.time()
                s=math.sqrt(float(sc)) if mode=='mid' else min(1,1.25*float(sc))
                print(ds,model,s,flush=True)
                ens=infer_scaled(ml,st,cfg,rgb,s,device)
                assert np.isfinite(ens).all() and ens.min()>=0 and ens.max()<=1
                np.save(dest,ens.astype(np.float16))
                rec=dict(ds=ds,n=n,model=model,mode=mode,s=s,config=info,elapsed=time.time()-t,device=device)
                dest.with_suffix('.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
                print(ds,model,s,rec['elapsed'],flush=True)
        del ml,st
        if device=='cuda':torch.cuda.empty_cache()
if __name__=='__main__':main()
