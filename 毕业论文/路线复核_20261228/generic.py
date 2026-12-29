"""Last sensitivity checks. No tuning: same fixed 0.50+0.75 pair on both domains, or a flip of the aligned view."""
from controls import *
def predict_p2():
    from planb_supp_12 import load_fold_models, infer_scaled
    import torch
    torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg,ml,st,info=load_fold_models(RUN/'p2_scale_u03_16',device)
    for ds,(sc,n) in DOMAINS.items():
        idx=discover(DATA,ds)
        ids=sorted(idx.ids())
        assert ids==original(ds)[0]
        raw=[load_rgb(idx.get(i).image) for i in ids]
        for label,s in [('flip',float(sc)),('half',0.5),('q3',0.75)]:
            base=CACHE/f'{ds}_P2_{label}.npy'
            if base.exists() and base.with_suffix('.json').exists(): continue
            start=time.time()
            x=[np.ascontiguousarray(a[:,::-1]) for a in raw] if label=='flip' else raw
            p=infer_scaled(ml,st,cfg,x,s,device)
            if label=='flip':p=p[:,:,::-1]
            assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
            np.save(base,p.astype(np.float16))
            rec=dict(ds=ds,n=n,model='P2',mode=label,s=s,config=info,elapsed=time.time()-start,device=device)
            base.with_suffix('.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
            print(ds,label,s,round(time.time()-start,2),flush=True)
def score_check():
    rows=[];mac=[]
    for ds,(sc,n) in DOMAINS.items():
        ids,subs,gt,f=original(ds);_,gt2=samples(ds,ids)
        k=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))['datasets'][ds]['k_phys']
        gm=[geom_batch(g,f,k) for g in [gt,gt2]]
        def add(a,p):
            for j,g in enumerate(gm,1):
                sm,detail=score(ds,ids,subs,g,a,p)
                mac.append(dict(reader=j,**sm));rows.extend(dict(reader=j,**q) for q in detail)
        for model in ('L0','P2','M2'):
            full=prob(ds,model+'full');mid=prob(ds,model+'mid')
            mix=0.5*(full+mid)
            add(model+'mix',mix)
            add(model+'full',full)
            if model=='M2':
                mid=prob(ds,'M2one')
                mix=0.5*(full+mid)
                add('M2mixOne',mix)
            if model in ('P2','M2'):
                # Two passes. Estimate foreground mass from the less resampled view with k=1.
                add(model+'selfArea',to_area(mix,mid,f))
                add(model+'midOnly',mid)
                add(model+'fullByMid',to_area(full,mid,f))
            if model=='M2': continue
            fixed=0.5*(p_arch(ds,'L0',.5,ids,gt,f)+p_arch(ds,'L0',.75,ids,gt,f)) if model=='L0' else 0.5*(prob(ds,'P2half')+prob(ds,'P2q3'))
            add(model+'fixed',fixed)
            add(model+'geomNative',.5*(p_arch(ds,model,.5844 if ds=='CHASEDB1' else .8629,ids,gt,f)+p_arch(ds,model,1,ids,gt,f)))
            if model=='P2':add(model+'flip',.5*(full+prob(ds,'P2flip')))
        save('generic_macro.csv',mac);save('generic_image.csv',rows)
        del gm
    summary(rows,'generic')
if __name__=='__main__':
    predict_p2()
    score_check()
