"""Two-view decision rules. Inputs are per-view mean fold probabilities at native size.
No labels or target-dataset statistics are required. Both functions are single-image.
"""
import numpy as np
def dual_mask(full, mid, fov, *, rule="mean"):
    """mean: primary P2 comparison. self: exploratory area control.
    For M2 self, use k=1 for the second view. Both inputs must be probability maps, not logits.
    """
    a,b = np.asarray(full,dtype=np.float32),np.asarray(mid,dtype=np.float32)
    f = np.asarray(fov,dtype=bool)
    if a.ndim!=2 or a.shape!=b.shape or f.shape!=b.shape: raise ValueError('shape')
    if not all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in (a,b)):raise ValueError('probability')
    mean=(a+b)*0.5
    if rule=="mean":return (mean>=0.5)&f
    if rule!="self":raise ValueError('rule')
    n=int(np.count_nonzero((b>=0.5)&f))
    z=mean[f]; y=np.zeros(z.shape,dtype=bool)
    if n:y[np.argpartition(z,-n)[-n:]]=True
    mask=np.zeros(f.shape,dtype=bool);mask[f]=y
    return mask
def check():
    from evaluate import DOMAINS,original,prob,HERE
    from udgw.metrics import cl_dice,pixel_metrics
    import csv
    with (HERE/'area_image.csv').open(encoding='utf-8-sig') as fh:
        t={(r['dataset'],r['image_id'],r['arm']):r for r in csv.DictReader(fh) if r['reader']=='1'}
    checks=[]; ties=[]
    for ds in DOMAINS:
        ids,sub,g,f=original(ds)
        for m in ('M2','P2'):
            a=prob(ds,m+'full');b=prob(ds,('M2one' if m=='M2' else 'P2mid'))
            for j,i in enumerate(ids):
                for mode in ('mean','self'):
                    y=dual_mask(a[j],b[j],f[j],rule=mode)
                    r=t[(ds,i,m+mode)]
                    err=abs(pixel_metrics(y,g[j],f[j])['f1']-float(r['f1']))
                    err2=abs(cl_dice(y,g[j],f[j])-float(r['cl_dice']))
                    assert max(err,err2)<1e-10
                    assert np.array_equal(dual_mask(a[j],a[j],f[j],rule=mode),(a[j]>=0.5)&f[j])
                    checks.append(max(err,err2))
                    if mode=='self':
                        assert np.sum(y)==np.sum((b[j]>=.5)&f[j])
                        z=(a[j]+b[j])[f[j]]*.5
                        v=np.partition(z,-int(y.sum()))[-int(y.sum())]
                        ties.append(int((z==v).sum()))
    print("Image/decision checks",len(checks),"max abs metric difference",max(checks),"max tied pixels at selection cutoff",max(ties))
if __name__=='__main__':check()
