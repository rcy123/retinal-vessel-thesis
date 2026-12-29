"""Run after predict.py. FOV-only paired measurements from saved probabilities."""
import csv, json, os, math, time, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize
from predict import RUN,CACHE,HERE,DOMAINS,ROOT,prep
prep()
from udgw.metrics import vessel_caliber, evaluate_image
from udgw.stats import paired_test,bootstrap_ci,holm_adjust
from module_b_calibration import load_source_ref_quantiles,calibrate_map
cv2.setNumThreads(1)
COUNT=int(os.getenv('ROUTE_CPU','5'))
POOL=ThreadPoolExecutor(max_workers=COUNT)
PAIRS=[('M2full','P2full'),('M2mid','M2one'),('M2mid','P2mid'),('M2mid','P2full'),
       ('M2mix','P2mix'),('P2mix','P2full'),('P2mix','P2wide'),('M2mix','M2full')]
def save(p,rows):
    dest=HERE/p
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def original(ds):
    sc,n=DOMAINS[ds]
    base=RUN/f'p2_cross/P2/{ds}/s_{sc}/probs_ens.npz'
    with np.load(base) as z:
        ids=list(map(str,z['image_ids'])); subs=list(map(str,z['subjects']))
        masks=z['masks'].astype(bool); fovs=z['fovs'].astype(bool)
    assert len(set(ids))==n and len(set(subs))==(14 if ds=='CHASEDB1' else 20)
    assert all(subs.count(x)==(2 if ds=='CHASEDB1' else 1) for x in subs)
    return ids,subs,masks,fovs
def prob(ds,key):
    sc,n=DOMAINS[ds]
    orig={'L0full':f'p1_scale/L0/{ds}/s_{sc}','P2full':f'p2_cross/P2/{ds}/s_{sc}',
          'P2nat':f'p2_cross/P2/{ds}/s_1.0000','M1full':f'm1_k_eval/M1/{ds}/M1-T4a'}
    if key in orig:
        ids,subs,gt,f=original(ds)
        with np.load(RUN/orig[key]/'probs_ens.npz') as z:
            assert ids==list(z['image_ids']) and np.array_equal(f,z['fovs'].astype(bool))
            assert np.array_equal(gt,z['masks'].astype(bool))
            return z['probs'].astype('f')
    return np.load(CACHE/f'{ds}_{key[:2]}_{key[2:]}.npy').astype('f')
def geometry(m,f,k):
    g=m&f
    c=vessel_caliber(g)
    v=g&(c<=3); e=g&(c<=3*k)
    return g,f,skeletonize(g),v,binary_dilation(v,iterations=2),e,binary_dilation(e,iterations=2),binary_dilation(g,iterations=2)
def geom_batch(gt,fov,k):
    return list(POOL.map(lambda i:geometry(gt[i],fov[i],k),range(len(gt))))
def div(a,b): return float(a)/float(b) if b else 0.0
def obs(gm,p,t):
    g,f,sk,v,vreg,e,ereg,edge=gm
    b=(p>=t)&f
    c=np.count_nonzero
    tp=c(b&g); fp=c(b)-tp; fn=c(g)-tp
    bp=skeletonize(b)
    r=div(c(sk&b),c(sk)); q=div(c(bp&g),c(bp))
    return dict(f1=div(2*tp,2*tp+fp+fn),cl_dice=div(2*r*q,r+q),se=div(tp,tp+fn),sp=1-div(fp,c(f)-c(g)),precision=div(tp,tp+fp),
                thin_recall=div(c(v&b),c(v)),thin_dice=div(2*c(v&b),c(v)+c(b&vreg)),
                eq_recall=div(c(e&b),c(e)),eq_dice=div(2*c(e&b),c(e)+c(b&ereg)),
                skel_recall=r,skel_precision=q,area_ratio=div(c(b),c(g)),fp_near_share=div(c(edge&b&~g),fp),
                fp_near_over_gt=div(c(edge&b&~g),c(g)),fp_far_over_gt=div(c(b&~edge),c(g)),fn_over_gt=div(fn,c(g)))
def specificity_threshold(probs,gm):
    bgs=list(POOL.map(lambda i:np.sort(probs[i][gm[i][1]&~gm[i][0]]),range(len(gm))))
    lo,hi=0.,1.
    for _ in range(45):
        mid=0.5*(lo+hi)
        if np.mean([np.searchsorted(b,mid)/len(b) for b in bgs])<0.9728:lo=mid
        else:hi=mid
    return float(np.float32(0.5*(lo+hi)))
def score(ds,ids,subs,gm,arm,p,mode='fixed',verify=False):
    assert p.shape[0]==len(ids) and np.isfinite(p).all()
    t=0.5 if mode=='fixed' else specificity_threshold(p,gm)
    rows=list(POOL.map(lambda i: obs(gm[i],p[i],t),range(len(gm))))
    if verify:
        ref=evaluate_image(p[0].astype('d'),gm[0][0],gm[0][1],t)
        for name in ['f1','cl_dice','se','sp','precision','thin_recall','thin_dice']:
            assert abs(ref[name]-rows[0][name])<1e-9,(name,ref[name],rows[0][name])
    pre=dict(dataset=ds,arm=arm,mode=mode,t=t)
    macro={**pre,**{key:float(np.mean([r[key] for r in rows])) for key in rows[0]}}
    print(ds,arm,mode,*[f"{macro[key]:.5f}" for key in ['f1','cl_dice','thin_dice','skel_recall','skel_precision','area_ratio']],flush=True)
    return macro,[dict(**pre,image_id=sid,subject=sub,**r) for sid,sub,r in zip(ids,subs,rows)]
def grouped(rows,met):
    ss=sorted(set(r['subject'] for r in rows))
    return np.array([np.mean([r[met] for r in rows if r['subject']==s]) for s in ss])
def compare(ds,rows,pairs=PAIRS,metrics=('f1','cl_dice'),mode='fixed'):
    out=[]
    groups={name:[r for r in rows if r['arm']==name and r['dataset']==ds and r['mode']==mode] for name in {j for p in pairs for j in p}}
    for m in metrics:
        fam=[]
        for a,b in pairs:
            assert [(x['image_id'],x['subject']) for x in groups[a]]==[(x['image_id'],x['subject']) for x in groups[b]]
            x=grouped(groups[a],m); y=grouped(groups[b],m)
            assert len(x)==(14 if ds=='CHASEDB1' else 20)
            st=paired_test(x,y)
            ci=bootstrap_ci(x-y,n_boot=5000,seed=0)
            fam.append(dict(dataset=ds,mode=mode,metric=m,arm=a,ref=b,**st,lo=ci[0],hi=ci[1]))
        for r,ph in zip(fam,holm_adjust([z['p_value'] for z in fam])):
            out.append(dict(**r,p_holm=ph))
    return out
def self_r1(full,arm,fov):
    folder={'P2':'p2_scale_u03_16','M2':'m2_x12','M1':'m1_phys_x1','L0':'s2a_l0_maxpool'}[arm[:2]]
    ref=load_source_ref_quantiles(RUN/folder,[0.5])
    return np.stack(list(POOL.map(lambda i:calibrate_map(full[i].astype('d'),fov[i],ref,'R1')[0].astype('f'),range(len(fov)))))
def main():
    rows=[]; macros=[]; stats=[]
    for ds,(sc,n) in DOMAINS.items():
        ids,subs,gt,fov=original(ds)
        k=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))['datasets'][ds]['k_phys']
        gm=geom_batch(gt,fov,k)
        def append(name,p,ms=True,verify=False):
            for mode in (['fixed','matched'] if ms else ['fixed']):
                summary,detail=score(ds,ids,subs,gm,name,p,mode,verify and mode=='fixed')
                macros.append(summary);rows.extend(detail)
        for a in ['P2full','M1full','L0full','M2full']:
            p=prob(ds,a); append(a,p,verify=a in ('P2full','M2full'))
            append(a+'R1',self_r1(p,a,fov),ms=False)
            del p
        for a in ['M2mid','M2one','P2mid','P2nat']:
            append(a,prob(ds,a))
        for key,u,v in [('M2mix','M2full','M2mid'),('P2mix','P2full','P2mid'),('P2wide','P2full','P2nat')]:
            append(key,(prob(ds,u)+prob(ds,v))*0.5)
        stats.extend(compare(ds,rows))
        save('main_macro.csv',macros);save('main_paired.csv',stats);save('main_image.csv',rows)
        del gm
if __name__=='__main__':main()
