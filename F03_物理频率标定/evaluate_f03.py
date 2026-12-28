"""F03 exact metric and prediction checks. Each block has independent outputs."""
import sys
from collections import defaultdict
import json
import time
import subprocess
from types import SimpleNamespace
import numpy as np
import cv2
from skimage.morphology import skeletonize
import skimage
import scipy

from inputs import (HERE,TARGETS,NEW,K,LOCAL,DOMAINS,CACHE,OLD,ROOT,file_for,sha,
                    scales,dims,read,write)
from design import FAMILIES,PRIMARY,VIEWS,widths,fusion,predict
from boundary import DATA,discover,load_rgb,samples
from evaluate import original,geometry
from band_probe import METRICS
sys.path.insert(0,str(HERE.parent/'F02_高频误差归因'))
from mechanism import matched,distance
from concurrent.futures import ThreadPoolExecutor

c=np.count_nonzero
F01=HERE.parent/'F01_频带贡献分解/results'
F02=HERE.parent/'F02_高频误差归因/results'
MET=(*METRICS,'area','skeleton','far_both')
PARTS=('q_changed','q_within')
HIST={'A':'A','B':'B','angular':'mean','cal':'split','px1':'pixel'}
PRIOR={'fixed':'P2fixed','diam_native':'P2geomNative','angular':'P2mix'}


def measures(p,gm):
    g,f,sk,v,vr,e,er,_=gm
    b=p.mask
    q=c(p.sk & g)/p.length
    r=c(sk & b)/c(sk)
    tp=c(b & g)
    nv,ne=c(v),c(e)
    return dict(f1=2*tp/(p.count+c(g)),cl_dice=2*r*q/(r+q),
                thin_dice=2*c(b&v)/(nv+c(b&vr)),eq_dice=2*c(b&e)/(ne+c(b&er)),
                skel_precision=q,skel_recall=r,thin_recall=c(b&v)/nv,
                area_ratio=p.count/c(g),se=tp/c(g),precision=tp/p.count,
                area=p.count,skeleton=p.length,far_both=p.far)


def pred(mask,remote):
    sk=skeletonize(mask)
    assert sk.any()
    return SimpleNamespace(sk=sk,mask=mask,length=int(c(sk)),count=int(c(mask)),far=int(c(sk&remote)))


def decompose(old,new,gt,q0,q1):
    out={}
    for key,add,drop in [('q_changed',new.sk&~old.mask,old.sk&~new.mask),
                         ('q_within',new.sk&old.mask&~old.sk,old.sk&new.mask&~new.sk)]:
        out[key]=(c(add&gt)-c(drop&gt)-q0*(c(add)-c(drop)))/new.length
    err=abs(sum(out.values())-(q1-q0))
    assert err<1e-10
    return out,err


def fetch(ds,kind,ids,masks,fovs,checks):
    assert ds in TARGETS
    sc=scales(ds)
    idx=discover(DATA,ds)
    assert sorted(idx.ids())==ids
    k=K[ds]
    other=K[next(x for x in TARGETS if x!=ds)]
    keys=('A','B') if kind=='bands' else sc.keys()
    base=json.loads((F01/'audit.json').read_text())
    oldmeta=json.loads(file_for(ds,'B').with_suffix('.json').read_text())
    f02=json.loads((F02/'audit.json').read_text())
    rgb=[load_rgb(idx.get(i).image) for i in ids]
    import hashlib
    rgbsha=hashlib.sha256(b''.join(a.tobytes() for a in rgb)).hexdigest()
    for i,sid in enumerate(ids):
        digest=hashlib.sha256(b''.join(a.tobytes() for a in [rgb[i],fovs[i],masks[0][i],masks[1][i]])).hexdigest()
        assert digest==f02['arrays_sha256'][ds+'/'+sid]
    arrays={}
    cost=[]
    for key in keys:
        fp=file_for(ds,key)
        digest=sha(fp)
        h,w,n=dims(*fovs.shape[1:],sc[key])
        checks['cache'][key]=digest
        if key in ('A','B'):
            assert base['cache_sha256'][ds+'/'+fp.name]==digest
        seconds=peak=''
        if fp.suffix=='.npz':
            with np.load(fp) as z:
                assert list(z['image_ids'])==ids
                assert np.array_equal(z['masks'].astype(bool),masks[0])
                assert np.array_equal(z['fovs'].astype(bool),fovs)
                arrays[key]=z['probs'].astype('f2')
        else:
            meta=json.loads(fp.with_suffix('.json').read_text())
            assert meta['config']==oldmeta['config'] and abs(meta['s']-sc[key])<1e-10
            if key in NEW:
                assert meta['sha256']==digest and meta['rgb_sha256']==rgbsha
                assert meta['image_ids']==ids and meta['dimensions']==[h,w,n]
                assert meta['anchor_mae']<1e-5 and meta['anchor_max']<.002
                seconds,peak=meta['elapsed'],meta['peak_bytes']
                checks['inference'][key]=meta
            arrays[key]=np.load(fp,mmap_mode='r')
        assert arrays[key].shape==fovs.shape and arrays[key].dtype==np.float16
        cost.append(dict(dataset=ds,view=key,scale=sc[key],height=h,width=w,
                         windows_per_fold=n,new_seconds=seconds,peak_allocated_bytes=peak))
    checks['k']=k
    checks['sigmas']=widths(k,other)
    return arrays, cost, k, other


def history(ds,kind):
    res={}
    for path,mapping in [(F01/'image.csv',HIST),(OLD/'generic_image.csv',PRIOR)]:
        if kind=='bands' and mapping==PRIOR:continue
        for r in read(path):
            if r['dataset']!=ds:continue
            for arm,name in mapping.items():
                if r['arm']==name and (arm in VIEWS)==(kind=='views'):
                    res.setdefault((r['image_id'],int(r['reader']),arm),[]).append(r)
    if kind=='bands':
        for r in read(F01/'image.csv'):
            if r['dataset']==ds and r['arm']=='mean':
                res.setdefault((r['image_id'],int(r['reader']),'angular'),[]).append(r)
    return res


def block(ds,kind,dest):
    assert ds in TARGETS and kind in ('bands','views')
    start=time.perf_counter()
    if dest.exists():raise FileExistsError(dest)
    check=dict(cache={},inference={},numpy=np.__version__,scipy=scipy.__version__,
               skimage=skimage.__version__,opencv=cv2.__version__,
               framework=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    ids,subjects,gt,fovs=original(ds)
    _,second=samples(ds,ids)
    masks=(gt,second)
    arrays,cost,k,other=fetch(ds,kind,ids,masks,fovs,check)
    family=('H2',) if kind=='bands' else ('H1','single')
    prev=history(ds,kind)

    def one(i):
        sid=ids[i]
        idcols=dict(dataset=ds,image_id=sid,subject=subjects[i])
        f=fovs[i]
        gms=[geometry(g[i],f,k) for g in masks]
        remote=distance(gms[0][0]|gms[1][0])>2*k
        maps={key:a[i].astype('f') for key,a in arrays.items()}
        if kind=='bands':
            a,b=maps['A'],maps['B']
            probs={key:fusion(a,b,width) for key,width in widths(k,other).items()}
            probs['angular']=(a+b)*.5
        else:
            probs={key:maps[v[0]] if len(v)==1 else (maps[v[0]]+maps[v[1]])*.5
                   for key,v in VIEWS.items()}
        assert all(np.isfinite(p).all() and p.min()>=0 and p.max()<=1 for p in probs.values())
        fixed={key:pred((p>=.5)&f,remote) for key,p in probs.items()}
        obs,detail,logs,stored={},[],[],[]
        matches=0
        maxerr=maxresid=0.
        for arm,obj in fixed.items():
            for j,g in enumerate(gms,1):
                m=measures(obj,g)
                obs[j,arm]=m
                stored.append(dict(**idcols,reader=j,arm=arm,**m))
                for r in prev.get((sid,j,arm),[]):
                    assert r['subject']==subjects[i]
                    for key in METRICS:
                        maxerr=max(maxerr,abs(m[key]-float(r[key])))
                        matches+=1
        assert maxerr<1e-10,(ds,sid,maxerr)
        for name in family:
            cand,refs=FAMILIES[name]
            for ref in refs:
                old=fixed[ref]
                mask,info=matched(probs[cand],f,old.count)
                logs.append(dict(**idcols,family=name,candidate=cand,ref=ref,budget=old.count,
                                 limit=info[0],ties=info[1],used=info[2]))
                for mode,new in [('fixed',fixed[cand]),('equal',pred(mask,remote))]:
                    for j,g in enumerate(gms,1):
                        before=obs[j,ref]
                        after=obs[j,cand] if mode=='fixed' else measures(new,g)
                        effects={m:after[m]-before[m] for m in MET}
                        if mode=='equal':assert effects['area']==0
                        parts,err=decompose(old,new,g[0],before['skel_precision'],after['skel_precision'])
                        maxresid=max(maxresid,err)
                        detail.append(dict(**idcols,reader=j,family=name,mode=mode,candidate=cand,
                                           ref=ref,**effects,**parts))
        return stored,detail,logs,matches,maxerr,maxresid

    rows,detail,logs=[],[],[]
    checks=0
    err=res=0.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for j,(s,d,l,n,x,y) in enumerate(pool.map(one,range(len(ids))),1):
            rows+=s
            detail+=d
            logs+=l
            checks+=n
            err=max(err,x)
            res=max(res,y)
            if j%10==0:print(ds,kind,j,round(time.perf_counter()-start,2),flush=True)
    expected=3 if kind=='bands' else 6
    assert checks==expected*len(ids)*2*len(METRICS)==sum(len(x) for x in prev.values())*len(METRICS)
    check.update(history_values=checks,max_abs_error=err,precision_residual=res,
                 tie_splits=sum(int(r['used']<r['ties']) for r in logs))
    dest.mkdir(exist_ok=False,parents=True)
    for name,table in [('scores',rows),('differences',detail),('ties',logs),('cost',cost)]:
        write(dest/(name+'.csv'),table)
    (dest/'audit.json').write_text(json.dumps(check,indent=2,sort_keys=True),encoding='utf8')
    print(ds,kind,'rows',len(rows),len(detail),'matched',checks,err,'residual',res,
          'seconds',round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv) in (2,3)
    name=sys.argv[1]
    for ds in TARGETS:
        block(ds,name,HERE/(sys.argv[2] if len(sys.argv)>2 else 'results')/(ds+'_'+name))
