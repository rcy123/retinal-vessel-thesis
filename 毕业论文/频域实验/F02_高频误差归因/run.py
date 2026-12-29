"""F02 analysis. All predictions are existing DRIVE-P2 maps. Python 3.12."""
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
import scipy
import skimage

from mechanism import matched, components, distance, describe, cues, compare, feature_scores

HERE=Path(__file__).resolve().parent
F01=HERE.parent/'F01_频带贡献分解'
sys.path.insert(0,str(F01))
import band_probe as f01
from evaluate import DOMAINS, RUN, ROOT, CACHE, geometry, obs
from boundary import DATA, discover, load_mask, load_rgb, samples

ALLOW=('CHASEDB1','STARE')
PAIRS=(('highB','mean'),('split','mean'),('split','B'))
NAMES=('mean','B','highB','split')
IDS=('dataset','reader','mode','contrast','image_id','subject')
GROUP=IDS[:4]


def write(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bundle(ds, audit):
    assert ds in ALLOW
    k=f01.K[ds]
    for file in [RUN/'p2_cross'/'P2'/ds/('s_'+DOMAINS[ds][0])/'probs_ens.npz',
                 CACHE/(ds+'_P2_mid.npy')]:
        key=ds+'/'+file.name
        assert sha(file)==audit['cache_sha256'][key], key
    ids,subjects,masks,fovs=f01.original(ds)
    index=discover(DATA,ds)
    assert sorted(index.ids())==ids
    _,other=samples(ds,ids)
    a,b=f01.prob(ds,'P2full'),f01.prob(ds,'P2mid')
    assert a.shape==b.shape==masks.shape==other.shape==fovs.shape
    assert np.isfinite(a).all() and np.isfinite(b).all()
    maps={key:np.clip(p,0,1) for key,p in f01.arms(a,b,k) if key in NAMES}
    assert set(maps)==set(NAMES)
    for i,sid in enumerate(ids):
        sample=index.get(sid)
        assert np.array_equal(load_mask(sample.mask).astype(bool),masks[i])
        assert str(sample.subject)==subjects[i]
        image=load_rgb(sample.image)
        assert image.shape[:2]==a[i].shape
        yield sid,subjects[i],image,a[i],{key:p[i] for key,p in maps.items()},fovs[i],(masks[i],other[i])


def aggregate(rows):
    by_group=defaultdict(lambda:defaultdict(list))
    metrics=[x for x in rows[0] if x not in IDS]
    for row in rows:
        key=tuple(row[x] for x in GROUP)
        by_group[key][row['subject']].append([row[m] for m in metrics])
    subject_rows, summary=[],[]
    for key,data in by_group.items():
        n=len(data)
        assert n==(14 if key[0]=='CHASEDB1' else 20)
        ids=dict(zip(GROUP,key))
        values=[]
        for subj,block in sorted(data.items()):
            assert len(block)==(2 if key[0]=='CHASEDB1' else 1)
            nums=np.asarray(block,dtype=np.float64)
            count=np.isfinite(nums).sum(0)
            avg=np.divide(np.nansum(nums,axis=0),count,out=np.full(len(count),np.nan),where=count!=0)
            values.append(avg)
            subject_rows.append(dict(**ids,subject=subj,**dict(zip(metrics,avg))))
        # Group columns with the same missingness. Identical draws for matched subjects.
        values=np.asarray(values)
        columns=defaultdict(list)
        for j in range(len(metrics)):
            columns[tuple(np.isfinite(values[:,j]))].append(j)
        for valid,cols in columns.items():
            v=values[np.array(valid)][:,cols]
            nv=len(v)
            if nv:
                picks=np.random.default_rng(0).integers(0,nv,size=(5000,nv))
                # Bound memory when many decomposition fields share the same subjects.
                intervals=np.concatenate([np.quantile(v[:,i:i+24][picks].mean(axis=1),
                                              (0.025,0.975),axis=0)
                                          for i in range(0,len(cols),24)],axis=1)
            for j,col in enumerate(cols):
                x=v[:,j]
                low,high=intervals[:,j] if nv else (np.nan,np.nan)
                summary.append(dict(**ids,metric=metrics[col],n=nv,images=sum(
                    np.isfinite(np.asarray(block)[:,col]).sum() for block in data.values()),
                    mean=x.mean() if nv else np.nan,lo=low,hi=high,
                    positive=int((x>0).sum()),negative=int((x<0).sum()),tied=int((x==0).sum())))
    return subject_rows,summary


def execute(dest):
    assert __debug__, 'Do not disable checks'
    if dest.exists():
        raise FileExistsError(dest)
    stamp=perf_counter()
    audit=json.loads((F01/'results/audit.json').read_text())
    assert sha(F01/'band_probe.py')==audit['script_sha256']
    files=[HERE/'mechanism.py',HERE/'run.py',F01/'band_probe.py',F01/'results/image.csv',
           f01.OLD/'predict.py',f01.OLD/'evaluate.py',f01.OLD/'boundary.py',
           ROOT/'src/udgw/metrics.py',ROOT/'src/udgw/data.py']
    state=dict(python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,
               scipy=scipy.__version__,skimage=skimage.__version__,draws=5000,seed=0,
               framework=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
               cache_sha256=audit['cache_sha256'],files={p.name:sha(p) for p in files},
               arrays_sha256={})
    reference={(x['dataset'],x['image_id'],int(x['reader']),x['arm']):x
               for x in read(F01/'results/image.csv') if x['arm'] in NAMES}
    assert len(reference)==384
    rows,features,ties=[],[],[]
    err,checks=0.,0
    for ds in ALLOW:
        k=f01.K[ds]
        for i,(sid,subj,rgb,a,maps,f,labels) in enumerate(bundle(ds,audit)):
            state['arrays_sha256'][ds+'/'+sid]=hashlib.sha256(b''.join(x.tobytes()
                                                     for x in [rgb,f,*labels])).hexdigest()
            gm=[geometry(y,f,k) for y in labels]
            gtcc=[components(g[0]) for g in gm]
            dt=[distance(g[0]) for g in gm]
            fixed={key:describe((p>=.5)&f,f) for key,p in maps.items()}
            scores={}
            for reader,g in enumerate(gm,1):
                for key,p in maps.items():
                    prev=reference.pop((ds,sid,reader,key))
                    assert prev['subject']==subj
                    result=obs(g,p,.5)
                    scores[reader,key]=result
                    for m in f01.METRICS:
                        err=max(err,abs(result[m]-float(prev[m])))
                        checks+=1
                    assert err<1e-10
            signals=cues(a,maps['B'],rgb[:,:,1].astype('f')/255,k)
            for name,base in PAIRS:
                contrast=name+'-'+base
                old=fixed[base]
                pred,info=matched(maps[name],f,old.count)
                ties.append(dict(dataset=ds,image_id=sid,subject=subj,contrast=contrast,
                                 budget=old.count,threshold=info[0],ties=info[1],used=info[2]))
                for mode,new in [('fixed',fixed[name]),('equal',describe(pred,f))]:
                    for j,g in enumerate(gm):
                        pre=scores[j+1,base]
                        post=scores[j+1,name] if mode=='fixed' else obs(g,new.mask,.5)
                        key=dict(dataset=ds,reader=j+1,mode=mode,contrast=contrast,
                                 image_id=sid,subject=subj)
                        measures,sets=compare(old,new,g,dt[j],gtcc[j],gm[1-j][0],k,pre,post)
                        rows.append(dict(**key,**measures))
                        if name=='highB':
                            features.append(dict(**key,**feature_scores(sets,g[0],signals)))
            if i%5==0 or i+1==DOMAINS[ds][1]:
                print(ds,i+1,sid,'elapsed',round(perf_counter()-stamp,1),flush=True)
    assert not reference and checks==3840 and len(rows)==576 and len(features)==192 and len(ties)==144
    assert all(r['d_area']==0 for r in rows if r['mode']=='equal')
    subjects,summary=aggregate(rows)
    fs,ft=aggregate(features)
    assert len(subjects)==408 and len(fs)==136
    state.update(f01_values=checks,max_f01_error=err,max_identity_error=max(r['max_residual'] for r in rows),
                 max_ties=max(t['ties'] for t in ties),tie_splits=sum(t['used']<t['ties'] for t in ties))
    output=dict(image=rows,subject=subjects,summary=summary,cues_image=features,cues_subject=fs,
                cues_summary=ft,area_ties=ties)
    state['row_counts']={k:len(v) for k,v in output.items()}
    audit_json=json.dumps(state,indent=2,sort_keys=True,allow_nan=False,
                          default=lambda value: value.item())
    dest.mkdir(parents=True,exist_ok=False)
    for key,table in output.items():
        write(dest/(key+'.csv'),table)
    (dest/'audit.json').write_text(audit_json,encoding='utf-8')
    print(state['row_counts'],'F01',err,'identity',state['max_identity_error'],
          'seconds',round(perf_counter()-stamp,1))


if __name__=='__main__':
    execute(HERE/(sys.argv[1] if len(sys.argv)>1 else 'results'))
