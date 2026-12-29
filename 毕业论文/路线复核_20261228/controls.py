from boundary import *
import time
def p_arch(ds,model,scale,ids,gt,fov):
    folder={'L0':'p1_scale/L0','P2':'p2_cross/P2'}[model]
    z=np.load(RUN/folder/ds/f's_{scale:.4f}'/'probs_ens.npz')
    assert ids==list(z['image_ids']) and np.array_equal(fov,z['fovs'].astype(bool))
    assert np.array_equal(gt,z['masks'].astype(bool))
    return z['probs'].astype('f')
def freq(fine,full,k):
    lp=lambda x:cv2.GaussianBlur(x,(0,0),k)
    return np.stack([np.clip(h+lp(l-h),0,1) for h,l in zip(fine,full)])
def to_area(pred,reference,f):
    return np.stack([equal_area(u,v>=0.5,mask) for u,v,mask in zip(pred,reference,f)])
def summary(rows,source):
    comp=[]
    for ds in DOMAINS:
        for lab in (1,2):
            sub=[r for r in rows if r['dataset']==ds and r['reader']==lab]
            names=sorted(set(r['arm'] for r in sub)); idx={a:[x for x in sub if x['arm']==a] for a in names}
            for a in names:
                refs=['P2full','P2mix']
                key=a[:2]
                if key in ['P2','M2','L0']:refs.extend([key+'full',key+'mix'])
                if a.endswith('mix'):refs.extend([key+'const',key+'fov',key+'wide',key+'cap',key+'mixOne'])
                if a.endswith('R1'):refs.extend(['P2mixR1','P2fullR1','M2fullR1',a[:-2]])
                if a=='M2budget':refs.extend(['M2mixOneBudget'])
                for b in sorted(set(refs).intersection(names)-{a}):
                    for metric in ('f1','cl_dice','thin_dice','eq_dice'):
                        x=grouped(idx[a],metric); y=grouped(idx[b],metric)
                        lo,hi=bootstrap_ci(x-y)
                        comp.append(dict(dataset=ds,reader=lab,arm=a,ref=b,metric=metric,n=len(x),mean_diff=(x-y).mean(),lo=lo,hi=hi,improved=int((x>y).sum())))
    save(source+'_paired.csv',comp)
def main():
    rows=[];mac=[]
    meta=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))
    for ds,(sc,n) in DOMAINS.items():
        ids,subs,gt,f=original(ds); _,gt2=samples(ds,ids)
        k=meta['datasets'][ds]['k_phys']
        scalefov=0.5844 if ds=='CHASEDB1' else 0.8629
        gm=[geom_batch(g,f,k) for g in [gt,gt2]]
        def add(a,p):
            assert len(p)==n and np.isfinite(p).all()
            for j,g in enumerate(gm,1):
                summary,detail=score(ds,ids,subs,g,a,p)
                mac.append(dict(reader=j,**summary));rows.extend(dict(reader=j,**q) for q in detail)
        budget=None
        for model in ['P2','M2','L0']:
            full=prob(ds,model+'full'); add(model+'full',full)
            add(model+'fullR1',self_r1(full,model,f))
            if model!='M2':
                fv=p_arch(ds,model,scalefov,ids,gt,f)
                add(model+'fov',(full+fv)/2)
                nat=p_arch(ds,model,1.,ids,gt,f)
                add(model+'wide',(full+nat)/2)
                add(model+'cap',(full+(fv if ds=='CHASEDB1' else nat))/2)
                del fv,nat
            mid=prob(ds,model+'mid')
            mix=(full+mid)/2
            add(model+'mix',mix)
            add(model+'mixR1',self_r1(mix,model,f))
            alt=freq(mid,full,k)
            add(model+'freq',alt)
            add(model+'freqEqual',to_area(alt,mix,f))
            del alt
            if model=='P2':budget=mix>=.5
            else:add(model+'budget',to_area(mix,budget,f))
            if model=='M2':
                one=(full+prob(ds,'M2one'))/2
                add('M2mixOne',one);add('M2mixOneBudget',to_area(one,budget,f))
                del one
            if model!='M2':
                key=CACHE/f"{ds}_{model}_const.json"
                for _ in range(115):
                    if key.exists(): break
                    time.sleep(2)
                assert key.exists(),key
                add(model+'const',(full+prob(ds,model+'const'))/2)
            save('controls_macro.csv',mac);save('controls_image.csv',rows)
            del mid,full,mix
        del gm
    summary(rows,'controls')
    audit=[]
    for key,arm in [('l0_maxpool','L0'),('p2_scale_u03_16','P2'),('m2_x12_local_retrain','M2')]:
        with np.load(RUN/('oof_probs_'+key+'.npz')) as z:
            g=z['masks'].astype(bool);f=z['fovs'].astype(bool);p=z['probs'].astype('f');ids=list(z['image_ids'])
        assert set(ids)==set(map(str,range(21,41)))
        assert np.array_equal(p,(p+p)/2)
        with (RUN/('oof_'+key+'.csv')).open(encoding='utf-8-sig') as f1:original_table={r['image_id']:r for r in csv.DictReader(f1)}
        for i,sid in enumerate(ids):
            pred=(p[i]>=.5)&f[i]
            audit.append(dict(model=arm,id=sid,area_ratio=div(pred.sum(),(g[i]&f[i]).sum()),**{k:float(original_table[sid][k]) for k in ['f1','cl_dice','thin_dice','thin_recall','se','sp']}))
    save('drive_oof.csv',audit)
if __name__=='__main__':main()
