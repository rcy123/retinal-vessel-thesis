"""Post-hoc score ranking and exact same predicted positive budgets. No reader is used to set the budgets."""
from boundary import *
from udgw.metrics import auc_metrics
def rank_table(z,g1,g2,fv,check=False):
    # Same trapezoidal PR AUC as udgw, grouped by distinct scores to handle ties.
    pred=z[fv]
    vals,idx=np.unique(pred,return_inverse=True);n=vals.size
    cnt=np.bincount(idx,minlength=n)[::-1].cumsum()
    out=[]
    for g in [g1,g2]:
        tp=np.bincount(idx,weights=g[fv].astype('d'),minlength=n)[::-1].cumsum()
        rec=np.r_[0.,tp/tp[-1]]
        prec=np.r_[1.,tp/cnt]
        fp=cnt-tp
        pr=np.trapezoid(prec,rec)
        roc=np.trapezoid(rec,np.r_[0.,fp/fp[-1]])
        if check:
            ref=auc_metrics(z,g,fv)
            assert abs(pr-ref['auc_pr'])<1e-10 and abs(roc-ref['auc_roc'])<1e-10,(pr,roc,ref)
        out.append({'auc_pr':pr,'auc_roc':roc})
    return out
def main():
    rows=[];out=[];stats=[]
    for ds,(sc,n) in DOMAINS.items():
        ids,subs,gt,f=original(ds);_,gt2=samples(ds,ids)
        k=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))['datasets'][ds]['k_phys']
        gm=[geom_batch(g,f,k) for g in (gt,gt2)]
        pf=prob(ds,'P2full');pm=(pf+prob(ds,'P2mid'))/2
        for name in ['P2full','P2mix','P2fov','M2full','M2mix','M2mixOne','L0full','L0mix']:
            if name in ['P2full','P2mix']:p=pf if name=='P2full' else pm
            elif name=='P2fov':
                from controls import p_arch
                p=(pf+p_arch(ds,'P2',0.5844 if ds=='CHASEDB1' else 0.8629,ids,gt,f))/2
            else:
                p=prob(ds,name[:2]+'full')
                if 'mix' in name:p=(p+prob(ds,name[:2]+('one' if name.endswith('One') else 'mid')))/2
            def one(i):
                a=rank_table(p[i],gt[i],gt2[i],f[i],check=(name=='P2mix' and i==0))
                same=equal_area(p[i],pm[i]>=.5,f[i]) if name!='P2mix' else (pm[i]>=.5)&f[i]
                return [dict(reader=j+1,dataset=ds,arm=name,image_id=ids[i],subject=subs[i],**a[j],**obs(gm[j][i],same,.5)) for j in (0,1)]
            rr=[item for pair in POOL.map(one,range(n)) for item in pair]
            for lab in (1,2):
                g=[r for r in rr if r['reader']==lab]
                mac={kk:np.mean([x[kk] for x in g]) for kk in list(g[0])[5:]}
                print(ds,lab,name,*[round(float(mac[kk]),5) for kk in ('auc_pr','auc_roc','f1','cl_dice','thin_dice')],flush=True)
                out.append(dict(reader=lab,dataset=ds,arm=name,**mac))
            rows.extend(rr); del p
        for lab in (1,2):
            def col(a,m):
                return grouped([r for r in rows if r['dataset']==ds and r['reader']==lab and r['arm']==a],m)
            for a,b in [('P2mix','P2full'),('M2mix','P2mix'),('M2mix','M2mixOne'),('M2mix','M2full'),('M2full','P2full'),('P2mix','P2fov'),('L0mix','L0full')]:
                for m in ('auc_pr','auc_roc','f1','cl_dice','thin_dice'):
                    d=col(a,m)-col(b,m); lo,hi=bootstrap_ci(d)
                    stats.append(dict(dataset=ds,reader=lab,arm=a,ref=b,metric=m,n=len(d),mean_diff=d.mean(),lo=lo,hi=hi,improved=int((d>0).sum())))
        save('rank_macro.csv',out);save('rank_image.csv',rows);save('rank_paired.csv',stats)
        del gm,pf,pm
if __name__=='__main__':main()
