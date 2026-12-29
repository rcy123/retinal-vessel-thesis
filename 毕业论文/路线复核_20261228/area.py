"""Adversarial controls on the post hoc candidate. Estimates are descriptive."""
from controls import *
def main():
    out=[]; rows=[]; tests=[]
    for ds in DOMAINS:
        ids,subs,gt,f=original(ds);_,gt2=samples(ds,ids)
        k=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))['datasets'][ds]['k_phys']
        gm=[geom_batch(g,f,k) for g in [gt,gt2]]
        def add(a,p):
            for lab,g in enumerate(gm,1):
                sm,det=score(ds,ids,subs,g,a,p)
                out.append(dict(reader=lab,**sm));rows.extend(dict(reader=lab,**r) for r in det)
        for model in ('L0','P2','M2'):
            full=prob(ds,model+'full')
            mid=prob(ds,'M2one' if model=='M2' else model+'mid')
            mix=(full+mid)/2
            area=mid>=.5
            add(model+'mean',mix)
            add(model+'self',to_area(mix,area,f))
            add(model+'pool',equal_area(mix,area,f))
            add(model+'t60',mix>=.6)
            add(model+'mid',mid)
            add(model+'full',full)
            add(model+'single',to_area(full,area,f))
            if model=='M2':
                aligned=prob(ds,'M2mid')
                add('M2kOwn',to_area((full+aligned)/2,aligned,f))
                add('M2kSame',to_area((full+aligned)/2,area,f))
                del aligned
            del full,mid,mix,area
        for lab in [1,2]:
            sub=[r for r in rows if r['dataset']==ds and r['reader']==lab]
            groups={a:[r for r in sub if r['arm']==a] for a in set(r['arm'] for r in sub)}
            for u,v in [(m+'self',m+ref) for m in ('M2','L0','P2') for ref in ['mean','pool','t60','mid','single','full']]+[('M2self','P2self'),('M2self','L0self'),('M2self','P2full'),('M2kOwn','M2self'),('M2kSame','M2self')]:
                for met in ['f1','cl_dice','thin_dice','eq_dice']:
                    d=grouped(groups[u],met)-grouped(groups[v],met)
                    lo,hi=bootstrap_ci(d)
                    tests.append(dict(dataset=ds,reader=lab,arm=u,ref=v,metric=met,n=len(d),mean_diff=d.mean(),lo=lo,hi=hi,improved=int((d>0).sum())))
        del gm
        save('area_image.csv',rows);save('area_macro.csv',out);save('area_paired.csv',tests)
if __name__=='__main__':main()
