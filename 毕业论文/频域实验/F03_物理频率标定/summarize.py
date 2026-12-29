"""Compute subject-paired summaries. Only the eight locked tests in each family receive p values."""
from collections import defaultdict
import sys
import csv
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
from design import PRIMARY,FAMILIES,VIEWS

HERE=Path(__file__).resolve().parent
GROUP=('dataset','reader','mode','family','candidate','ref')


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def save(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def summarize(path,kind):
    tables,groups,samples={},defaultdict(lambda:defaultdict(list)),[]
    windows={}
    for ds in ('CHASEDB1','STARE'):
        work=path/(ds+'_'+kind)
        windows[ds]={r['view']:int(r['windows_per_fold']) for r in load(work/'cost.csv')}
        scores=load(work/'scores.csv')
        fields=list(scores[0])[5:]
        for r in scores:
            key=r['dataset'],r['reader'],r['arm']
            tables.setdefault(key,defaultdict(list))[r['subject']].append([float(r[x]) for x in fields])
        diffs=load(work/'differences.csv')
        cols=list(diffs[0])[8:]
        assert cols[0]=='f1' and fields[0]=='f1'
        for r in diffs:
            groups[tuple(r[n] for n in GROUP)][r['subject']].append([float(r[x]) for x in cols])
    means=[]
    for (ds,reader,arm),d in tables.items():
        assert len(d)==(14 if ds=='CHASEDB1' else 20)
        values=np.mean([np.mean(a,0) for a in d.values()],0)
        keys=VIEWS[arm] if arm in VIEWS else ('A','B')
        means.append(dict(dataset=ds,reader=reader,arm=arm,windows=sum(windows[ds][k] for k in keys),
                          **dict(zip(fields,values))))
    paired=[]
    for key,data in groups.items():
        labels=dict(zip(GROUP,key))
        ds,reader,mode,fam,cand,ref=key
        n=len(data)
        assert n==(14 if ds=='CHASEDB1' else 20)
        assert all(len(v)==(2 if ds=='CHASEDB1' else 1) for v in data.values())
        ordered=sorted(data)
        x=np.array([np.mean(data[i],0) for i in ordered])
        assert np.isfinite(x).all()
        for subj,subject in zip(ordered,x):
            samples.append(dict(**labels,subject=subj,**dict(zip(cols,subject))))
        pick=np.random.default_rng(0).integers(0,n,size=(5000,n))
        low,high=np.percentile(x[pick].mean(1),[2.5,97.5],axis=0)
        for j,col in enumerate(cols):
            diff=x[:,j]
            test=(fam in PRIMARY and ref in PRIMARY[fam] and mode=='fixed' and reader=='1'
                  and col in ('f1','cl_dice'))
            p=''
            if test:
                nz=diff[diff!=0]
                p=float(wilcoxon(nz,alternative='two-sided',method='auto').pvalue) if len(nz) else 1.
            paired.append(dict(**labels,metric=col,n=n,mean=diff.mean(),lo=low[j],hi=high[j],
                               positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                               tied=int((diff==0).sum()),p=p,p_holm=''))
    family='H1' if kind=='views' else 'H2'
    tests=sorted([r for r in paired if r['p']!=''],key=lambda r:r['p'])
    assert len(tests)==8 and {r['family'] for r in tests}=={family}
    current=0.
    for i,r in enumerate(tests):
        current=max(current,min(1.,(len(tests)-i)*r['p']))
        r['p_holm']=current
    for name,rows in [('macro',means),('subject',samples),('paired',paired),('primary',tests)]:
        save(path/(kind+'_'+name+'.csv'),rows)
    print(kind,len(means),len(samples),len(paired))
    for ref in PRIMARY[family]:
        passed=True
        for ds in ('CHASEDB1','STARE'):
            t=[r for r in tests if r['ref']==ref and r['dataset']==ds]
            assert len(t)==2
            passed &= all(r['mean']>=0 for r in t) and any(r['p_holm']<.05 and r['mean']>0 for r in t)
            print(ds,ref,[(r['metric'],round(r['mean'],6),round(r['p_holm'],6)) for r in t])
        print(family,ref,'supported' if passed else 'not supported')


if __name__=='__main__':
    summarize(HERE/(sys.argv[2] if len(sys.argv)>2 else 'results'),sys.argv[1])
