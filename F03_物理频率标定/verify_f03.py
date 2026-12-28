"""Portable audit of all fixed comparisons, pairing, adjustment and file coherence."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from math import isfinite
import hashlib
import csv
import sys
import json

HERE=Path(__file__).resolve().parent
CHECKS=0


def check(a,b):
    global CHECKS
    assert isfinite(float(a)) and abs(float(a)-float(b))<1e-10,(a,b)
    CHECKS+=1


def read(file):
    with file.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact(values):
    nonzero=sorted((abs(d),d) for d in values if d!=0)
    assert len(nonzero)==len(values)==len(set(v for v,_ in nonzero))
    ways=[1]
    upper=0
    for rank,(_,d) in enumerate(nonzero,1):
        if d>0:
            upper+=rank
        new=ways+[0]*rank
        for j,n in enumerate(ways):
            new[j+rank]+=n
        ways=new
    end=min(upper,len(ways)-1-upper)
    return min(1.,2*sum(ways[:end+1])/(2**len(values)))


def verify(folder,kind):
    tab,delta=defaultdict(list),defaultdict(list)
    keys=('dataset','reader','mode','family','candidate','ref')
    expected,contrasts=(8,7) if kind=='bands' else (14,14)
    for ds,n in [('CHASEDB1',28),('STARE',20)]:
        root=folder/(ds+'_'+kind)
        a=json.loads((root/'audit.json').read_text())
        assert a['history_values']==n*2*(60 if kind=='views' else 30)
        assert a['max_abs_error']<1e-10 and a['precision_residual']<1e-10
        assert len(a['inference'])==(5 if kind=='views' else 0)
        rows=read(root/'scores.csv')
        names=list(rows[0])[5:]
        assert len(rows)==2*n*expected
        idx={(r['image_id'],r['reader'],r['arm']):r for r in rows}
        assert len(idx)==len(rows)
        for r in rows:
            tab[ds,r['reader'],r['arm'],r['subject']].append(r)
        diff=read(root/'differences.csv')
        assert len(diff)==n*4*contrasts
        met=list(diff[0])[8:]
        for r in diff:
            delta[tuple(r[k] for k in keys)+(r['subject'],)].append(r)
            check(float(r['q_changed'])+float(r['q_within']),r['skel_precision'])
            if r['mode']=='equal':
                check(r['area'],0)
            else:
                x,y=(idx[r['image_id'],r['reader'],r[key]] for key in ('candidate','ref'))
                for name in names:
                    check(r[name],float(x[name])-float(y[name]))
        ties=read(root/'ties.csv')
        assert len(ties)==n*contrasts and all(0<int(r['used'])<=int(r['ties']) for r in ties)
        assert sum(int(r['used'])<int(r['ties']) for r in ties)==a['tie_splits']
    for r in read(folder/(kind+'_macro.csv')):
        tag=r['dataset'],r['reader'],r['arm']
        groups=[tab.pop(k) for k in list(tab) if k[:3]==tag]
        assert len(groups)==(14 if tag[0]=='CHASEDB1' else 20)
        for name in names:
            check(r[name],fmean(fmean(float(x[name]) for x in block) for block in groups))
    assert not tab
    values=defaultdict(list)
    for r in read(folder/(kind+'_subject.csv')):
        tag=tuple(r[k] for k in keys)
        block=delta.pop(tag+(r['subject'],))
        assert len(block)==(2 if tag[0]=='CHASEDB1' else 1)
        for name in met:
            check(r[name],fmean(float(v[name]) for v in block))
            values[tag+(name,)].append(float(r[name]))
    assert not delta
    tests=[]
    for r in read(folder/(kind+'_paired.csv')):
        tag=tuple(r[k] for k in keys)+(r['metric'],)
        v=values.pop(tag)
        assert len(v)==int(r['n'])==(14 if tag[0]=='CHASEDB1' else 20)
        check(r['mean'],fmean(v))
        assert [sum(x>0 for x in v),sum(x<0 for x in v),sum(x==0 for x in v)]==[
            int(r[k]) for k in ('positive','negative','tied')]
        assert float(r['lo'])<=float(r['mean'])<=float(r['hi'])
        if r['p']:
            assert r['mode']=='fixed' and r['reader']=='1' and r['metric'] in ('f1','cl_dice')
            assert r['ref'] in (['diameter','fixed'] if kind=='views' else ['px2','swap'])
            check(r['p'],exact(v))
            tests.append(r)
    assert not values and len(tests)==8
    tests.sort(key=lambda x:float(x['p']))
    assert tests==read(folder/(kind+'_primary.csv'))
    for j,r in enumerate(tests):
        check(r['p_holm'],min(1.,max((8-i)*float(tests[i]['p']) for i in range(j+1))))
    print('PASS',kind,'8 exact signed-rank tests and Holm')


if __name__=='__main__':
    assert __debug__
    for kind in (['bands'] if 'bands-only' in sys.argv else ['bands','views']):
        verify(HERE/'results',kind)
    sig=HERE/'signals'
    assert [len(read(sig/(x+'.csv'))) for x in ('gain','lines','resample')]==[120,96,24]
    assert all(float(r['recon'])<1e-6 for f in ['gain','lines'] for r in read(sig/(f+'.csv')))
    print('PASS',CHECKS,'numerical checks')
    if 'compare' in sys.argv:
        files=0
        for base,repeat in [('signals','复算信号'),('results','复算01')]:
            for f in (HERE/base).rglob('*'):
                if f.is_file():
                    assert sha(f)==sha(HERE/repeat/f.relative_to(HERE/base)),f
                    files+=1
        print('PASS',files,'reproduced files byte-identical')
