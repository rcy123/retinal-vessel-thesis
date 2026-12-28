"""Independent table audit using the Python standard library. Run after joint.py and figures.py."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent


def load(root,name):
    with (root/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(root):
    audit=json.loads((root/'audit.json').read_text())
    assert audit['f01_values']==3840 and audit['max_f01_error']<1e-10
    assert audit['max_identity_error']<1e-10 and len(audit['arrays_sha256'])==48
    for script in ('mechanism.py','run.py'):
        assert sha(HERE/script)==audit['files'][script]
    checked=0

    def check(value,b):
        nonlocal checked
        v=float(value)
        assert (math.isnan(v) and math.isnan(b)) or abs(v-b)<1e-10,(v,b)
        checked+=1

    for family in ('','cues_','joint_'):
        keys=('dataset','reader','mode','contrast')
        items=load(root,family+'image')
        grouped=defaultdict(list)
        for row in items:
            grouped[tuple(row[s] for s in keys+('subject',))].append(row)
        subjects=load(root,family+'subject')
        summaries=load(root,family+'summary')
        values=defaultdict(list)
        for row in subjects:
            tag=tuple(row[s] for s in keys+('subject',))
            block=grouped.pop(tag)
            assert len(block)==(2 if tag[0]=='CHASEDB1' else 1)
            for name,v in row.items():
                if name not in keys+('subject',):
                    a=[float(r[name]) for r in block if math.isfinite(float(r[name]))]
                    check(v,sum(a)/len(a) if a else math.nan)
                    if a:
                        values[tag[:-1]+(name,)].append(float(v))
        assert not grouped
        for record in summaries:
            tag=tuple(record[s] for s in keys+('metric',))
            vals=values.pop(tag,[])
            assert len(vals)==int(record['n'])
            check(record['mean'],sum(vals)/len(vals) if vals else math.nan)
            assert [int(record[name]) for name in ('positive','negative','tied')]==[
                sum(v>0 for v in vals),sum(v<0 for v in vals),sum(v==0 for v in vals)]
        assert not values
    rows=load(root,'image')
    idx={(x['dataset'],x['image_id'],x['reader'],x['contrast'],x['mode']):x for x in rows}
    assert len(idx)==len(rows)==576
    for (ds,sid,reader,pair,mode),r in idx.items():
        v=lambda name:float(r[name])
        other=idx[ds,sid,'2' if reader=='1' else '1',pair,mode]
        for p in ['px_add','px_del','sk_add','sk_del']:
            for name in ['n','neither','both']:
                check(other[p+'_'+name],v(p+'_'+name))
            check(other[p+'_only_reader'],v(p+'_only_other'))
        for name in ('base','post'):
            check(v(name+'_skel_precision'),v(name+'_sk_in')/v(name+'_length'))
            assert v(name+'_length')==v(name+'_sk_in')+v(name+'_sk_eq_near')+v(name+'_sk_eq_far')
        check(v('d_skel_precision'),v('q_net_within')+v('q_net_changed'))
        for size in ('thin','eq'):
            check(v('d_'+size+'_dice'),sum(v(size+'_part_'+op+'_'+comp) for op in ('add','del') for comp in ('rest','hit')))
        assert v('d_area')==v('px_add_n')-v('px_del_n')
        if mode=='equal':
            assert v('d_area')==0
    ties=load(root,'area_ties')
    assert len(ties)==144 and all(0<int(r['used'])<=int(r['ties']) for r in ties)
    cases=load(root,'selection')
    assert len(cases)==6
    for ds in ('CHASEDB1','STARE'):
        ordered=sorted([(float(r['d_skel_precision']),r['image_id']) for r in rows
                        if (r['dataset'],r['reader'],r['contrast'],r['mode'])==(ds,'1','highB-mean','fixed')])
        selected=[x for x in cases if x['dataset']==ds]
        assert [x['image_id'] for x in selected]==[ordered[i][1] for i in [0,(len(ordered)-1)//2,-1]]
        png=root/'figures'/(ds+'.png')
        if png.is_file():
            assert all(x['figure_sha256']==sha(png) for x in selected)
    print('PASS',root.name,'numeric checks',checked,'rows',len(rows),'selection',len(cases))


if __name__=='__main__':
    assert __debug__
    orig=HERE/'results'
    verify(orig)
    if len(sys.argv)>1:
        copy=HERE/sys.argv[1]
        verify(copy)
        files=[p for p in orig.rglob('*') if p.is_file() and p.suffix in ('.csv','.json','.png')]
        for p in files:
            assert sha(p)==sha(copy/p.relative_to(orig)),p
        print('PASS byte-identical files',len(files))
