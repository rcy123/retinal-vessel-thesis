"""Post-hoc diagnostic. Reverse threshold ties only for the four primary comparators.
No change to the original threshold analysis or the original numerical results."""
import sys
import numpy as np
from collections import defaultdict
from evaluate_f03 import (HERE,TARGETS,K,matched,read,write,geometry,distance,original,samples,
                          fetch,pred,measures,PRIMARY,predict,FAMILIES)
from concurrent.futures import ThreadPoolExecutor


def main(out):
    dest=HERE/'results'
    rows=[]
    for ds in TARGETS:
        ids,subjects,g,f=original(ds)
        _,g2=samples(ds,ids)
        masks=(g,g2)
        raw,_,k,other=fetch(ds,'views',ids,masks,f,dict(cache={},inference={}))
        refs={}
        for block in ['views','bands']:
            for r in read(dest/(ds+'_'+block)/'differences.csv'):
                if r['family'] in PRIMARY and r['ref'] in PRIMARY[r['family']] and r['mode']=='equal':
                    refs[r['image_id'],r['reader'],r['ref']]=r
        def one(i):
            data=predict({name:x[i].astype('f') for name,x in raw.items()},k,other)
            fov=f[i]
            gm=[geometry(y[i],fov,k) for y in masks]
            remote=distance(gm[0][0]|gm[1][0])>2*k
            result=[]
            for family,names in PRIMARY.items():
                for name in names:
                    cand=data[FAMILIES[family][0]]
                    old=pred(fov&(data[name]>=.5),remote)
                    a,info=matched(cand,fov,old.count)
                    b,_=matched(cand[::-1,::-1],fov[::-1,::-1],old.count)
                    b=b[::-1,::-1].copy()
                    assert a.sum()==b.sum()==old.count
                    x,y=pred(a,remote),pred(b,remote)
                    for j,geom in enumerate(gm,1):
                        baseline=measures(old,geom)
                        first,rev=measures(x,geom),measures(y,geom)
                        record=refs[ids[i],str(j),name]
                        for met in ('f1','cl_dice','thin_dice','eq_dice','skel_precision'):
                            before=first[met]-baseline[met]
                            after=rev[met]-baseline[met]
                            assert abs(before-float(record[met]))<1e-10
                            result.append(dict(dataset=ds,reader=j,family=family,ref=name,metric=met,
                                subject=subjects[i],image_id=ids[i],tied=info[1],taken=info[2],
                                changed=int((a^b).sum()),original=before,reversed=after))
            return result
        with ThreadPoolExecutor(max_workers=3) as pool:
            for group in pool.map(one,range(len(ids))):
                rows.extend(group)
    keys=['dataset','reader','family','ref','metric']
    table=defaultdict(lambda:defaultdict(list))
    for r in rows:
        table[tuple(r[k] for k in keys)][r['subject']].append([r['original'],r['reversed']])
    summary=[]
    for key,groups in table.items():
        n=len(groups)
        a,b=np.mean([np.mean(ls,axis=0) for ls in groups.values()],axis=0)
        summary.append(dict(zip(keys,key),n=n,original=a,reversed=b,change=b-a,flip=int(a*b<0)))
    assert len(summary)==80 and len(rows)==1920
    out.mkdir(exist_ok=False)
    write(out/'tie_image.csv',rows)
    write(out/'tie_macro.csv',summary)
    print('max abs group shift',max(abs(x['change']) for x in summary),'direction flips',sum(x['flip'] for x in summary))


if __name__=='__main__':
    main(HERE/(sys.argv[1] if len(sys.argv)>1 else 'tie_audit'))
