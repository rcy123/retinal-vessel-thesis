"""Post-hoc joint distance to the union of both labels, primary contrast only."""
import sys
import json
import numpy as np
from run import HERE, ALLOW, bundle, f01, describe, distance, matched, read, write, aggregate


def main(dest):
    source=read(dest/'image.csv')
    index={(r['dataset'],r['image_id'],r['mode']):r for r in source
           if r['reader']=='1' and r['contrast']=='highB-mean'}
    audit=json.loads((f01.HERE/'results/audit.json').read_text())
    rows=[]
    for ds in ALLOW:
        k=f01.K[ds]
        for sid,sub,rgb,a,maps,f,labels in bundle(ds,audit):
            old=describe((maps['mean']>=.5)&f,f)
            d=distance((labels[0]|labels[1])&f)
            candidates={'fixed':(maps['highB']>=.5)&f,'equal':matched(maps['highB'],f,old.count)[0]}
            for mode,newmask in candidates.items():
                new=describe(newmask,f)
                rec=index.pop((ds,sid,mode))
                row=dict(dataset=ds,reader='union',mode=mode,contrast='highB-mean',image_id=sid,subject=sub)
                for op,first,second in [('add',new,old),('del',old,new)]:
                    sel=first.sk & ~second.sk & (d>0)
                    v=d[sel]
                    assert len(v)==int(rec['sk_'+op+'_neither'])
                    stats=dict(near=v<=2, mid=(v>2)&(v<=2*k), far=v>2*k)
                    for label,where in stats.items():
                        flags=dict(changed=~second.mask[sel],within=second.mask[sel])
                        for name,which in flags.items():
                            row[op+'_'+label+'_'+name]=np.count_nonzero(where & which)
                            row[op+'_'+label+'_'+name+'_long']=np.count_nonzero(where & which & ~first.short[sel])
                        row[op+'_'+label]=np.count_nonzero(where)
                    assert sum(row[op+'_'+l+'_'+f] for l in stats for f in flags)==len(v)
                for col in list(row):
                    if col.startswith('add_'):
                        row['net_'+col[4:]]=row[col]-row['del_'+col[4:]]
                assert sum(row['net_'+l] for l in stats)==int(rec['sk_add_neither'])-int(rec['sk_del_neither'])
                rows.append(row)
    assert not index and len(rows)==96
    subjects,summary=aggregate(rows)
    for name,table in [('image',rows),('subject',subjects),('summary',summary)]:
        write(dest/('joint_'+name+'.csv'),table)
    print('Union cross-check:',len(rows),len(subjects),len(summary))


if __name__=='__main__':
    main(HERE/(sys.argv[1] if len(sys.argv)>1 else 'results'))
