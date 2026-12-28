"""Check every numeric comparison table in the F02 report against the exported data."""
from pathlib import Path
import csv
import re
root=Path(__file__).resolve().parent
report=(root/'F02_高频收益与骨架误差归因.md').read_text(encoding='utf-8-sig')
tables=[b.strip().splitlines()[2:] for b in re.findall(r'(?:^\|.*\n)+',report,re.M)]
assert len(tables)==7
def read(name):
    with (root/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rows=read('summary')+read('cues_summary')+read('joint_summary')
idx={(r['dataset'],r['reader'],r['mode'],r['contrast'],r['metric']):float(r['mean']) for r in rows}
datasets=('CHASEDB1','STARE')
count=0
def check(line,values,prec):
    global count
    v=[float(a.replace('−','-')) for a in re.findall(r'[−+]?0\.\d+|[−+]\d+\.\d+',line)]
    assert len(v)==len(values),(line,v,values)
    assert max(abs(x-y) for x,y in zip(v,values))<=.5*10**(-prec)+1e-12,(line,values)
    count+=len(v)
def value(col,mode='fixed',ctr='highB-mean'):
    return idx[ds,reader,mode,ctr,col]
for i in range(4):
    ds,reader=datasets[i//2],str(i%2+1)
    check(tables[0][i],[value(k) for k in ['d_f1','d_thin_dice','d_skel_precision','d_cl_dice']]
          +[value(k,'equal') for k in ['d_thin_dice','d_skel_precision']],5)
    check(tables[1][i],[sum(value('thin_part_'+op+'_'+part) for op in ('add','del'))
          for part in ('hit','rest')]+[value('d_thin_dice')],5)
    check(tables[2][i],[value(k) for k in ['q_net_changed','q_net_within','d_skel_precision','q_net_short']],5)
    check(tables[4][i],[value(k) for k in ['sk_auc_mean','extended_auc_mean','extended_auc_smoothA','extended_auc_dark']],3)
    mode='equal' if i%2 else 'fixed'
    reader='union'
    check(tables[3][i],[value(k,mode) for k in ['net_near','net_mid','net_far','net_far_changed']],2)
    reader='1'
    line=[]
    for ds in datasets:
        line.extend(value(k,mode,'split-B' if i>=2 else 'split-mean') for k in ['d_f1','d_cl_dice','d_thin_dice'])
    check(tables[5][i],line,5)
for row in read('selection'):
    line=tables[6][datasets.index(row['dataset'])]
    signed=f"{float(row['precision_diff']):+.5f}".replace('-','−')
    assert row['image_id']+' '+signed in line
    count+=1
print('PASS',count,'report values')
