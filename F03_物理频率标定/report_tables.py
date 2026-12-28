"""Materialize table blocks once and check the published tables against CSV."""
from pathlib import Path
import sys
from summarize import load

HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'
REPORT=HERE/'F03_物理频率标定必要性验证.md'
dslist=['CHASEDB1','STARE']
labels={'A':'仅角尺度 A','B':'仅中间尺度 B','diam':'仅直径比','native':'原图','angular':'角尺度双视图',
        'diameter':'直径比双视图','fixed':'固定倍率双视图','A_diam':'A 与直径比','A_native':'A 与原图',
        'diam_native':'直径比与原图','downK':'双视图 0.8k','upK':'双视图 1.2k',
        'cal':'标定 k','px1':'固定 1 px','px2':'固定 2 px','px3':'固定 3 px','swap':'交换 k',
        'sigma08':'0.8k','sigma12':'1.2k'}
def nums(r,columns,fmt='.5f'):
    return [format(float(r[col]),fmt).replace('-','−') for col in columns.split()]


def table(cols,rows,nt):
    def line(x):
        return '| '+' | '.join(map(str,x))+' |'
    return '\n'.join([line(cols),line(['---']*nt+['---:']*(len(cols)-nt))]+[line(r) for r in rows])


def render():
    blocks={}
    primary=[]
    sensitivity=[]
    for kind,controls in [('views',['diameter','fixed']),('bands',['px2','swap'])]:
        results=load(ROOT/(kind+'_paired.csv'))
        idx={(r['dataset'],r['reader'],r['mode'],r['ref'],r['metric']):r
             for r in results if r['family']!='single'}
        for ds in dslist:
            for ref in controls:
                row=[ds,labels[ref]]
                for met in ['f1','cl_dice']:
                    item=idx[ds,'1','fixed',ref,met]
                    row.extend(nums(item,'mean','+.6f')+nums(item,'p_holm','.5f'))
                primary.append(row)
                sensitivity.append([ds,labels[ref]]+[nums(idx[ds,reader,mode,ref,met],'mean','+.5f')[0]
                      for reader,mode in [('1','equal'),('2','fixed'),('2','equal')] for met in ['f1','cl_dice']])
        raw=load(ROOT/(kind+'_macro.csv'))
        for ds in dslist:
            src={r['arm']:r for r in raw if r['dataset']==ds and r['reader']=='1'}
            if kind=='views':
                arms=['native','diam','A','B','diameter','fixed','angular','downK','upK','A_diam','A_native','diam_native']
                extra='每折窗口'
                vals={arm:src[arm]['windows'] for arm in arms}
            else:
                arms=['px1','px2','px3','swap','sigma08','cal','sigma12','angular']
                import json
                s=json.loads((ROOT/(ds+'_bands')/'audit.json').read_text())['sigmas']
                vals={arm:f'{sig:.3f}' for arm,sig in s.items()}
                vals['angular']='—'
                extra='σ / px'
            rows=[[labels[arm],vals[arm]]+nums(src[arm],'f1 cl_dice thin_dice eq_dice skel_precision')+
                  nums(src[arm],'far_both','.2f') for arm in arms]
            blocks[kind+'_'+ds]=table(['条件',extra,'F1','clDice','细血管','等效层','骨架精确率','远处骨架'],rows,1)
    blocks['primary']=table(['数据','对照','ΔF1','校正 p','ΔclDice','校正 p'],primary,2)
    blocks['sensitivity']=table(['数据','对照','①等面积 F1','①等面积 clD','②固定 F1','②固定 clD','②等面积 F1','②等面积 clD'],sensitivity,2)
    return blocks


if __name__=='__main__':
    blocks=render()
    body=REPORT.read_text(encoding='utf8')
    if '--fill' in sys.argv:
        for name,val in blocks.items():
            marker='{{'+name+'}}'
            assert body.count(marker)==1
            body=body.replace(marker,val)
        REPORT.write_bytes(body.encode('utf8'))
    for name,block in blocks.items():
        assert block in body,name
    print('Verified',len(blocks),'tables,',sum(len(t.splitlines())-2 for t in blocks.values()),'data rows')
