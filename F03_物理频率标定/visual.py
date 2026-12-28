"""Create the physical-scale and bandwidth contrast plot from the locked outcome tables."""
from pathlib import Path
import csv
from xml.etree.ElementTree import fromstring

HERE=Path(__file__).resolve().parent
INK,GRAY,SEA,ORANGE='#162f48','#456078','#007970','#b45322'
doc=['<svg xmlns="http://www.w3.org/2000/svg" width="1300" height="844" viewBox="0 0 1300 844">',
     '<rect width="1300" height="844" fill="#f3f6fa"/>',
     '<g font-family="Microsoft YaHei, PingFang SC, sans-serif">']


def txt(x,y,t,size=17,color=INK,bold=False,anc='start'):
    doc.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anc}">{t}</text>')


def line(x,y,x2,y2,color=GRAY,w=1):
    doc.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{w}"/>')


def mark(x,y,m):
    if m=='f1':
        doc.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{SEA}"/>')
    else:
        doc.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{ORANGE}"/>')


txt(37,51,'物理标定的增量随数据集和指标变化',32,bold=True)
txt(38,88,'F03   /   第一份标注，阈值 0.5。横轴为候选减对照，单位为百分点。',19,GRAY)
mark(990,51,'f1')
txt(1010,58,'F1',21,SEA,True)
mark(1100,51,'cl_dice')
txt(1120,58,'clDice',21,ORANGE,True)
for i,(kind,title,refs,limit,step) in enumerate([
        ('views','H1    角尺度双视图减其他双视图',[('diameter','直径比与其中点'),('fixed','固定 0.50 / 0.75')],2.5,.5),
        ('bands','H2    标定高斯核减其他高斯核',[('px2','固定 2 px'),('swap','交换相机标定')],.30,.06)]):
    with (HERE/'results'/(kind+'_primary.csv')).open(encoding='utf-8-sig') as stream:
        tbl={(r['dataset'],r['ref'],r['metric']):r for r in csv.DictReader(stream)}
    yy=113+321*i
    doc.append(f'<rect x="31" y="{yy}" width="1238" height="306" rx="10" fill="white"/>')
    txt(56,yy+38,title,23,INK,True)
    txt(1072,yy+36,'配对差',16,GRAY,False,'end')
    txt(1232,yy+36,'校正后 p',16,GRAY,False,'end')
    axis=lambda n:round(677+304*n/limit,2)
    for j in range(-5,6):
        t=j*step
        x=axis(t)
        line(x,yy+56,x,yy+262,'#798fa0' if j==0 else '#dce4eb',2 if not j else 1)
        txt(x,yy+286,'0' if j==0 else f'{t:g}',14,GRAY,False,'middle')
    for j,ds in enumerate(['CHASEDB1','STARE']):
        for h,(ref,label) in enumerate(refs):
            y=yy+81+(j*2+h)*52
            txt(55,y+6,ds,17,INK,True)
            txt(185,y+6,label,17,GRAY)
            for m,inc,color in [('f1',-10,SEA),('cl_dice',10,ORANGE)]:
                item=tbl[ds,ref,m]
                p=float(item['p_holm'])
                a,b,c=[100*float(item[key]) for key in ('lo','mean','hi')]
                assert -limit<=a<=b<=c<=limit
                line(axis(a),y+inc,axis(c),y+inc,color,2.5)
                mark(axis(b),y+inc,m)
                txt(1072,y+inc+5,f'{b:+.3f}',16,color,True,'end')
                txt(1232,y+inc+5,f'{p:.4f}',16,INK,p<.05,'end')
        if j==0:line(54,yy+159,1231,yy+159,'#e2e8ef')
txt(38,788,'两面板横轴范围不同。横线为 5,000 次配对重采样的 95% 描述性区间。p 值来自双侧符号秩检验，每面板 8 项做 Holm 校正。',17,GRAY)
txt(38,819,'CHASEDB1 按 14 人双眼均值，STARE 按 20 图。区间未作多重校正，未计训练种子差异。',17,GRAY)
doc.append('</g></svg>')
data='\n'.join(doc)
fromstring(data)
(HERE/'F03_主比较.svg').write_bytes(data.encode('utf-8'))
