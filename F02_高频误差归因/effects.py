"""Paired effect plot from summary.csv. Coordinates are in percentage points."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent
with (root/'results/summary.csv').open(encoding='utf-8-sig') as f:
    table={(r['dataset'],r['reader'],r['mode'],r['metric']):r for r in csv.DictReader(f)
           if r['contrast']=='highB-mean'}
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="746" viewBox="0 0 1280 746">',
     '<rect width="1280" height="746" fill="#f5f8fa"/>',
     '<g font-family="Microsoft YaHei, PingFang SC, sans-serif">']
ink='#17324a'
sub='#46637a'
primary='#087c75'
alternate='#ad542a'


def text(x,y,s,size=17,color=ink,bold=False,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
               f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(s)}</text>')


def line(x0,y0,x1,y1,color,width=1):
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{width}"/>')


def mark(x,y,mode):
    if mode=='fixed':
        svg.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{primary}"/>')
    else:
        svg.append(f'<rect x="{x-5}" y="{y-5}" width="10" height="10" fill="{alternate}"/>')


text(38,53,'替换较细视图的高频后，细血管与骨架表现分化',30,bold=True)
text(38,92,'F02   /   相对双尺度均值的配对差，单位为百分点',19,sub)
for x,label,mode in [(858,'固定阈值 0.5','fixed'),(1042,'逐图等面积','equal')]:
    mark(x,87,mode)
    text(x+15,93,label)
groups=[('CHASEDB1','1'),('CHASEDB1','2'),('STARE','1'),('STARE','2')]
for z,(metric,title,lo,hi,step) in enumerate([
        ('d_thin_dice','细血管 Dice · 原图 3 px',-.5,1.,.25),
        ('d_eq_dice','细血管 Dice · 等效管径',-.3,.45,.15),
        ('d_skel_precision','预测骨架精确率',-2.5,.5,.5),
        ('d_cl_dice','clDice',-1.5,.6,.3)]):
    x,y=30+(z%2)*622,120+(z//2)*277
    svg.append(f'<rect x="{x}" y="{y}" width="602" height="262" rx="10" fill="#fff"/>')
    text(x+20,y+34,title,20,bold=True)
    axis=lambda v:round(x+175+395*(v-lo)/(hi-lo),2)
    for i in range(round((hi-lo)/step)+1):
        v=lo+step*i
        xx=axis(v)
        zero=abs(v)<1e-6
        line(xx,y+53,xx,y+222,'#8197a5' if zero else '#d8e2e9',1.8 if zero else 1)
        text(xx,y+246,'0' if zero else f'{v:g}',14,sub,False,'middle')
    for j,(ds,reader) in enumerate(groups):
        yy=y+74+j*42
        text(x+20,yy+6,ds+'  ·  '+reader,16,sub)
        for mode,d,color in [('fixed',-7,primary),('equal',7,alternate)]:
            row=table[ds,reader,mode,metric]
            a,b,c=[100*float(row[q]) for q in ('lo','mean','hi')]
            assert lo<=a<=b<=c<=hi,(row,a,b,c)
            line(axis(a),yy+d,axis(c),yy+d,color,2.5)
            mark(axis(b),yy+d,mode)
text(38,701,'横线为 5,000 次主体配对重采样的 95% 描述性区间。1 和 2 表示同一批图像的两份参考标注。',17,sub)
text(38,729,'各面板横轴范围不同。CHASEDB1 按 14 人双眼均值，STARE 按 20 图。区间未校正多重比较，未覆盖训练随机性。',16,sub)
svg.append('</g></svg>')
value='\n'.join(svg)
ET.fromstring(value)
(root/'配对效应.svg').write_text(value,encoding='utf-8')
