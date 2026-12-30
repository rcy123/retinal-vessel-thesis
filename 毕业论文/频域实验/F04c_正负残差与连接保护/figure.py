"""Render the frozen comparisons and separate stress test as a standalone vector figure."""
from pathlib import Path
from verify_c import read

ROOT = Path(__file__).resolve().parent
navy, teal, muted, rust = '#112F47', '#00796D', '#47667B', '#B34826'


def draw():
    primary = {(r['dataset'],r['ref'],r['metric']):r for r in read(ROOT/'results/primary.csv')}
    guard = {r['dataset']:r for r in read(ROOT/'rescue/summary.csv') if r['protected']=='guard'}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1220" height="940" viewBox="0 0 1220 940" role="img">',
           '<title>正负高频门控的效果与连接保护边界</title>',
           '<rect width="1220" height="940" fill="white"/>',
           '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

    def label(x,y,txt,size=17,color=navy,bold=False,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'font-weight="{650 if bold else 400}" fill="{color}">{txt}</text>')

    def line(x,y,x2,y2,color='#D8E1E7',w=1):
        svg.append(f'<line x1="{x:.2f}" y1="{y}" x2="{x2:.2f}" y2="{y2}" stroke="{color}" '
                   f'stroke-width="{w}" stroke-linecap="round"/>')

    label(44,46,'F04c     /     第一标注    ·    固定阈值 0.5',17,muted,True)
    label(44,95,'分频候选相对两种基线的变化',32,navy,True)
    label(44,131,'候选减参照，单位为百分点。点表示配对均差，横线为按人或图自举的 95% 区间。',18,muted)
    for name,start,ref in [('双尺度均值 M',215,'M'), ('同规则空间融合',710,'spatial')]:
        label(start+195,186,'相对'+name,22,navy,True,'middle')
        def pos(v):
            assert -.22 <= v <= .33
            return start+385*(v+.22)/.55
        for t in (-.2,-.1,0,.1,.2,.3):
            line(pos(t),225,pos(t),577, '#8399AA' if t==0 else '#E0E8ED', 1.7 if t==0 else 1)
            label(pos(t),217,f'{t:g}'.replace('-','−'),15,muted,False,'middle')
        for idx, (ds,n) in enumerate((('CHASEDB1','14 人'),('STARE','20 图'))):
            y=249+idx*183
            if ref=='M':
                label(44,y,ds+'  ·  '+n,17,muted,True)
            for j,(metric,caption) in enumerate((('thin_dice','细血管 Dice'),('f1','F1'),('cl_dice','clDice'))):
                row=primary[ds,ref,metric]
                if ref=='M':
                    label(56,y+44+46*j,caption,18)
                h=y+38+46*j
                low,mid,upper=(100*float(row[m]) for m in ('lo','mean','hi'))
                color=teal if mid>0 else rust
                line(pos(low),h,pos(upper),h,color,3)
                svg.append(f'<circle cx="{pos(mid):.3f}" cy="{h}" fill="{color}" r="6"/>')
                label(start+464,h+6,f'{mid:+.3f}'.replace('-','−'),17,color,True,'end')
    line(44,408,1174,408)
    line(44,611,1174,611)
    label(44,656,'连接保护只约束删点造成的断裂',24,navy,True)
    label(44,692,'下图为增删各半的机制对照。固定新增位置，再逐个检查删除点的八邻域。',17,muted)
    for x,pts,title in [(54,[(0,1),(1,1),(2,1)],'中点删去会断开'),
                        (290,[(0,1),(1,1),(2,1),(1,0)],'可经上方绕行')]:
        for i in range(3):
            for j in range(3):
                color=rust if i==j==1 else teal if (i,j) in pts else '#E8EEF2'
                svg.append(f'<rect x="{x+18+i*37}" y="{721+j*37}" width="34" height="34" rx="3" fill="{color}"/>')
        label(x+71,863,title,16,navy,True,'middle')
    label(526,739,'因删除而分裂的预测分量数',18,muted,True)
    for j,ds in enumerate(('CHASEDB1','STARE')):
        r=guard[ds]
        h=789+j*48
        label(526,h,ds,18,navy,True)
        label(725,h,r['raw_split_components']+'  →  '+r['protected_split_components'],24,teal,True)
        label(912,h,'涉及 '+r['raw_split_images']+' / '+r['images']+' 张图',17,muted)
    label(44,910,'主候选把删除比例降至四分之一并将骨架点排在最后。两个目标域中，连接检查没有再拦下任何删除。',17,muted)
    svg.append('</g></svg>')
    (ROOT/'选择与连接保护.svg').write_text('\n'.join(svg)+'\n',encoding='utf-8')


if __name__=='__main__':
    draw()
