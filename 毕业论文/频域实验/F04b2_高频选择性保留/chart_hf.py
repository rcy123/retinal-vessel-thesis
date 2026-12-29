"""Draw the primary and post-hoc contrasts separately on common axes."""
import argparse
from pathlib import Path
from analyze_hf import read, HERE


def chart(main, post, path):
    def series(folder):
        return {(r['dataset'], r['arm'], r['metric']):r for r in read(folder/'paired.csv')
                if r['reader']=='1' and r['mode']=='fixed' and r['scale']=='all' and r['ref']=='M'}
    scores = {**series(main), **series(post)}
    dark, muted, blue, amber = '#15324B','#506A7D','#096F82','#A44D14'
    art = ['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="804" viewBox="0 0 1160 804" role="img">',
           '<title>第一标注下不同高频干预相对双尺度均值的变化</title>',
           '<rect width="1160" height="804" fill="white"/>',
           '<g font-family="Segoe UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

    def text(x,y,s,size=17,color=dark,weight=400,anchor='start'):
        art.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

    def line(x,y,xx,yy,color,width=1):
        art.append(f'<line x1="{x:.2f}" y1="{y}" x2="{xx:.2f}" y2="{yy}" stroke="{color}" '
                   f'stroke-width="{width}" stroke-linecap="round"/>')

    text(36,39,'F04b2   /   跨尺度高频选择',17,muted,600)
    text(36,85,'细血管收益与骨架表现',31,dark,700)
    text(36,120,'相对双尺度均值 M 的配对差，单位为百分点。第一标注，固定阈值 0.5。',18,muted)
    for name,x in [('细血管 Dice',414),('clDice',860)]:
        text(x,166,name,21,dark,600,'middle')
    for (ds,legend),top in zip([('CHASEDB1','14 人'),('STARE','20 图')],[204,467]):
        text(36,top,ds+'   ·   '+legend,17,muted,600)
        art.append(f'<rect x="24" y="{top+103}" width="1112" height="36" rx="4" fill="#E8F5F5"/>')
        line(36,top+177,1124,top+177,'#CAD7DF')
        for metric,start,low,high,ticks in [
                ('thin_dice',250,-.05,.65,[0,.2,.4,.6]), ('cl_dice',695,-1.1,.2,[-1,-.75,-.5,-.25,0])]:
            def pos(v):
                if not low <= v <= high:
                    raise ValueError(v)
                return start + 330*(v-low)/(high-low)
            for tick in ticks:
                x = pos(tick)
                line(x,top+16,x,top+218,'#8097A6' if tick==0 else '#DDE6EB',1.5 if tick==0 else 1)
                text(x,top+8,f'{tick:g}'.replace('-','−'),14,muted,anchor='middle')
            for i,(arm,label) in enumerate([('highB','全部换入 B 高频'),('uniform','等强度统一减弱'),
                                           ('line','线状门控'),('spatial','同权重空间融合'),
                                           ('line_rank','定额排序（事后）')]):
                y = top + 41 + 40*i
                color = blue if i==2 else amber if i==4 else muted
                if metric=='thin_dice':
                    text(36,y+6,label,17,color,600 if i in (2,4) else 400)
                r = scores[ds,arm,metric]
                l,m,h = (100*float(r[key]) for key in ('lo','mean','hi'))
                line(pos(l),y,pos(h),y,color,2)
                art.append(f'<circle cx="{pos(m):.2f}" cy="{y}" r="5" fill="{color}"/>')
                text(start+424,y+6,f'{m:+.3f}'.replace('-','−'),16,color,600,'end')
    line(36,712,1124,712,'#CAD7DF')
    text(36,747,'点为配对均差，横线为按主体自举的 95% 区间。两列刻度不同，竖直深色线表示零。',16,muted)
    text(36,777,'橙色行只描述分别保留一半新增和删去像素的结果，不参与原方案的主判断。',16,amber)
    art.append('</g></svg>')
    path.write_text('\n'.join(art)+'\n',encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--main',type=Path,default=HERE/'results')
    cli.add_argument('--post',type=Path,default=HERE/'posthoc')
    cli.add_argument('--out',type=Path,default=HERE/'高频干预配对图.svg')
    args = cli.parse_args()
    chart(args.main,args.post,args.out)
