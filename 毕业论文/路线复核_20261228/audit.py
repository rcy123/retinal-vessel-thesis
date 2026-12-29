"""Check consistency across evaluations and reproduce the paired effects figure."""
from pathlib import Path
import csv, json, hashlib, platform, sys
import numpy as np
from predict import ROOT, RUN, DOMAINS, HERE, CACHE
from xml.etree import ElementTree as ET
def tbl(file):
    with (HERE/(file+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def draw(rows):
    items=[('P2mix','P2full','P2 双尺度 − 单尺度'),('M2mix','M2full','M2 双尺度 − 单尺度'),('M2full','P2full','全缩放下 M2 − P2'),('M2mix','P2mix','双尺度下 M2 − P2')]
    a=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="800" viewBox="0 0 1320 800" role="img"><title>双尺度和模型切换的配对效应</title><rect width="1320" height="800" fill="white"/><g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
    def text(x,y,s,sz=18,col='#20354b',w=400,anc='start'):
        a.append(f'<text x="{x}" y="{y}" text-anchor="{anc}" fill="{col}" font-size="{sz}" font-weight="{w}">{s}</text>')
    text(45,54,'增加尺度与更换模型，对 F1 和 clDice 的影响不同',31,w=700)
    text(46,94,'第一位标注者  ·  阈值 0.5  ·  点为配对平均差，横线为 95% bootstrap 区间  ·  单位为百分点',18,'#476277')
    for i,(u,v,tag) in enumerate(items):
        y=203+122*i
        if i%2==0:a.append(f'<rect x="28" y="{y-41}" width="1264" height="111" fill="#f3f7fa"/>')
        text(44,y+20,tag,19,w=600)
        text(260,y,'CHASE',16,'#117373',700);text(260,y+43,'STARE',16,'#825392',700)
    for j,(m,title) in enumerate([('f1','F1'),('cl_dice','clDice')]):
        center=556+468*j
        def xp(val):return center+val*89
        text(center,144,title,22,w=700,anc='middle')
        for p in [-2,-1,0,1,2]:
            pos=xp(p);col='#788c9c' if p==0 else '#d7e0e7'
            a.append(f'<path d="M{pos} 160 V641" stroke="{col}" stroke-width="{2 if p==0 else 1}"/>')
            text(pos,667,('+' if p>0 else '')+str(p),16,'#536a7e',anc='middle')
        for i,(u,v,tag) in enumerate(items):
            for k,(ds,col) in enumerate([('CHASEDB1','#117373'),('STARE','#825392')]):
                r=next(r for r in rows if (r['dataset'],r['metric'],r['arm'],r['ref'])==(ds,m,u,v))
                b,lo,hi=[float(r[n])*100 for n in ('mean_diff','lo','hi')]
                x=xp(b);y=197+122*i+43*k
                a.append(f'<path d="M{xp(lo)} {y} H{xp(hi)}" stroke="{col}" stroke-width="4" stroke-linecap="round"/><circle cx="{x}" cy="{y}" r="7" fill="{col}" stroke="white" stroke-width="1.6"/>')
                label=f'{b:+.2f}'+(' *' if float(r['p_holm'])<0.05 else '')
                text(xp(hi)+13 if b<.9 else xp(lo)-12,y+6,label,17,col,600,'start' if b<.9 else 'end')
    text(44,723,'* 表示同一目标域、同一指标的 8 项比较经 Holm 校正后 p &lt; 0.05。区间未作多重校正。',17,'#435e72')
    text(44,758,'CHASE 以 14 人双眼均值配对，STARE 以 20 张图像配对。四组对比均属探索性分析。',17,'#435e72')
    a.append('</g></svg>')
    s=''.join(a); ET.fromstring(s); (HERE/'paired_effects.svg').write_text(s,encoding='utf8')
def main():
    import sklearn,scipy,cv2,skimage,torch
    audit=dict(python=sys.version,torch=torch.__version__,sklearn=sklearn.__version__,numpy=np.__version__,opencv=cv2.__version__,scipy=scipy.__version__,skimage=skimage.__version__)
    for stem in ['main','controls','rank','boundary','generic','area']:
        detail=tbl(stem+'_image'); mac=tbl(stem+'_macro')
        keys=[a for a in ['dataset','model','reader','mode','arm'] if a in mac[0]]
        sets={}
        for r in detail:sets.setdefault(tuple(r[x] for x in keys),[]).append(r)
        assert len(sets)==len(mac)
        for r in mac:
            sub=sets[tuple(r[x] for x in keys)]
            n=DOMAINS[r['dataset']][1]
            assert len(set(x['image_id'] for x in sub))==n==len(sub)
            assert len(set(x['subject'] for x in sub))==(14 if n==28 else 20)
            for metric,val in r.items():
                if metric in keys:continue
                v=np.array([float(x[metric]) for x in sub])
                assert np.isfinite(v).all() and abs(v.mean()-float(val))<1e-10,(r,metric)
        audit[stem]=dict(groups=len(mac),detail_rows=len(detail),comparisons=len(tbl(stem+'_paired')))
    assert len(tbl('main_paired'))==32
    for ds in DOMAINS:
        def get(stem,key,reader='1'):
            return next(r for r in tbl(stem+'_macro') if r['dataset']==ds and r['arm']==key and r.get('reader','1')==reader and r['mode']=='fixed')
        for key in ['P2full','M2full','P2mix','M2mix']:
            a=get('main',key)
            for stem in ['controls','generic']:
                b=get(stem,key)
                assert all(abs(float(a[c])-float(b[c]))<1e-10 for c in ['f1','cl_dice','thin_dice'])
        for lab in ['1','2']:
            for model in ('M2','P2'):
                a=get('area',model+'self',lab)
                b=get('generic',model+'selfArea',lab)
                assert all(abs(float(a[c])-float(b[c]))<1e-10 for c in ['f1','cl_dice','thin_dice'])
            for key in ['P2mix','M2mix','M2mixOne','L0mix']:
                r=next(r for r in tbl('rank_macro') if r['dataset']==ds and r['arm']==key and r['reader']==lab)
                x=get('controls',{'M2mix':'M2budget','L0mix':'L0budget','M2mixOne':'M2mixOneBudget'}.get(key,key),lab)
                assert abs(float(r['f1'])-float(x['f1']))<1e-10
    meta=[json.loads(p.read_text()) for p in sorted(CACHE.glob('*.json'))]
    assert len(meta)==20 and all(r['ds'] in DOMAINS for r in meta)
    audit['gpu_conditions']=len(meta);audit['gpu_folds_images']=sum(r['n']*len(r['config']) for r in meta)
    audit['timed_inference_s']=sum(r['elapsed'] for r in meta)
    audit['framework_commit']='f8bd68d4c3090a9d6edbfb473d77e8c1453ae647'
    audit['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for pat in ('*.csv','*.py','plan.md','extension.md','controls.md') for p in sorted(HERE.glob(pat))}
    draw(tbl('main_paired'))
    (HERE/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf8')
    print({k:v for k,v in audit.items() if k!='sha256'})
if __name__=='__main__':main()
