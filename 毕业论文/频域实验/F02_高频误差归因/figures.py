"""Deterministic scientific contact sheets. Contain reference images, keep local."""
from pathlib import Path
import hashlib
import os
import sys
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from skimage.morphology import skeletonize
from run import HERE, ALLOW, bundle, f01, json, read, write

BG=(245,248,250)
INK=(23,45,58)
TEAL=(0,132,120)
FONT=Path(os.getenv('F02_FONT','C:/Windows/Fonts/msyh.ttc'))
BOLD=Path(os.getenv('F02_BOLD','C:/Windows/Fonts/msyhbd.ttc'))
PALETTE=[(81,98,115),(48,221,172),(255,115,86),(86,173,255),(255,202,68)]
TILE=210


def panel(canvas, x, y, matrix, box=None):
    h,w=matrix.shape[:2]
    factor=TILE/max(h,w)
    width,height=round(w*factor),round(h*factor)
    method=cv2.INTER_AREA if box else cv2.INTER_NEAREST
    data=cv2.resize(matrix,(width,height),interpolation=method)
    if data.ndim==2:
        data=np.repeat(data[:,:,None],3,axis=2)
    if box:
        u,v=box
        cv2.rectangle(data,(round(u*factor),round(v*factor)),(round((u+192)*factor),
                      round((v+192)*factor)),(255,219,92),2)
    canvas.paste(Image.fromarray(data),(x+(TILE-width)//2,y+(TILE-height)//2))


def overlay(old,new,gt):
    grid=np.zeros((*old.shape,3),'uint8')
    grid[:]=(13,27,39)
    for selected,color in zip([old&new, new&~old&gt,new&~old&~gt,old&~new&gt,old&~new&~gt],PALETTE):
        grid[selected]=color
    return grid


def roi(delta):
    integral=cv2.integral(delta.astype('uint8'))
    total=integral[192:,192:]+integral[:-192,:-192]-integral[192:,:-192]-integral[:-192,192:]
    y,x=np.unravel_index(total.argmax(),total.shape)
    return int(x),int(y),int(total[y,x])


def sheet(ds,selected,values,audit,dest):
    pic=Image.new('RGB',(1810,1048),BG)
    pen=ImageDraw.Draw(pic)
    def text(x,y,msg,sz=18,bold=False,color=INK):
        pen.text((x,y),msg,font=ImageFont.truetype(str(BOLD if bold else FONT),sz),fill=color)
    text(30,16,ds+'    /    高频替换如何改变预测',32,True)
    text(31,64,'F02    ·    只换 B 高频  对比  双尺度均值     |     第一标注为叠加参考     |     固定阈值 0.5     |     原图黄色框为 192 × 192 px 分析窗',19,color=TEAL)
    for col,title in enumerate(['原图定位','局部原图','参考 1','参考 2','对齐尺度 A','较细尺度 B','前景像素变化','骨架像素变化']):
        text(30+220*col,111,title,19,True)
    result=[]
    for sid,sub,rgb,a,maps,f,labels in bundle(ds,audit):
        if sid not in selected:
            continue
        idx=selected.index(sid)
        tag=['最小差值','下中位','最大差值'][idx]
        gt,gt2=[g&f for g in labels]
        old=(maps['mean']>=.5)&f
        new=(maps['highB']>=.5)&f
        sk0,sk1=skeletonize(old),skeletonize(new)
        x,y,n=roi(sk0^sk1)
        sl=np.s_[y:y+192,x:x+192]
        v=values[sid]
        delta=float(v['d_skel_precision'])
        assert abs(np.mean(gt[sk1])-np.mean(gt[sk0])-delta)<1.e-10
        yy=148+idx*267
        text(30,yy,f"{tag}   {sid}     |     全图骨架精确率差 {delta:+.5f}       细血管 Dice 差 {float(v['d_thin_dice']):+.5f}       窗口内 {n} 个骨架像素变动",18,True)
        panel(pic,30,yy+34,rgb,(x,y))
        data=[rgb[sl],gt[sl].astype('uint8')*255,gt2[sl].astype('uint8')*255,
              (a[sl]*255).round().astype('uint8'),(maps['B'][sl]*255).round().astype('uint8'),
              overlay(old[sl],new[sl],gt[sl]),overlay(sk0[sl],sk1[sl],gt[sl])]
        for i,value in enumerate(data,1):
            panel(pic,30+i*220,yy+34,value)
        result.append(dict(dataset=ds,rank=idx+1,image_id=sid,subject=sub,
                           x=x,y=y,window=192,changes=n,precision_diff=delta,
                           thin_diff=v['d_thin_dice']))
    assert len(result)==3
    for i,label in enumerate(['两种预测共有','新增且参考内','新增且参考外','删去且参考内','删去且参考外']):
        x=30+i*320
        pen.rectangle((x,956,x+26,976),fill=PALETTE[i])
        text(x+38,951,label,19,True)
    text(30,997,'按全图骨架精确率差逐图排序。局部窗口取骨架变动最多的位置，用于定位变化，不能代表整图或全部样本。灰阶 A、B 是概率图。',18)
    image=dest/(ds+'.png')
    pic.save(image)
    for r in result:
        r['figure_sha256']=hashlib.sha256(image.read_bytes()).hexdigest()
    return sorted(result,key=lambda x:x['rank'])


def main(folder):
    root=HERE/folder
    dest=root/'figures'
    dest.mkdir(exist_ok=False)
    data=read(root/'image.csv')
    audit=json.loads((f01.HERE/'results/audit.json').read_text())
    out=[]
    for ds in ALLOW:
        values={x['image_id']:x for x in data if (x['dataset'],x['reader'],x['contrast'],x['mode'])
                ==(ds,'1','highB-mean','fixed')}
        ranking=sorted(values,key=lambda x:(float(values[x]['d_skel_precision']),x))
        selected=[ranking[j] for j in (0,(len(ranking)-1)//2,-1)]
        print(ds,selected,flush=True)
        out+=sheet(ds,selected,values,audit,dest)
    write(root/'selection.csv',out)


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'results')
