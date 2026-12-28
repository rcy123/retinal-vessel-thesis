"""Frozen F03 comparison definitions. No file or model I/O."""
import cv2
import numpy as np

VIEWS={'native':('native',),'diam':('diam',),'A':('A',),'B':('B',),
       'downK_A':('k08_A',),'upK_A':('k12_A',),
       'angular':('A','B'),'diameter':('diam','diam_mid'),'fixed':('half','q3'),
       'downK':('k08_A','k08_B'),'upK':('k12_A','k12_B'),
       'A_diam':('A','diam'),'diam_native':('diam','native'),'A_native':('A','native')}
FAMILIES={'H1':('angular',('diameter','fixed','downK','upK','A_diam','diam_native','A_native','B','A')),
          'H2':('cal',('px2','swap','px1','px3','sigma08','sigma12','angular')),
          'single':('A',('diam','native','B','downK_A','upK_A'))}
PRIMARY={'H1':('diameter','fixed'),'H2':('px2','swap')}


def widths(k,other):
    return dict(cal=k,px1=1.,px2=2.,px3=3.,swap=other,sigma08=.8*k,sigma12=1.2*k)


def fusion(a,b,sigma):
    return np.clip(b+cv2.GaussianBlur(a-b,(0,0),sigma,borderType=cv2.BORDER_REFLECT_101),0,1)


def predict(maps,k,other):
    result={}
    for name,parts in VIEWS.items():
        result[name]=maps[parts[0]] if len(parts)==1 else (maps[parts[0]]+maps[parts[1]])*.5
    for name,sigma in widths(k,other).items():
        result[name]=fusion(maps['A'],maps['B'],sigma)
    return result
