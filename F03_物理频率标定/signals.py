"""Deterministic stripes and line phantoms, expressed in source pixel units."""
from pathlib import Path
import csv
import sys
import json
import math
import cv2
import numpy as np
from design import fusion, widths

HERE=Path(__file__).resolve().parent
K=json.loads((HERE.parent/'F01_频带贡献分解/results/audit.json').read_text())['k']
KS=dict(reference=1.,**K)


def save(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def run(dest):
    cv2.setNumThreads(1)
    records,lines,alias=[],[],[]
    # Sample a fixed angular wave at k times the source pixel density.
    y,x=np.mgrid[-128:129,-128:129].astype('f')
    interior=np.maximum(np.abs(y),np.abs(x))<=108
    rim=~interior
    trial=np.random.default_rng(1).random((79,91),dtype='f')
    for sigma in widths(1,1).values():
        assert np.array_equal(fusion(trial,trial,sigma),trial)
    for ds,k in KS.items():
        for degrees in (0,30,60,90):
            rad=np.deg2rad(degrees)
            normal=(x*np.float32(np.cos(rad))+y*np.float32(np.sin(rad)))/k
            for nu in (.04,.12,.24,.45,.49):
                wave=np.cos(2*np.pi*nu*normal+.45).astype('f')
                gain=np.exp(-2*np.pi**2*nu**2)
                for mode,sig in [('cal',k),('pixel',1.)]:
                    lo=cv2.GaussianBlur(wave,(0,0),sig)
                    pad=cv2.GaussianBlur(wave,(0,0),sig,borderType=cv2.BORDER_CONSTANT)
                    hi=wave-lo
                    recon=np.max(np.abs(lo+hi-wave))
                    measured=float(np.sum(lo[interior]*wave[interior],dtype='d')/
                                   np.sum(wave[interior]**2,dtype='d'))
                    err=np.abs(lo-gain*wave)
                    records.append(dict(dataset=ds,k=k,angle=degrees,source_freq=nu,pixel_freq=nu/k,
                         mode=mode,sigma=sig,continuous_target=gain,gain=measured,
                         abs_gain_error=abs(measured-gain),recon=float(recon),
                         interior_mae=float(err[interior].mean()),rim_mae=float(err[rim].mean()),
                         constant_rim_mae=float(np.abs(pad-gain*wave)[rim].mean())))
            for width in (1,2,3,5):
                line=(np.abs(normal)<width/2).astype('f')
                for mode,sig in [('cal',k),('pixel',1.)]:
                    low=cv2.GaussianBlur(line,(0,0),sig)
                    high=line-low
                    lines.append(dict(dataset=ds,k=k,angle=degrees,source_width=width,mode=mode,
                        lp_center=float(low[128,128]),hp_abs_peak=float(np.abs(high[interior]).max()),
                        recon=float(np.max(np.abs(low+high-line)))))
        if k>1:
            # Target frequency 0.65 cycles per output pixel exceeds 0.5.
            # Distinguish area-resampling attenuation from complete alias rejection.
            n=round(256*k)
            t=np.arange(n,dtype='d')
            for freq in (.12,.45,.65):
                for ang in (0,90):
                    stripe=np.tile(np.cos(2*np.pi*freq*t*256/n+.7),(n,1)).astype('f')
                    if ang:stripe=stripe.T.copy()
                    for name,method in [('nearest',cv2.INTER_NEAREST),('area',cv2.INTER_AREA)]:
                        r=cv2.resize(stripe,(256,256),interpolation=method)
                        alias.append(dict(dataset=ds,k=k,angle=ang,target_freq=freq,method=name,n=n,
                            normalized_rms=float(r.std()/stripe.std())))
    assert max(row['recon'] for row in records+lines)<1.e-6
    assert all(abs(r['pixel_freq']*r['k']-r['source_freq'])<1e-10 for r in records)
    dest.mkdir(exist_ok=False)
    for key,rows in [('gain',records),('lines',lines),('resample',alias)]:
        save(dest/(key+'.csv'),rows)
    print('signal counts',len(records),len(lines),len(alias),'max reconstruction',max(r['recon'] for r in records+lines))


if __name__=='__main__':
    run(HERE/(sys.argv[1] if len(sys.argv)>1 else 'signals'))
