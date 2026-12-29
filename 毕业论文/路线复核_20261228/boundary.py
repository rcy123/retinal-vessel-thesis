"""Follow-up: double-annotation sensitivity and inference-only geometry controls."""
from evaluate import *
from itertools import repeat
from predict import DATA
from udgw.data import discover,load_rgb,load_mask

def samples(ds,ids):
    if ds not in DOMAINS:raise ValueError(ds)
    index=discover(DATA,ds)
    path=DATA/ds
    def rgb2(sid):
        im=load_rgb(index.get(sid).image)[:,:,1].astype('f')/255
        annpath=path/'snd_label_vk'/f'{sid}.vk.ppm' if ds=='STARE' else path/'2nd_label'/f'{sid}_2ndHO.png'
        return im,load_mask(annpath).astype(bool)
    pairs=list(POOL.map(rgb2,ids))
    return [j[0] for j in pairs],np.stack([j[1] for j in pairs])
def equal_area(p,mask,fov):
    """Top N within FOV; ties in probability are broken at deterministic flat indices."""
    n=np.count_nonzero(mask&fov)
    a=p[fov];v=np.zeros_like(a,dtype=bool)
    if n: v[np.argpartition(a,-n)[-n:]]=True
    b=np.zeros_like(fov);b[fov]=v
    assert b.sum()==n
    return b
def proposals(p,green,f,k):
    # All outputs are masks. Only scores and RGB, geometry, FOV enter this function.
    r=int(math.ceil(k)); sz=2*r+1
    mu=lambda a:cv2.boxFilter(a,-1,(sz,sz),normalize=True,borderType=cv2.BORDER_REFLECT)
    I=green; ip,mp=mu(I),mu(p)
    a=(mu(p*I)-mp*ip)/(np.maximum(mu(I*I)-ip*ip,0)+0.01**2)
    gf=mu(a)*I+mu(mp-a*ip)
    detail=np.minimum(mu(a),0)*(I-ip)
    raw=(p>=.5)&f
    sk=skeletonize(raw)
    t=k/(k+1)
    guard=(p>=t)|sk
    g75=(p>=.75)|sk
    # First-order correction, applied in probability space before binarization.
    lift=p+detail
    liftguard=(lift>=t)|sk
    return {'base':raw,'T75':p>=.75,'Tk':p>=t,'Guard75':g75,'GuardK':guard,
            'Area75':equal_area(p,g75,f),'AreaK':equal_area(p,guard,f),
            'Smooth':mu(mp)>=.5,'Guided':gf>=.5,'Sharp':(p+p-mp)>=.5,'Lift':lift>=.5,
            'LiftGuard':liftguard,'AreaLift':equal_area(p,liftguard,f),
            'LiftT':lift>=t,'SharpGuard':((p+p-mp)>=t)|sk}
def main():
    rows=[]; macros=[]; annotations=[]
    meta=json.loads((RUN/'planb/m2_full/m2_full_results.json').read_text(encoding='utf8'))
    for ds in DOMAINS:
        ids,subs,gt,f=original(ds)
        k=meta['datasets'][ds]['k_phys']
        green,gt2=samples(ds,ids)
        assert gt.shape==gt2.shape
        gm=[geom_batch(g,f,k) for g in [gt,gt2]]
        for a in ['P2','M2']:
            pp=prob(ds,a+'full')
            def one(i, scores, geometry):
                pred=proposals(scores[i],green[i],f[i],k)
                ref1=geometry[0][i][0];ref2=geometry[1][i][0];b=pred['base'];c=np.count_nonzero
                diag=dict(dataset=ds,model=a,image_id=ids[i],subject=subs[i],
                   reviewer2_area_rel1=div(c(ref2),c(ref1)),inter_dice=div(2*c(ref1&ref2),c(ref1)+c(ref2)),
                   fp1_supported2=div(c(b&~ref1&ref2),c(b&~ref1)),fn1_absent2=div(c(~b&ref1&~ref2),c(~b&ref1)),
                   fp1_disputed_per_gt=div(c(b&~ref1&ref2),c(ref1)),fp1_unanimous_per_gt=div(c(b&~ref1&~ref2),c(ref1)))
                out=[]
                for lab in (1,2):
                    for name,binary in pred.items():
                        s=obs(geometry[lab-1][i],binary,0.5)
                        out.append(dict(dataset=ds,model=a,reader=lab,arm=name,image_id=ids[i],subject=subs[i],**s))
                return diag,out
            for diag,out in POOL.map(one, range(len(ids)), repeat(pp), repeat(gm)):
                annotations.append(diag);rows.extend(out)
            keys=list(rows[0])[6:]
            for lab in (1,2):
                for name in dict.fromkeys(z['arm'] for z in rows):
                    rr=[z for z in rows if (z['dataset'],z['model'],z['reader'],z['arm'])==(ds,a,lab,name)]
                    assert len(rr)==len(ids)
                    ms={key:float(np.mean([z[key] for z in rr])) for key in keys}
                    macros.append(dict(dataset=ds,model=a,reader=lab,arm=name,**ms))
                    print(ds,a,lab,name,*[f'{ms[key]:.5f}' for key in ('f1','cl_dice','thin_dice','area_ratio')],flush=True)
            save('boundary_macro.csv',macros);save('boundary_image.csv',rows);save('readers.csv',annotations)
            del pp
        del gm
    # Descriptive intervals only for the post hoc mechanisms, with all controls retained.
    comp=[]
    for ds in DOMAINS:
        for a in ['P2','M2']:
            for lab in [1,2]:
                rr={key:[r for r in rows if (r['dataset'],r['model'],r['reader'],r['arm'])==(ds,a,lab,key)] for key in set(z['arm'] for z in rows)}
                for x,y in [(u,'base') for u in sorted(rr) if u!='base']+[('GuardK','AreaK'),('Guard75','Area75'),('LiftGuard','AreaLift'),('LiftGuard','GuardK'),('LiftGuard','SharpGuard'),('LiftGuard','LiftT'),('GuardK','Tk'),('Guard75','T75'),('Guided','Smooth')]:
                    for m in ('f1','cl_dice','thin_dice'):
                        d=grouped(rr[x],m)-grouped(rr[y],m)
                        lo,hi=bootstrap_ci(d)
                        comp.append(dict(dataset=ds,model=a,reader=lab,arm=x,ref=y,metric=m,n=len(d),mean_diff=d.mean(),lo=lo,hi=hi,improved=int((d>0).sum())))
    save('boundary_paired.csv',comp)
if __name__=='__main__':main()
