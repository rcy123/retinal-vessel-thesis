"""Pixel and centerline accounting. No model or dataset access in this module."""
from collections import defaultdict
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.stats import rankdata
from skimage.morphology import skeletonize

c = np.count_nonzero


def matched(p, fov, n):
    """Exactly n positives, row-major ties, including degenerate budgets."""
    scores = p[fov]
    assert 0 <= n <= scores.size and np.isfinite(scores).all()
    out = np.zeros_like(fov)
    if n == 0:
        return out, (np.nan, 0, 0)
    threshold = np.partition(scores, -n)[-n]
    positives = scores > threshold
    tied = np.flatnonzero(scores == threshold)
    used = n - c(positives)
    positives[tied[:used]] = True
    out[fov] = positives
    assert c(out) == n and 0 < used <= len(tied)
    return out, (float(threshold), len(tied), used)


def distance(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf, np.float32)
    return cv2.distanceTransform((~mask).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def components(mask):
    return cv2.connectedComponents(mask.astype('uint8'), connectivity=8)[1]


def describe(binary, fov):
    assert not (binary & ~fov).any() and binary.any()
    sk = skeletonize(binary)
    order = cv2.filter2D(sk.astype('uint8'), -1, np.ones((3, 3), 'uint8'),
                         borderType=cv2.BORDER_CONSTANT)
    lab = components(sk)
    lengths = np.bincount(lab.ravel())
    short = sk & (lengths[lab] < 5)
    inner = cv2.erode(fov.astype('uint8'), np.ones((3, 3), 'uint8'),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    return SimpleNamespace(mask=binary, sk=sk, cc=components(binary), dist=distance(sk), short=short,
                           count=c(binary), length=c(sk), n_frag=c(lengths[1:] < 5),
                           endpoints=c(sk & inner & ~short & (order == 2)))


def structure(old, new, truth_cc):
    # Count affected groups rather than all possible pairs of anchors.
    valid = old.mask & new.mask & (truth_cc > 0)
    a, b, g = old.cc[valid], new.cc[valid], truth_cc[valid]
    n, m = int(new.cc.max()) + 1, int(truth_cc.max()) + 1
    code = (a.astype('int64') * n + b) * m + g
    cells, size = np.unique(code, return_counts=True)
    cells = cells[size >= 5]
    x, y, z = (defaultdict(set) for _ in range(3))
    w = defaultdict(set)
    for cell in cells.tolist():
        ab, ig = divmod(cell, m)
        ia, ib = divmod(ab, n)
        x[ia, ig].add(ib)
        y[ib, ig].add(ia)
        z[ib].add((ia, ig))
        w[ia].add((ib, ig))

    def cross(groups):
        return sum(len({p for p, _ in pairs}) > 1 and len({q for _, q in pairs}) > 1
                   for pairs in groups.values())
    return dict(split_groups=sum(len(v) > 1 for v in x.values()),
                restored_groups=sum(len(v) > 1 for v in y.values()),
                merge_groups=cross(z), unmerged_groups=cross(w), anchors=len(cells))


def auc(scores, truth):
    """Mann-Whitney probability with midranks."""
    pos, neg = c(truth), c(~truth)
    if not pos or not neg:
        return np.nan
    return (rankdata(scores)[truth].sum() - pos * (pos + 1) / 2) / (pos * neg)


def cues(a, b, green, k):
    def smooth(x, width):
        return cv2.GaussianBlur(x, (0, 0), width)
    u = smooth(green, 3*k)
    std = np.sqrt(np.maximum(0, smooth(green**2, 3*k) - u*u))
    return dict(A=a, B=b, mean=(a+b)/2, minimum=np.minimum(a, b),
                agreement=-np.abs(a-b), smoothA=smooth(a, k), dark=(u-green)/(std+0.01))


def feature_scores(newsets, g, features):
    out = {}
    for group, sel in newsets.items():
        yy = g[sel]
        out[group+'_positive'] = c(yy)
        out[group+'_negative'] = c(~yy)
        for key, value in features.items():
            out[group+'_auc_'+key] = auc(value[sel], yy)
    return out


def compare(old, new, gm, dist, cc, other, k, baseline, post):
    g, f, gs, thin, zone, eq, eq_zone, _ = gm
    out = {'base_'+key: value for key, value in baseline.items()}
    out.update({'post_'+key: value for key, value in post.items()})
    out.update({'d_'+key: post[key] - value for key, value in baseline.items()})
    out.update(structure(old, new, cc))
    for prefix, s in [('base',old),('post',new)]:
        out.update({prefix+'_'+name: v for name, v in dict(
            area=s.count, length=s.length, endpoints=s.endpoints, short_length=c(s.short),
            fragments=s.n_frag, sk_in=c(s.sk & g), sk_near=c(s.sk & ~g & (dist<=2)),
            sk_far=c(s.sk & (dist>2)), sk_eq_near=c(s.sk & ~g & (dist<=2*k)),
            sk_eq_far=c(s.sk & (dist>2*k)), short_out=c(s.short & ~g)).items()})
        assert out[prefix+'_sk_in']+out[prefix+'_sk_near']+out[prefix+'_sk_far']==s.length
    for key in ['area','length','endpoints','short_length','fragments','sk_in','sk_near',
                'sk_far','sk_eq_near','sk_eq_far','short_out']:
        out['d_'+key]=out['post_'+key]-out['base_'+key]
    sets = {}
    q0 = baseline['skel_precision']
    for sign, op, src, dst in [(1,'add',new,old),(-1,'del',old,new)]:
        for kind, change in [('px',src.mask & ~dst.mask),('sk',src.sk & ~dst.sk)]:
            prefix = kind+'_'+op
            sets[prefix] = change
            y, o, d = g[change], other[change], dist[change]
            n = int(y.size)
            counts = dict(n=n,both=c(y&o),only_reader=c(y&~o),only_other=c(~y&o),
                          neither=c(~y&~o),inside=c(y),near=c(~y & (d<=2)),far=c(d>2),
                          eq_near=c(~y & (d<=2*k)),eq_far=c(d>2*k),
                          far_neither=c(~o & (d>2)))
            assert counts['both']+counts['only_reader']+counts['only_other']+counts['neither']==n
            assert counts['inside']+counts['near']+counts['far']==n
            assert counts['inside']+counts['eq_near']+counts['eq_far']==n
            if kind=='sk':
                stable = dst.mask[change]
                short = src.short[change]
                move = dst.dist[change]
                counts.update(within=c(stable), changed=c(~stable), near_old=c(move<=2),
                              near_old_eq=c(move<=2*k), short=c(short), short_out=c(short & ~y),
                              changed_out=c(~stable & ~y), within_out=c(stable & ~y))
                # Contributions for mutually exclusive partitions, all sum to the same delta.
                for key, flag in [('within',stable),('changed',~stable),('short',short),
                                  ('long',~short),('in',y),('near',~y & (d<=2)),('far',d>2),
                                  ('both',y&o),('only_reader',y&~o),('only_other',~y&o),
                                  ('neither',~y&~o),('close_old',move<=2),('away_old',move>2)]:
                    val = sign*(c(flag & y) - q0*c(flag))/new.length
                    out['q_'+op+'_'+key] = val
                    out['q_net_'+key] = out.get('q_net_'+key,0.) + val
            for key,value in counts.items():
                out[prefix+'_'+key] = value
                if key!='n':
                    out[prefix+'_rate_'+key] = value/n if n else np.nan
        for name, target, region in [('thin',thin,zone), ('eq',eq,eq_zone)]:
            change = sets['px_'+op]
            val0 = baseline[name+'_dice']
            den = c(target) + c(new.mask & region)
            inside, total = c(change & target), c(change & region)
            out[name+'_'+op+'_target'] = inside
            out[name+'_'+op+'_rest'] = total-inside
            out[name+'_part_'+op+'_hit'] = sign*inside*(2-val0)/den
            out[name+'_part_'+op+'_rest'] = -sign*(total-inside)*val0/den
    for kind, prop, field in [('px','mask','area'),('sk','sk','length')]:
        assert out['d_'+field]==out[kind+'_add_n']-out[kind+'_del_n']
        for ref in [g,~g]:
            assert (c(getattr(new,prop) & ref)-c(getattr(old,prop) & ref)
                    ==c(sets[kind+'_add'] & ref)-c(sets[kind+'_del'] & ref))
    residuals=[]
    for keys in [('within','changed'),('short','long'),('in','near','far'),
                 ('both','only_reader','only_other','neither'),('close_old','away_old')]:
        residuals.append(abs(out['d_skel_precision']-sum(out['q_net_'+key] for key in keys)))
    for key in ('thin','eq'):
        residuals.append(abs(out['d_'+key+'_dice']-sum(out[key+'_part_'+op+'_'+p]
                         for op in ('add','del') for p in ('hit','rest'))))
    out['max_residual']=max(residuals)
    assert out['max_residual'] < 1e-10
    return out, dict(px=sets['px_add'],sk=sets['sk_add'],extended=sets['sk_add'] & ~old.mask)
