"""Label-free binary high-frequency interventions. All geometry is on the original grid."""
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import sys

import cv2
import numpy as np
from skimage.morphology import skeletonize

from connectivity import safe_drops

PREV = Path(__file__).resolve().parent.parent / 'F04b2_高频选择性保留'
sys.path.insert(0, str(PREV))
from gate_hf import maps  # noqa: E402


@dataclass(frozen=True)
class Rule:
    attach: bool = False
    core: bool = False
    plus: int = 2    # quarters of positive changes
    minus: int = 2

    @property
    def name(self):
        return f'{"attach" if self.attach else "free"}_{"core" if self.core else "free"}_{self.plus}{self.minus}'


RULES = {r.name:r for r in (Rule(*args) for args in product((False,True),(False,True),(1,2),(1,2)))}


def same_area(score, fov, budget):
    p = score[fov]
    if not 0 <= budget <= p.size:
        raise ValueError('Invalid area')
    result = np.zeros_like(fov)
    if budget:
        cut = np.partition(p,-budget)[-budget]
        mask = p > cut
        ties = np.flatnonzero(p == cut)
        mask[ties[:budget-int(mask.sum())]] = True
        result[fov] = mask
    return result


class Inputs:
    def __init__(self, a, b, fov):
        self.fov = np.asarray(fov, dtype=bool)
        a, b = np.asarray(a,dtype=np.float32), np.asarray(b,dtype=np.float32)
        self.probs, weights, _ = maps(a,b,self.fov)
        self.probs['A'] = a
        self.probs['split'] = np.clip(b+cv2.GaussianBlur(a-b,(0,0),2.,borderType=cv2.BORDER_REFLECT_101),0,1)
        self.w = weights['line']
        self.base = self.binary('M','fixed')
        self.core = skeletonize(self.base)
        self.touch = cv2.dilate(self.base.astype('uint8'), np.ones((3,3),np.uint8)).astype(bool)

    def binary(self, name, mode):
        if mode == 'fixed' or name=='M':
            return (self.probs[name] >= .5) & self.fov
        if mode != 'equal':
            raise ValueError(mode)
        return same_area(self.probs[name], self.fov, int(self.base.sum()))


class Pool:
    def __init__(self, inputs, name='highB', mode='fixed'):
        self.x = inputs
        self.mode = mode
        self.source = inputs.binary(name, mode)
        self.add = np.flatnonzero(self.source & ~inputs.base)
        self.drop = np.flatnonzero(inputs.base & ~self.source)

    def apply(self, rule, *, protect=True, refill=True, same=False, center=False,
              count=None, operation='both'):
        if operation not in ('both','plus','minus'):
            raise ValueError(operation)
        x = self.x
        a, d = self.add, self.drop
        target_a, target_d = count if count is not None else (len(a)*rule.plus//4, len(d)*rule.minus//4)
        if rule.attach:
            a = a[x.touch.flat[a]]
        field = x.probs['M'] if center else x.w
        a = a[np.argsort(-field.flat[a], kind='stable')]
        cost = field.flat[d] * (-1 if same else 1)
        if rule.core:
            d = d[np.lexsort((d,cost,x.core.flat[d]))]
        else:
            d = d[np.argsort(cost,kind='stable')]
        nplus = 0 if operation=='minus' else min(target_a, len(a))
        nminus = 0 if operation=='plus' else min(target_d, len(d))
        if self.mode=='equal':
            if operation!='both':
                raise ValueError('One-sided intervention cannot be area-matched')
            nplus = nminus = min(nplus,nminus)
        attempts = 0
        while True:
            before = x.base.copy()
            chosen = a[:nplus]
            before.flat[chosen] = True
            if protect:
                accepted, rejected = safe_drops(before, d, nminus, refill=refill)
            else:
                accepted, rejected = d[:nminus], d[:0]
            attempts += 1
            if self.mode!='equal' or len(accepted)==nplus:
                break
            nplus = nminus = len(accepted)
        output = before.copy()
        output.flat[accepted] = False
        log = dict(available_add=len(self.add),available_drop=len(d),requested_add=target_a,
                   requested_drop=target_d,added=len(chosen),removed=len(accepted),
                   skipped=len(rejected),replays=attempts-1,protected=int(protect),
                   budget_gap=nminus-len(accepted))
        return output, before, log


def apply_mask(a,b,fov,rule):
    return Pool(Inputs(a,b,fov)).apply(rule)[0]
