"""Post-hoc, fixed 0.5: which pixels are preserved or deleted by connection checks?

Run after evaluate_c.py. No label enters prediction or deletion ordering. Each
row compares a protected and an unprotected deletion from identical pre-deletion
masks. Aggregate counts are descriptive sums, not independent observations.
"""
import argparse
import json
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

from connectivity import split_audit
from edits import Inputs, Pool, Rule
from source_choice import (ROOT, DS, DEFAULT_CACHE, chosen, cases, sha, read, write,
                           dump, ensure)
from mechanism import components, structure

KEYS = ('dataset', 'image_id', 'subject', 'k')
TAGS = (*KEYS, 'protected', 'reference')
count = np.count_nonzero


def lookup(path, reader=False):
    result = {}
    for row in read(path):
        if row['mode'] != 'fixed' or row['arm'] not in ('guard', 'rank', 'selected', 'raw'):
            continue
        key = (row['dataset'], row['image_id'], row['subject'], float(row['k']), row['arm'])
        if reader:
            key += (int(row['reader']),)
        ensure(key not in result, 'Duplicate historical row')
        result[key] = row
    return result


def cc(mask):
    return SimpleNamespace(mask=mask, cc=components(mask))


def check_arm(key, pair, base, refs, scores, logs):
    mask, before, info = pair
    row = logs.pop(key)
    check = split_audit(before, mask)
    for field, value in {**info, **check}.items():
        ensure(int(row[field]) == value, f'{key}: {field}')
    additions, deletions = mask & ~base, base & ~mask
    ensure(count(additions) == info['added'] and count(deletions) == info['removed'], key)
    area = count(mask)
    sk = skeletonize(mask)
    for reader, (gt, centre, _) in enumerate(refs, 1):
        history = scores.pop(key+(reader,))
        for field, value in dict(area=area, skeleton=count(sk), skel_uncovered=count(sk & ~gt),
                                 correct_add=count(additions & gt),
                                 correct_drop=count(deletions & ~gt)).items():
            ensure(int(history[field]) == value, f'{key}: {reader} {field}')
        p = count(sk & gt)/count(sk)
        r = count(mask & centre)/count(centre)
        for field, value in dict(f1=2*count(mask & gt)/(area+count(gt)), skel_recall=r,
                                 skel_precision=p, cl_dice=2*p*r/(p+r)).items():
            ensure(float(history[field]) == value, f'{key}: {reader} {field}')
    return check


def compare(record, inputs, refs, pool, rule, guarded, raw, scores, logs):
    ids = tuple(record[name] for name in KEYS)
    data = dict(zip(KEYS, ids), protected=guarded, reference=raw)
    p, u = pool.apply(rule), pool.apply(rule, protect=False)
    ensure(np.array_equal(p[1],u[1]), 'Different pre-deletion masks')
    ensure(np.array_equal(p[0] & ~inputs.base, u[0] & ~inputs.base), 'Different additions')
    old = cc(p[1])
    a, b = cc(p[0]), cc(u[0])
    saved, replacement = p[0] & ~u[0], u[0] & ~p[0]
    ensure(count((saved | replacement) & ~inputs.base) == 0, 'Unrelated change')
    ensure(count(saved)-count(replacement) == u[2]['removed']-p[2]['removed'], 'Mask counts')
    ensure(count(saved) <= p[2]['skipped'], 'Unexplained retention')
    data.update(skipped=p[2]['skipped'], saved=count(saved), replacement=count(replacement))
    for prefix, pixels in [('saved',saved),('replacement',replacement)]:
        for what, index in [('vessel',0),('skeleton',1)]:
            x = refs[0][index]
            y = refs[1][index] if len(refs)==2 else None
            data[f'{prefix}_{what}_r1'] = count(pixels & x)
            data[f'{prefix}_{what}_r2'] = count(pixels & y) if y is not None else ''
            data[f'{prefix}_{what}_both'] = count(pixels & x & y) if y is not None else ''
            data[f'{prefix}_{what}_neither'] = count(pixels & ~(x | y)) if y is not None else ''
    for reader in (1, 2):
        if reader <= len(refs):
            gt, centre, truth = refs[reader-1]
            hist_p = scores[ids+(guarded,reader)]
            hist_u = scores[ids+(raw,reader)]
            ensure(int(hist_p['correct_drop'])-int(hist_u['correct_drop']) ==
                   count(replacement & ~gt)-count(saved & ~gt), 'Correct deletion difference')
            ensure(count(p[0] & gt)-count(u[0] & gt) ==
                   count(saved & gt)-count(replacement & gt), 'Foreground hit difference')
            ensure(count(p[0] & centre)-count(u[0] & centre) ==
                   count(saved & centre)-count(replacement & centre), 'Skeleton hit difference')
            atr = structure(old,b,truth)['split_groups']
            atp = structure(old,a,truth)['split_groups']
            ensure(atp == 0, 'Protected reference-anchor split')
        else:
            atr = atp = ''
        data[f'raw_split_anchor_groups_r{reader}'] = atr
        data[f'protected_split_anchor_groups_r{reader}'] = atp
    protected = check_arm(ids+(guarded,),p,inputs.base,refs,scores,logs)
    baseline = check_arm(ids+(raw,),u,inputs.base,refs,scores,logs)
    ensure(protected['split_components']==protected['lost_pairs']==0, 'Protected split')
    data.update(raw_split_components=baseline['split_components'],
                raw_extra_fragments=baseline['extra_fragments'],raw_lost_pairs=baseline['lost_pairs'],
                protected_split_components=protected['split_components'])
    return data


def main(cache, source, results, out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    winner = chosen(source)
    audit = json.loads((results/'audit.json').read_text(encoding='utf-8'))
    ensure(audit['rule']==winner.name and audit['frozen']==sha(source/'frozen.json'), 'Wrong choice')
    ensure(audit['script']==sha(ROOT/'evaluate_c.py'), 'Evaluation script changed')
    for file, fingerprint in audit['files'].items():
        ensure(sha(results/file)==fingerprint,file)
    scores = lookup(results/'scores.csv',True)
    logs = lookup(results/'connectivity.csv')
    ensure(len(scores)==624 and len(logs)==432, 'Missing frozen rows')
    rows, summary = [], []
    pairs = [(Rule(),'guard','rank'), (winner,'selected','raw')]
    for ds in DS:
        for sample in cases(ds,cache):
            inputs = Inputs(sample['a'],sample['b'],sample['fov'])
            pool = Pool(inputs,'highB','fixed')
            refs = []
            for reader in sample['refs']:
                gt = reader & sample['fov']
                refs.append((gt,skeletonize(gt),components(gt)))
            for rule, guarded, raw in pairs:
                rows.append(compare(sample,inputs,refs,pool,rule,guarded,raw,scores,logs))
        for _, guarded, raw in pairs:
            subset = [r for r in rows if r['dataset']==ds and r['protected']==guarded]
            sums = {k:sum(r[k] for r in subset) if v!='' else ''
                    for k,v in subset[0].items() if k not in TAGS}
            split_cases = [r for r in subset if r['raw_split_components']]
            selected = dict(dataset=ds,protected=guarded,reference=raw,cases=len(subset),
                            images=len({r['image_id'] for r in subset}),
                            changed_cases=sum(r['saved']>0 for r in subset),
                            raw_split_cases=len(split_cases),
                            raw_split_images=len({r['image_id'] for r in split_cases}),**sums)
            summary.append(selected)
            print(ds,guarded,'skipped/saved/replaced',sums['skipped'],sums['saved'],sums['replacement'],
                  'split cases',len(split_cases),flush=True)
    ensure(not scores and not logs and len(rows)==216,'Incomplete reference coverage')
    out.mkdir()
    for name, table in [('cases',rows),('summary',summary),
                        ('splits',[r for r in rows if r['raw_split_components']])]:
        write(out/(name+'.csv'),table)
    dump(out/'audit.json',dict(posthoc=True,threshold=0.5,choice=winner.name,
         script=sha(Path(__file__)),source=sha(source/'frozen.json'),
         evaluation=sha(results/'audit.json'),inputs=audit['files'],
         checked_scores=624,checked_connectivity=432,comparisons=len(rows),
         outputs={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--source',type=Path,default=ROOT/'source')
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--out',type=Path,default=ROOT/'rescue')
    args = p.parse_args()
    main(args.cache,args.source,args.results,args.out)
