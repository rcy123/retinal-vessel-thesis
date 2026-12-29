"""F04b2: paired, frozen interventions on the original image grid."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import skimage

from data_hf import (DEFAULT_CACHE, F03, HERE, cases, checked, dependency_hashes,
                     geometry, matched, reference_checks, sha256_file)
from gate_hf import maps
from quota import quota

sys.path.append(str(F03))
from evaluate_f03 import measures, pred, distance  # noqa: E402

DESIGN = 'af959b3246bb4949ac9630fefbacdfc3c9abe2045d86b296bc8cd6dba8571857'
DATASETS = ('DRIVE', 'CHASEDB1', 'STARE')
ARMS = ('M', 'B', 'highB', 'line', 'uniform', 'radial', 'spatial')


def write_table(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def score_case(case):
    keys = {key: case[key] for key in ('dataset', 'image_id', 'subject', 'k')}
    fov, refs = case['fov'], case['refs']
    scores, weights, audit = maps(case['a'], case['b'], fov)
    checked(tuple(scores) == ARMS, 'Unexpected methods')
    rel = abs(audit['line_l1']-audit['uniform_l1']) / max(audit['line_l1'], 1e-12)
    checked(rel < 1e-5 and 0 <= audit['c'] <= 1., 'Unmatched L1 amounts')
    audit.update(l1_rel_error=rel, fov_pixels=int(fov.sum()))
    for name, w in weights.items():
        audit[name+'_mean'] = float(w[fov].mean(dtype=np.float64))
    masks, details = {}, {}
    for arm, p in scores.items():
        checked(np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1, 'Invalid score')
        masks[arm, 'fixed'] = (p >= .5) & fov
        details[arm, 'fixed'] = (.5, '', '')
        if arm != 'M':
            n = int(masks['M', 'fixed'].sum())
            mask, info = matched(p, fov, n)
            checked(int(mask.sum()) == n, 'Area mismatch')
            masks[arm, 'equal'] = mask
            details[arm, 'equal'] = info
    # All interventions are fixed before accessing either reader's labels.
    scale = 1. if case['dataset'] == 'DRIVE' else case['k']
    gm = [geometry(gt, fov, scale) for gt in refs]
    remote = distance(np.logical_or.reduce([g[0] for g in gm])) > 2*scale
    rows = []
    base = masks['M', 'fixed']
    for (arm, mode), mask in masks.items():
        obj = pred(mask, remote)
        limit, ties, used = details[arm, mode]
        add, drop = mask & ~base, base & ~mask
        if mode == 'fixed' and arm in ('line', 'uniform', 'radial'):
            checked(not ((mask != base) & (masks['highB', 'fixed'] == base)).any(),
                    'Partial intervention introduced a new flip')
        for reader, geo in enumerate(gm, 1):
            valid = geo[0]
            obs = measures(obj, geo)
            row = dict(**keys, reader=reader, arm=arm, mode=mode, cutoff=limit, tied=ties,
                       used=used, added=int(add.sum()), removed=int(drop.sum()),
                       correct_add=int((add & valid).sum()), correct_drop=int((drop & ~valid).sum()),
                       skel_uncovered=int((obj.sk & ~valid).sum()), **obs)
            rows.append(row)
    diagnostic = []
    for mode in ('fixed', 'equal'):
        results = quota(base, masks['highB', mode], weights['line'], weights['radial'], scores['M'], refs)
        diagnostic.extend(dict(**keys, mode=mode, **r) for r in results)
    return rows, diagnostic, dict(**keys, **audit)


def main(cache, out):
    cv2.setNumThreads(1)
    checked(sha256_file(HERE / '研究方案.md') == DESIGN, 'Changed F04b2 design')
    hashes = dependency_hashes()
    hashes['频域实验/F03_物理频率标定/evaluate_f03.py'] = sha256_file(F03 / 'evaluate_f03.py')
    results, selection, logs = [], [], []
    timings = {}
    for ds in DATASETS:
        start = time.perf_counter()
        for i, case in enumerate(cases(ds, cache), 1):
            rows, selected, audit = score_case(case)
            results.extend(rows)
            selection.extend(selected)
            logs.append(audit)
            if i % 10 == 0:
                print(ds, i, 'pairs complete', flush=True)
        timings[ds] = time.perf_counter()-start
        print(f'{ds}: {timings[ds]:.2f}s', flush=True)
    checked((len(results), len(selection), len(logs)) == (2028, 312, 108), 'Unexpected sizes')
    anchors = reference_checks(results)
    code = {p:sha256_file(HERE / p) for p in ('run_hf.py', 'gate_hf.py', 'data_hf.py', 'quota.py')}
    meta = dict(design=DESIGN, source_code=code, dependencies=hashes, anchors=anchors,
                numpy=np.__version__, opencv=cv2.__version__, skimage=skimage.__version__, seconds=timings)
    for name, table in [('scores',results), ('selection',selection), ('gates',logs)]:
        write_table(out / (name+'.csv'), table)
    (out / 'audit.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('Anchor check', anchors, 'max relative L1 error', max(r['l1_rel_error'] for r in logs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--out', type=Path, default=HERE / '.cache')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='hf_score_') as tmp:
        stage = Path(tmp) / 'data'
        stage.mkdir()
        main(args.cache, stage)
        stage.rename(out)
