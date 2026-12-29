"""Image-level measurements, fixed-predictor loss replay and source oracles."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import torch

from make_views import (BASE, F04, FOLDS, GROUPS, HERE, KS, PLAN, SOURCE_IDS, check_inputs,
                        checked, content_id, read_json, sha256_file)
from source_diagnostics import geometry, matched, obs
from objectives import read_rows, replay
from oracle import oracle_bounds

METRICS = ('thin_dice', 'skel_precision', 'skel_recall', 'cl_dice', 'f1')


def save_table(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def checked_source(cache):
    check_inputs()
    info = read_json(cache / 'views.json')
    checked(info['design_sha256'] == PLAN and info['f04_manifest_sha256'] == BASE
            and info['make_views_sha256'] == sha256_file(HERE / 'make_views.py')
            and tuple(info['groups']) == GROUPS and tuple(info['scales']) == KS,
            'Preparation metadata mismatch')
    records = {r['id']: r for r in info['images']}
    checked(sorted(records) == list(SOURCE_IDS) and len(info['images']) == 20, 'Source coverage')
    for sid in SOURCE_IDS:
        with np.load(cache / f'{sid}.npz', allow_pickle=False) as z:
            data = dict(z)
        checked(content_id(data) == records[sid]['data_sha256'] and tuple(data['ks']) == KS
                and sid in FOLDS[int(data['fold'])] and int(data['fold']) == records[sid]['fold'],
                f'Input mismatch for {sid}')
        a, b = data['a'], data['b']
        checked(np.array_equal(a[1:], b[:-1]) and np.all(a[2] == a[2, 0]), 'View sharing')
        yield sid, data


def measure(cache, out):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.perf_counter()
    old = {(r['image_id'], float(r['k']), r['mode']): r for r in read_rows(F04 / 'results/source_image.csv')}
    scores, oracle = [], []
    for sid, data in checked_source(cache):
        gt, fov = data['gt'], data['fov']
        gm = geometry(gt, fov, 1.)
        for i, group in enumerate(GROUPS):
            for j, k in enumerate(KS):
                key = dict(image_id=sid, fold=int(data['fold']), simulation=group, k=k)
                a, b = (data[name][i, j].astype(np.float32) for name in ('a', 'b'))
                oracle.append(dict(**key, **oracle_bounds(a, b, gt, fov)))
                m, d = (a + b)*.5, (a - b)*.5
                low = cv2.GaussianBlur(d, (0, 0), 2., borderType=cv2.BORDER_REFLECT_101)
                high_b = np.clip(m - (d - low), 0., 1.)
                budget = int(((m >= .5) & fov).sum())
                for arm, pred in [('M', m), ('A', a), ('B', b), ('highB', high_b)]:
                    for mode in (('fixed', 'equal') if arm in ('B', 'highB') else ('fixed',)):
                        if mode == 'fixed':
                            mask = (pred >= .5) & fov
                            cutoff, tied, used = .5, '', ''
                        else:
                            mask, (cutoff, tied, used) = matched(pred, fov, budget)
                            checked(mask.sum() == budget, 'Area mismatch')
                        metrics = obs(gm, mask, .5)
                        if group == 'down' and arm in ('M', 'highB'):
                            ref = old[sid, k, mode]
                            prefix = 'base' if arm == 'M' else 'highB'
                            for metric in set(METRICS) - {'skel_recall'}:
                                checked(abs(metrics[metric] - float(ref[f'{prefix}_{metric}'])) < 1e-12,
                                        f'F04 anchor {sid} {arm} {mode} {metric}')
                        scores.append(dict(**key, arm=arm, mode=mode, positive=int(mask.sum()),
                                           cutoff=cutoff, tied=tied, used=used,
                                           **{metric: metrics[metric] for metric in METRICS}))
        print(f'DRIVE {sid} done, {len(scores)} scores and {len(oracle)} bounds', flush=True)
    batches = replay(cache)
    save_table(out / 'scores.csv', scores)
    save_table(out / 'oracle.csv', oracle)
    save_table(out / 'batches.csv', batches)
    dump(out / 'views.json', read_json(cache / 'views.json'))
    code = {name: sha256_file(HERE / name) for name in
            ('make_views.py', 'measure.py', 'oracle.py', 'objectives.py')}
    dump(out / 'measurement.json', dict(seconds=time.perf_counter()-start, code=code,
                                       loss_device='cuda' if torch.cuda.is_available() else 'cpu'))
    print(f'Done in {time.perf_counter()-start:.2f}s with {len(batches)} objective rows')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE / '.cache')
    parser.add_argument('--out', type=Path, default=HERE / '.cache/measures')
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='f04b_metrics_') as temp:
        stage = Path(temp) / 'data'
        stage.mkdir()
        measure(args.cache, stage)
        stage.rename(out)
