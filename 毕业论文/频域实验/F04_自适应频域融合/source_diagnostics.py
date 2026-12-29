"""Check the frozen high-frequency substitution on DRIVE's simulated OOF views."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / '路线复核_20261228'))
sys.path.insert(0, str(HERE.parent / 'F02_高频误差归因'))
from evaluate import geometry, obs  # noqa: E402
from mechanism import matched  # noqa: E402

SCALES = (1.44, 1.96, 2.56)
METRICS = ('thin_dice', 'skel_precision', 'f1', 'cl_dice')
MODES = ('fixed', 'equal')


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def deltas(source):
    rows = []
    for image_id in map(str, range(21, 41)):
        with np.load(source / f'{image_id}.npz', allow_pickle=False) as data:
            assert tuple(data['ks']) == SCALES
            a, b = data['a'].astype(np.float32), data['b'].astype(np.float32)
            fov, gt = data['fov'].astype(bool), data['gt'].astype(bool)
        assert a.shape == b.shape == (len(SCALES), *fov.shape) and gt.shape == fov.shape
        gm = geometry(gt, fov, 1.0)
        for k, left, right in zip(SCALES, a, b):
            mean = (left + right) * .5
            difference = (left - right) * .5
            low = cv2.GaussianBlur(difference, (0, 0), 2.0, borderType=cv2.BORDER_REFLECT_101)
            high_b = np.clip(mean - (difference - low), 0, 1)
            base = obs(gm, mean, .5)
            budget = np.count_nonzero((mean >= .5) & fov)
            equal_mask, (cutoff, tied, used) = matched(high_b, fov, budget)
            for mode, candidate in zip(MODES, (high_b, equal_mask)):
                post = obs(gm, candidate, .5)
                row = dict(image_id=image_id, k=k, mode=mode,
                           budget=budget if mode == 'equal' else '',
                           cutoff=cutoff if mode == 'equal' else '',
                           tied=tied if mode == 'equal' else '',
                           used=used if mode == 'equal' else '')
                for metric in METRICS:
                    row[f'base_{metric}'] = base[metric]
                    row[f'highB_{metric}'] = post[metric]
                    row[f'delta_{metric}'] = post[metric] - base[metric]
                rows.append(row)
    return rows


def summarize(rows):
    results = []
    for mode in MODES:
        for scale in (*SCALES, 'image_mean_over_k'):
            block = [r for r in rows if r['mode'] == mode and (r['k'] == scale or isinstance(scale, str))]
            for metric in METRICS:
                patients = {}
                for row in block:
                    patients.setdefault(row['image_id'], []).append(row[f'delta_{metric}'])
                n = len(patients)
                assert n == 20
                x = np.array([np.mean(values) for values in patients.values()])
                pick = np.random.default_rng(0).integers(0, n, size=(5000, n))
                lo, hi = np.percentile(x[pick].mean(axis=1), [2.5, 97.5])
                results.append(dict(mode=mode, scale=scale, metric=metric, n=n, mean=x.mean(),
                                    lo=lo, hi=hi, positive=int((x > 0).sum()),
                                    negative=int((x < 0).sum()), tied=int((x == 0).sum())))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=HERE / '.cache' / 'source')
    parser.add_argument('--output', type=Path, default=HERE / '.cache' / 'source_diagnostics')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Use a fresh output directory: {args.output}')
    cv2.setNumThreads(1)
    rows = deltas(args.source)
    paired = summarize(rows)
    args.output.mkdir(parents=True)
    write_csv(args.output / 'image.csv', rows)
    write_csv(args.output / 'paired.csv', paired)
    for row in paired:
        if row['scale'] == 'image_mean_over_k':
            print(f"{row['mode']} {row['metric']} {row['mean']:+.6f} [{row['lo']:+.6f}, {row['hi']:+.6f}]")


if __name__ == '__main__':
    main()
