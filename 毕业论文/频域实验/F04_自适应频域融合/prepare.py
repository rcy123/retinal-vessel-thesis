"""Prepare the frozen F04 source cache and audit the fixed target inputs."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
F03 = HERE.parent / 'F03_物理频率标定'
F02 = HERE.parent / 'F02_高频误差归因'
sys.path.append(str(F03))
from inputs import DATA, K, TARGETS, WEIGHTS, dims, file_for, scales  # noqa: E402
from planb_supp_12 import infer_scaled, load_fold_models  # noqa: E402
from udgw.data import apply_preprocessor, discover, load_fov, load_mask, load_rgb  # noqa: E402
from udgw.fov import resolve_fov  # noqa: E402
from udgw.infer import sliding_window_predict  # noqa: E402
from udgw.protocol import Sample, make_split, sha256_file  # noqa: E402

KS = (1.44, 1.96, 2.56)
SOURCE_IDS = tuple(str(i) for i in range(21, 41))
FOLDS = (
    ('23', '24', '27', '39'),
    ('26', '31', '32', '37'),
    ('21', '25', '30', '35'),
    ('29', '34', '38', '40'),
    ('22', '28', '33', '36'),
)
DEVICE = 'cuda'


def checked(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_target(dataset, *, with_labels=True):
    """Read only an exploratory target, with annotations loaded only for scoring."""
    checked(dataset in TARGETS, f'Unexpected target: {dataset}')
    path_a, path_b = (file_for(dataset, arm) for arm in ('A', 'B'))
    expected = read_json(F03 / 'results' / f'{dataset}_bands' / 'audit.json')
    hashes = {'A': sha256_file(path_a), 'B': sha256_file(path_b)}
    checked(hashes == expected['cache'] and K[dataset] == expected['k'], f'{dataset} A/B audit mismatch')
    with np.load(path_a, allow_pickle=False) as z:
        ids = z['image_ids'].tolist()
        subs = z['subjects'].tolist()
        fov = z['fovs'].astype(bool)
        a = z['probs']
        first = z['masks'].astype(bool) if with_labels else None
    b = np.load(path_b, allow_pickle=False, mmap_mode='r')
    idx = discover(DATA, dataset)
    checked(ids == sorted(idx.ids()) and len(set(ids)) == len(ids), f'{dataset} target IDs')
    checked(subs == [idx.get(sid).subject for sid in ids], f'{dataset} target subject IDs')
    unit_size = 2 if dataset == 'CHASEDB1' else 1
    expected_units = 14 if dataset == 'CHASEDB1' else 20
    counts = Counter(subs)
    checked(len(counts) == expected_units and set(counts.values()) == {unit_size}, f'{dataset} target units')
    rgb = np.stack([load_rgb(idx.get(sid).image) for sid in ids])
    live_fov = np.stack([resolve_fov(image, load_fov(idx.get(sid).fov)) for image, sid in zip(rgb, ids)])
    checked(np.array_equal(fov, live_fov), f'{dataset} FOV mismatch')
    checked(a.dtype == b.dtype == np.float16 and a.shape == b.shape == fov.shape == rgb.shape[:3],
            f'{dataset} A/B shape or dtype mismatch')
    for array in (a, b):
        checked(np.isfinite(array).all() and array.min() >= 0 and array.max() <= 1, f'{dataset} invalid score')
    meta = read_json(path_b.with_suffix('.json'))
    checked(meta['ds'] == dataset and meta['n'] == len(ids) and meta['s'] == scales(dataset)['B'],
            f'{dataset} invalid B metadata')
    result = dict(ids=ids, subs=subs, rgb=rgb, a=a, b=b, k=K[dataset], fov=fov,
                  cache_sha256=hashes, b_checkpoint_config=meta['config'])
    if with_labels:
        live_first = np.stack([load_mask(idx.get(sid).mask).astype(bool) for sid in ids])
        checked(np.array_equal(first, live_first), f'{dataset} first-observer label mismatch')
        if dataset == 'STARE':
            paths = [DATA / dataset / 'snd_label_vk' / f'{sid}.vk.ppm' for sid in ids]
        else:
            paths = [DATA / dataset / '2nd_label' / f'{sid}_2ndHO.png' for sid in ids]
        second = np.stack([load_mask(path).astype(bool) for path in paths])
        fingerprints = read_json(F02 / 'results' / 'audit.json')['arrays_sha256']
        for sid, image, field, g1, g2 in zip(ids, rgb, fov, first, second):
            digest = hashlib.sha256()
            for array in (image, field, g1, g2):
                digest.update(array.tobytes())
            checked(digest.hexdigest() == fingerprints[f'{dataset}/{sid}'], f'{dataset}/{sid} array provenance')
        result['gt'] = (first, second)
    return result


def source_samples():
    training = DATA / 'DRIVE' / 'training'
    manifest = {p.name.removesuffix('_training.tif') for p in (training / 'images').glob('*_training.tif')}
    checked(manifest == set(SOURCE_IDS), 'DRIVE training directory does not match the frozen development pool')
    return [Sample(id=sid, subject=sid,
                   image=str(training / 'images' / f'{sid}_training.tif'),
                   mask=str(training / '1st_manual' / f'{sid}_manual1.gif'),
                   fov=str(training / 'mask' / f'{sid}_training_mask.gif')) for sid in SOURCE_IDS]


def compare_maps(actual, reference, tag):
    delta = np.abs(actual.astype(np.float16).astype(np.float32) - reference.astype(np.float32))
    mae, max_error = float(delta.mean()), float(delta.max())
    checked(mae < 1e-5 and max_error < 0.002, f'{tag} cache difference: MAE={mae}, max={max_error}')
    return dict(mae=mae, max_error=max_error)


def describe(a, b, fov):
    a, b = a[fov].astype(np.float32), b[fov].astype(np.float32)
    return dict(area_a=float(np.mean(a >= 0.5)), area_b=float(np.mean(b >= 0.5)),
                threshold_disagreement=float(np.mean((a >= 0.5) != (b >= 0.5))),
                abs_diff_mean=float(np.abs(a-b).mean()), abs_diff_p95=float(np.quantile(np.abs(a-b), 0.95)),
                extreme_a=float(np.mean((a < 0.01) | (a > 0.99))),
                extreme_b=float(np.mean((b < 0.01) | (b > 0.99))))


def generate_source(out, cfg, models, states, info):
    samples = source_samples()
    by_id = {sample.id: sample for sample in samples}
    checked((cfg.infer.patch_size, cfg.infer.stride) == (128, 64) and cfg.select.metric == 'macro_auc'
            and not cfg.infer.amp and cfg.infer.batch_size == 16, 'P2 inference configuration differs')
    records, folds = [], []
    start = time.perf_counter()
    for fold, expected in enumerate(FOLDS):
        split = make_split('DRIVE', samples, [], strategy='image', n_folds=5, fold=fold, split_seed=3407)
        checked(tuple(split.val_ids) == expected and set(states[fold].fit_ids) == set(split.train_ids),
                f'fold {fold} validation and preprocessing fit IDs mismatch')
        checkpoint = WEIGHTS / f'fold_{fold}' / info[fold]['ckpt_file']
        val_path = checkpoint.parent / 'eval_val' / 'probs_val.npz'
        folds.append(dict(config=info[fold], train_ids=split.train_ids, validation_ids=split.val_ids,
                          checkpoint_sha256=sha256_file(checkpoint), validation_sha256=sha256_file(val_path)))
        with np.load(val_path, allow_pickle=False) as val:
            checked(tuple(val['image_ids']) == expected, f'fold {fold} cached validation IDs mismatch')
            old_prob, old_gt, old_fov = (val[key] for key in ('probs', 'masks', 'fovs'))
            for i, sid in enumerate(expected):
                sample = by_id[sid]
                rgb = load_rgb(sample.image)
                gt, fov = load_mask(sample.mask).astype(bool), load_fov(sample.fov)
                checked(np.array_equal(gt, old_gt[i]) and np.array_equal(fov, old_fov[i]),
                        f'{sid} validation FOV/label mismatch')
                image = apply_preprocessor(rgb, states[fold])
                native = sliding_window_predict(models[fold], image, patch_size=128, stride=64,
                                                device=DEVICE, batch_size=16, amp=False)
                anchor = compare_maps(native, old_prob[i], f'DRIVE OOF {sid}')
                a, b, views = [], [], []
                for k in KS:
                    sa, sb = 1/k, 1/math.sqrt(k)
                    pair = [infer_scaled(models[fold:fold+1], states[fold:fold+1], cfg, [rgb], scale, DEVICE)[0]
                            for scale in (sa, sb)]
                    checked(all(p.shape == fov.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
                                for p in pair), f'DRIVE OOF {sid} invalid scores')
                    pa, pb = (p.astype(np.float16) for p in pair)
                    a.append(pa)
                    b.append(pb)
                    views.append(dict(k=k, scale_a=sa, scale_b=sb,
                                      dimensions_a=dims(*fov.shape, sa), dimensions_b=dims(*fov.shape, sb),
                                      **describe(pa, pb, fov)))
                path = out / f'{sid}.npz'
                np.savez(path, rgb=rgb, gt=gt, fov=fov, a=np.stack(a), b=np.stack(b),
                         ks=np.asarray(KS, dtype=np.float64), fold=np.int64(fold))
                records.append(dict(id=sid, fold=fold, anchor=anchor, views=views, sha256=sha256_file(path)))
                print(f'DRIVE fold {fold}, image {sid}: 3 pairs, native max {anchor["max_error"]:.6f}', flush=True)
    checked({row['id'] for row in records} == set(SOURCE_IDS) and len(records) == 20, 'OOF coverage')
    return dict(folds=folds, images=sorted(records, key=lambda row: row['id']), seconds=time.perf_counter()-start)


def audit_targets(cfg, models, states, info):
    audits = {}
    for dataset in TARGETS:
        target = load_target(dataset, with_labels=False)
        checked(target['b_checkpoint_config'] == info, f'{dataset} B checkpoint metadata mismatch')
        sc, rgb = scales(dataset), target['rgb'][0]
        # Warm up the entire two-view inference path on the first image.
        for arm in ('A', 'B'):
            infer_scaled(models, states, cfg, [rgb], sc[arm], DEVICE)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        start = time.perf_counter()
        result = {arm: infer_scaled(models, states, cfg, [rgb], sc[arm], DEVICE)[0] for arm in ('A', 'B')}
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        timing = dict(id=target['ids'][0], milliseconds=1000*elapsed, peak_bytes=peak,
                      incremental_peak_bytes=peak-baseline, gpu=torch.cuda.get_device_name(),
                      dimensions={arm: dims(*rgb.shape[:2], sc[arm]) for arm in ('A', 'B')})
        anchors = {arm: compare_maps(result[arm], target[arm.lower()][0], f'{dataset} {arm} first image')
                   for arm in ('A', 'B')}
        views = [describe(a, b, fov) for a, b, fov in zip(target['a'], target['b'], target['fov'])]
        audits[dataset] = dict(k=target['k'], cache_sha256=target['cache_sha256'], timing=timing,
                                first_image_anchor=anchors, image_ids=target['ids'],
                                score_summary={key: float(np.mean([row[key] for row in views])) for key in views[0]})
        print(f'{dataset} two-view GPU inference {timing["milliseconds"]:.1f} ms, first image {timing["id"]}', flush=True)
    return audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / '.cache')
    out = parser.parse_args().out.resolve()
    checked(torch.cuda.is_available(), 'F04 requires CUDA for recorded FP32 timing')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg, models, states, info = load_fold_models(WEIGHTS, DEVICE)
    for model in models:
        model.requires_grad_(False)
    audit = dict(torch=str(torch.__version__), cuda=torch.version.cuda, opencv=cv2.__version__,
                 numpy=np.__version__, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 gpu=torch.cuda.get_device_name(), prepare_sha256=sha256_file(Path(__file__)))
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='f04_prepare_') as temp:
        staging = Path(temp) / 'cache'
        source = staging / 'source'
        source.mkdir(parents=True)
        audit['source'] = generate_source(source, cfg, models, states, info)
        audit['targets'] = audit_targets(cfg, models, states, info)
        (staging / 'preparation.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
        staging.rename(out)
    print(f'Prepared {out}', flush=True)


if __name__ == '__main__':
    main()
