"""Build F04b views using the frozen F04 validation folds and downsampled pairs."""
import argparse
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
F04 = HERE.parent / 'F04_自适应频域融合'
sys.path.insert(0, str(F04))
import prepare as f04  # noqa: E402
from prepare import KS, FOLDS, SOURCE_IDS, checked, read_json, sha256_file  # noqa: E402

GROUPS = ('down', 'native', 'up')
PLAN = '058af446757211218b8de1abdb3e182d56f1896c0324465066b961d716b5978c'
BASE = 'c36b3a5e3672086199862eef0707819b45ba642aa4c231e81318720c7a102c39'
OLD_LOSS = '6ecede496d4f962159b41520a2b45367d676de5fd99b7041ee8ec7e47f2e5b59'


def check_inputs():
    checked(sha256_file(HERE / '研究方案.md') == PLAN, 'F04b plan was changed')
    path = F04 / 'results/manifest.json'
    checked(sha256_file(path) == BASE, 'F04 manifest differs')
    manifest = read_json(path)
    for key, root in [('code_sha256', F04), ('results_sha256', F04 / 'results')]:
        for name, expected in manifest[key].items():
            checked(sha256_file(root / name) == expected, f'F04 {name} changed')
    checked(sha256_file(F04 / 'posthoc/objective.csv') == OLD_LOSS, 'F04 reference losses differ')
    return read_json(F04 / 'results/preparation.json')


def content_id(values):
    digest = hashlib.sha256()
    for key in ('a', 'b', 'gt', 'fov', 'ks', 'fold'):
        digest.update(np.ascontiguousarray(values[key]).tobytes())
    return digest.hexdigest()


def geometry_log(h, w):
    specs = []
    for k in KS:
        r = math.sqrt(k)
        for name, (a, b) in zip(GROUPS, [(1/k, 1/r), (1/r, 1.), (1., r)]):
            specs.append(dict(simulation=name, k=k, scale_a=a, scale_b=b,
                              hw_windows_a=f04.dims(h, w, a), hw_windows_b=f04.dims(h, w, b)))
    return specs


def generate(out, source):
    reference = check_inputs()
    checked(torch.cuda.is_available(), 'CUDA required')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = reference['cudnn_allow_tf32']
    cfg, models, states, info = f04.load_fold_models(f04.WEIGHTS, 'cuda')
    checked((cfg.infer.patch_size, cfg.infer.stride, cfg.infer.amp, cfg.select.metric)
            == (128, 64, False, 'macro_auc'), 'P2 inference mismatch')
    for model in models:
        model.requires_grad_(False)
    samples = f04.source_samples()
    old = reference['source']
    records = {item['id']: item for item in old['images']}
    checked(set(records) == set(SOURCE_IDS), 'Unexpected image list')
    images = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for fold, ids in enumerate(FOLDS):
        meta = old['folds'][fold]
        split = f04.make_split('DRIVE', samples, [], strategy='image', n_folds=5, fold=fold, split_seed=3407)
        checked(tuple(split.val_ids) == ids == tuple(meta['validation_ids'])
                and set(split.train_ids) == set(meta['train_ids']) == set(states[fold].fit_ids)
                and not set(ids).intersection(split.train_ids), f'fold {fold} split mismatch')
        ckpt = f04.WEIGHTS / f'fold_{fold}' / info[fold]['ckpt_file']
        val = ckpt.parent / 'eval_val/probs_val.npz'
        checked(info[fold] == meta['config'] and sha256_file(ckpt) == meta['checkpoint_sha256']
                and sha256_file(val) == meta['validation_sha256'], f'fold {fold} model mismatch')
        with np.load(val, allow_pickle=False) as z:
            checked(tuple(z['image_ids']) == ids, 'validation IDs')
            labels, masks, probs = z['masks'], z['fovs'], z['probs']
        for i, sid in enumerate(ids):
            path = source / f'{sid}.npz'
            original = records[sid]
            checked(original['fold'] == fold and sha256_file(path) == original['sha256'], f'{sid} F04 input')
            with np.load(path, allow_pickle=False) as z:
                checked(int(z['fold']) == fold and tuple(z['ks']) == KS, f'{sid} fold or scales')
                rgb, gt, fov = z['rgb'], z['gt'].astype(bool), z['fov'].astype(bool)
                lo, mid = z['a'], z['b']
            checked(np.array_equal(gt, labels[i]) and np.array_equal(fov, masks[i]), f'{sid} field/label')
            if not images:
                dims = geometry_log(*gt.shape)

            def infer(scale):
                score = f04.infer_scaled(models[fold:fold+1], states[fold:fold+1], cfg, [rgb], scale, 'cuda')[0]
                checked(score.shape == gt.shape and np.isfinite(score).all()
                        and 0 <= score.min() <= score.max() <= 1, f'{sid} invalid scores')
                return score.astype(np.float16)

            native = infer(1.)
            anchor = f04.compare_maps(native, probs[i], f'{sid} native anchor')
            high = np.stack([infer(math.sqrt(k)) for k in KS])
            full = np.broadcast_to(native, mid.shape)
            arrays = dict(a=np.stack([lo, mid, full]), b=np.stack([mid, full, high]), gt=gt,
                          fov=fov, ks=np.asarray(KS), fold=np.int64(fold))
            np.savez(out / path.name, **arrays)
            images.append(dict(id=sid, fold=fold, anchor=anchor, input_sha256=original['sha256'],
                               data_sha256=content_id(arrays)))
            print(f'Fold {fold}, image {sid}: native error {anchor["max_error"]:.7f}', flush=True)
    checked(sorted(item['id'] for item in images) == list(SOURCE_IDS), 'incomplete validation coverage')
    report = dict(design_sha256=PLAN, f04_manifest_sha256=BASE, make_views_sha256=sha256_file(Path(__file__)),
                  groups=GROUPS, scales=KS, dimensions=dims, images=images, folds=old['folds'],
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), opencv=cv2.__version__,
                  numpy=np.__version__, cuda=torch.version.cuda, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                  peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.perf_counter()-start,
                  new_predictions=len(images)*(1+len(KS)))
    (out / 'views.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{report["new_predictions"]} predictions in {report["seconds"]:.2f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=HERE / '.cache')
    parser.add_argument('--source', type=Path, default=F04 / '.cache/source')
    args = parser.parse_args()
    out = args.cache.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='f04b_views_') as temp:
        stage = Path(temp) / 'views'
        stage.mkdir()
        generate(stage, args.source)
        stage.rename(out)
