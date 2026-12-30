"""F04c paired stability inputs: five frozen P2 folds and L0/M2 controls.

Only CHASEDB1 and STARE are allowed. Generation never reads vessel labels.
All prediction arrays are finalized before the archived control score audit.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
F04 = HERE.parent / 'F04_自适应频域融合'
ROUTE = HERE.parents[1] / '路线复核_20261228'
DEFAULT_CACHE = HERE / '.cache_folds'
DEFAULT_REPORT = HERE / 'stability_inputs.json'
TARGETS = ('CHASEDB1', 'STARE')
FOLDS = tuple(f'fold{i}' for i in range(5))
CONTROLS = ('L0', 'M2')
_old = sys.path.copy()
try:
    sys.path.insert(0,str(F04))
    from prepare import (checked, compare_maps, infer_scaled, load_fold_models, load_target,
                         read_json, scales, sha256_file as sha, WEIGHTS, dims)
    from inputs import CACHE, RUN, ROOT
    from evaluate import geometry, obs
finally:
    sys.path[:] = _old


def _source():
    p = F04 / 'results/preparation.json'
    checked(sha(p) == 'ba2137b1ec5100c8b31717ec628df088a686ae5388f0cd62ef9a66c630a275ba',
            'F04 inputs differ')
    return read_json(p)


def _config():
    settings = {}
    for arm, prefix in [('P2','p2/scale_u03_16'), ('L0','s2/l0_maxpool'), ('M2','m2/winner')]:
        paths = [ROOT / 'configs' / f'{prefix}_fold{i}.json' for i in range(5)]
        cfg = [read_json(path) for path in paths]
        for i, spec in enumerate(cfg):
            checked(spec['split'].pop('fold') == i and spec['split']['split_seed']==3407
                    and spec['dataset']=='DRIVE' and spec['seed']==1, f'{arm} split')
        checked(all(r == cfg[0] for r in cfg), 'Fold definitions differ')
        spec = cfg[0]
        settings[arm] = dict(name=spec['name'], model=spec['model'], seed=spec['seed'], split=spec['split'],
                             scale_aug=spec.get('scale_aug', {'mode':'none'}), select=spec['select'],
                             folds_sha256=[sha(path) for path in paths])
    return settings


def _controls(ds, model, ids):
    checked(ds in TARGETS and model in CONTROLS, 'Unsupported controls')
    scale = scales(ds)
    hashes, maps, configs = {}, [], []
    for arm, mode in [('A','full'),('B','mid')]:
        if model == 'L0' and arm == 'A':
            p = RUN / 'p1_scale/L0' / ds / f's_{scale[arm]:.4f}' / 'probs_ens.npz'
            with np.load(p, allow_pickle=False) as z:
                checked(z['image_ids'].tolist()==ids, 'L0 image IDs differ')
                scores = z['probs']
        else:
            p = CACHE / f'{ds}_{model}_{mode}.npy'
            side = p.with_suffix('.json')
            meta = read_json(side)
            checked(meta['ds']==ds and meta['n']==len(ids) and meta['model']==model
                    and meta['mode']==mode and meta['s']==scale[arm]
                    and [c['fold'] for c in meta['config']]==list(range(5)), f'{p.name} metadata')
            configs.append(meta['config'])
            hashes[arm+'_meta'] = sha(side)
            scores = np.load(p, mmap_mode='r', allow_pickle=False)
        checked(scores.ndim==3 and len(scores)==len(ids) and scores.dtype==np.float16
                and np.isfinite(scores).all() and scores.min()>=0 and scores.max()<=1, p.name)
        hashes[arm] = sha(p)
        maps.append(scores)
    checked(configs[0]==configs[-1] and maps[0].shape==maps[1].shape, 'Control pair differs')
    return maps, hashes


def views(ds, model, cache=DEFAULT_CACHE):
    """Yield original-grid FP32 pairs in the canonical F04 target order."""
    checked(ds in TARGETS and model in (*FOLDS,*CONTROLS), 'Unexpected dataset or model')
    cache = Path(cache)
    section = read_json(cache/'index.json')[ds]
    ids = section['ids']
    checked(ids == _source()['targets'][ds]['image_ids'], 'Cached subject order')
    if model in FOLDS:
        path = cache/f'{ds}_{model}.npy'
        checked(sha(path)==section['fold_sha256'][model], 'Changed fold cache')
        data = np.load(path, mmap_mode='r', allow_pickle=False)
        checked(data.dtype == np.float16 and data.shape==(len(ids),2,*section['shape']), 'Fold data shape')
        a,b = data[:,0],data[:,1]
    else:
        (a,b), hashes = _controls(ds,model,ids)
        checked(hashes==section['control_sha256'][model] and list(a.shape[1:])==section['shape'],
                'Control cache was changed')
    for sid, x,y in zip(ids,a,b):
        yield dict(image_id=str(sid),a=x.astype(np.float32),b=y.astype(np.float32))


def _generate(ds, folder, cfg, models, states, info, source):
    checked(ds in TARGETS, 'Unsupported target')
    target = load_target(ds, with_labels=False)
    ids = target['ids']
    checked(ids == source['image_ids'] and target['cache_sha256'] == source['cache_sha256']
            and target['b_checkpoint_config']==info, f'{ds} target provenance')
    rgbs = target['rgb']
    shape = rgbs.shape[1:3]
    s = scales(ds)
    def infer(f, rgb, arm):
        return infer_scaled(models[f:f+1],states[f:f+1],cfg,[rgb],s[arm],'cuda')[0]
    for arm in ('A','B'):
        infer(0,rgbs[0],arm)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    storage = [np.lib.format.open_memmap(folder/f'{ds}_{name}.npy',mode='w+',dtype=np.float16,
                                        shape=(len(ids),2,*shape)) for name in FOLDS]
    timings, checks = [], []
    for i, (sid, rgb) in enumerate(zip(ids,rgbs)):
        pair = []
        elapsed = []
        for f in range(5):
            start = time.perf_counter()
            pred = [infer(f,rgb,arm) for arm in ('A','B')]
            torch.cuda.synchronize()
            elapsed.append(1000*(time.perf_counter()-start))
            storage[f][i] = np.stack(pred).astype(np.float16)
            pair.append(pred)
        mean = np.mean(np.asarray(pair), axis=0, dtype=np.float32)
        checked(np.isfinite(pair).all() and np.min(pair)>=0 and np.max(pair)<=1, f'{ds}/{sid} scores')
        checks.append({arm:compare_maps(mean[j],target[arm.lower()][i],f'{ds}/{sid}/{arm}')
                       for j, arm in enumerate(('A','B'))})
        timings.append(elapsed)
        if (i+1)%5==0 or i+1==len(ids):
            print(ds,i+1,'of',len(ids),'mean ms/image, five folds',round(np.sum(timings)/(i+1),2),flush=True)
    for a in storage:
        a.flush()
    del a, storage
    t = np.asarray(timings)
    anchor = {arm:{'max_error':max(r[arm]['max_error'] for r in checks),
                   'mae':float(np.mean([r[arm]['mae'] for r in checks])),
                   'max_image_mae':max(r[arm]['mae'] for r in checks)} for arm in ('A','B')}
    stats = dict(ms_each_image_by_fold=timings, single_fold_mean_ms=float(t.mean()),
                 five_fold_mean_ms=float(t.sum(1).mean()), five_fold_median_ms=float(np.median(t.sum(1))),
                 five_fold_total_s=float(t.sum()/1000), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                 resident_before_bytes=base, anchor=anchor)
    index = dict(ids=ids,shape=list(shape),rgb_sha256=hashlib.sha256(rgbs.tobytes()).hexdigest(),
                 reference_sha256=target['cache_sha256'],
                 scales={arm:s[arm] for arm in ('A','B')},
                 dimensions={arm:dims(*shape,s[arm]) for arm in ('A','B')},
                 fold_sha256={name:sha(folder/f'{ds}_{name}.npy') for name in FOLDS},
                 control_sha256={model:_controls(ds,model,ids)[1] for model in CONTROLS})
    return index, stats


def verify_controls(cache=DEFAULT_CACHE):
    """Separate check of archived L0mix/M2mix. Never called during prediction."""
    path = ROUTE / 'controls_image.csv'
    expected = sha(path)
    checked(expected=='ff2c2c6980a17d1f7127d9556b0cbaa9b0d68529cb4e9848cc479ea26009dd91',
            'Experiment 12 controls changed')
    with path.open(encoding='utf-8-sig',newline='') as stream:
        old = {(r['dataset'],r['image_id'],int(r['reader']),r['arm']):r
               for r in csv.DictReader(stream) if r['arm'] in ('L0mix','M2mix') and r['mode']=='fixed'}
    fields = ('f1','cl_dice','thin_dice','skel_precision','skel_recall')
    total, max_error = 0, 0.
    for ds in TARGETS:
        target = load_target(ds,with_labels=True)
        candidates = [views(ds,model,cache) for model in CONTROLS]
        for i, (sid,*items) in enumerate(zip(target['ids'],*candidates,strict=True)):
            checked(all(item['image_id']==sid for item in items), 'Control order')
            for reader, labels in enumerate(target['gt'],1):
                gm = geometry(labels[i],target['fov'][i],target['k'])
                for model, item in zip(CONTROLS,items):
                    scores = obs(gm,(item['a']+item['b'])*.5,.5)
                    ref = old.pop((ds,sid,reader,model+'mix'))
                    checked(ref['subject']==target['subs'][i] and float(ref['t'])==.5,'Control subject')
                    max_error = max(max_error,*(abs(scores[k]-float(ref[k])) for k in fields))
                    total += 1
    checked(not old and total==192 and max_error < 1e-12, f'Controls mismatch: {total} rows, {max_error}')
    return dict(controls_image_sha256=expected, metrics=fields, rows=total,
                values=total*len(fields), max_error=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    parser.add_argument('--audit',type=Path,default=DEFAULT_REPORT)
    parser.add_argument('--audit-only',action='store_true',help='Read completed view cache and recheck controls')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cache = args.cache.resolve()
    if args.audit.exists() or (cache.exists() and not args.audit_only):
        raise FileExistsError('Provide a fresh output directory and audit filename')
    if not args.audit_only:
        checked(torch.cuda.is_available(), 'Requires CUDA')
        source = _source()
        torch.backends.cudnn.allow_tf32 = source['cudnn_allow_tf32']
        cfg, models, states, info = load_fold_models(WEIGHTS,'cuda')
        for f, spec in enumerate(source['source']['folds']):
            path = WEIGHTS/f'fold_{f}'/info[f]['ckpt_file']
            checked(sha(path)==spec['checkpoint_sha256'] and info[f]==spec['config']
                    and sorted(states[f].fit_ids)==sorted(spec['train_ids']), 'P2 fold provenance')
            models[f].requires_grad_(False)
        checked((cfg.infer.patch_size,cfg.infer.stride,cfg.infer.amp)==(128,64,False),'P2 windows')
        metadata = dict(code_sha256=sha(Path(__file__)), model_configs=_config(), device=torch.cuda.get_device_name(),
                        torch=str(torch.__version__), numpy=np.__version__, opencv=cv2.__version__,
                        cuda=torch.version.cuda, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                        source_sha256=sha(F04/'results/preparation.json'),
                        checkpoint_sha256=[s['checkpoint_sha256'] for s in source['source']['folds']],
                        timing_scope='warmed synchronized RGB resize, preprocessing, sliding windows and back resize; '
                                     'one A+B pair per fold; excludes disk, averaging, metrics and postprocessing',
                        model_scope='P2 single folds share seed 1 and overlapping training data; '
                                    'L0 and M2 are alternative five-fold training configurations, not new seeds',
                        datasets={})
        with tempfile.TemporaryDirectory(dir=cache.parent, prefix='fold_prep_') as tmp:
            folder = Path(tmp)/'views'
            folder.mkdir()
            index = {}
            for ds in TARGETS:
                index[ds], metadata['datasets'][ds] = _generate(ds,folder,cfg,models,states,info,source['targets'][ds])
            for name, data in [('index',index),('timing',metadata)]:
                (folder/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n', encoding='utf-8')
            folder.rename(cache)
        del models
        torch.cuda.empty_cache()
        print('All 480 single-view predictions frozen. Checking historical control scores separately.', flush=True)
    report = read_json(cache/'timing.json')
    report['inputs'] = read_json(cache/'index.json')
    report['controls'] = verify_controls(cache)
    print('control scores',report['controls'],flush=True)
    args.audit.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n', encoding='utf-8')


if __name__=='__main__':
    main()
