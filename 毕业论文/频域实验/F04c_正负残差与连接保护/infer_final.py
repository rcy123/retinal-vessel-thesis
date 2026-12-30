"""Single-image P2 inference, without vessel annotations or batch discovery.

Use --scale-a 0.3896 for the archived CHASEDB1 pair, 0.6712 for STARE.
For a known sampling-density ratio k, --k uses the exact reciprocal.
For historical scores, pass --probabilities pair.npz with 2-D a, b and fov.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
F04 = HERE.parent / 'F04_自适应频域融合'
PREPARATION_SHA = 'ba2137b1ec5100c8b31717ec628df088a686ae5388f0cd62ef9a66c630a275ba'


@lru_cache(maxsize=1)
def _framework():
    """Keep NPZ inference independent of the training stack and weights."""
    saved = sys.path.copy()
    try:
        sys.path.insert(0, str(F04))
        import prepare
        return prepare
    finally:
        sys.path[:] = saved


def prepare_runtime(device='cuda'):
    """Load the original five frozen P2 models once, checking provenance first."""
    f = _framework()
    device = str(device)
    if device.startswith('cuda') and not f.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu.')
    audit_path = F04 / 'results/preparation.json'
    if f.sha256_file(audit_path) != PREPARATION_SHA:
        raise ValueError('F04 preparation manifest has changed')
    audit = f.read_json(audit_path)
    source = audit['source']['folds']
    if len(source) != 5 or f.sha256_file(Path(f.__file__)) != audit['prepare_sha256']:
        raise ValueError('Unexpected F04 runtime or fold count')
    for fold, recorded in enumerate(source):
        folder = f.WEIGHTS / f'fold_{fold}'
        # Match the precise file selection in load_fold_models before loading it.
        path = folder / 'best.pt'
        if not path.exists():
            path = folder / 'best_infer.pt'
        if path.name != recorded['config']['ckpt_file'] or f.sha256_file(path) != recorded['checkpoint_sha256']:
            raise ValueError(f'P2 checkpoint mismatch in fold {fold}')
    f.cv2.setNumThreads(1)
    f.torch.set_num_threads(2)
    if device.startswith('cuda'):
        f.torch.backends.cudnn.allow_tf32 = audit['cudnn_allow_tf32']
    cfg, models, states, info = f.load_fold_models(f.WEIGHTS, device)
    if (cfg.infer.patch_size, cfg.infer.stride, cfg.infer.amp) != (128, 64, False):
        raise ValueError('Changed P2 inference settings')
    if len(models) != 5 or len(states) != 5 or info != [row['config'] for row in source]:
        raise ValueError('Unexpected P2 model metadata')
    for i, state in enumerate(states):
        if set(state.fit_ids) != set(source[i]['train_ids']):
            raise ValueError(f'Unexpected preprocessing fit IDs in fold {i}')
        models[i].requires_grad_(False)
    return cfg, models, states, device


def _probability(values, shape):
    p = np.asarray(values)
    if (p.ndim != 2 or p.shape != shape or p.dtype.kind not in 'fiu'
            or not np.all((p >= 0) & (p <= 1))):
        raise ValueError('Expected original-grid 2-D probabilities in [0,1]')
    # F04 stored the ensemble mean at this precision before decision making.
    return p.astype(np.float16).astype(np.float32)


def predict_views(rgb, scale_a, runtime):
    """Return two original-grid FP32 probabilities, following the FP16 cache convention."""
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
        raise ValueError('Expected an H x W x 3 uint8 RGB image')
    s = float(scale_a)
    if not math.isfinite(s) or s <= 0:
        raise ValueError('Scale must be finite and positive')
    cfg, models, states, device = runtime
    f = _framework()

    def view(scale):
        prediction = f.infer_scaled(models, states, cfg, [rgb], scale, device)[0]
        return _probability(prediction, rgb.shape[:2])

    a = view(s)
    b = a.copy() if s == 1. else view(math.sqrt(s))
    return a, b


def _allowed_input(path, kind):
    """Check the supplied single path. Never enumerate a dataset or infer a label path."""
    path = path.expanduser().resolve()
    parts = [p.casefold() for p in path.parts]
    if (any('hrf' in p for p in parts)
            or re.match(r'^(?:0[1-9]|1[0-9]|20)_test[_.]', parts[-1])
            or any(p in {'1st_manual','1st_label','2nd_label','1st_labels_ah','snd_label_vk'} for p in parts)):
        raise ValueError('Reserved images and vessel annotations are excluded')
    if 'drive' in parts:
        tail = parts[len(parts)-1-parts[::-1].index('drive')+1:]
        if not tail or tail[0] != 'training':
            raise ValueError('Only DRIVE training images 21-40 are allowed')
    roots = [PROJECT / 'data']
    if os.getenv('UDGW_DATA_ROOT'):
        roots.append(Path(os.environ['UDGW_DATA_ROOT']).expanduser().resolve())
    if kind in ('rgb', 'fov'):
        inside = next((p for p in roots if path.is_relative_to(p)), None)
        if inside is not None:
            rel = path.relative_to(inside).as_posix().lower()
            drive = r'drive/training/'
            if kind == 'rgb':
                pattern = (drive + r'images/(?:2[1-9]|3[0-9]|40)_training\.tif'
                           r'|chasedb1/images/image_(?:0[1-9]|1[0-4])[lr]\.jpg|stare/images/im[0-9]+\.ppm')
            else:
                pattern = (drive + r'mask/(?:2[1-9]|3[0-9]|40)_training_mask\.gif'
                           r'|chasedb1/mask/image_(?:0[1-9]|1[0-4])[lr]\.png|stare/mask/mask_[0-9]+\.png')
            if not re.fullmatch(pattern, rel):
                raise ValueError(f'Unsupported project {kind} input')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _pair(path):
    with np.load(path, allow_pickle=False) as data:
        if not {'a','b','fov'}.issubset(data.files):
            raise ValueError('NPZ needs a, b, fov')
        field = data['fov']
        if field.ndim != 2 or field.dtype.kind not in 'biuf' or not np.isin(field, (0, 1, 255)).all():
            raise ValueError('Expected a 2-D binary FOV')
        a, b = (_probability(data[key], field.shape) for key in ('a','b'))
    return a, b, field.astype(bool)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inp = parser.add_mutually_exclusive_group(required=True)
    inp.add_argument('--rgb', type=Path, help='Single original RGB image')
    inp.add_argument('--probabilities', type=Path, help='Original-grid a, b and fov in one NPZ')
    scales = parser.add_mutually_exclusive_group()
    scales.add_argument('--k', type=float, help='Sampling-density ratio, scale A = 1/k')
    scales.add_argument('--scale-a', type=float, help='Direct RGB multiplier for A, B uses its square root')
    parser.add_argument('--fov', type=Path, help='Field mask (>0). Omit to estimate the circular field from RGB.')
    parser.add_argument('--device', choices=('cpu','cuda'), help='Default: CUDA if available, otherwise CPU')
    parser.add_argument('--output', type=Path, required=True, help='New binary PNG (0/255)')
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != '.png' or args.output.exists():
        parser.error('Expected a new PNG output path')
    if args.probabilities is not None:
        if any(item is not None for item in (args.fov,args.scale_a,args.k,args.device)):
            parser.error('NPZ mode needs only --probabilities and --output')
        a, b, fov = _pair(_allowed_input(args.probabilities,'npz'))
    else:
        factor = args.k if args.k is not None else args.scale_a
        if factor is None or not math.isfinite(factor) or factor <= 0:
            parser.error('RGB mode needs one finite positive --k or --scale-a')
        scale = 1 / args.k if args.k is not None else args.scale_a
        image = _allowed_input(args.rgb,'rgb')
        field = _allowed_input(args.fov,'fov') if args.fov else None
        f = _framework()
        rgb = f.load_rgb(image)
        fov = f.resolve_fov(rgb, f.load_fov(field))
        if field is None:
            print('FOV estimated from RGB, with full-frame fallback for no dark surround.')
        if not fov.any():
            parser.error('Empty FOV')
        device = args.device or ('cuda' if f.torch.cuda.is_available() else 'cpu')
        a, b = predict_views(rgb, scale, prepare_runtime(device))
    if not fov.any():
        parser.error('Empty FOV')
    from solution import segment
    mask = np.asarray(segment(a,b,fov))
    if mask.shape != fov.shape or mask.dtype != np.bool_ or np.any(mask & ~fov):
        raise ValueError('Invalid segmentation or foreground outside FOV')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as output:
        Image.fromarray(mask.astype(np.uint8)*255).save(output, format='PNG')
    print(f'{args.output}: {mask.shape[1]}x{mask.shape[0]}, {mask.sum()} foreground pixels')


if __name__ == '__main__':
    main()
