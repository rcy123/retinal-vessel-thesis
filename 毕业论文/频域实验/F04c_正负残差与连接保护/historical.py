"""Compare the pre-specified P2 mean to archived methods, without selecting a model."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np


HERE = Path(__file__).resolve().parent
THESIS = HERE.parents[1]
ROUTE = THESIS / '路线复核_20261228'
F03 = HERE.parent / 'F03_物理频率标定/results'
F04 = HERE.parent / 'F04_自适应频域融合/results'
HF = HERE.parent / 'F04b2_高频选择性保留'
DATASETS = {'CHASEDB1': (14, 2), 'STARE': (20, 1)}
METRICS = ('f1', 'cl_dice', 'thin_dice', 'eq_dice', 'skel_precision')
TOL = 1e-12


def require(condition, why):
    if not condition:
        raise ValueError(why)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['dataset'] in DATASETS and row.get('mode', 'fixed') == 'fixed':
                yield row


def vector(row):
    x = np.array([float(row[m]) for m in METRICS])
    require(np.all((x >= 0) & (x <= 1)), 'Invalid segmentation metrics')
    return x


def tables():
    # schema: report, expected methods, name of M if present, raw files, macro file
    for name, n, mean in [('main',15,'P2mix'), ('area',23,'P2mean'),
                          ('generic',18,'P2mix'), ('controls',30,'P2mix')]:
        yield name, n, mean, [ROUTE / f'{name}_image.csv'], ROUTE / f'{name}_macro.csv'
    for kind, n in [('views',14), ('bands',8)]:
        sources = [F03 / f'{ds}_{kind}/scores.csv' for ds in DATASETS]
        yield f'F03_{kind}', n, 'angular', sources, F03 / f'{kind}_macro.csv'
    yield 'F04', 14, 'M', [F04/'scores.csv'], F04/'macro.csv'
    yield 'F04b2', 7, 'M', [HF/'results/scores.csv'], None
    yield 'F04b2_posthoc', 4, None, [HF/'posthoc/scores.csv'], None


def decision_label(source, arm):
    # Some tables evaluated binary masks through a final 0.5 scorer.
    # Recover the actual decision rule from the historical scripts.
    if source == 'area':
        if arm.endswith('t60'):
            return 'threshold_0.60'
        if arm.endswith('pool'):
            return 'domain_area'
        if arm.endswith(('self','single','kOwn','kSame')):
            return 'image_area'
    if arm.endswith(('selfArea','fullByMid','freqEqual','budget','Budget')):
        return 'image_area'
    if arm.endswith('R1'):
        return 'calibrated_0.50'
    if source == 'F04b2_posthoc':
        return 'half_budget_0.50'
    return 'threshold_0.50'


def key(r):
    return r['dataset'], int(r.get('reader', 1)), r['arm']


def subject_average(images):
    groups = defaultdict(list)
    for (_, subject), v in images.items():
        groups[subject].append(v)
    return np.mean([np.mean(v, axis=0) for v in groups.values()], axis=0)


def compare(scores, folder):
    reference = defaultdict(dict)
    for r in rows(scores):
        if r['arm'] != 'M':
            continue
        ds, rd, _ = key(r)
        ident = (r['image_id'], r['subject'])
        require(ident not in reference[ds, rd], f'Duplicate F04c/M {ident}')
        reference[ds, rd][ident] = vector(r)
    ref = {}
    for ds, (n, per) in DATASETS.items():
        for rd in (1, 2):
            cases = reference[ds, rd]
            counts = Counter(sub for sid, sub in cases)
            require(len(counts) == n and set(counts.values()) == {per}, f'Wrong {ds} subject grouping')
            require(len({sid for sid, _ in cases}) == n*per, 'Repeated image ID')
            ref[ds, rd] = subject_average(cases)
        require(reference[ds, 1].keys() == reference[ds, 2].keys(), 'Unpaired readers')
    require(len(reference)==4, 'Unexpected F04c/M reader')

    diagnostics = dict(
        reference='F04c / M = (A+B)/2, threshold 0.5', code_sha256=fingerprint(Path(__file__)),
        scores_sha256=fingerprint(scores), upstream_sha256={}, by_table={},
        comparison='archived arm minus F04c M, same image IDs, subjects, reader and original-grid evaluation',
        groups='CHASEDB1: mean over two eyes, then 14 subjects. STARE: 20 images. Readers separate.',
        rule='For a given method and reader, all six means across both domains (F1, clDice, thin Dice) '
             'must be >= M within tolerance and at least one strictly greater. No equivalence or significance test.',
        tolerance=TOL, differences='d_* columns are absolute differences in [0,1] metric units; no rounding for decisions.',
        caveats=[
            'Exploratory, post-hoc historical comparison. No parameter fitting or model selection. '
            'A lack of dominance does not establish optimality, equivalence, or external validity.',
            'Entries repeat across tables. The same identifier can change meaning. No independent replication.',
            'The original main table has reader 1 only. Target-specificity matched rows and equal-area modes '
            'are excluded. Some retained fixed-mode rows are binary masks from area rules or 0.60 thresholds.',
            'The domain_area rule uses the whole evaluation cohort. image_area rules adapt per image. R1 uses calibration.',
            'Methods differ in model, training, view scales, window counts and runtime. Not compute-matched.',
            'M2mean/M2self in area use the finer view with k-prime=1; main M2mix uses the residual scale input.',
            'F04b2_posthoc ranks half of each class of foreground changes. M was measured in F04b2, not duplicated there.',
            'The <=3k derived layer and skeleton precision are reported separately; neither defines dominance.',
        ])
    records = []
    for (ds, rd), means in ref.items():
        records.append(dict(source='F04c', arm='M', dataset=ds, reader=rd, n=DATASETS[ds][0],
                            decision='threshold_0.50', **dict(zip(METRICS, means)),
                            **{'d_'+m:0. for m in METRICS}, dominates_domain=False, dominates_both=False))
    for source, expected, alias, files, macro in tables():
        for path in files + ([macro] if macro else []):
            diagnostics['upstream_sha256'][path.relative_to(THESIS).as_posix()] = fingerprint(path)
        entries = defaultdict(dict)
        for path in files:
            for r in rows(path):
                item = key(r)
                ident = (r['image_id'],r['subject'])
                require(ident not in entries[item], f'Duplicate archive {source}, {item}, {ident}')
                entries[item][ident] = vector(r)
        arms = sorted({arm for _, _, arm in entries})
        readers = (1,) if source=='main' else (1,2)
        expected_keys = {(ds,rd,a) for ds in DATASETS for rd in readers for a in arms}
        require(len(arms)==expected and set(entries)==expected_keys, f'{source} layout')
        archived = {}
        if macro:
            for r in rows(macro):
                require(key(r) not in archived, f'Duplicate {source} summary')
                archived[key(r)] = vector(r)
            require(set(archived)==expected_keys, f'Missing rows in {source} summary')
        anchor_max = macro_max = 0.
        checks = 0
        for arm in arms:
            for rd in readers:
                results = []
                for ds in DATASETS:
                    images = entries[ds,rd,arm]
                    require(images.keys()==reference[ds,rd].keys(), f'Unpaired {source} {ds} {rd} {arm}')
                    mean = subject_average(images)
                    delta = mean - ref[ds,rd]
                    if arm == alias:
                        for ident, data in images.items():
                            err = np.max(np.abs(data-reference[ds,rd][ident]))
                            anchor_max = max(anchor_max, float(err))
                            checks += len(METRICS)
                    if macro:
                        macro_max = max(macro_max, float(np.abs(archived[ds,rd,arm]-mean).max()))
                    dominates = bool(np.all(delta[:3]>=-TOL) and np.any(delta[:3]>TOL))
                    results.append(dict(source=source,arm=arm,dataset=ds,reader=rd,n=DATASETS[ds][0],
                                        decision=decision_label(source,arm), **dict(zip(METRICS,mean)),
                                        **{'d_'+m:d for m,d in zip(METRICS,delta)}, dominates_domain=dominates))
                differences = [r['d_'+m] for r in results for m in METRICS[:3]]
                both = min(differences)>=-TOL and max(differences)>TOL
                for row in results:
                    row['dominates_both'] = bool(both)
                    records.append(row)
        require(anchor_max<=TOL and macro_max<=TOL, f'Unexpected historical discrepancy: {source}')
        diagnostics['by_table'][source] = dict(
            methods=len(arms), readers=readers, M_alias=alias, image_metric_checks=checks,
            max_M_error=anchor_max if alias else None,
            macro_checks=len(archived)*len(METRICS), max_macro_error=macro_max if macro else None)

    result = folder/'comparison.csv'
    with result.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        for r in records:
            writer.writerow({k:(f'{v:.12f}' if isinstance(v, (np.floating, float)) else v) for k,v in r.items()})
    diagnostics['table_sha256'] = fingerprint(result)
    diagnostics['rows'] = len(records)
    diagnostics['common_dominators'] = {str(rd):sorted({r['source']+'/'+r['arm'] for r in records
                                                      if r['reader']==rd and r['dominates_both']})
                                        for rd in (1,2)}
    diagnostics['domain_dominators'] = {str(rd):{ds:[r['source']+'/'+r['arm'] for r in records
                                                    if r['reader']==rd and r['dataset']==ds and r['dominates_domain']]
                                               for ds in DATASETS} for rd in (1,2)}
    (folder/'audit.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                                    encoding='utf-8')
    print('Rows',len(records),'common dominators by reader',diagnostics['common_dominators'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores',type=Path,default=HERE/'.cache/scores.csv')
    parser.add_argument('--out',type=Path,default=HERE/'history')
    args = parser.parse_args()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='history_') as tmp:
        data = Path(tmp)/'audit'
        data.mkdir()
        compare(args.scores,data)
        data.rename(output)
