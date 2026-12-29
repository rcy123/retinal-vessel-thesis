"""Subject-paired effect summaries for the frozen F04 screen."""

from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from udgw.stats import holm_adjust


DATASETS = {"CHASEDB1": (14, 2), "STARE": (20, 1)}
PRIMARY_METRICS = ("thin_dice", "f1", "cl_dice")
PRIMARY_REFS = ("tied", "M")
GROUP = ("dataset", "reader", "family", "mode", "candidate", "ref")


def subject_rows(rows, group_fields, fields):
    groups = defaultdict(lambda: defaultdict(list))
    for record in rows:
        key = tuple(record[name] for name in group_fields)
        groups[key][record["subject"]].append([record[name] for name in fields])

    for key, subjects in groups.items():
        n, eyes = DATASETS[key[0]]
        if len(subjects) != n or any(len(values) != eyes for values in subjects.values()):
            raise ValueError(f"Incorrect subject or image counts for {key}")
        labels = dict(zip(group_fields, key))
        ids = sorted(subjects)
        values = np.array([np.mean(subjects[i], axis=0) for i in ids])
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite subject scores for {key}")
        yield labels, ids, values


def macro_scores(scores, fields):
    return [
        dict(**labels, **dict(zip(fields, values.mean(axis=0))))
        for labels, _, values in subject_rows(scores, ("dataset", "reader", "arm"), fields)
    ]


def infer(differences, fields):
    subjects, paired = [], []
    for labels, ids, values in subject_rows(differences, GROUP, fields):
        n = len(ids)
        subjects.extend(
            dict(**labels, subject=sid, **dict(zip(fields, row)))
            for sid, row in zip(ids, values)
        )
        picks = np.random.default_rng(0).integers(0, n, size=(5000, n))
        lows, highs = np.percentile(values[picks].mean(axis=1), [2.5, 97.5], axis=0)
        means = values.mean(axis=0)
        is_primary = labels["family"] == "primary" and labels["reader"] == 1 and labels["mode"] == "fixed"
        for j, metric in enumerate(fields):
            delta = values[:, j]
            p = ""
            if is_primary and metric in PRIMARY_METRICS:
                nonzero = delta[delta != 0]
                p = float(wilcoxon(nonzero, alternative="two-sided", method="auto").pvalue) if nonzero.size else 1.0
            paired.append(dict(
                **labels, metric=metric, n=n, mean=means[j], lo=lows[j], hi=highs[j],
                positive=int(np.count_nonzero(delta > 0)), negative=int(np.count_nonzero(delta < 0)),
                tied=int(np.count_nonzero(delta == 0)), p=p, p_holm="",
            ))

    primary = [row for row in paired if row["p"] != ""]
    expected = {(ds, ref, metric) for ds in DATASETS for ref in PRIMARY_REFS for metric in PRIMARY_METRICS}
    if len(primary) != len(expected) or {(r["dataset"], r["ref"], r["metric"]) for r in primary} != expected:
        raise ValueError("F04 requires one Holm family of exactly twelve primary tests")
    for row, adjusted in zip(primary, holm_adjust([r["p"] for r in primary])):
        row["p_holm"] = adjusted
    return subjects, paired, primary


def gate(primary):
    checks = []
    for row in primary:
        strict = row["metric"] == "thin_dice"
        passed = row["mean"] > 0 if strict else row["mean"] >= 0
        checks.append(dict(
            dataset=row["dataset"], ref=row["ref"], metric=row["metric"],
            mean=float(row["mean"]), criterion="> 0" if strict else ">= 0", passed=bool(passed),
        ))
    return {"passed": all(row["passed"] for row in checks), "checks": checks}
