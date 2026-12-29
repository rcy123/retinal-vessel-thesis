import pytest

from udgw.protocol import (
    BlindReuseError, EvaluationLedger, ProtocolError, RoleRegistry, Sample, Split,
    SplitError, fold_splits, make_split, validate_split,
)


def _fake_samples(n=10):
    return [Sample(id=f"img{i:02d}", subject=f"sub{i // 2:02d}", image="a", mask="b") for i in range(n)]


def _fake_images(n=6):
    """One image per subject, so strategy='image' is legal."""
    return [Sample(id=f"img{i:02d}", subject=f"img{i:02d}", image="a", mask="b") for i in range(n)]


def _chase_samples():
    """CHASEDB1-like: subjects 01-10 own a left and a right eye; 11-14 are official test."""
    samples = [Sample(id=f"Image_{i:02d}{eye}", subject=f"{i:02d}", image="a", mask="b", fov="c")
               for i in range(1, 15) for eye in ("L", "R")]
    official = [s.id for s in samples if s.subject in ("11", "12", "13", "14")]
    return samples, official


def test_make_split_is_deterministic_and_disjoint():
    samples = _fake_samples(10)
    official = ["img90", "img91"]
    samples += [Sample(id=i, subject=i, image="a", mask="b") for i in official]
    a = make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=7)
    b = make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=7)
    assert a.to_dict() == b.to_dict()
    assert a.hash() == b.hash()
    validate_split(a, samples)
    assert set(a.test_ids) == set(official)
    assert set(a.train_ids) & set(a.val_ids) == set()
    assert len(a.val_ids) == 2  # 5 subjects * 0.2 -> 1 subject -> 2 eye images
    hashes = {
        make_split("DRIVE", samples, official, strategy="subject", val_fraction=0.2, split_seed=s).hash()
        for s in range(8)
    }
    assert len(hashes) > 1


def test_subject_strategy_keeps_eyes_together():
    samples = [Sample(id=f"Image_{i:02d}{eye}", subject=f"{i:02d}", image="a", mask="b")
               for i in range(1, 7) for eye in ("L", "R")]
    official = ["Image_11L", "Image_11R"]
    samples += [Sample(id=i, subject="11", image="a", mask="b") for i in official]
    split = make_split("CHASEDB1", samples, official, strategy="subject", val_fraction=0.5, split_seed=3)
    validate_split(split, samples)
    val_subjects = {s.subject for s in samples if s.id in set(split.val_ids)}
    train_subjects = {s.subject for s in samples if s.id in set(split.train_ids)}
    assert val_subjects & train_subjects == set()

    # a split that puts one eye of a subject in validation and the other in train leaks:
    # craft it explicitly (the maker itself keeps subjects whole)
    subj = sorted(train_subjects)[0]
    moved = next(s.id for s in samples if s.subject == subj)
    leaky = Split.from_dict({
        **split.to_dict(),
        "train_ids": [i for i in split.train_ids if i != moved],
        "val_ids": split.val_ids + [moved],
    })
    with pytest.raises(SplitError, match="subject leakage"):
        validate_split(leaky, samples)


def test_image_strategy_rejected_when_subjects_own_several_images():
    """CHASEDB1 must not be splittable by image: 58/59 seeds used to leak an eye."""
    samples, official = _chase_samples()
    for seed in range(1, 60):
        with pytest.raises(SplitError, match="strategy='image'"):
            make_split("CHASEDB1", samples, official, strategy="image",
                       val_fraction=0.2, split_seed=seed)


def test_subject_strategy_keeps_chase_eyes_together_for_every_seed():
    samples, official = _chase_samples()
    by_id = {s.id: s for s in samples}
    for seed in range(1, 60):
        split = make_split("CHASEDB1", samples, official, strategy="subject",
                           val_fraction=0.2, split_seed=seed)
        validate_split(split, samples)
        train_subj = {by_id[i].subject for i in split.train_ids}
        val_subj = {by_id[i].subject for i in split.val_ids}
        assert not train_subj & val_subj
        assert set(split.test_ids) == set(official)


def test_validate_split_catches_subject_leakage_under_image_strategy():
    """A hand-built leaky split must be refused even when it claims strategy='image'."""
    samples = _fake_samples(6)
    leaky = Split.from_dict({
        "dataset": "CHASEDB1", "strategy": "image", "split_seed": 1, "val_fraction": 0.34,
        "train_ids": ["img00", "img02", "img04"],
        "val_ids": ["img01", "img03"],
        "test_ids": ["img05"],
    })
    with pytest.raises(SplitError, match="subject leakage between train and validation"):
        validate_split(leaky, samples)


def test_image_strategy_allowed_when_each_subject_owns_one_image():
    samples = _fake_images(8)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.25, split_seed=3)
    validate_split(split, samples)
    assert len(split.val_ids) == 2


def test_validate_split_detects_overlap_and_missing_ids():
    samples = _fake_images(6)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.34, split_seed=1)
    validate_split(split, samples)
    leaky = Split.from_dict({**split.to_dict(), "val_ids": split.val_ids + [split.train_ids[0]]})
    with pytest.raises(SplitError, match="overlap"):
        validate_split(leaky, samples)
    missing = Split.from_dict({**split.to_dict(), "train_ids": split.train_ids[1:]})
    with pytest.raises(SplitError, match="does not cover"):
        validate_split(missing, samples)


def test_blind_only_dataset_has_empty_development_part():
    samples = _fake_samples(3)
    split = make_split("HRF", samples, [s.id for s in samples], strategy="subject", val_fraction=0.2, split_seed=1)
    assert split.train_ids == [] and split.val_ids == []
    assert sorted(split.test_ids) == sorted(s.id for s in samples)


def test_registry_roles_refuse_escalation():
    reg = RoleRegistry()
    assert reg.role("DRIVE") == "exploratory"
    assert reg.role("HRF") == "blind"
    assert reg.role("NEWDATASET") == "dev"
    assert reg.resolve_role("DRIVE", "test") == "exploratory"
    assert reg.resolve_role("DRIVE", "val") == "dev"
    with pytest.raises(ProtocolError):
        reg.resolve_role("DRIVE", "test", "blind")
    with pytest.raises(ProtocolError):
        reg.resolve_role("DRIVE", "test", "dev")
    with pytest.raises(ProtocolError):
        reg.resolve_role("HRF", "val")
    assert reg.resolve_role("HRF", "test") == "blind"
    with pytest.raises(ProtocolError):
        reg.resolve_role("HRF", "test", "dev")


def test_registry_roundtrip_file(tmp_path):
    path = tmp_path / "registry.json"
    RoleRegistry().save(path)
    loaded = RoleRegistry.load(path)
    assert loaded.role("STARE") == "exploratory"
    default = RoleRegistry.load(tmp_path / "missing.json")
    assert default.role("DRIVE") == "exploratory"


def test_ledger_records_and_blind_detection(tmp_path):
    ledger = EvaluationLedger(tmp_path / "ledger.jsonl")
    assert ledger.records() == []
    assert not ledger.has_blind("HRF")
    ledger.append({"kind": "evaluation", "dataset": "HRF", "role": "blind", "n": 45})
    ledger.append({"kind": "evaluation", "dataset": "DRIVE", "role": "exploratory"})
    assert ledger.has_blind("HRF")
    assert not ledger.has_blind("DRIVE")
    records = ledger.records()
    assert len(records) == 2
    assert all("timestamp" in r for r in records)
    assert issubclass(BlindReuseError, ProtocolError)


def test_split_from_dict_roundtrip():
    samples = _fake_images(5)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.4, split_seed=2)
    again = Split.from_dict(split.to_dict())
    assert again.to_dict() == split.to_dict()
    assert again.hash() == split.hash()


# ------------------------------------------------------- cross-validation / OOF
def test_folds_cover_development_pool_exactly_once():
    samples = _fake_images(20)
    official = [s.id for s in samples[16:]]
    dev = [s.id for s in samples[:16]]
    folds = fold_splits("DRIVE", samples, official, strategy="image", split_seed=3407, n_folds=4)
    assert len(folds) == 4
    held_out = []
    for k, split in enumerate(folds):
        validate_split(split, samples)
        assert split.fold == k and split.n_folds == 4
        assert set(split.test_ids) == set(official)
        assert set(split.train_ids) | set(split.val_ids) == set(dev)
        assert not set(split.train_ids) & set(split.val_ids)
        held_out.extend(split.val_ids)
    assert sorted(held_out) == sorted(dev)
    assert len(held_out) == len(set(held_out))
    assert len({s.hash() for s in folds}) == 4


def test_folds_keep_subjects_together():
    samples, official = _chase_samples()
    by_id = {s.id: s for s in samples}
    folds = fold_splits("CHASEDB1", samples, official, strategy="subject", split_seed=7, n_folds=5)
    seen = []
    for split in folds:
        validate_split(split, samples)
        subjects = {by_id[i].subject for i in split.val_ids}
        # every image of a held-out subject is held out together
        for subj in subjects:
            eyes = [s.id for s in samples if s.subject == subj and s.id not in official]
            assert set(eyes) <= set(split.val_ids)
        seen.extend(split.val_ids)
    dev = [s.id for s in samples if s.id not in set(official)]
    assert sorted(seen) == sorted(dev)


def test_folds_are_deterministic_and_seed_dependent():
    samples, official = _chase_samples()
    a = fold_splits("CHASEDB1", samples, official, strategy="subject", split_seed=7, n_folds=5)
    b = fold_splits("CHASEDB1", samples, official, strategy="subject", split_seed=7, n_folds=5)
    assert [s.to_dict() for s in a] == [s.to_dict() for s in b]
    c = fold_splits("CHASEDB1", samples, official, strategy="subject", split_seed=8, n_folds=5)
    assert [s.val_ids for s in a] != [s.val_ids for s in c]


def test_fold_arguments_are_validated():
    samples = _fake_images(10)
    with pytest.raises(SplitError, match="n_folds must be >= 1"):
        make_split("DRIVE", samples, [], strategy="image", n_folds=0)
    with pytest.raises(SplitError, match="fold must be in"):
        make_split("DRIVE", samples, [], strategy="image", n_folds=3, fold=3)
    with pytest.raises(SplitError, match="fold must be in"):
        make_split("DRIVE", samples, [], strategy="image", n_folds=3, fold=-1)
    with pytest.raises(SplitError, match="at least n_folds=6"):
        make_split("DRIVE", _fake_images(4), [], strategy="image", n_folds=6, fold=0)


def test_folds_refuse_blind_only_dataset():
    samples = _fake_images(3)
    with pytest.raises(SplitError, match="needs a development pool"):
        make_split("HRF", samples, [s.id for s in samples], strategy="image", n_folds=3, fold=0)


def test_plain_holdout_hash_is_unchanged_by_fold_support():
    """Splits written before cross-validation existed must keep their audit hash."""
    samples = _fake_images(8)
    split = make_split("DRIVE", samples, [], strategy="image", val_fraction=0.25, split_seed=3)
    doc = split.to_dict()
    assert "n_folds" not in doc and "fold" not in doc
    legacy = Split.from_dict({k: v for k, v in doc.items()})
    assert legacy.n_folds == 1 and legacy.fold == 0
    assert legacy.hash() == split.hash()


def test_fold_split_roundtrip_carries_fold_identity():
    samples = _fake_images(12)
    split = make_split("DRIVE", samples, [], strategy="image", n_folds=3, fold=1, split_seed=5)
    again = Split.from_dict(split.to_dict())
    assert again.n_folds == 3 and again.fold == 1
    assert again.hash() == split.hash()
