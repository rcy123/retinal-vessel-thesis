import json

import pytest

from udgw.config import ConfigError, RunConfig, load_config


def test_default_config_roundtrip_and_hash():
    cfg = RunConfig()
    cfg.validate()
    again = RunConfig.from_dict(cfg.to_dict())
    assert again.config_hash() == cfg.config_hash()
    changed = RunConfig.from_dict(cfg.to_dict())
    changed.seed += 1
    assert changed.config_hash() != cfg.config_hash()


def test_unknown_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"name": "x", "typo_field": 1})


def test_unknown_nested_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"train": {"epochs": 3, "batchsize": 8}})


def test_validation_rejects_bad_values():
    bad = RunConfig.from_dict({"train": {"patches_per_epoch": 10, "batch_size": 4, "grad_accum": 2}})
    with pytest.raises(ConfigError, match="divisible"):
        bad.validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"select": {"threshold": 1.5}}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"dataset": "LISA"}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"split": {"val_fraction": 0.0}}).validate()


def test_load_config_from_file(tmp_path):
    cfg = RunConfig(name="from_file")
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = load_config(path)
    assert loaded == cfg
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing)


def test_load_config_bad_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)


def test_config_factory_is_valid(config_factory):
    cfg = RunConfig.from_dict(config_factory())
    cfg.validate()
    assert json.dumps(cfg.to_dict())[:1] == "{"


def test_fold_config_validation():
    RunConfig.from_dict({"split": {"n_folds": 5, "fold": 4}}).validate()
    with pytest.raises(ConfigError, match="n_folds must be >= 1"):
        RunConfig.from_dict({"split": {"n_folds": 0}}).validate()
    with pytest.raises(ConfigError, match="fold must be in"):
        RunConfig.from_dict({"split": {"n_folds": 5, "fold": 5}}).validate()
    with pytest.raises(ConfigError, match="fold must be in"):
        RunConfig.from_dict({"split": {"n_folds": 1, "fold": 1}}).validate()


def test_fold_runs_get_separate_directories():
    plain = RunConfig.from_dict({"name": "exp", "output_dir": "runs"})
    assert plain.resolve_run_dir().as_posix() == "runs/exp"
    for k in range(3):
        cfg = RunConfig.from_dict({"name": "exp", "output_dir": "runs",
                                   "split": {"n_folds": 3, "fold": k}})
        assert cfg.resolve_run_dir().as_posix() == f"runs/exp/fold_{k}"
    # a fold change is a semantic change and must alter the config hash
    a = RunConfig.from_dict({"split": {"n_folds": 3, "fold": 0}})
    b = RunConfig.from_dict({"split": {"n_folds": 3, "fold": 1}})
    assert a.config_hash() != b.config_hash()
