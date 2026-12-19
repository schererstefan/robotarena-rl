"""Pure resume-config resolution + preflight tests (no envs/bridges).

Scope: ``rl.train`` used to default ``--config`` to
``configs/ppo_1v1.yaml``, so resuming a run without ``--config``
silently trained with that recipe instead of the run's own saved
``config.yaml``. The fix resolves the config as: explicit ``--config``
> ``<resume>/config.yaml`` > ``configs/ppo_1v1.yaml``, and fails fast
when ``<resume>/model.zip`` is missing (previously only discovered at
``ModelCls.load``, after worker envs/bridges had spawned).

The helpers live in ``rl/resume_config.py`` (stdlib only) and are
loaded here by file path -- mirroring tests/test_configs.py -- so
importing them never pulls the ``rl`` package (``rl/__init__`` ->
``rl.env`` -> gymnasium/numpy, and ``rl.train`` -> torch/SB3).
Nothing here spawns an env or a bridge.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_resume_config():
    path = Path(__file__).resolve().parents[1] / "rl" / "resume_config.py"
    spec = importlib.util.spec_from_file_location("rl_resume_config", path)
    assert spec is not None and spec.loader is not None, (
        f"could not load rl/resume_config.py from {path}"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rc = _load_resume_config()


def test_explicit_wins_over_saved_resume_config(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text("run_name: saved\n")
    path, source = rc.resolve_config_path("configs/ppo_continue.yaml",
                                          str(run))
    assert path == "configs/ppo_continue.yaml"
    assert source == "explicit"


def test_explicit_without_resume():
    path, source = rc.resolve_config_path("configs/ppo_continue.yaml", None)
    assert path == "configs/ppo_continue.yaml"
    assert source == "explicit"


def test_saved_resume_config_used_when_no_explicit(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    saved = run / "config.yaml"
    saved.write_text("run_name: saved\n")
    path, source = rc.resolve_config_path(None, str(run))
    assert path == str(saved)
    assert source == "saved run config"


def test_fresh_run_defaults_to_ppo_1v1():
    path, source = rc.resolve_config_path(None, None)
    assert path == "configs/ppo_1v1.yaml"
    assert source == "default"


def test_resume_without_saved_config_falls_back_to_default(tmp_path):
    # main() prints its loud WARNING exactly when a resume resolves to
    # source "default": this is that case (run dir exists, no config).
    run = tmp_path / "run"
    run.mkdir()
    path, source = rc.resolve_config_path(None, str(run))
    assert path == "configs/ppo_1v1.yaml"
    assert source == "default"


def test_missing_resume_dir_falls_back_to_default(tmp_path):
    path, source = rc.resolve_config_path(None, str(tmp_path / "nope"))
    assert path == "configs/ppo_1v1.yaml"
    assert source == "default"


def test_config_yaml_directory_is_not_a_saved_config(tmp_path):
    run = tmp_path / "run"
    (run / "config.yaml").mkdir(parents=True)
    path, source = rc.resolve_config_path(None, str(run))
    assert path == "configs/ppo_1v1.yaml"
    assert source == "default"


def test_validate_missing_model_zip_names_missing_path(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    error = rc.validate_resume_dir(str(run))
    assert error is not None
    assert str(run / "model.zip") in error


def test_validate_missing_dir_is_an_error(tmp_path):
    error = rc.validate_resume_dir(str(tmp_path / "nope"))
    assert error is not None
    assert str(tmp_path / "nope" / "model.zip") in error


def test_validate_ok_when_model_zip_present(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "model.zip").write_bytes(b"fake")
    assert rc.validate_resume_dir(str(run)) is None


def test_validate_no_resume_is_ok():
    assert rc.validate_resume_dir(None) is None
