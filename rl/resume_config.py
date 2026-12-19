"""Pure resume-config resolution and preflight for rl/train.py.

Fresh runs save their real config to ``<run_dir>/config.yaml``; on
resume that saved recipe must win over the fresh-run default, so a
resumed pluto/campaign run keeps its league mix, reward weights,
arena/loadout, LR schedule, and eval bots. An explicit ``--config``
(scripts/campaign.sh always passes one) still wins over both.

Stdlib only, no env/bridge work: safe to unit-test without spawning
anything, and safe to run in ``main()`` before ``make_vec_env``.
"""
from __future__ import annotations

import os

DEFAULT_CONFIG = "configs/ppo_1v1.yaml"


def resolve_config_path(explicit: str | None,
                        resume_dir: str | None) -> tuple[str, str]:
    """Return ``(config_path, source)`` for a training invocation.

    Resolution order: explicit ``--config`` > ``<resume>/config.yaml``
    (when resuming and that file exists) > ``configs/ppo_1v1.yaml``.
    ``source`` is ``"explicit"``, ``"saved run config"``, or
    ``"default"``; callers print it and warn when a resume lands on
    ``"default"`` (the resumed run saved no config to reuse).
    """
    if explicit:
        return os.fspath(explicit), "explicit"
    if resume_dir:
        saved = os.path.join(os.fspath(resume_dir), "config.yaml")
        if os.path.isfile(saved):
            return saved, "saved run config"
    return DEFAULT_CONFIG, "default"


def validate_resume_dir(resume_dir: str | None) -> str | None:
    """Return an actionable error if ``resume_dir`` cannot be resumed.

    ``None`` means OK (including "not resuming"). Only ``model.zip``
    is required: it is what ``ModelCls.load`` reads, and checking it
    here fails fast instead of after worker envs/bridges spawn.
    """
    if not resume_dir:
        return None
    resume_dir = os.fspath(resume_dir)
    model_path = os.path.join(resume_dir, "model.zip")
    if not os.path.isfile(model_path):
        return (f"--resume {resume_dir}: missing {model_path} "
                f"(check that {resume_dir} is a run dir containing a "
                f"saved model.zip)")
    return None
