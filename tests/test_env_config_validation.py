"""Env/train config fail-fast validation tests (no Node bridge, no run).

Scope: the silent-misconfiguration guards that must fire before any
bridge spawn or file check:

- ``RobotArenaEnv`` rejects a typo'd ``bandit_mode`` ("bets" would
  otherwise silently fall through to UCB), an unknown
  ``reward_weights`` key (silently ignored by the merge, training on
  defaults), and a non-finite reward value (NaN/inf) for a known key.
  Each is driven with a nonexistent ``bridge_path``, so a
  ``ValueError`` (not ``FileNotFoundError``) proves validation
  precedes the bridge existence check; the valid-config control with
  the same path must reach the bridge check and raise
  ``FileNotFoundError``.
- ``rl.train._validate_lr_schedule`` passes "linear"/"constant"
  through and rejects typos ("linar"/"cosine") that would otherwise
  silently mean constant LR.

Importing ``rl.train`` pulls torch/SB3, as already precedented by
tests/test_rollback_pure.py.
"""

import math

import pytest

from rl.env import RobotArenaEnv
from rl.train import _validate_lr_schedule

MISSING_BRIDGE = "/nonexistent/bridge.mjs"


def test_bandit_mode_typo_raises_valueerror_before_bridge_check():
    with pytest.raises(ValueError, match="bets") as excinfo:
        RobotArenaEnv(bridge_path=MISSING_BRIDGE, bandit_mode="bets")
    assert "ucb" in str(excinfo.value)
    assert "best" in str(excinfo.value)
    assert "fixed" in str(excinfo.value)


def test_unknown_reward_key_raises_valueerror_before_bridge_check():
    with pytest.raises(ValueError, match="dodg") as excinfo:
        RobotArenaEnv(bridge_path=MISSING_BRIDGE,
                      reward_weights={"dodg": 1.0})
    assert "dodg" in str(excinfo.value)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_reward_value_raises_valueerror_before_bridge_check(bad_value):
    with pytest.raises(ValueError, match="dodge") as excinfo:
        RobotArenaEnv(bridge_path=MISSING_BRIDGE,
                      reward_weights={"dodge": bad_value})
    assert math.isnan(bad_value) or math.isinf(bad_value)
    msg = str(excinfo.value)
    assert "dodge" in msg
    assert repr(bad_value) in msg


def test_bool_reward_value_raises_valueerror_before_bridge_check():
    with pytest.raises(ValueError, match="pickup"):
        RobotArenaEnv(bridge_path=MISSING_BRIDGE,
                      reward_weights={"pickup": True})


def test_valid_config_reaches_bridge_check():
    # Validation passes, so construction proceeds to the bridge-path
    # existence check and fails there (the bridge is nonexistent).
    with pytest.raises(FileNotFoundError, match="bridge"):
        RobotArenaEnv(bridge_path=MISSING_BRIDGE, bandit_mode="best",
                      reward_weights={"dodge": 0.005})


def test_empty_reward_weights_reaches_bridge_check():
    with pytest.raises(FileNotFoundError):
        RobotArenaEnv(bridge_path=MISSING_BRIDGE, reward_weights={})


@pytest.mark.parametrize("good", ["linear", "constant"])
def test_validate_lr_schedule_passthrough(good):
    assert _validate_lr_schedule(good) == good


@pytest.mark.parametrize("bad", ["linar", "cosine"])
def test_validate_lr_schedule_typo_raises_valueerror(bad):
    with pytest.raises(ValueError, match=bad) as excinfo:
        _validate_lr_schedule(bad)
    assert "linear" in str(excinfo.value)
    assert "constant" in str(excinfo.value)
