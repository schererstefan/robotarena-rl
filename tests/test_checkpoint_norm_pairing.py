"""Pure tests for checkpoint / VecNormalize pairing and atomic export.

Scope: ``rl/checkpoint.py`` pairing (the fix for best_roster silently
getting the final model's generic ``vecnormalize.pkl``), the
fail-fast guards in ``rl/export_ts.py`` / ``rl/evaluate.py``, and the
verified atomic publish helper. No PPO, no Node, no network: tmp_path
files only. Importing ``rl.export_ts`` / ``rl.evaluate`` pulls in
torch/stable-baselines3 at module level (expected, as in
tests/test_export_evaluate_pure.py), but nothing here loads a model:
the fail-fast tests rely on resolution raising before ``PPO.load``.
"""

import datetime
import json
import sys

import pytest

from rl.checkpoint import paired_vecnormalize_path, resolve_vecnormalize
from rl.evaluate import evaluate
from rl.export_ts import (
    build_provenance, load_norm, resolve_default_strat, write_verified_export,
)


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _weights(provenance=None):
    weights = {
        "obs_dim": 2,
        "action_dims": [1],
        "activation": "tanh",
        "layers": [{"W": [[1.0, 0.0]], "b": [0.0]}],
    }
    if provenance is not None:
        weights["provenance"] = provenance
    return weights


# -- pairing: paired file wins ------------------------------------------------


def test_best_roster_pairs_even_when_generic_also_exists(tmp_path):
    paired = _touch(tmp_path / "best_roster_vecnormalize.pkl")
    _touch(tmp_path / "vecnormalize.pkl")
    got = resolve_vecnormalize(str(tmp_path / "best_roster.zip"))
    assert got == str(paired)


def test_model_pairs_with_generic(tmp_path):
    generic = _touch(tmp_path / "vecnormalize.pkl")
    got = resolve_vecnormalize(str(tmp_path / "model.zip"))
    assert got == str(generic)


def test_anchor_model_pairs_with_anchor_vecnormalize(tmp_path):
    paired = _touch(tmp_path / "anchor_vecnormalize.pkl")
    _touch(tmp_path / "vecnormalize.pkl")
    got = resolve_vecnormalize(str(tmp_path / "anchor_model.zip"))
    assert got == str(paired)


def test_unknown_stem_pairs_by_stem_convention(tmp_path):
    paired = _touch(tmp_path / "champion_vecnormalize.pkl")
    _touch(tmp_path / "vecnormalize.pkl")
    got = resolve_vecnormalize(str(tmp_path / "champion.zip"))
    assert got == str(paired)


@pytest.mark.parametrize("model_name,paired_name", [
    ("best_roster", "best_roster_vecnormalize.pkl"),
    ("model", "vecnormalize.pkl"),
    ("anchor_model", "anchor_vecnormalize.pkl"),
])
def test_model_path_without_zip_suffix_pairs_the_same(tmp_path, model_name,
                                                      paired_name):
    paired = _touch(tmp_path / paired_name)
    got = resolve_vecnormalize(str(tmp_path / model_name))
    assert got == str(paired)


def test_paired_path_helper_names(tmp_path):
    assert paired_vecnormalize_path(str(tmp_path / "model.zip")) == \
        str(tmp_path / "vecnormalize.pkl")
    assert paired_vecnormalize_path(str(tmp_path / "anchor_model.zip")) == \
        str(tmp_path / "anchor_vecnormalize.pkl")
    assert paired_vecnormalize_path(str(tmp_path / "champion.zip")) == \
        str(tmp_path / "champion_vecnormalize.pkl")


def test_bare_model_filename_pairs_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _touch(tmp_path / "best_roster_vecnormalize.pkl")
    assert resolve_vecnormalize("best_roster.zip") == \
        "best_roster_vecnormalize.pkl"


# -- explicit override ---------------------------------------------------------


def test_explicit_override_wins_over_pairing(tmp_path):
    _touch(tmp_path / "best_roster_vecnormalize.pkl")
    explicit = _touch(tmp_path / "vecnormalize.pkl")
    got = resolve_vecnormalize(str(tmp_path / "best_roster.zip"),
                                explicit=str(explicit))
    assert got == str(explicit)


def test_explicit_missing_raises(tmp_path):
    missing = tmp_path / "nope.pkl"
    with pytest.raises(FileNotFoundError, match="nope.pkl"):
        resolve_vecnormalize(str(tmp_path / "model.zip"),
                             explicit=str(missing))


def test_explicit_missing_raises_even_with_allow_missing(tmp_path):
    # allow_missing only covers the no-norm-found case; it never turns
    # an explicit path the caller asked for into a silent raw run.
    missing = tmp_path / "nope.pkl"
    with pytest.raises(FileNotFoundError, match="nope.pkl"):
        resolve_vecnormalize(str(tmp_path / "model.zip"),
                             explicit=str(missing), allow_missing=True)


# -- mismatched generic / missing norm ----------------------------------------


def test_best_roster_with_only_generic_raises_naming_paired(tmp_path):
    _touch(tmp_path / "vecnormalize.pkl")
    with pytest.raises(FileNotFoundError) as excinfo:
        resolve_vecnormalize(str(tmp_path / "best_roster.zip"))
    msg = str(excinfo.value)
    assert "best_roster_vecnormalize.pkl" in msg
    assert "model.zip" in msg
    assert "--vecnormalize" in msg


def test_anchor_model_with_only_generic_raises_naming_paired(tmp_path):
    _touch(tmp_path / "vecnormalize.pkl")
    with pytest.raises(FileNotFoundError, match="anchor_vecnormalize.pkl"):
        resolve_vecnormalize(str(tmp_path / "anchor_model.zip"))


def test_generic_only_for_non_model_stem_raises_even_with_allow_missing(tmp_path):
    # The generic file is a plausible-but-wrong norm, not "no norm
    # found": overriding it takes an explicit --vecnormalize.
    _touch(tmp_path / "vecnormalize.pkl")
    with pytest.raises(FileNotFoundError,
                       match="best_roster_vecnormalize.pkl"):
        resolve_vecnormalize(str(tmp_path / "best_roster.zip"),
                             allow_missing=True)


@pytest.mark.parametrize("model_name", ["model.zip", "best_roster.zip"])
def test_missing_norm_raises_by_default(tmp_path, model_name):
    with pytest.raises(FileNotFoundError):
        resolve_vecnormalize(str(tmp_path / model_name))


@pytest.mark.parametrize("model_name", ["model.zip", "best_roster.zip"])
def test_missing_norm_allow_missing_returns_none(tmp_path, model_name):
    assert resolve_vecnormalize(str(tmp_path / model_name),
                                 allow_missing=True) is None


# -- load_norm / evaluate guards ------------------------------------------------


def test_load_norm_none_returns_none():
    assert load_norm(None) is None


def test_load_norm_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.pkl"):
        load_norm(str(tmp_path / "nope.pkl"))


def test_evaluate_missing_vecnorm_raises_before_model_load(tmp_path):
    # The model path does not exist either: getting FileNotFoundError
    # about the norm (not an SB3 load error) proves the guard runs
    # before PPO.load and never silently evaluates raw.
    with pytest.raises(FileNotFoundError, match="nope.pkl"):
        evaluate(str(tmp_path / "model.zip"), str(tmp_path / "nope.pkl"),
                 ["wanderer"], 1, "open", {})


# -- bandit fail-fast ------------------------------------------------------------


def test_resolve_default_strat_no_bandit_is_arm_zero():
    assert resolve_default_strat(None) == 0


def test_resolve_default_strat_missing_bandit_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="strategy_bandit.json"):
        resolve_default_strat(str(tmp_path / "strategy_bandit.json"))


def test_resolve_default_strat_reads_overall_best_arm(tmp_path):
    doc = {
        "seq": 1,
        "strategies": ["rush", "kite", "greedy", "control"],
        "ucb_c": 1.0,
        "opponents": {
            "wanderer": {
                "rush": {"wins": 1, "losses": 0},
                "kite": {"wins": 5, "losses": 0},
                "greedy": {"wins": 0, "losses": 3},
                "control": {"wins": 0, "losses": 0},
            }
        },
    }
    path = tmp_path / "strategy_bandit.json"
    path.write_text(json.dumps(doc))
    assert resolve_default_strat(str(path)) == 1


# -- CLI mains fail fast before model load ---------------------------------------


def test_export_main_missing_bandit_fails_before_model_load(tmp_path,
                                                            monkeypatch):
    import rl.export_ts as export_ts
    monkeypatch.setattr(sys, "argv", [
        "export_ts", "--model", str(tmp_path / "model.zip"),
        "--out", str(tmp_path / "out" / "rl_bot"),
        "--bandit", str(tmp_path / "strategy_bandit.json"),
    ])
    with pytest.raises(FileNotFoundError, match="strategy_bandit.json"):
        export_ts.main()
    assert not (tmp_path / "out").exists()


def test_export_main_generic_only_for_best_roster_fails_fast(tmp_path,
                                                             monkeypatch):
    import rl.export_ts as export_ts
    _touch(tmp_path / "vecnormalize.pkl")
    monkeypatch.setattr(sys, "argv", [
        "export_ts", "--model", str(tmp_path / "best_roster.zip"),
        "--out", str(tmp_path / "out" / "rl_bot"),
    ])
    with pytest.raises(FileNotFoundError,
                       match="best_roster_vecnormalize.pkl"):
        export_ts.main()
    assert not (tmp_path / "out").exists()


def test_evaluate_main_missing_norm_fails_fast(tmp_path, monkeypatch):
    import rl.evaluate as evaluate_mod
    monkeypatch.setattr(sys, "argv", [
        "evaluate", "--model", str(tmp_path / "model.zip"),
    ])
    with pytest.raises(FileNotFoundError, match="vecnormalize.pkl"):
        evaluate_mod.main()


# -- provenance -------------------------------------------------------------------


def test_build_provenance_fields():
    prov = build_provenance("runs/x/best_roster.zip",
                            "runs/x/best_roster_vecnormalize.pkl",
                            "runs/x/strategy_bandit.json", 2)
    assert prov["model"] == "runs/x/best_roster.zip"
    assert prov["vecnormalize"] == "runs/x/best_roster_vecnormalize.pkl"
    assert prov["bandit"] == "runs/x/strategy_bandit.json"
    assert prov["default_strategy_arm"] == 2
    ts = datetime.datetime.fromisoformat(prov["exported_at"])
    assert ts.tzinfo is not None


def test_build_provenance_allow_missing_records_null_norm():
    prov = build_provenance("runs/x/model.zip", None, None, 0)
    assert prov["vecnormalize"] is None
    assert prov["bandit"] is None
    assert prov["default_strategy_arm"] == 0


# -- atomic verified export ---------------------------------------------------------


def _failing_verify(_tmp_path_arg):
    raise AssertionError("verify failed")


def test_failed_verify_leaves_no_final_weights_or_robot(tmp_path):
    out = str(tmp_path / "rl_bot")
    with pytest.raises(AssertionError, match="verify failed"):
        write_verified_export(_weights(), out, _failing_verify,
                              robot_src="// robot\n")
    assert not (tmp_path / "rl_bot_weights.json").exists()
    assert not (tmp_path / "rl_bot.ts").exists()
    # No temp litter either.
    assert list(tmp_path.iterdir()) == []


def test_failed_verify_preserves_preexisting_final_files(tmp_path):
    weights_path = tmp_path / "rl_bot_weights.json"
    robot_path = tmp_path / "rl_bot.ts"
    weights_path.write_text('{"old": true}')
    robot_path.write_text("// old robot\n")
    with pytest.raises(AssertionError, match="verify failed"):
        write_verified_export(_weights(), str(tmp_path / "rl_bot"),
                              _failing_verify, robot_src="// new\n")
    assert weights_path.read_text() == '{"old": true}'
    assert robot_path.read_text() == "// old robot\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "rl_bot.ts", "rl_bot_weights.json"]


def test_successful_verify_publishes_weights_robot_and_provenance(tmp_path):
    prov = build_provenance("runs/x/best_roster.zip",
                            "runs/x/best_roster_vecnormalize.pkl", None, 0)
    seen = {}

    def verify_fn(tmp_weights_path):
        # Verify runs against a temp file in the same directory as
        # the final weights file, and the temp already holds the
        # final JSON content.
        import os
        seen["path"] = tmp_weights_path
        seen["dir"] = os.path.dirname(tmp_weights_path)
        with open(tmp_weights_path) as f:
            seen["data"] = json.load(f)

    out = str(tmp_path / "nested" / "rl_bot")  # parent does not exist yet
    weights_path, robot_path = write_verified_export(
        _weights(provenance=prov), out, verify_fn, robot_src="// robot\n")

    assert seen["dir"] == str(tmp_path / "nested")
    assert seen["path"] != weights_path
    assert seen["data"]["provenance"] == prov

    with open(weights_path) as f:
        saved = json.load(f)
    assert saved["provenance"] == prov
    assert saved["obs_dim"] == 2
    assert robot_path is not None
    with open(robot_path) as f:
        assert f.read() == "// robot\n"
    # Temps were replaced, not left behind.
    assert sorted(p.name for p in (tmp_path / "nested").iterdir()) == [
        "rl_bot.ts", "rl_bot_weights.json"]


def test_successful_verify_temp_is_in_final_directory(tmp_path):
    import os
    seen = {}

    def verify_fn(tmp_weights_path):
        seen["dir"] = os.path.dirname(tmp_weights_path)

    weights_path, robot_path = write_verified_export(
        _weights(), str(tmp_path / "rl_bot"), verify_fn)
    assert seen["dir"] == str(tmp_path)
    assert robot_path is None
    assert (tmp_path / "rl_bot_weights.json").exists()


def test_write_verified_export_bare_filename_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    weights_path, _ = write_verified_export(
        _weights(), "rl_bot", lambda _p: None)
    assert weights_path == "rl_bot_weights.json"
    assert (tmp_path / "rl_bot_weights.json").exists()
    assert list(tmp_path.iterdir()) == [tmp_path / "rl_bot_weights.json"]
