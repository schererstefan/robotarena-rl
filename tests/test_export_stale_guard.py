"""CI guard: no stale 124-dim artifact may live under export/.

The tracked ``export/rl_bot.ts`` + ``export/rl_bot_weights.json`` were
pre-pluto 124-dim exports (obs_dim 124, no frame-stack buffer, no
``setStrategyArm``, no leadError). Copying one into the game yields NaN
past index 123, silently. ``export/rl_bot*`` is a build output now
(gitignored, regenerated via ``python -m rl.export_ts`` from a current
516-dim checkpoint), so this test fails if anyone commits a stale
export again.

Contract: every file present under ``export/`` must match the live
policy (``rl.env.OBS_DIM`` == 516) and contain the frame-stack /
strategy-arm code a current ``rl/export_ts.py`` export emits. The test
PASSES when ``export/`` is absent or empty, and FAILS on a stale
124-dim file.

Scope: pure stdlib + ``rl.env`` constants; no bridge, no model, no
network. The synthetic stale/current fixtures below are minimal
hand-written strings, never copied from a real export file.
"""

import json
import re
from pathlib import Path

import pytest

from rl.env import OBS_DIM

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "export"

# Markers as they appear in a current rl/export_ts.py export:
#   const OBS_DIM = 516; // 516 = 4 stacked 128-dim frames + ...
#   const FRAME_DIM = 128; const FRAMES = 4;
#   export function setStrategyArm(...)
#   let frames: number[][] = [];
_OBS_DIM_RE = re.compile(r"OBS_DIM\s*=\s*(\d+)")


def _export_files(export_dir: Path) -> list:
    """Regular files under export/, ignoring dotfiles (housekeeping)."""
    if not export_dir.is_dir():
        return []
    return sorted(p for p in export_dir.iterdir()
                  if p.is_file() and not p.name.startswith("."))


def _check_ts(path: Path, text: str) -> None:
    m = _OBS_DIM_RE.search(text)
    assert m is not None, f"{path}: no OBS_DIM = <int> declaration"
    assert int(m.group(1)) == OBS_DIM, (
        f"{path}: OBS_DIM {m.group(1)} != live OBS_DIM {OBS_DIM} "
        f"(stale export — regenerate via `python -m rl.export_ts` "
        f"from a current 516-dim checkpoint)"
    )
    assert "setStrategyArm" in text, (
        f"{path}: missing setStrategyArm (strategy-arm code of a "
        f"current export)"
    )
    assert "FRAMES" in text and "frames" in text, (
        f"{path}: missing frame-stack buffer (FRAMES/frames) of a "
        f"current export"
    )


def _check_json(path: Path, data) -> None:
    assert isinstance(data, dict), f"{path}: not a JSON object"
    assert data.get("obs_dim") == OBS_DIM, (
        f"{path}: obs_dim {data.get('obs_dim')!r} != live OBS_DIM "
        f"{OBS_DIM} (stale export — regenerate via "
        f"`python -m rl.export_ts` from a current 516-dim checkpoint)"
    )
    layers = data.get("layers")
    if layers:
        first_in = len(layers[0]["W"][0])
        assert first_in == OBS_DIM, (
            f"{path}: first layer input dim {first_in} != OBS_DIM "
            f"{OBS_DIM}"
        )
    norm = data.get("norm")
    if norm:
        assert len(norm["mean"]) == OBS_DIM, (
            f"{path}: norm mean length {len(norm['mean'])} != OBS_DIM "
            f"{OBS_DIM}"
        )
        assert len(norm["var"]) == OBS_DIM, (
            f"{path}: norm var length {len(norm['var'])} != OBS_DIM "
            f"{OBS_DIM}"
        )


def check_exports(export_dir: Path) -> None:
    """Fail on the first stale file under export_dir; pass if none."""
    for path in _export_files(export_dir):
        if path.suffix == ".ts":
            _check_ts(path, path.read_text(encoding="utf-8"))
        elif path.suffix == ".json":
            _check_json(path, json.loads(path.read_text(encoding="utf-8")))
        else:
            raise AssertionError(
                f"{path}: unexpected file under export/ "
                f"(only generated .ts/.json exports belong here)"
            )


def test_no_stale_export_in_tree():
    """Real checkout: pass when export/ absent/empty, fail on stale."""
    assert OBS_DIM == 516
    check_exports(EXPORT_DIR)


def test_guard_passes_on_missing_or_empty_dir(tmp_path):
    check_exports(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    check_exports(tmp_path / "empty")
    # Housekeeping dotfiles are not exports.
    (tmp_path / "empty" / ".gitkeep").write_text("")
    check_exports(tmp_path / "empty")


def test_guard_rejects_stale_ts_and_json(tmp_path):
    stale_ts = (
        "const OBS_DIM = 124;\n"
        "export function create() { return {}; }\n"
    )
    stale_json = {"obs_dim": 124, "layers": [
        {"W": [[0.0] * 124], "b": [0.0]}]}
    (tmp_path / "rl_bot.ts").write_text(stale_ts)
    (tmp_path / "rl_bot_weights.json").write_text(json.dumps(stale_json))
    with pytest.raises(AssertionError, match="124|stale"):
        check_exports(tmp_path)


def test_guard_accepts_current_ts_and_json(tmp_path):
    current_ts = (
        "const OBS_DIM = 516;\n"
        "const FRAME_DIM = 128;\n"
        "const FRAMES = 4;\n"
        "export function setStrategyArm(i: number): void {}\n"
        "let frames: number[][] = [];\n"
    )
    current_json = {"obs_dim": 516, "layers": [
        {"W": [[0.0] * 516], "b": [0.0]}]}
    (tmp_path / "rl_bot.ts").write_text(current_ts)
    (tmp_path / "rl_bot_weights.json").write_text(json.dumps(current_json))
    check_exports(tmp_path)
