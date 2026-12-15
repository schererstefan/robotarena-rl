"""Three-way export verify on a tiny untrained PPO (torch vs NumPy vs Node).

rl/export_ts.verify() is otherwise never exercised by CI: the only
Python-to-Node agreement coverage before this test is the hand-built
tiny net in tests/test_verify_node_smoke.py, which never instantiates a
real PPO model. This test instantiates a plain tiny PPO (no learn()
call; verify() only reads policy weights) with the tiny-CPU-PPO +
fake-bridge fixture from tests/test_ppo_anchor_smoke.py, exports its
weights, and runs the 3-way check on n=2 observations. Guarded with
the node skipif from tests/test_verify_node_smoke.py, so it runs in
the existing pure-tests job and skips where Node is absent.
"""

import shutil
import sys

import pytest
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import rl.env as env_mod
from rl.env import RobotArenaEnv
from rl.export_ts import export_weights, extract_weights, verify

# Copied from tests/test_ppo_anchor_smoke.py (its FAKE_BRIDGE):
# ping/pong handshake, reset/step answering all-zero 128-dim frames,
# shutdown/bye. Bridge frames are 128-dim; RobotArenaEnv stacks them
# into the OBS_DIM observation the policy sees.
FAKE_BRIDGE = r"""
import json
import sys


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


while True:
    raw = sys.stdin.readline()
    if not raw:
        break
    try:
        msg = json.loads(raw)
    except Exception:
        continue
    cmd = msg.get("cmd")
    if cmd == "ping":
        send({"type": "pong", "obsDim": 128})
    elif cmd == "reset":
        send({"type": "state", "obs": [0.0] * 128, "info": {}})
    elif cmd == "step":
        send({"type": "step", "obs": [0.0] * 128, "components": {},
              "terminated": False, "truncated": False, "info": {}})
    elif cmd == "shutdown":
        send({"type": "bye"})
        sys.exit(0)
    else:
        send({"type": "ok"})
"""

# Copied from tests/test_ppo_anchor_smoke.py: tiny and CPU-only.
_TINY_PPO_KWARGS = dict(
    n_steps=32,
    batch_size=32,
    n_epochs=2,
    policy_kwargs=dict(net_arch=[32, 32], activation_fn=th.nn.Tanh),
    verbose=0,
    device="cpu",
)


@pytest.mark.skipif(
    shutil.which("node") is None, reason="node binary not available"
)
def test_verify_three_way_tiny_ppo(monkeypatch, tmp_path):
    script = tmp_path / "fake_bridge.py"
    script.write_text(FAKE_BRIDGE)
    monkeypatch.setattr(env_mod, "NODE_BIN", sys.executable)

    vec_env = DummyVecEnv(
        [lambda: RobotArenaEnv(bridge_path=str(script))])
    try:
        model = PPO("MlpPolicy", vec_env, seed=0, **_TINY_PPO_KWARGS)
        weights = extract_weights(model)
        weights_path = str(tmp_path / "weights.json")
        weights = export_weights(model, weights_path)
        verify(weights, model, weights_path, n=2)
    finally:
        vec_env.close()
