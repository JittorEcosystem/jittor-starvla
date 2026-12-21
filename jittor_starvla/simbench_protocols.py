"""Client-side bridge for the fcb0075 BEHAVIOR evaluator.

Run in the OmniGibson simulator environment, with the original evaluator flags:

    python jittor_starvla/simbench_protocols.py --ckpt-path ... --task-name ... ...

Requires a server that advertises R1Pro and returns physical actions. The
stock fcb0075 BEHAVIOR data registry only defines a mixture. Verify the
server's R1Pro normalization configuration separately before evaluating.
The simulator still requires its own torch tensor interface.
"""
from contextlib import contextmanager, ExitStack
from importlib import import_module
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import numpy as np


STAR = Path(os.environ.get("STARVLA_DIR") or Path(__file__).resolve().parents[1] / ".sources" / "starVLA").expanduser().resolve()
PACKAGE = "examples.simBenchmarks.Behavior"
INTERFACE = PACKAGE + ".model2behavior_interface"


class _PhysicalActions:
    """Translate the two legacy field names used inside M1Inference.forward."""

    def __init__(self, client, key, refresh):
        self.client = client
        self.key = key
        meta = client.get_server_metadata()
        if key not in meta["available_unnorm_keys"]:
            raise ValueError(f"Server does not advertise BEHAVIOR key {key!r}")
        self.horizon = int(meta["action_chunk_size"])
        if self.horizon < refresh:
            raise ValueError(f"BEHAVIOR needs at least {refresh} steps per action chunk")

    def infer(self, request):
        reply = self.client.predict_action({**request, "unnorm_key": self.key})
        if reply.get("ok", True) is False or reply.get("status") == "error":
            return reply  # M1Inference reports and raises the original server error.
        data = reply["data"]
        chunk = np.asarray(data["actions"])
        if chunk.shape != (1, self.horizon, 23) or not np.isfinite(chunk).all():
            raise ValueError(f"Invalid BEHAVIOR physical action chunk {chunk.shape}")
        # The old forward reads this name unconditionally. Its matching
        # unnormalize_actions hook below is an identity, with no clipping.
        return {**reply, "data": {**data, "normalized_actions": chunk}}


def _client_type(original, connections):
    class M1Inference(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            connections.callback(self.client.close)
            # Upstream refreshes every 2 steps, ensembling overlapping chunks.
            # This interval is independent of the model prediction horizon.
            self.client = _PhysicalActions(self.client, self.unnorm_key, self.action_chunk_size)

        @staticmethod
        def get_action_stats(unnorm_key, policy_ckpt_path):
            return None  # The policy server owns checkpoint statistics.

        @staticmethod
        def unnormalize_actions(normalized_actions, action_norm_stats):
            return normalized_actions

    return M1Inference


@contextmanager
def behavior(star=STAR):
    """Temporarily bind the direct import and Hydra's old examples.Behavior path.

    Use a dedicated interpreter for the simulator. The interface still imports
    upstream simulator dependencies and uses the original checkpoint argument
    to choose single-stream or dual-stream camera packing.
    """
    root = Path(star).resolve()
    legacy = "examples.Behavior"
    aliases = [legacy, legacy + ".model2behavior_interface"]
    keys = ("TOKENIZERS_PARALLELISM", "DISPLAY", "XLA_PYTHON_CLIENT_PREALLOCATE")
    before = {k: os.environ.get(k) for k in keys}
    try:
        with patch.object(sys, "path", [str(root), *sys.path]), ExitStack() as stack:
            module = import_module(INTERFACE)
            if Path(module.__file__).resolve() != root.joinpath(*INTERFACE.split(".")).with_suffix(".py"):
                raise ImportError(f"Unexpected BEHAVIOR checkout: {module.__file__}")
            package = import_module(PACKAGE)
            for name, value in zip(aliases, (package, module)):
                if name in sys.modules and sys.modules[name] is not value:
                    raise ImportError(f"Conflicting module {name}. Start a fresh interpreter.")
                if name not in sys.modules:
                    sys.modules[name] = value
                    stack.callback(sys.modules.pop, name, None)
            stack.enter_context(patch.object(import_module("examples"), "Behavior", package, create=True))
            stack.enter_context(patch.object(module, "M1Inference", _client_type(module.M1Inference, stack)))
            yield module
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    with behavior():
        runpy.run_module(PACKAGE + ".start_behavior_env", run_name="__main__")
