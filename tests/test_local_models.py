"""Offline contract checks for the local policy and the CLI, without CUDA."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jittor_starvla.oft import SCHEMAS, _validate
from tools import run_sim_benchmark as sim


class LocalModels(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.base = self.root / "Qwen3-VL-4B-Instruct"
        self.base.mkdir()
        (self.base / "config.json").touch()
        self.pt = self.root / "model.pt"
        self.pt.touch()
        (self.root / "hubconf.py").touch()

    @unittest.skipUnless((sim.DEFAULT_STAR / ".git").exists(), "Requires a pinned StarVLA checkout")
    def test_local_routes(self):
        _, catalog = sim.catalog()
        self.assertEqual(set(catalog) - set(SCHEMAS),
                         {"calvin", "Behavior", "VLN-CE", "Robocasa_365", "MetaWorld", "SIMPLE", "HUMANO"})
        for backend in ("jittor", "pytorch"):
            for bench in set(catalog) - {"MetaWorld", "SIMPLE", "HUMANO"}:
                with self.subTest(backend=backend, bench=bench), patch.object(sim, "launch") as launch:
                    args = [bench, "--role", "server", "--backend", backend, "--checkpoint"]
                    if bench == "VLN-CE":
                        args += [str(self.base)]
                    else:
                        args += [str(self.pt), "--vlm", str(self.base)]
                    if bench == "Behavior":
                        args += ["--dino", str(self.root)]
                    sim.main(args + ["--", "--port", "12121"])
                    opt, _, forwarded = launch.call_args.args
                    self.assertEqual(opt.benchmark, bench)
                    self.assertEqual(opt.backend, backend)
                    self.assertEqual(opt.checkpoint, self.base if bench == "VLN-CE" else self.pt)
                    self.assertEqual(forwarded, ["--port", "12121"])

    def test_reject_incomplete_or_ambiguous_routes(self):
        local = ["--checkpoint", str(self.pt), "--vlm", str(self.base)]
        for args in (["Robotwin", "--role", "client", *local],
                     ["Behavior", "--role", "server", "--backend", "pytorch", *local],
                     ["VLN-CE", "--role", "server", "--backend", "pytorch", *local],
                     ["MetaWorld", "--role", "server", "--backend", "jittor", *local],
                     ["DOMINO", "--role", "server", "--backend", "jittor", *local, "--oft-vlm", str(self.base)]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                sim.main(args)

    def test_oft_width_and_statistics(self):
        for name, (horizon, widths, keys) in SCHEMAS.items():
            for width in widths:
                with self.subTest(benchmark=name, width=width):
                    action = dict(action_horizon=horizon, action_dim=width)
                    cfg = dict(framework=dict(name="QwenOFT", action_model=action))
                    stats = {key: {"action": {"mean": [0] * width}} for key in keys}
                    _validate(name, self.pt, cfg, stats)
                    stats[keys[0]]["action"]["mean"].pop()
                    with self.assertRaises(ValueError):
                        _validate(name, self.pt, cfg, stats)
                    with self.assertRaises(ValueError):
                        _validate(name, self.pt, cfg, {})
                    action["action_horizon"] += 1
                    with self.assertRaises(ValueError):
                        _validate(name, self.pt, cfg, stats)

    def test_evo_state_transform_is_opt_in(self):
        from jittor_starvla.sim_eval.serve import _evo_state
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import Mock

        policy = Mock()
        predict = policy.predict_action
        upstream = Mock()
        upstream.apply_saved_state_transform.return_value = "scaled"
        torch = SimpleNamespace(no_grad=nullcontext, device=nullcontext)
        name = "examples.simBenchmarks.EvoDexBench.eval_files.starvla_policy.server"
        with patch.dict("sys.modules", {name: upstream}):
            _evo_state(policy, None, torch)
        inputs = [dict(state="physical", lang="pick up")]
        policy.predict_action(inputs)
        upstream.apply_saved_state_transform.assert_not_called()
        self.assertEqual(predict.call_args.args[0], inputs)
        policy.predict_action(inputs, normalize_state=True)
        self.assertEqual(predict.call_args.args[0][0]["state"], "scaled")
        self.assertEqual(inputs[0]["state"], "physical")
