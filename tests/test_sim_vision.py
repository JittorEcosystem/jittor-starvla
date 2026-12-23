"""Check the model import order without loading either runtime or a checkpoint."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_sim_benchmark as sim
from jittor_starvla.sim_eval import backend, serve


class ServerVision(unittest.TestCase):
    def test_libero_closes_each_renderer_and_restores_factory(self):
        events = []

        def create(name):
            events.append(("open", name))
            return SimpleNamespace(close=lambda: events.append(("close", name)))

        envs = SimpleNamespace(OffScreenRenderEnv=create)
        with self.assertRaisesRegex(RuntimeError, "episode stopped"):
            with sim.libero_renderers(envs):
                envs.OffScreenRenderEnv("first")
                envs.OffScreenRenderEnv(name="last")
                raise RuntimeError("episode stopped")
        self.assertIs(envs.OffScreenRenderEnv, create)
        self.assertEqual(events, [("open", "first"), ("close", "first"), ("open", "last"), ("close", "last")])

    def test_libero_cleanup_errors_are_visible(self):
        def fail():
            raise RuntimeError("EGL cleanup failed")

        envs = SimpleNamespace(OffScreenRenderEnv=lambda: SimpleNamespace(close=fail))
        with self.assertRaisesRegex(RuntimeError, "EGL cleanup failed"):
            with sim.libero_renderers(envs):
                envs.OffScreenRenderEnv()

    def test_limit_to_jittor_mt50_and_navigation(self):
        for name, jt, expected in (("MetaWorld", None, False), ("VLN-CE", None, False),
                                   ("LIBERO", object(), False), ("MetaWorld", object(), True),
                                   ("VLN-CE", object(), True)):
            with self.subTest(name=name, jittor=jt is not None):
                state = SimpleNamespace(_torchvision_available=False)
                modules = {"torchvision": object(), "transformers.utils": SimpleNamespace(import_utils=state)}
                args = SimpleNamespace(benchmark=name, star=Path.cwd(), role="server", variant="default",
                                       checkpoint="local" if name == "VLN-CE" else None)

                def fail_loading(*a, **kwargs):
                    self.assertIs(state._torchvision_available, expected)
                    raise RuntimeError("model stopped")

                with (
                    patch.object(sim.os, "environ", dict(sim.os.environ)),
                    patch.dict(sys.modules, modules),
                    patch.object(backend, "activate", return_value=(jt, object())),
                    patch.object(sim, "local_server", side_effect=fail_loading),
                    patch.object(serve, "serve", side_effect=fail_loading),
                ):
                    with self.assertRaisesRegex(RuntimeError, "model stopped"):
                        sim.launch(args, Path("policy.py"), [])
                    self.assertFalse(state._torchvision_available)
