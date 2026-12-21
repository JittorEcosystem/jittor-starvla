"""Offline fcb0075 client checks. No simulator, network, GPU or model weights.

Run with python -B tests/test_simbench_clients.py. The standard library
checks the actual call signatures, constructor handshake, reset, CLI and scope.
With NumPy and Pillow the suite also runs the actual clients' step methods.
Only the remote policy, simulator dependencies and RoboCasa's OpenCV resize are
stand-ins. The latter requires an already resized image and returns it unchanged.
"""
import ast
from contextlib import contextmanager, redirect_stdout
from importlib import import_module
import inspect
import io
import logging
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jittor_starvla import simbench_clients as clients

try:
    import numpy as np
    from PIL import Image
except ModuleNotFoundError as e:
    if e.name not in ("numpy", "PIL"):
        raise
    np = None


class Transport:
    """Return final server-space actions alongside a deliberately different decoy."""
    def __init__(self, host, port):
        self.address = host, port
        self.handshakes = 0
        self.requests = []
        self.dim = 7

    def get_server_metadata(self):
        self.handshakes += 1
        return {"action_chunk_size": 2, "available_unnorm_keys": ["franka"]}

    def predict_action(self, payload):
        self.requests.append(payload)
        raw = np.arange(2*self.dim, dtype=np.float32).reshape(1, 2, self.dim) + 10*len(self.requests)
        return {"data": {"actions": raw, "normalized_actions": np.zeros_like(raw)}}


def standins():
    modules = {}

    def add(name, **attrs):
        mod = modules[name] = ModuleType(name)
        vars(mod).update(attrs)

    def unchanged(frame, size, interpolation):
        if frame.shape[:2] != tuple(reversed(size)) or interpolation != "INTER_AREA":
            raise ValueError("This test double cannot resize images")
        return frame

    for name in ("hydra", "gymnasium", "robocasa", "robocasa.wrappers", "robocasa.wrappers.gym_wrapper",
                 "robosuite", "matplotlib", "matplotlib.pyplot", "imageio", "tyro"):
        add(name)
    add("cv2", resize=unchanged, INTER_AREA="INTER_AREA")
    add("deployment.model_server.tools.websocket_policy_client", WebsocketClientPolicy=Transport)
    add("libero.libero", benchmark=None, get_libero_path=None)
    add("libero.libero.envs", OffScreenRenderEnv=None)
    add("calvin_agent.evaluation.utils", collect_plan=None, count_success=None,
        get_env_state_for_initial_condition=None, get_log_dir=None, print_and_save=None)
    add("moviepy.editor", ImageSequenceClip=None)
    add("omegaconf", OmegaConf=None)
    add("termcolor", colored=None)
    add("tqdm", tqdm=None)
    wrappers = "examples.simBenchmarks.Robocasa_tabletop.eval_files.wrappers."
    add(wrappers+"multistep_wrapper", MultiStepWrapper=None)
    add(wrappers+"video_recording_wrapper", VideoRecorder=None, VideoRecordingWrapper=None)
    if np is None:
        add("numpy", ndarray=object)
        add("PIL", Image=None)
        add("deployment.model_server.tools.image_tools")
    return modules


def callsite(module, target):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    call, = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == target]
    return [None for _ in call.args], {kw.arg: None for kw in call.keywords}


@unittest.skipUnless((clients.DEFAULT_STAR / ".git").exists(), "Requires StarVLA source clients")
class Clients(unittest.TestCase):
    @contextmanager
    def scope(self):
        with patch.dict(sys.modules, standins()), redirect_stdout(io.StringIO()):
            yield

    def test_upstream_calls_and_scope(self):
        for name, step in (("LIBERO-plus", "client_model.step"), ("calvin", "self.client.step")):
            with self.subTest(name=name), self.scope(), patch.object(logging.root, "handlers", []):
                old_path = sys.path
                old_level = logging.root.level
                old_env = {k: os.environ.get(k) for k in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "TOKENIZERS_PARALLELISM")}
                with self.assertRaisesRegex(TypeError, "unexpected_test_argument"):
                    with clients.evaluation(name) as ev:
                        original = import_module(clients.LIBERO_CLIENT).ModelClient
                        args, kwargs = callsite(ev, "ModelClient")
                        self.assertIn("policy_ckpt_path", kwargs)
                        with self.assertRaisesRegex(TypeError, "policy_ckpt_path"):
                            inspect.signature(original).bind(*args, **kwargs)
                        inspect.signature(ev.ModelClient).bind(*args, **kwargs)
                        inspect.signature(original).bind(*args, **{k: v for k,v in kwargs.items() if k != "policy_ckpt_path"})
                        client = ev.ModelClient(policy_ckpt_path="not-a-local-file.pt", host="localhost",
                                                port=1234, image_size=[224,224])
                        self.assertIsInstance(client, original)
                        self.assertEqual(client.client.address, ("localhost", 1234))
                        self.assertEqual(client.client.handshakes, 1)
                        self.assertEqual(client.action_chunk_size, 2)
                        with patch.object(Transport, "get_server_metadata", return_value={}):
                            with self.assertRaisesRegex(KeyError, "action_chunk_size"):
                                ev.ModelClient(policy_ckpt_path="unused")
                        args, kwargs = callsite(ev, step)
                        inspect.signature(client.step).bind(*args, **kwargs)
                        if name == "LIBERO-plus":
                            args, kwargs = callsite(ev, "client_model.reset")
                            inspect.signature(client.reset).bind(*args, **kwargs)
                            client.raw_actions = object()
                            client.reset(task_description="another task")
                            self.assertIsNone(client.raw_actions)
                        else:
                            calvin = ev.CalvinPolicyClient("localhost", 1234, pretrained_path="unused", unnorm_key="franka")
                            self.assertEqual(calvin.client.unnorm_key, "franka")
                            calvin.step_count = 1
                            calvin.reset()
                            self.assertEqual(calvin.step_count, 0)
                        ev.ModelClient(policy_ckpt_path="", unexpected_test_argument=True)
                self.assertIs(ev.ModelClient, original)
                self.assertIs(sys.path, old_path)
                self.assertEqual(logging.root.handlers, [])
                self.assertEqual(logging.root.level, old_level)
                self.assertEqual({k: os.environ.get(k) for k in old_env}, old_env)
                with patch.object(clients, "import_module", side_effect=ImportError("missing simulator")):
                    with self.assertRaisesRegex(ImportError, "missing simulator"), clients.evaluation(name):
                        self.fail("import failure must propagate")
                self.assertIs(sys.path, old_path)
                self.assertEqual(logging.root.handlers, [])
                self.assertEqual({k: os.environ.get(k) for k in old_env}, old_env)

    def test_cli_and_robocasa_path(self):
        script = clients.DEFAULT_STAR/"examples/simBenchmarks/Robocasa_365/eval_files/run_eval.sh"
        self.assertIn(" -m "+clients.LEGACY_ROBOCASA, script.read_text(encoding="utf-8"))
        for name in (*clients.ENTRYPOINTS, clients.LEGACY_ROBOCASA):
            with self.subTest(name=name), self.scope():
                flags = ["--args.port", "1234"]
                import tyro
                tyro.cli = lambda fn, args: (fn, args)
                fn, args = clients.main([name, "--", *flags])
                self.assertEqual(args, flags)
                key = "Robocasa_365" if name == clients.LEGACY_ROBOCASA else name
                self.assertEqual((fn.__module__, fn.__name__), clients.ENTRYPOINTS[key])
                if key == "Robocasa_365":
                    module = sys.modules[fn.__module__]
                    pos, kw = callsite(module, "PolicyWarper")
                    inspect.signature(module.PolicyWarper).bind(*pos, **kw)
                    self.assertIn("policy_ckpt_path", kw)
                    policy = module.PolicyWarper(policy_ckpt_path="unused", n_action_steps=2)
                    self.assertEqual(policy.client.handshakes, 1)
                    policy.reset("Open drawer")
                    self.assertEqual(policy.task_description, "Open drawer")

    @unittest.skipIf(np is None, "optional NumPy/Pillow step tests")
    def test_libero_plus_client(self):
        with self.scope(), clients.evaluation("LIBERO-plus") as ev:
            c = ev.ModelClient(policy_ckpt_path="unused", host="localhost", port=1234, image_size=[224,224])
            rgb = np.arange(256*256*3, dtype=np.uint8).reshape(256,256,3)
            for step in (0, 1, 2):
                result = c.step(example={"lang":"move", "image":[rgb,rgb]}, step=step)["raw_action"]
                first = (10, 17, 20)[step]
                vec = np.concatenate([result[k] for k in ("world_vector","rotation_delta","open_gripper")])
                np.testing.assert_array_equal(vec, np.arange(first, first+7))
            self.assertEqual(len(c.client.requests), 2)
            payload = c.client.requests[0]
            self.assertIsNone(payload["unnorm_key"])
            self.assertFalse(payload["do_sample"])
            expected = np.asarray(Image.fromarray(rgb).resize((224,224), Image.BILINEAR))
            np.testing.assert_array_equal(payload["examples"][0]["image"][0], expected)
            c.reset(task_description="move")
            c.step(example={"lang":"move", "image":[rgb,rgb]}, step=0)
            self.assertEqual(len(c.client.requests), 3)

    @unittest.skipIf(np is None, "optional NumPy/Pillow step tests")
    def test_calvin_client(self):
        with self.scope(), clients.evaluation("calvin") as ev:
            c = ev.CalvinPolicyClient("localhost", 1234, pretrained_path="unused", unnorm_key="franka")
            obs = {"rgb_obs":{"rgb_static":np.zeros((200,200,3), np.uint8),
                              "rgb_gripper":np.ones((84,84,3), np.uint8)}}
            for start in (10, 17):
                np.testing.assert_array_equal(c.step(obs, "move"), np.arange(start,start+7))
            c.reset()
            np.testing.assert_array_equal(c.step(obs, "move"), np.arange(20,27))
            self.assertEqual(len(c.client.client.requests), 2)
            request = c.client.client.requests[0]
            self.assertEqual(request["unnorm_key"], "franka")
            self.assertEqual([x.shape for x in request["examples"][0]["image"]], [(224,224,3)]*2)

    @unittest.skipIf(np is None, "optional NumPy/Pillow step tests")
    def test_robocasa_client(self):
        with self.scope(), clients.evaluation(clients.LEGACY_ROBOCASA) as ev:
            policy = ev.PolicyWarper(policy_ckpt_path="unused", n_action_steps=2)
            policy.client.dim = 12
            obs = {"annotation.human.task_description": ["open drawer"],
                   "video.robot0_agentview_left": np.zeros((1,1,224,224,3), np.uint8)}
            for key, width in zip(("base_position", "base_rotation", "end_effector_position_relative",
                                   "end_effector_rotation_relative", "gripper_qpos"), (3,4,3,4,2)):
                obs["state."+key] = np.zeros((1,1,width), np.float32)
            output = policy.step(obs)["actions"]
            parts = [output["action."+k] for k in ("end_effector_position", "end_effector_rotation",
                                                    "gripper_close", "base_motion", "control_mode")]
            self.assertEqual([x.shape[-1] for x in parts], [3,3,1,4,1])
            np.testing.assert_array_equal(np.concatenate(parts, axis=-1), np.arange(10,34).reshape(1,2,12))
            self.assertEqual(policy.client.requests[0]["examples"][0]["state"].shape, (1,32))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    unittest.main(verbosity=2)
