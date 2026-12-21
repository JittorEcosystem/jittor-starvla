"""Offline protocol regression tests for the remaining fcb0075 simBenchmarks.

    python -B tests/test_simbench_protocols.py

Requires NumPy and Pillow. No server, weights, simulator, or framework.
Tests real upstream client methods with scripted physical actions. Images
are already at the target size. OpenCV resizing, nonzero Euler conversion,
Evo's external observation/action codecs, OmniGibson tensors and VLN text
generation are outside this check. RoboDojo delegates to external XPolicyLab.
"""
import ast
from contextlib import ExitStack, redirect_stdout
from importlib import import_module
import io
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jittor_starvla import simbench_protocols as bridge

BASE = "examples.simBenchmarks."
EVO = BASE + "EvoDexBench.eval_files.starvla_policy."
ROLES = {"single": ("right",), "dual": ("left", "right")}
CAMERAS = {"single": ("context", "interaction", "wrist_right"),
           "dual": ("context", "wrist_left", "wrist_right")}


def rgb(value):
    return np.full((224, 224, 3), value, np.uint8)


class Tensor(np.ndarray):
    """Only for BEHAVIOR's simulator-side .numpy() and .float() boundaries."""
    def numpy(self):
        return np.asarray(self)

    def float(self):
        return self.astype(np.float32)


class Offline:
    def __init__(self):
        self.meta = {"env": "starvla_policy_server", "action_chunk_size": 2,
                     "training_obs_image_size": [224, 224], "ckpt_path": "fixture",
                     "seed": 42, "available_unnorm_keys": ["R1Pro"]}
        self.requests = []
        self.handshakes = 0
        self.closed = False
        self.actions = None

    def get_server_metadata(self):
        self.handshakes += 1
        return self.meta

    def predict_action(self, payload):
        self.requests.append(payload)
        # A conflicting normalized_actions field catches accidental double processing.
        return {"data": {"actions": self.actions, "normalized_actions": np.zeros_like(self.actions)}}

    def close(self):
        self.closed = True


def standins(transport):
    modules = {}

    def add(name, **values):
        obj = modules[name] = ModuleType(name)
        vars(obj).update(values)

    def unchanged(frame, size, interpolation):
        if frame.shape[:2] != tuple(reversed(size)) or interpolation != "INTER_AREA":
            raise ValueError("This test double only accepts pre-sized inputs")
        return frame

    def zero_rotation(*angles):
        if any(angles):
            raise ValueError("Only zero rotation is supported in this test")
        return np.array([1., 0., 0.]), 0.

    def required(obj, *keys):
        for key in keys:
            obj = obj[key]
        return obj

    for name in ("matplotlib", "matplotlib.pyplot", "tyro", "tqdm", "imageio"):
        add(name)
    add("cv2", resize=unchanged, INTER_AREA="INTER_AREA")
    add("transforms3d.euler", euler2axangle=zero_rotation)
    add("deployment.model_server.tools.websocket_policy_client",
        WebsocketClientPolicy=lambda host, port: transport)
    add("torch", Tensor=Tensor, from_numpy=lambda x: x.view(Tensor))
    add("starVLA.model.tools", read_mode_config=None)
    add("omnigibson.learning.utils.eval_utils",
        PROPRIOCEPTION_INDICES={"R1Pro": {"joint_qpos_sin": slice(28), "joint_qpos_cos": slice(28, 56)}},
        ROBOT_CAMERA_NAMES={"R1Pro": {name: name for name in ("head", "left_wrist", "right_wrist")}})
    add("vla_arena.vla_arena", benchmark=None, get_vla_arena_path=None)
    add("vla_arena.vla_arena.envs", OffScreenRenderEnv=None)
    add("vla_arena.vla_arena.utils.eval_init_state", select_init_state_index=None)
    add("vla_arena.vla_arena.utils.utils", apply_instruction_replacement=None, load_replacements_dict=None)
    add("dex_benchmark.policy_api.model_input", ModelInput=dict)
    add("dex_benchmark.policy_api.observation", required_value=required,
        compact_runtime_state=lambda obj, roles: np.concatenate([obj[role] for role in roles]),
        as_finite_numpy=lambda obj, name: np.asarray(obj))
    add("dex_benchmark.policy_api.policy_features", roles_for_embodiment=ROLES.__getitem__,
        camera_roles_for_embodiment=CAMERAS.__getitem__, decode_semantic_action=lambda vec, embodiment: vec)
    add("dex_benchmark.policy_api.session", SemanticAction=dict)
    add("deployment.model_server.tools.websocket_policy_server", WebsocketPolicyServer=None)
    add("transformers", AutoProcessor=None, Qwen2_5_VLForConditionalGeneration=None,
        Qwen2VLForConditionalGeneration=None, Qwen3VLForConditionalGeneration=None)
    return modules


@unittest.skipUnless((bridge.STAR / ".git").exists(), "Requires StarVLA source protocols")
class Protocols(unittest.TestCase):
    def setUp(self):
        self.wire = Offline()
        scope = ExitStack()
        self.addCleanup(scope.close)
        scope.enter_context(patch.object(sys, "path", [str(bridge.STAR), *sys.path]))
        scope.enter_context(patch.dict(sys.modules, standins(self.wire)))
        scope.enter_context(patch.object(os, "environ", os.environ.copy()))
        scope.enter_context(redirect_stdout(io.StringIO()))

    def request(self, index, key):
        payload = self.wire.requests[index]
        self.assertEqual(payload["unnorm_key"], key)
        self.assertIs(payload["do_sample"], False)
        return payload["examples"]

    def twin(self, name, history=False):
        mod = import_module(BASE + name + ".eval_files.model2robotwin_interface")
        config = {"policy_ckpt_path": "unused", "unnorm_key": "twin"}
        if history:
            config.update(history_k=2, history_mode="frames", history_flow_compute_size=[224, 224])
        client = mod.get_model(config)
        actions = []
        env = SimpleNamespace(get_instruction=lambda: "sort", take_action=actions.append)
        self.wire.actions = np.arange(28, dtype=np.float32).reshape(1, 2, 14)
        for step in range(3):
            env.take_action_cnt = step
            cameras = {name+"_camera": {"rgb": rgb(step*10+i)}
                       for i, name in enumerate(("head", "left", "right"))}
            mod.eval(env, client, {"observation": cameras, "joint_action": {"vector": np.zeros(14)}})
        self.assertEqual(self.wire.handshakes, 1)
        self.assertEqual(len(self.wire.requests), 2)
        example, = self.request(1, "twin")
        self.assertEqual(example["lang"], "sort")
        self.assertNotIn("state", example)
        self.assertEqual([x[0, 0, 0] for x in example["image"]], [20, 21, 22])
        if history:
            self.assertEqual([x[0, 0, 0] for x in example["history_images"]], [0, 10])
        else:
            self.assertNotIn("history_images", example)
        order = [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]
        np.testing.assert_array_equal(actions, self.wire.actions[0, [0, 1, 0]][:, order])
        mod.reset_model(client)
        self.assertIsNone(client.raw_actions)
        if history:
            self.assertFalse(client.history_frame_buffer)

    def test_robotwin(self):
        self.twin("Robotwin")

    def test_domino(self):
        self.twin("DOMINO")

    def test_domino_history_frames(self):
        self.twin("DOMINO", history=True)

    def test_robocasa_tabletop(self):
        mod = import_module(BASE + "Robocasa_tabletop.eval_files.model2robocasa_interface")
        fields = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6, "waist": 3}
        self.wire.meta["action_chunk_size"] = 4
        self.wire.actions = np.arange(232, dtype=np.float32).reshape(2, 4, 29)
        for state in (True, False):
            client = mod.PolicyWarper("unused", n_action_steps=3, send_state=state)
            obs = {"annotation.human.coarse_action": [["A"], ["B"]],
                   "video.ego_view": np.stack([rgb(5), rgb(8)])[:, None]}
            if state:
                for i, (field, n) in enumerate(fields.items()):
                    obs["state."+field] = np.full((2, 1, n), i, np.float32)
            out = client.step(obs)["actions"]
            parts = [out["action."+k] for k in fields]
            self.assertEqual([p.shape[-1] for p in parts], list(fields.values()))
            np.testing.assert_array_equal(np.concatenate(parts, axis=-1), self.wire.actions[:, :3])
            examples = self.request(-1, None)
            self.assertEqual([ex["lang"] for ex in examples], ["A", "B"])
            self.assertEqual([ex["image"][0][0, 0, 0] for ex in examples], [5, 8])
            for ex in examples:
                self.assertEqual("state" in ex, state)
                if state:
                    self.assertEqual(ex["state"].shape, (1, 58))
                    np.testing.assert_array_equal(ex["state"][0, :14], [0]*7+[1]*7)

    def test_simpler(self):
        mod = import_module(BASE + "SimplerEnv.eval_files.model2simpler_interface")
        validate = import_module(BASE + "SimplerEnv.eval_files.evaluation_utils").validate_server_metadata
        for setup, key in (("widowx_bridge", "oxe_bridge"), ("google_robot", "oxe_rt1")):
            self.wire.meta["available_unnorm_keys"] = [key]
            client = mod.ModelClient("unused", policy_setup=setup, action_scale=2.)
            validate(SimpleNamespace(seed=42), client.server_metadata)
            with self.assertRaisesRegex(ValueError, "seed"):
                validate(SimpleNamespace(seed=43), client.server_metadata)
            self.wire.actions = np.array([[[1., 2., 3., 0., 0., 0., 1.]]*2], dtype=np.float32)
            raw, processed = client.step(rgb(8), "reach")
            ex, = self.request(-1, key)
            self.assertEqual((ex["lang"], len(ex["image"])), ("reach", 1))
            np.testing.assert_array_equal(raw["world_vector"], [1, 2, 3])
            np.testing.assert_array_equal(processed["world_vector"], [2, 4, 6])
            np.testing.assert_array_equal(processed["rot_axangle"], [0, 0, 0])
            np.testing.assert_array_equal(processed["gripper"], [1 if key == "oxe_bridge" else 0])
            client.reset("new")
            self.assertIsNone(client.previous_gripper_action)

    def test_vla_arena(self):
        mod = import_module(BASE + "VLA-Arena.eval_files.eval_vla_arena")
        obs = {"agentview_image": rgb(1), "robot0_eye_in_hand_image": rgb(3),
               "robot0_eef_pos": np.zeros(3), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
               "robot0_gripper_qpos": np.zeros(2)}
        obs["agentview_image"][-1, -1, 0] = 9
        actions = []

        def step(action):
            actions.append(action)
            return obs, 0., len(actions) == 3, {"cost": 1.}

        env = SimpleNamespace(reset=lambda: None, get_observation=lambda: obs, step=step)
        self.wire.actions = np.arange(14, dtype=np.float32).reshape(1, 2, 7)
        self.wire.actions[0, :, 6] = [0.25, 0.75]
        client = mod.ModelClient(policy_ckpt_path="unused")
        args = mod.Args(num_steps_wait=1)
        success, _, cost = mod._run_episode(env, "lift", client, args, {}, None, 0, args.task_suite_name, 0)
        self.assertTrue(success)
        self.assertEqual(cost, 2.)
        self.assertEqual(len(self.wire.requests), 1)
        ex, = self.request(0, None)
        self.assertEqual([x[0, 0, 0] for x in ex["image"]], [9, 3])
        self.assertNotIn("state", ex)
        np.testing.assert_array_equal(actions[0], mod.VLA_ARENA_DUMMY_ACTION)
        np.testing.assert_array_equal(np.asarray(actions)[1:, :6], self.wire.actions[0, :, :6])
        np.testing.assert_array_equal(np.asarray(actions)[1:, 6], [-1, 1])

    def test_behavior(self):
        source = bridge.STAR / "deployment/model_server/tools/websocket_policy_client.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("predict_action", methods)
        self.assertNotIn("infer", methods)
        mod = import_module(bridge.INTERFACE)
        original = mod.M1Inference
        obs = {camera+"::rgb": rgb(i).view(Tensor)
               for i, camera in enumerate(("head", "left_wrist", "right_wrist"))}
        obs["robot_r1::proprio"] = np.arange(56, dtype=np.float32)
        with patch.object(original, "get_action_stats", return_value={}):
            with self.assertRaisesRegex(AttributeError, "infer"):
                original("unused", task_description="turn").forward(obs)
        self.wire.meta["action_chunk_size"] = 50
        self.wire.actions = np.arange(50*23, dtype=np.float32).reshape(1, 50, 23)
        legacy = "examples.Behavior.model2behavior_interface"
        with bridge.behavior() as adapted:
            self.assertIs(import_module(legacy).M1Inference, adapted.M1Inference)
            self.assertIs(import_module("examples").Behavior.model2behavior_interface, adapted)
            for dual in (False, True):
                client = adapted.M1Inference("dual" if dual else "single", task_description="turn", use_state=dual)
                before = len(self.wire.requests)
                for index in (0, 1):
                    np.testing.assert_array_equal(client.forward(obs), self.wire.actions[0, index])
                self.assertEqual(len(self.wire.requests), before + 1)
                request = self.wire.requests[-1]
                self.assertEqual(request["unnorm_key"], "R1Pro")
                ex, = request["examples"]
                self.assertEqual(len(ex["image"]), 1 if dual else 3)
                self.assertEqual("state" in ex, dual)
                if dual:
                    np.testing.assert_array_equal(ex["state"], [np.r_[6:28, 34:56]])
                    self.assertEqual([x[0, 0, 0] for x in ex["wrist_views"]], [1, 2])
                self.assertEqual(client.forward(obs).shape, (23,))
                self.assertEqual(len(self.wire.requests), before + 2)
                client.reset()
                np.testing.assert_array_equal(client.forward(obs), self.wire.actions[0, 0])
        self.assertTrue(self.wire.closed)
        self.assertIs(mod.M1Inference, original)
        self.assertNotIn(legacy, sys.modules)
        self.assertFalse(hasattr(import_module("examples"), "Behavior"))

    def test_behavior_rejects_bad_contract(self):
        with self.assertRaisesRegex(ValueError, "R1Pro"), bridge.behavior() as mod:
            self.wire.meta["available_unnorm_keys"] = ["other"]
            mod.M1Inference("unused")
        self.assertNotIn("examples.Behavior", sys.modules)
        self.assertTrue(self.wire.closed)
        self.wire.meta["available_unnorm_keys"] = ["R1Pro"]
        with bridge.behavior() as mod:
            client = mod.M1Inference("unused")
            self.wire.actions = np.zeros((1, 2, 7))
            with self.assertRaisesRegex(ValueError, "physical action chunk"):
                client.client.infer({})
            self.wire.actions = np.full((1, 2, 23), np.nan)
            with self.assertRaisesRegex(ValueError, "physical action chunk"):
                client.client.infer({})
            error = {"status": "error", "ok": False, "error": "policy unavailable"}
            with patch.object(self.wire, "predict_action", return_value=error):
                self.assertIs(client.client.infer({}), error)

    def test_evodex(self):
        session = import_module(EVO + "session")
        for embodiment, roles in ROLES.items():
            for framework, horizon in (("qwenoft", 50), ("wan", 8), ("cosmos", 8)):
                with self.subTest(embodiment=embodiment, framework=framework):
                    config = session.StarVLAPolicyConfig(embodiment=embodiment, framework=framework)
                    wire = Offline()
                    key = f"evodex_{embodiment}_h{horizon}_q99"
                    wire.meta.update(action_chunk_size=horizon, training_data_mix=key, available_unnorm_keys=[key],
                                     state_keys=[f"state.{r}_{k}" for r in roles for k in ("ee_pose", "hand_qpos")],
                                     action_keys=[f"action.{r}_{k}" for r in roles for k in ("ee_delta", "hand_qpos")])
                    client = session.StarVLAPolicySession(config, client=wire)
                    arm = dict(shape=[6], translation_lower=[-1]*3, translation_upper=[1]*3, rotation_constraint={})
                    hand = dict(shape=[24], lower=[-1]*24, upper=[1]*24)
                    specs = {r: dict(end_effector_delta_pose=arm, hand_joint_position=hand) for r in roles}
                    spec = dict(action_format="benchmark_physical_semantic", action_schema_version=1,
                                embodiment_id=session.EMBODIMENT_IDS[embodiment], manipulators=specs)
                    client.bind_environment(dict(manipulator_roles=roles, camera_roles=CAMERAS[embodiment],
                                                 control_frequency_hz=30, benchmark_action_spec=spec))
                    cameras = {name: {"rgb": rgb(i)} for i, name in enumerate(CAMERAS[embodiment])}
                    state = {r: np.full(31, i, np.float32) for i, r in enumerate(roles)}
                    payload = dict(instruction=" task ", observation=dict(cameras=cameras, manipulators=state))
                    n = 30 * len(roles)
                    wire.actions = np.linspace(0, .5, n*horizon, dtype=np.float32).reshape(1, horizon, n)
                    for i in range(config.steps_per_request):
                        np.testing.assert_array_equal(client.act(payload), wire.actions[0, i])
                    self.assertTrue(client.capture_visual_observation_after_action())
                    req, = wire.requests
                    self.assertTrue(req["normalize_state"])
                    self.assertEqual(req["unnorm_key"], key)
                    ex, = req["examples"]
                    self.assertEqual((ex["lang"], ex["state"].shape), ("task", (1, 31*len(roles))))
                    self.assertEqual([x[0, 0, 0] for x in ex["image"]], [0, 1, 2])
                    wire.actions = np.zeros((1, horizon, n-1), np.float32)
                    with self.assertRaisesRegex(ValueError, "Invalid physical action chunk"):
                        client.act(payload)
                    client.close()
                    self.assertTrue(wire.closed)

    def test_vln_ce_message_format(self):
        cls = import_module(BASE + "VLN-CE.eval_files.qwenvl_vlm_server").QwenVLVLNServer
        server = cls.__new__(cls)
        server.max_new_tokens = 128
        calls = []

        def generate(messages, max_new_tokens):
            calls.append((messages, max_new_tokens))
            return "text"

        server._generate = generate
        batch = [{"image": [rgb(1), rgb(2)], "lang": "go left"}, {"images": [rgb(3)], "instruction": "stop"}]
        self.assertEqual(server.predict_action(examples=batch), {"outputs": ["text", "text"], "output": "text"})
        self.assertEqual([len(server._collect_image_inputs(m)) for m, _ in calls], [2, 1])
        self.assertIn("go left", str(calls[0][0]))
        server.predict_action(images=[rgb(4)], instruction="stop")
        server.predict_action(messages=[{"role": "user", "content": [{"type": "image", "image": rgb(5)}]}],
                              max_new_tokens=8)
        self.assertEqual(calls[-1][1], 8)
        self.assertIsInstance(calls[-1][0][0]["content"][0]["image"], Image.Image)
        with self.assertRaisesRegex(ValueError, "placeholders"):
            server.predict_action(image=[rgb(1)], question="<image><image>")

    def test_robodojo(self):
        launcher = bridge.STAR / "examples/simBenchmarks/RoboDojo/eval_files/start_eval.sh"
        script = launcher.read_text(encoding="utf-8")
        self.assertIn("policy/starVLA/scripts/eval_hf_robodojo.sh", script)
        self.assertIn('exec bash "${entrypoint}" "$@"', script)
        self.skipTest("RoboDojo delegates to external XPolicyLab. The external simulator client is not bundled.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
