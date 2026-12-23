"""Audit StarVLA NeuroVLA state indexing and evaluation history without changing the source checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
from types import ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import checkout, run_self_tests, run_sim_benchmark


def capture(src, output):
    import numpy as np
    from libero.libero import envs

    legacy = ModuleType("examples.LIBERO.model2libero_interface")
    samples, raw = [], []

    class Complete(Exception):
        pass

    class Recorder:
        def __init__(self, **kw):
            pass

        def reset(self, **kw):
            pass

        def step(self, *, states, **kw):
            assert states.shape == (1, 16, 8) and states.dtype == np.float32
            samples.append(states[0].copy())
            if len(samples) == 32:
                raise Complete
            return dict(
                raw_action=dict(world_vector=[0.02, 0, 0], rotation_delta=[0, 0, 0], open_gripper=[1.0])
            )

    legacy.M1Inference = Recorder
    sys.path.insert(0, str(src))
    os.environ.pop("DEBUG", None)
    with run_sim_benchmark.libero_renderers(envs), patch.dict(sys.modules, {legacy.__name__: legacy}):
        module = runpy.run_path(str(src / "examples/modelExtensions/NeuralVLA/eval_libero.py"))
        ns = module["eval_libero"].__globals__
        original = ns["_quat2axisangle"]
        get_env = ns["_get_libero_env"]

        def observe(obs):
            raw.append(
                np.concatenate(
                    [
                        obs["robot0_eef_pos"],
                        original(obs["robot0_eef_quat"].copy()),
                        obs["robot0_gripper_qpos"],
                    ]
                ).astype(np.float32)
            )

        def tracked(*a, **kw):
            env, task = get_env(*a, **kw)
            reset, step = env.set_init_state, env.step

            def setup(state):
                obs = reset(state)
                observe(obs)
                return obs

            def advance(action):
                result = step(action)
                observe(result[0])
                return result

            env.set_init_state = setup
            env.step = advance
            return env, task

        args = module["Args"](
            task_suite_name="libero_goal", num_trials_per_task=1, video_out_path=str(output)
        )
        with patch.dict(ns, {"_get_libero_env": tracked}):
            try:
                module["eval_libero"](args)
            except Complete:
                pass
        expected = np.stack([raw[0]] * 15 + raw[args.num_steps_wait :])
        assert len(samples) == 32 and expected.shape == (47, 8)
        for i, sample in enumerate(samples):
            np.testing.assert_array_equal(sample, expected[i : i + 16])
        assert np.isfinite(expected).all() and np.unique(expected, axis=0).shape[0] > 1
        np.save(output / "sim.npy", np.stack(samples), allow_pickle=False)


def loader(args, output):
    import numpy as np

    record = dict(backend=args.backend)
    args.device = "cpu"
    torch = run_self_tests.activate(args, output, record)
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset

    cls = runpy.run_path(str(args.source / "examples/modelExtensions/NeuralVLA/data_config.py"))[
        "Libero4in1DataConfig"
    ]
    cfg = cls().modality_config()
    assert cfg["state"].delta_indices == list(range(-16, 0)) and len(cfg["state"].modality_keys) == 8
    ds = LeRobotSingleDataset(args.dataset, {"state": cfg["state"]}, "franka", data_cfg={})
    tid = int(ds.trajectory_ids[0])
    rows = ds.get_trajectory_data(tid)
    assert len(rows) >= 32
    windows = []
    raw = np.stack(rows["observation.state"])
    assert raw.shape == (len(rows), 8) and np.isfinite(raw).all()
    for i in range(len(rows)):
        data = ds.get_step_data(tid, i)
        state = np.concatenate([data[k] for k in cfg["state"].modality_keys], axis=-1)
        np.testing.assert_array_equal(state, raw[np.maximum(0, i + np.arange(-16, 0))])
        windows.append(state)
    for name, value in [
        ("loader", np.stack(windows)),
        ("sim", np.load(output / "sim.npy", allow_pickle=False)),
    ]:
        tensor = torch.tensor(value, dtype=torch.float32)
        assert tuple(tensor.shape) == (len(value), 16, 8) and str(tensor.device).startswith("cpu")
        if args.backend == "jittor":
            import jittor as jt

            assert isinstance(tensor, jt.Var)
        a = tensor.detach().numpy()
        np.testing.assert_array_equal(a, value.astype("float32"))
        record[name] = dict(shape=list(a.shape), sha256=hashlib.sha256(a.tobytes()).hexdigest())
    if args.backend == "jittor":
        jt.sync_all()
        record["fallback_delta"] = int(jt.core.backend_fallback_count()) - record["fallback_before"]
        assert record["fallback_delta"] == 0
    (output / (args.backend + ".json")).write_text(json.dumps(record, indent=2))


def compare(output):
    pt, jt = [json.loads((output / (b + ".json")).read_bytes()) for b in ("pytorch", "jittor")]
    if not (
        pt["backend"] == "pytorch"
        and jt["backend"] == "jittor"
        and pt["native_tensor_verified"]
        and jt["jittor_var_verified"]
        and jt["fallback_delta"] == 0
        and pt["hardware"]
        and pt["hardware"] == jt["hardware"]
        and pt["device"] == jt["device"] == "cpu"
    ):
        raise ValueError("Backend, device or fallback check failed")
    for name in ("loader", "sim"):
        row = pt[name]
        size = row["shape"]
        if (
            row != jt[name]
            or len(size) != 3
            or size[1:] != [16, 8]
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or size[0] < 32
            or (name == "sim" and size[0] != 32)
        ):
            raise ValueError(f"Inconsistent state history for {name}")
        print(f"{name} passed, {size[0]} windows of 16 x 8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", choices=["libero", "pytorch", "jittor"])
    mode.add_argument("--compare", action="store_true")
    parser.add_argument("--source", type=Path, default=checkout.location())
    parser.add_argument("--dataset", type=Path, help="LIBERO LeRobot v2 dataset for the two model backends")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.source = args.source.resolve()
    output = args.output.resolve()
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.compare:
        return compare(output)
    if args.backend != "libero":
        if not args.dataset:
            parser.error("Pass --dataset for the model backends")
        args.dataset = args.dataset.resolve()
    output.mkdir(exist_ok=True, parents=True)
    checkout.validate(args.source)
    if args.backend == "libero":
        capture(args.source, output)
    else:
        loader(args, output)


if __name__ == "__main__":
    main()
