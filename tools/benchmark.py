#!/usr/bin/env python3
"""Measure a resident policy with local observations only. No robot, HTTP or simulator."""
import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
import logging
import math
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

if __package__:
    from . import checkout, predict
else:
    import checkout
    import predict

ROOT = checkout.ROOT
RC = "examples.realRobots.RoboChallenge_table30v2.eval_files"
BRIDGE = RC + ".model2robochallenge_interface"
OLD_BRIDGE = BRIDGE.replace(".realRobots.", ".simBenchmarks.")


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("jittor", "pytorch"), required=True)
    parser.add_argument("--task", choices=("RoboChallenge", "LIBERO"), default="RoboChallenge")
    parser.add_argument("--checkpoint", type=Path, help="Local trained policy (.pt)")
    parser.add_argument("--vlm", type=Path, help="LIBERO Qwen3-VL processor directory")
    parser.add_argument("--robot-tag", "--robot_tag", choices=("ur5", "arx5"))
    parser.add_argument("--prompt")
    parser.add_argument("--n-action-steps", "--n_action_steps", type=int)
    parser.add_argument("--n-warmup", "--n_warmup", type=int, default=1)
    parser.add_argument("--n-runs", "--n_runs", type=int, default=3)
    parser.add_argument("--ur5-qwen35", action="store_true",
                        help="Use the pinned UR5 100-step offline profile and record action digests")
    parser.add_argument("--seed", type=int, default=0, help="RoboChallenge synthetic observation seed")
    parser.add_argument("--output", type=Path, help="Optional new JSON file")
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without loading models")
    opt = parser.parse_args(argv)
    if opt.n_runs < 1 or opt.n_warmup < 0:
        parser.error("Use positive runs and nonnegative warmup")
    if opt.ur5_qwen35 and (opt.task != "RoboChallenge" or opt.robot_tag not in (None, "ur5")
                           or opt.n_action_steps not in (None, 8) or opt.seed != 0
                           or opt.prompt not in (None, "shred the paper")):
        parser.error("--ur5-qwen35 requires the default UR5 prompt, seed 0 and 8 action steps")
    if opt.task == "RoboChallenge":
        if opt.vlm:
            parser.error("RoboChallenge loads the backbone specified in its training configuration")
        if not opt.checkpoint:
            parser.error("--checkpoint is required for RoboChallenge")
        if opt.n_action_steps is not None and opt.n_action_steps <= 0:
            parser.error("--n-action-steps must be positive")
        if not 0 <= opt.seed < 2**32:
            parser.error("--seed must fit an unsigned 32-bit integer")
        opt.n_action_steps = opt.n_action_steps or 8
        opt.robot_tag = opt.robot_tag or "ur5"
        opt.prompt = opt.prompt or "shred the paper"
    else:
        if opt.robot_tag or opt.n_action_steps is not None or opt.prompt is not None or opt.seed:
            parser.error("Robot options, prompt and observation seed are for RoboChallenge only")
        opt.checkpoint = opt.checkpoint or predict.DEFAULT_POLICY
        opt.vlm = (opt.vlm or predict.DEFAULT_VLM).expanduser().absolute()
    opt.checkpoint = opt.checkpoint.expanduser().absolute()
    opt.star = checkout.location()
    opt.runtime = ROOT / ".runtime" / "benchmark" / opt.backend
    if opt.output:
        opt.output = opt.output.expanduser().absolute()
        if opt.output.exists() or opt.output.resolve().is_relative_to(opt.star):
            parser.error("Choose a new --output file outside the upstream checkout")
    return opt


def summarize(times):
    if not times or any(not math.isfinite(value) or value < 0 for value in times):
        raise ValueError("Invalid latency samples")
    return {
        "latencies_ms": times, "mean_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": sorted(times)[math.ceil(len(times) * .95) - 1],
    }


class RunSamples(logging.Handler):
    """Read unrounded latency arguments from the official self-test's logger."""

    def __init__(self):
        super().__init__()
        self.times = []
        self.shape = None

    def emit(self, record):
        if not str(record.msg).startswith("run %d:"):
            return
        index, millis, shape, _ = record.args
        if index != len(self.times) or (self.shape and shape != self.shape):
            raise RuntimeError("Unexpected upstream timing record")
        self.times.append(float(millis))
        self.shape = tuple(shape)


def robochallenge(opt):
    import numpy as np

    # fcb00759 moved the example to realRobots, but local_self_test.py still
    # imports its policy bridge from simBenchmarks. Alias just that import.
    bridge = import_module(BRIDGE)
    if OLD_BRIDGE in sys.modules:
        raise RuntimeError(f"Unexpected module already loaded: {OLD_BRIDGE}")
    sys.modules[OLD_BRIDGE] = bridge
    try:
        test = import_module(RC + ".local_self_test")
    finally:
        sys.modules.pop(OLD_BRIDGE, None)
    for module in (bridge, test):
        expected = opt.star.joinpath(*module.__name__.split(".")).with_suffix(".py")
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"Unexpected upstream module: {module.__file__}")
    make_state = test._make_dummy_state

    def fixed_state(*args, **kwargs):
        # Seed the original PNG generator only. Model loading may consume RNG.
        state = np.random.get_state()
        try:
            np.random.seed(opt.seed)
            return make_state(*args, **kwargs)
        finally:
            np.random.set_state(state)

    argv = [test.__file__, "--checkpoint", str(opt.checkpoint), "--robot_tag", opt.robot_tag,
            "--prompt", opt.prompt, "--n_action_steps", str(opt.n_action_steps), "--device", "cuda",
            "--n_runs", str(opt.n_runs), "--n_warmup", str(opt.n_warmup)]
    handler = RunSamples()
    logger = logging.getLogger("self_test")
    previous, folder = logger.level, Path.cwd()
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        # Keep the upstream time.time() loop, preprocessing and postprocessing intact.
        os.chdir(opt.star)
        with patch.object(test, "_make_dummy_state", fixed_state), patch.object(sys, "argv", argv):
            test.main()
    finally:
        os.chdir(folder)
        logger.removeHandler(handler)
        logger.setLevel(previous)
    if len(handler.times) != opt.n_runs:
        raise RuntimeError("Missing upstream self-test latency samples")
    expected = (opt.n_action_steps, bridge.ROBOT_SPECS[opt.robot_tag].action_dim)
    if handler.shape != expected:
        raise ValueError(f"Returned actions {handler.shape}, expected {expected}")
    return dict(observation="synthetic", observation_seed=opt.seed, robot_tag=opt.robot_tag,
                prompt=opt.prompt, action_shape=handler.shape, timing="upstream run_policy",
                **summarize(handler.times))


def ur5_offline(opt, jt, torch):
    """Run the same upstream timing loop and hash the measured FP32 actions locally."""
    from contextlib import nullcontext
    from hashlib import sha256
    import numpy as np
    from jittor_starvla.ur5 import self_test

    policy = import_module(BRIDGE).RoboChallengePolicy
    original = policy.run_policy
    digests = []
    before = int(jt.core.backend_fallback_count()) if jt is not None else 0

    def record(instance, *args, **kwargs):
        result = original(instance, *args, **kwargs)
        a = np.asarray(result, dtype="<f4")
        if a.shape != (8, 8) or not np.isfinite(a).all():
            raise ValueError("Expected finite 8 x 8 UR5 actions")
        digests.append(sha256(a.tobytes()).hexdigest())
        return result

    hooks = self_test(policy, jt, torch) if jt is not None else nullcontext()
    with hooks, patch.object(policy, "run_policy", record):
        report = robochallenge(opt)
    if len(digests) != opt.n_warmup + opt.n_runs:
        raise RuntimeError("Incomplete UR5 self-test")
    if jt is not None:
        delta = int(jt.core.backend_fallback_count()) - before
        if delta:
            raise RuntimeError(f"UR5 backend fallbacks: {delta}")
        report["fallback_delta"] = delta
    report["timing"] = "run_policy including FP32 action checks"
    report["action_sha256"] = digests[opt.n_warmup:]
    return report


def libero(opt, jt, torch):
    from jittor_starvla.oft import policy_server

    inputs = predict.options(["--backend", opt.backend, "--checkpoint", str(opt.checkpoint),
                              "--vlm", str(opt.vlm)])
    example = predict.observation(inputs)
    times = []
    with policy_server(jt, torch, benchmark="LIBERO", vlm=inputs.vlm):
        from deployment.model_server.policy_wrapper import PolicyServerWrapper

        policy = PolicyServerWrapper(str(inputs.checkpoint), device="cuda", use_bf16=True)
        for i in range(opt.n_warmup + opt.n_runs):
            start = time.perf_counter()
            actions = policy.predict_action(
                examples=[example], unnorm_key="franka", do_sample=False, use_ddim=True, num_ddim_steps=10,
            )["actions"]
            values = actions[0].tolist()
            elapsed = (time.perf_counter() - start) * 1000
            if actions.shape != (1, 8, 7) or not all(math.isfinite(x) for row in values for x in row):
                raise ValueError("Expected finite LIBERO actions with shape [1,8,7]")
            if i >= opt.n_warmup:
                times.append(elapsed)
    return dict(observation="examples/libero", prompt=inputs.instruction, action_shape=[8, 7],
                timing="predict_action through host list conversion", **summarize(times))


def main(argv=None):
    opt = options(argv)
    report = dict(task=opt.task, backend=opt.backend, checkpoint=str(opt.checkpoint),
                  device="cuda", precision="bf16", n_runs=opt.n_runs, n_warmup=opt.n_warmup,
                  source_commit=checkout.SHA, dry_run=opt.dry_run)
    if opt.ur5_qwen35:
        report["profile"] = "ur5-qwen35"
    if not opt.dry_run:
        checkout.validate(opt.star)
        if not opt.checkpoint.is_file():
            raise FileNotFoundError(opt.checkpoint)
        sys.path.insert(0, str(ROOT))
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline")
        os.environ.pop("DEBUG", None)
        with redirect_stdout(sys.stderr):
            from jittor_starvla.sim_eval.backend import activate

            if opt.ur5_qwen35:
                from jittor_starvla.ur5 import check_weights
                check_weights(opt.checkpoint)
            jt, torch = activate(opt)
            if opt.ur5_qwen35:
                report.update(ur5_offline(opt, jt, torch))
            else:
                report.update(robochallenge(opt) if opt.task == "RoboChallenge" else libero(opt, jt, torch))
    content = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    if opt.output and not opt.dry_run:
        opt.output.parent.mkdir(exist_ok=True, parents=True)
        with opt.output.open("x", encoding="utf-8") as file:
            print(content, file=file)
    print(content)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(str(exc))
