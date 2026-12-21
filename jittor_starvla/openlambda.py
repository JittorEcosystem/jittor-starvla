"""StarVLA's optional OpenLambda integration. Imports are backend-neutral."""

import ast
import hashlib
from importlib import metadata, util
from itertools import product
from pathlib import Path
import sys

REVISION = "7f7646937bd27245d56b9bc9be6b6cac6653ba1e"
MODULE = "starVLA.model.framework.VLM4A.Lambda0"
EXAMPLE = "examples/modelExtensions/OpenLambda/"
SUITE = EXAMPLE + "test_lambda0.py"

# Hash the actual implementation, including editable and archive installs.
STAR_FILES = {
    SUITE: "13241336238cb60b20b2daafdae5bb625af925c3e75f5ebd330e17cd77acc27e",
    EXAMPLE + "lambda0_checkpoint.py": "d0622a971753aa4db9afeed2266d6bb60902782f3fdba044a9347218feb54a71",
    EXAMPLE + "lambda0_bridge.py": "853a8fca5f56b356f6c29350a33a9e0f064193e498e10b4f0bbefa67ffb5e2d2",
    EXAMPLE + "prepare_humano.py": "6ad0d086f4582ccae82eea9f119d6c58bae3a164f95705a162f5a958acad702a",
    "starVLA/model/framework/VLM4A/Lambda0.py": "d92e561798a1e4052ca81682d77af85d1aa3bd675e03ef463e9bf53235355b61",
    "starVLA/dataloader/lambda0_datasets.py": "1b71f490dc3ff2dcb4cbb69c6549aad9d37ad837008d053ce1526438961cc298",
    "examples/simBenchmarks/HUMANO/eval_files/serve_lambda0.py": "c1cab3ce0eb8ae919d0f274574b3a82e51c0cf5ecdf7d67e422c6299a8bc7a73",
}
LAMBDA_FILES = {
    "__init__.py": "333cdfd8f1e3aad369d80b85e767413b6392a399c37e6bf17057f6834fd24ff1",
    "models/modeling_lambda0.py": "cd6c7a4d4a4bce0611bc761034dfff11495e20576018fea5eb23d099e7854550",
    "models/configuration_lambda0.py": "1101f07d6062249ef4227e96a4bf2d8388fa1619be56cdb84dc05c099a89a46a",
    "models/processing_lambda0.py": "d7b02609a15776aacbf5e1a1a6b39dc9bea20fea26fa388e75e9f191b050f437",
    "models/action_expert.py": "5fd154cef3917da1e78e61b6d54bde711c195801e3aab603b22e94941b071968",
    "models/state_conditioning.py": "12ae69251c343385010c3cf351538485fac17f85fa6b9fc8fc16befa902a7254",
    "data/normalization.py": "7dd75b5bb3854aab448e5f608c382e3e95c4be305eb7811ba5eda11efdfdbe17",
    "data/release_data.py": "0609ac0a279376b0dfa8048d82ac36e4c63e67938c8833915b5e4849c43acd1a",
}


def check_files(root, files):
    for path, digest in files.items():
        data = (root / path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"OpenLambda integration source mismatch: {path}")


def check_dependencies(backend):
    """Run before the shim is activated. Never let importorskip hide a missing policy."""
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        raise RuntimeError("lambda0-vla requires Python 3.11 or 3.12")
    if "torch" in sys.modules or "lambda0" in sys.modules:
        raise RuntimeError("Start a clean interpreter for each backend")
    core = {"lambda0-vla": "0.1.0", "transformers": "5.14.1", "accelerate": "1.14.0"}
    if backend == "jittor":
        for name in ("torch", "torchvision", "torchaudio"):
            try:
                metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
            raise RuntimeError(f"Native {name} installed in Jittor environment. Create a clean environment.")
    elif backend == "pytorch":
        core.update(torch="2.6.0", torchvision="0.21.0")
    else:
        raise ValueError(f"Unsupported backend {backend}")
    versions = {}
    for name, target in core.items():
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise RuntimeError(
                f"Missing {name}=={target}. Install the dedicated OpenLambda requirements."
            ) from exc
        if versions[name].split("+", 1)[0] != target:
            raise RuntimeError(f"Expected {name}=={target}, found {versions[name]}")
    spec = util.find_spec("lambda0")
    if not spec or not spec.origin:
        raise RuntimeError("Cannot locate lambda0 from the pinned lambda0-vla installation")
    check_files(Path(spec.origin).resolve().parent, LAMBDA_FILES)
    return versions


def expected_nodes(source):
    """Expand the simple literal parametrizations in this exact upstream suite."""
    nodes = set()
    tree = ast.parse((source / SUITE).read_bytes())
    for test in tree.body:
        if not isinstance(test, ast.FunctionDef) or not test.name.startswith("test_"):
            continue
        groups = []
        for mark in reversed(test.decorator_list):
            if not isinstance(mark, ast.Call) or ast.unparse(mark.func) != "pytest.mark.parametrize":
                raise ValueError(f"Unexpected decorator on {test.name}")
            choices = ast.literal_eval(mark.args[1])
            groups.append(["-".join(map(str, v)) if isinstance(v, tuple) else str(v) for v in choices])
        for combination in product(*groups):
            suffix = "[" + "-".join(combination) + "]" if combination else ""
            nodes.add(f"{SUITE}::{test.name}{suffix}")
    if len(nodes) != 35:
        raise RuntimeError(f"Expected 35 OpenLambda test nodes, found {len(nodes)}")
    return nodes


def build_model(checkpoint, bundle, steps):
    """Use StarVLA's explicit module registration and its native checkpoint loader."""
    if steps < 1:
        raise ValueError("Sampler steps must be positive")
    if not checkpoint.is_dir():
        raise FileNotFoundError("Expected a complete local Lambda0 checkpoint directory")
    if not (bundle / "manifest.json").is_file() or not (bundle / "train").is_dir():
        raise FileNotFoundError("Expected a prepared Lambda0 training bundle with manifest.json and train/")
    from omegaconf import OmegaConf
    from starVLA.model.framework.base_framework import build_framework

    config = OmegaConf.create(
        {
            "framework": {
                "name": "Lambda0",
                "module": MODULE,
                "lambda0": {
                    "checkpoint": str(checkpoint),
                    "gradient_checkpointing": False,
                    "inference_steps": steps,
                },
            },
            "datasets": {"vla_data": {"bundle": str(bundle)}},
        }
    )
    model = build_framework(config)
    if type(model).__module__ != MODULE or type(model).__name__ != "Lambda0Framework":
        raise RuntimeError("The StarVLA registry did not return Lambda0Framework")
    return model.eval()


def predict(model, source):
    """Read one already normalized example. The StarVLA bridge validates policy dimensions."""
    import numpy as np

    with np.load(source, allow_pickle=False) as data:
        images = data["images"]
        state = data["state"]
        if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3 or min(images.shape) == 0:
            raise ValueError("Expected uint8 RGB images with shape (views, height, width, 3)")
        if state.dtype != np.float32 or state.ndim != 1 or not np.isfinite(state).all():
            raise ValueError("Expected a finite normalized FP32 state vector")
        sample = dict(
            image=list(images),
            state=state,
            lang=str(data["lang"].item()),
            action_space_id=int(data["action_space_id"].item()),
            embodiment_id=int(data["embodiment_id"].item()),
            normalization=str(data["normalization"].item()),
        )
    actions = np.asarray(model.predict_action([sample])["normalized_actions"])
    if actions.ndim != 3 or actions.shape[:2] != (1, 50) or not np.isfinite(actions).all():
        raise RuntimeError(f"Invalid normalized action output: {actions.shape}")
    return actions
