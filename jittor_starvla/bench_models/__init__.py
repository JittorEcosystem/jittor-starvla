"""Local StarVLA policies for CALVIN, BEHAVIOR, RoboCasa 365 and VLN-CE.

Call build after selecting the backend and keep the supplied ExitStack open
while serving. Each server process owns one policy and its framework bindings.
"""
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
from unittest.mock import patch

# Framework module, framework class, backbone, horizon, action width, robot key.
_MODELS = {
    "calvin": ("QwenGR00T", "Qwen_GR00T", "qwen2_5_vl", 8, 7, "franka"),
    "Behavior": ("QwenDual", "Qwen_Dual", "qwen3_vl", 50, 23, "R1Pro"),
    "Robocasa_365": ("QwenPI_v3", "Qwen_PI_v3", "qwen3_vl", 50, 12, "new_embodiment"),
}


def _schema(stack, benchmark, cfg):
    """Select the evaluation robot schema for older training mixture names."""
    from deployment.model_server.policy_norm_processor import DATASET_NAMED_MIXTURES as mixtures

    mix = cfg["datasets"]["vla_data"]["data_mix"]
    if mix in mixtures:
        return
    if (benchmark, mix) == ("calvin", "calvin_task_D_D"):
        alias, robot = "calvin_task_D_D_v3.0", "libero_franka"
    elif (benchmark, mix) == ("Robocasa_365", "robocasa365_seen34_target_human_pi_h50"):
        alias = "robocasa365_target_human_all"
        robot = mixtures["robocasa365_open_drawer_target_human"][0][2]
    else:
        raise ValueError(f"No {benchmark} evaluation schema for {mix!r}")
    if {entry[2] for entry in mixtures[alias]} != {robot}:
        raise ValueError(f"Unexpected robot for {alias!r}")
    stack.enter_context(patch.dict(mixtures, {mix: mixtures[alias]}))


def _device_ranges(core, torch):
    """Give the upstream position builders the same device as their input."""
    original = core.get_rope_index

    def positions(*args, **kwargs):
        ids = args[0] if args else kwargs.get("input_ids")
        if ids is None:
            return original(*args, **kwargs)
        with torch.device(ids.device):
            return original(*args, **kwargs)

    core.get_rope_index = positions


def _navigation(jt, torch, path, max_new_tokens, num_video_frames):
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Expected a local VLN-CE model directory: {path}")
    if AutoConfig.from_pretrained(path, local_files_only=True).model_type != "qwen3_vl":
        raise ValueError("This VLN-CE server requires a Qwen3-VL checkpoint")
    upstream = import_module("examples.simBenchmarks.VLN-CE.eval_files.qwenvl_vlm_server")

    class Navigation(upstream.QwenVLVLNServer):
        # The stock selector guesses from the directory name. Use the config above.
        @staticmethod
        def _select_model_class(ckpt_path):
            return Qwen3VLForConditionalGeneration

    nav = Navigation(str(path), attn_implementation="sdpa", dtype="bf16", device_map="cuda",
                     max_new_tokens=max_new_tokens, num_video_frames=num_video_frames,
                     trust_remote_code=False)
    if jt is not None:
        from .vision_language import install_qwen3, install_decode

        _device_ranges(nav.model.model, torch)
        install_qwen3(nav.model.model, jt, torch, navigation=True)
        install_decode(nav.model, jt, torch)
    return nav


def _load(loading, jt, torch, checkpoint, base, benchmark, cfg, stats, dino):
    from starVLA.model.framework import base_framework
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights

    arch, class_name, kind, horizon, width, key = _MODELS[benchmark]
    framework = cfg["framework"]
    head = framework["action_model"]
    if (framework["name"], int(head["action_horizon"]), int(head["action_dim"])) != (arch, horizon, width):
        raise ValueError(f"Expected {arch} with a {horizon} x {width} action chunk")
    if set(stats) != {key} or len(stats[key]["action"]["mean"]) != width:
        raise ValueError(f"Expected {key!r} action statistics for {benchmark}")
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    # Qwen2.5-VL forwards instance lookups to its nested text config.
    # Validate the top-level class selected by AutoConfig.
    if type(config).model_type != kind:
        raise ValueError(f"Expected {kind} tokenizer and configuration files in {base}")
    vl_name = "Qwen3VLForConditionalGeneration" if kind == "qwen3_vl" else "Qwen2_5_VLForConditionalGeneration"
    vl_cls = getattr(import_module("transformers"), vl_name)
    if jt is not None and kind == "qwen3_vl":
        from ..oft.processor import build_processor

        proc = build_processor(base, torch)
        loading.enter_context(patch.object(AutoProcessor, "from_pretrained", staticmethod(lambda *a, **k: proc)))
    family = import_module("starVLA.model.framework.VLM4A." + arch)
    cls = getattr(family, class_name)
    # Select the same upstream interface even when a local mirror is renamed.
    if kind == "qwen3_vl":
        from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface as interface
    else:
        from starVLA.model.modules.vlm.QWen2_5 import _QWen_VL_Interface as interface
    loading.enter_context(patch.object(family, "get_vlm_model", interface))

    def initialize(*args, **kwargs):
        # StarVLA's full, strictly loaded state dict already contains the VLM.
        config._attn_implementation = "sdpa"
        with no_init_weights():
            model = vl_cls(config)
        return model.to(dtype=torch.bfloat16)

    original_load = torch.load

    def load_weights(*args, **kwargs):
        kwargs["weights_only"] = True
        return original_load(*args, **kwargs)

    loading.enter_context(patch.object(torch, "load", load_weights))
    loading.enter_context(patch.object(vl_cls, "from_pretrained", staticmethod(initialize)))
    if jt is None:
        # The Jittor plugin performs this selection through the upstream registry.
        loading.enter_context(patch.object(base_framework, "build_framework", lambda cfg: cls(cfg)))
    overrides = ["framework.qwenvl.base_vlm=" + json.dumps(str(base), ensure_ascii=False),
                 "framework.qwenvl.attn_implementation=sdpa"]
    if benchmark == "Behavior":
        from .behavior import BehaviorPolicy, bind_source

        bind_source(loading, torch, dino)
        model = base_framework.baseframework.from_pretrained(str(checkpoint), config_overrides=overrides)
        return BehaviorPolicy(model.to(torch.bfloat16).to("cuda").eval(), cfg, stats)

    from deployment.model_server.policy_wrapper import PolicyServerWrapper

    return PolicyServerWrapper(str(checkpoint), device="cuda", use_bf16=True,
                               unnorm_key=key, config_overrides=overrides)


def build(stack, jt, torch, *, benchmark, checkpoint, vlm=None, dino=None, max_new_tokens=128, num_video_frames=8):
    """Build a CUDA BF16 policy on the activated backend. PyTorch uses jt=None."""
    path = Path(checkpoint).expanduser().absolute()
    if benchmark == "VLN-CE":
        return _navigation(jt, torch, path, max_new_tokens, num_video_frames)
    if benchmark not in _MODELS:
        raise ValueError(f"Unknown policy: {benchmark}")
    if not path.is_file() or path.suffix not in (".pt", ".safetensors"):
        raise FileNotFoundError(f"Expected a complete local policy checkpoint: {path}")
    if vlm is None or not (Path(vlm).expanduser() / "config.json").is_file():
        raise ValueError("--vlm must point to a local VLM directory containing config.json")
    base = Path(vlm).expanduser().absolute()
    from starVLA.model.framework.share_tools import read_mode_config

    cfg, stats = read_mode_config(str(path))
    if benchmark != "Behavior":
        _schema(stack, benchmark, cfg)
    if jt is not None:
        from ..oft.processor import vision_support

        stack.enter_context(vision_support())
        lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
        stack.enter_context(patch.object(lt, "_CANDIDATES", 1))
    with ExitStack() as loading:
        policy = _load(loading, jt, torch, path, base, benchmark, cfg, stats, dino)
    model = policy._framework
    if jt is not None:
        core = model.qwen_vl_interface.model.model
        _device_ranges(core, torch)
        if benchmark == "Behavior":
            from .behavior import install_behavior
            install_behavior(stack, model, jt, torch)
        elif benchmark == "calvin":
            from .vision_language import install_calvin
            install_calvin(core, jt, torch)
        else:
            from .vision_language import install_qwen3, install_projectors
            install_qwen3(core, jt, torch, navigation=False)
            install_projectors(model, jt, torch)
        from .actions import install_head
        install_head(model.action_model, benchmark, jt, torch)
        if benchmark != "Behavior":
            proc = policy.get_norm_processor(_MODELS[benchmark][-1])
            unapply = proc.unapply_actions

            def cpu_unapply(actions):
                with torch.no_grad(), torch.device("cpu"), jt.flag_scope(no_fuse=1):
                    return unapply(actions)

            proc.unapply_actions = cpu_unapply
    # NumPy cannot directly import the denoiser's BF16 output.
    predict = model.action_model.predict_action

    def numpy_ready(*args, **kwargs):
        return predict(*args, **kwargs).float()

    model.action_model.predict_action = numpy_ready
    return policy
