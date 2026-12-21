"""Use local Qwen3-VL-4B OFT checkpoints with the StarVLA policy server."""
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
from unittest.mock import patch


# (chunk size, permitted action widths, checkpoint statistics)
SCHEMAS = {
    "LIBERO": (8, (7,), ("franka",)),
    "LIBERO-plus": (8, (7,), ("franka",)),
    "VLA-Arena": (8, (7,), ("new_embodiment",)),
    "Robocasa_tabletop": (16, (29,), ("gr1",)),
    "SimplerEnv": (16, (7,), ("oxe_bridge", "oxe_rt1")),
    "Robotwin": (16, (14,), ("new_embodiment",)),
    "RoboDojo": (50, (14,), ("arx_x5",)),
    "DOMINO": (32, (14,), ("new_embodiment",)),
    "EvoDexBench": (50, (30, 60), ("new_embodiment",)),
}


def _validate(benchmark, path, config, stats):
    if benchmark not in SCHEMAS:
        raise ValueError(f"No QwenOFT schema for {benchmark}")
    horizon, widths, keys = SCHEMAS[benchmark]
    framework = config["framework"]
    action = framework["action_model"]
    dim = int(action["action_dim"])
    if (framework.get("name") != "QwenOFT" or int(action["action_horizon"]) != horizon
            or dim not in widths):
        raise ValueError(f"Expected {benchmark} QwenOFT with horizon {horizon}, width in {widths}")
    if set(stats) != set(keys) or any(len(stats[k]["action"]["mean"]) != dim for k in keys):
        raise ValueError(f"{benchmark} requires matching {keys} action statistics: {path}")


def _cpu_actions(processor, jt, torch):
    unapply = processor.unapply_actions

    def unnormalize(actions):
        with torch.no_grad(), torch.device("cpu"), jt.flag_scope(no_fuse=1):
            return unapply(actions)

    processor.unapply_actions = unnormalize


def _jittor_model(ckpt, config, stats, base, jt, torch, benchmark):
    """Create the upstream framework on meta and attach the complete resident state."""
    from omegaconf import OmegaConf
    from starVLA.model.framework.base_framework import build_framework
    from transformers import AutoProcessor
    from transformers.modeling_utils import no_init_weights
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding, Qwen3VLVisionRotaryEmbedding

    from .. import action_head
    from . import backbone
    from .processor import build_processor

    processor = build_processor(base, torch)
    with patch.object(AutoProcessor, "from_pretrained", staticmethod(lambda *a, **kw: processor)), \
            torch.device("meta"), no_init_weights():
        framework = build_framework(OmegaConf.create(config))
    framework.norm_stats = stats
    core = framework.qwen_vl_interface.model.model
    cfg = core.config
    vision = cfg.vision_config
    # These buffers are non-persistent, so the state dict cannot materialize them.
    with torch.device("cuda"):
        dim = vision.hidden_size // vision.num_heads // 2
        core.visual.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(dim).to(device="cuda", dtype=torch.bfloat16)
        core.language_model.rotary_emb = Qwen3VLTextRotaryEmbedding(
            cfg.text_config, device="cuda"
        ).to(device="cuda", dtype=torch.bfloat16)
    state = torch.load(str(ckpt), map_location="cuda", weights_only=True)
    if not state or not all(isinstance(tensor, jt.Var) for tensor in state.values()):
        raise TypeError("Expected a complete Jittor state dict")
    # The reference casts the entire model to BF16 before widening its head.
    state = {k: (v.to(torch.bfloat16).float() if k.startswith("action_model.") else v.to(torch.bfloat16))
             for k, v in state.items()}
    framework.load_state_dict(state, strict=True, assign=True)
    backbone.install(core, jt, torch)
    action_head.install(framework.action_model, jt, torch)
    predict = framework.predict_action

    def run(*args, **kwargs):
        with torch.no_grad(), torch.device("cuda"):
            return predict(*args, **kwargs)

    framework.predict_action = run
    return framework


def _build(original, base, benchmark, jt, torch, ckpt_path, device="cuda", use_bf16=False,
           unnorm_key=None, config_overrides=None):
    from starVLA.model.framework import base_framework
    from starVLA.model.framework.share_tools import read_mode_config
    from starVLA.model.framework.VLM4A import QwenOFT
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    from transformers.modeling_utils import no_init_weights

    if not use_bf16 or str(device) != "cuda":
        raise ValueError("The OFT adapter requires CUDA and --use_bf16")
    path = Path(ckpt_path).expanduser().absolute()
    if path.suffix != ".pt" or not path.is_file():
        raise FileNotFoundError(f"Expected a local OFT .pt file in a checkpoints directory: {path}")
    cfg, stats = read_mode_config(str(path))
    if any(x.split("=", 1)[0] == "framework.qwenvl.base_vlm" for x in config_overrides or ()):
        raise ValueError("Specify the base model only once using --oft-vlm")
    overrides = [*(config_overrides or ()), f"framework.qwenvl.base_vlm={json.dumps(str(base), ensure_ascii=False)}"]
    cfg = base_framework.merge_config_overrides(cfg, overrides)
    _validate(benchmark, path, cfg, stats)

    def from_config(model_id, **kwargs):
        # All weights, including the language head, come from the OFT checkpoint.
        config = Qwen3VLConfig.from_pretrained(str(base), local_files_only=True)
        if config.text_config.hidden_size != 2560 or config.text_config.num_hidden_layers != 36:
            raise ValueError("--oft-vlm requires a local Qwen3-VL-4B-Instruct directory")
        config._attn_implementation = "sdpa"
        with no_init_weights():
            model = Qwen3VLForConditionalGeneration(config)
        return model if jt is not None else model.to(dtype=torch.bfloat16)

    with ExitStack() as loading:
        if benchmark == "DOMINO" and cfg["datasets"]["vla_data"]["data_mix"] == "domino_clean_wrap":
            from deployment.model_server import policy_norm_processor as norm
            mixtures = norm.DATASET_NAMED_MIXTURES
            if "domino_clean_wrap" not in mixtures:
                schema = mixtures["domino_clean"]
                if {row[2] for row in schema} != {"robotwin"}:
                    raise ValueError("Unexpected DOMINO robot schema")
                loading.enter_context(patch.dict(mixtures, {"domino_clean_wrap": schema}))
        loading.enter_context(patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", staticmethod(from_config)))
        if jt is None:
            # Load only the requested framework without importing unrelated optional model families.
            loading.enter_context(patch.object(base_framework, "build_framework", lambda cfg: QwenOFT.Qwenvl_OFT(cfg)))
        else:
            def load(checkpoint, **kwargs):
                return _jittor_model(checkpoint, cfg, stats, base, jt, torch, benchmark)

            loading.enter_context(patch.object(base_framework.baseframework, "from_pretrained", staticmethod(load)))
        if unnorm_key is None and len(stats) == 1:
            unnorm_key = next(iter(stats))
        # The Jittor loader has already assigned BF16 backbone and FP32 action weights.
        wrapper = original(str(path), device=device, use_bf16=jt is None,
                           unnorm_key=unnorm_key, config_overrides=overrides)

    if jt is None:
        # QwenOFT calls NumPy on the head output. NumPy has no native BF16 format.
        head = wrapper._framework.action_model
        predict = head.predict_action
        head.predict_action = lambda *a, **kw: predict(*a, **kw).float()
    else:
        for key in stats:
            _cpu_actions(wrapper.get_norm_processor(key), jt, torch)
    return wrapper


@contextmanager
def policy_server(jt, torch, *, benchmark, vlm):
    """Select the local OFT loader for the lifetime of a single policy process."""
    if benchmark not in SCHEMAS:
        raise ValueError(f"No QwenOFT schema for {benchmark}")
    base = Path(vlm).expanduser().absolute()
    if not (base / "config.json").is_file() or "Qwen3-VL" not in str(base):
        raise ValueError("--oft-vlm must point to a local Qwen3-VL directory containing config.json")
    with ExitStack() as stack:
        if jt is not None:
            from importlib import import_module
            from .processor import vision_support

            stack.enter_context(vision_support())
            lt = import_module("jittor.backends.cuda.kernels.cublas.lt_linear_cuda")
            stack.enter_context(patch.object(lt, "_CANDIDATES", 1))
        from deployment.model_server import policy_wrapper
        original = policy_wrapper.PolicyServerWrapper

        def build(*args, **kwargs):
            wrapper = _build(original, base, benchmark, jt, torch, *args, **kwargs)
            if jt is not None:
                from .alignment import install
                install(stack, wrapper._framework.qwen_vl_interface.model.model, jt, torch)
            return wrapper

        stack.enter_context(patch.object(policy_wrapper, "PolicyServerWrapper", build))
        yield
