"""Opt-in CUDA inference for the pinned SIMPLE xmove_pick and HUMANO basic policies.

Use one fresh model and one request at a time in a dedicated Jittor worker.
Enter profile() after tools.lambda_server._bootstrap, before starting the server.
"""
import ast
from contextlib import contextmanager, ExitStack
from functools import partial, wraps
from pathlib import Path
from threading import RLock
from types import SimpleNamespace
from unittest.mock import patch


def _sampler(jt, torch):
    """Retain the upstream sampler with one FP32 reciprocal multiplication."""
    import lambda0
    from lambda0.models import modeling_lambda0 as mod
    from jittor_starvla import openlambda

    root = Path(lambda0.__file__).resolve().parent
    openlambda.check_files(root, openlambda.LAMBDA_FILES)
    path = root / "models/modeling_lambda0.py"
    if Path(mod.__file__).resolve() != path:
        raise RuntimeError("Unexpected Lambda0 source")
    tree = ast.parse(path.read_bytes(), str(path))
    cls, = [v for v in tree.body if isinstance(v, ast.ClassDef) and v.name == "Lambda0"]
    method, = [v for v in cls.body if isinstance(v, ast.FunctionDef) and v.name == "generate_actions"]
    div, = [n for n in ast.walk(method) if isinstance(n, ast.BinOp)
            and ast.unparse(n) == "prediction / steps"]

    def delta(prediction, steps):
        if prediction.dtype != torch.float32 or steps != 10:
            raise ValueError("Expected FP32 velocity and ten denoising steps")
        with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0, no_fuse=1):
            return prediction * (1.0 / steps)

    class Update(ast.NodeTransformer):
        def visit_BinOp(self, node):
            if node is div:
                return ast.copy_location(ast.Call(ast.Name("_delta", ast.Load()),
                                                  [node.left, node.right], []), node)
            return self.generic_visit(node)

    sample = ast.Module(body=[Update().visit(method)], type_ignores=[])
    scope = dict(vars(mod), _delta=delta)
    import __future__
    code = compile(ast.fix_missing_locations(sample), "<lambda-velocity>", "exec",
                   flags=__future__.annotations.compiler_flag)
    exec(code, scope)
    return scope["generate_actions"]


def _vision(core, jt, torch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from jittor_starvla.qwenpi_training.vision import _gelu, _install_attention
    from jittor_starvla.vision_prefix import _layer_norm
    from jittor_starvla.sim_eval.mt50 import linear_lt

    v = core.visual
    policy = SimpleNamespace(torch=torch, model=SimpleNamespace(jt=jt, backbone=core))
    for block in v.blocks:
        for norm in (block.norm1, block.norm2):
            norm.forward = partial(_layer_norm, policy, norm)
        _install_attention(block.attn, jt, torch, hf.apply_rotary_pos_emb_vision)
        for layer in (block.attn.qkv, block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2):
            linear_lt(layer)
        block.mlp.act_fn.forward = partial(_gelu, "tanh", jt, torch)
    v.merger.norm.forward = partial(_layer_norm, policy, v.merger.norm)
    for layer in (v.merger.linear_fc1, v.merger.linear_fc2):
        linear_lt(layer)
    v.merger.act_fn.forward = partial(_gelu, "none", jt, torch)

    interpolate = hf.get_vision_bilinear_indices_and_weights
    linspace = torch.linspace
    run, first = v.forward, v.blocks[0].forward

    def grid(start, end, steps, **kwargs):
        raw = linspace(start, end, steps, **kwargs)
        if start != 0 or steps <= 1 or raw.dtype != torch.float32:
            raise ValueError("Expected a zero-based FP32 interpolation grid")
        i = torch.arange(steps, device=raw.device)
        return torch.where(i < steps // 2, raw, float(end) - torch.flip(raw, [0]))

    def position(*args, **kwargs):
        with patch.object(torch, "linspace", grid):
            return interpolate(*args, **kwargs)

    def vision(*args, **kwargs):
        with patch.object(hf, "get_vision_bilinear_indices_and_weights", position), ExitStack() as stack:
            stack.enter_context(torch.autocast(device_type="cuda", enabled=False))
            stack.enter_context(jt.flag_scope(amp_reg=0, no_fuse=1))

            def enter_blocks(*a, **kw):
                stack.close()
                return first(*a, **kw)

            with patch.object(v.blocks[0], "forward", enter_blocks):
                return run(*args, **kwargs)

    v.forward = vision


def _masked(module, torch, *, language=False):
    from jittor_starvla.qwenpi_training.attention import math_attention, _softmax
    from jittor_starvla.oft.warp import softmax as warp

    fn = torch.nn.functional
    original, run = fn.scaled_dot_product_attention, module.forward

    def sdpa(q, k, v, *args, **kw):
        mask = kw.get("attn_mask")
        if (mask is None or mask.dtype != torch.bool or args or kw.get("dropout_p", 0)
                or kw.get("is_causal", False) or kw.get("enable_gqa", False)
                or q.dtype != torch.bfloat16 or not q.shape[1] == k.shape[1] == v.shape[1]
                or (language and (q.shape[-1] != 256 or q.shape[-2] > 256 or
                                  kw.get("scale") not in (None, 0.0625)))):
            return original(q, k, v, *args, **kw)
        softmax = _softmax if language or k.shape[-2] <= 256 else warp
        with torch.autocast(device_type="cuda", enabled=False):
            return math_attention(torch, q.float(), k.float(), v.float(), mask, softmax=softmax).to(q.dtype)

    @wraps(run)
    def forward(*args, **kw):
        with patch.object(fn, "scaled_dot_product_attention", sdpa):
            return run(*args, **kw)

    module.forward = forward


def _language(lm, jt, torch):
    from jittor_starvla.qwenpi_training import frozen_language as language
    from jittor_starvla.qwenpi_training.language import _reduce_lanes
    from jittor_starvla.ur5 import _four_chunks

    base = language._rms

    def rms(norm, jt, torch, x):
        if x.shape[-1] != 2048:
            return base(norm, jt, torch, x)
        with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1):
            wide = x.float()
            parts = (wide * wide).reshape(*x.shape[:-1], 16, 32, 4)
            total = parts[..., 0, :, :]
            for i in range(1, 16):
                total = total + parts[..., i, :, :]
            lanes = ((total[..., 0] + total[..., 1]) + total[..., 2]) + total[..., 3]
            inv = (_reduce_lanes(lanes) * (1.0 / 2048) + norm.eps).rsqrt()
            return ((wide * inv) * (1.0 + norm.weight.float())).to(x.dtype)

    lm.requires_grad_(False)
    with ExitStack() as stack:
        stack.enter_context(patch.object(language, "_rms", rms))
        stack.enter_context(patch.object(language, "_scan", partial(_four_chunks, language._scan)))
        for i in language._FULL_BLOCKS:
            block = lm.layers[i]
            stack.enter_context(patch.object(block, "layer_type", block.block_type, create=True))
        language.install(lm, jt, torch, ordered_last_norm=True)
    for i in language._FULL_BLOCKS:
        _masked(lm.layers[i].self_attn, torch, language=True)


def _head(model, benchmark, jt, torch):
    from jittor_starvla.oft.ordered_norm import _HEADER, _LAUNCH
    from jittor_starvla.qwenpi_training.vision import _gelu
    from jittor_starvla.sim_eval.mt50 import linear_lt

    h = model.action_expert
    if len(h.blocks) != 24 or h.hidden_size != 768 or len(h.context_norms) != 24:
        raise ValueError("Expected the pinned 24-block Lambda0 action expert")

    def norm(layer, x):
        width = int(x.shape[-1])
        if width not in (768, 2048) or tuple(layer.normalized_shape) != (width,):
            raise ValueError("Unexpected LayerNorm width")
        with jt.no_grad(), torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
            data = [v.float().contiguous() for v in (x, layer.weight, layer.bias)]
            return jt.code(x.shape, data[0].dtype, data, cuda_header=_HEADER, cuda_src=_LAUNCH,
                           data={"eps": float(layer.eps)})

    for layer in [*h.context_norms, h.output_norm]:
        layer.forward = partial(norm, layer)
    if benchmark == "HUMANO":
        linear_lt(h.context_projection)
    for block in h.blocks:
        for layer in (block.attention_norm, block.mlp_norm):
            layer.forward = partial(norm, layer)
        for layer in (block.attention.qkv, block.attention.output, block.mlp[2]):
            linear_lt(layer)
        _masked(block.attention, torch)
        block.mlp[1].forward = partial(_gelu, "tanh", jt, torch)
    linear_lt(model.action_space.action_decoders["3" if benchmark == "SIMPLE" else "5"])


@contextmanager
def profile(benchmark, jt, torch):
    """Run the pinned CUDA worker with this profile and discard its model on exit."""
    if benchmark not in ("SIMPLE", "HUMANO") or jt is None:
        raise ValueError("Only Jittor SIMPLE and HUMANO workers are supported")
    from lambda0.models import Lambda0, heterogeneous_action_space as space
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    import jittor.backends.cuda.kernels.cublas.lt_linear_cuda as lt

    sample = _sampler(jt, torch)
    embed = space.timestep_embedding
    lock = RLock()
    active = None

    def embedding(*args, **kw):
        with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1, amp_reg=0):
            return embed(*args, **kw)

    @wraps(Lambda0.generate_actions)
    def generate(model, *args, **kw):
        nonlocal active
        with lock:
            if active is None:
                p = next(model.parameters())
                if (not isinstance(p, jt.Var) or p.device.type != "cuda" or p.dtype != torch.bfloat16
                        or model.config.prediction_type != "velocity"):
                    raise ValueError("Expected a Jittor CUDA BF16 velocity policy")
                _vision(model.vlm, jt, torch)
                _language(model.vlm.language_model, jt, torch)
                _head(model, benchmark, jt, torch)
                active = model
            if model is not active:
                raise RuntimeError("Use one freshly loaded policy per worker")
            return sample(model, *args, **kw)

    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping), patch.object(lt, "_CANDIDATES", 1), \
            patch.object(space, "timestep_embedding", embedding), patch.object(Lambda0, "generate_actions", generate):
        yield
