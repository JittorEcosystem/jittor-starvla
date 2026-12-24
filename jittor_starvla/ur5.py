"""Opt-in Qwen3.5-0.8B bindings for the offline UR5 self-test only."""
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from unittest.mock import patch


WEIGHTS = "336f57a64c25e8c4c9589a1fd540ffbaa0eb1c9f889d65b11779d4eb849189ac"


def check_weights(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS:
        raise ValueError("The UR5 self-test profile requires the documented step-100 safetensors file")


def _four_chunks(original, torch, g):
    if tuple(g.shape) != (1, 16, 4, 64) or g.dtype != torch.float32:
        return original(torch, g)
    # The existing training scan accepts three rows per head. Rows are independent.
    # Run two overlapping groups and take only the final row from the second one.
    a = original(torch, g[:, :, :3].contiguous())
    b = original(torch, g[:, :, 1:].contiguous())
    return torch.cat((a, b[:, :, -1:]), dim=2)


def _norm(jt, layer, x):
    from .oft.ordered_norm import _HEADER, _LAUNCH

    width = int(x.shape[-1])
    if width not in (1024, 2048) or tuple(layer.normalized_shape) != (width,):
        raise ValueError("Unexpected UR5 action head width")
    if not jt.flags.no_grad or x.device.type != "cuda":
        raise RuntimeError("The UR5 action head requires CUDA inference")
    data = [v.float().contiguous() for v in (x, layer.weight, layer.bias)]
    if any(tuple(v.shape) != (width,) for v in data[1:]):
        raise ValueError("Expected affine LayerNorm")
    return jt.code(x.shape, data[0].dtype, data, cuda_header=_HEADER, cuda_src=_LAUNCH,
                   data={"eps": float(layer.eps)})


def _head(jt, torch, head):
    from .qwenpi_training.linear import fixed_linear

    model = head.model
    for layer in (model.layer_norm1, model.layer_norm2, *(b.ffn[0] for b in model.mlp_resnet_blocks)):
        layer.forward = partial(_norm, jt, layer)
    for layer in (model.fc1, model.fc2, *(b.ffn[1] for b in model.mlp_resnet_blocks)):
        if layer.bias is not None:
            layer.forward = partial(fixed_linear, torch, layer, key_bias=False)
    predict = head.predict_action

    def fp32(queries):
        with jt.no_grad(), jt.flag_scope(amp_reg=0), torch.autocast("cuda", enabled=False):
            return predict(queries).float()

    head.predict_action = fp32


def _processor(torch, proc):
    images = proc.image_processor
    if type(images).__name__ != "Qwen2VLImageProcessorFast":
        raise ValueError("Expected Qwen2VLImageProcessorFast")
    template = proc.apply_chat_template

    def resize(image, size, interpolation, **kwargs):
        if getattr(interpolation, "value", interpolation) != "bicubic" or image.dtype != torch.uint8:
            raise ValueError("Expected bicubic resize of uint8 images")
        with torch.device("cpu"):
            return torch.nn.functional.interpolate(
                image.cpu(), size=(size.height, size.width), mode="bicubic",
                align_corners=False, antialias=True,
            ).to(image.device)

    def prepare(*args, **kwargs):
        with torch.device("cpu"):
            return template(*args, **kwargs)

    images.resize = resize
    proc.apply_chat_template = prepare


def _bind(model, jt, torch):
    from .qwenpi_training import ds_mask, frozen_language, frozen_vision

    if not all(isinstance(p, jt.Var) and p.device.type == "cuda" for p in model.parameters()):
        raise RuntimeError("Expected Jittor parameters on CUDA")
    core = model.qwen_vl_interface.model.model
    ds_mask.install(core, jt)
    _processor(torch, model.qwen_vl_interface.processor)
    model.requires_grad_(False)
    frozen_vision.install(model, jt, torch, dict(
        attention="grouped_softmax", gelu_fp32=True, vision_fc2="lt_1m",
        merger=dict(fc1="lt_1m", fc2="default", gelu="fp32"),
    ))
    _head(jt, torch, model.action_model)
    scan = partial(_four_chunks, frozen_language._scan)
    with patch.object(frozen_language, "_scan", scan):
        frozen_language.install(core.language_model, jt, torch, ordered_last_norm=True)


@contextmanager
def self_test(policy, jt, torch):
    """Bind only the fresh policy created by the upstream self-test."""
    import transformers
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if transformers.__version__ != "5.3.0":
        raise RuntimeError("The UR5 self-test profile requires Transformers 5.3.0")
    original = policy.__init__

    def init(instance, *args, **kwargs):
        original(instance, *args, **kwargs)
        _bind(instance.model, jt, torch)

    with patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping), patch.object(policy, "__init__", init):
        yield
