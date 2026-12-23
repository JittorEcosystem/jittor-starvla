"""Compose the verified batch-one, frozen-backbone QwenPI training adapters."""
from . import frozen_language as language, frozen_vision as vision, step_one, time_projection


def prepare(model, jt, torch):
    """Call once on a fresh BF16 Qwen_PI created with Jittor's torch frontend."""
    if getattr(model, "_qwenpi_training_prepared", False):
        raise ValueError("This model already has the QwenPI training adapters")
    if not all(isinstance(p, jt.Var) for p in model.parameters()):
        raise TypeError("Expected Jittor parameters")
    backbone = model.qwen_vl_interface
    backbone.requires_grad_(False)
    step_one.install(model.action_model, jt, torch)
    time_projection.install(model.action_model, jt, torch)
    vision.install(model, jt, torch, {
        "attention": "grouped_softmax", "gelu_fp32": True, "vision_fc2": "lt_1m",
        "merger": {"fc1": "lt_1m", "fc2": "default", "gelu": "fp32"},
    })
    language.install(backbone.model.model.language_model, jt, torch, ordered_last_norm=True)
    model._qwenpi_training_prepared = True
    return model
