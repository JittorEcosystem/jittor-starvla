"""Use the CPU precision policy for OpenLambda's Qwen3.5 training pass."""

from functools import wraps


def install():
    """Install once, after activating the Jittor frontend in the Lambda0 runner.

    StarVLA's trainer requests CUDA BF16 even for CPU batches. PyTorch disables
    that region on CPU-only builds. Jittor's compatibility frontend shares an
    AMP register across devices, so CPU projections can be downcast while SDPA
    still requires matching dtypes. Mask only the foreign CUDA region around
    this policy's forward pass, preserving native CPU AMP and the original SDPA.
    """
    import torch
    from lambda0.models import Lambda0

    original = Lambda0.forward
    if getattr(original, "_starvla_cpu_amp", False):
        return

    @wraps(original)
    def forward(self, input_ids, *args, **kwargs):
        if input_ids.device.type == "cpu" and torch.is_autocast_enabled("cuda"):
            with torch.autocast("cuda", enabled=False):
                return original(self, input_ids, *args, **kwargs)
        return original(self, input_ids, *args, **kwargs)

    forward._starvla_cpu_amp = True
    Lambda0.forward = forward
