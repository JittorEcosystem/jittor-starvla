"""FP32 time projection for the QwenPI action head."""
from functools import partial
import math


def _check(layer):
    if not (layer.num_channels == 256 and layer.flip_sin_to_cos
            and layer.downscale_freq_shift == 1 and layer.scale == 1):
        raise ValueError("Expected QwenPI's 256-channel cosine-first timestep projection")


def project(layer, jt, torch, timesteps):
    """Keep the original FP32 output and let the caller handle any BF16 cast."""
    _check(layer)
    if len(timesteps.shape) != 1:
        raise ValueError(f"Expected a vector of timesteps, got {timesteps.shape}")
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(no_fuse=1):
        indices = torch.arange(start=0, end=128, dtype=torch.float32, device=timesteps.device)
        numerator = -math.log(10000) * indices
        # The scalar reciprocal is rounded before the FP32 vector product.
        exponent = numerator * (1.0 / 127)
        freq = torch.exp(exponent)
        angles = timesteps[:, None].float() * freq[None, :]
        return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def install(head, jt, torch):
    """Apply the reciprocal formulation only to the action head's time_proj instance."""
    layer = head.model.timestep_encoder.time_proj
    _check(layer)
    layer.forward = partial(project, layer, jt, torch)
