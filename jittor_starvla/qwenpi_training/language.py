"""Attention and RMS reductions for the MT50 text model."""
import math

from .attention import _softmax


def _reduce_lanes(lanes):
    for _ in range(5):
        lanes = lanes[..., ::2] + lanes[..., 1::2]
    return lanes


def _register_attention(torch, *, softmax=_softmax, max_length=256):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    def split(module, q, k, v, attention_mask, dropout=0., scaling=None, is_causal=None, **kwargs):
        causal = module.is_causal if is_causal is None else is_causal
        length = q.shape[-2]
        if (dropout or length != k.shape[-2] or q.dtype != torch.bfloat16 or
                not causal or attention_mask is not None or not 1 < length <= max_length):
            return sdpa_attention_forward(module, q, k, v, attention_mask, dropout=dropout,
                                          scaling=scaling, is_causal=is_causal, **kwargs)
        with torch.autocast(device_type="cuda", enabled=False):
            factor = math.sqrt(q.shape[-1] ** -0.5 if scaling is None else scaling)
            q = q.float() * factor
            k = repeat_kv(k.float() * factor, module.num_key_value_groups)
            v = repeat_kv(v.float(), module.num_key_value_groups)
            scores = torch.matmul(q, k.transpose(-2, -1))
            excluded = torch.ones((length, length), dtype=torch.bool, device=q.device).triu(1)
            scores = scores.masked_fill(excluded, float("-inf"))
            result = torch.matmul(softmax(torch, scores), v).to(torch.bfloat16)
        return result.transpose(1, 2).contiguous(), None

    key = "starvla_mt50_text" if max_length == 256 else f"starvla_text_{max_length}"
    ALL_ATTENTION_FUNCTIONS.register(key, split)
    return key
