"""Image projection and grouped attention for MT50."""
import math
from types import MethodType


def _gelu(approximation, jt, torch, x):
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        return torch.nn.functional.gelu(x.float(), approximate=approximation).to(x.dtype)


def _install_attention(attention, jt, torch, rotary):
    original = attention.forward

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None,
                position_embeddings=None, **kwargs):
        if (not isinstance(hidden_states, jt.Var) or self.config._attn_implementation != "sdpa"
                or self.attention_dropout or position_embeddings is None
                or kwargs.get("attention_mask") is not None):
            return original(hidden_states, cu_seqlens, rotary_pos_emb, position_embeddings, **kwargs)
        length = hidden_states.shape[0]
        qkv = self.qkv(hidden_states)
        q, k, v = qkv.reshape(length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = rotary(q, k, *position_embeddings)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        chunks = [x.transpose(0, 1).unsqueeze(0).split(lengths, dim=2) for x in (q, k, v)]
        factor = math.sqrt(self.scaling)

        def compute(a, b, c):
            a, b, c = a.float() * factor, b.float() * factor, c.float()
            scores = a @ b.transpose(-1, -2)
            return torch.softmax(scores, dim=-1) @ c

        with torch.autocast(device_type="cuda", enabled=False):
            # Keep each view in its own batch slot, never mixing camera tokens.
            if len(set(lengths)) == 1:
                result = compute(*(torch.cat(p, dim=0) for p in chunks)).to(v.dtype).split(1, dim=0)
            else:
                result = [compute(a, b, c).to(v.dtype) for a, b, c in zip(*chunks)]
        output = torch.cat([x.transpose(1, 2).contiguous() for x in result], dim=1)
        return self.proj(output.reshape(length, -1).contiguous())

    attention.forward = MethodType(forward, attention)
