"""Install the QwenPI action-head training choices for the Qwen3.5-0.8B model."""
from .precision import install_head_precision
from .silu import install_head_activations
from .modulation import install_head_ada
from .attention import install_head_attention
from .gelu import install_head_gelu
from .linear import install_head_linears
from .norm import install_head_norm


def install(head, jt, torch):
    """Install once on a QwenPI action head after activating the pinned Jittor shim."""
    install_head_precision(head, jt, torch)
    install_head_linears(head, torch)
    install_head_attention(head, torch)
    install_head_norm(head, jt, torch)
    install_head_gelu(head, jt, torch)
    install_head_activations(head, jt, torch)
    install_head_ada(head, jt, indices=range(len(head.model.transformer_blocks)))

    forward = head.forward

    def unfused_forward(*args, **kwargs):
        with jt.flag_scope(no_fuse=1):
            return forward(*args, **kwargs)

    head.forward = unfused_forward
