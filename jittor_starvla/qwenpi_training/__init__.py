"""Jittor helpers for the QwenPI action head and compatible model variants."""
from .silu import install_head_activations
from .attention import install_head_attention
from .gelu import install_head_gelu
from .linear import install_head_linears
from .norm import install_head_norm
