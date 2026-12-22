"""Keep the action expert's known output width when there are no auxiliary views."""

from functools import wraps
from types import MethodType


def _project(layer, features):
    if features.ndim == 3 and features.shape[1] == 0:
        # Jittor matmul_transpose restores a batched product with (..., -1).
        # A zero-length sequence cannot determine the last extent that way.
        # Keep the original Linear, bias and gradient graph with a 2-D input.
        rows = features.reshape(0, features.shape[-1])
        return layer.execute(rows).reshape(features.shape[0], 0, layer.weight.shape[0])
    return layer.execute(features)


def install():
    """Adapt only new Lambda0 auxiliary projections in the Jittor process."""
    from lambda0.models.action_expert import LayerwiseActionExpert

    original = LayerwiseActionExpert.__init__
    if getattr(original, "_starvla_aux_width", False):
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        layer = self.auxiliary_projection
        layer.forward = MethodType(_project, layer)

    initialize._starvla_aux_width = True
    LayerwiseActionExpert.__init__ = initialize
