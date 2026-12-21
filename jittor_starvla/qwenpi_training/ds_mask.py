"""Handle Qwen3.5's variable-length image selections under Jittor."""
from functools import wraps
import math


def install(core, jt):
    original = core.get_placeholder_mask
    position = core.get_rope_index

    @wraps(position)
    def checked_position(*args, **kwargs):
        mask = kwargs.get("attention_mask")
        ids = args[0] if args else kwargs.get("input_ids")
        try:
            with jt.flag_scope(lazy_execution=0):
                return position(*args, **kwargs)
        except ValueError as exc:
            if (str(exc) != "negative dimensions are not allowed" or mask is None or ids is None
                    or tuple(mask.shape) != tuple(ids.shape) or not bool((mask == 1).all().item())):
                raise
            # With no padding the unmasked RoPE path uses the same tokens.
            # Only the position builder sees this substitution.
            with jt.flag_scope(lazy_execution=0):
                return position(*args, **dict(kwargs, attention_mask=None))

    @wraps(original)
    def checked(input_ids, inputs_embeds, image_features=None, video_features=None):
        try:
            with jt.flag_scope(lazy_execution=0):
                return original(input_ids, inputs_embeds, image_features, video_features)
        except ValueError as exc:
            if (not str(exc).startswith("Image features and image tokens do not match")
                    or input_ids is None or video_features is not None or image_features is None):
                raise
            row = input_ids == core.config.image_token_id
            mask = row.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
            required = int(image_features.numel())
            if (tuple(row.shape) != tuple(inputs_embeds.shape[:-1])
                    or tuple(image_features.shape) != (int(row.sum().item()), int(inputs_embeds.shape[-1]))
                    or required != math.prod(image_features.shape) or int(mask.sum().item()) != required):
                raise
            # Boolean indexing has a data-dependent result length. Materialize
            # that exact tensor before reading its size, not a new index op.
            selection = inputs_embeds[mask]
            selection.sync()
            if int(selection.numel()) != required or math.prod(selection.shape) != required:
                raise
            video = (input_ids == core.config.video_token_id).unsqueeze(-1).expand_as(inputs_embeds)
            return mask, video.to(inputs_embeds.device)

    core.get_rope_index = checked_position
    core.get_placeholder_mask = checked
